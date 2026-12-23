"""Fine-tune T5-base on our multi-mode rewriting dataset using a pure PyTorch training loop.

Run:
    python training/train_rewriter.py
    python training/train_rewriter.py --epochs 4 --batch-size 32 --lr 1e-4

Saves the best checkpoint (lowest held-out validation loss) to:
    models/rewriter/
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import T5ForConditionalGeneration, T5TokenizerFast

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_OUT = ROOT / "models" / "rewriter"
LAST_OUT = ROOT / "models" / "rewriter_last"
BASE_MODEL = "google-t5/t5-base"

SHOWCASE = [
    ("grammar", "i dont think she know where there going yesterday"),
    ("polish", "I want to say sorry for being late. The bus was slow. It rained a lot too."),
    ("paraphrase", "I am really looking forward to seeing you at the party next weekend."),
    ("concise", "At this point in time, I think that we should probably try to make a decision about what we are going to do."),
    ("simple", "The implementation of the new regulations necessitates significant modifications to our methodology."),
    ("neutral", "This stupid, terrible policy is obviously going to ruin everything for everyone."),
]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pretokenize(records, tokenizer, max_len=128):
    """Pre-tokenize all examples in fast batches and return lists of id lists."""
    src_ids, tgt_ids, lengths, modes = [], [], [], []
    B = 2000
    for i in range(0, len(records), B):
        chunk = records[i:i + B]
        enc_in = tokenizer([r["input"] for r in chunk], max_length=max_len, truncation=True, add_special_tokens=True)
        enc_out = tokenizer([r["target"] for r in chunk], max_length=max_len, truncation=True, add_special_tokens=True)
        for ids, tids, r in zip(enc_in["input_ids"], enc_out["input_ids"], chunk):
            if len(ids) > max_len or len(tids) > max_len:
                continue
            src_ids.append(ids)
            tgt_ids.append(tids)
            lengths.append(len(ids))
            modes.append(r["mode"])
    return src_ids, tgt_ids, np.array(lengths), modes


def make_length_grouped_batches(lengths, batch_size, rng):
    """Group similar-length sentences into batches to minimize wasted padding compute."""
    n = len(lengths)
    indices = np.arange(n)
    rng.shuffle(indices)
    mega = batch_size * 64
    batches = []
    for start in range(0, n, mega):
        chunk = indices[start:start + mega]
        chunk_sorted = chunk[np.argsort(lengths[chunk], kind="stable")]
        for j in range(0, len(chunk_sorted), batch_size):
            b = chunk_sorted[j:j + batch_size].tolist()
            if len(b) == batch_size:  # drop tiny last batch of mega-chunk only if needed; keep full ones
                batches.append(b)
        # Keep leftover partial batch too (just append to list)
        rem = len(chunk_sorted) % batch_size
        if rem >= batch_size // 2:
            batches.append(chunk_sorted[-rem:].tolist())
    rng.shuffle(batches)
    return batches


class PadCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch_items):
        src_ids, tgt_ids = zip(*batch_items)
        max_s = max(len(x) for x in src_ids)
        max_t = max(len(x) for x in tgt_ids)
        input_ids = torch.full((len(src_ids), max_s), self.pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(src_ids), max_s), dtype=torch.long)
        labels = torch.full((len(tgt_ids), max_t), -100, dtype=torch.long)
        for i, (s, t) in enumerate(zip(src_ids, tgt_ids)):
            input_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            attn_mask[i, :len(s)] = 1
            labels[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attn_mask, "labels": labels}


def list_collate(batch_items):
    return batch_items


def get_lr(step, warmup, total, lr, min_lr):
    if step < warmup:
        return lr * (step + 1) / warmup
    ratio = (step - warmup) / max(1, total - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * min(max(ratio, 0.0), 1.0)))
    return min_lr + coeff * (lr - min_lr)


@torch.no_grad()
def compute_val_loss(model, val_batches, val_s, val_t, pad_collate, device, amp_dtype, max_batches=60):
    model.eval()
    losses = []
    for i, b in enumerate(val_batches):
        if i >= max_batches:
            break
        batch = pad_collate([(val_s[idx], val_t[idx]) for idx in b])
        input_ids = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        losses.append(float(out.loss.item()))
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def generate_modes(model, tokenizer, pairs, device, num_beams=3):
    model.eval()
    results = []
    dec = {
        "grammar": (1.0, 1.05),
        "polish": (1.0, 1.2),
        "paraphrase": (1.0, 1.12),
        "concise": (0.78, 1.1),
        "simple": (0.95, 1.15),
        "neutral": (1.0, 1.1),
    }
    for mode, src in pairs:
        enc = tokenizer([f"{mode}: {src}"], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        lp, rp = dec.get(mode, (1.0, 1.1))
        src_len = int(enc["attention_mask"].sum().item())
        cap = int(src_len * (0.9 if mode == "concise" else 1.35)) + 8
        out = model.generate(**enc, max_new_tokens=min(96, max(8, cap)), num_beams=num_beams, do_sample=False,
                             length_penalty=lp, repetition_penalty=rp)
        pred = tokenizer.decode(out[0], skip_special_tokens=True).strip()
        results.append({"mode": mode, "src": src, "pred": pred})
    model.train()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=8e-6)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default=str(DATA_DIR))
    parser.add_argument("--init-from", type=str, default=None, help="Load model weights from this folder (default: pretrained google-t5/t5-base)")
    parser.add_argument("--out-dir", type=str, default=str(MODEL_OUT))
    parser.add_argument("--last-dir", type=str, default=str(LAST_OUT))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    last_dir = Path(args.last_dir)
    data_dir = Path(args.data_dir)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else None

    out_dir.mkdir(parents=True, exist_ok=True)
    last_dir.mkdir(parents=True, exist_ok=True)

    init_ckpt = args.init_from or BASE_MODEL
    print(f"Loading tokenizer from {BASE_MODEL} and model weights from {init_ckpt}...", flush=True)
    tokenizer = T5TokenizerFast.from_pretrained(BASE_MODEL)
    model = T5ForConditionalGeneration.from_pretrained(init_ckpt).to(device)

    print("Pre-tokenizing train and validation pairs...", flush=True)
    train_data = load_jsonl(data_dir / "train_pairs.jsonl")
    val_data = load_jsonl(data_dir / "val_pairs.jsonl")

    tr_s, tr_t, tr_len, _ = pretokenize(train_data, tokenizer)
    va_s, va_t, va_len, _ = pretokenize(val_data, tokenizer)
    print(f"Tokenized train: {len(tr_s):,}, val: {len(va_s):,}", flush=True)

    # Fixed validation batches (sorted by length for fast eval, reshuffled once with fixed seed).
    val_rng = np.random.default_rng(999)
    val_batches = make_length_grouped_batches(va_len, args.batch_size, val_rng)
    pad_collate = PadCollator(tokenizer.pad_token_id)

    steps_per_epoch = max(1, (len(tr_s) // (args.batch_size * args.grad_accum)))
    total_steps = int(steps_per_epoch * args.epochs)
    print(f"Total optimizer steps: {total_steps} ({steps_per_epoch}/epoch), effective batch = {args.batch_size * args.grad_accum}", flush=True)

    # Filter AdamW decay on weights only.
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.98), eps=1e-6,
    )

    best_val = float("inf")
    global_step = 0
    history = []
    t_start = time.time()

    model.train()
    done = False
    for epoch in range(int(math.ceil(args.epochs))):
        if done:
            break
        batches = make_length_grouped_batches(tr_len, args.batch_size, rng)
        optimizer.zero_grad(set_to_none=True)

        for bi, batch_idx in enumerate(batches):
            if global_step >= total_steps:
                done = True
                break

            s_batch = [tr_s[i] for i in batch_idx]
            t_batch = [tr_t[i] for i in batch_idx]
            batch = pad_collate(list(zip(s_batch, t_batch)))
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = out.loss / args.grad_accum

            loss.backward()

            if (bi + 1) % args.grad_accum == 0:
                lr = get_lr(global_step, args.warmup_steps, total_steps, args.lr, args.min_lr)
                for g in optimizer.param_groups:
                    g["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 50 == 0:
                    elapsed = time.time() - t_start
                    sps = global_step / elapsed
                    eta_min = (total_steps - global_step) / max(sps, 1e-6) / 60
                    vram_gb = torch.cuda.memory_allocated() / 1e9 if device == "cuda" else 0
                    print(f"step {global_step:5d}/{total_steps} (ep {epoch + 1}) | loss {loss.item()*args.grad_accum:.4f} | lr {lr:.2e} | {sps:.2f} step/s | VRAM {vram_gb:.1f}GB | ETA {eta_min:.1f}m", flush=True)
                    history.append({"step": global_step, "train_loss": float(loss.item() * args.grad_accum)})

                if global_step % args.eval_interval == 0 or global_step == total_steps:
                    val_loss = compute_val_loss(model, val_batches, va_s, va_t, pad_collate, device, amp_dtype)
                    history.append({"step": global_step, "val_loss": val_loss})
                    print(f"  >> eval step {global_step}: val_loss = {val_loss:.4f} (best {best_val:.4f})", flush=True)

                    if val_loss < best_val:
                        best_val = val_loss
                        model.save_pretrained(out_dir, safe_serialization=True)
                        tokenizer.save_pretrained(out_dir)
                        with open(out_dir / "training_meta.json", "w") as f:
                            json.dump({
                                "best_val_loss": float(best_val),
                                "best_step": int(global_step),
                                "base_model": BASE_MODEL,
                                "param_count": int(sum(p.numel() for p in model.parameters())),
                                "history": history,
                            }, f, indent=2)
                        print(f"     saved new best rewriter to {out_dir}", flush=True)

                    model.save_pretrained(last_dir, safe_serialization=True)
                    tokenizer.save_pretrained(last_dir)

                    if global_step % 1000 == 0 or global_step == total_steps:
                        samples = generate_modes(model, tokenizer, SHOWCASE, device, num_beams=2)
                        print("  --- Mode preview ---")
                        for s in samples:
                            print(f"  [{s['mode']:10}] {s['src'][:80]}")
                            print(f"               -> {s['pred'][:90]}")
                        print("  --------------------", flush=True)
                        with open(out_dir / "showcase_latest.json", "w") as f:
                            json.dump(samples, f, indent=2)

    # Final validation of best checkpoint on external GEC benchmark + showcase.
    print("\nTraining done. Evaluating saved best checkpoint...", flush=True)
    best_model = T5ForConditionalGeneration.from_pretrained(out_dir, dtype=torch.bfloat16).to(device)
    best_model.eval()

    ext = load_jsonl(data_dir / "gec_external_val.jsonl")
    exact, tok_f1s = 0, []
    with torch.no_grad():
        for i in range(0, len(ext), 32):
            chunk = ext[i:i + 32]
            enc = tokenizer([r["input"] for r in chunk], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            gen = best_model.generate(**enc, max_new_tokens=96, num_beams=4, do_sample=False)
            preds = tokenizer.batch_decode(gen, skip_special_tokens=True)
            for r, p in zip(chunk, preds):
                p_clean = p.strip()
                t_clean = r["target"].strip()
                if p_clean.lower() == t_clean.lower():
                    exact += 1
                pt, tt = p_clean.lower().split(), t_clean.lower().split()
                from collections import Counter
                common = Counter(pt) & Counter(tt)
                n_same = sum(common.values())
                if n_same == 0:
                    tok_f1s.append(0.0)
                else:
                    prec = n_same / max(1, len(pt))
                    rec = n_same / max(1, len(tt))
                    tok_f1s.append(2 * prec * rec / (prec + rec))

    ext_f1 = sum(tok_f1s) / len(tok_f1s) if tok_f1s else 0
    print(f"External CoEdIT GEC validation (n={len(ext)}): token-F1 = {ext_f1:.4f}, exact match = {exact}/{len(ext)} ({100*exact/max(1,len(ext)):.1f}%)", flush=True)

    showcase = generate_modes(best_model, tokenizer, SHOWCASE, device, num_beams=3)
    print("\nFinal showcase:")
    for s in showcase:
        print(f"  [{s['mode']:10}] {s['src']}")
        print(f"               -> {s['pred']}")

    # Persist metrics for inspection.
    meta_path = out_dir / "training_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["external_gec_token_f1"] = float(ext_f1)
    meta["external_gec_exact_match"] = exact
    meta["external_gec_count"] = len(ext)
    meta["final_showcase"] = showcase
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"\nBest model saved in: {out_dir}")


if __name__ == "__main__":
    main()
