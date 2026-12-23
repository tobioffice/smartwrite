"""Wrapper around our fine-tuned T5-base multi-mode rewriter."""

import difflib
import re
import time
from pathlib import Path

import torch
from transformers import T5ForConditionalGeneration, T5TokenizerFast

MODES = {
    "grammar": {"label": "Grammar & Spell", "emoji": "✅", "desc": "Fix spelling, grammar, punctuation & capitalization"},
    "polish": {"label": "Polish / Fluent", "emoji": "✨", "desc": "Smooth flow and natural phrasing"},
    "paraphrase": {"label": "Paraphrase", "emoji": "🔄", "desc": "Say the same thing with fresh words"},
    "concise": {"label": "Concise", "emoji": "✂️", "desc": "Shorter and tighter without losing meaning"},
    "simple": {"label": "Simple", "emoji": "📖", "desc": "Plain, easy-to-read English"},
    "neutral": {"label": "Neutral", "emoji": "⚖️", "desc": "Objective, professional tone without strong bias"},
}


def compute_diff(original: str, result: str) -> tuple:
    """Word-level diff with character offsets into `original` for applying individual edits."""
    tok_re = re.compile(r"\s+|[A-Za-z0-9']+|[^\w\s]")
    o_toks = [(m.group(), m.start(), m.end()) for m in tok_re.finditer(original)]
    r_toks = [(m.group(), m.start(), m.end()) for m in tok_re.finditer(result)]

    o_words = [t[0] for t in o_toks]
    r_words = [t[0] for t in r_toks]
    sm = difflib.SequenceMatcher(None, o_words, r_words, autojunk=False)

    edits = []
    html_parts = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        orig_seg = original[o_toks[i1][1]:o_toks[i2 - 1][2]] if i2 > i1 else ""
        repl_seg = "".join(t[0] for t in r_toks[j1:j2])

        if tag == "equal":
            # Append original text between last edit and this equal block (handled cleanly below).
            continue

        # Character offsets in original for replacing this chunk cleanly.
        if i2 > i1:
            start = o_toks[i1][1]
            end = o_toks[i2 - 1][2]
        else:
            # Pure insertion before token i1 (or end of text).
            pos = o_toks[i1][1] if i1 < len(o_toks) else len(original)
            start = end = pos

        # Clean insertion spacing so applying original[:start] + repl + original[end:] works well.
        ins_text = repl_seg
        if start == end:
            # Inserting at a token boundary.
            if start < len(original) and original[start].isalnum() and ins_text and ins_text[-1].isalnum():
                ins_text += " "
            elif start > 0 and original[start - 1].isalnum() and ins_text and ins_text[0].isalnum():
                ins_text = " " + ins_text

        kind_label = "replace" if (orig_seg.strip() and repl_seg.strip()) else ("delete" if orig_seg.strip() else "insert")
        edits.append({
            "type": kind_label,
            "start": start,
            "end": end,
            "original": orig_seg,
            "replacement": ins_text,
        })

    # Build a clean HTML diff (for preview panel only).
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        o_text = "".join(t[0] for t in o_toks[i1:i2])
        r_text = "".join(t[0] for t in r_toks[j1:j2])
        esc_o = o_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        esc_r = r_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if tag == "equal":
            html_parts.append(esc_o)
        elif tag == "replace":
            html_parts.append(f'<del class="sw-del">{esc_o}</del><ins class="sw-ins">{esc_r}</ins>')
        elif tag == "delete":
            html_parts.append(f'<del class="sw-del">{esc_o}</del>')
        elif tag == "insert":
            html_parts.append(f'<ins class="sw-ins">{esc_r}</ins>')

    return edits, "".join(html_parts)


class Rewriter:
    def __init__(self, model_dir, device: str = "auto"):
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.model_dir = Path(model_dir)
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tokenizer = T5TokenizerFast.from_pretrained(str(self.model_dir))
        self.model = T5ForConditionalGeneration.from_pretrained(str(self.model_dir), dtype=self.dtype).to(self.device)
        self.model.eval()
        self.param_count = sum(p.numel() for p in self.model.parameters())

    def _chunks(self, text: str):
        """Split long multi-sentence text into manageable chunks (<= ~240 chars) preserving order."""
        paragraphs = text.split("\n")
        pieces = []
        for pi, para in enumerate(paragraphs):
            sents = re.split(r"(?<=[.!?])\s+", para.strip())
            cur = ""
            for s in sents:
                s = s.strip()
                if not s:
                    continue
                if len(cur) + len(s) + 1 <= 240:
                    cur = (cur + " " + s).strip()
                else:
                    if cur:
                        pieces.append(cur)
                    cur = s
            if cur:
                pieces.append(cur)
            # Mark paragraph break except after last paragraph
            if pi < len(paragraphs) - 1:
                pieces.append("\n")
        return pieces

    @torch.no_grad()
    def rewrite(self, text: str, mode: str, num_beams: int = 3, max_new_tokens: int = 128) -> dict:
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}'. Available: {list(MODES.keys())}")
        t0 = time.time()
        text = text.strip()
        if not text:
            return {"result": "", "edits": [], "changed_count": 0, "html_diff": "", "mode": mode, "latency_ms": 0}

        pieces = self._chunks(text)
        to_run_idx = [i for i, p in enumerate(pieces) if p != "\n" and p.strip()]
        prompts = [f"{mode}: {pieces[i]}" for i in to_run_idx]

        # Per-mode decoding hyperparameters tuned for crisp, non-repetitive rewrites.
        mode_decoding = {
            "grammar": {"length_penalty": 1.0, "repetition_penalty": 1.05, "cap_ratio": 1.35},
            "polish": {"length_penalty": 1.0, "repetition_penalty": 1.3, "cap_ratio": 1.45},
            "paraphrase": {"length_penalty": 1.0, "repetition_penalty": 1.15, "cap_ratio": 1.4},
            "concise": {"length_penalty": 0.78, "repetition_penalty": 1.1, "cap_ratio": 0.88},
            "simple": {"length_penalty": 0.95, "repetition_penalty": 1.15, "cap_ratio": 1.25},
            "neutral": {"length_penalty": 1.0, "repetition_penalty": 1.1, "cap_ratio": 1.2},
        }
        dec_cfg = mode_decoding[mode]

        outputs = {}
        B = 16
        for b in range(0, len(prompts), B):
            sub = prompts[b:b + B]
            enc = self.tokenizer(sub, return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.device)
            # Cap generated length relative to input length (strong for concise mode).
            src_tok_len = max(int(mask.sum().item()) for mask in enc["attention_mask"])
            dyn_max = max(8, min(max_new_tokens, int(src_tok_len * dec_cfg["cap_ratio"]) + 8))
            gen = self.model.generate(
                **enc,
                max_new_tokens=dyn_max,
                num_beams=num_beams,
                do_sample=False,
                length_penalty=dec_cfg["length_penalty"],
                repetition_penalty=dec_cfg["repetition_penalty"],
            )
            decoded = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
            for idx, text_out in zip(to_run_idx[b:b + B], decoded):
                outputs[idx] = text_out.strip()

        final_pieces = []
        for i, p in enumerate(pieces):
            if p == "\n":
                final_pieces.append("\n")
            else:
                final_pieces.append(outputs.get(i, p))
        # Join cleanly preserving paragraph breaks.
        result_parts = []
        for p in final_pieces:
            if p == "\n":
                result_parts.append("\n")
            else:
                if result_parts and not result_parts[-1].endswith(("\n", " ")):
                    result_parts.append(" ")
                result_parts.append(p)
        result = "".join(result_parts).strip()

        edits, html_diff = compute_diff(text, result)
        return {
            "result": result,
            "edits": edits,
            "changed_count": len(edits),
            "html_diff": html_diff,
            "mode": mode,
            "mode_label": MODES[mode]["label"],
            "latency_ms": round((time.time() - t0) * 1000, 1),
        }
