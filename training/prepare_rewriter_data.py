"""Build clean, balanced v2 multi-mode sentence-rewriting dataset for T5-base.

Key v2 improvements over v1:
  - Grammar corruption produces 1–3 SIMULTANEOUS realistic errors per sentence
    (homophones like there/their/they're, verb agreement is/are, past-tense verbs like went/go,
     missing apostrophes like dont, spelling typos like beatiful, capitalization/punctuation).
    Real typed sentences rarely have just one isolated typo!
  - Concise includes synthetic "wordy filler phrase" cleanup (we insert exact wordy phrases
    like "At this point in time," or "due to the fact that" into clean sentences and train the
    model to remove them cleanly) PLUS stricter length-ratio filtered real pairs.
  - Polish filters out training targets that repeat "because"/"which" multiple times.
  - Paraphrase filters for genuinely reworded pairs (not just contraction tweaks).
"""

import argparse
import difflib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

MODES = ["grammar", "polish", "paraphrase", "concise", "simple", "neutral"]
MAX_CHARS = 320
VAL_PER_MODE = 400

HOMOPHONES = {
    "their": "they're", "there": "their", "they're": "there",
    "your": "you're", "you're": "your",
    "its": "it's", "it's": "its",
    "then": "than", "than": "then",
    "to": "too", "too": "to",
    "were": "where", "where": "were",
    "lose": "loose", "loose": "lose",
    "here": "hear", "hear": "here",
}

COMMON_MISSPELLINGS = {
    "receive": "recieve", "received": "recieved", "believe": "beleive", "believed": "beleived",
    "separate": "seperate", "definitely": "definately", "occurred": "occured", "weird": "wierd",
    "tomorrow": "tommorow", "friend": "freind", "friends": "freinds", "beautiful": "beatiful",
    "because": "becuase", "people": "peopel", "really": "realy", "something": "somthing",
    "thought": "thaught", "about": "abotu", "would": "woudl",
    "could": "coudl", "should": "shoudl", "with": "wiht", "that": "taht", "the": "teh",
    "and": "adn", "have": "ahve", "they": "tehy", "want": "wnat",
    "need": "ned", "time": "tiem", "work": "wrok", "thanks": "thnaks", "going": "goign",
}

QWERTY_NEIGHBORS = {
    "a": "sqzw", "b": "vghn", "c": "xdfv", "d": "serfcx", "e": "wrsd", "f": "drtgvc",
    "g": "ftyhbv", "h": "gyujnb", "i": "ujko", "j": "huikmn", "k": "jiolm", "l": "kop",
    "m": "njk", "n": "bhjm", "o": "iklp", "p": "ol", "q": "wa", "r": "edft", "s": "awedxz",
    "t": "rfgy", "u": "yhji", "v": "cfgb", "w": "qesd", "x": "zsdc", "y": "tghu", "z": "asx",
}

# (correct regex pattern, replacement pattern) for realistic grammar mistakes.
SYNTAX_RULES = [
    (r"\btheir\b", "they're"), (r"\bthey're\b", "their"), (r"\btheir\b", "there"), (r"\bthere\b", "their"),
    (r"\bthere\b", "they're"), (r"\bthey're\b", "there"),
    (r"\byour\b", "you're"), (r"\byou're\b", "your"),
    (r"\bits\b", "it's"), (r"\bit's\b", "its"),
    (r"\bthen\b", "than"), (r"\bthan\b", "then"),
    (r"\bis\b", "are"), (r"\bare\b", "is"), (r"\bwas\b", "were"), (r"\bwere\b", "was"),
    (r"\bhas\b", "have"), (r"\bhave\b", "has"), (r"\bdoes\b", "do"), (r"\bdo\b", "does"),
    (r"\bdon't\b", "doesn't"), (r"\bdoesn't\b", "don't"), (r"\bdon't\b", "dont"), (r"\bcan't\b", "cant"),
    (r"\bwon't\b", "wont"), (r"\bI'm\b", "im"),
    (r"\bwent\b", "go"), (r"\bcame\b", "come"), (r"\bsaw\b", "see"), (r"\bknew\b", "know"),
    (r"\bthought\b", "think"), (r"\bbought\b", "buy"), (r"\bmade\b", "make"), (r"\btook\b", "take"),
    (r"\bgave\b", "give"), (r"\bfound\b", "find"), (r"\btold\b", "tell"), (r"\bleft\b", "leave"),
    (r"\bfelt\b", "feel"), (r"\bgot\b", "get"), (r"\bhad\b", "have"),
]

# Third-person -s drops only after explicit singular pronoun (realistic subject-verb agreement errors).
PRONOUN_VERB_RULES = [
    (r"\b(she|he|it)\s+knows\b", r"\1 know"),
    (r"\b(she|he|it)\s+goes\b", r"\1 go"),
    (r"\b(she|he|it)\s+likes\b", r"\1 like"),
    (r"\b(she|he|it)\s+wants\b", r"\1 want"),
    (r"\b(she|he|it)\s+thinks\b", r"\1 think"),
    (r"\b(she|he|it)\s+needs\b", r"\1 need"),
    (r"\b(she|he|it)\s+works\b", r"\1 work"),
    (r"\b(she|he|it)\s+makes\b", r"\1 make"),
    (r"\b(she|he|it)\s+says\b", r"\1 say"),
    (r"\b(she|he|it)\s+gets\b", r"\1 get"),
]

# Wordy phrases inserted into clean sentences to train strong Concise removal (clean = exact target!).
WORDY_FILLER_INSERTS = [
    ("At this point in time, ", ""),
    ("In my personal opinion, I think that ", ""),
    ("It is important to note that ", ""),
    ("Due to the fact that ", "Because "),
    ("For all intents and purposes, ", ""),
    ("In the event that ", "If "),
    ("I am of the opinion that ", ""),
    ("It goes without saying that ", ""),
]

BAD_SUBSTRINGS = (
    " fuck", " shit", "porn", "nude", "Ã", "Â", "â€", "ï¿½", "\\/", "http://", "https://",
    "{", "}", "[edit]", "wikimedia", "wikipedia.org",
)


def clean_spacing(text: str) -> str:
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r" +([,.!?;:%])", r"\1", text)
    text = re.sub(r"\s*'\s*(s|t|m|d|ll|re|ve)\b", r"'\1", text, flags=re.IGNORECASE)
    text = re.sub(r'"\s+', '"', text)
    text = re.sub(r'\s+"', '"', text)
    return text.strip()


def format_sentence(text: str) -> str:
    text = clean_spacing(text)
    if len(text) > 4 and text.startswith('"') and text.endswith('"') and text.count('"') == 2:
        text = text[1:-1].strip()
    if not text:
        return text
    for i, ch in enumerate(text):
        if ch.isalpha():
            text = text[:i] + ch.upper() + text[i + 1:]
            break
    if text[-1] not in ".!?":
        text = text.rstrip('"').strip()
        if text and text[-1] not in ".!?":
            text += "."
    return text


def has_bad_content(text: str) -> bool:
    low = text.lower()
    if any(b in low for b in BAD_SUBSTRINGS):
        return True
    non_ascii = sum(1 for c in text if ord(c) > 127)
    if non_ascii > len(text) * 0.08:
        return True
    words = low.split()[:18]
    for n in (4, 5):
        grams = [tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))]
        if len(grams) != len(set(grams)):
            return True
    return False


def _typo_word(w: str, rng: random.Random) -> str:
    lw = w.lower()
    if lw in COMMON_MISSPELLINGS:
        m = COMMON_MISSPELLINGS[lw]
        return m.capitalize() if w[0].isupper() else m
    candidates = [i for i in range(1, len(w) - 2)]
    if not candidates:
        return w
    pos = rng.choice(candidates)
    op = rng.choice(["delete", "double", "swap", "neighbor"])
    if op == "delete":
        return w[:pos] + w[pos + 1:]
    if op == "double":
        return w[:pos] + w[pos] + w[pos:]
    if op == "swap" and pos + 1 < len(w):
        return w[:pos] + w[pos + 1] + w[pos] + w[pos + 2:]
    nb = QWERTY_NEIGHBORS.get(w[pos].lower(), "")
    if nb:
        ch = rng.choice(nb)
        return w[:pos] + (ch.upper() if w[pos].isupper() else ch) + w[pos + 1:]
    return w


def corrupt_sentence_multi(clean: str, rng: random.Random) -> str:
    """Inject 1 to 3 simultaneous realistic grammar/spelling errors into a clean sentence."""
    n_target_errors = rng.choices([1, 2, 3], weights=[40, 42, 18], k=1)[0]
    text = clean
    errors_made = 0

    # Shuffle rule order per sentence for variety.
    rules = SYNTAX_RULES + PRONOUN_VERB_RULES
    rng.shuffle(rules)

    # 60% of sentences include grammar/syntax errors, otherwise pure spelling/case errors.
    prefer_syntax = rng.random() < 0.65

    for _ in range(n_target_errors * 2):
        if errors_made >= n_target_errors:
            break
        choice = rng.random()
        if prefer_syntax and choice < 0.68:
            # Try applying a random unused syntax rule that matches and actually changes text.
            applied = False
            for pat, rep in rng.sample(rules, min(10, len(rules))):
                m = re.search(pat, text, flags=re.IGNORECASE)
                if m:
                    matched = m.group(0)
                    new_str = re.sub(pat, rep, matched, count=1, flags=re.IGNORECASE)
                    # Match case of first letter if not contraction-im
                    if matched[0].isupper() and new_str and not new_str.startswith("'") and new_str != new_str.lower():
                        new_str = new_str[0].upper() + new_str[1:]
                    if new_str != matched:
                        new_text = re.sub(pat, lambda _: new_str if _.group(0).lower() == matched.lower() else _.group(0), text, count=1, flags=re.IGNORECASE)
                        # Simpler exact single-position replacement to preserve case cleanly:
                        start, end = m.span()
                        # Case-preserve:
                        rep_cased = new_str
                        if matched[0].isupper() and rep_cased:
                            rep_cased = rep_cased[0].upper() + rep_cased[1:]
                        text = text[:start] + rep_cased + text[end:]
                        errors_made += 1
                        applied = True
                        break
            if not applied:
                prefer_syntax = False
        else:
            # Spelling typo on one word.
            tokens = re.findall(r"[A-Za-z']+", text)
            candidates = [t for t in tokens if len(t) >= 4 and t.lower() != "their"]
            if candidates:
                target_w = rng.choice(candidates)
                new_w = _typo_word(target_w, rng)
                if new_w != target_w:
                    # Replace first occurrence of that exact word.
                    m = re.search(r"\b" + re.escape(target_w) + r"\b", text)
                    if m:
                        text = text[:m.start()] + new_w + text[m.end():]
                        errors_made += 1

    # Capitalization noise on 'i' or sentence start.
    if rng.random() < 0.4:
        for i, ch in enumerate(text):
            if ch.isalpha():
                text = text[:i] + ch.lower() + text[i + 1:]
                break
        text = re.sub(r"\bi\b", "i", text)

    # Missing terminal punctuation.
    if rng.random() < 0.35 and text.endswith("."):
        text = text[:-1]

    return text.strip()


def strip_instruction(src: str) -> str:
    return src.split(": ", 1)[1].strip() if ": " in src else src.strip()


def content_overlap(src: str, tgt: str) -> float:
    sw = {w.lower() for w in re.findall(r"[a-z']+", src) if len(w) > 2}
    tw = {w.lower() for w in re.findall(r"[a-z']+", tgt) if len(w) > 2}
    if not sw:
        return 0.0
    return len(sw & tw) / len(sw)


def load_clean_sentences():
    """Collect clean reference English sentences from CoEdIT's corrected targets.

    Using CoEdIT targets makes dataset preparation 100% self-contained (only needs
    `training/download_data.py`, no external folders) and gives clean, grammatical
    sentences on which to inject realistic typos and grammar mistakes.
    """
    sentences = set()
    with open(RAW / "coedit_train.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("task") not in ("gec", "paraphrase", "simplification"):
                continue
            tgt = r.get("tgt", "").strip()
            if not (35 <= len(tgt) <= 200) or has_bad_content(tgt):
                continue
            for part in re.split(r"(?<=[.!?])\s+", tgt):
                part = part.strip()
                words = part.split()
                if 8 <= len(words) <= 30 and part.count('"') == 0 and not has_bad_content(part):
                    sentences.add(format_sentence(part))
    return sorted(sentences)


def collect_pool():
    buckets = defaultdict(list)
    seen = defaultdict(set)

    def add(mode: str, src_raw: str, tgt_raw: str, check_overlap=False, min_overlap=0.45):
        if has_bad_content(src_raw) or has_bad_content(tgt_raw):
            return
        src = clean_spacing(src_raw)
        tgt = clean_spacing(tgt_raw)
        if len(src) > MAX_CHARS or len(tgt) > MAX_CHARS or len(src) < 8:
            return
        if len(src.split()) < 3 or len(tgt.split()) < 2:
            return
        if check_overlap and content_overlap(src, tgt) < min_overlap:
            return
        src_fmt = format_sentence(src)
        tgt_fmt = format_sentence(tgt)
        if src_fmt == tgt_fmt and mode not in ("grammar",):
            return
        key = (src_fmt.lower(), tgt_fmt.lower())
        if key in seen[mode]:
            return
        seen[mode].add(key)
        buckets[mode].append((src_fmt, tgt_fmt))

    # CoEdIT data.
    with open(RAW / "coedit_train.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            t = r["task"]
            src = strip_instruction(r["src"])
            tgt = r["tgt"]
            if t == "gec":
                add("grammar", src, tgt)
            elif t in ("coherence", "clarity"):
                # Filter out targets with repetitive connectors that taught 'because...because'.
                tl = tgt.lower()
                if tl.count("because") >= 2 or tl.count("which") >= 2:
                    continue
                add("polish", src, tgt, check_overlap=True, min_overlap=0.42)
            elif t == "paraphrase":
                ratio = difflib.SequenceMatcher(None, src.lower(), tgt.lower()).ratio()
                # Keep genuinely reworded paraphrases (not just 1-word contraction tweaks).
                if ratio <= 0.88 and content_overlap(src, tgt) >= 0.32:
                    add("paraphrase", src, tgt)
                # Strongly shortened real paraphrases -> concise.
                if len(tgt.split()) <= 0.76 * len(src.split()):
                    add("concise", src, tgt, check_overlap=True, min_overlap=0.52)
            elif t == "simplification":
                add("simple", src, tgt, check_overlap=True, min_overlap=0.45)
                if len(tgt.split()) <= 0.74 * len(src.split()):
                    add("concise", src, tgt, check_overlap=True, min_overlap=0.5)
            elif t == "neutralize":
                add("neutral", src, tgt, check_overlap=True, min_overlap=0.65)

    # MSR compression -> concise (single-sentence inputs preferred).
    msr = json.load(open(RAW / "msr_compression.json", encoding="utf-8"))
    for inst in msr.get("Instances", []):
        src = inst["input"].strip()
        outs = inst.get("output") or []
        if not outs:
            continue
        tgt = outs[0].strip()
        if len(tgt.split()) <= 0.78 * len(src.split()) and len(src.split()) <= 42:
            add("concise", src, tgt, check_overlap=True, min_overlap=0.42)

    # PAWS -> paraphrase (genuinely different phrasing).
    import pyarrow.parquet as pq
    rng = random.Random(42)
    table = pq.read_table(RAW / "paws_train.parquet").to_pylist()
    rng.shuffle(table)
    n_paws = 0
    for r in table:
        if r.get("label") != 1:
            continue
        s1, s2 = r["sentence1"].strip(), r["sentence2"].strip()
        if has_bad_content(s1) or has_bad_content(s2) or len(s1) > MAX_CHARS or len(s2) > MAX_CHARS or len(s1) < 30:
            continue
        sim = difflib.SequenceMatcher(None, s1.lower(), s2.lower()).ratio()
        ov = content_overlap(s1, s2)
        if 0.35 <= ov <= 0.85 and sim < 0.88:
            add("paraphrase", s1, s2)
            n_paws += 1
            if n_paws >= 6000:
                break

    # Clean real sentences for synthetic grammar/spelling/concise generation.
    clean_sents = load_clean_sentences()
    rng.shuffle(clean_sents)

    # 1) Multi-error grammar corruption (~28,000 examples).
    for i, s in enumerate(clean_sents[:28000]):
        noisy = corrupt_sentence_multi(s, rng)
        if noisy != s:
            add("grammar", noisy, s)

    # 2) Wordy-filler Concise cleanup (~10,000 examples with guaranteed ground truth).
    concise_clean = clean_sents[28000:38000]
    wordy_forms = [
        ("At this point in time, ", lambda x: x[0].lower() + x[1:] if x[0].isalpha() and not x.startswith("I ") else x),
        ("In my personal opinion, I think that ", lambda x: x[0].lower() + x[1:]),
        ("It is important to note that ", lambda x: x[0].lower() + x[1:]),
        ("Due to the fact that ", lambda x: x[0].lower() + x[1:]),
        ("In the event that ", lambda x: x[0].lower() + x[1:]),
        ("I am of the opinion that ", lambda x: x[0].lower() + x[1:]),
    ]
    # Also clean causal transformations ("due to the fact that" -> "because" is grammar rewrite;
    # for pure removal fillers, target drops phrase cleanly).
    removal_fillers = [
        "At this point in time, ",
        "In my personal opinion, I think that ",
        "It is important to note that ",
        "For all intents and purposes, ",
        "I am of the opinion that ",
        "As a matter of fact, ",
        "It goes without saying that ",
        "To be perfectly honest with you, ",
    ]
    idx_f = 0
    for s in concise_clean:
        if len(s) < 35:
            continue
        filler = removal_fillers[idx_f % len(removal_fillers)]
        idx_f += 1
        body = s[0].lower() + s[1:]
        # Keep pronoun 'I' capitalized mid-sentence.
        body = re.sub(r"(?<= )i( |,|\.)", "I", body)
        wordy_src = filler + body
        add("concise", wordy_src, s)
        # Also due to the fact that -> because (high precision substitution).
        if idx_f % 4 == 0 and len(s) > 40:
            wf = "Due to the fact that " + (s[0].lower() + s[1:])
            good_t = "Because " + (s[0].lower() + s[1:])
            # Ensure lowercase 'i' fixed to 'I'
            good_t = re.sub(r"(?<= )i( |,|\.)", "I", good_t)
            wf = re.sub(r"(?<= )i( |,|\.)", "I", wf)
            add("concise", wf, good_t)

    # 3) No-op clean->clean grammar examples (~6% of grammar pool).
    for s in clean_sents[38000:40500]:
        add("grammar", s, s)

    caps = {
        "grammar": 50000,
        "concise": 15000,
        "polish": 10500,
        "paraphrase": 12500,
        "simple": 8500,
        "neutral": 9200,
    }
    capped = {}
    for mode, pairs in buckets.items():
        rng.shuffle(pairs)
        capped[mode] = pairs[:caps[mode]]
    return capped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "data" / "processed"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(123)
    pool = collect_pool()

    train_records, val_records = [], []
    for mode, pairs in pool.items():
        for src, tgt in pairs[:VAL_PER_MODE]:
            val_records.append({"mode": mode, "input": f"{mode}: {src}", "target": tgt})
        for src, tgt in pairs[VAL_PER_MODE:]:
            train_records.append({"mode": mode, "input": f"{mode}: {src}", "target": tgt})

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    ext_gec = []
    with open(RAW / "coedit_val.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["task"] == "gec" and not has_bad_content(r["src"]):
                src = format_sentence(strip_instruction(r["src"]))
                tgt = format_sentence(r["tgt"])
                if len(src) <= MAX_CHARS:
                    ext_gec.append({"input": f"grammar: {src}", "target": tgt})

    for fname, recs in (("train_pairs.jsonl", train_records), ("val_pairs.jsonl", val_records), ("gec_external_val.jsonl", ext_gec)):
        with open(out_dir / fname, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved v2 dataset to {out_dir}")
    for name, records in (("Train", train_records), ("Val", val_records), ("Ext GEC", ext_gec)):
        print(f"  {name}: {len(records):,} -> {dict(Counter(r.get('mode', 'gec') for r in records))}")

    by_mode = defaultdict(list)
    for r in train_records:
        if len(by_mode[r["mode"]]) < 3:
            by_mode[r["mode"]].append(r)
    for mode in MODES:
        print(f"\n--- {mode} examples ---")
        for r in by_mode[mode]:
            print(f"  {r['input'][:130]}\n   ==> {r['target'][:130]}")


if __name__ == "__main__":
    main()
