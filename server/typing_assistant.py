"""Inline typing assistant: word-prefix completion + spell checking + next-word prediction.

Uses:
  1. Our from-scratch ~1M parameter GPT (models/typing_lm.pt) for context probabilities.
  2. wordfreq's top-50k English vocabulary for spelling validity and prefix candidates.

Three distinct prediction behaviors:
  - Word completion: user typed "be" -> predicts extensions of "be" ("beautiful", "because",
    "before", "better", "being") ranked by how likely each is AFTER the words before "be".
  - Spell fix: user typed "beatiful" (not a common word) -> suggests "beautiful" first,
    scored by both spelling distance and sentence context.
  - Next word: predicts the word that comes AFTER the current text.
"""

import bisect
import math
import re
from functools import lru_cache

import torch
import torch.nn.functional as F
from wordfreq import top_n_list, zipf_frequency

from config import ModelConfig
from model import TinyGPT
from tokenizer import WordTokenizer

# Well-known typos that sometimes appear in web-scraped frequency lists.
COMMON_TYPOS = {
    "teh", "adn", "recieve", "recieved", "seperate", "definately", "occured", "wierd",
    "tommorow", "freind", "freinds", "beleive", "beleived", "beatiful", "becuase", "peopel",
    "realy", "somthing", "thaught", "abotu", "woudl", "coudl", "shoudl", "wiht", "taht",
    "ahve", "tehy", "wnat", "ned", "tiem", "wrok", "thnaks", "goign", "youre", "dont",
}


def _zf(word: str) -> float:
    return zipf_frequency(word, "en")


zf_cached = lru_cache(maxsize=250_000)(_zf)


@lru_cache(maxsize=120_000)
def damerau_levenshtein(a: str, b: str) -> int:
    """Edit distance where insertion, deletion, substitution, and adjacent transposition each cost 1."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > 3:
        return abs(la - lb) + 2
    # Two-row DP with transposition support (restricted Damerau-Levenshtein / optimal string alignment).
    prev_prev = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            val = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, prev_prev[j - 2] + 1)
            cur[j] = val
        prev_prev, prev = prev, cur
    return prev[lb]


# Shorthand typos missing apostrophes -> exact contraction fix (put first when matched).
SHORTHAND_FIX = {
    "im": "I'm", "dont": "don't", "cant": "can't", "wont": "won't", "isnt": "isn't",
    "doesnt": "doesn't", "didnt": "didn't", "couldnt": "couldn't", "wouldnt": "wouldn't",
    "shouldnt": "shouldn't", "wasnt": "wasn't", "werent": "weren't", "hasnt": "hasn't",
    "havent": "haven't", "hadnt": "hadn't", "mustnt": "mustn't",
    "youre": "you're", "theyre": "they're", "weve": "we've", "ive": "I've", "youve": "you've",
}


def match_case(word: str, template: str) -> str:
    # English pronoun "I" and its contractions are always capitalized.
    if word.lower() in ("i", "i'm", "i've", "i'll", "i'd"):
        word = "I" + word[1:]
    if not template:
        return word
    if word.startswith("I") and len(word) <= 3 and word.lower().startswith("i"):
        return word
    if len(template) > 1 and template.isupper() and "'" not in word:
        return word.upper()
    if template[0].isupper() and not word.startswith("I"):
        return word[:1].upper() + word[1:]
    return word


class TypingAssistant:
    def __init__(self, checkpoint_path, device: str = "auto"):
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        cfg = ModelConfig.from_dict(ckpt["model_config"])
        cfg.dropout = 0.0
        self.cfg = cfg
        self.tokenizer = WordTokenizer(itos=ckpt["itos"])
        self.model = TinyGPT(cfg)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()

        # LM word -> token id maps (space-prefixed for mid-sentence, bare for sentence start).
        self.id_space = {}
        self.id_nospace = {}
        for i in self.tokenizer.word_token_ids():
            t = self.tokenizer.itos[i]
            w = t.strip()
            if t.startswith(" "):
                self.id_space.setdefault(w, i)
            else:
                self.id_nospace.setdefault(w, i)
        self.word_ids_tensor = torch.tensor(self.tokenizer.word_token_ids(), dtype=torch.long, device=self.device)

        # English word list for prefix completion and spell checking.
        raw_top = top_n_list("en", 60000)
        words = set()
        for w in raw_top:
            wl = w.lower()
            if 2 <= len(wl) <= 24 and wl.isascii() and wl.isalpha():
                words.add(wl)
        # Also include multi-char LM vocab words that are real enough.
        self.sorted_words = sorted(words)
        self.common_words = {w for w in self.sorted_words if zf_cached(w) >= 3.0}
        print(f"TypingAssistant ready: {len(self.sorted_words):,} English words indexed, {self.tokenizer.vocab_size} LM tokens on {self.device}", flush=True)

    def _lm_probs(self, context_text: str):
        ctx = context_text.rstrip()
        ids = self.tokenizer.encode(ctx)
        seq = ([self.tokenizer.bos_id] + ids)[-self.cfg.block_size:]
        x = torch.tensor([seq], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits, _ = self.model(x)
            probs = F.softmax(logits[0, -1].float(), dim=-1)
        return probs

    def _lm_prob_for_word(self, word: str, probs, ctx_nonempty: bool) -> float:
        if ctx_nonempty:
            tid = self.id_space.get(word) or self.id_nospace.get(word)
        else:
            tid = self.id_nospace.get(word) or self.id_space.get(word)
        if tid is None:
            return None
        return float(probs[tid].item())

    def _edits1(self, word: str):
        letters = "abcdefghijklmnopqrstuvwxyz"
        splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        deletes = [L + R[1:] for L, R in splits if R]
        transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
        replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
        inserts = [L + c + R for L, R in splits for c in letters]
        return set(deletes + transposes + replaces + inserts)

    def _spell_candidates(self, word: str):
        w = word.lower()
        e1 = self._edits1(w)
        found = {c for c in e1 if c != w and (c in self.common_words or c in self.id_space or c in self.id_nospace) and zf_cached(c) >= 2.9}
        if len(found) < 3 and 3 <= len(w) <= 13:
            # Only expand to edit-2 when edit-1 didn't find good options (keeps per-keystroke latency tiny).
            for e in e1:
                for c in self._edits1(e):
                    if c in self.common_words and zf_cached(c) >= 3.6:
                        found.add(c)
        return found

    def complete(self, text: str, cursor: int = None, top_k: int = 5) -> dict:
        import time
        t0 = time.time()
        if cursor is None:
            cursor = len(text)
        cursor = max(0, min(cursor, len(text)))
        before = text[:cursor]
        after = text[cursor:]

        m = re.search(r"[A-Za-z']+$", before)
        if m and m.group(0).strip("'"):
            cur = m.group(0)
            replace_start = cursor - len(cur)
        else:
            cur = ""
            replace_start = cursor
        replace_end = cursor
        context_before = before[:replace_start]
        ctx_nonempty = bool(context_before.strip())

        # Compute trailing space rule for inserted completions.
        def suffix_space(replacement: str):
            if not after:
                return replacement + " "
            if after[0].isspace() or after[0] in ".,!?;:)":
                return replacement
            return replacement + " "

        # Compute context-before-partial-word LM probabilities at most once.
        probs_ctx = self._lm_probs(context_before) if cur else None

        # 1) Spell checking on current partial word.
        spelling = []
        is_typo = False
        cur_l = cur.lower().strip("'")
        is_acronym = cur.isupper() and len(cur) >= 2
        if cur_l and len(cur_l) >= 2 and not is_acronym:
            zipf_cur = zf_cached(cur_l)
            if cur_l in COMMON_TYPOS or zipf_cur < 2.7:
                is_typo = True
                cand_words = self._spell_candidates(cur_l)
                scored = []
                for cw in cand_words:
                    d_dl = damerau_levenshtein(cur_l, cw)
                    p_lm = self._lm_prob_for_word(cw, probs_ctx, ctx_nonempty)
                    zf = max(zf_cached(cw), 1.0)
                    # Strong priority for fewest spelling edits, then frequency, then sentence context.
                    prior_score = math.log(zf)
                    if not ctx_nonempty:
                        # No sentence context yet: spelling closeness + word frequency dominate.
                        score = -4.0 * d_dl + 1.1 * prior_score
                    else:
                        # Context acts as a bounded tie-breaker (range ~0.8 pts) so it never
                        # overrides edit distance or penalizes words outside the 4k LM vocab.
                        ctx_score = math.log(p_lm + 1e-3) if p_lm is not None else math.log(2e-3)
                        score = -3.5 * d_dl + 0.9 * prior_score + 0.2 * ctx_score
                    # Slight bonus for matching first letter (people rarely mistype word initials).
                    if cw[0] == cur_l[0]:
                        score += 0.35
                    scored.append((score, cw))
                scored.sort(reverse=True)
                seen_words = set()
                for _, cw in scored[:5]:
                    out_w = match_case(cw, cur)
                    if out_w.lower() in seen_words:
                        continue
                    seen_words.add(out_w.lower())
                    spelling.append({
                        "word": out_w,
                        "insert": suffix_space(out_w),
                        "kind": "spell_fix",
                    })
                    if len(spelling) >= 4:
                        break

        # Exact missing-apostrophe shorthand fixes take priority ("im" -> "I'm", "dont" -> "don't").
        if cur_l in SHORTHAND_FIX:
            fix_w = SHORTHAND_FIX[cur_l]
            fix_w = match_case(fix_w, cur) if fix_w != "I'm" or cur[0].isupper() else fix_w
            ins = suffix_space(fix_w)
            spelling = [s for s in spelling if s["word"].lower() != fix_w.lower()]
            spelling.insert(0, {"word": fix_w, "insert": ins, "kind": "spell_fix"})
            is_typo = True
            spelling = spelling[:4]

        # 2) Word-prefix completions ("be" -> beautiful, because, before...).
        word_completions = []
        if cur and len(cur) >= 1 and cur_l:
            if probs_ctx is None:
                probs_ctx = self._lm_probs(context_before)

            lo = bisect.bisect_left(self.sorted_words, cur_l)
            hi = lo
            while hi < len(self.sorted_words) and self.sorted_words[hi].startswith(cur_l):
                hi += 1
            candidates = [w for w in self.sorted_words[lo:hi] if w != cur_l and w not in COMMON_TYPOS]

            # Score candidates by context LM probability (fallback to frequency prior for OOV words).
            scored = []
            raw_ps = []
            for w in candidates:
                p_lm = self._lm_prob_for_word(w, probs_ctx, ctx_nonempty)
                if p_lm is not None:
                    score_p = p_lm
                    raw_ps.append(p_lm)
                else:
                    # Words outside LM's 4k vocab get a small smoothed prior score.
                    score_p = 0.0004 * (10 ** (zf_cached(w) - 5.5))
                scored.append((score_p, w))
            scored.sort(key=lambda x: x[0], reverse=True)

            # Compute share among prefix candidates present in LM for intuitive percentages.
            total_matching_mass = sum(s for s, _ in scored) or 1.0
            for score_p, w in scored[:top_k]:
                out_w = match_case(w, cur)
                share = score_p / total_matching_mass
                word_completions.append({
                    "word": out_w,
                    "insert": suffix_space(out_w),
                    "prob": float(share),
                    "kind": "word_completion",
                })

        # 3) Next-word suggestions (when cursor is after a space, or current word is complete & not a typo).
        next_words = []
        if not is_typo and (cur == "" or zf_cached(cur_l) >= 3.5 or cur_l in self.id_space):
            probs_next = self._lm_probs(before)
            wp = probs_next[self.word_ids_tensor]
            top_p, top_i = torch.topk(wp, k=min(top_k, len(wp)))
            for p, idx_in_list in zip(top_p.tolist(), top_i.tolist()):
                tid = int(self.word_ids_tensor[idx_in_list].item())
                w = self.tokenizer.itos[tid].strip()
                # For next word, insertion happens at `cursor` (no partial word replacement).
                lead = " " if (before and not before[-1].isspace()) else ""
                ins = lead + match_case(w, "A" if self._at_sentence_start(before) else "a")
                if not after or (not after[0].isspace() and after[0].isalnum()):
                    ins += " "
                next_words.append({
                    "word": ins.strip(),
                    "insert": ins,
                    "prob": float(p),
                    "kind": "next_word",
                })

        # Build a primary list shown in the inline dropdown:
        # - Typo or short partial word ("be", "bea", "beatiful"): word completions / spell fixes lead.
        # - Complete common word of 4+ letters ("should", "house"): next words lead, extensions follow.
        primary = []
        complete_common_word = (not is_typo and len(cur_l) >= 4 and zf_cached(cur_l) >= 5.0)
        if spelling:
            primary.extend(spelling[:3])
        if word_completions and not complete_common_word:
            n_comp = top_k - len(primary) if spelling else top_k
            primary.extend(word_completions[:max(1, min(n_comp, len(word_completions)))])
        if next_words and len(primary) < top_k:
            primary.extend(next_words[:top_k - len(primary)])
        if word_completions and complete_common_word and len(primary) < top_k + 3:
            primary.extend(word_completions[:4])
            primary = primary[:top_k]

        return {
            "current_word": cur,
            "is_typo": is_typo,
            "replace_start": replace_start,
            "replace_end": replace_end,
            "cursor": cursor,
            "spelling": spelling,
            "word_completions": word_completions,
            "next_words": next_words,
            "suggestions": primary,
            "latency_ms": round((time.time() - t0) * 1000, 2),
        }

    def _at_sentence_start(self, before: str) -> bool:
        s = before.rstrip()
        return (not s) or s.endswith((".", "!", "?", "\n"))
