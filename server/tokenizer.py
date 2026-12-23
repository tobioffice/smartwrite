"""A simple word-level tokenizer built from scratch (no external libraries).

Why word-level?
  You asked for a model that predicts the *next words* you type. With a word-level
  tokenizer, each token is basically a whole word (with its leading space attached),
  a punctuation mark, a number, or a newline.

  Examples of tokens:
      "hello"   -> "hello"
      " world"  -> " world"   (the leading space belongs to the token!)
      "don't"   -> "don't"
      ","       -> ","
      "\\n"     -> "\\n"

  Because every token keeps its own leading space, decoding is as simple as
  joining the token strings back together with ""!
"""

import json
import re
from collections import Counter
from pathlib import Path

PAD_TOKEN = "<pad>"   # id 0 - used to pad batches (we ignore its loss)
UNK_TOKEN = "<unk>"   # id 1 - any rare word not in our vocabulary
BOS_TOKEN = "<bos>"   # id 2 - "beginning of document/story" marker
EOS_TOKEN = "<eos>"   # id 3 - "end of document/story" marker

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]

# Matches (in order):
#   \n                     -> a newline
#    ?[a-z]+(?:'[a-z]+)?   -> an optional space + letters (plus optional 's / n't style apostrophe)
#    ?\d+                  -> an optional space + a number
#    ?[^\w\s]              -> an optional space + a punctuation/symbol character
TOKEN_PATTERN = re.compile(
    r"\n| ?[a-z]+(?:'[a-z]+)?| ?\d+| ?[^\w\s]",
    flags=re.ASCII,
)

# Matches clean human-readable words we want to show as suggestions in the UI.
WORD_TOKEN_PATTERN = re.compile(r"^ ?[a-z]+(?:'[a-z]+)?$", flags=re.ASCII)


def normalize_text(text: str) -> str:
    """Lowercase and standardize punctuation/spacing so similar words share tokens."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    # Collapse runs of spaces/tabs into a single space (keep newlines intact).
    text = re.sub(r"[^\S\n]+", " ", text)
    # Attach punctuation directly to the preceding word ("word ," -> "word,")
    # so commas/periods are single consistent tokens like "," and ".".
    text = re.sub(r" +([,.!?;:])", r"\1", text)
    # Standardize spaced contractions from corpora ("don ' t", "can 't", "i 'm")
    # into clean contractions ("don't", "can't", "i'm").
    text = re.sub(r"\s*'\s*(s|t|m|d|ll|re|ve)\b", r"'\1", text)
    text = text.lower()
    return text


class WordTokenizer:
    def __init__(self, itos=None):
        # itos = index -> token list. We pad it to a nice multiple of 64 so the
        # model's embedding table has a clean, GPU-friendly size (4096).
        self.itos = list(itos) if itos is not None else list(SPECIAL_TOKENS)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self._word_ids = None

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS_TOKEN]

    def is_word_id(self, idx: int) -> bool:
        tok = self.itos[idx]
        return bool(WORD_TOKEN_PATTERN.match(tok))

    def word_token_ids(self):
        """Cached list of token IDs that are clean words (for next-word suggestions)."""
        if self._word_ids is None:
            import numpy as np
            self._word_ids = [i for i in range(self.vocab_size) if self.is_word_id(i)]
        return self._word_ids

    def build_vocab(self, texts, max_vocab: int = 4096, seed_tokens=None):
        """Count token frequencies across `texts` and keep the most frequent ones.

        `seed_tokens` is an optional list of everyday chat words we always want in the
        vocabulary (so typing "hey" or "lol" never becomes <unk>).
        """
        counts = Counter()
        for text in texts:
            tokens = TOKEN_PATTERN.findall(normalize_text(text))
            counts.update(tokens)

        # Sort by frequency (ties broken alphabetically for reproducibility).
        most_common = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

        vocab = list(SPECIAL_TOKENS)
        seen = set(SPECIAL_TOKENS)

        # Reserve slots for seed tokens first (if they appear in training text).
        for tok in (seed_tokens or []):
            if tok not in seen and counts.get(tok, 0) > 0 and len(vocab) < max_vocab:
                vocab.append(tok)
                seen.add(tok)

        for tok, _ in most_common:
            if tok in seen:
                continue
            vocab.append(tok)
            seen.add(tok)
            if len(vocab) >= max_vocab:
                break

        # Pad vocab up to a multiple of 64 with unused placeholder tokens.
        # (They never appear in training data, so the model gives them ~0 probability.)
        while len(vocab) % 64 != 0:
            vocab.append(f"<unused_{len(vocab)}>")

        self.itos = vocab
        self.stoi = {tok: i for i, tok in enumerate(vocab)}
        self._word_ids = None
        return self

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False):
        norm = normalize_text(text)
        tokens = TOKEN_PATTERN.findall(norm)
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        unk = self.stoi.get(UNK_TOKEN, 1)
        for tok in tokens:
            ids.append(self.stoi.get(tok, unk))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            tok = self.itos[int(i)]
            if tok.startswith("<") and tok.endswith(">"):
                # Skip special tokens like <pad>, <unk>, <bos>, <eos> in readable text.
                if tok in SPECIAL_TOKENS:
                    out.append(" ")
                continue
            if out and out[-1].endswith(" ") and tok.startswith(" "):
                tok = tok.lstrip(" ")
            out.append(tok)
        return "".join(out)

    def clean_join(self, prefix_text: str, token_ids) -> str:
        """Append decoded tokens to raw user text without doubling spaces."""
        suffix = self.decode(token_ids)
        if prefix_text.endswith(" ") and suffix.startswith(" "):
            suffix = suffix.lstrip(" ")
        return prefix_text + suffix

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.itos}, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(itos=data["itos"])
