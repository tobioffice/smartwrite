# SmartWrite ✨

**Local, private grammar checking, multi-mode sentence rewriting, word completion & spell correction — powered by models running on your own GPU.**

SmartWrite brings a *Grammarly + QuillBot + smart autocomplete* experience to **Chrome, Helium, and any Chromium browser** via a Manifest V3 extension — backed by a tiny local Python server on `127.0.0.1`. **Nothing you type ever leaves your computer.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Extension](https://img.shields.io/badge/Chrome%20Extension-Manifest%20V3-purple.svg)](extension/manifest.json)
[![Backend](https://img.shields.io/badge/Backend-PyTorch%20%2B%20T5-orange.svg)](https://pytorch.org)

---

## Screenshots

### Complete the word you're typing — not just the next word
Type `be` after `"she is so"` and SmartWrite predicts **completions of `"be"`** (`beautiful`, `better`, `best`…) ranked by the sentence context, alongside **next-word** predictions.

![Inline word completion](docs/screenshots/extension-inline.png)

### Grammar & spelling fixes with diff preview and per-fix control
Open the panel (`Alt+S` or click the floating **✨ SmartWrite** button) to rewrite in any mode, review red/green diffs, check/uncheck individual fixes, and apply with one click.

![Extension rewrite panel](docs/screenshots/extension-panel.png)

### Built-in browser playground (test without installing the extension)
The server also hosts a local web playground at `http://127.0.0.1:8756/`.

![Playground](docs/screenshots/playground.png)

---

## Features

- **Context-ranked word completion:** typing `"she is so be"` suggests `beautiful` (completing the partial word *in context*), not just what word comes next.
- **Typo & apostrophe spelling fixes:** `beatiful` → `beautiful`, `recieve` → `receive`, `seperate` → `separate`, `im` → `I'm`, `dont` → `don't` — ranked by edit distance, word frequency, and sentence context (~2–25 ms on GPU).
- **Next-word prediction:** from a **from-scratch GPT (~965k parameters)** trained by the author — weights included directly in this repo.
- **6 rewriting modes** powered by a fine-tuned `T5-base` (222.9M parameters):
  | Mode | Prefix | What it does |
  |---|---|---|
  | ✅ **Grammar & Spell** | `grammar:` | Fixes spelling, homophones, grammar, capitalization & punctuation; leaves correct sentences alone |
  | ✨ **Polish / Fluent** | `polish:` | Smooths choppy flow and awkward phrasing |
  | 🔄 **Paraphrase** | `paraphrase:` | Rewords while preserving meaning |
  | ✂️ **Concise** | `concise:` | Makes text shorter and tighter |
  | 📖 **Simple** | `simple:` | Rewrites in plain, easy-to-read English |
  | ⚖️ **Neutral** | `neutral:` | Removes strong bias / opinionated wording |
- **Selection-aware editing:** highlight part of a text box and press `Alt+S` to rewrite just that phrase; otherwise the whole text box is rewritten.
- **Works on real web apps:** supports `<textarea>`, `<input>`, and `contenteditable` editors using native value setters and `input` events (works with React-controlled inputs on Gmail, Reddit, GitHub, etc.). UI uses Shadow DOM so page CSS never breaks it.

---

## Quickstart

### 1. Clone & set up Python environment

Requires Python **3.10+** and `git`.

```bash
git clone https://github.com/tobioffice/smartwrite.git
cd smartwrite

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

Install **PyTorch** for your hardware first (see [pytorch.org](https://pytorch.org)), then install the rest:

```bash
# NVIDIA GPU (CUDA) — or omit for CPU-only
pip install torch

# AMD GPU (ROCm on Linux) — use the ROCm wheel index matching your ROCm version
# pip install torch --index-url https://download.pytorch.org/whl/rocm6.4

pip install -r requirements.txt
```

### 2. Get the rewriting model (choose one)

**Option A — Download the pretrained fine-tuned model (~358 MB, recommended, takes seconds):**
```bash
python download_model.py
```
This downloads the author's fine-tuned `T5-base` from the [`v1.0.0` GitHub Release](https://github.com/tobioffice/smartwrite/releases/tag/v1.0.0), verifies its SHA-256 checksum, and extracts it into `models/rewriter/`.

**Option B — Train it yourself (~10 minutes on a modern GPU):**
```bash
python training/download_data.py
python training/prepare_rewriter_data.py
python training/train_rewriter.py --epochs 2 --batch-size 32 --grad-accum 2 --lr 1e-4
```
See [Training your own rewriter](#training-your-own-rewriter) for details.

*(The ~4 MB from-scratch typing model `models/typing_lm.pt` is already included in the repo — no download or training needed for word completion!)*

### 3. Start the local model server

```bash
python server/app.py --port 8756
```

- Keep this terminal open while using the extension.
- Open **http://127.0.0.1:8756/** in your browser to try the built-in playground immediately.
- CPU-only machine? Add `--device cpu` (works fine, rewrites take ~1–2s instead of ~200ms).

### 4. Load the Chrome / Helium extension

1. Open **`chrome://extensions`** in Chrome, Helium, Brave, Edge, etc. (In Helium, `helium://extensions` also works.)
2. Enable **Developer mode** (top-right toggle).
3. Click **Load unpacked** and select the **`extension/`** folder inside your clone:
   ```
   /path/to/smartwrite/extension
   ```
4. *(Optional)* Pin **SmartWrite** in your browser toolbar (puzzle-piece icon → pin) to access settings and connection status.

---

## Using the extension

Click inside any text box on a normal website (not `chrome://` pages or the Chrome Web Store):

| Action | Shortcut / Control |
|---|---|
| Accept highlighted suggestion | **`Tab`** (toggleable in toolbar popup settings) |
| Move between suggestions (spelling / completions / next word) | **`↓` / `↑`** |
| Jump to suggestion 1–5 | **`Alt+1`** – **`Alt+5`** |
| Dismiss suggestion popup | **`Esc`** |
| Open rewrite panel for current text box | **`Alt+S`** or click floating **✨ SmartWrite** button |
| Close rewrite panel | **`Esc`** or click `×` |
| Apply individual fixes | Check/uncheck fixes → **Apply checked fixes** |

> **Testing on a local `.html` file?** Chromium disables extension content scripts on `file://` URLs by default. Enable **"Allow access to file URLs"** under `chrome://extensions` → SmartWrite → Details.

---

## How it works

SmartWrite combines **two complementary model engines** inside one local Python process:

```
Chrome / Helium Extension                    Local Python Server (127.0.0.1:8756)
┌────────────────────────────┐               ┌──────────────────────────────────────┐
│ content.js                 │   messages    │ app.py (stdlib ThreadingHTTPServer)  │
│  • Inline Shadow-DOM popup │ ────────────► │  ├─ TypingAssistant (~4 ms)          │
│  • ✨ Rewrite panel        │  background.js│  │   • TinyGPT (964,896 params,       │
│ popup.html / popup.js      │  service      │  │     from scratch) → context probs  │
└────────────────────────────┘  worker fetch └  │   • wordfreq 57k-word dictionary   │
                                                │     → edit-distance spell check     │
                                                │  └─ Rewriter (T5-base, 222.9M)       │
                                                │      fine-tuned on 6 task prefixes  │
                                                │      → sentence + word-level diff   │
                                                └──────────────────────────────────────┘
```

- **Why two models?**
  - **Word completion & spell checking** need millisecond latency on every keystroke. Our tiny from-scratch GPT computes context probabilities in ~3 ms, combined with a 57k-word frequency dictionary and Damerau–Levenshtein edit distance. Prefix completions filter the model's next-token distribution to tokens extending your partial word — so `"beautiful"` is predicted for `"be"` based on context rather than by string rules.
  - **Sentence rewriting** needs real English fluency. Starting from random weights on a single consumer GPU would produce broken grammar, so we **fine-tune pretrained `google-t5/t5-base`** (Apache-2.0) on ~101k clean task-prefixed editing pairs with our own PyTorch training loop.

### Measured performance (AMD RX 9070 XT 16 GB)
- **Grammar & spelling error reduction:** **~76%** character-edit error reduction on a held-out set of realistic multi-error typing sentences; **0.772 token-F1** on an untouched external CoEdIT GEC validation slice.
- **Latency:** ~2–25 ms for inline word/spell predictions; ~170–260 ms per sentence rewrite (`num_beams=3`, bf16 on GPU).

---

## Training your own rewriter

All training code is plain PyTorch (no `Trainer` black box).

### Dataset sources
`training/download_data.py` downloads public datasets directly (no HuggingFace login required):
- **Grammarly CoEdIT** (`grammarly/coedit`, Apache-2.0) — grammar (`gec`), paraphrase, simplification, coherence, clarity, neutralize.
- **PAWS** (`google-research-datasets/paws`, CC-BY-4.0) — paraphrase pairs.
- **MSR Text Compression** via Super-NaturalInstructions `task1340` (Apache-2.0).

`training/prepare_rewriter_data.py` builds a deduplicated, balanced mixture (`data/processed/`) and augments `grammar:` with **multi-error synthetic corruptions** (1–3 simultaneous spelling/homophone/verb-agreement/apostrophe errors per clean sentence, plus ~6% clean no-op examples so the model doesn't rewrite correct text).

### Fine-tuning
```bash
# 1. Download raw datasets (~30 MB total)
python training/download_data.py

# 2. Build cleaned, balanced train/val splits (~101k train pairs, 2.4k val)
python training/prepare_rewriter_data.py

# 3. Fine-tune T5-base (~8–10 minutes on RX 9070 XT; longer on CPU/other GPUs)
python training/train_rewriter.py \
  --epochs 2 --batch-size 32 --grad-accum 2 --lr 1e-4 \
  --data-dir data/processed --out-dir models/rewriter
```
The script uses bf16 autocast on GPU, length-grouped batching, cosine LR with warmup, AdamW, gradient clipping, and saves the checkpoint with the lowest validation loss. It also prints qualitative mode previews and evaluates an untouched external CoEdIT GEC benchmark at the end.

### Extending or adding modes
1. Add examples mapped to your new prefix in `training/prepare_rewriter_data.py` (e.g., `formal: ...`).
2. Add the prefix and UI label to `MODES` and `mode_decoding` in `server/rewriter.py`.
3. Fine-tune and restart `server/app.py` — the extension dynamically loads the mode list from `/api/status`!

---

## Privacy & Security

- The server binds to **`127.0.0.1` (localhost)** by default — it is **not exposed to your local network**.
- All inference runs locally via PyTorch. There is **no telemetry, no analytics, and no cloud API calls** from the extension or server.
- The extension's `host_permissions` are restricted to `http://127.0.0.1:8756/*` and `http://localhost:8756/*`. Content scripts run on `<all_urls>` only to offer suggestions in text boxes; page text is sent **only** to your local server.
- Password fields (`<input type="password">`), read-only inputs, and disabled inputs are explicitly excluded in `content.js`.

---

## Honest limitations

- A 223M-parameter local rewriting model is much smaller than frontier cloud LLMs. It corrects most everyday typos and grammar slips well, but occasionally misses subtle idioms (e.g., `"should of"` can slip through) or makes conservative edits.
- `Concise` typically shortens text by ~15–25% per pass; running it again on the result tightens it further.
- The from-scratch inline LM knows a 4,096-token vocabulary; the spelling/prefix engine augments it with a 57k-word dictionary so most everyday words still complete.
- Content scripts cannot run on browser-internal pages (`chrome://`, `edge://`), the Chrome Web Store, or `file://` URLs unless enabled.

---

## Project structure

```
smartwrite/
├── download_model.py               # Downloads pretrained rewriter from GitHub Releases (SHA-256 verified)
├── requirements.txt
├── LICENSE                         # MIT
├── models/
│   ├── typing_lm.pt                # From-scratch ~965k-param GPT weights (~4 MB, tracked)
│   ├── typing_vocab.json
│   └── README.md                   # Explains where models/rewriter/ comes from
├── server/
│   ├── app.py                      # Local HTTP server + CORS/OPTIONS + playground host
│   ├── typing_assistant.py         # Prefix completion + spell correction + next-word engine
│   ├── rewriter.py                # T5 inference (per-mode decoding) + word-level diff & edit offsets
│   ├── model.py / config.py        # From-scratch TinyGPT architecture
│   ├── tokenizer.py                # From-scratch word-level tokenizer
│   └── playground.html             # Browser playground at http://127.0.0.1:8756/
├── training/
│   ├── download_data.py            # Fetches public datasets (CoEdIT, PAWS, MSR compression)
│   ├── prepare_rewriter_data.py    # Cleans, balances & augments the multi-mode dataset
│   └── train_rewriter.py           # Pure PyTorch fine-tuning loop for T5-base
├── extension/                      # Chrome / Helium Manifest V3 extension
│   ├── manifest.json
│   ├── background.js               # Service-worker API proxy (avoids CORS / CSP / PNA blocks)
│   ├── content.js                  # Inline dropdown + rewrite panel (Shadow DOM, React-safe edits)
│   ├── popup.html / popup.js       # Toolbar popup & settings
│   └── icon16.png / icon48.png / icon128.png
└── docs/screenshots/               # Screenshots used in this README
```

---

## License & acknowledgements

- **Code & from-scratch typing weights:** released under the [MIT License](LICENSE).
- **Rewriter base model:** [`google-t5/t5-base`](https://huggingface.co/google-t5/t5-base) by Google (Apache-2.0).
- **Training datasets** (not redistributed in this git repo; fetched by `training/download_data.py`):
  - `grammarly/coedit` — Apache-2.0
  - `google-research-datasets/paws` — CC-BY-4.0
  - Super-NaturalInstructions `task1340` (MSR Text Compression) — Apache-2.0
  - `wordfreq` — MIT / CC-BY-SA data attributions (see `wordfreq` package)
