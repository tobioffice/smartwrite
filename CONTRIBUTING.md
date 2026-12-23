# Contributing to SmartWrite

Thanks for wanting to improve SmartWrite!

## Ground rules
- Keep it **private and local-first**. The server must bind to `127.0.0.1` by default, and the extension must never send text to any external endpoint.
- Do **not** commit model weights larger than a few MB, downloaded datasets (`data/raw/`, `data/processed/`), virtual environments (`.venv`), or logs. Large pretrained weights belong on GitHub Releases with `download_model.py` updated accordingly.

## Running from source
1. Follow the [Quickstart](README.md#quickstart) in README.md to run the server and load `extension/` unpacked.
2. When iterating on Python server code, restart `server/app.py`. Better checkpoints saved into `models/rewriter/` are auto-detected once their files stop changing for 6 seconds.
3. When iterating on extension JS/HTML, click the reload icon on `chrome://extensions` for SmartWrite and refresh open web pages.

## Suggesting improvements
- Bug reports: include browser name/version (Chrome, Helium, etc.), the kind of text box (`textarea`, `input`, `contenteditable`), console errors if any, and whether `curl http://127.0.0.1:8756/api/status` responds.
- New rewriting modes: train/evaluate the mode, add its prefix to `server/rewriter.py` (`MODES` and `mode_decoding`), and include before/after examples in your PR.
