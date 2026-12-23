"""SmartWrite local model server — powers the Chrome/Helium extension and playground page.

Run:
    python server/app.py --port 8756

Endpoints (all support CORS + OPTIONS preflight so browser extensions work smoothly):
  GET  /                   -> Interactive playground web page
  GET  /api/status         -> Model & GPU status
  POST /api/complete       -> {text, cursor, top_k} -> word completions, spell fixes, next words
  POST /api/rewrite        -> {text, mode, num_beams} -> rewritten sentence + word-level diff + edits
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from typing_assistant import TypingAssistant
from rewriter import MODES, Rewriter

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REWRITER_DIR = MODELS_DIR / "rewriter"


class ModelHub:
    def __init__(self, device: str = "auto"):
        self.device = device
        self.typing = TypingAssistant(MODELS_DIR / "typing_lm.pt", device=device)
        self.typing_lock = threading.Lock()
        self.rewriter = None
        self.rewriter_lock = threading.Lock()
        self._rewriter_mtime = None
        self.try_load_rewriter(force=True)

    def _model_files_ready(self):
        sf = REWRITER_DIR / "model.safetensors"
        tok = REWRITER_DIR / "tokenizer.json"
        if not (sf.exists() and tok.exists()):
            return None
        # Avoid reading files mid-save during training: require mtime stable for >= 6 seconds.
        mtime = max(sf.stat().st_mtime, tok.stat().st_mtime)
        if time.time() - mtime < 6:
            return None
        return mtime

    def try_load_rewriter(self, force=False):
        mtime = self._model_files_ready()
        if mtime is None:
            return False
        with self.rewriter_lock:
            if not force and self.rewriter is not None and self._rewriter_mtime == mtime:
                return True
            try:
                print(f"Loading T5 rewriter from {REWRITER_DIR} ...", flush=True)
                rw = Rewriter(REWRITER_DIR, device=self.device)
                self.rewriter = rw
                self._rewriter_mtime = mtime
                print(f"T5 rewriter loaded! ({rw.param_count:,} parameters)", flush=True)
                return True
            except Exception as e:
                print(f"Rewriter load skipped (will retry): {e}", flush=True)
                return False

    def status(self):
        with self.typing_lock:
            self.try_load_rewriter(force=False)
        with self.rewriter_lock:
            rw_ready = self.rewriter is not None
            rw_params = self.rewriter.param_count if rw_ready else None
        return {
            "ok": True,
            "device": self.typing.device,
            "gpu": torch.cuda.get_device_name(0) if self.typing.device == "cuda" else "CPU",
            "typing_lm": {
                "ready": True,
                "param_count": int(self.typing.model.num_parameters()),
                "description": "From-scratch GPT (word completion + next-word) + spell engine",
            },
            "rewriter": {
                "ready": rw_ready,
                "param_count": rw_params,
                "modes": [{"id": k, **v} for k, v in MODES.items()],
                "description": "Fine-tuned T5-base grammar checker & sentence rewriter",
            },
        }


class Handler(BaseHTTPRequestHandler):
    hub: ModelHub = None

    def log_message(self, fmt, *args):
        pass  # Quiet console; errors still surface via responses.

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Requested-With")
        self.send_header("Access-Control-Max-Age", "86400")

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/index.html"):
            html_path = Path(__file__).resolve().parent / "playground.html"
            body = html_path.read_bytes()
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/api/status") or self.path.startswith("/health"):
            self._send_json(self.hub.status())
        else:
            self._send_json({"error": "not found"}, status=404)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

            if self.path == "/api/complete":
                text = payload.get("text", "")
                cursor = payload.get("cursor")
                top_k = int(payload.get("top_k", 5))
                with self.hub.typing_lock:
                    res = self.hub.typing.complete(text, cursor=cursor, top_k=top_k)
                self._send_json(res)

            elif self.path == "/api/rewrite":
                self.hub.try_load_rewriter(force=False)
                with self.hub.rewriter_lock:
                    if self.hub.rewriter is None:
                        self._send_json({
                            "error": "rewriter_not_ready",
                            "message": "The grammar/rewrite model is still training or has not been saved yet. Word completion works now; rewriting will be available as soon as training finishes."
                        }, status=503)
                        return
                    text = payload.get("text", "")
                    mode = payload.get("mode", "grammar")
                    beams = int(payload.get("num_beams", 3))
                    res = self.hub.rewriter.rewrite(text, mode=mode, num_beams=beams)
                self._send_json(res)
            else:
                self._send_json({"error": "not found"}, status=404)
        except Exception as e:
            self._send_json({"error": str(e)}, status=500)


def main():
    parser = argparse.ArgumentParser(description="SmartWrite local server")
    parser.add_argument("--port", type=int, default=8756)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    hub = ModelHub(device=args.device)
    Handler.hub = hub

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"\n  ✦ SmartWrite server listening at http://{args.host}:{args.port}", flush=True)
    print(f"  ✦ Playground: http://{args.host}:{args.port}/", flush=True)
    print(f"  ✦ Rewriter ready: {hub.rewriter is not None} (auto-loads when training checkpoint stabilizes)\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
