#!/usr/bin/env python3
"""Download the pretrained SmartWrite rewriter (fine-tuned T5-base) from GitHub Releases.

Usage:
    python download_model.py

What it does:
  1. Downloads smartwrite-rewriter-bf16.tar.gz (~358 MB) from the v1.0.0 GitHub Release.
  2. Verifies the SHA-256 checksum so you know the file wasn't corrupted in transit.
  3. Safely extracts it into models/rewriter/.

You can also download the .tar.gz manually (browser, wget, curl) and run:
    python download_model.py --local-archive /path/to/smartwrite-rewriter-bf16.tar.gz
"""

import argparse
import hashlib
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_URL = "https://github.com/tobioffice/smartwrite/releases/download/v1.0.0/smartwrite-rewriter-bf16.tar.gz"
EXPECTED_SHA256 = "10415e543175f43a89ec3b101fb41b6a658fd6a1e96332b983dace598b05bb6e"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_progress(url: str, dest: Path):
    print(f"Downloading from:\n  {url}\n")
    req = urllib.request.Request(url, headers={"User-Agent": "SmartWrite-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        next_pct = 0
        with open(dest, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total:
                    pct = int(done * 100 / total)
                    if pct >= next_pct:
                        print(f"\r  Progress: {pct:3d}% ({done / 1e6:.1f} / {total / 1e6:.1f} MB)", end="", flush=True)
                        next_pct = pct + 5
        print()


def extract_safely(tar_path: Path, target_dir: Path):
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = (resolved_target / member.name).resolve()
            if not str(member_path).startswith(str(resolved_target)):
                raise RuntimeError(f"Unsafe path in archive: {member.name}")
        tf.extractall(resolved_target)


def main():
    parser = argparse.ArgumentParser(description="Download pretrained SmartWrite rewriter weights.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Custom release URL")
    parser.add_argument("--sha256", default=EXPECTED_SHA256, help="Expected SHA256 (only checked for default URL)")
    parser.add_argument("--local-archive", type=str, default=None, help="Use an already-downloaded .tar.gz file")
    parser.add_argument("--force", action="store_true", help="Re-extract even if models/rewriter exists")
    args = parser.parse_args()

    target_model_dir = ROOT / "models" / "rewriter"
    if target_model_dir.exists() and (target_model_dir / "model.safetensors").exists() and not args.force:
        print(f"Model already present at {target_model_dir} (use --force to overwrite).")
        return

    with tempfile.TemporaryDirectory(prefix="smartwrite_dl_") as tmp:
        tar_path = Path(args.local_archive).resolve() if args.local_archive else Path(tmp) / "smartwrite-rewriter-bf16.tar.gz"
        if not args.local_archive:
            try:
                download_with_progress(args.url, tar_path)
            except Exception as e:
                print(f"\nDownload failed: {e}", file=sys.stderr)
                print("Tip: you can also download the asset manually from the GitHub Releases page and run:", file=sys.stderr)
                print("  python download_model.py --local-archive /path/to/smartwrite-rewriter-bf16.tar.gz", file=sys.stderr)
                sys.exit(1)

        if not args.local_archive and args.sha256:
            print("Verifying SHA-256 checksum...", flush=True)
            digest = sha256_of(tar_path)
            if digest != args.sha256:
                print(f"Checksum mismatch! Expected {args.sha256}, got {digest}", file=sys.stderr)
                sys.exit(1)
            print("Checksum verified ✓")

        print(f"Extracting into {target_model_dir.parent} ...", flush=True)
        extract_safely(tar_path, target_model_dir.parent)

    if not (target_model_dir / "model.safetensors").exists():
        print("Extraction finished but model.safetensors not found — archive layout may be wrong.", file=sys.stderr)
        sys.exit(1)

    print(f"\nDone! Pretrained rewriter is ready in {target_model_dir}")
    print("Next step: start the local server with:")
    print("  python server/app.py --port 8756")


if __name__ == "__main__":
    main()
