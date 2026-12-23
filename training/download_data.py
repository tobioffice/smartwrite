"""Download the public datasets used to fine-tune the SmartWrite rewriter.

All datasets are public and downloaded directly (no HuggingFace account needed):

  1. grammarly/coedit           (Apache-2.0) - instruction-based text editing pairs
     https://huggingface.co/datasets/grammarly/coedit
  2. google-research-datasets/paws (CC-BY-4.0) - adversarial paraphrase pairs
     https://huggingface.co/datasets/google-research-datasets/paws
  3. MSR Text Compression via Super-NaturalInstructions task1340 (Apache-2.0)
     https://github.com/allenai/natural-instructions

Usage:
    python training/download_data.py
"""

import io
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

FILES = {
    "coedit_train.jsonl": "https://huggingface.co/datasets/grammarly/coedit/resolve/main/train.jsonl",
    "coedit_val.jsonl": "https://huggingface.co/datasets/grammarly/coedit/resolve/main/validation.jsonl",
    "paws_train.parquet": "https://huggingface.co/datasets/google-research-datasets/paws/resolve/main/labeled_final/train-00000-of-00001.parquet",
    "msr_compression.json": "https://raw.githubusercontent.com/allenai/natural-instructions/master/tasks/task1340_msr_text_compression_compression.json",
}


def download(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  [skip] {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"  Downloading {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "SmartWrite-DataPrep/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.rename(dest)
    print(f"  [done] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading training datasets into {RAW_DIR} ...")
    for fname, url in FILES.items():
        try:
            download(url, RAW_DIR / fname)
        except Exception as e:
            print(f"ERROR downloading {fname}: {e}", file=sys.stderr)
            sys.exit(1)
    print("\nAll datasets downloaded.")
    print("Note: datasets retain their original licenses (CoEdIT Apache-2.0, PAWS CC-BY-4.0, NaturalInstructions Apache-2.0).")
    print("Next step: python training/prepare_rewriter_data.py")


if __name__ == "__main__":
    main()
