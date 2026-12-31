#!/usr/bin/env python3
"""Download the OTTO dataset into data/raw/.

Primary source is Kaggle (competition rules apply there):
    kaggle competitions download -c otto-recommender-system
or the public CC BY 4.0 release by OTTO:
    kaggle datasets download -d otto/recsys-dataset

Both need a Kaggle API token (~/.kaggle/kaggle.json).  With
``--source hf`` the same CC BY 4.0 files are fetched from a public
Hugging Face mirror instead (no token needed); file sizes and row
counts are verified by the ``prepare`` stage either way.
"""
import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co/datasets/hazemessam/otto-recsys/resolve/main"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["kaggle", "hf"], default="kaggle")
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.source == "kaggle":
        cmd = ["kaggle", "competitions", "download",
               "-c", "otto-recommender-system", "-p", str(out)]
        print("running:", " ".join(cmd))
        sys.exit(subprocess.call(cmd))
    for stem in ("train", "test"):
        dest = out / f"{stem}.zip"  # zip container holding the .jsonl
        print(f"downloading {HF}/{stem}.jsonl -> {dest}")
        urllib.request.urlretrieve(f"{HF}/{stem}.jsonl", dest)
        print(f"  {dest.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
