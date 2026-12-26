"""Fetch the stability dataset and the ESM-2 checkpoint (neither is committed to the repo).

Data:  RosettaCommons/MegaScale, dataset3_single (CC BY 4.0) — Tsuboyama et al. 2023, ~151 MB
Model: facebook/esm2_t12_35M_UR50D (MIT) — ~136 MB
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

DATA = "https://huggingface.co/datasets/RosettaCommons/MegaScale/resolve/main/dataset3_single/data"
DATA_FILES = ["train-00000-of-00003", "train-00001-of-00003", "train-00002-of-00003",
              "val-00000-of-00001", "test-00000-of-00001"]
MODEL = "https://huggingface.co/facebook/esm2_t12_35M_UR50D/resolve/main"
MODEL_FILES = ["config.json", "model.safetensors", "special_tokens_map.json",
               "tokenizer_config.json", "vocab.txt"]


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  have {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {dest.name} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def main() -> None:
    print("Stability data (CC BY 4.0):")
    for f in DATA_FILES:
        fetch(f"{DATA}/{f}.parquet", Path("data/raw") / f"{f}.parquet")
    print("ESM-2 35M (MIT):")
    for f in MODEL_FILES:
        fetch(f"{MODEL}/{f}", Path("models/esm2_t12_35M_UR50D") / f)
    print("Done.")


if __name__ == "__main__":
    main()
