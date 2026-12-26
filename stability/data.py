"""Load and clean the Tsuboyama et al. (2023) mega-scale single-mutant stability data.

Source: RosettaCommons/MegaScale on Hugging Face, `dataset3_single` (CC BY 4.0), which carries
the ThermoMPNN protein-level train/val/test split. Each mutation appears once per split
assignment (train, cv_train_k, ...); we keep only the canonical `train`/`val`/`test` rows.

Sign convention (as in the source): ddG = dG_mutant - dG_wildtype, where dG is the free energy
of unfolding. **Positive ddG = stabilizing**, negative = destabilizing.
"""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
PROCESSED = Path("data/processed/mutations.parquet")
COLS = ["name", "aa_seq", "mut_type", "WT_name", "WT_cluster", "ddG_ML", "Stabilizing_mut", "split_name"]


def load(raw_dir: Path = RAW) -> pd.DataFrame:
    if PROCESSED.exists():
        return pd.read_parquet(PROCESSED)
    files = sorted(glob.glob(str(raw_dir / "*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=COLS) for f in files], ignore_index=True)
    df = df[df.split_name.isin(["train", "val", "test"])].drop_duplicates("name")
    m = df.mut_type.str.extract(r"^([A-Z])(\d+)([A-Z])$")
    assert m.notna().all().all(), "unexpected non-single mutation"
    df = df.assign(wt=m[0], pos=m[1].astype(int) - 1, mt=m[2])
    df["ddG"] = pd.to_numeric(df.ddG_ML, errors="raise")
    # aa_seq is the MUTANT sequence: revert the substitution to recover the wild type
    df["wt_seq"] = [s[:p] + w + s[p + 1 :] for s, p, w in zip(df.aa_seq, df.pos, df.wt)]
    out = df.rename(columns={"WT_name": "protein", "WT_cluster": "cluster", "split_name": "split",
                             "Stabilizing_mut": "stabilizing_flag"})
    out = out[["name", "protein", "cluster", "split", "wt_seq", "pos", "wt", "mt", "ddG", "stabilizing_flag"]]
    out = out.reset_index(drop=True)
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PROCESSED)
    return out


def proteins(df: pd.DataFrame) -> dict[str, str]:
    """protein name -> wild-type sequence (validated to be unique per protein)."""
    g = df.groupby("protein").wt_seq.agg(["nunique", "first"])
    assert (g["nunique"] == 1).all()
    return g["first"].to_dict()
