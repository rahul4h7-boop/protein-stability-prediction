"""Checks on the data contract and the feature code — the places a silent bug would be costly."""
import numpy as np
import pandas as pd
import pytest

from stability.data import load, proteins
from stability.esm_features import AA, apc, symmetrize
from stability.features import HELIX, HYDRO, VOLUME, FeatureBuilder, contact_numbers


@pytest.fixture(scope="module")
def df():
    return load()


def test_splits_share_no_protein(df):
    s = {k: set(v) for k, v in df.groupby("split").protein.unique().items()}
    assert not (s["train"] & s["test"])
    assert not (s["train"] & s["val"])
    assert not (s["val"] & s["test"])


def test_every_mutation_appears_once(df):
    assert not df.name.duplicated().any()


def test_wild_type_sequence_is_consistent(df):
    """wt_seq must carry the wild-type residue at the mutated position, for every row."""
    sample = df.sample(5000, random_state=0)
    assert all(s[p] == w for s, p, w in zip(sample.wt_seq, sample.pos, sample.wt))
    assert (sample.wt != sample.mt).all()


def test_one_wild_type_sequence_per_protein(df):
    assert (df.groupby("protein").wt_seq.nunique() == 1).all()


def test_sign_convention_matches_the_stabilizing_flag(df):
    """Positive ddG must mean stabilizing, or every downstream conclusion flips."""
    flagged = df[df.stabilizing_flag == "True"]
    assert len(flagged) > 100
    assert flagged.ddG.mean() > 0.5
    assert df[df.stabilizing_flag == "False"].ddG.mean() < 0


def test_amino_acid_tables_are_complete():
    for table in (HYDRO, VOLUME, HELIX):
        assert set(table) == set(AA)


def test_contact_numbers_only_count_long_range():
    L = 20
    c = np.zeros((L, L))
    c[0, 2] = c[2, 0] = 1.0        # separation 2  -> neither bucket
    c[0, 4] = c[4, 0] = 1.0        # separation 4  -> short
    c[0, 10] = c[10, 0] = 1.0      # separation 10 -> long
    long_, short = contact_numbers(c)
    assert long_[0] == pytest.approx(1.0)
    assert short[0] == pytest.approx(1.0)


def test_apc_removes_row_and_column_means():
    rng = np.random.default_rng(0)
    x = np.abs(rng.standard_normal((1, 8, 8))) + 0.1
    import torch
    out = apc(symmetrize(torch.tensor(x))).numpy()
    assert np.allclose(out.sum(-1), 0, atol=1e-8)


def _toy_cache(n_prot=3, L=12, rng=np.random.default_rng(0)):
    cache = {}
    for i in range(n_prot):
        lp = np.log(np.ones((L, 20)) / 20) + 0.1 * rng.standard_normal((L, 20))
        lp -= np.log(np.exp(lp).sum(1, keepdims=True))
        cache[f"P{i}"] = {"masked_logp": lp.astype(np.float32),
                          "emb": rng.standard_normal((L, 40)).astype(np.float32),
                          "contacts": np.abs(rng.standard_normal((L, L))).astype(np.float32)}
    return cache


def test_features_are_finite_and_grouped():
    cache = _toy_cache()
    seq = "ACDEFGHIKLMN"
    rows = [{"protein": "P0", "wt_seq": seq, "pos": 3, "wt": "E", "mt": "K"},
            {"protein": "P1", "wt_seq": seq, "pos": 0, "wt": "A", "mt": "P"},
            {"protein": "P2", "wt_seq": seq, "pos": 11, "wt": "N", "mt": "G"}]
    d = pd.DataFrame(rows)
    fb = FeatureBuilder(cache, ["P0", "P1"], n_pca=5)
    X, groups = fb.build(d)
    assert np.isfinite(X.values).all()
    assert len(X.columns) == sum(len(v) for v in groups.values())
    assert X.loc[1, "to_pro"] == 1 and X.loc[0, "to_pro"] == 0
    assert X.loc[0, "d_charge"] == pytest.approx(2.0)          # E (-1) -> K (+1)


def test_pca_is_fitted_on_training_proteins_only():
    cache = _toy_cache(n_prot=4)
    fb = FeatureBuilder(cache, ["P0", "P1"], n_pca=5)
    train_emb = np.concatenate([cache[p]["emb"] for p in ("P0", "P1")])
    assert np.allclose(fb.pca.mean_, train_emb.mean(0), atol=1e-5)
