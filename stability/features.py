"""Per-mutation feature groups.

* ``biophys``  physico-chemical change of the substitution + position in the chain
* ``struct``   residue burial proxy: number of predicted long-range contacts (from ESM contacts)
* ``esm_zero`` zero-shot ESM-2 scores at the site (log-odds mutant vs wild type, entropy, ...)
* ``esm_site`` the full 20-way masked log-probability vector at the site
* ``esm_emb``  PCA-compressed ESM-2 embedding of the wild-type residue in context
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .esm_features import AA

AA_IDX = {a: i for i, a in enumerate(AA)}
# Kyte & Doolittle (1982) hydropathy
HYDRO = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5,
             L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
# Zamyatnin (1972) residue volume, cubic angstroms
VOLUME = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1, H=153.2, I=166.7,
              L=166.7, K=168.6, M=162.9, F=189.9, P=112.7, S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0)
CHARGE = dict(D=-1, E=-1, K=1, R=1)
# Pace & Scholtz (1998) helix propensity, kcal/mol relative to Ala (higher = helix-breaking)
HELIX = dict(A=0.0, L=0.21, R=0.21, M=0.24, K=0.26, Q=0.39, E=0.40, I=0.41, W=0.49, S=0.50,
             Y=0.53, F=0.54, H=0.61, V=0.61, N=0.65, T=0.66, C=0.68, D=0.69, G=1.00, P=3.16)
AROMATIC = set("FWYH")

GROUPS = ("biophys", "struct", "esm_zero", "esm_site", "esm_emb")


def contact_numbers(contacts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    L = contacts.shape[0]
    sep = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    return (contacts * (sep >= 6)).sum(1), (contacts * ((sep >= 3) & (sep < 6))).sum(1)


class FeatureBuilder:
    def __init__(self, esm_cache: dict, train_proteins: list[str], n_pca: int = 32, seed: int = 0):
        self.cache = esm_cache
        emb = np.concatenate([esm_cache[p]["emb"] for p in train_proteins])
        self.pca = PCA(n_components=n_pca, random_state=seed).fit(emb)  # fit on TRAIN proteins only
        self.site = {}
        for p, d in esm_cache.items():
            cn_long, cn_short = contact_numbers(d["contacts"])
            self.site[p] = {"cn_long": cn_long, "cn_short": cn_short, "pca": self.pca.transform(d["emb"])}

    def build(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
        n = len(df)
        wt, mt, pos = df.wt.values, df.mt.values, df.pos.values
        L = df.wt_seq.str.len().values
        f, groups = {}, {g: [] for g in GROUPS}

        def add(group, name, values):
            f[name] = np.asarray(values, dtype=np.float32); groups[group].append(name)

        # --- biophysics -------------------------------------------------------------------
        for tag, table in (("hydro", HYDRO), ("vol", VOLUME), ("helix", HELIX)):
            a = np.array([table[x] for x in wt]); b = np.array([table[x] for x in mt])
            add("biophys", f"{tag}_wt", a); add("biophys", f"{tag}_mt", b); add("biophys", f"d_{tag}", b - a)
        cw = np.array([CHARGE.get(x, 0) for x in wt]); cm = np.array([CHARGE.get(x, 0) for x in mt])
        add("biophys", "charge_wt", cw); add("biophys", "d_charge", cm - cw)
        add("biophys", "to_pro", mt == "P"); add("biophys", "from_pro", wt == "P")
        add("biophys", "to_gly", mt == "G"); add("biophys", "from_gly", wt == "G")
        add("biophys", "arom_change", np.array([(a in AROMATIC) != (b in AROMATIC) for a, b in zip(wt, mt)]))
        add("biophys", "rel_pos", pos / (L - 1))
        add("biophys", "dist_terminus", np.minimum(pos, L - 1 - pos))
        add("biophys", "length", L)
        for a in AA:
            add("biophys", f"wt_is_{a}", wt == a)
        for a in AA:
            add("biophys", f"mt_is_{a}", mt == a)

        # --- per-site ESM lookups --------------------------------------------------------------
        cn_l = np.empty(n); cn_s = np.empty(n)
        logp = np.empty((n, 20), dtype=np.float32); pca = np.empty((n, self.pca.n_components_), dtype=np.float32)
        for p, idx in df.groupby("protein").indices.items():
            s, c = self.site[p], self.cache[p]
            pp = pos[idx]
            cn_l[idx] = s["cn_long"][pp]; cn_s[idx] = s["cn_short"][pp]
            logp[idx] = c["masked_logp"][pp]; pca[idx] = s["pca"][pp]
        add("struct", "contacts_long", cn_l); add("struct", "contacts_short", cn_s)
        add("struct", "burial_x_dhydro", cn_l * f["d_hydro"]); add("struct", "burial_x_dvol", cn_l * np.abs(f["d_vol"]))

        wi = np.array([AA_IDX[x] for x in wt]); mi = np.array([AA_IDX[x] for x in mt])
        lp_wt = logp[np.arange(n), wi]; lp_mt = logp[np.arange(n), mi]
        add("esm_zero", "esm_logodds", lp_mt - lp_wt)
        add("esm_zero", "esm_logp_wt", lp_wt); add("esm_zero", "esm_logp_mt", lp_mt)
        add("esm_zero", "esm_entropy", -(np.exp(logp) * logp).sum(1))
        add("esm_zero", "esm_rank_mt", (logp > lp_mt[:, None]).sum(1))
        for j, a in enumerate(AA):
            add("esm_site", f"esm_logp_{a}", logp[:, j])
        for j in range(pca.shape[1]):
            add("esm_emb", f"esm_pc{j + 1}", pca[:, j])
        return pd.DataFrame(f, index=df.index), groups
