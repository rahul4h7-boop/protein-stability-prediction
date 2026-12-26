"""Predict the stability effect (ddG) of single mutations; evaluate on proteins never seen in training.

Usage:  python run_experiments.py
(first run computes ESM-2 features for 298 proteins, ~15 min on a laptop CPU; later runs reuse the cache)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stability.data import load, proteins
from stability.esm_features import AA, compute_cache
from stability.features import FeatureBuilder

OUT = Path("outputs"); FIG = OUT / "figures"
STAB = 0.5  # ddG > 0.5 kcal/mol counts as clearly stabilizing (above typical assay noise)
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "magenta": "#ee7fac",
     "green": "#008a17", "violet": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list(
    "div", ["#c42b2c", "#f59a9b", "#efefef", "#84b9f3", "#1757ac"])  # red = destabilizing, blue = stabilizing
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight",
})


def fit_gb(Xtr, ytr, Xva, yva, seed=0, log=print, tag=""):
    """Gradient boosting; number of trees chosen on the protein-held-out validation split."""
    gb = HistGradientBoostingRegressor(learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=40,
                                       l2_regularization=1.0, early_stopping=False, warm_start=True,
                                       max_iter=0 or 50, random_state=seed)
    best, best_it, it = -np.inf, 50, 50
    while it <= 800:
        gb.set_params(max_iter=it).fit(Xtr, ytr)
        r = spearmanr(gb.predict(Xva), yva).correlation
        if r > best + 1e-4:
            best, best_it = r, it
        elif it - best_it >= 150:
            break
        it += 50
    gb = HistGradientBoostingRegressor(learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=40,
                                       l2_regularization=1.0, early_stopping=False, max_iter=best_it,
                                       random_state=seed).fit(Xtr, ytr)
    log(f"  {tag:28s} trees={best_it:4d}  val Spearman={best:.3f}")
    return gb


def metrics(df, pred):
    y = df.ddG.values
    per = df.assign(p=pred).groupby("protein").apply(lambda g: spearmanr(g.p, g.ddG).correlation)
    # protein-engineering view: of each protein's top-10 predicted mutations, how many truly stabilize?
    top = df.assign(p=pred).groupby("protein").apply(lambda g: (g.nlargest(10, "p").ddG > STAB).mean())
    return {
        "spearman": float(spearmanr(pred, y).correlation),
        "pearson": float(pearsonr(pred, y)[0]),
        "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
        "per_protein_spearman_mean": float(per.mean()),
        "per_protein_spearman_median": float(per.median()),
        "auprc_stabilizing": float(average_precision_score(y > STAB, pred)),
        "stabilizing_rate": float((y > STAB).mean()),
        "top10_precision_per_protein": float(top.mean()),
    }, per


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    P = proteins(df)
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    assert not (set(tr.protein) & set(te.protein)) and not (set(tr.protein) & set(va.protein))
    print(f"mutations: train {len(tr):,} ({tr.protein.nunique()} proteins) | val {len(va):,} "
          f"({va.protein.nunique()}) | test {len(te):,} ({te.protein.nunique()})")

    print("ESM-2 features ...")
    cache = compute_cache(P)
    fb = FeatureBuilder(cache, sorted(tr.protein.unique()))
    Xtr, groups = fb.build(tr); Xva, _ = fb.build(va); Xte, _ = fb.build(te)
    ytr, yva = tr.ddG.values, va.ddG.values

    preds, res = {}, {"data": {"n_train": len(tr), "n_val": len(va), "n_test": len(te),
                               "proteins": {"train": int(tr.protein.nunique()), "val": int(va.protein.nunique()),
                                            "test": int(te.protein.nunique())}}}

    # --- baselines ------------------------------------------------------------------------
    sub_mean = tr.groupby(["wt", "mt"]).ddG.mean()
    preds["Substitution average (wt→mt lookup)"] = te.set_index(["wt", "mt"]).index.map(sub_mean).fillna(ytr.mean()).values.astype(float)
    # zero-shot ESM-2: no training on ddG at all (linearly rescaled on train only so RMSE is meaningful)
    a, b = np.polyfit(Xtr.esm_logodds, ytr, 1)
    preds["ESM-2 zero-shot (log-odds)"] = a * Xte.esm_logodds.values + b

    # --- trained models: feature-group ablation ----------------------------------------
    print("Training models (trees chosen on held-out validation proteins) ...")
    configs = {
        "GB: biophysics only": ["biophys"],
        "GB: biophysics + burial": ["biophys", "struct"],
        "GB: ESM-2 only": ["esm_zero", "esm_site", "esm_emb"],
        "GB: all features": ["biophys", "struct", "esm_zero", "esm_site", "esm_emb"],
    }
    models = {}
    for name, gs in configs.items():
        cols = [c for g in gs for c in groups[g]]
        models[name] = (fit_gb(Xtr[cols], ytr, Xva[cols], yva, tag=name), cols)
        preds[name] = models[name][0].predict(Xte[cols])
    all_cols = models["GB: all features"][1]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xtr[all_cols], ytr)
    preds["Ridge: all features"] = ridge.predict(Xte[all_cols])

    res["test"], per_protein = {}, {}
    for name, p in preds.items():
        res["test"][name], per_protein[name] = metrics(te, p)

    # --- leakage experiment: what happens with a naive random split ----------------------
    print("Leakage experiment (random mutation-level split vs protein-level split) ...")
    rng = np.random.default_rng(0)
    is_hold = rng.uniform(size=len(tr)) < 0.2
    trA, hold = tr[~is_hold].reset_index(drop=True), tr[is_hold].reset_index(drop=True)
    XA, _ = fb.build(trA); XH, _ = fb.build(hold)
    # (a) memorisation baseline: mean ddG at this exact (protein, position) seen during training
    site_mean = trA.groupby(["protein", "pos"]).ddG.mean()
    pos_rand = hold.set_index(["protein", "pos"]).index.map(site_mean).fillna(trA.ddG.mean()).values.astype(float)
    # on new proteins no position was ever seen, so this lookup can only predict the global mean
    pos_prot = np.full(len(te), trA.ddG.mean())
    gbA = HistGradientBoostingRegressor(learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=40,
                                        l2_regularization=1.0, max_iter=models["GB: all features"][0].max_iter,
                                        early_stopping=False, random_state=0).fit(XA[all_cols], trA.ddG.values)
    res["leakage"] = {
        "Site-average lookup (memorisation)": {
            "random_split": float(spearmanr(pos_rand, hold.ddG).correlation),
            "protein_split": 0.0 if np.std(pos_prot) == 0 else float(spearmanr(pos_prot, te.ddG).correlation)},
        "GB: all features": {
            "random_split": float(spearmanr(gbA.predict(XH[all_cols]), hold.ddG).correlation),
            "protein_split": float(spearmanr(gbA.predict(Xte[all_cols]), te.ddG).correlation)},
    }

    # --- importance by feature group (drop-group ablation on test) -------------------------
    full = res["test"]["GB: all features"]["spearman"]
    res["group_ablation_spearman_drop"] = {}
    for g in groups:
        cols = [c for c in all_cols if c not in groups[g]]
        m = fit_gb(Xtr[cols], ytr, Xva[cols], yva, tag=f"GB: all minus {g}")
        res["group_ablation_spearman_drop"][g] = float(full - spearmanr(m.predict(Xte[cols]), te.ddG).correlation)

    res["runtime_seconds"] = round(time.time() - t0, 1)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    per_df = pd.DataFrame(per_protein); per_df.index.name = "protein"
    per_df.to_csv(OUT / "per_protein_spearman.csv")

    print("Figures ...")
    fig_data(df)
    fig_models(res)
    fig_leakage(res)
    fig_per_protein(per_df)
    fig_scatter(te, preds["GB: all features"])
    fig_heatmap(te, preds["GB: all features"], per_df["GB: all features"])
    fig_ablation(res)
    summary(res)
    print(f"Done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------ figures

def fig_data(df):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(df.ddG, bins=80, color=C["blue"], edgecolor="#ffffff", linewidth=0.4)
    ax.axvline(0, color=INK2, lw=1); ax.axvline(STAB, color=INK, lw=1, ls="--")
    ax.text(STAB + 0.05, ax.get_ylim()[1] * 0.9, f"stabilizing\n(ΔΔG > {STAB})", color=INK, fontsize=8, va="top")
    ax.set_xlabel("ΔΔG (kcal/mol; positive = more stable)"); ax.set_ylabel("mutations")
    ax.set_title(f"{len(df):,} single mutations in {df.protein.nunique()} small protein domains — most are destabilizing", color=INK, fontsize=10)
    fig.savefig(FIG / "fig1_ddg_distribution.png"); plt.close(fig)


def fig_models(res):
    order = ["Substitution average (wt→mt lookup)", "ESM-2 zero-shot (log-odds)", "GB: biophysics only",
             "GB: biophysics + burial", "GB: ESM-2 only", "Ridge: all features", "GB: all features"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, key, title in [(axes[0], "spearman", "All test mutations"),
                           (axes[1], "per_protein_spearman_mean", "Average within each test protein")]:
        vals = [res["test"][m][key] for m in order]
        ax.barh(order, vals, color=[C["aqua"] if m == "GB: all features" else C["blue"] for m in order], height=0.6)
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8, color=INK)
        ax.set_xlim(0, max(vals) * 1.18); ax.set_title(title, color=INK); ax.set_xlabel("Spearman ρ (predicted vs measured ΔΔG)")
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    fig.suptitle("Performance on 28 proteins never seen in training", color=INK)
    fig.savefig(FIG / "fig2_model_comparison.png"); plt.close(fig)


def fig_leakage(res):
    L = res["leakage"]; names = list(L)
    fig, ax = plt.subplots(figsize=(8, 4.1))
    x = np.arange(len(names)); w = 0.36
    r = [L[n]["random_split"] for n in names]; p = [L[n]["protein_split"] for n in names]
    ax.bar(x - w / 2 - 0.01, r, w, color=C["orange"], label="random split (same proteins in train & test)")
    ax.bar(x + w / 2 + 0.01, p, w, color=C["blue"], label="protein split (new proteins)")
    for xi, v in zip(x - w / 2 - 0.01, r):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    for xi, v in zip(x + w / 2 + 0.01, p):
        if np.isnan(v):
            # the lookup predicts one constant for an unseen protein, so its ranking is undefined
            ax.text(xi, 0.03, "undefined:\npredicts a single\nconstant for an\nunseen protein",
                    ha="center", va="bottom", fontsize=7.5, color=INK2, style="italic")
            ax.plot([xi - w / 2, xi + w / 2], [0, 0], color=INK2, lw=2)
        else:
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    gap = r[1] - p[1]
    ax_arrow = x[1] + w + 0.09          # just clear of the right edge of the blue bar
    ax.annotate("", xy=(ax_arrow, p[1]), xytext=(ax_arrow, r[1]),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2))
    ax.text(ax_arrow + 0.04, (r[1] + p[1]) / 2, f"ρ falls {gap:.2f}\non new proteins",
            fontsize=8.5, color=INK, va="center")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("Spearman ρ")
    ax.set_ylim(0, 1.12); ax.set_xlim(-0.55, 1.75)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 1.0)); ax.grid(axis="x", visible=False)
    ax.set_title("A random split rewards memorising positions, not learning biophysics",
                 color=INK, fontsize=11, pad=12)
    fig.savefig(FIG / "fig3_split_leakage.png"); plt.close(fig)


def fig_per_protein(per):
    a, b = per["ESM-2 zero-shot (log-odds)"], per["GB: all features"]
    o = b.sort_values().index
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(o))
    ax.hlines(y, a[o], b[o], color="#cccccc", lw=1.2)
    ax.plot(a[o], y, "o", color=C["blue"], ms=6, label="ESM-2 zero-shot")
    ax.plot(b[o], y, "s", color=C["aqua"], ms=6, label="GB: all features")
    ax.set_yticks([]); ax.set_ylabel("test proteins (sorted)"); ax.set_xlabel("Spearman ρ within the protein")
    ax.legend(loc="lower right", fontsize=8); ax.set_xlim(left=min(0, a.min() - 0.05))
    ax.set_title("Per-protein accuracy: training on stability data helps on almost every protein", color=INK)
    fig.savefig(FIG / "fig4_per_protein.png"); plt.close(fig)


def fig_scatter(te, p):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    hb = ax.hexbin(te.ddG, p, gridsize=55, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"]), bins="log", mincnt=1, linewidths=0)
    lim = [min(te.ddG.min(), p.min()), max(te.ddG.max(), p.max())]
    ax.plot(lim, lim, color=INK, lw=1); ax.set_xlabel("measured ΔΔG"); ax.set_ylabel("predicted ΔΔG")
    ax.set_title("GB (all features) on held-out proteins", color=INK); ax.grid(False)
    fig.colorbar(hb, ax=ax, label="mutations (log scale)")
    fig.savefig(FIG / "fig5_predicted_vs_measured.png"); plt.close(fig)


def fig_heatmap(te, p, per):
    prot = per.sort_values().index[len(per) // 2]  # a typical (median-accuracy) test protein
    g = te.assign(p=p)[te.protein == prot]
    seq = g.wt_seq.iloc[0]; L = len(seq)
    M = np.full((20, L), np.nan); Pm = np.full((20, L), np.nan)
    ai = {a: i for i, a in enumerate(AA)}
    for r in g.itertuples():
        M[ai[r.mt], r.pos] = r.ddG; Pm[ai[r.mt], r.pos] = r.p
    v = np.nanpercentile(np.abs(M), 98)
    fig, axes = plt.subplots(2, 1, figsize=(min(16, 0.22 * L + 2), 7.5), sharex=True)
    for ax, mat, title in [(axes[0], M, "measured"), (axes[1], Pm, "predicted (protein never seen in training)")]:
        im = ax.imshow(mat, aspect="auto", cmap=DIVERGING, vmin=-v, vmax=v, interpolation="nearest")
        ax.set_yticks(range(20)); ax.set_yticklabels(list(AA), fontsize=6); ax.set_ylabel("mutant amino acid")
        ax.set_title(f"{title}", color=INK, fontsize=10, loc="left"); ax.grid(False)
    axes[1].set_xticks(range(L)); axes[1].set_xticklabels(list(seq), fontsize=6); axes[1].set_xlabel("wild-type sequence")
    fig.colorbar(im, ax=axes, label="ΔΔG (blue = stabilizing, red = destabilizing)", shrink=0.8)
    fig.suptitle(f"Mutational scan of test protein {prot} (ρ = {per[prot]:.2f}, median protein)", color=INK)
    fig.savefig(FIG / "fig6_mutational_scan_heatmap.png"); plt.close(fig)


def fig_ablation(res):
    d = res["group_ablation_spearman_drop"]
    label = {"biophys": "biophysics (hydrophobicity, volume, ...)", "struct": "burial (ESM contact number)",
             "esm_zero": "ESM-2 zero-shot scores", "esm_site": "ESM-2 20-AA site profile", "esm_emb": "ESM-2 embedding (PCA)"}
    items = sorted(d.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh([label[k] for k, _ in items], [v for _, v in items], color=C["blue"], height=0.55)
    for i, (_, v) in enumerate(items):
        ax.text(v + 0.001 if v >= 0 else v - 0.001, i, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color=INK2, lw=1); ax.grid(axis="y", visible=False)
    ax.set_xlabel("drop in test Spearman ρ when the group is removed")
    ax.set_title("Which information matters (drop-one-group ablation)", color=INK)
    fig.savefig(FIG / "fig7_feature_group_ablation.png"); plt.close(fig)


def summary(res):
    print(f"\nTest set: {res['data']['n_test']:,} mutations in {res['data']['proteins']['test']} unseen proteins")
    print(f"  {'model':38s} {'Spearman':>8s} {'per-prot':>8s} {'RMSE':>6s} {'AUPRC':>6s} {'top10':>6s}")
    for m, v in res["test"].items():
        print(f"  {m:38s} {v['spearman']:8.3f} {v['per_protein_spearman_mean']:8.3f} {v['rmse']:6.3f} "
              f"{v['auprc_stabilizing']:6.3f} {v['top10_precision_per_protein']:6.3f}")
    print("  (stabilizing base rate:", round(next(iter(res['test'].values()))["stabilizing_rate"], 3), ")")
    print("Leakage:", json.dumps(res["leakage"], indent=1))
    print("Group ablation (Spearman drop):", {k: round(v, 3) for k, v in res["group_ablation_spearman_drop"].items()})


if __name__ == "__main__":
    main()
