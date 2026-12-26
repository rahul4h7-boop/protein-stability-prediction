# Predicting how single mutations change protein stability

**Question.** Change one amino acid in a protein. Does the fold get more stable or less, and by how
much? And — the question that decides whether a model is useful — does it still work on a protein
the model has never seen?

A protein's folding stability is measured as ΔG, the free energy of unfolding. The effect of a
mutation is **ΔΔG = ΔG(mutant) − ΔG(wild type)**, in kcal/mol, with **positive = stabilizing**.
Predicting ΔΔG matters for designing stable enzymes and therapeutics, and for reading which
variants in a patient's genome are likely to break a protein.

---

## The data

Tsuboyama et al. (2023), *Mega-scale experimental analysis of protein folding stability in biology
and design* (Nature) — stability measured by proteolysis for hundreds of thousands of variants of
small protein domains. This project uses the curated single-mutant subset
(`RosettaCommons/MegaScale`, `dataset3_single`, CC BY 4.0), which carries the ThermoMPNN
**protein-level split**:

| split | mutations | proteins |
|---|---|---|
| train | 215,731 | 239 |
| val | 27,328 | 31 |
| test | 28,172 | 28 |

**No protein appears in more than one split** — asserted in code at the start of every run, and in
`tests/`. That constraint is the point of the project (see *Why the split is the experiment*).

## Why the split is the experiment

The obvious way to evaluate a ΔΔG predictor is to shuffle all the mutations and hold out 20%. That
number will be excellent and it will be meaningless: the held-out mutations sit at the *same
positions in the same proteins* as the training ones. A model can score well by memorising "position
31 of this domain is buried, so mutations there are destabilizing" without learning any biophysics
that transfers.

This is the central methodological pitfall in the ΔΔG literature, so the project measures it
directly instead of asserting it. A deliberately dumb **site-average lookup** — predict the mean
ΔΔG of mutations seen at that exact (protein, position) during training — is evaluated both ways.
Under a random split it is a strong predictor. Under a protein-level split it cannot function at
all, because no position of a test protein was ever observed. The same model is then run under both
splits, so the gap can be read off. See `fig3`.

Everything else in this README is reported on the **protein-level test split**.

## Representations

Per-protein features are computed once with **ESM-2 (35M, `facebook/esm2_t12_35M_UR50D`, MIT)**, a
protein language model trained on sequences alone — no structures are used anywhere in this project.

* **Masked-marginal scores** — mask position *i*, read the model's distribution over the 20 amino
  acids there, and take log p(mutant) − log p(wild type) (Meier et al. 2021). This is a
  *zero-shot* evolutionary plausibility score: it is trained on no stability data at all, and is
  included as a baseline in its own right.
* **Contact map** — ESM's attention maps, symmetrized with the average product correction and
  passed through the checkpoint's own logistic contact head (Rao et al. 2021). The number of
  predicted long-range contacts at a position is a structure-free proxy for **burial**, which is
  the dominant physical determinant of whether a substitution is tolerated.
* **Residue embedding** — the last-layer representation of the site, compressed by PCA
  **fitted on training proteins only**.

Alongside these, plain biophysics: hydropathy (Kyte–Doolittle), residue volume (Zamyatnin), helix
propensity (Pace–Scholtz), charge change, proline/glycine special cases, position in the chain, and
burial × hydrophobicity-change interactions.

## Models and ablations

Gradient boosting over the feature groups, with the number of trees chosen on the **validation
proteins** (never the test ones), plus a ridge baseline and two no-training baselines:

* substitution-average lookup (the mean ΔΔG of every X→Y substitution in training),
* ESM-2 zero-shot, linearly rescaled on the training split.

A drop-one-group ablation then asks which information actually carries the prediction.

## Metrics

Spearman ρ is reported two ways — pooled over all test mutations, and **averaged within each test
protein**, which is the harder and more honest number, since pooling can be flattered by between-
protein variation that a user does not care about. Alongside: RMSE in kcal/mol, AUPRC for finding
the rare stabilizing mutations (ΔΔG > 0.5), and **top-10 precision per protein** — of the ten
mutations the model ranks highest for a protein, how many truly stabilize it. That last one is the
protein-engineering question: a researcher tests a handful of designs, not thirty thousand.

## Results

All numbers on the **28 test proteins, none of which appear in training**.

| Model | Spearman ρ | per-protein ρ | RMSE | AUPRC | top-10 precision |
|---|---|---|---|---|---|
| Substitution average (X→Y lookup) | 0.460 | 0.512 | 0.920 | 0.083 | 0.157 |
| ESM-2 zero-shot (log-odds) | 0.158 | 0.264 | 1.026 | 0.050 | 0.111 |
| GB: biophysics only | 0.456 | 0.530 | 0.926 | 0.080 | 0.154 |
| GB: biophysics + burial | 0.497 | 0.580 | 0.889 | 0.075 | 0.132 |
| GB: ESM-2 only | 0.541 | 0.561 | 0.850 | 0.083 | 0.164 |
| Ridge: all features | 0.574 | 0.619 | 0.828 | 0.086 | 0.143 |
| **GB: all features** | **0.615** | **0.659** | **0.797** | **0.138** | **0.236** |

*(RMSE in kcal/mol; stabilizing base rate 4.2%)*

**Leakage — the headline.**

| | random mutation split | protein split |
|---|---|---|
| Site-average lookup (pure memorisation) | **0.737** | *undefined* |
| GB: all features | 0.882 | **0.616** |

A lookup table that knows nothing except "what happened at this position before" scores **ρ = 0.74**
under a random split — close to a real model, and entirely worthless. On new proteins it cannot
produce a ranking at all, because no position was ever seen. The same trained model drops **0.27**
when the test proteins become unfamiliar. Any ΔΔG result published without a protein-level split
should be read with that 0.27 in mind.

**ESM-2 zero-shot is weak here (ρ = 0.16), and that is the expected answer.** A protein language
model scores *evolutionary plausibility*, not thermodynamic stability, and the two come apart
precisely where it matters: evolution conserves catalytic residues that are often destabilizing, and
tolerates stabilizing substitutions it never had reason to explore. The ESM features earn their
place as *inputs* to a supervised model (ESM-only GB reaches 0.54), not as a scoring function.

**Ablation — what actually carries the prediction.** Removing a group and refitting:

| group removed | drop in test ρ |
|---|---|
| biophysics (hydropathy, volume, helix propensity) | **0.034** |
| ESM-2 embeddings (PCA) | **0.030** |
| ESM-2 20-AA site profile | 0.005 |
| ESM-2 zero-shot scores | 0.002 |
| burial (contact number) | −0.004 |

Two honest readings. First, **no single group is essential** — the biggest loss is 0.034 ρ, because
the groups carry overlapping information and gradient boosting routes around whichever one is
missing. Second, **the attention-derived burial proxy contributes nothing measurable** (removing it
slightly *helps*). I expected burial to matter most, since solvent exposure dominates mutation
tolerance in real proteins. The likely reason it does not: these are tiny designed domains of
~50 residues where almost everything is near the surface, and the 35M-parameter model's contact
maps are coarse. A larger ESM-2 or real structures would be the test — this result is a limitation
of the setup, not evidence that burial is unimportant in general.

**Where the model fails.** `fig6` shows a full mutational scan of a median test protein (ρ = 0.68).
The model reproduces the structure a biochemist would look for — the proline row destabilizing
almost everywhere, buried hydrophobic positions intolerant across the board — but the predicted
panel is visibly **compressed toward the mean**: it ranks mutations well and under-states their
magnitude. That is why RMSE (0.80 kcal/mol) stays close to the baselines even as ρ improves
substantially, and it is the main thing to fix next.

**The practically useful number** is top-10 precision: of the ten mutations ranked highest for each
unseen protein, **23.6%** genuinely stabilize it, against a **4.2%** base rate — a 5.6× enrichment.
A researcher testing ten designs finds a stabilizing one about two and a half times instead of
once every two and a half proteins.

## Running it

```bash
pip install -r requirements.txt
python run_experiments.py
```

The first run computes ESM-2 features for 298 proteins (~15 min, laptop CPU) and caches them to
`data/processed/esm_cache.npz`; later runs reuse the cache.

```bash
python -m pytest tests
```

Data and model weights are not committed. Fetch them with:

```bash
python download_data.py
```

## Layout

```
stability/data.py          loading, cleaning, wild-type sequence recovery, split integrity
stability/esm_features.py  ESM-2 masked marginals, embeddings, attention-based contact maps
stability/features.py      biophysical + structural + language-model feature groups
run_experiments.py         baselines, models, ablations, leakage experiment, figures
tests/                     data-contract checks (split disjointness, ΔΔG sign convention, ...)
```
