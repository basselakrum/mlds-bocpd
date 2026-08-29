# Likelihood-Matched Bayesian Online Changepoint Detection for Intermittent Retail Demand

Code, result files and figures for the MSc thesis of the same name (Bassel Akrum,
MSc Machine Learning and Data Science, Imperial College London, 2026; supervised by
Dr Dean Bodenham).

Bayesian online changepoint detection (BOCPD) computes an exact posterior over the time
since the last structural change, but its published form assumes Gaussian observations.
Retail demand is count-valued, intermittent, overdispersed and seasonal. This repository
implements a ladder of exact-conjugate observation models that remove those four failure
causes one at a time inside the *unchanged* BOCPD recursion, together with the evaluation
harness, the adversarial controls and the semi-synthetic M5 validation used to test them.

Everything reported in the thesis is reproducible from this repository. The result files
behind every number are included, so tables and figures can be regenerated in seconds
without re-running the experiments.

---

## Install

```bash
git clone https://github.com/basselakrum/mlds-bocpd.git
cd mlds-bocpd
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Four dependencies (numpy, scipy, pandas, matplotlib). Verified on Python 3.10.
No GPU, no compilation.

## Check it works

The validation suite runs in seconds and is the fastest way to confirm the install:

```bash
python code/validate_seasonal.py       # flat-profile reduction is bit-identical to the parent
python code/validate_seasonal_nb.py    # conjugacy vs. numerical marginalisation
python code/validate_decomp.py         # factorised predictive, zero-day bookkeeping
```

Two of these print `CHECK` rather than `PASS` on the normalisation line. That is
expected and is **not** a bug: under a small beta prior the beta–negative-binomial
predictive has an analytic power-law tail, so a finite grid never sums to exactly one.
The deficit's *scaling* is what must be verified (see §A of the thesis supplement).

Then reproduce a headline number end to end:

```bash
python code/run_attribution.py --check
# rows 300 vs 300 | labels identical: True | worst |diff| in Bayes factors: 3.55e-15
```

---

## Repository layout

```
mlds-bocpd/
├── code/       all Python: core modules, validation, experiment runners
├── results/    every result file (CSV) behind every number in the thesis
├── data/       the 120 selected M5 series and the cached detector signals
├── figures/    the seven figures, as submitted
└── m5_data/    (you create this; git-ignored) the raw Kaggle M5 CSVs
```

Paths are resolved relative to the source file, not the shell, by `code/paths.py`.
Scripts therefore run correctly from either location:

```bash
python code/run_causal.py near_poisson        # from the repository root
cd code && python run_causal.py near_poisson  # or from inside code/
```

### Core modules (`code/`)

| File | Contents |
|---|---|
| `bocpd.py` | The run-length recursion, in log space, plus the abstract `UPM` (observation-model) interface and `bocpd_bma` for joint (run-length, model) inference. Completely independent of the observation model. |
| `models.py` | The six observation models: `GaussianUPM`, `PoissonGammaUPM`, `NegBinomialUPM`, `SeasonalPoissonUPM`, `SeasonalNegBinomialUPM`, `DecompositionUPM` (with `occ_seasonal` for the day-of-week occurrence bank). |
| `harness.py` | The synthetic generator (`generate`), the four regimes and four change types, the six plug-in estimators, `make_detector`, `detector_signal`, scoring and `operating_point`. |
| `attribution.py` | Closed-form per-stream Bayes factors (`stream_bayes_factors`) and the labelling rule (`attribute`). |
| `synthetic.py` | Simple piecewise generators used for engine-level testing. |
| `viz.py` | Plotting helpers. |
| `paths.py` | Resolves `results/`, `data/` and `figures/` locations. Imported by every script that touches a file. |

### Validation

`validate_seasonal.py`, `validate_seasonal_nb.py`, `validate_decomp.py` — run these after
any change to `models.py`. Each checks, in order: degeneracy (does the extension reduce
exactly to its parent?), then normalisation and conjugacy, then mechanism.

### Experiment runners

Chunked so each completes in about a minute. Most append to their output file, so delete
the CSV before re-running a cell.

| Script | Produces |
|---|---|
| `run_chunk.py`, `run_chunk2.py` … `run_chunk5.py` | `fa_<regime>.csv`, `ch_<regime>.csv` (base grid, by detector group) |
| `analyze_seasonal.py` | merges the above into `seasonal_fa.csv`, `seasonal_ch.csv` |
| `run_null_ext.py` | `fa_ext_<regime>.csv`, `pin_<regime>.csv` (extended threshold sweep + pinning) |
| `run_causal.py` | `causal_fa.csv`, `causal_ch.csv` — **the canonical grid** |
| `make_operating_table.py` | `chance_hit.csv`, `causal_operating_points.csv` |
| `run_rcurve.py` | `rcurve_all_combined.csv` (dispersion plug-in sweep) |
| `run_mag.py` | `mag_all.csv` (change-magnitude sweep) |
| `run_sparse.py` | `sparse_fa.csv`, `sparse_ch.csv` |
| `run_union_causal.py` | `union_causal.csv` (union ensemble, held-out calibration) |
| `run_union.py`, `run_union2.py`, `run_union_holdout.py` | earlier union variants |
| `run_bmamax.py` | `bmamax_<regime>.csv` (the failed max-over-models repair) |
| `run_attribution.py` | `attribution_oracle.csv` |
| `run_mp.py` | `mp_seasonal.csv` (C1, rate-preserving seasonal change) |
| `run_tstar.py` | `tstar.csv` (C4, injection time) |
| `run_shape.py` | `shape_results.csv` (C4, pulse and ramp) |
| `run_altgen.py` | `altgen_fa.csv`, `altgen_ch.csv` (C5, out-of-family generator) |
| `run_robust.py` | `robustness.csv` (sensitivity to *k* and λ) |
| `m5_prep.py` → `m5_run.py` → `m5_analyze.py` | `m5_selected.npz`, `m5_sig_*.npy`, `m5_fa.csv`, `m5_results.csv` |
| `make_thesis_figs.py` | all seven thesis figures |

---

## Where every table and figure comes from

Numbering follows the submitted thesis. "S" prefixes the supplement.

### Figures

| # | File | Regenerate with | From |
|---|---|---|---|
| 1 | `fig_bocpd.pdf` | `python code/make_thesis_figs.py bocpd_demo` | generated in-script |
| 2 | `fig_demo.pdf` | `python code/make_thesis_figs.py demo` | generated in-script (seed 8010) |
| 3 | `fig_floors.pdf` | `python code/make_thesis_figs.py floors` | `seasonal_fa.csv`, `pin_*.csv` |
| 4 | `fig_rcurve.pdf` | `python code/make_thesis_figs.py rcurve` | `rcurve_all_combined.csv` |
| 5 | `fig_bma.pdf` | `python code/make_thesis_figs.py bma` | generated in-script |
| 6 (S) | `fig_m5.pdf` | `python code/make_thesis_figs.py m5` | `m5_fa.csv` |
| 7 (S) | `fig_mag.pdf` | `python code/make_thesis_figs.py mag` | `mag_all.csv` |

`python code/make_thesis_figs.py all` regenerates all seven, into `figures/`.

### Tables

| # | Contents | Source file(s) | Produced by |
|---|---|---|---|
| 1 | Notation | — | — |
| 2 | The observation-model ladder | — | — |
| 3 | False-alarm floors and pinning fractions | `seasonal_fa.csv`, `fa_ext_*.csv`, `pin_*.csv` | `run_chunk*.py`, `run_null_ext.py` |
| 4 | Operating points, both budgets | `causal_operating_points.csv` | `make_operating_table.py` |
| 5 | The calibrated union | `union_causal.csv` | `run_union_causal.py` |
| 6 | M5, operational budget | `m5_results.csv` | `m5_analyze.py` |
| 7 | The sparse regime | `sparse_fa.csv`, `sparse_ch.csv` | `run_sparse.py` |
| 8 (S) | Oracle-split attribution | `attribution_oracle.csv` | `run_attribution.py` |
| 9 (S) | Union, strict budget | `union_causal.csv` | `run_union_causal.py` |
| 10 (S) | Injection-time sensitivity (C4) | `tstar.csv` | `run_tstar.py` |
| 11 (S) | Change-shape robustness (C4) | `shape_results.csv` | `run_shape.py` |
| 12 (S) | Out-of-family generator (C5) | `altgen_fa.csv`, `altgen_ch.csv` | `run_altgen.py` |
| 13 (S) | M5, strict budget | `m5_results.csv` | `m5_analyze.py` |

---

## The M5 data

The raw M5 Forecasting – Accuracy dataset (~430 MB) is **not** redistributed here; it is
Kaggle's to license. Download it from
<https://www.kaggle.com/competitions/m5-forecasting-accuracy/data> and put
`sales_train_evaluation.csv` and `calendar.csv` in a directory `m5_data/` **inside this
repository** (it is git-ignored).

You only need it to re-run `m5_prep.py`. The 120 selected series are already included as
`m5_selected.npz` (24 KB) with `m5_selected_meta.csv`, and the cached detector signals as
`m5_sig_*.npy`, so `m5_analyze.py` reproduces every M5 number in the thesis without the
download.

---

## Conventions

Fixed throughout, and changing any of them invalidates comparison with the thesis:

* `T = 364`, change injected at `t* = 182`, scoring window 28 days
* refractory 10 days, alarm warm-up 21 days, detection statistic `P(run length ≤ k)` with `k = 10`
* constant hazard, `λ = 200`
* threshold sweep: fixed 24-point grid to 0.999
* budgets: strict ≤ 2 and operational ≤ 12 alarms/year
* `n = 30` series per synthetic condition; `n = 40` per M5 stratum
* seeds: nulls `1000+i`, changed series `8000+i`, held-out nulls `3000+i`, M5 injections `9000+i` — shared across detectors so that comparisons are paired
* plug-in warm-ups: 56 days (counts profile), 84 days (size profile and all dispersion estimators, `est_window=84`)

Two notes that cost real debugging time and are worth repeating:

1. **pandas reads the string `"null"` as `NaN`.** Several result files use `null` as a
   condition label. Load them with `keep_default_na=False`, or filter with `.isna()`.
2. **Dividing counts by the seasonal exposure is not deseasonalisation** for zero-heavy
   data — it inflates trough-day variance by `1/e²` and moves the dispersion estimate the
   wrong way. Compute dispersion *within* day-of-week subseries instead.

---

## What is not here

* The raw M5 dataset (see above), and the UCI Online Retail and car-parts series, which
  were used only to calibrate the synthetic regimes.
* The thesis LaTeX source. `figures/` holds the seven figures as submitted.
* Some runners *append* to their output rather than overwriting it, so that a regime can be
  run in chunks. The committed CSVs are the ones the thesis quotes; delete a file in
  `results/` before regenerating it if you want a clean run.

## Licence

CC BY 4.0 — see `LICENSE`. The engine was validated against the reference Python
implementation of Adams–MacKay BOCPD by Johannes Kulick
(<https://github.com/hildensia/bayesian_changepoint_detection>, v0.4), whose `StudentT`
observation model `GaussianUPM` reproduces to a maximum absolute difference of
1.2 × 10⁻¹⁵ in the run-length posterior.
