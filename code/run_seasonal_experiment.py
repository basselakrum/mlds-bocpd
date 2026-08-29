"""Priority 1 experiment: does the conjugate seasonal offset (C2) deliver?

Predictions under test
----------------------
P-A  On seasonal regimes the offset lowers the achievable false-alarm floor
     relative to plain Poisson (seasonality no longer read as surprise).
P-B  It raises seasonal-change recall at matched false-alarm rates
     (the profile is estimated pre-change, so amp->0 becomes a model
     mismatch the offset detector can see and the others cannot).
P-C  (factorisation control) On the overdispersed regime the offset does NOT
     rescue the floor -- it fixes seasonality, not dispersion.

Outputs: seasonal_fa.csv, seasonal_ch.csv, seasonal_floors.png,
seasonal_curves.png, seasonal_demo.png, printed operating-point tables.
"""
from functools import partial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bocpd import bocpd, constant_hazard
from harness import (CHANGES, PROFILES, estimate_weekly_profile, generate,
                     operating_point, run_experiment)
from models import PoissonGammaUPM, SeasonalPoissonUPM
from viz import plot_compare
from paths import FIGURES, dat, fig, m5_raw, res

N = 30
DETECTORS = ("Gaussian", "Poisson", "NB", "SeasonalPoisson")
REGIMES = ("near_poisson", "strong_seasonal", "overdispersed")
THRESH = np.round(np.concatenate([np.linspace(0.10, 0.90, 17),
                                  [0.93, 0.95, 0.97, 0.985]]), 3)
COL = {"Gaussian": "#8d99ae", "Poisson": "#e76f51",
       "NB": "#1b6ca8", "SeasonalPoisson": "#6a4c93"}

# ------------------------------------------------- single-series demo figure
counts, cp = generate("strong_seasonal", "seasonal", T=364, seed=11)
prof = estimate_weekly_profile(counts)
R_sp, _ = bocpd(counts, SeasonalPoissonUPM(prof, 1.0, 1.0), partial(constant_hazard, 200))
R_pg, _ = bocpd(counts, PoissonGammaUPM(1.0, 1.0), partial(constant_hazard, 200))
plot_compare(counts, [cp], R_sp, R_pg,
             titles=("SeasonalPoisson (offset) - seasonal change amp->0",
                     "Plain Poisson-Gamma - same series"),
             path=fig("seasonal_demo.png"), color_left="#6a4c93",
             color_right="#e76f51", as_bar=True)
print("saved -> seasonal_demo.png")

# ------------------------------------------------- Monte Carlo
print(f"running Monte Carlo: {len(REGIMES)} regimes x {len(DETECTORS)} detectors, n={N}")
fa, ch = run_experiment(profiles=REGIMES, detectors=DETECTORS,
                        n=N, thresholds=THRESH, progress=True)
fa.to_csv(res("seasonal_fa.csv"), index=False)
ch.to_csv(res("seasonal_ch.csv"), index=False)

# ------------------------------------------------- false-alarm floors (P-A, P-C)
floors = {p: {d: fa[(fa.profile == p) & (fa.detector == d)]["fa_per_series"].min()
              for d in DETECTORS} for p in REGIMES}
fig, ax = plt.subplots(figsize=(9.5, 4.4))
x = np.arange(len(REGIMES)); w = 0.2
for i, d in enumerate(DETECTORS):
    vals = [floors[p][d] for p in REGIMES]
    ax.bar(x + (i - 1.5) * w, vals, w, color=COL[d], label=d)
    for j, v in enumerate(vals):
        ax.text(j + (i - 1.5) * w, v + 0.4, f"{v:.1f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([f"{p}\n(amp={PROFILES[p]['amp']}, size-r={PROFILES[p]['r']})"
                    for p in REGIMES])
ax.set_ylabel("min achievable false alarms / year")
ax.set_title("False-alarm floor by observation model\n"
             "(offset should cut the floor on seasonal regimes but NOT on overdispersed)")
ax.legend(title="detector")
fig.tight_layout(); fig.savefig(fig("seasonal_floors.png"), dpi=130); plt.close(fig)
print("saved -> seasonal_floors.png")

print("\n=== achievable false-alarm FLOOR (min FA/yr) ===")
print(f"{'regime':<18}" + "".join(f"{d:>17}" for d in DETECTORS))
for p in REGIMES:
    print(f"{p:<18}" + "".join(f"{floors[p][d]:>17.1f}" for d in DETECTORS))

# ------------------------------------------------- matched-FA curves (P-B)
M = ch.merge(fa, on=["profile", "detector", "thresh"])
fig, ax = plt.subplots(len(CHANGES), 2, figsize=(12, 3.4 * len(CHANGES)),
                       sharex="col")
for i, change in enumerate(CHANGES):
    for prof_i, p in enumerate(("near_poisson", "strong_seasonal")):
        a = ax[i, prof_i]
        for d in DETECTORS:
            g = M[(M.profile == p) & (M.change == change) &
                  (M.detector == d)].sort_values("fa_per_series")
            a.plot(g["fa_per_series"], g["recall"], "-o", ms=3, color=COL[d], label=d)
        a.set_ylim(-0.03, 1.03); a.set_xlim(left=-0.5); a.grid(alpha=0.25)
        a.set_ylabel(f"{change}\nrecall" if prof_i == 0 else "")
        if i == 0:
            a.set_title(f"recall vs false-alarm rate - {p}")
            if prof_i == 0:
                a.legend(fontsize=8)
ax[-1, 0].set_xlabel("false alarms per series (~per year)")
ax[-1, 1].set_xlabel("false alarms per series (~per year)")
fig.suptitle("Matched-false-alarm comparison with the seasonal-offset detector", y=1.0)
fig.tight_layout(); fig.savefig(fig("seasonal_curves.png"), dpi=130); plt.close(fig)
print("saved -> seasonal_curves.png")

# ------------------------------------------------- operating-point tables
for budget, label in [(2.0, "STRICT <=2 FA/yr"), (12.0, "LENIENT <=12 FA/yr")]:
    op = operating_point(fa, ch, budget=budget)
    print(f"\n================ best recall (median delay) under {label} ================")
    for p in REGIMES:
        print(f"\n[{p}]")
        print(f"{'change':<15}" + "".join(f"{d:>20}" for d in DETECTORS))
        sub = op[op.profile == p]
        for change in CHANGES:
            cells = []
            for d in DETECTORS:
                r = sub[(sub.change == change) & (sub.detector == d)]
                if len(r) and bool(r.iloc[0]["reached"]):
                    rc, dl = r.iloc[0]["recall"], r.iloc[0]["delay"]
                    cells.append(f"{rc:.2f} ({'%.0f' % dl if not np.isnan(dl) else '-'}d)")
                else:
                    cells.append(f"can't(fl{r.iloc[0]['fa']:.0f})" if len(r) else "-")
            print(f"{change:<15}" + "".join(f"{c:>20}" for c in cells))
print("\ndone.")
