"""Regenerate ladder_floors.png from the EXTENDED threshold sweep + pinning.

Replaces the truncated-sweep version (handover section 6 flagged it stale).
Floor = min FA/yr over the full merged threshold grid (to 0.999) in
seasonal_fa.csv; pinning fraction (share of null days with signal > 0.9999,
pin_<regime>.csv) annotated above each bar -- the F2 diagnostic separating
hard floors (change the model) from soft ones (raise the threshold).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from paths import FIGURES, dat, fig, m5_raw, res

BLUE, RED = "#1b6ca8", "#c62828"
LADDER = ["Gaussian", "Poisson", "SeasonalPoisson", "NB", "SeasonalNBraw",
          "SeasonalNB", "Decomp", "SeasonalDecomp", "FullDecomp", "BMA"]
REGIMES = ["near_poisson", "strong_seasonal", "overdispersed"]

fa = pd.read_csv(res("seasonal_fa.csv"))
floors = fa.groupby(["profile", "detector"]).fa_per_series.min()
pins = pd.concat([pd.read_csv(res(f"pin_{r}.csv")) for r in REGIMES])
pins = pins.set_index(["profile", "detector"]).pinned

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, reg in zip(axes, REGIMES):
    dets = [d for d in LADDER if (reg, d) in floors.index]
    vals = [floors.loc[(reg, d)] for d in dets]
    pin = [pins.get((reg, d), 0.0) for d in dets]
    colors = [RED if p > 0.05 else BLUE for p in pin]
    bars = ax.bar(range(len(dets)), vals, color=colors, alpha=0.85)
    for x, (v, p) in enumerate(zip(vals, pin)):
        label = f"{p:.2f}" if p >= 0.005 else ""
        if label:
            ax.text(x, v + 0.5, label, ha="center", fontsize=7.5)
    ax.set_xticks(range(len(dets)))
    ax.set_xticklabels(dets, rotation=60, ha="right", fontsize=8)
    ax.set_title(reg, fontsize=10)
    ax.axhline(2, color="k", ls=":", lw=0.8)
    ax.axhline(12, color="k", ls="--", lw=0.8)
axes[0].set_ylabel("false-alarm floor (FA/yr, extended sweep)")
handles = [plt.Rectangle((0, 0), 1, 1, color=RED, alpha=0.85),
           plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.85)]
axes[2].legend(handles, ["hard floor (pinning > 0.05)", "soft / no floor"],
               fontsize=8, loc="upper right")
fig.suptitle("Observation-model ladder: honest false-alarm floors "
             "(numbers above bars = pinning fraction)", fontsize=11)
fig.tight_layout()
fig.savefig(FIGURES / "ladder_floors.png", dpi=150)
print("ladder_floors.png regenerated")
