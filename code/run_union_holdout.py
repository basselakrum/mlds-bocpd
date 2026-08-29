"""Held-out validation of the union ensemble's null calibration (F13).

run_union2.py chose per-component thresholds from the master FA table and
reported realized joint FA on the SAME 30 nulls (seeds 1000+i) that built that
table -- in-sample. Here the identical configuration (same comp_thresh rule,
same thresholds) is evaluated on FRESH nulls (seeds 3000+i, never used
anywhere). If held-out realized FA stays at/below budget, the F13 calibration
claim stands.

Usage: python3 run_union_holdout.py <regime>   -> appends union_holdout.csv
"""
import os
import sys

import numpy as np
import pandas as pd

from harness import detector_signal, flags_from_signal, generate
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
fa = pd.read_csv(res("seasonal_fa.csv"))
COMP2 = ("SeasonalNB", "SeasonalDecomp")
HOLDOUT_SEED0, N = 3000, 30


def comp_thresh(det, sub):
    g = fa[(fa.profile == regime) & (fa.detector == det)]
    ok = g[g.fa_per_series <= sub]
    return float(ok.thresh.min()) if len(ok) else 1.1


# cache held-out null signals once per component
cache = {}
for i in range(N):
    counts, _ = generate(regime, None, seed=HOLDOUT_SEED0 + i)
    for d in COMP2:
        cache[(i, d)] = detector_signal(d, counts)
print("held-out signals cached", flush=True)

rows = []
for budget in (2.0, 12.0):
    for split_label, sub in (("half", budget / 2), ("slack", budget / 1.5)):
        ths = {d: comp_thresh(d, sub) for d in COMP2}
        nf = []
        for i in range(N):
            merged = sorted(f for d in COMP2
                            for f in flags_from_signal(cache[(i, d)], ths[d]))
            flags, last = [], -10 ** 9
            for f in merged:
                if f - last > 10:
                    flags.append(f)
                    last = f
            nf.append(len(flags))
        rows.append(dict(regime=regime, budget=budget, split=split_label,
                         th_snb=ths["SeasonalNB"], th_sdec=ths["SeasonalDecomp"],
                         holdout_fa=float(np.mean(nf)),
                         holdout_se=float(np.std(nf) / np.sqrt(N)),
                         within_budget=float(np.mean(nf)) <= budget))
out = res("union_holdout.csv")
pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out),
                          index=False)
print(f"{regime}: done")
