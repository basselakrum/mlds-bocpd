"""Transient (pulse) and gradual (ramp) level changes -- robustness stress
test of the abrupt-change assumption (BOCPD's own model of a change).

Level x1.8 injected as: pulse (28 d at post value, then revert) and ramp
(linear over 28 d, then stays). SeasonalNB + SeasonalDecomp, causal plug-ins,
seeds 8000+i, thresholds/budgets from causal_fa.csv. Scored at window 28
(harness convention) AND window 56 (a slow change legitimately needs longer;
for the pulse the wide window also credits detections of the revert edge).
Empirical chance-hit from causal null signals at the matching window.

Usage: python3 run_shape.py <regime>   -> appends shape_results.csv
"""
import os
import sys

import numpy as np
import pandas as pd

from harness import detector_signal, flags_from_signal, generate, score
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
fa = pd.read_csv(res("causal_fa.csv"))
DETS = ("SeasonalNB", "SeasonalDecomp")
EW, N, T_STAR = 84, 30, 182

null_sigs = {d: [] for d in DETS}
for i in range(N):
    c, _ = generate(regime, None, seed=1000 + i)
    for d in DETS:
        null_sigs[d].append(detector_signal(d, c, est_window=EW))
print("null signals cached", flush=True)

rows = []
for det in DETS:
    g = fa[(fa.profile == regime) & (fa.detector == det)]
    for shp in ("pulse", "ramp", "step"):
        runs = []
        for i in range(N):
            c, cp = generate(regime, "level", seed=8000 + i, shape=shp)
            runs.append((detector_signal(det, c, est_window=EW), cp))
        for budget in (2.0, 12.0):
            ok = g[g.fa_per_series <= budget]
            if not len(ok):
                continue
            for win in (28, 56):
                best = None
                for th in sorted(ok.thresh):
                    sc = [score(flags_from_signal(s, th), cp, win)
                          for s, cp in runs]
                    rec = float(np.mean([h for h, _, _ in sc]))
                    dls = [d for _, d, _ in sc if not np.isnan(d)]
                    if best is None or rec > best[0]:
                        best = (rec, th,
                                float(np.median(dls)) if dls else np.nan)
                rec, th, dl = best
                chance = float(np.mean(
                    [1 if any(T_STAR <= f <= T_STAR + win
                              for f in flags_from_signal(s, th)) else 0
                     for s in null_sigs[det]]))
                rows.append(dict(profile=regime, detector=det, shape=shp,
                                 budget=budget, window=win, thresh=th,
                                 recall=rec, chance=chance,
                                 excess=rec - chance, median_delay=dl))
        print(f"{det} {shp} done", flush=True)
out = res("shape_results.csv")
pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out),
                          index=False)
print(f"{regime}: done")
