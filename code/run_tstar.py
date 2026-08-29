"""t* sensitivity: does anything depend on the change always landing at 182?

Level + seasonal changes injected at t* in {90, 270} (vs the default 182),
SeasonalNB + SeasonalDecomp, causal plug-ins, seeds 8000+i. Null FA thresholds
come from causal_fa.csv (nulls have no t*, so the calibration is valid at any
window position); the chance-hit rate is measured on the SAME null signals at
the matching window so excess recall is comparable across t*.
t*=90 keeps every plug-in causal (warm-ups end at day 84).

Usage: python3 run_tstar.py <regime>   -> appends tstar.csv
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
EW, N, WIN = 84, 30, 28

null_sigs = {d: [] for d in DETS}
for i in range(N):
    c, _ = generate(regime, None, seed=1000 + i)
    for d in DETS:
        null_sigs[d].append(detector_signal(d, c, est_window=EW))
print("null signals cached", flush=True)

rows = []
for det in DETS:
    g = fa[(fa.profile == regime) & (fa.detector == det)]
    for t_star in (90, 182, 270):
        sigs = {}
        for change in ("level", "seasonal"):
            runs = []
            for i in range(N):
                c, cp = generate(regime, change, t_star=t_star, seed=8000 + i)
                runs.append((detector_signal(det, c, est_window=EW), cp))
            sigs[change] = runs
        for budget in (2.0, 12.0):
            ok = g[g.fa_per_series <= budget]
            if not len(ok):
                continue
            best = None
            for change in ("level", "seasonal"):
                for th in sorted(ok.thresh):
                    rec = np.mean([score(flags_from_signal(s, th), cp, WIN)[0]
                                   for s, cp in sigs[change]])
                    dls = [score(flags_from_signal(s, th), cp, WIN)[1]
                           for s, cp in sigs[change]]
                    dls = [d for d in dls if not np.isnan(d)]
                    if best is None or rec > best[0]:
                        best = (rec, th, np.median(dls) if dls else np.nan)
                rec, th, dl = best
                chance = np.mean([1 if any(t_star <= f <= t_star + WIN
                                           for f in flags_from_signal(s, th))
                                  else 0 for s in null_sigs[det]])
                rows.append(dict(profile=regime, detector=det, change=change,
                                 t_star=t_star, budget=budget, thresh=th,
                                 recall=float(rec), chance=float(chance),
                                 excess=float(rec - chance),
                                 median_delay=float(dl)))
                best = None
        print(f"{det} t*={t_star} done", flush=True)
out = res("tstar.csv")
pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out),
                          index=False)
print(f"{regime}: done")
