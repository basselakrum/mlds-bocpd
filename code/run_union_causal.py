"""Union ensemble on the CAUSAL grid (est_window=84), with held-out FA.

Coherent with the F17 recommendation: components use warm-up-only plug-ins and
per-component thresholds come from the causal null calibration (causal_fa.csv).
Both splits (half = budget/2, slack = budget/1.5 per component) are calibrated,
then evaluated in-sample (seeds 1000+i), held-out (fresh nulls 3000+i), and on
the four change types (seeds 8000+i).

Usage: python3 run_union_causal.py <regime>   -> appends union_causal.csv
"""
import os
import sys

import numpy as np
import pandas as pd

from harness import (CHANGES, detector_signal, flags_from_signal, generate,
                     score)
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
fa = pd.read_csv(res("causal_fa.csv"))
COMP2 = ("SeasonalNB", "SeasonalDecomp")
EW, N = 84, 30


def comp_thresh(det, sub):
    g = fa[(fa.profile == regime) & (fa.detector == det)]
    ok = g[g.fa_per_series <= sub]
    return float(ok.thresh.min()) if len(ok) else 1.1


cache = {}
for i in range(N):
    for kind in ("null", "holdout") + tuple(CHANGES):
        seed = {"null": 1000 + i, "holdout": 3000 + i}.get(kind, 8000 + i)
        counts, cp = generate(regime, None if kind in ("null", "holdout")
                              else kind, seed=seed)
        for d in COMP2:
            cache[(kind, i, d)] = detector_signal(d, counts, est_window=EW)
        cache[(kind, i, "cp")] = cp
print("signals cached", flush=True)


def union_flags(kind, i, ths):
    merged = sorted(f for d in COMP2
                    for f in flags_from_signal(cache[(kind, i, d)], ths[d]))
    flags, last = [], -10 ** 9
    for f in merged:
        if f - last > 10:
            flags.append(f)
            last = f
    return flags


rows = []
for budget in (2.0, 12.0):
    for split_label, sub in (("half", budget / 2), ("slack", budget / 1.5)):
        ths = {d: comp_thresh(d, sub) for d in COMP2}
        fa_in = float(np.mean([len(union_flags("null", i, ths))
                               for i in range(N)]))
        fa_out = float(np.mean([len(union_flags("holdout", i, ths))
                                for i in range(N)]))
        for c in CHANGES:
            hits, dls = [], []
            for i in range(N):
                h, d, _ = score(union_flags(c, i, ths), cache[(c, i, "cp")])
                hits.append(h)
                if not np.isnan(d):
                    dls.append(d)
            rows.append(dict(regime=regime, budget=budget, split=split_label,
                             th_snb=ths["SeasonalNB"],
                             th_sdec=ths["SeasonalDecomp"],
                             insample_fa=fa_in, holdout_fa=fa_out, change=c,
                             recall=float(np.mean(hits)),
                             delay=float(np.median(dls)) if dls else np.nan))
out = res("union_causal.csv")
pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out),
                          index=False)
print(f"{regime}: done")
