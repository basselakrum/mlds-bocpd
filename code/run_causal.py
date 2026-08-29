"""Causal plug-in control: every estimator sees only counts[:84] (est_window).

Profiles already used 56/84-day warm-ups internally, so this changes ONLY the
three r estimators, making the whole detector strictly causal. Same seeds as
the master grid (nulls 1000+i, changes 8000+i). Null calibration is redone
because the causal detector's FA differs from the master detector's.

Usage: python3 run_causal.py <regime> <detector> [<detector> ...]
Appends to causal_fa.csv / causal_ch.csv (master schema).
"""
import os
import sys

import numpy as np
import pandas as pd

from harness import (CHANGES, detector_signal, flags_from_signal, generate,
                     score)
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
dets = sys.argv[2:]
ths = sorted(pd.read_csv(res("seasonal_fa.csv")).thresh.unique())
EW = 84

fa_rows, ch_rows = [], []
for det in dets:
    falses = {th: [] for th in ths}
    for i in range(30):
        counts, _ = generate(regime, None, seed=1000 + i)
        sig = detector_signal(det, counts, est_window=EW)
        for th in ths:
            _, _, nf = score(flags_from_signal(sig, th), None)
            falses[th].append(nf)
    for th in ths:
        fa_rows.append(dict(profile=regime, detector=det, thresh=th,
                            fa_per_series=float(np.mean(falses[th]))))
    print(f"[{regime}] null: {det} done", flush=True)

    for change in CHANGES:
        hits = {th: [] for th in ths}
        delays = {th: [] for th in ths}
        for i in range(30):
            counts, cp = generate(regime, change, seed=8000 + i)
            sig = detector_signal(det, counts, est_window=EW)
            for th in ths:
                h, d, _ = score(flags_from_signal(sig, th), cp)
                hits[th].append(h)
                if not np.isnan(d):
                    delays[th].append(d)
        for th in ths:
            ch_rows.append(dict(profile=regime, change=change, detector=det,
                                thresh=th, recall=float(np.mean(hits[th])),
                                median_delay=(float(np.median(delays[th]))
                                              if delays[th] else np.nan),
                                n_hit=len(delays[th])))
        print(f"[{regime}] {change}: {det} done", flush=True)

for out, rows in ((res("causal_fa.csv"), fa_rows), (res("causal_ch.csv"), ch_rows)):
    pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out),
                              index=False)
