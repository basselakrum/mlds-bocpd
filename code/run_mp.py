"""Rate-preserving seasonal control (change="seasonal_mp").

Same changed-series seeds (8000+i) as the master grid, so results pair with
the plain "seasonal" column in seasonal_ch.csv. Nulls are untouched by the
control, so operating points come from the existing master FA table
(seasonal_fa.csv) -- no new null calibration needed. Threshold grid is read
from the master FA table so the merge is exact.

Usage: python3 run_mp.py <regime> <detector> [<detector> ...]
Appends to mp_seasonal.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

from harness import detector_signal, flags_from_signal, generate, score
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
dets = sys.argv[2:]
ths = sorted(pd.read_csv(res("seasonal_fa.csv")).thresh.unique())

rows = []
for det in dets:
    hits = {th: [] for th in ths}
    delays = {th: [] for th in ths}
    for i in range(30):
        counts, cp = generate(regime, "seasonal_mp", seed=8000 + i)
        sig = detector_signal(det, counts)
        for th in ths:
            h, d, _ = score(flags_from_signal(sig, th), cp)
            hits[th].append(h)
            if not np.isnan(d):
                delays[th].append(d)
    for th in ths:
        rows.append(dict(profile=regime, change="seasonal_mp", detector=det,
                         thresh=th, recall=float(np.mean(hits[th])),
                         median_delay=(float(np.median(delays[th]))
                                       if delays[th] else np.nan),
                         n_hit=len(delays[th])))
    print(f"[{regime}] seasonal_mp: {det} done", flush=True)

out = res("mp_seasonal.csv")
pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out),
                          index=False)
