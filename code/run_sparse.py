"""Sparse-regime run: isolates sales VOLUME from intermittency (they are
confounded in real data, corr(zero-frac, log mean) = -0.93 in M5).
Same protocol as run_causal.py: causal plug-ins, seeds 1000+i / 8000+i.
Usage: python3 run_sparse.py <detector...>  -> appends sparse_fa.csv / sparse_ch.csv
"""
import os, sys
import numpy as np, pandas as pd
from harness import detector_signal, flags_from_signal, generate, score
from paths import FIGURES, dat, fig, m5_raw, res

dets = sys.argv[1:]
ths = sorted(pd.read_csv(res("seasonal_fa.csv")).thresh.unique())
EW, N = 84, 30
fa_rows, ch_rows = [], []
for det in dets:
    falses = {th: [] for th in ths}
    for i in range(N):
        c, _ = generate("sparse", None, seed=1000 + i)
        sig = detector_signal(det, c, est_window=EW)
        for th in ths:
            falses[th].append(score(flags_from_signal(sig, th), None)[2])
    for th in ths:
        fa_rows.append(dict(profile="sparse", detector=det, thresh=th,
                            fa_per_series=float(np.mean(falses[th]))))
    print(f"null: {det} done", flush=True)
    for change in ("level", "intermittency"):
        hits = {th: [] for th in ths}; dl = {th: [] for th in ths}
        for i in range(N):
            c, cp = generate("sparse", change, seed=8000 + i)
            sig = detector_signal(det, c, est_window=EW)
            for th in ths:
                h, d, _ = score(flags_from_signal(sig, th), cp)
                hits[th].append(h)
                if not np.isnan(d): dl[th].append(d)
        for th in ths:
            ch_rows.append(dict(profile="sparse", change=change, detector=det,
                                thresh=th, recall=float(np.mean(hits[th])),
                                median_delay=float(np.median(dl[th])) if dl[th] else np.nan))
        print(f"{change}: {det} done", flush=True)
for out, rows in ((res("sparse_fa.csv"), fa_rows), (res("sparse_ch.csv"), ch_rows)):
    pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
