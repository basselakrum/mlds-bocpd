"""Power-vs-magnitude sweep. Usage: python run_mag.py <regime> change:mag [...]"""
import sys

import numpy as np
import pandas as pd

from harness import CHANGES, detector_signal, flags_from_signal, generate, score
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
conds = [(tok.split(":")[0], float(tok.split(":")[1])) for tok in sys.argv[2:]]
DET = ("NB", "SeasonalNB", "SeasonalDecomp", "FullDecomp")
N = 30
THRESH = np.round(np.concatenate([np.linspace(0.10, 0.90, 17),
                                  [0.93, 0.95, 0.97, 0.985]]), 3)

rows = []
for change, mag in conds:
    for det in DET:
        hits = {th: [] for th in THRESH}
        delays = {th: [] for th in THRESH}
        for i in range(N):
            counts, cp = generate(regime, change, seed=8000 + i, mag=mag)
            sig = detector_signal(det, counts)
            for th in THRESH:
                h, d, _ = score(flags_from_signal(sig, th), cp)
                hits[th].append(h)
                if not np.isnan(d):
                    delays[th].append(d)
        for th in THRESH:
            rows.append(dict(profile=regime, change=change, mag=mag, detector=det,
                             thresh=th, recall=float(np.mean(hits[th])),
                             median_delay=float(np.median(delays[th]))
                             if delays[th] else np.nan))
    print(f"{regime} {change} x{mag}: done", flush=True)
tag = "_".join(f"{c}{m:g}" for c, m in conds)
pd.DataFrame(rows).to_csv(res(f"mag_{regime}_{tag}.csv"), index=False)
