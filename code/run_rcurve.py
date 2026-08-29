"""Power vs plugged-in r for SeasonalNB (decides how C3 gets framed).

For each r on a grid, run SeasonalNB with that r FIXED (profile still
estimated per series from the warm-up window), on null series (FA
calibration) and on all four change types. Usage:

    python run_rcurve.py <regime> <r1> <r2> ...

Writes rcurve_<regime>_<r-tag>.csv with tidy rows.
"""
import sys

import numpy as np
import pandas as pd

from bocpd import bocpd, constant_hazard, prob_short_run
from functools import partial

from harness import (CHANGES, estimate_weekly_profile, flags_from_signal,
                     generate, score)
from models import SeasonalNegBinomialUPM
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
r_values = [float(v) for v in sys.argv[2:]]
N = 30
THRESH = np.round(np.concatenate([np.linspace(0.10, 0.90, 17),
                                  [0.93, 0.95, 0.97, 0.985]]), 3)


def signal(counts, r):
    upm = SeasonalNegBinomialUPM(r=r, profile=estimate_weekly_profile(counts))
    R, _ = bocpd(counts, upm, partial(constant_hazard, 200))
    return prob_short_run(R, k=10)


rows = []
for r in r_values:
    # null calibration
    falses = {th: [] for th in THRESH}
    for i in range(N):
        counts, _ = generate(regime, None, seed=1000 + i)
        sig = signal(counts, r)
        for th in THRESH:
            _, _, nf = score(flags_from_signal(sig, th), None)
            falses[th].append(nf)
    for th in THRESH:
        rows.append(dict(regime=regime, r=r, change="null", thresh=th,
                         fa_per_series=float(np.mean(falses[th])),
                         recall=np.nan, median_delay=np.nan))
    # changed series
    for change in CHANGES:
        hits = {th: [] for th in THRESH}
        delays = {th: [] for th in THRESH}
        for i in range(N):
            counts, cp = generate(regime, change, seed=8000 + i)
            sig = signal(counts, r)
            for th in THRESH:
                h, d, _ = score(flags_from_signal(sig, th), cp)
                hits[th].append(h)
                if not np.isnan(d):
                    delays[th].append(d)
        for th in THRESH:
            rows.append(dict(regime=regime, r=r, change=change, thresh=th,
                             fa_per_series=np.nan,
                             recall=float(np.mean(hits[th])),
                             median_delay=float(np.median(delays[th]))
                             if delays[th] else np.nan))
    print(f"{regime} r={r}: done", flush=True)

tag = "-".join(f"{v:g}" for v in r_values)
pd.DataFrame(rows).to_csv(res(f"rcurve_{regime}_{tag}.csv"), index=False)
print(f"saved rcurve_{regime}_{tag}.csv")
