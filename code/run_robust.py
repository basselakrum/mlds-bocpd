"""Robustness of the key ordering to k and hazard lambda (strong_seasonal,
level change, SeasonalNB vs SeasonalDecomp)."""
from functools import partial
import numpy as np, pandas as pd
from bocpd import bocpd, constant_hazard, prob_short_run
from harness import generate, make_detector, flags_from_signal, score
from paths import FIGURES, dat, fig, m5_raw, res

THRESH = np.round(np.concatenate([np.linspace(0.10, 0.90, 17),
                                  [0.93, 0.95, 0.97, 0.985, 0.99, 0.995, 0.999]]), 3)
VARIANTS = [(10, 200), (5, 200), (20, 200), (10, 100), (10, 400)]
rows = []
for k, lam in VARIANTS:
    for det in ("SeasonalNB", "SeasonalDecomp"):
        falses = {th: [] for th in THRESH}
        hits = {th: [] for th in THRESH}; delays = {th: [] for th in THRESH}
        for i in range(30):
            for kind, seed in (("null", 1000 + i), ("level", 8000 + i)):
                counts, cp = generate("strong_seasonal", None if kind == "null" else "level",
                                      seed=seed)
                R, _ = bocpd(counts, make_detector(det, counts), partial(constant_hazard, lam))
                sig = prob_short_run(R, k=k)
                for th in THRESH:
                    fl = flags_from_signal(sig, th)
                    if kind == "null":
                        falses[th].append(score(fl, None)[2])
                    else:
                        h, d, _ = score(fl, cp)
                        hits[th].append(h)
                        if not np.isnan(d): delays[th].append(d)
        for th in THRESH:
            rows.append(dict(k=k, lam=lam, detector=det, thresh=th,
                             fa=float(np.mean(falses[th])),
                             recall=float(np.mean(hits[th])),
                             delay=float(np.median(delays[th])) if delays[th] else np.nan))
    print(f"k={k} lam={lam}: done", flush=True)
pd.DataFrame(rows).to_csv(res("robustness.csv"), index=False)
