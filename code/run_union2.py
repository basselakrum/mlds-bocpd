import sys
import numpy as np, pandas as pd
from harness import CHANGES, detector_signal, flags_from_signal, generate, score
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
fa = pd.read_csv(res("seasonal_fa.csv"))
COMP2 = ("SeasonalNB", "SeasonalDecomp")

# cache signals once per (series, detector)
cache = {}
for i in range(30):
    for kind in ("null",) + tuple(CHANGES):
        seed = 1000 + i if kind == "null" else 8000 + i
        counts, cp = generate(regime, None if kind == "null" else kind, seed=seed)
        for d in COMP2:
            cache[(kind, i, d)] = detector_signal(d, counts)
        cache[(kind, i, "cp")] = cp
print("signals cached", flush=True)

def comp_thresh(det, sub):
    g = fa[(fa.profile == regime) & (fa.detector == det)]
    ok = g[g.fa_per_series <= sub]
    return float(ok.thresh.min()) if len(ok) else 1.1

rows = []
for budget in (2.0, 12.0):
    for split_label, sub in (("half", budget / 2), ("slack", budget / 1.5)):
        ths = {d: comp_thresh(d, sub) for d in COMP2}
        nf, res = [], {c: ([], []) for c in CHANGES}
        for i in range(30):
            for kind in ("null",) + tuple(CHANGES):
                merged = sorted(f for d in COMP2
                                for f in flags_from_signal(cache[(kind, i, d)], ths[d]))
                flags, last = [], -10**9
                for f in merged:
                    if f - last > 10:
                        flags.append(f); last = f
                if kind == "null":
                    nf.append(len(flags))
                else:
                    h, dl, _ = score(flags, cache[(kind, i, "cp")])
                    res[kind][0].append(h)
                    if not np.isnan(dl):
                        res[kind][1].append(dl)
        realized = float(np.mean(nf))
        for c in CHANGES:
            rows.append(dict(regime=regime, budget=budget, split=split_label,
                             realized_fa=realized, calibrated=realized <= budget,
                             change=c, recall=float(np.mean(res[c][0])),
                             delay=float(np.median(res[c][1])) if res[c][1] else np.nan))
pd.DataFrame(rows).to_csv(res(f"union2_{regime}.csv"), index=False)
print(f"{regime}: done")
