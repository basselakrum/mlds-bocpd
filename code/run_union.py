"""Union ensemble: alarm when ANY component fires, FA budget split 4 ways."""
import sys
import numpy as np, pandas as pd
from harness import BMA_COMPONENTS as COMP
from harness import CHANGES, detector_signal, flags_from_signal, generate, score
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
fa = pd.read_csv(res("seasonal_fa.csv"))

def comp_thresh(det, sub_budget):
    g = fa[(fa.profile == regime) & (fa.detector == det)]
    ok = g[g.fa_per_series <= sub_budget]
    return float(ok.thresh.min()) if len(ok) else 1.1   # 1.1 = never fires

rows = []
for budget in (2.0, 12.0):
    ths = {d: comp_thresh(d, budget / len(COMP)) for d in COMP}
    nf_list, res = [], {c: ([], []) for c in CHANGES}
    for i in range(30):
        # null
        counts, _ = generate(regime, None, seed=1000 + i)
        sigs = {d: detector_signal(d, counts) for d in COMP}
        merged = sorted(f for d in COMP for f in flags_from_signal(sigs[d], ths[d]))
        flags, last = [], -10**9
        for f in merged:
            if f - last > 10: flags.append(f); last = f
        nf_list.append(len(flags))
        # changes
        for c in CHANGES:
            counts, cp = generate(regime, c, seed=8000 + i)
            sigs = {d: detector_signal(d, counts) for d in COMP}
            merged = sorted(f for d in COMP for f in flags_from_signal(sigs[d], ths[d]))
            flags, last = [], -10**9
            for f in merged:
                if f - last > 10: flags.append(f); last = f
            h, dl, _ = score(flags, cp)
            res[c][0].append(h)
            if not np.isnan(dl): res[c][1].append(dl)
    for c in CHANGES:
        rows.append(dict(profile=regime, budget=budget, change=c,
                         realized_fa=float(np.mean(nf_list)),
                         recall=float(np.mean(res[c][0])),
                         delay=float(np.median(res[c][1])) if res[c][1] else np.nan))
    print(f"{regime} budget {budget}: realized null FA = {np.mean(nf_list):.2f}", flush=True)
pd.DataFrame(rows).to_csv(res(f"union_{regime}.csv"), index=False)
