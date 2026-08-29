"""Chance-corrected operating-point table for the causal grid (F19 fix).

Step 1: empirical chance-hit rate per (profile, detector, threshold): the
fraction of causal null series (seeds 1000+i) with >= 1 flag inside the
scoring window [t*, t*+28] -- what 'recall' a change-blind detector earns for
free at that operating point. Saved to chance_hit.csv.

Step 2: operating points at budgets <=2 / <=12 from causal_fa + causal_ch
(recall-max feasible threshold, the operating_point convention), each with
op-FA, chance, and excess = recall - chance. Saved to
causal_operating_points.csv -- the table the write-up should quote.
"""
import numpy as np
import pandas as pd

from harness import detector_signal, flags_from_signal, generate
from paths import FIGURES, dat, fig, m5_raw, res

T_STAR, WIN, EW, N = 182, 28, 84, 30
CELLS = [("near_poisson", ["NB", "SeasonalNB", "SeasonalDecomp", "FullDecomp"]),
         ("strong_seasonal", ["NB", "SeasonalNB", "SeasonalDecomp",
                              "FullDecomp"]),
         ("overdispersed", ["NB", "SeasonalNB"])]

fa = pd.read_csv(res("causal_fa.csv"))
ch = pd.read_csv(res("causal_ch.csv"))
ths = sorted(fa.thresh.unique())

rows = []
for reg, dets in CELLS:
    for det in dets:
        sigs = []
        for i in range(N):
            c, _ = generate(reg, None, seed=1000 + i)
            sigs.append(detector_signal(det, c, est_window=EW))
        for th in ths:
            hit = [1 if any(T_STAR <= f <= T_STAR + WIN
                            for f in flags_from_signal(s, th)) else 0
                   for s in sigs]
            rows.append(dict(profile=reg, detector=det, thresh=th,
                             chance_hit=float(np.mean(hit))))
        print(f"{reg}/{det} chance done", flush=True)
chance = pd.DataFrame(rows)
chance.to_csv(res("chance_hit.csv"), index=False)

M = (ch.merge(fa, on=["profile", "detector", "thresh"])
       .merge(chance, on=["profile", "detector", "thresh"]))
out = []
for budget in (2.0, 12.0):
    ok = M[M.fa_per_series <= budget]
    best = ok.loc[ok.groupby(["profile", "change", "detector"])
                    ["recall"].idxmax()]
    for _, r in best.iterrows():
        out.append(dict(profile=r.profile, change=r.change, detector=r.detector,
                        budget=budget, thresh=r.thresh, op_fa=r.fa_per_series,
                        recall=r.recall, chance=r.chance_hit,
                        excess=r.recall - r.chance_hit,
                        median_delay=r.median_delay))
pd.DataFrame(out).to_csv(res("causal_operating_points.csv"), index=False)
print("causal_operating_points.csv written")
