"""M5 external validation, step 1: select and stratify real series.

Takes the LAST 364 days of sales_train_evaluation (d_1578..d_1941, ending
2016-06-19) so every convention transfers unchanged from the harness (T=364,
t*=182, warm-ups 56/84 d, est_window=84). Series must be alive and estimable:
>= 8 demand days in the first 84 (plug-ins need data) and >= 10% overall.

Strata (analogues of the synthetic regimes, by window statistics):
  A_frequent   zero_frac < 0.40, Fano < 3    ~ near_poisson
  B_lumpy      zero_frac < 0.40, Fano >= 3   ~ overdispersed
  C_intermittent 0.40 <= zero_frac <= 0.85   ~ high-intermittency
40 series per stratum, rng seed 42. Output: m5_selected.npz (counts, int16)
+ m5_selected_meta.csv (ids, stats, stratum, weekday of window start).
"""
import numpy as np
import pandas as pd
from paths import FIGURES, dat, fig, m5_raw, res

D0, D1 = 1578, 1941
cols = ["id"] + [f"d_{i}" for i in range(D0, D1 + 1)]
dt = {f"d_{i}": "int16" for i in range(D0, D1 + 1)}
sales = pd.read_csv(m5_raw("sales_train_evaluation.csv"),
                    usecols=cols, dtype=dt)
X = sales[cols[1:]].to_numpy(dtype=np.int16)
ids = sales["id"].to_numpy()
print("loaded:", X.shape, flush=True)

zero_frac = (X == 0).mean(axis=1)
mean = X.mean(axis=1)
var = X.var(axis=1)
fano = np.divide(var, mean, out=np.full(len(mean), np.nan), where=mean > 0)
warm_demand = (X[:, :84] > 0).sum(axis=1)

alive = (warm_demand >= 8) & (zero_frac <= 0.85) & (mean > 0.2)
strat = np.full(len(ids), "none", dtype=object)
strat[alive & (zero_frac < 0.40) & (fano < 3)] = "A_frequent"
strat[alive & (zero_frac < 0.40) & (fano >= 3)] = "B_lumpy"
strat[alive & (zero_frac >= 0.40)] = "C_intermittent"

rng = np.random.default_rng(42)
keep = []
for s in ("A_frequent", "B_lumpy", "C_intermittent"):
    pool = np.where(strat == s)[0]
    print(f"{s}: pool {len(pool)}")
    keep += list(rng.choice(pool, size=40, replace=False))
keep = np.array(keep)

cal = pd.read_csv(m5_raw("calendar.csv"))
wd0 = cal.loc[cal.d == f"d_{D0}", "weekday"].iloc[0]

np.savez_compressed(dat("m5_selected.npz"), counts=X[keep].astype(np.int16))
meta = pd.DataFrame(dict(idx=np.arange(len(keep)), id=ids[keep],
                         stratum=strat[keep], zero_frac=zero_frac[keep],
                         mean=mean[keep], fano=fano[keep]))
meta["window_start_weekday"] = wd0
meta.to_csv(dat("m5_selected_meta.csv"), index=False)
print(meta.groupby("stratum")[["zero_frac", "mean", "fano"]]
      .median().round(2).to_string())
print("saved 120 series")
