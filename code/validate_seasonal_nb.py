"""Validate SeasonalNegBinomialUPM before using it in experiments."""
from functools import partial

import numpy as np
from scipy import integrate, stats

from bocpd import bocpd, constant_hazard
from harness import estimate_r, estimate_weekly_profile, generate
from models import NegBinomialUPM, SeasonalNegBinomialUPM

# ---- 1. degeneracy: flat profile == NegBinomialUPM -------------------------
data, _ = generate("near_poisson", None, T=200, seed=42)
R_nb, _ = bocpd(data, NegBinomialUPM(r=8.0, a=1.0, b=1.0), partial(constant_hazard, 200))
R_sn, _ = bocpd(data, SeasonalNegBinomialUPM(r=8.0, profile=np.ones(7), a=1.0, b=1.0),
                partial(constant_hazard, 200))
d1 = float(np.nanmax(np.abs(R_nb - R_sn)))
print(f"1. flat-profile degeneracy: max|R_nb - R_snb| = {d1:.2e}  "
      f"{'PASS' if d1 == 0.0 else 'CHECK'}")

# ---- 2. predictive normalisation --------------------------------------------
worst = 0.0
xs = np.arange(0, 6000)
for r in (0.8, 5.0, 25.0):
    for e in (0.31, 1.0, 1.9):
        for a, b in ((1.0, 1.0), (4.0, 2.5)):
            upm = SeasonalNegBinomialUPM(r=r, profile=np.array([e]), a=a, b=b)
            lp = np.array([upm.log_pred_prob(x)[0] for x in xs])
            worst = max(worst, abs(np.exp(lp).sum() - 1.0))
print(f"2. predictive normalisation: worst |sum p(x) - 1| = {worst:.2e}  "
      f"{'PASS' if worst < 1e-6 else 'CHECK'}")

# ---- 3. conjugacy vs numerical marginalisation over p ~ Beta(a,b) ----------
worst = 0.0
for r, e, a, b, x in [(5.0, 0.4, 2.0, 1.5, 3), (0.8, 1.7, 1.0, 1.0, 12),
                      (25.0, 1.0, 3.0, 2.0, 0)]:
    upm = SeasonalNegBinomialUPM(r=r, profile=np.array([e]), a=a, b=b)
    closed = np.exp(upm.log_pred_prob(x)[0])
    num, _ = integrate.quad(
        lambda p: stats.nbinom.pmf(x, e * r, p) * stats.beta.pdf(p, a, b), 0, 1)
    worst = max(worst, abs(closed - num))
print(f"3. conjugacy (closed-form vs numeric): worst diff = {worst:.2e}  "
      f"{'PASS' if worst < 1e-9 else 'CHECK'}")

# ---- 4. r-hat: raw vs exposure-aware on seasonal series --------------------
print("4. r-hat raw vs deseasonalised (true size-r shown per regime):")
for regime, true_r in [("near_poisson", 25.0), ("strong_seasonal", 25.0),
                       ("overdispersed", 0.8)]:
    raws, desea = [], []
    for i in range(20):
        counts, _ = generate(regime, None, seed=3000 + i)
        prof = estimate_weekly_profile(counts)
        e = prof[np.arange(len(counts)) % 7]
        raws.append(estimate_r(counts))
        desea.append(estimate_r(counts / e))
    print(f"   {regime:<16} true size-r={true_r:<5}  "
          f"raw r-hat={np.median(raws):5.2f}   deseasonalised r-hat={np.median(desea):5.2f}")
