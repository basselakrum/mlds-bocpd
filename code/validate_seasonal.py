"""Validate SeasonalPoissonUPM before using it in experiments.

Checks
------
1. DEGENERACY: with a flat profile (e_t = 1) the run-length posterior must
   equal PoissonGammaUPM's to machine precision (graceful degradation).
2. NORMALISATION: the exposure-NB predictive is a proper pmf for a grid of
   (alpha, beta, e).
3. CONJUGACY: the closed-form predictive equals brute-force numerical
   marginalisation of Poisson(e*lambda) over the Gamma posterior.
4. MECHANISM: on a strongly seasonal null series, the offset model's
   surprise (short-run probability) stays low where plain Poisson's rises.
"""
from functools import partial

import numpy as np
from scipy import integrate, stats

from bocpd import bocpd, constant_hazard, prob_short_run
from harness import estimate_weekly_profile, generate
from models import PoissonGammaUPM, SeasonalPoissonUPM

rng = np.random.default_rng(0)

# ---- 1. degeneracy: flat profile == PoissonGamma ---------------------------
data, _ = generate("near_poisson", None, T=200, seed=42)
R_pg, _ = bocpd(data, PoissonGammaUPM(1.0, 1.0), partial(constant_hazard, 200))
R_sp, _ = bocpd(data, SeasonalPoissonUPM(np.ones(7), 1.0, 1.0),
                partial(constant_hazard, 200))
d1 = float(np.nanmax(np.abs(R_pg - R_sp)))
print(f"1. flat-profile degeneracy: max|R_pg - R_sp| = {d1:.2e}  "
      f"{'PASS' if d1 == 0.0 else 'CHECK'}")

# ---- 2. predictive normalisation -------------------------------------------
worst = 0.0
xs = np.arange(0, 4000)
for a in (0.5, 1.0, 7.3, 40.0):
    for b in (0.3, 1.0, 5.0):
        for e in (0.31, 1.0, 1.9):
            upm = SeasonalPoissonUPM(np.array([e]), a, b)
            lp = np.array([upm.log_pred_prob(x)[0] for x in xs])
            worst = max(worst, abs(np.exp(lp).sum() - 1.0))
print(f"2. predictive normalisation: worst |sum p(x) - 1| = {worst:.2e}  "
      f"{'PASS' if worst < 1e-8 else 'CHECK'}")

# ---- 3. conjugacy vs numerical marginalisation -----------------------------
worst = 0.0
for a, b, e, x in [(2.0, 1.5, 0.4, 3), (7.0, 0.8, 1.7, 12), (1.0, 1.0, 1.0, 0)]:
    upm = SeasonalPoissonUPM(np.array([e]), a, b)
    closed = np.exp(upm.log_pred_prob(x)[0])
    num, _ = integrate.quad(
        lambda lam: stats.poisson.pmf(x, e * lam) * stats.gamma.pdf(lam, a, scale=1 / b),
        0, np.inf)
    worst = max(worst, abs(closed - num))
print(f"3. conjugacy (closed-form vs numeric): worst diff = {worst:.2e}  "
      f"{'PASS' if worst < 1e-9 else 'CHECK'}")

# ---- 4. mechanism on a seasonal null series --------------------------------
data, _ = generate("strong_seasonal", None, T=364, seed=7)
prof = estimate_weekly_profile(data)
sig_pg = prob_short_run(bocpd(data, PoissonGammaUPM(1.0, 1.0),
                              partial(constant_hazard, 200))[0], 10)
sig_sp = prob_short_run(bocpd(data, SeasonalPoissonUPM(prof, 1.0, 1.0),
                              partial(constant_hazard, 200))[0], 10)
w = slice(56, None)  # after the profile warm-up window
print(f"4. seasonal NULL series, P(run<=10) after day 56:")
print(f"   Poisson         mean={sig_pg[w].mean():.3f}  max={sig_pg[w].max():.3f}  "
      f"frac>0.5={float((sig_pg[w] > 0.5).mean()):.3f}")
print(f"   SeasonalPoisson mean={sig_sp[w].mean():.3f}  max={sig_sp[w].max():.3f}  "
      f"frac>0.5={float((sig_sp[w] > 0.5).mean()):.3f}")
print(f"   estimated profile: {np.round(prof, 2)}")
