"""Validate DecompositionUPM before using it in experiments."""
from functools import partial

import numpy as np
from scipy import integrate, stats

from bocpd import bocpd, constant_hazard
from harness import estimate_r_sizes, estimate_size_profile, generate
from models import DecompositionUPM
from synthetic import intermittent_segments

# ---- 1. predictive normalisation (occurrence mass + shifted-size mass) ----
worst = 0.0
xs = np.arange(0, 8000)
for rz in (0.8, 5.0, 25.0):
    for e in (0.4, 1.0, 1.8):
        for c, d, a, b in ((1, 1, 2.5, 1.5), (3, 2, 4.0, 2.0)):
            upm = DecompositionUPM(r_z=rz, size_profile=np.array([e]),
                                   c=c, d=d, a=a, b=b)
            lp = np.array([upm.log_pred_prob(x)[0] for x in xs])
            worst = max(worst, abs(np.exp(lp).sum() - 1.0))
print(f"1. predictive normalisation: worst |sum p(x) - 1| = {worst:.2e}  "
      f"{'PASS' if worst < 1e-6 else 'CHECK'}")

# ---- 2. factorised predictive vs numerical double marginalisation ---------
worst = 0.0
for rz, e, c, d, a, b, x in [(5.0, 0.7, 2.0, 3.0, 2.0, 1.5, 4),
                             (25.0, 1.0, 1.0, 1.0, 3.0, 2.0, 1),
                             (0.8, 1.5, 4.0, 1.0, 1.0, 2.0, 0)]:
    upm = DecompositionUPM(r_z=rz, size_profile=np.array([e]), c=c, d=d, a=a, b=b)
    closed = np.exp(upm.log_pred_prob(x)[0])
    p_occ = c / (c + d)                      # E[pi] under Beta(c,d)
    if x == 0:
        num = 1.0 - p_occ
    else:
        nb, _ = integrate.quad(
            lambda p: stats.nbinom.pmf(x - 1, e * rz, p) * stats.beta.pdf(p, a, b), 0, 1)
        num = p_occ * nb
    worst = max(worst, abs(closed - num))
print(f"2. factorised vs numeric marginalisation: worst diff = {worst:.2e}  "
      f"{'PASS' if worst < 1e-9 else 'CHECK'}")

# ---- 3. update bookkeeping: zero days advance occurrence only -------------
upm = DecompositionUPM(r_z=5.0)
upm.update(4.0)   # demand day
upm.update(0.0)   # zero day
ok = (len(upm.c) == 3 and len(upm.a) == 3
      and upm.c[2] == 2.0 and upm.d[2] == 2.0        # oldest hyp: o=1 then o=0
      and upm.a[2] == 6.0 and upm.b[2] == 4.0)       # size stream: only x=4 absorbed
print(f"3. zero-day bookkeeping (arrays grow, size posterior frozen): "
      f"{'PASS' if ok else 'FAIL'}")

# ---- 4. mechanism: detects rate change in intermittent series --------------
data, cps = intermittent_segments(seg_rates=(0.3, 1.5, 0.2), seg_len=150, seed=1)
upm = DecompositionUPM(r_z=estimate_r_sizes(data))
R, _ = bocpd(data, upm, partial(constant_hazard, 200))
from bocpd import prob_short_run
ps = prob_short_run(R, k=10)
print(f"4. intermittent series (true cps at {cps}): "
      f"signal at cp+15: {ps[cps[0]+15]:.2f}, {ps[cps[1]+15]:.2f}; "
      f"median elsewhere: {np.median(ps[60:140]):.2f}")

# ---- 5. plug-in values on the harness regimes ------------------------------
print("5. size-stream r_z estimates (shifted parametrisation):")
for regime in ("near_poisson", "strong_seasonal", "overdispersed"):
    flat, seas = [], []
    for i in range(20):
        counts, _ = generate(regime, None, seed=4000 + i)
        sp = estimate_size_profile(counts)
        flat.append(estimate_r_sizes(counts))
        seas.append(estimate_r_sizes(counts, sp))
    print(f"   {regime:<16} flat r_z={np.median(flat):6.2f}   "
          f"within-dow r_z={np.median(seas):6.2f}")
