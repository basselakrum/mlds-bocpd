"""M5 external validation, step 2: injections + detector signals.

Semi-synthetic design: the REAL series is its own paired null; a typed change
is injected at t*=182 of the last-364-day window. Ground truth comes from the
injection, everything else (real zeros, bursts, autocorrelation, calendar) is
untouched M5 data. Injections (rng seed 9000+idx, per series):

  level_down     x_t -> Binomial(x_t, 1/1.8) for t >= t*   (exact thinning)
  level_up       x_t + Binomial(x_boot, 0.8), x_boot drawn from the series'
                 own PRE-window same-weekday days (superposition, ~x1.8 mean)
  intermittency  demand days after t* dropped w.p. 0.5 (occurrence thinning)
  seasonal_flat  RATE-PRESERVING day-of-week flattening (F16): per-dow factor
                 f_d = mean/mean_d (clipped [0.25, 4]); thin if f_d<1, add
                 same-dow bootstrap superposition if f_d>1. E[demand] is
                 preserved; only the weekly shape is removed.

Detectors run causally (est_window=84). Signals are saved so all scoring,
threshold sweeps, chance-hit and excess-recall analysis run without
recomputation (m5_sig_<kind>_<det>.npy, shape 120 x 364).

Usage: python3 m5_run.py <null|level_down|level_up|intermittency|seasonal_flat> <det...>
"""
import sys

import numpy as np

from harness import detector_signal
from paths import FIGURES, dat, fig, m5_raw, res

kind, dets = sys.argv[1], sys.argv[2:]
X = np.load(dat("m5_selected.npz"))["counts"].astype(float)
T, T_STAR, EW = X.shape[1], 182, 84
DOW = np.arange(T) % 7


def inject(x, kind, rng):
    x = x.copy()
    post = np.where(np.arange(T) >= T_STAR)[0]
    if kind == "null":
        return x
    if kind == "level_down":
        x[post] = rng.binomial(x[post].astype(int), 1.0 / 1.8)
    elif kind == "level_up":
        for i in post:
            pool = x[:T_STAR][DOW[:T_STAR] == DOW[i]]
            x[i] += rng.binomial(int(rng.choice(pool)), 0.8)
    elif kind == "intermittency":
        drop = (x > 0) & (rng.random(T) < 0.5)
        drop[:T_STAR] = False
        x[drop] = 0.0
    elif kind == "seasonal_flat":
        m_d = np.array([x[:T_STAR][DOW[:T_STAR] == d].mean()
                        for d in range(7)])
        m = x[:T_STAR].mean()
        f = np.clip(m / np.maximum(m_d, 1e-9), 0.25, 4.0)
        for i in post:
            fd = f[DOW[i]]
            if fd <= 1.0:
                x[i] = rng.binomial(int(x[i]), fd)
            else:
                extra = fd - 1.0
                pool = x[:T_STAR][DOW[:T_STAR] == DOW[i]]
                while extra > 1e-12:
                    p = min(extra, 1.0)
                    x[i] += rng.binomial(int(rng.choice(pool)), p)
                    extra -= 1.0
    else:
        raise ValueError(kind)
    return x


for det in dets:
    sigs = np.zeros((len(X), T))
    for idx in range(len(X)):
        rng = np.random.default_rng(9000 + idx)
        counts = inject(X[idx], kind, rng)
        sigs[idx] = detector_signal(det, counts, est_window=EW)
    np.save(dat(f"m5_sig_{kind}_{det}.npy"), sigs)
    print(f"{kind}/{det} done", flush=True)
