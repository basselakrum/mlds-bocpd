"""External-validity control: a generator OUTSIDE the detectors' model family.

The harness generator is occurrence-and-size with NB sizes -- the same
structural family as the decomposition detector. To preempt "the detector wins
because it matches the simulator", this generator differs in every component:

  occurrence: 2-state MARKOV chain (persistence rho=0.3), daily target rate
              clip(pi * season_t), i.e. autocorrelated, not independent;
  sizes:      1 + floor(LogNormal(mu_t, sigma=0.6)), mean matched to
              s_t - 1 -- right-skewed, heavier-tailed, and NOT negative
              binomial;
  season:     same weekly shape, strong_seasonal-like parameters
              (pi=.5, s=8, amp=1.0).

Changes at t*=182: level (s x1.8), intermittency (pi x0.5, persistence kept).
Seeds: nulls 1000+i, changes 8000+i. Detectors run causally (est_window=84)
and are calibrated on THIS generator's own nulls. The question is whether the
ladder's floor ordering and the specialist pattern persist under family
misspecification -- not whether absolute numbers match the main grid.

Usage: python3 run_altgen.py null|changes <detector...>
Appends altgen_fa.csv / altgen_ch.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

from harness import WEEKLY, detector_signal, flags_from_signal, score
from paths import FIGURES, dat, fig, m5_raw, res

PI, S, AMP, RHO, SIGMA = 0.5, 8.0, 1.0, 0.3, 0.6
T, T_STAR, EW, N = 364, 182, 84, 30
PROFILE_NAME = "alt_strong_seasonal"


def generate_alt(change=None, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    post_pi = PI * (0.5 if change == "intermittency" else 1.0)
    post_s = S * (1.8 if change == "level" else 1.0)
    pi_base = np.where(t < T_STAR, PI, post_pi) if change else np.full(T, PI)
    s_base = np.where(t < T_STAR, S, post_s) if change else np.full(T, S)
    season = 1.0 + AMP * WEEKLY[t % 7]
    pi_t = np.clip(pi_base * season, 0.01, 0.99)
    s_t = np.maximum(s_base * season, 1.5)

    occ = np.zeros(T, dtype=bool)
    occ[0] = rng.random() < pi_t[0]
    for i in range(1, T):
        p = pi_t[i] + RHO * (1.0 - pi_t[i]) if occ[i - 1] \
            else pi_t[i] * (1.0 - RHO)
        occ[i] = rng.random() < p

    mu = np.log(s_t - 1.0) - SIGMA ** 2 / 2.0
    sizes = 1.0 + np.floor(rng.lognormal(mu, SIGMA, T))
    counts = np.where(occ, sizes, 0.0)
    return counts, (T_STAR if change else None)


mode, dets = sys.argv[1], sys.argv[2:]
ths = sorted(pd.read_csv(res("seasonal_fa.csv")).thresh.unique())

if mode == "null":
    rows = []
    for det in dets:
        falses = {th: [] for th in ths}
        for i in range(N):
            counts, _ = generate_alt(None, seed=1000 + i)
            sig = detector_signal(det, counts, est_window=EW)
            for th in ths:
                _, _, nf = score(flags_from_signal(sig, th), None)
                falses[th].append(nf)
        rows += [dict(profile=PROFILE_NAME, detector=det, thresh=th,
                      fa_per_series=float(np.mean(falses[th]))) for th in ths]
        print(f"null: {det} done", flush=True)
    out = res("altgen_fa.csv")
else:
    rows = []
    for det in dets:
        for change in ("level", "intermittency"):
            hits = {th: [] for th in ths}
            delays = {th: [] for th in ths}
            for i in range(N):
                counts, cp = generate_alt(change, seed=8000 + i)
                sig = detector_signal(det, counts, est_window=EW)
                for th in ths:
                    h, d, _ = score(flags_from_signal(sig, th), cp)
                    hits[th].append(h)
                    if not np.isnan(d):
                        delays[th].append(d)
            rows += [dict(profile=PROFILE_NAME, change=change, detector=det,
                          thresh=th, recall=float(np.mean(hits[th])),
                          median_delay=(float(np.median(delays[th]))
                                        if delays[th] else np.nan),
                          n_hit=len(delays[th])) for th in ths]
            print(f"{change}: {det} done", flush=True)
    out = res("altgen_ch.csv")

pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out),
                          index=False)
print("done")
