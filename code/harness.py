"""Evaluation harness for online changepoint detection on intermittent demand.

The problem with every result so far is the absence of GROUND TRUTH: we can see
how often a detector fires, but not whether those firings are correct. This
harness fixes that by INJECTING typed changepoints at known locations into
realistic synthetic demand, then scoring each detector on detection delay,
false-alarm rate and recall -- comparing detectors FAIRLY by sweeping the
detection threshold and matching false-alarm rates (so "fewer detections" can
never masquerade as "better").

Generative model (occurrence-and-size, Croston-style) -- chosen because it puts
the four change types on FOUR DISTINCT PARAMETERS, so detection performance can
be attributed to a specific kind of change:

    occurrence o_t ~ Bernoulli(pi_t),     pi_t   = clip(pi   * season_t, 0, 1)
    size       z_t ~ NB(mean=s_t, size=r),s_t    = s * season_t,   z_t >= 1
    demand_t   = o_t * z_t

    season_t = 1 + amp * weekly[t mod 7]   (zero-mean weekly shape; amp = strength)

Change types (a single parameter shifts at t*, everything else held fixed):
    level          -> size mean   s     (how big demands are)
    intermittency  -> occurrence  pi    (how often demand occurs)
    dispersion     -> NB size     r     (overdispersion, mean held constant)
    seasonal       -> amplitude   amp   (strength of the weekly pattern)

Base regimes are calibrated to the datasets analysed earlier:
    near_poisson   ~ M5 / car-parts   (Fano ~ 1.5-1.8, clear weekly season)
    overdispersed  ~ Online Retail    (Fano >> 1, lumpy)
"""
from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from bocpd import bocpd, constant_hazard, prob_short_run
from models import (DecompositionUPM, GaussianUPM, NegBinomialUPM,
                    PoissonGammaUPM, SeasonalNegBinomialUPM,
                    SeasonalPoissonUPM)

# zero-mean weekly shape (retail-like: quiet midweek, busy weekend)
WEEKLY = np.array([-0.40, -0.50, -0.50, -0.20, 0.25, 0.90, 0.45])
WEEKLY = WEEKLY - WEEKLY.mean()

PROFILES = {
    "near_poisson":    dict(pi=0.72, s=6.0,  r=25.0, amp=0.6),
    "overdispersed":   dict(pi=0.55, s=16.0, r=0.8,  amp=0.4),
    # strongly seasonal, near-Poisson sizes: where seasonality (not dispersion)
    # is the dominant misspecification. pi chosen so pi*season stays below the
    # clip even at the weekly peak (0.50 * (1 + 1.0*0.9) = 0.95).
    "strong_seasonal": dict(pi=0.50, s=8.0,  r=25.0, amp=1.0),
    # sparse slow-mover, calibrated to the M5 C_intermittent stratum
    # (~0.7 units/day, ~57% zero days): isolates SALES VOLUME from
    # intermittency, which are confounded in real retail data.
    "sparse":          dict(pi=0.43, s=1.2,  r=25.0, amp=0.6),
}

# (parameter, multiplier applied to the post-change segment)
CHANGES = {
    "level":         ("s",   1.8),
    "intermittency": ("pi",  0.5),
    "dispersion":    ("r",   0.3),
    "seasonal":      ("amp", 0.0),
}


def generate(profile="near_poisson", change=None, T=364, t_star=182, seed=0,
             mag=None, shape="step", shape_len=28):
    """Return (counts, true_cp). `change` is a key of CHANGES, or None for a
    null series. `mag` overrides the default multiplier (power-vs-magnitude
    sweeps); the default is CHANGES[change][1].

    change="seasonal_mp" is the RATE-PRESERVING seasonal control. Because
    occurrence and size both scale with season, plain amp->0 also drops the
    weekly-mean demand rate mean_t[clip(pi*season_t)*s*season_t] by the pi-s
    covariance term (-20.2% strong_seasonal, -5.5% near_poisson), so plain
    "seasonal" recall conflates shape with level. Here amp -> amp*mag
    (default 0) and s is rescaled so that weekly-mean rate is preserved
    exactly. NOTE what this necessarily implies: removing the covariance at
    fixed total rate must raise the size-stream mean (+25.4% ss / +5.8% np) --
    there is no injection holding per-stream means AND the total fixed. The
    control therefore isolates shape-sensitivity for MARGINAL detectors; for
    the decomposition family the size stream genuinely shifts, and size-driven
    detection under this control is correct behaviour, not confound.
    (The max(size,1) clip adds a <0.5% second-order rate wobble; the pre-change
    segment is bit-identical to change="seasonal" at the same seed.)

    shape controls the temporal profile of the change (default "step" is the
    original abrupt change, bit-identical code path):
      "pulse" -- the changed parameter holds its post value for `shape_len`
                 days from t*, then reverts (a promotion);
      "ramp"  -- the parameter moves linearly from base to post over
                 `shape_len` days from t*, then stays (a gradual change).
    true_cp remains t_star. BOCPD's model is abrupt segmentation, so these are
    stress tests of robustness to misspecified change dynamics, not the
    designed-for case.
    """
    rng = np.random.default_rng(seed)
    base = PROFILES[profile]
    post = dict(base)
    true_cp = None
    if change == "seasonal_mp":
        new_amp = base["amp"] * (0.0 if mag is None else mag)

        def rate_factor(amp):
            season = 1.0 + amp * WEEKLY
            return float(np.mean(np.clip(base["pi"] * season, 0.0, 0.999) * season))

        post["amp"] = new_amp
        post["s"] = base["s"] * rate_factor(base["amp"]) / rate_factor(new_amp)
        true_cp = t_star
    elif change is not None:
        key, default_mag = CHANGES[change]
        post[key] = base[key] * (default_mag if mag is None else mag)
        true_cp = t_star

    t = np.arange(T)
    pre = t < (t_star if change is not None else T + 1)

    if shape == "step":
        w = None                      # original np.where path, bit-identical
    elif change is None:
        w = np.zeros(T)
    elif shape == "pulse":
        w = ((t >= t_star) & (t < t_star + shape_len)).astype(float)
    elif shape == "ramp":
        w = np.clip((t - t_star + 1) / shape_len, 0.0, 1.0) * (t >= t_star)
    else:
        raise ValueError(f"unknown shape: {shape}")

    def per_day(k):
        if w is None:
            return np.where(pre, base[k], post[k])
        return base[k] + w * (post[k] - base[k])

    season = 1.0 + per_day("amp") * WEEKLY[t % 7]
    pi_t = np.clip(per_day("pi") * season, 0.0, 0.999)
    s_t = np.maximum(per_day("s") * season, 0.1)
    r_t = np.maximum(per_day("r"), 1e-3)

    occ = rng.random(T) < pi_t
    p_nb = r_t / (r_t + s_t)
    size = np.maximum(rng.negative_binomial(r_t, p_nb), 1)
    counts = np.where(occ, size, 0).astype(float)
    return counts, true_cp


# ----------------------------------------------------------------- detectors
def estimate_r(series, win=28):
    """NB dispersion estimate the detector uses (it does not see the true r)."""
    s = pd.Series(np.asarray(series, float))
    m, v = s.rolling(win).mean(), s.rolling(win).var()
    f = (v / m).replace([np.inf, -np.inf], np.nan).dropna()
    f = f[f > 1.0]
    if len(f) >= 5 and m[m > 0].median() > 0:
        r = m[m > 0].median() / (f.median() - 1.0)
    else:
        mean, var = s.mean(), s.var()
        r = mean ** 2 / (var - mean) if var > mean else 50.0
    return float(np.clip(r, 0.1, 50.0))


def estimate_weekly_profile(series, period=7, warmup_days=56, floor=0.05):
    """Multiplicative day-of-week profile from a warm-up window (plug-in, like r).

    mean(day d) / mean(all), computed on the first `warmup_days` observations
    (default 8 full weeks), floored to keep exposures strictly positive and
    renormalised to mean 1. Using only a warm-up window keeps the estimate
    causal for everything after day `warmup_days` -- in particular the profile
    never sees the injected change at t*=182 -- and is strictly *more* online
    than the full-series r-hat the NB detector already uses.
    """
    x = np.asarray(series, dtype=float)[:warmup_days]
    overall = x.mean()
    if overall <= 0:
        return np.ones(period)
    prof = np.array([x[d::period].mean() for d in range(period)]) / overall
    prof = np.maximum(prof, floor)
    return prof / prof.mean()


def estimate_r_seasonal(series, period=7, win=8):
    """Exposure-aware NB size estimate: within-day-of-week rolling Fano.

    Computing the Fano factor separately inside each day-of-week subseries
    removes the cross-day seasonal mean variation from the variance by
    construction (each subseries has constant exposure), so overdispersion is
    not conflated with seasonality. NOTE: naive deseasonalisation (dividing
    counts by e_t) does the OPPOSITE -- it inflates trough-day variance by
    1/e^2 and deflates r-hat further. Under the size-scaled seasonal NB the
    within-day Fano is 1/p for every day, and with a mean-1 profile the base
    size is r = mean / (Fano - 1), same formula as :func:`estimate_r`.
    `win` counts WEEKS (window on the day-of-week subseries).
    """
    x = np.asarray(series, dtype=float)
    fanos = []
    for d in range(period):
        s = pd.Series(x[d::period])
        m, v = s.rolling(win).mean(), s.rolling(win).var()
        f = (v / m).replace([np.inf, -np.inf], np.nan).dropna()
        fanos.extend(f[f > 1.0].tolist())
    mean = x.mean()
    if len(fanos) >= 5 and mean > 0:
        r = mean / (np.median(fanos) - 1.0)
    else:
        var = x.var()
        r = mean ** 2 / (var - mean) if var > mean else 50.0
    return float(np.clip(r, 0.1, 50.0))


def estimate_size_profile(series, period=7, warmup_days=84, kappa=3.0, floor=0.2):
    """Day-of-week profile of demand-day SIZES (not counts), from a warm-up.

    Sizes are observed only on demand days, so per-day samples are few
    (possibly ~2-10 in the warm-up on low-occurrence days); the raw per-day
    mean is therefore shrunk toward flat with pseudo-count `kappa`. Distinct
    from :func:`estimate_weekly_profile`: under the generator the counts
    profile scales roughly like season^2 (occurrence AND size both seasonal)
    while the size profile scales like season.
    """
    x = np.asarray(series, dtype=float)[:warmup_days]
    pos = x[x > 0]
    if len(pos) == 0:
        return np.ones(period)
    g = pos.mean()
    raw, ns = np.ones(period), np.zeros(period)
    for dd in range(period):
        v = x[dd::period]
        v = v[v > 0]
        if len(v):
            raw[dd], ns[dd] = v.mean() / g, len(v)
    prof = (ns * raw + kappa) / (ns + kappa)      # shrink toward 1
    prof = np.maximum(prof, floor)
    return prof / prof.mean()


def estimate_r_sizes(series, size_profile=None, period=7):
    """NB size estimate for demand-day sizes under the SHIFTED model (z-1 ~ NB).

    Uses y = z - 1 on demand days only -- zeros can no longer deflate the
    estimate (the C3 de-mixing). With a size profile, moments are computed
    within each day-of-week (constant exposure) and each day's moment
    estimate m^2/(v-m) is divided by its exposure before pooling by median;
    without one, sizes are pooled (seasonal size variation then still
    inflates v -- the honest flat-model plug-in).
    """
    x = np.asarray(series, dtype=float)
    if size_profile is None:
        y = x[x > 0] - 1.0
        if len(y) < 10:
            return 5.0
        m, v = y.mean(), y.var()
        r = m * m / (v - m) if v > m > 0 else 50.0
        return float(np.clip(r, 0.1, 50.0))
    rs = []
    for dd in range(period):
        z = x[dd::period]
        y = z[z > 0] - 1.0
        if len(y) < 6:
            continue
        m, v = y.mean(), y.var()
        if v > m > 0:
            rs.append((m * m / (v - m)) / float(size_profile[dd]))
    r = float(np.median(rs)) if rs else 5.0
    return float(np.clip(r, 0.1, 50.0))


def make_detector(name, series):
    if name == "Gaussian":
        return GaussianUPM(0.1, 0.01, 1.0, 0.0)
    if name == "Poisson":
        return PoissonGammaUPM(1.0, 1.0)
    if name == "NB":
        return NegBinomialUPM(r=estimate_r(series), a=1.0, b=1.0)
    if name == "SeasonalPoisson":
        return SeasonalPoissonUPM(estimate_weekly_profile(series), 1.0, 1.0)
    if name in ("SeasonalNB", "SeasonalNBraw"):
        prof = estimate_weekly_profile(series)
        if name == "SeasonalNB":
            # exposure-aware plug-in: within-day-of-week Fano, so seasonal
            # mean variation does not masquerade as dispersion
            r_hat = estimate_r_seasonal(series)
        else:
            # naive plug-in: raw-count r-hat (contaminated, Finding 4)
            r_hat = estimate_r(series)
        return SeasonalNegBinomialUPM(r=r_hat, profile=prof, a=1.0, b=1.0)
    if name == "Decomp":
        return DecompositionUPM(r_z=estimate_r_sizes(series))
    if name == "SeasonalDecomp":
        sp = estimate_size_profile(series)
        return DecompositionUPM(r_z=estimate_r_sizes(series, sp), size_profile=sp)
    if name == "FullDecomp":
        sp = estimate_size_profile(series)
        return DecompositionUPM(r_z=estimate_r_sizes(series, sp), size_profile=sp,
                                occ_seasonal=True)
    raise ValueError(name)


BMA_COMPONENTS = ("NB", "SeasonalNB", "SeasonalDecomp", "FullDecomp")


def detector_signal(name, counts, lam=200, k=10, est_window=None):
    """Run BOCPD once; return P(run length <= k) over time (threshold-free).

    est_window: if given, plug-in estimation (r-hat AND profiles) sees only
    counts[:est_window]. The profile estimators already truncate internally
    (56/84 d), so est_window=84 leaves profiles identical and makes the three
    r estimators causal (warm-up-only) instead of full-series -- the control
    for plug-in leakage from the post-change segment. Default None reproduces
    the main-grid behaviour exactly.
    """
    est = counts if est_window is None else counts[:est_window]
    if name == "BMA":
        from bocpd import bocpd_bma
        upms = [make_detector(n, est) for n in BMA_COMPONENTS]
        R, _, _ = bocpd_bma(counts, upms, partial(constant_hazard, lam))
        return prob_short_run(R, k=k)
    R, _ = bocpd(counts, make_detector(name, est), partial(constant_hazard, lam))
    return prob_short_run(R, k=k)


# ----------------------------------------------------------------- scoring
def flags_from_signal(signal, thresh, refractory=10, warmup=21):
    flags, last = [], -10 ** 9
    for t in range(len(signal)):
        if t >= warmup and signal[t] > thresh and (t - last) > refractory:
            flags.append(t)
            last = t
    return flags


def score(flags, true_cp, window=28):
    """One series: returns (hit, delay, n_false). A hit is the first flag in
    [true_cp, true_cp+window]; flags outside any hit window are false alarms."""
    if true_cp is None:
        return 0, np.nan, len(flags)
    in_win = [f for f in flags if true_cp <= f <= true_cp + window]
    hit = 1 if in_win else 0
    delay = (min(in_win) - true_cp) if in_win else np.nan
    n_false = len(flags) - len(in_win)
    return hit, delay, n_false


# ----------------------------------------------------------------- experiment
def run_experiment(profiles=("near_poisson",), detectors=("Gaussian", "Poisson", "NB"),
                   changes=("level", "intermittency", "dispersion", "seasonal"),
                   n=30, T=364, t_star=182, window=28,
                   thresholds=None, seed0=1000, progress=True):
    """Monte-Carlo sweep. Returns two tidy DataFrames:

    fa : null-series false-alarm rate per (profile, detector, threshold)
         -> false alarms per series (T days ~ 1 year).
    ch : per (profile, change, detector, threshold): recall and median delay,
         estimated over n changed series.
    """
    if thresholds is None:
        thresholds = np.round(np.linspace(0.10, 0.95, 18), 3)

    fa_rows, ch_rows = [], []
    for prof in profiles:
        # ---- null calibration: false-alarm rate vs threshold
        for det in detectors:
            falses = {th: [] for th in thresholds}
            for i in range(n):
                counts, _ = generate(prof, None, T, t_star, seed=seed0 + i)
                sig = detector_signal(det, counts)
                for th in thresholds:
                    _, _, nf = score(flags_from_signal(sig, th), None, window)
                    falses[th].append(nf)
            for th in thresholds:
                fa_rows.append(dict(profile=prof, detector=det, thresh=th,
                                    fa_per_series=float(np.mean(falses[th]))))
            if progress:
                print(f"[{prof}] null calibration done: {det}")

        # ---- changed series: recall + delay vs threshold
        for change in changes:
            for det in detectors:
                hits = {th: [] for th in thresholds}
                delays = {th: [] for th in thresholds}
                for i in range(n):
                    counts, cp = generate(prof, change, T, t_star, seed=seed0 + 7000 + i)
                    sig = detector_signal(det, counts)
                    for th in thresholds:
                        h, d, _ = score(flags_from_signal(sig, th), cp, window)
                        hits[th].append(h)
                        if not np.isnan(d):
                            delays[th].append(d)
                for th in thresholds:
                    ch_rows.append(dict(
                        profile=prof, change=change, detector=det, thresh=th,
                        recall=float(np.mean(hits[th])),
                        median_delay=float(np.median(delays[th])) if delays[th] else np.nan,
                        n_hit=len(delays[th])))
                if progress:
                    print(f"[{prof}] {change}: {det} done")

    return pd.DataFrame(fa_rows), pd.DataFrame(ch_rows)


def operating_point(fa, ch, budget=2.0):
    """Best (highest-recall) operating point with false-alarm rate <= budget.

    Crucially, detectors occupy different achievable FA ranges: an equidispersed
    model (Poisson) cannot be thresholded below a floor on overdispersed data.
    When no threshold meets the budget, `reached=False` and `fa` reports the
    detector's FA floor (its minimum achievable false-alarm rate).
    """
    M = ch.merge(fa, on=["profile", "detector", "thresh"])
    rows = []
    for (prof, change, det), g in M.groupby(["profile", "change", "detector"]):
        ok = g[g["fa_per_series"] <= budget]
        if len(ok):
            best = ok.loc[ok["recall"].idxmax()]
            rows.append(dict(profile=prof, change=change, detector=det, reached=True,
                             recall=best["recall"], delay=best["median_delay"],
                             fa=best["fa_per_series"]))
        else:
            rows.append(dict(profile=prof, change=change, detector=det, reached=False,
                             recall=np.nan, delay=np.nan, fa=float(g["fa_per_series"].min())))
    return pd.DataFrame(rows)