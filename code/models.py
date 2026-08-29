"""Observation models (UPMs) for BOCPD.

Each class plugs into :func:`bocpd.bocpd` unchanged. They all follow the same
contract: maintain conjugate posterior parameters per run-length hypothesis,
expose a closed-form log predictive, and grow-then-prepend-the-prior on update.

Models
------
GaussianUPM      Normal-Inverse-Gamma prior, Student-t predictive (unknown mean
                 and variance). Matches the reference package's `StudentT`,
                 used to validate the engine.
PoissonGammaUPM  Gamma prior on the Poisson rate, Negative-Binomial predictive.
                 The count core for intermittent demand. Supports an optional
                 exposure/offset (the hook for seasonality, see notes).
NegBinomialUPM   Negative-Binomial observations with FIXED dispersion r and a
                 Beta prior on the success probability; Beta-Negative-Binomial
                 predictive. Captures within-segment OVERdispersion while
                 staying conjugate.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import betaln, gammaln

from bocpd import UPM


class GaussianUPM(UPM):
    """Gaussian observations, unknown mean and variance.

    Normal-Inverse-Gamma prior -> Student-t posterior predictive. The update
    equations and the Student-t scale are identical to the reference package's
    ``StudentT`` class, so the engine can be validated to machine precision.

    Parameters
    ----------
    alpha, beta : shape and rate of the Inverse-Gamma over the variance.
    kappa : prior pseudo-count on the mean.
    mu : prior mean.
    """

    def __init__(self, alpha: float = 0.1, beta: float = 0.01,
                 kappa: float = 1.0, mu: float = 0.0):
        self._prior = (float(alpha), float(beta), float(kappa), float(mu))
        self.reset()

    def reset(self) -> None:
        a, b, k, m = self._prior
        self.alpha = np.array([a], dtype=float)
        self.beta = np.array([b], dtype=float)
        self.kappa = np.array([k], dtype=float)
        self.mu = np.array([m], dtype=float)

    def log_pred_prob(self, x: float) -> np.ndarray:
        df = 2.0 * self.alpha
        scale = np.sqrt(self.beta * (self.kappa + 1.0) / (self.alpha * self.kappa))
        return stats.t.logpdf(x, df=df, loc=self.mu, scale=scale)

    def update(self, x: float) -> None:
        a0, b0, k0, m0 = self._prior
        new_mu = (self.kappa * self.mu + x) / (self.kappa + 1.0)
        new_kappa = self.kappa + 1.0
        new_alpha = self.alpha + 0.5
        new_beta = self.beta + (self.kappa * (x - self.mu) ** 2) / (2.0 * (self.kappa + 1.0))
        self.mu = np.concatenate(([m0], new_mu))
        self.kappa = np.concatenate(([k0], new_kappa))
        self.alpha = np.concatenate(([a0], new_alpha))
        self.beta = np.concatenate(([b0], new_beta))


class PoissonGammaUPM(UPM):
    """Poisson observations with a Gamma prior on the rate.

    Conjugate: with lambda ~ Gamma(alpha, beta) (shape, rate) and
    x | lambda ~ Poisson(lambda), the posterior is Gamma(alpha + sum x,
    beta + n) and the predictive is Negative-Binomial in closed form::

        log p(x) = gammaln(x+a) - gammaln(a) - gammaln(x+1)
                   + a*log(b/(b+1)) + x*log(1/(b+1))

    A changepoint here is a change in the underlying demand *rate*.

    Notes on seasonality (the thesis's offset trick)
    -----------------------------------------------
    A fixed exposure e_t (a seasonal/calendar multiplier estimated once up
    front) folds straight into the sufficient statistics: x | lambda ~
    Poisson(e_t * lambda) gives the posterior Gamma(alpha + sum x, beta + sum e).
    This preserves conjugacy and keeps the updates closed-form. The hook is the
    ``exposure`` argument to :meth:`update`; to use it, drive the recursion from
    a thin subclass that knows the current time index (left as the documented
    next step so the base model stays a clean match to the Gaussian case).
    """

    def __init__(self, alpha: float = 1.0, beta: float = 1.0):
        self._prior = (float(alpha), float(beta))
        self.reset()

    def reset(self) -> None:
        a, b = self._prior
        self.alpha = np.array([a], dtype=float)
        self.beta = np.array([b], dtype=float)

    def log_pred_prob(self, x: float) -> np.ndarray:
        a, b = self.alpha, self.beta
        return (gammaln(x + a) - gammaln(a) - gammaln(x + 1.0)
                + a * np.log(b / (b + 1.0)) + x * np.log(1.0 / (b + 1.0)))

    def update(self, x: float, exposure: float = 1.0) -> None:
        a0, b0 = self._prior
        self.alpha = np.concatenate(([a0], self.alpha + x))
        self.beta = np.concatenate(([b0], self.beta + exposure))


class SeasonalPoissonUPM(PoissonGammaUPM):
    """Poisson observations with a Gamma prior on the rate and a FIXED,
    pre-estimated seasonal exposure (the conjugate seasonal offset, C2).

    Model: x_t | lambda ~ Poisson(e_t * lambda), lambda ~ Gamma(alpha, beta),
    with e_t = profile[t mod period] a known multiplicative seasonal profile
    (mean ~1, estimated once up front, e.g. from a warm-up window).

    Conjugacy is preserved exactly: the posterior after observing pairs
    (x_i, e_i) is Gamma(alpha + sum x_i, beta + sum e_i), and the one-step
    predictive is Negative-Binomial with the exposure entering both terms::

        log p(x | e) = gammaln(x+a) - gammaln(a) - gammaln(x+1)
                       + a*log(b/(b+e)) + x*log(e/(b+e))

    so the update AND the predictive stay closed-form and exactly online.
    With a flat profile (e_t = 1) this reduces *identically* to
    :class:`PoissonGammaUPM` -- the graceful-degradation property.

    The class is the "thin time-index-tracking subclass" the engine design
    anticipated: it keeps its own clock ``t`` (advanced once per ``update``),
    so :func:`bocpd.bocpd` runs unchanged. Because BOCPD calls
    ``log_pred_prob`` then ``update`` exactly once per observation, the clock
    stays aligned with the data index. Note the exposure is indexed by
    absolute time, not run length: all run-length hypotheses share the same
    e_t for the next observation, which is what a calendar effect is.

    A changepoint under this model is a change in the *deseasonalised* rate:
    the weekly pattern itself is explained away instead of being read as
    recurring surprise.
    """

    def __init__(self, profile, alpha: float = 1.0, beta: float = 1.0):
        profile = np.asarray(profile, dtype=float).ravel()
        if profile.min() <= 0:
            raise ValueError("seasonal profile must be strictly positive")
        self.profile = profile
        self.t = 0
        super().__init__(alpha, beta)

    def reset(self) -> None:
        super().reset()
        self.t = 0

    def _exposure(self) -> float:
        return float(self.profile[self.t % len(self.profile)])

    def log_pred_prob(self, x: float) -> np.ndarray:
        a, b = self.alpha, self.beta
        e = self._exposure()
        return (gammaln(x + a) - gammaln(a) - gammaln(x + 1.0)
                + a * np.log(b / (b + e)) + x * np.log(e / (b + e)))

    def update(self, x: float) -> None:
        super().update(x, exposure=self._exposure())
        self.t += 1


class NegBinomialUPM(UPM):
    """Negative-Binomial observations with fixed dispersion, Beta prior on p.

    Poisson assumes the mean equals the variance (equidispersion). Intermittent
    demand is usually OVERdispersed, so we model the counts as
    Negative-Binomial directly. Fixing the dispersion (size) parameter ``r``
    keeps a clean conjugacy: with p ~ Beta(a, b) and x | p ~ NB(r, p), the
    posterior is Beta(a + r*n, b + sum x) and the predictive is the
    Beta-Negative-Binomial distribution::

        log p(x) = gammaln(r+x) - gammaln(r) - gammaln(x+1)
                   + betaln(a+r, b+x) - betaln(a, b)

    In practice ``r`` is estimated once per series offline (e.g. by
    method-of-moments or MLE on a stable window); here it is a hyperparameter.
    A changepoint is a change in the demand level (via p) at fixed dispersion.
    """

    def __init__(self, r: float = 5.0, a: float = 1.0, b: float = 1.0):
        self.r = float(r)
        self._prior = (float(a), float(b))
        self.reset()

    def reset(self) -> None:
        a, b = self._prior
        self.a = np.array([a], dtype=float)
        self.b = np.array([b], dtype=float)

    def log_pred_prob(self, x: float) -> np.ndarray:
        r = self.r
        return (gammaln(r + x) - gammaln(r) - gammaln(x + 1.0)
                + betaln(self.a + r, self.b + x) - betaln(self.a, self.b))

    def update(self, x: float) -> None:
        a0, b0 = self._prior
        self.a = np.concatenate(([a0], self.a + self.r))
        self.b = np.concatenate(([b0], self.b + x))


class SeasonalNegBinomialUPM(NegBinomialUPM):
    """Negative-Binomial with a seasonal exposure entering through the SIZE.

    Model: x_t | p ~ NB(size = e_t * r, p), p ~ Beta(a, b), with e_t =
    profile[t mod period] fixed and pre-estimated (mean ~1). The likelihood in
    p is p^(e_t r) (1-p)^x, so conjugacy is exact: the posterior after
    (x_i, e_i) is Beta(a + r*sum e_i, b + sum x_i) and the predictive is
    Beta-Negative-Binomial with size e_t*r::

        log p(x | e) = gammaln(e*r + x) - gammaln(e*r) - gammaln(x+1)
                       + betaln(a + e*r, b + x) - betaln(a, b)

    IMPORTANT -- this is a different seasonal law from the Poisson offset.
    Scaling the size gives, conditional on p, mean e*r(1-p)/p and variance
    e*r(1-p)/p^2: mean AND variance scale linearly with e_t (Fano = 1/p,
    constant across the week). The GLM-style alternative (scale the MEAN at
    fixed r) has variance growing superlinearly with the seasonal mean, but is
    NOT conjugate (the exposure enters p_t = r/(r + e_t*mu) nonlinearly and no
    Beta prior absorbs it) -- that variant belongs to the Laplace/GLM stretch
    (C5b). Choosing size-scaling is therefore a modelling commitment about how
    burstiness co-moves with season, made to keep exact online inference.

    With a flat profile this reduces identically to :class:`NegBinomialUPM`.
    The plug-in r should be estimated exposure-aware (on deseasonalised
    counts); a raw-count r-hat is contaminated by seasonal mean variation
    (Finding 4) and makes the model over-tolerant.
    """

    def __init__(self, r: float, profile, a: float = 1.0, b: float = 1.0):
        profile = np.asarray(profile, dtype=float).ravel()
        if profile.min() <= 0:
            raise ValueError("seasonal profile must be strictly positive")
        self.profile = profile
        self.t = 0
        super().__init__(r, a, b)

    def reset(self) -> None:
        super().reset()
        self.t = 0

    def _size(self) -> float:
        return self.r * float(self.profile[self.t % len(self.profile)])

    def log_pred_prob(self, x: float) -> np.ndarray:
        rho = self._size()
        return (gammaln(rho + x) - gammaln(rho) - gammaln(x + 1.0)
                + betaln(self.a + rho, self.b + x) - betaln(self.a, self.b))

    def update(self, x: float) -> None:
        a0, b0 = self._prior
        self.a = np.concatenate(([a0], self.a + self._size()))
        self.b = np.concatenate(([b0], self.b + x))
        self.t += 1


class DecompositionUPM(UPM):
    """Occurrence-and-size decomposition as a BOCPD observation model (C3).

    Croston's decomposition rebuilt with a likelihood, so it can drive the
    run-length recursion. Two conjugate streams share one recursion via the
    factorised one-step predictive:

        occurrence  o_t = 1{x_t > 0} ~ Bernoulli(pi),  pi ~ Beta(c, d)
        size        (z_t - 1) | o_t=1 ~ NB(size e_t * r_z, p),  p ~ Beta(a, b)

        p(x=0)   = d / (c + d)
        p(x=k>0) = c / (c + d) * BetaNB(k - 1; e_t * r_z, a, b)

    Design choices, and why:

    SHIFTED, not truncated, sizes. Demand-day sizes are >= 1. A
    zero-truncated NB has likelihood NB(k)/(1 - NB(0)) whose denominator
    breaks Beta conjugacy; modelling z - 1 as NB keeps exact closed-form
    updates and puts support exactly on {1, 2, ...}, so the factorised
    predictive normalises exactly. Consequence: the well-calibrated size
    dispersion for THIS parametrisation is r_z = (m-1)^2 / (v - (m-1)) on
    demand-day sizes (not the generator's r) -- the moment estimator on
    z - 1 delivers it automatically.

    ZERO DAYS advance only the occurrence stream. The size posterior stays
    put (o * rho and o * (x - 1) are zero), but the parameter arrays still
    grow-and-prepend every step so run-length bookkeeping stays aligned.
    This is the decoupling that motivates C3: zeros can no longer deflate
    the size stream's dispersion estimate or surprise a tight size model.

    SEASONALITY enters the size stream as a size-scaled exposure (same
    conjugate trick as SeasonalNegBinomialUPM), using a SIZE profile --
    day-of-week means of demand-day sizes -- which differs from the counts
    profile (roughly season vs season^2 under the generator). The
    occurrence stream is unseasonal in this version: a Bernoulli's
    per-step surprise is bounded, so occurrence seasonality should cost
    little; if the harness shows a residual floor, a day-of-week bank of
    Beta posteriors is the conjugate extension.

    A changepoint is a change in EITHER stream; with a flat profile and no
    zeros in the data this is (up to the bounded occurrence factor) the
    plain NB detector on z - 1.
    """

    def __init__(self, r_z: float, size_profile=None, c: float = 1.0,
                 d: float = 1.0, a: float = 1.0, b: float = 1.0, period: int = 7,
                 occ_seasonal: bool = False):
        """``occ_seasonal=True`` replaces the single Beta posterior on pi with
        a day-of-week BANK of `period` independent Beta posteriors (one per
        weekday), each updated only on its own day. This is the conjugate way
        to give the occurrence stream a seasonal shape: no exposure enters a
        Bernoulli multiplicatively without breaking conjugacy, but indexing
        the parameter by weekday keeps every update exact. Cost: each
        weekday's posterior sees only ~1/period of the run's observations, so
        occurrence evidence accumulates more slowly per day but is no longer
        diluted by unmodelled weekly heterogeneity."""
        self.r_z = float(r_z)
        self.period = int(period)
        self.occ_seasonal = bool(occ_seasonal)
        if size_profile is None:
            size_profile = np.ones(period)
        size_profile = np.asarray(size_profile, dtype=float).ravel()
        if size_profile.min() <= 0:
            raise ValueError("size profile must be strictly positive")
        self.size_profile = size_profile
        self._prior = (float(c), float(d), float(a), float(b))
        self.t = 0
        self.reset()

    def reset(self) -> None:
        c0, d0, a0, b0 = self._prior
        occ_shape = (1, self.period) if self.occ_seasonal else (1,)
        self.c = np.full(occ_shape, c0, dtype=float)
        self.d = np.full(occ_shape, d0, dtype=float)
        self.a = np.array([a0], dtype=float)
        self.b = np.array([b0], dtype=float)
        self.t = 0

    def _rho(self) -> float:
        return self.r_z * float(self.size_profile[self.t % len(self.size_profile)])

    def _occ_cd(self):
        """Current-day occurrence Beta parameters, per hypothesis (1-D)."""
        if self.occ_seasonal:
            col = self.t % self.period
            return self.c[:, col], self.d[:, col]
        return self.c, self.d

    def log_pred_prob(self, x: float) -> np.ndarray:
        c, d = self._occ_cd()
        if x <= 0.5:
            return np.log(d) - np.log(c + d)
        rho = self._rho()
        y = x - 1.0
        return (np.log(c) - np.log(c + d)
                + gammaln(rho + y) - gammaln(rho) - gammaln(y + 1.0)
                + betaln(self.a + rho, self.b + y) - betaln(self.a, self.b))

    def update(self, x: float) -> None:
        c0, d0, a0, b0 = self._prior
        o = 1.0 if x > 0.5 else 0.0
        rho = self._rho()
        if self.occ_seasonal:
            col = self.t % self.period
            new_c, new_d = self.c.copy(), self.d.copy()
            new_c[:, col] += o
            new_d[:, col] += 1.0 - o
            prior_row = np.full((1, self.period), c0)
            self.c = np.concatenate([prior_row, new_c], axis=0)
            self.d = np.concatenate([np.full((1, self.period), d0), new_d], axis=0)
        else:
            self.c = np.concatenate(([c0], self.c + o))
            self.d = np.concatenate(([d0], self.d + (1.0 - o)))
        self.a = np.concatenate(([a0], self.a + o * rho))
        self.b = np.concatenate(([b0], self.b + o * (x - 1.0)))
        self.t += 1