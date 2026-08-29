"""Bayesian Online Changepoint Detection (Adams & MacKay, 2007).

This module contains *only* the run-length recursion and the abstract
observation-model interface (`UPM`). The recursion is completely independent of
the observation model: to change what kind of change you detect, you swap the
UPM and nothing here changes. That separation is deliberate -- it is the whole
reason the Gaussian -> Poisson/NB extension is a localised modification.

The recursion is implemented in log-space for numerical stability (important for
the count models and for longer retail series, where probability-space
implementations underflow).

Reference
---------
R. P. Adams & D. J. C. MacKay (2007). Bayesian Online Changepoint Detection.
arXiv:0710.3742.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.special import logsumexp


def constant_hazard(lam: float, r: np.ndarray) -> np.ndarray:
    """Constant hazard H(r) = 1/lam.

    A constant hazard makes the time between changepoints geometrically
    distributed with mean `lam`. `r` is an array of run lengths (unused for a
    constant hazard, but kept in the signature so non-constant hazards are a
    drop-in replacement).
    """
    return np.full(np.asarray(r).shape, 1.0 / lam)


class UPM(ABC):
    """Underlying Predictive Model (the observation model) for BOCPD.

    A UPM maintains, for every current run-length hypothesis, the parameters of
    the posterior predictive distribution of the *next* observation.

    Convention (matches Adams-MacKay and the reference package): after
    ``update(x)`` the parameter arrays have length n+1, where index 0 holds the
    *prior* (a fresh run-length-0 hypothesis) and indices 1..n hold the
    parameters that have absorbed the observations seen so far in each run.

    To implement a new observation model you provide exactly three methods:
    ``log_pred_prob``, ``update`` and ``reset``. Nothing in the recursion needs
    to change.
    """

    @abstractmethod
    def log_pred_prob(self, x: float) -> np.ndarray:
        """Return log p(x | run length r) for every current hypothesis r.

        The returned array has one entry per current run-length hypothesis
        (length t at the t-th step).
        """

    @abstractmethod
    def update(self, x: float) -> None:
        """Absorb x into every current hypothesis, then prepend the prior.

        This grows every run length by one (r -> r+1) and adds a fresh
        run-length-0 hypothesis carrying the prior parameters.
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset to the prior (a single run-length-0 hypothesis)."""


def bocpd(data, upm: UPM, hazard, return_log: bool = False):
    """Run Bayesian Online Changepoint Detection over a 1-D series.

    Parameters
    ----------
    data : array_like, shape (T,)
        The observations, processed one at a time in order (causal/online).
    upm : UPM
        The observation model. It is ``reset()`` before the run.
    hazard : callable
        Maps an array of run lengths to hazard probabilities, e.g.
        ``functools.partial(constant_hazard, 250)``.
    return_log : bool, default False
        If True, return the run-length posterior in log-space.

    Returns
    -------
    R : ndarray, shape (T+1, T+1)
        ``R[r, t]`` = P(run length = r at time t | x_{1:t}). Column t is a
        normalised distribution over run lengths 0..t.
    cp_prob : ndarray, shape (T,)
        ``cp_prob[t-1]`` = P(run length = 0 at time t | x_{1:t}); the online
        probability that a changepoint occurred at step t.
    """
    data = np.asarray(data, dtype=float)
    upm.reset()
    T = len(data)

    log_R = np.full((T + 1, T + 1), -np.inf)
    log_R[0, 0] = 0.0  # P(r_0 = 0) = 1

    for t in range(1, T + 1):
        x = data[t - 1]

        # Predictive probability of x under each current run-length hypothesis.
        log_pred = upm.log_pred_prob(x)              # length t (run lengths 0..t-1)

        H = hazard(np.arange(t))
        log_H = np.log(H)
        log_1mH = np.log1p(-H)

        prev = log_R[:t, t - 1]                       # normalised posterior at t-1

        # Growth (no changepoint): run length r -> r+1.
        log_R[1:t + 1, t] = prev + log_pred + log_1mH
        # Changepoint: probability mass collapses back to run length 0.
        log_R[0, t] = logsumexp(prev + log_pred + log_H)

        # Renormalise the column (the normaliser is the one-step predictive
        # evidence p(x_t | x_{1:t-1})).
        log_R[:t + 1, t] -= logsumexp(log_R[:t + 1, t])

        # Advance the observation model.
        upm.update(x)

    R = log_R if return_log else np.exp(log_R)
    cp = log_R[0, 1:].copy()
    cp_prob = cp if return_log else np.exp(cp)
    return R, cp_prob


def map_run_length(R) -> np.ndarray:
    """Most-probable run length at each time (argmax over the run-length axis)."""
    return np.argmax(R, axis=0)


def prob_short_run(R, k: int = 10) -> np.ndarray:
    """P(run length <= k | x_{1:t}) at each time t.

    A smoother and more reliable changepoint signal than the single-step
    P(run length = 0): at a true change the posterior mass collapses onto small
    run lengths over a few steps, so this rises sharply, whereas P(r=0) stays
    near the prior hazard. Returned for t = 1..T (columns 1: of R).
    """
    return R[:k + 1, 1:].sum(axis=0)


def detect_changepoints(R, k: int = 10, thresh: float = 0.5,
                        refractory: int = 15, warmup: int = 20):
    """Flag changepoints online from the short-run-length probability.

    A changepoint is flagged at the first time P(run length <= k) exceeds
    ``thresh``, enforcing a ``refractory`` gap between flags and ignoring the
    first ``warmup`` steps. Because P(run length <= k) is trivially ~1 for the
    first k steps (the run length cannot yet exceed k), ``warmup`` is clamped to
    at least k+1 to avoid a spurious flag at the start of the series.

    ``k`` and ``thresh`` are tunable. Principled selection -- the detection
    delay vs false-alarm trade-off, NAB / annotation-based scoring -- belongs to
    the evaluation stage (the benchmark), not baked in here.
    """
    ps = prob_short_run(R, k)
    warmup = max(warmup, k + 1)
    flags, last = [], -10 ** 9
    for t in range(len(ps)):
        if t >= warmup and ps[t] > thresh and (t - last) > refractory:
            flags.append(t)
            last = t
    return flags

def bocpd_bma(data, upms, hazard, model_prior=None):
    """BOCPD with online Bayesian model averaging over observation models.

    Augments the run-length state with a model indicator m (C5a): the joint
    posterior P(r_t, m | x_{1:t}) is maintained exactly. Growth steps keep the
    model fixed (a segment is explained by one model); at a changepoint the
    collapsed mass redistributes over models according to `model_prior`, so
    each new segment re-selects its observation model. "Which likelihood?"
    becomes an inference, updated by the same per-step predictive evidence the
    recursion already computes. With a single UPM this reduces exactly to
    :func:`bocpd`.

    Returns
    -------
    R : ndarray (T+1, T+1)
        Run-length posterior, marginalised over models (drop-in for `bocpd`'s
        R, e.g. in `prob_short_run`).
    cp_prob : ndarray (T,)
        P(r_t = 0 | x_{1:t}).
    model_post : ndarray (T, M)
        P(m | x_{1:t}) -- which model explains the data now.
    """
    data = np.asarray(data, dtype=float)
    T, M = len(data), len(upms)
    for u in upms:
        u.reset()
    q = np.full(M, 1.0 / M) if model_prior is None else np.asarray(model_prior, float)
    logq = np.log(q / q.sum())

    log_R = np.full((M, T + 1, T + 1), -np.inf)
    log_R[:, 0, 0] = logq

    model_post = np.zeros((T, M))
    for t in range(1, T + 1):
        x = data[t - 1]
        H = hazard(np.arange(t))
        log_H, log_1mH = np.log(H), np.log1p(-H)

        joint = np.full((M, t + 1), -np.inf)
        cp_parts = []
        for m, u in enumerate(upms):
            log_pred = u.log_pred_prob(x)                    # length t
            prev = log_R[m, :t, t - 1]
            joint[m, 1:t + 1] = prev + log_pred + log_1mH    # growth, model kept
            cp_parts.append(logsumexp(prev + log_pred + log_H))
        joint[:, 0] = logq + logsumexp(cp_parts)             # cp: model re-drawn

        joint -= logsumexp(joint)                            # normalise over (m, r)
        log_R[:, :t + 1, t] = joint
        model_post[t - 1] = np.exp([logsumexp(joint[m]) for m in range(M)])

        for u in upms:
            u.update(x)

    R = np.exp([logsumexp(log_R[:, r, :], axis=0) for r in range(T + 1)])
    cp_prob = R[0, 1:].copy()
    return R, cp_prob, model_post
