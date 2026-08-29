"""Synthetic time series with KNOWN changepoints, for testing detectors.

Each generator returns ``(data, true_cps)`` where ``true_cps`` is the list of
indices at which the regime changes (the first index of each new segment).
"""
from __future__ import annotations

import numpy as np


def _segment_boundaries(seg_len, n_segments):
    return [seg_len * i for i in range(1, n_segments)]


def gaussian_segments(seg_means=(0.0, 5.0, -2.0, 3.0), seg_len=120,
                      sigma=1.0, seed=0):
    """Piecewise-constant mean with Gaussian noise."""
    rng = np.random.default_rng(seed)
    parts = [rng.normal(m, sigma, seg_len) for m in seg_means]
    data = np.concatenate(parts)
    return data, _segment_boundaries(seg_len, len(seg_means))


def poisson_segments(seg_rates=(2.0, 12.0, 4.0, 25.0), seg_len=120, seed=0):
    """Piecewise-constant Poisson rate (counts)."""
    rng = np.random.default_rng(seed)
    parts = [rng.poisson(lam, seg_len) for lam in seg_rates]
    data = np.concatenate(parts).astype(float)
    return data, _segment_boundaries(seg_len, len(seg_rates))


def negbin_segments(seg_means=(3.0, 15.0, 5.0), dispersion=4.0, seg_len=140,
                    seed=0):
    """Piecewise-constant mean, overdispersed (Negative-Binomial) counts.

    `dispersion` is the NB size r; smaller r => more overdispersion. The mean of
    each segment is `seg_means[i]`; variance is mean + mean^2 / r.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for mu in seg_means:
        p = dispersion / (dispersion + mu)  # numpy: P(success); mean = r(1-p)/p = mu
        parts.append(rng.negative_binomial(dispersion, p, seg_len))
    data = np.concatenate(parts).astype(float)
    return data, _segment_boundaries(seg_len, len(seg_means))


def intermittent_segments(seg_rates=(0.3, 1.5, 0.2), seg_len=150, seed=0):
    """Intermittent (many-zero) demand with a changing low Poisson rate.

    Mimics a slow-moving SKU whose demand frequency/level shifts. Low rates
    produce long runs of zeros punctuated by small positive counts.
    """
    rng = np.random.default_rng(seed)
    parts = [rng.poisson(lam, seg_len) for lam in seg_rates]
    data = np.concatenate(parts).astype(float)
    return data, _segment_boundaries(seg_len, len(seg_rates))