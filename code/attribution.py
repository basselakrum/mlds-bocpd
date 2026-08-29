"""Attribution diagnostic for the decomposition detector (C3's differentiator).

Given a detection, ask WHICH stream changed: occurrence or size. The
factorised model makes this a pair of closed-form Bayes factors -- no second
run-length recursion needed. For each stream, compare the conjugate marginal
likelihood of "one regime over pre+post" against "separate regimes":

    BF_stream = log m(pre) + log m(post) - log m(pre u post)

Occurrence (Beta-Bernoulli): m(seg) depends only on (#demand days, #zero
days); computed pooled AND as a day-of-week bank (sum of per-day MLs --
matches FullDecomp; the bank sees seasonal-shape changes the pooled version
is blind to, the pooled version accumulates faster).

Size (Beta-NB, shifted, seasonal exposure): m(seg) depends only on
(sum of e_t*r_z, sum of z_t - 1) over demand days; the data-dependent
combinatorial factor is identical on both sides of the BF and cancels.

BF > 0 favours "this stream changed". Attribution = argmax over streams.
"""
from __future__ import annotations

import numpy as np
from scipy.special import betaln


def _occ_ml(n1, n0, c0=1.0, d0=1.0):
    return betaln(c0 + n1, d0 + n0) - betaln(c0, d0)


def _size_ml(sum_rho, sum_y, a0=1.0, b0=1.0):
    return betaln(a0 + sum_rho, b0 + sum_y) - betaln(a0, b0)


def _seg_stats(x, start, stop, r_z, size_profile, period=7):
    """Sufficient statistics of x[start:stop] (absolute indices, for exposures)."""
    idx = np.arange(start, stop)
    seg = x[start:stop]
    occ = seg > 0.5
    n1_dow = np.array([(occ & (idx % period == dd)).sum() for dd in range(period)])
    n0_dow = np.array([((~occ) & (idx % period == dd)).sum() for dd in range(period)])
    e = size_profile[idx % period]
    sum_rho = float((r_z * e)[occ].sum())
    sum_y = float((seg - 1.0)[occ].sum())
    return n1_dow, n0_dow, sum_rho, sum_y


def stream_bayes_factors(counts, split, r_z, size_profile=None,
                         pre_win=56, post_win=21, period=7):
    """Return dict of per-stream log Bayes factors for a change at `split`."""
    x = np.asarray(counts, dtype=float)
    size_profile = (np.ones(period) if size_profile is None
                    else np.asarray(size_profile, dtype=float))
    lo = max(0, split - pre_win)
    hi = min(len(x), split + post_win)
    A = _seg_stats(x, lo, split, r_z, size_profile, period)   # pre
    B = _seg_stats(x, split, hi, r_z, size_profile, period)   # post

    def occ_bf(pooled):
        if pooled:
            pre = _occ_ml(A[0].sum(), A[1].sum())
            post = _occ_ml(B[0].sum(), B[1].sum())
            joint = _occ_ml(A[0].sum() + B[0].sum(), A[1].sum() + B[1].sum())
            return pre + post - joint
        bf = 0.0
        for dd in range(period):
            bf += (_occ_ml(A[0][dd], A[1][dd]) + _occ_ml(B[0][dd], B[1][dd])
                   - _occ_ml(A[0][dd] + B[0][dd], A[1][dd] + B[1][dd]))
        return bf

    size_bf = (_size_ml(A[2], A[3]) + _size_ml(B[2], B[3])
               - _size_ml(A[2] + B[2], A[3] + B[3]))

    # size BF with the dispersion marginalised over a log-grid (uniform
    # prior): sensitive to ANY size-distribution change, including a
    # variance change at fixed mean that the p-only BF cannot see (p is a
    # mean-tracker). Rule of thumb: size_free fires while size does not
    # => dispersion-type change.
    from scipy.special import logsumexp
    grid = np.geomspace(0.2, 50.0, 12)
    def free_ml(start, stop):
        idx = np.arange(start, stop)
        seg = x[start:stop]
        occ = seg > 0.5
        y = (seg - 1.0)[occ]
        e = size_profile[idx % period][occ]
        mls = []
        from scipy.special import gammaln
        for r in grid:
            rho = r * e
            comb = (gammaln(rho + y) - gammaln(rho) - gammaln(y + 1.0)).sum()
            mls.append(comb + _size_ml(rho.sum(), y.sum()))
        return logsumexp(mls) - np.log(len(grid))
    size_free_bf = (free_ml(lo, split) + free_ml(split, hi)
                    - free_ml(lo, hi))
    return dict(occ_pooled=occ_bf(True), occ_bank=occ_bf(False),
                size=size_bf, size_free=size_free_bf)


def attribute(bfs, margin=0.0):
    """'occurrence' | 'size' | 'dispersion' | 'both' | 'neither'.

    dispersion = the r-marginalised size BF fires while the mean-tracking
    (p-only) size BF does not: the size distribution changed shape without
    moving the mean."""
    occ = max(bfs["occ_pooled"], bfs["occ_bank"])
    o = occ > margin
    s = bfs["size"] > margin
    disp = (not s) and bfs.get("size_free", -np.inf) > margin
    if o and (s or disp):
        return "both"
    if o:
        return "occurrence"
    if s:
        return "size"
    if disp:
        return "dispersion"
    return "neither"
