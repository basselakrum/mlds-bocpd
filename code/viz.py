"""Plotting helpers for BOCPD results (kept separate from the engine)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bocpd import detect_changepoints, map_run_length, prob_short_run

RED = "#d1495b"      # true changepoints
GREEN = "#119822"    # detected changepoints
BLUE = "#1b6ca8"


def _draw(ax_data, ax_post, ax_sig, data, true_cps, R, *, title, color,
          as_bar, k, thresh):
    T = len(data)
    detected = detect_changepoints(R, k=k, thresh=thresh)

    if as_bar:
        ax_data.bar(np.arange(T), data, width=1.0, color=color, alpha=0.75)
    else:
        ax_data.plot(data, lw=0.9, color=color)
    for c in true_cps:
        ax_data.axvline(c, color=RED, ls="--", lw=1.2)
    for d in detected:
        ax_data.axvline(d, color=GREEN, ls="-", lw=1.0, alpha=0.8)
    ax_data.set_ylabel("observation")
    ax_data.set_title(title)

    ax_post.imshow(-np.log(R[:, 1:] + 1e-12), aspect="auto", cmap="gray_r",
                   origin="lower", extent=[0, T, 0, T])
    ax_post.plot(np.arange(T) + 0.5, map_run_length(R)[1:], color=BLUE, lw=1,
                 label="MAP run length")
    for c in true_cps:
        ax_post.axvline(c, color=RED, ls="--", lw=1.2)
    ax_post.set_ylabel("run length")
    ax_post.legend(loc="upper right", fontsize=8)

    ps = prob_short_run(R, k=k)
    ax_sig.plot(ps, color=BLUE, lw=1)
    ax_sig.axhline(thresh, color="#888", ls=":", lw=1)
    for c in true_cps:
        ax_sig.axvline(c, color=RED, ls="--", lw=1.2)
    for d in detected:
        ax_sig.axvline(d, color=GREEN, ls="-", lw=1.0, alpha=0.8)
    ax_sig.set_ylabel(f"P(run len $\\leq$ {k})")
    ax_sig.set_ylim(0, 1)
    ax_sig.set_xlabel("time")
    return detected


def plot_single(data, true_cps, R, *, title, path, color=BLUE, as_bar=False,
                k=10, thresh=0.5):
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True,
                           gridspec_kw={"height_ratios": [1.1, 2, 1]})
    detected = _draw(ax[0], ax[1], ax[2], data, true_cps, R,
                     title=title, color=color, as_bar=as_bar, k=k, thresh=thresh)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return detected


def plot_compare(data, true_cps, R_left, R_right, *, titles, path,
                 color_left=BLUE, color_right="#8d99ae", as_bar=False,
                 k=10, thresh=0.5):
    fig, ax = plt.subplots(3, 2, figsize=(13, 8), sharex=True,
                           gridspec_kw={"height_ratios": [1.1, 2, 1]})
    d_l = _draw(ax[0, 0], ax[1, 0], ax[2, 0], data, true_cps, R_left,
                title=titles[0], color=color_left, as_bar=as_bar, k=k, thresh=thresh)
    d_r = _draw(ax[0, 1], ax[1, 1], ax[2, 1], data, true_cps, R_right,
                title=titles[1], color=color_right, as_bar=as_bar, k=k, thresh=thresh)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return d_l, d_r