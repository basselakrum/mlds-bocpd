"""Generate the thesis figures as vector PDFs into ../MLDS_Template_26/images/.

All figures are rebuilt from the result CSVs (or cheap reruns) with fonts
sized for embedding at \\textwidth in the MLDS template. Run chunked:
    python3 make_thesis_figs.py demo|floors|rcurve|mag|bma|m5
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from paths import FIGURES, dat, fig, m5_raw, res

OUT = str(FIGURES) + "/"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                     "axes.labelsize": 9.5, "legend.fontsize": 8.5,
                     "figure.dpi": 150})
BLUE, GOLD, GREEN, RED, PURPLE, GREY = ("#1b6ca8", "#c8a415", "#1e7a34",
                                        "#c62828", "#6a4c93", "#666666")
which = sys.argv[1] if len(sys.argv) > 1 else "all"


def bocpd_demo():
    from functools import partial
    import numpy as np
    from synthetic import poisson_segments
    from bocpd import bocpd, constant_hazard
    from models import PoissonGammaUPM
    data, cps = poisson_segments(seg_rates=(4, 14, 7), seg_len=90, seed=1)
    R, _ = bocpd(data, PoissonGammaUPM(1.0, 1.0),
                 partial(constant_hazard, 200))
    T = len(data)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 4.0), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 1.5]))
    a1.bar(np.arange(T), data, width=1.0, color=GREY, alpha=0.85)
    a1.set_ylabel("count $x_t$")
    logR = np.log(R[:, 1:] + 1e-12)
    a2.imshow(logR, origin="lower", aspect="auto", cmap="Greys",
              vmin=-12, vmax=0, extent=(0.5, T + 0.5, 0, R.shape[0]))
    a2.plot(np.arange(1, T + 1), np.argmax(R[:, 1:], axis=0), color=RED,
            lw=1.0, label="MAP run length")
    a2.set_ylim(0, 140)
    a2.set_ylabel(r"run length $r_t$")
    a2.set_xlabel("day $t$")
    a2.legend(fontsize=7, loc="upper left")
    for c in cps:
        a1.axvline(c, color=RED, ls="--", lw=0.9)
        a2.axvline(c, color=RED, ls="--", lw=0.9)
    fig.align_ylabels([a1, a2])
    fig.tight_layout()
    fig.savefig(OUT + "fig_bocpd.pdf")
    print("fig_bocpd.pdf")


def demo():
    from harness import generate, detector_signal
    counts, cp = generate("strong_seasonal", "seasonal", seed=8010)
    rows = [("Poisson–Gamma (rung 2)", "Poisson", RED),
            ("seasonal offset (rung 4)", "SeasonalPoisson", PURPLE),
            ("seasonal NB (rung 5)", "SeasonalNB", BLUE)]
    fig, axes = plt.subplots(4, 1, figsize=(6.4, 4.4), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.25, 1, 1, 1]))
    axes[0].bar(np.arange(len(counts)), counts, width=1.0, color=GREY,
                alpha=0.8)
    axes[0].set_ylabel("daily demand")
    for ax, (name, det, col) in zip(axes[1:], rows):
        sig = detector_signal(det, counts, est_window=84)
        ax.plot(sig, color=col, lw=0.9)
        ax.axhline(0.5, color="k", ls=":", lw=0.7)
        ax.set_ylim(-0.04, 1.04)
        ax.set_ylabel(r"$\mathrm{P}(r_t \leq 10)$")
        # white bbox: the signal reaches 1.0, so an unbacked label is overwritten
        ax.text(0.01, 0.78, name, transform=ax.transAxes, fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85,
                          boxstyle="square,pad=0.15"))
    for ax in axes:
        ax.axvline(cp, color=RED, ls="--", lw=1.0)
    axes[-1].set_xlabel("day $t$")
    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(OUT + "fig_demo.pdf")
    print("fig_demo.pdf")


def floors():
    LADDER = ["Gaussian", "Poisson", "SeasonalPoisson", "NB", "SeasonalNBraw",
              "SeasonalNB", "Decomp", "SeasonalDecomp", "FullDecomp", "BMA"]
    REGIMES = ["near_poisson", "strong_seasonal", "overdispersed"]
    fa = pd.read_csv(res("seasonal_fa.csv"))
    fl = fa.groupby(["profile", "detector"]).fa_per_series.min()
    pins = pd.concat([pd.read_csv(res(f"pin_{r}.csv")) for r in REGIMES])
    pins = pins.set_index(["profile", "detector"]).pinned
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.9), sharey=True)
    for ax, reg in zip(axes, REGIMES):
        dets = [d for d in LADDER if (reg, d) in fl.index]
        vals = [fl.loc[(reg, d)] for d in dets]
        pin = [pins.get((reg, d), 0.0) for d in dets]
        cols = [RED if p > 0.05 else BLUE for p in pin]
        ax.bar(range(len(dets)), vals, color=cols, alpha=0.88)
        prev = None                      # (x, label height) of the last label
        for x, (v, p) in enumerate(zip(vals, pin)):
            if p < 0.005:
                continue
            y = v + 0.6
            # lift the label if the neighbouring bar's label would touch it
            if prev is not None and x - prev[0] == 1 and abs(y - prev[1]) < 1.6:
                y = prev[1] + 2.0
            ax.text(x, y, f"{p:.2f}", ha="center", fontsize=6.5)
            prev = (x, y)
        ax.set_xticks(range(len(dets)))
        # vertical labels sit directly under their own bar; at 65 degrees the
        # text drifts left of its tick and the tall bars look mislabelled
        ax.set_xticklabels(dets, rotation=90, ha="center", fontsize=6.5)
        ax.set_title(reg.replace("_", " "), fontsize=9)
        ax.axhline(2, color="k", ls=":", lw=0.7)
        ax.axhline(12, color="k", ls="--", lw=0.7)
    axes[0].set_ylabel("FA floor (alarms/yr)")
    # headroom so the pinning labels above the tallest bars are never clipped
    axes[0].set_ylim(0, 34)
    handles = [plt.Rectangle((0, 0), 1, 1, color=RED, alpha=0.88),
               plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.88)]
    # legend on the near-Poisson panel: the only one with free space above the
    # bars, so it can never overlap a bar or its pinning annotation
    axes[0].legend(handles, ["hard (pinning$>$0.05)", "soft / none"],
                   fontsize=6.5, loc="upper right", framealpha=0.95,
                   borderpad=0.35, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(OUT + "fig_floors.pdf")
    print("fig_floors.pdf")


def rcurve():
    rc = pd.read_csv(res("rcurve_all_combined.csv"))
    rc["change"] = rc.change.fillna("null")   # gotcha #1: pandas reads "null" as NaN
    nulls = rc[rc.change == "null"]
    ch = rc[rc.change != "null"]
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.1), sharex=True,
                             sharey=True)
    colors = dict(level=BLUE, intermittency=GREEN, dispersion=RED,
                  seasonal=GOLD)
    for j, reg in enumerate(["near_poisson", "strong_seasonal"]):
        for i, budget in enumerate([2.0, 12.0]):
            ax = axes[i, j]
            nn = nulls[nulls.regime == reg]
            for c, col in colors.items():
                xs, ys = [], []
                for r, g in ch[(ch.regime == reg) & (ch.change == c)] \
                        .groupby("r"):
                    okth = nn[(nn.r == r) &
                              (nn.fa_per_series <= budget)].thresh
                    if not len(okth):
                        continue
                    ok = g[g.thresh.isin(okth)]
                    if len(ok):
                        xs.append(r)
                        ys.append(ok.recall.max())
                ax.plot(xs, ys, "o-", color=col, lw=1.1, ms=3, label=c)
            ax.set_xscale("log")
            if i == 0:
                ax.set_title(reg.replace("_", " "), fontsize=9)
            if j == 0:
                ax.set_ylabel(f"recall at $\\leq${budget:.0f} FA/yr")
            if i == 1:
                ax.set_xlabel("plugged-in size $r$")
            ax.axvline(25, color="k", ls="--", lw=0.7)
    axes[0, 0].legend(fontsize=7, loc="upper left", ncol=1)
    fig.tight_layout()
    fig.savefig(OUT + "fig_rcurve.pdf")
    print("fig_rcurve.pdf")


def mag():
    ch = pd.read_csv(res("mag_all.csv"))
    fa = pd.read_csv(res("seasonal_fa.csv"))
    M = ch[ch.change == "dispersion"].merge(
        fa, on=["profile", "detector", "thresh"])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
    dets = dict(NB=BLUE, SeasonalNB=GOLD, SeasonalDecomp=GREEN,
                FullDecomp=RED)
    for ax, reg in zip(axes, ["near_poisson", "strong_seasonal"]):
        for det, col in dets.items():
            ok = M[(M.profile == reg) & (M.detector == det) &
                   (M.fa_per_series <= 2.0)]
            best = ok.groupby("mag").recall.max()
            if not len(best):
                continue
            x = 1.0 / best.index.to_numpy()   # larger = stronger change
            o = np.argsort(x)
            ax.plot(x[o], best.to_numpy()[o], "o-", color=col, lw=1.1,
                    ms=3.5, label=det)
        ax.set_xscale("log")
        ax.set_xlabel(r"dispersion change strength $1/m$ ($r \to m\,r$)")
        ax.set_title(reg.replace("_", " "), fontsize=9)
    axes[0].set_ylabel(r"recall at $\leq$2 FA/yr")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT + "fig_mag.pdf")
    print("fig_mag.pdf")


def bma():
    from functools import partial
    from bocpd import bocpd_bma, constant_hazard
    from harness import BMA_COMPONENTS, generate, make_detector
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 4.0), sharex=True)
    cols = [BLUE, GOLD, GREEN, RED]
    for ax, reg in zip(axes, ["near_poisson", "strong_seasonal",
                              "overdispersed"]):
        counts, _ = generate(reg, None, seed=1000)
        upms = [make_detector(n, counts[:84]) for n in BMA_COMPONENTS]
        _, _, mp = bocpd_bma(counts, upms, partial(constant_hazard, 200))
        for m, (name, col) in enumerate(zip(BMA_COMPONENTS, cols)):
            ax.plot(mp[:, m], color=col, lw=1.0, label=name)
        ax.set_ylabel(reg.replace("_", "\n"), fontsize=8)
        ax.set_ylim(-0.04, 1.04)
    axes[0].legend(fontsize=7, ncol=4, loc="upper center",
                   bbox_to_anchor=(0.5, 1.35))
    axes[2].set_xlabel("day $t$")
    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(OUT + "fig_bma.pdf")
    print("fig_bma.pdf")


def m5():
    fa = pd.read_csv(res("m5_fa.csv"))
    fl = fa.loc[fa.groupby(["stratum", "detector"])
                .alarms_per_series.idxmin()]
    order = ["Gaussian", "Poisson", "NB", "SeasonalNB", "SeasonalDecomp",
             "FullDecomp"]
    strata = ["A_frequent", "B_lumpy", "C_intermittent"]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    w = 0.26
    scol = dict(A_frequent=BLUE, B_lumpy=RED, C_intermittent=GOLD)
    for k, s in enumerate(strata):
        sub = fl[fl.stratum == s].set_index("detector")
        vals = [sub.loc[d].alarms_per_series for d in order]
        pins = [sub.loc[d].pinning for d in order]
        ax.bar(np.arange(len(order)) + (k - 1) * w, vals, width=w,
               color=scol[s], alpha=0.88, label=s.replace("_", " "))
        for x, (v, p) in enumerate(zip(vals, pins)):
            if p >= 0.01:
                ax.text(x + (k - 1) * w, v + 0.15, f"{p:.2f}", ha="center",
                        fontsize=6)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("alarm-rate floor (alarms/yr)")
    ax.axhline(2, color="k", ls=":", lw=0.7)
    ax.axhline(12, color="k", ls="--", lw=0.7)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT + "fig_m5.pdf")
    print("fig_m5.pdf")


FUNCS = dict(bocpd_demo=bocpd_demo, demo=demo, floors=floors, rcurve=rcurve, mag=mag, bma=bma,
             m5=m5)
for name, fn in FUNCS.items():
    if which in (name, "all"):
        fn()
