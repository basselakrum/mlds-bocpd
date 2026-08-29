"""Oracle-split attribution: which stream changed?

For each (regime, change) cell this evaluates the four per-stream Bayes factors
of `attribution.stream_bayes_factors` at the KNOWN injection time t*=182 (the
"oracle" split), and converts them into a label with a one-nat margin. The
point of the oracle split is to test the Bayes factors themselves, separately
from the harder problem of estimating where the change was.

Conventions (these reproduce attribution_oracle.csv exactly):
  pre-window 56 d, post-window 28 d (the latter matches the scoring window),
  margin 1 nat, n=30 per cell, seeds 8000+i for changed series and 1000+i for
  nulls, and FULL-SERIES plug-ins for the size profile and size dispersion --
  i.e. the pre-fix grid, as stated in the thesis. The leak direction here is
  conservative: a deflated r_z makes the size factor *less* eager to declare a
  change, so it cannot manufacture the agreements reported.

Usage:  python3 run_attribution.py            -> writes attribution_oracle.csv
        python3 run_attribution.py --check    -> verify against the stored file
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from attribution import attribute, stream_bayes_factors
from harness import estimate_r_sizes, estimate_size_profile, generate
from paths import FIGURES, dat, fig, m5_raw, res

REGIMES = ("near_poisson", "strong_seasonal")
CHANGES = ("level", "intermittency", "dispersion", "seasonal")
# row order of the stored file: all changed cells first, then the two nulls
CELLS = ([(rg, ch) for rg in REGIMES for ch in CHANGES]
         + [(rg, None) for rg in REGIMES])
N = 30
PRE_WIN, POST_WIN, MARGIN = 56, 28, 1.0
OUT = res("attribution_oracle.csv")


def run() -> pd.DataFrame:
    rows = []
    for regime, change in CELLS:
        for i in range(N):
            seed = (1000 + i) if change is None else (8000 + i)
            counts, cp = generate(regime, change, seed=seed)
            split = cp if cp is not None else 182      # nulls: same split time
            # full-series (pre-fix) plug-ins, per the thesis
            size_profile = estimate_size_profile(counts)
            r_z = estimate_r_sizes(counts, size_profile)
            bfs = stream_bayes_factors(counts, split, r_z,
                                       size_profile=size_profile,
                                       pre_win=PRE_WIN, post_win=POST_WIN)
            rows.append(dict(regime=regime,
                             change="null" if change is None else change,
                             lab=attribute(bfs, margin=MARGIN),
                             occ_pooled=bfs["occ_pooled"],
                             occ_bank=bfs["occ_bank"],
                             size=bfs["size"],
                             size_free=bfs["size_free"]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run()
    if "--check" in sys.argv:
        ref = pd.read_csv(OUT, keep_default_na=False)
        num = ["occ_pooled", "occ_bank", "size", "size_free"]
        worst = float(np.abs(df[num].to_numpy() - ref[num].to_numpy()).max())
        same = bool((df["lab"].to_numpy() == ref["lab"].to_numpy()).all())
        print(f"rows {len(df)} vs {len(ref)} | labels identical: {same} "
              f"| worst |diff| in Bayes factors: {worst:.2e}")
        sys.exit(0 if same and worst < 1e-9 else 1)
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(df)} rows)")
    print(df.groupby(["regime", "change"]).lab.value_counts().unstack(fill_value=0))
