"""Run the Monte Carlo for ONE regime (sys.argv[1]) and save partial CSVs."""
import sys

import numpy as np

from harness import run_experiment
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
N = 30
DETECTORS = ("Gaussian", "Poisson", "NB", "SeasonalPoisson")
THRESH = np.round(np.concatenate([np.linspace(0.10, 0.90, 17),
                                  [0.93, 0.95, 0.97, 0.985]]), 3)

fa, ch = run_experiment(profiles=(regime,), detectors=DETECTORS,
                        n=N, thresholds=THRESH, progress=False)
fa.to_csv(res(f"fa_{regime}.csv"), index=False)
ch.to_csv(res(f"ch_{regime}.csv"), index=False)
print(f"{regime}: done ({len(fa)} fa rows, {len(ch)} ch rows)")
