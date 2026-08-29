"""Run ONLY the two new SeasonalNB detectors for one regime; merge later."""
import sys
import numpy as np
from harness import run_experiment
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
THRESH = np.round(np.concatenate([np.linspace(0.10, 0.90, 17),
                                  [0.93, 0.95, 0.97, 0.985]]), 3)
fa, ch = run_experiment(profiles=(regime,), detectors=("SeasonalNB", "SeasonalNBraw"),
                        n=30, thresholds=THRESH, progress=False)
fa.to_csv(res(f"fa2_{regime}.csv"), index=False)
ch.to_csv(res(f"ch2_{regime}.csv"), index=False)
print(f"{regime}: done")
