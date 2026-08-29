import sys
import numpy as np
from harness import run_experiment
from paths import FIGURES, dat, fig, m5_raw, res
regime = sys.argv[1]
THRESH = np.round(np.concatenate([np.linspace(0.10, 0.90, 17),
                                  [0.93, 0.95, 0.97, 0.985, 0.99, 0.995, 0.999]]), 3)
fa, ch = run_experiment(profiles=(regime,), detectors=("BMA",),
                        n=30, thresholds=THRESH, progress=False)
fa.to_csv(res(f"fa5_{regime}.csv"), index=False)
ch.to_csv(res(f"ch5_{regime}.csv"), index=False)
print(f"{regime}: done")
