"""Extended-threshold null calibration + pinning fraction, all detectors."""
import sys
import numpy as np, pandas as pd
from harness import generate, detector_signal, flags_from_signal, score
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
DET = ("Gaussian", "Poisson", "NB", "SeasonalPoisson", "SeasonalNB",
       "SeasonalNBraw", "Decomp", "SeasonalDecomp", "FullDecomp")
EXT = [0.99, 0.995, 0.999]
rows, pin_rows = [], []
for det in DET:
    falses = {th: [] for th in EXT}; pin = []
    for i in range(30):
        counts, _ = generate(regime, None, seed=1000 + i)
        sig = detector_signal(det, counts)
        pin.append(float((sig[21:] > 0.9999).mean()))
        for th in EXT:
            _, _, nf = score(flags_from_signal(sig, th), None)
            falses[th].append(nf)
    for th in EXT:
        rows.append(dict(profile=regime, detector=det, thresh=th,
                         fa_per_series=float(np.mean(falses[th]))))
    pin_rows.append(dict(profile=regime, detector=det, pinned=float(np.mean(pin))))
pd.DataFrame(rows).to_csv(res(f"fa_ext_{regime}.csv"), index=False)
pd.DataFrame(pin_rows).to_csv(res(f"pin_{regime}.csv"), index=False)
print(f"{regime}: done")
