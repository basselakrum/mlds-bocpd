"""M5 external validation, step 3: scoring against pre-registered predictions.

PRE-REGISTERED (stated before computing, harness-style):
  P1  Floor ordering transfers: Gaussian/Poisson alarm rates >> count family,
      Poisson pinning largest on A_frequent/B_lumpy; count family lowest.
  P2  Decomposition family has the lowest real-null alarm floors.
  P3  level_down, strict budget: SeasonalDecomp top excess recall (its
      synthetic signature, F7/F17).
  P4  intermittency: NB/SeasonalNB >= decomposition family (real occurrence is
      autocorrelated; F24 predicts the Bernoulli-iid occurrence stream is the
      vulnerable part).
  P5  seasonal_flat: SeasonalNB/FullDecomp >> NB in excess recall.
  P6  Absolute floors do NOT reach 0 (real "nulls" contain real changes);
      expect count-family minima ~1-6 alarms/yr, read as upper bounds on FA.

Design notes. FA here is an ALARM-RATE budget on real nulls (upper bound on
true FA). Thresholds are calibrated per (stratum, detector) on the paired
uninjected windows; recall on injected copies of the SAME series; chance =
hit rate of the paired nulls in the same scoring window, so excess recall is
a genuinely paired contrast. Conventions unchanged: warm-up 21, refractory
10, window 28, budgets <=2 / <=12 per 343 scored days.

Outputs: m5_fa.csv, m5_results.csv.
"""
import numpy as np
import pandas as pd

from harness import flags_from_signal
from paths import FIGURES, dat, fig, m5_raw, res

META = pd.read_csv(dat("m5_selected_meta.csv"))
T_STAR, WIN = 182, 28
NULL_DETS = ["Gaussian", "Poisson", "NB", "SeasonalNB", "SeasonalDecomp",
             "FullDecomp"]
CH_DETS = ["NB", "SeasonalNB", "SeasonalDecomp", "FullDecomp"]
KINDS = ["level_down", "level_up", "intermittency", "seasonal_flat"]
THS = sorted(pd.read_csv(res("seasonal_fa.csv")).thresh.unique())

fa_rows = []
null_flags = {}
for det in NULL_DETS:
    S = np.load(dat(f"m5_sig_null_{det}.npy"))
    pin = float((S[:, 21:] > 0.9999).mean())
    for stratum, g in META.groupby("stratum"):
        idx = g.idx.to_numpy()
        for th in THS:
            fl = [flags_from_signal(S[i], th) for i in idx]
            null_flags[(det, stratum, th)] = fl
            fa_rows.append(dict(stratum=stratum, detector=det, thresh=th,
                                alarms_per_series=float(np.mean(
                                    [len(f) for f in fl])),
                                pinning=float((S[idx][:, 21:] > 0.9999)
                                              .mean())))
    print(f"null {det} scored (overall pinning {pin:.3f})", flush=True)
fa = pd.DataFrame(fa_rows)
fa.to_csv(res("m5_fa.csv"), index=False)

rows = []
for det in CH_DETS:
    for kind in KINDS:
        S = np.load(dat(f"m5_sig_{kind}_{det}.npy"))
        for stratum, g in META.groupby("stratum"):
            idx = g.idx.to_numpy()
            gfa = fa[(fa.stratum == stratum) & (fa.detector == det)]
            for budget in (2.0, 12.0):
                ok = gfa[gfa.alarms_per_series <= budget]
                if not len(ok):
                    continue
                best = None
                for th in sorted(ok.thresh):
                    hits, dls = [], []
                    for i in idx:
                        fl = [f for f in flags_from_signal(S[i], th)
                              if T_STAR <= f <= T_STAR + WIN]
                        hits.append(1 if fl else 0)
                        if fl:
                            dls.append(min(fl) - T_STAR)
                    rec = float(np.mean(hits))
                    if best is None or rec > best[0]:
                        ch = float(np.mean(
                            [1 if any(T_STAR <= f <= T_STAR + WIN
                                      for f in fl) else 0
                             for fl in null_flags[(det, stratum, th)]]))
                        best = (rec, th, ch,
                                float(np.median(dls)) if dls else np.nan)
                rec, th, ch, dl = best
                rows.append(dict(stratum=stratum, change=kind, detector=det,
                                 budget=budget, thresh=th, recall=rec,
                                 chance=ch, excess=rec - ch,
                                 median_delay=dl))
        print(f"{kind} {det} scored", flush=True)
pd.DataFrame(rows).to_csv(res("m5_results.csv"), index=False)
print("m5_fa.csv + m5_results.csv written")
