"""Max-over-models decision rule on the joint (r, m) posterior."""
import sys
from functools import partial
import numpy as np, pandas as pd
from scipy.special import logsumexp
from bocpd import constant_hazard
from harness import BMA_COMPONENTS as COMP
from harness import CHANGES, flags_from_signal, generate, make_detector, score
from paths import FIGURES, dat, fig, m5_raw, res

regime = sys.argv[1]
THRESH = np.round(np.concatenate([np.linspace(0.10, 0.90, 17),
                                  [0.93, 0.95, 0.97, 0.985, 0.99, 0.995, 0.999]]), 3)

def bmamax_signal(counts, lam=200, k=10):
    """max_m P(r <= k | m, x_{1:t}) from the joint recursion."""
    import bocpd as B
    data = np.asarray(counts, float); T = len(data); M = len(COMP)
    upms = [make_detector(n, counts) for n in COMP]
    for u in upms: u.reset()
    logq = np.log(np.full(M, 1.0 / M))
    log_R = np.full((M, T + 1, T + 1), -np.inf)
    log_R[:, 0, 0] = logq
    sig = np.zeros(T)
    hazard = partial(constant_hazard, lam)
    for t in range(1, T + 1):
        x = data[t - 1]
        H = hazard(np.arange(t)); log_H, log_1mH = np.log(H), np.log1p(-H)
        joint = np.full((M, t + 1), -np.inf); cp_parts = []
        for m, u in enumerate(upms):
            lp = u.log_pred_prob(x)
            prev = log_R[m, :t, t - 1]
            joint[m, 1:t + 1] = prev + lp + log_1mH
            cp_parts.append(logsumexp(prev + lp + log_H))
        joint[:, 0] = logq + logsumexp(cp_parts)
        joint -= logsumexp(joint)
        log_R[:, :t + 1, t] = joint
        # conditional short-run prob per model, then max
        best = -np.inf
        kk = min(k, t)
        for m in range(M):
            num = logsumexp(joint[m, :kk + 1]); den = logsumexp(joint[m])
            best = max(best, num - den)
        sig[t - 1] = np.exp(best)
        for u in upms: u.update(x)
    return sig

rows = []
for kind in ("null",) + tuple(CHANGES):
    stats = {th: ([], []) for th in THRESH}
    for i in range(30):
        if kind == "null":
            counts, cp = generate(regime, None, seed=1000 + i)
        else:
            counts, cp = generate(regime, kind, seed=8000 + i)
        sig = bmamax_signal(counts)
        for th in THRESH:
            fl = flags_from_signal(sig, th)
            if kind == "null":
                stats[th][0].append(score(fl, None)[2])
            else:
                h, d, _ = score(fl, cp)
                stats[th][0].append(h)
                if not np.isnan(d): stats[th][1].append(d)
    for th in THRESH:
        rows.append(dict(profile=regime, change=kind, thresh=th,
                         val=float(np.mean(stats[th][0])),
                         delay=float(np.median(stats[th][1])) if stats[th][1] else np.nan))
    print(f"{regime} {kind}: done", flush=True)
pd.DataFrame(rows).to_csv(res(f"bmamax_{regime}.csv"), index=False)
