"""RAW control (A2): percentile bootstrap intervals for the round-trip flag rates.

Each replicate resamples the 300 RAW evaluation photographs (the same draw for the
untouched photographs and for every decoder, so differences are paired) and the
calibration photographs that set the threshold (700 RAISE or 1,000 COCO), then
recomputes the threshold. This adds threshold uncertainty, which the Wilson
intervals of the A2 report (fixed threshold) leave out.
Usage: python raise_bootstrap.py <dir with scores_<det>.csv> <out.csv> [B]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

R, OUT = Path(sys.argv[1]), Path(sys.argv[2]); B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
DETS = ["bfree", "commfor", "npr", "omniaid"]; DEC = ["orig", "ftmse", "taesd", "cons"]

def wilson(k, n, z=1.96):
    p = k / n; c = (p + z*z/2/n) / (1 + z*z/n); h = z*np.sqrt(p*(1-p)/n + z*z/4/n/n) / (1 + z*z/n)
    return 100*(c-h), 100*(c+h)

rows = []
for det in DETS:
    D = pd.read_csv(R / f"scores_{det}.csv")
    def s(st, g, d, fmt):
        x = D[(D.set == st) & (D.group == g) & (D.decoder == d) & (D.fmt == fmt)].sort_values("idx")
        assert x.idx.is_unique and np.isfinite(x.score).all(); return x.score.to_numpy()
    for fr in ["native", "ds448"]:
        for fmt in ["png", "q95"]:
            ev = {"untouched": s(fr, "real", "none", fmt)} | {d: s(fr, "rt", d, fmt) for d in DEC}
            n = len(ev["untouched"]); assert all(len(v) == n for v in ev.values())
            for q in (.99, .95):
                for src, cal in [("RAISE", s(fr, "calib", "none", fmt)), ("COCO", s("coco", "calib", "none", fmt))]:
                    rng = np.random.default_rng(0)
                    th0 = np.quantile(cal, q)
                    est = {k: 100*np.mean(v > th0) for k, v in ev.items()}
                    boot = {k: np.empty(B) for k in ev}
                    for b in range(B):
                        i = rng.integers(0, n, n); th = np.quantile(cal[rng.integers(0, len(cal), len(cal))], q)
                        for k, v in ev.items(): boot[k][b] = 100*np.mean(v[i] > th)
                    for k in ev:
                        lo, hi = np.percentile(boot[k], [2.5, 97.5]); wl, wh = wilson(int((ev[k] > th0).sum()), n)
                        r = dict(det=det, frame=fr, fmt=fmt, FPR=f"{100*(1-q):.0f}%", thr=src, cond=k, flagged=round(est[k], 1),
                                 boot_lo=round(lo, 1), boot_hi=round(hi, 1), wilson_lo=round(wl, 1), wilson_hi=round(wh, 1))
                        if k != "untouched":
                            dd = boot[k] - boot["untouched"]; r |= dict(diff=round(est[k] - est["untouched"], 1),
                                 diff_lo=round(np.percentile(dd, 2.5), 1), diff_hi=round(np.percentile(dd, 97.5), 1))
                        rows.append(r)
T = pd.DataFrame(rows); T.to_csv(OUT, index=False)
T["w_width"] = T.wilson_hi - T.wilson_lo; T["b_width"] = T.boot_hi - T.boot_lo
pd.set_option("display.width", 250, "display.max_rows", 400)
print(T[(T.FPR == "1%")].to_string(index=False))
