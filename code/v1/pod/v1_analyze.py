"""Report for PLAN_POD.md: python v1_analyze.py runs/sdxl runs/flux > report_v1_pod.txt"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

def drop_ci(cal, base, alt, q, n=2000):
    r = np.random.default_rng(0); out = []
    for _ in range(n):
        t = np.quantile(cal[r.integers(0, len(cal), len(cal))], q); k = r.integers(0, len(base), len(base))
        out.append(np.mean(base[k] > t) - np.mean(alt[k] > t))
    return np.percentile(out, 2.5), np.percentile(out, 97.5)

def auroc(neg, pos):
    r = pd.Series(np.r_[neg, pos]).rank().to_numpy(); return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))

for run in sys.argv[1:]:
    fs = sorted(Path(run).glob("scores/*.csv"))
    if not fs: print(f"## {run}: no scores\n"); continue
    D = pd.concat([pd.read_csv(f) for f in fs]); decs = [d for d in ["orig", "fp16fix", "taesdxl", "taef1"] if d in set(D.decoder)]; rows = []
    for (det, fr, fmt), X in D.groupby(["detector", "frame", "fmt"]):
        s = lambda g, d: X[(X.group == g) & (X.decoder == d)].sort_values("idx").score.to_numpy()
        cal, real = s("calib", "none"), s("real", "none"); base = s("gen", "orig")
        for q in (.99, .95):
            t = np.quantile(cal, q)
            for d in decs:
                g = s("gen", d); rt = s("real_enc", d); lo, hi = drop_ci(cal, base, g, q) if d != "orig" else (0, 0)
                rows.append(dict(detector=det, frame=fr, fmt=fmt, FPR=f"{100*(1-q):.0f}%", decoder=d, TPR=f"{(g>t).sum()}/{len(g)}", drop=f"{100*(np.mean(base>t)-np.mean(g>t)):.1f} [{100*lo:.0f},{100*hi:.0f}]",
                                 AUROC=round(auroc(real, g), 3), actual_FPR=f"{(real>t).sum()}/{len(real)}", roundtrip=f"{(rt>t).sum()}/{len(rt)}" if len(rt) else "",
                                 usable=np.mean(base > t) >= .5, effect=bool(d != "orig" and np.mean(base > t) >= .5 and abs(np.mean(base>t)-np.mean(g>t)) >= .1 and (lo > 0 or hi < 0))))
    T = pd.DataFrame(rows); T.to_csv(Path(run) / "report_v1_pod.csv", index=False); pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 20)
    print(f"## {run}"); print(T.to_string(index=False)); print()
    E1 = T[(T.FPR == "1%") & (T.fmt == "png") & (T.frame == "full") & T.effect & ~T.decoder.isin(["fp16fix"])]
    print("Planned reading, lossless full frame, 1% FPR:", "HOLDS" if E1.detector.nunique() >= 2 else "does not reach two usable detectors", sorted(set(E1.detector)), "\n")
