"""OmniAID: decoder swap on SD1.5, COCO and RAISE round trips. Same thresholds and bootstrap as the paper."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from reproduce_table1 import drop_ci, auroc
D = pd.read_csv(ROOT / "outputs/raise/scores_omniaid.csv"); DEC = ["orig", "ftmse", "taesd", "cons"]
def s(st, g, d, f="png"):
    x = D[(D.set == st) & (D.group == g) & (D.decoder == d) & (D.fmt == f)].sort_values("idx").score.to_numpy(); assert len(x); return x
for f in ["png", "q95"]:
    cal, real = s("coco", "calib", "none", f), s("coco", "real", "none", f); g = {d: s("gen", "gen", d, f) for d in DEC}
    for q in (.99, .95):
        t = np.quantile(cal, q); print(f"SD1.5 {f} nominal {100*(1-q):.0f}% actual FPR {(real>t).sum()}/300 thr {t:.5f} ties at thr {np.sum(cal==t)}")
        for d in DEC:
            lo, hi = drop_ci(cal, g["orig"], g[d], q, 2000)
            print(f"  {d}: TPR {(g[d]>t).sum()}/300 drop {100*(np.mean(g['orig']>t)-np.mean(g[d]>t)):.1f} [{100*lo:.0f},{100*hi:.0f}] AUROC {auroc(real,g[d]):.3f} round trip of COCO photos {(s('coco','real_enc',d,f)>t).sum()}/300 "
                  f"mean shift {np.mean(g[d]-g['orig'])/np.std(np.r_[real,g['orig']]):+.2f} sd")
    for fr in ["native", "ds448"]:
        t = np.quantile(s(fr, "calib", "none", f), .99)
        print(f"RAISE {fr} {f} 1%: untouched {(s(fr,'real','none',f)>t).sum()}/300", {d: f"{(s(fr,'rt',d,f)>t).sum()}/{len(s(fr,'rt',d,f))}" for d in DEC if ((D.set==fr)&(D.group=='rt')&(D.decoder==d)).any()}, {("gen "+d): int((s('gen','gen',d,f)>t).sum()) for d in DEC}, "COCO thr untouched", (s(fr,"real","none",f)>np.quantile(cal,.99)).sum())
