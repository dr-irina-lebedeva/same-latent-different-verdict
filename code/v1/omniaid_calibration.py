"""Post hoc: does the OmniAID decoder drop after q95 depend on the calibration photos? Both JPEG history (COCO = double JPEG, RAISE = single) and threshold change."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from reproduce_table1 import drop_ci, auroc
D = pd.read_csv(ROOT / "outputs/raise/scores_omniaid.csv"); DEC = ["orig", "ftmse", "taesd", "cons"]
s = lambda st, g, d, f="q95": D[(D.set == st) & (D.group == g) & (D.decoder == d) & (D.fmt == f)].sort_values("idx").score.to_numpy()
g = {d: s("gen", "gen", d) for d in DEC}
for st in ["coco", "native", "ds448"]:
    cal, real = s(st, "calib", "none"), s(st, "real", "none")
    for q in (.99, .95):
        t = np.quantile(cal, q); out = []
        for d in DEC:
            c = "" if d == "orig" else " drop %.0f [%.0f,%.0f]" % ((lambda lh: (100*(np.mean(g["orig"] > t) - np.mean(g[d] > t)), 100*lh[0], 100*lh[1]))(drop_ci(cal, g["orig"], g[d], q, 2000)))
            out.append(f"{d} {(g[d] > t).sum()}{c} AUROC {auroc(real, g[d]):.3f}")
        print(f"calib {st} n={len(cal)} nominal {100*(1-q):.0f}% thr {t:.3f} actual FPR {(real > t).sum()}/{len(real)} | " + "; ".join(out))
print("score quantiles (5/50/95%) after q95:", {d: np.round(np.quantile(g[d], [.05, .5, .95]), 2).tolist() for d in DEC}, "coco real", np.round(np.quantile(s("coco", "real", "none"), [.05, .5, .95]), 2).tolist())
