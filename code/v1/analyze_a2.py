"""A2 report and figure F4 (score minus threshold). Reading rule: PLAN_A2_RAISE.md."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from reproduce_table1 import auroc
R = ROOT / "outputs/raise"; OUT = ROOT / "outputs/a2"; OUT.mkdir(exist_ok=True)
DETS = {"bfree": "B-Free", "commfor": "Community-Forensics", "npr": "NPR"}
DEC = [d for d in ["orig", "ftmse", "taesd", "cons"] if (R / "rt/native" / d / "0299.png").exists()]
D = pd.concat([pd.read_csv(R / f"scores_{d}.csv").assign(det=d) for d in DETS])
def s(det, st, g, d, fmt):
    x = D[(D.det == det) & (D.set == st) & (D.group == g) & (D.decoder == d) & (D.fmt == fmt)].sort_values("idx").score.to_numpy()
    assert len(x) and np.isfinite(x).all(), (det, st, g, d, fmt); return x
def wilson(k, n, z=1.96):
    p = k / n; c = (p + z*z/2/n) / (1 + z*z/n); h = z*np.sqrt(p*(1-p)/n + z*z/4/n/n) / (1 + z*z/n)
    return f"{100*p:.1f} [{100*(c-h):.0f},{100*(c+h):.0f}]"
rows = []
for det in DETS:
    for fr in ["native", "ds448"]:
        for fmt in ["png", "q95"]:
            cal, real = s(det, fr, "calib", "none", fmt), s(det, fr, "real", "none", fmt)
            for q in (.99, .95):
                for src, th in [("RAISE", np.quantile(cal, q)), ("COCO", np.quantile(s(det, "coco", "calib", "none", fmt), q))]:
                    r = {"det": det, "frame": fr, "fmt": fmt, "FPR": f"{100*(1-q):.0f}%", "thr": src, "untouched": wilson((real > th).sum(), len(real))}
                    for d in DEC:
                        rt, gen = s(det, fr, "rt", d, fmt), s(det, "gen", "gen", d, fmt)
                        r[f"RT {d}"] = wilson((rt > th).sum(), len(rt)); r[f"gen {d}"] = f"{100*np.mean(gen > th):.1f}"
                        r[f"AUROC gen vs RT {d}"] = round(auroc(rt, gen), 3)
                    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(OUT / "a2_report.csv", index=False)
pd.set_option("display.width", 300, "display.max_columns", 40, "display.max_rows", 200)
print(T[(T.FPR == "1%") & (T.thr == "RAISE")].to_string(index=False)); print(T[(T.FPR == "1%") & (T.thr == "COCO")].to_string(index=False))
for fr in ["native", "ds448"]:
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.5), sharex="col")
    for j, det in enumerate(["bfree", "commfor"]):
        for i, fmt in enumerate(["png", "q95"]):
            th = np.quantile(s(det, fr, "calib", "none", fmt), .99)
            for x, lab, c in [(s(det, fr, "real", "none", fmt), "untouched RAW photo", "#4477AA"), (s(det, fr, "rt", "orig", fmt), "RAW photo after VAE", "#EE7733"), (s(det, "gen", "gen", "orig", fmt), "generated", "#117733")]:
                ax[i, j].hist(x - th, bins=40, alpha=.55, color=c, label=lab, density=True)
            ax[i, j].axvline(0, color="k", lw=1); ax[i, j].set_title(f"{DETS[det]}, {'lossless' if fmt == 'png' else 'JPEG q95'}", fontsize=10)
        ax[1, j].set_xlabel("score minus 1% FPR threshold")
    ax[0, 0].legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / f"F4_{fr}.png", dpi=200); fig.savefig(OUT / f"F4_{fr}.pdf")
