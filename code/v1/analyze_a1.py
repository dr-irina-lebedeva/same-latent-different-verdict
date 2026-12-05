"""A1 report: official AEROBLADE (min over 3 AEs; SD1 only) vs our implementation. Bootstrap as in reproduce_table1.py."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from reproduce_table1 import drop_ci, auroc
A = ROOT / "outputs/a1"; DEC = ["orig", "ftmse", "taesd", "cons"]
SHORT = {"CompVis/stable-diffusion-v1-1": "SD1", "stabilityai/stable-diffusion-2-base": "SD2", "kandinsky-community/kandinsky-2-1": "KD2.1", "max": "min of 3 (official default)"}
df = pd.concat([pd.read_csv(f).assign(group=f.stem.rsplit("_", 1)[0], decoder=f.stem.rsplit("_", 1)[1]) for f in sorted(A.glob("*.csv"))])
df["idx"] = df.file.str[:4].astype(int); df["cfg"] = df.repo_id.map(SHORT)
s = lambda c, g, d: df[(df.cfg == c) & (df.group == g) & (df.decoder == d)].sort_values("idx").distance.to_numpy()
old = pd.read_csv(ROOT / "scores/sd15_main_n300/v3_new_scores.csv"); old = old[old.detector == "aero_orig"]
so = lambda c, g, d: old[(old.group == g) & (old.decoder == d)].sort_values("idx").score.to_numpy()
rows = []
for c, get in [(c, s) for c in ["min of 3 (official default)", "SD1", "SD2", "KD2.1"]] + [("ours (SD1.5 AE)", so)]:
    cal, real = get(c, "calib", "none"), get(c, "real", "none")
    g = {d: get(c, "gen", d) for d in DEC}
    assert len(cal) == 1000 and all(len(x) == 300 for x in [real, *g.values()]), c
    for q in (.99, .95):
        t = np.quantile(cal, q); r = {"config": c, "nominal FPR": f"{100*(1-q):.0f}%", "actual FPR": f"{(real>t).sum()}/300"}
        for d in DEC:
            r[f"TPR {d}"] = f"{(g[d]>t).sum()}/300"
            if d != "orig":
                lo, hi = drop_ci(cal, g["orig"], g[d], q, 2000); r[f"drop {d}"] = f"{100*(np.mean(g['orig']>t)-np.mean(g[d]>t)):.0f} [{100*lo:.0f},{100*hi:.0f}]"
        r["AUROC cons"] = f"{auroc(real, g['cons']):.3f}"
        rows.append(r)
T = pd.DataFrame(rows); pd.set_option("display.width", 250, "display.max_columns", 30); print(T.to_string(index=False))
print("\nimplementation check, official SD1 vs ours, Spearman:", {k: round(float(pd.Series(s("SD1", *k)).corr(pd.Series(so(0, *k)), method="spearman")), 4) for k in [("calib", "none"), ("gen", "orig"), ("gen", "cons")]})
T.to_csv(ROOT / "outputs/a1_report.csv", index=False)
