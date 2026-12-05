"""A2: round-trip RAISE photos through the four decoders, score everything, lossless and q95. See PLAN_A2_RAISE.md.
    python raise_run.py decode | score | check
"""
import sys, types
from pathlib import Path
import pandas as pd, torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/scripts")); sys.path.insert(0, str(ROOT / "outputs/ext/B-Free/code"))
import dod_mac_pilot as M, dod_v3 as V3, dod_jpeg as J

OUT = ROOT / "outputs/raise"; IMG = ROOT / "outputs/images/runs/n300"; DEV = "mps"; NEV = 300
DECS = ["orig", "ftmse", "taesd", "cons"]; FRAMES = ["native", "ds448"]
M.SD_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
a = types.SimpleNamespace(device=DEV, fake_models=False, cache=ROOT / "outputs/ext")


@torch.no_grad()
def roundtrip(enc, dec, name, src, i):
    z = enc.encode(M.to_tensor(Image.open(src)).to(DEV)).latent_dist.mean
    if name == "cons":   # same call as the paper: unscaled latent, seed 3000 + i
        x = dec.decode(z.to(dec.dtype), generator=torch.Generator("cpu").manual_seed(3000 + i)).sample
    else:                # TAESD takes the scaled latent
        x = dec.decode(z * 0.18215 if name == "taesd" else z).sample
    return M.to_pil(x.float().clamp(-1, 1))


def decode():
    for name in sys.argv[2:] or DECS:
        enc = M.load_vae("orig", DEV)
        dec = V3.load_cons(a)[0].half() if name == "cons" else enc if name == "orig" else M.load_vae(name, DEV)
        for fr in FRAMES:
            o = OUT / "rt" / fr / name; o.mkdir(parents=True, exist_ok=True)
            for i in range(NEV):
                p = o / f"{i:04d}.png"; src = OUT / fr / f"{i:04d}.png"
                if p.exists() or not src.exists(): continue
                roundtrip(enc, dec, name, src, i).save(p)
            print("decoded", name, fr, len(list(o.glob("*.png"))), flush=True)
        del enc, dec; M.free(DEV)


class BFree:   # same steps as the official main_bfree.py
    def __init__(self):
        import yaml
        from torchvision.transforms import Compose
        from utils.normalization import get_list_norm
        from networks import get_network, load_weights
        w = ROOT / "outputs/ext/B-Free/code/weights/BFREE_dino2reg4"; c = yaml.safe_load((w / "config.yaml").read_text())
        self.m = load_weights(get_network(c["arch"]), str(w / c["weights_file"])).to(DEV).eval()
        self.tf = Compose(get_list_norm(c["norm_type"]))
    @torch.no_grad()
    def __call__(self, im):
        y = self.m(self.tf(im.convert("RGB"))[None].to(DEV)).cpu()
        return float(y[0, 0] if y.shape[1] == 1 else y[0, 1] - y[0, 0])


def detectors():
    yield "bfree", BFree()
    yield "commfor", V3.CommFor(a)
    for m in [m for m in sys.modules if m.split(".")[0] in ("networks", "utils")]: del sys.modules[m]   # B-Free's, same names as NPR's
    sys.path.remove(str(ROOT / "outputs/ext/B-Free/code"))
    npr = M.load_npr(a)
    if npr: yield "npr", npr


def items():
    nc = len(list((OUT / "native").glob("*.png")))
    for fr in FRAMES:
        for i in range(nc):
            yield fr, "real" if i < NEV else "calib", "none", i, OUT / fr / f"{i:04d}.png"
        for d in DECS:
            for i in range(NEV): yield fr, "rt", d, i, OUT / "rt" / fr / d / f"{i:04d}.png"
    for d in DECS:
        for i in range(300): yield "gen", "gen", d, i, IMG / "png/gen" / d / f"{i:04d}.png"
    for i in range(1000): yield "coco", "calib", "none", i, IMG / "data/calib" / f"{i:04d}.png"


def score_with(name, det, its):
    """Score what is not in the CSV yet (the Consistency Decoder images arrive later)."""
    fp = OUT / f"scores_{name}.csv"; cols = ["set", "group", "decoder", "idx", "fmt"]
    old = pd.read_csv(fp, keep_default_na=False, dtype={"score": float}) if fp.exists() else pd.DataFrame(columns=cols + ["score"])
    have = set(old[cols[:4]].itertuples(index=False, name=None)); rows = []
    todo = [x for x in its if x[:4] not in have and x[4].exists()]
    print(name, "to score:", len(todo), flush=True)
    for fr, g, d, i, p in todo:
        im = Image.open(p).convert("RGB")
        rows += [(fr, g, d, i, "png", det(im)), (fr, g, d, i, "q95", det(J.jpeg(im, 95)))]
    if rows: pd.concat([old, pd.DataFrame(rows, columns=cols + ["score"])]).to_csv(fp, index=False)


def score():
    for name, det in detectors():
        score_with(name, det, items())


def check():
    """Mac scores must match the paper's stored scores on the stored images."""
    old = {"bfree": "sd15_main_n300_v4/bfree_scores_v4.csv", "commfor": "sd15_main_n300/v3_new_scores.csv", "npr": "sd15_main_n300/scores_all.csv"}
    for name, det in detectors():
        o = pd.concat([pd.read_csv(ROOT / "scores" / f) for f in (old[name], "sd15_main_n300/v3_base_scores.csv")])
        o = o.drop_duplicates(["group", "decoder", "idx", "detector"]); o = o[o.detector == name].set_index(["group", "decoder", "idx"]).score
        sd = o.loc[[("real", "none"), ("gen", "orig")][0]].std()
        df = [abs(det(Image.open(IMG / p / f"{i:04d}.png")) - o[(g, d, i)]) for g, d, p in
              [("real", "none", "data/real"), ("gen", "orig", "png/gen/orig"), ("gen", "cons", "png/gen/cons")] for i in range(15)]
        print(name, "n", len(df), "max |diff|", max(df), "in s.d. of real", max(df) / sd, flush=True)


@torch.no_grad()
def check_decode():
    """Mac round trip of the stored COCO photos vs the stored round-trip PNGs (mean abs pixel difference, 0-255)."""
    import numpy as np
    for name in sys.argv[2:] or DECS:
        enc = M.load_vae("orig", DEV)
        dec = V3.load_cons(a)[0].half() if name == "cons" else enc if name == "orig" else M.load_vae(name, DEV)
        ds = [np.abs(np.asarray(roundtrip(enc, dec, name, IMG / "data/real" / f"{i:04d}.png", i)).astype(int)
                     - np.asarray(Image.open(IMG / "png/real_enc" / name / f"{i:04d}.png").convert("RGB")).astype(int)).mean() for i in range(4)]
        print(name, [round(float(x), 3) for x in ds], flush=True); del enc, dec; M.free(DEV)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
