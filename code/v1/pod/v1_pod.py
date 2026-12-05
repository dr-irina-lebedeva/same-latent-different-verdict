"""RunPod stage for v1 (PLAN_POD.md). Resumable: every stage skips what already exists.
    python v1_pod.py photos|fluxdata|fluxgen|fluxdecode|score --model sdxl|flux --out runs/sdxl"""
import argparse, io, json, math, os, random, sys, types, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
import dod_mac_pilot as M, dod_v3 as V3, dod_e4 as E4, dod_jpeg as J, dod_sdxl as S
CROP = 448; HERE = Path(__file__).resolve().parent
log = M.log
DECS = {"sdxl": ["orig", "fp16fix", "taesdxl"], "flux": ["orig", "taef1"]}
FLUX_N_SEED = 7000
to8 = lambda im: im.crop(((im.width % 8) // 2, (im.height % 8) // 2, (im.width % 8) // 2 + im.width // 8 * 8, (im.height % 8) // 2 + im.height // 8 * 8))
meta_of = lambda a: json.loads((a.out / "data/meta.json").read_text())


def get(url):
    for k in range(4):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except Exception as e:
            if k == 3: raise


# ---- whole COCO photos (the dod_sdxl data stage keeps only the 448 crops)
def stage_photos(a):
    for key, sub in [("eval", "real_full"), ("calib", "calib_full")]:
        d = a.out / "data" / sub; d.mkdir(parents=True, exist_ok=True)
        for m in meta_of(a)[key]:
            p = d / f"{m['k']:04d}.png"
            if not p.exists():
                sp = m.get("split", "val2017")
                Image.open(io.BytesIO(get(f"http://images.cocodataset.org/{sp}/{m['coco_id']:012d}.jpg"))).convert("RGB").save(p)
        log("photos", sub, len(list(d.glob("*.png"))))


# ---- FLUX.1-schnell
def stage_fluxdata(a):
    mp = a.out / "data/meta.json"
    if mp.exists(): log("flux data: already done"); return
    for s in ("real", "calib"): (a.out / "data" / s).mkdir(parents=True, exist_ok=True)
    tr = S.ann_json(a, "train"); caps = {}
    for c in tr["annotations"]: caps.setdefault(c["image_id"], c["caption"].strip())
    used = {m["coco_id"] for m in json.loads((HERE / "frozen/sdxl_manifest.json").read_text())["calib"]}
    pool = sorted(i["id"] for i in tr["images"] if min(i["width"], i["height"]) >= CROP and i["id"] in caps and i["id"] not in used)
    random.Random(2029).shuffle(pool); it = iter(pool); out = {}
    for key, sub, n in [("eval", "real", a.n), ("calib", "calib", a.calib)]:
        lst = out[key] = []
        while len(lst) < n:
            iid = next(it)
            try:
                im = Image.open(io.BytesIO(get(S.TRAIN_URL.format(iid)))).convert("RGB")
            except Exception as e:
                log("skip", iid, e); continue
            k = len(lst); S.crop(im).save(a.out / "data" / sub / f"{k:04d}.png")
            lst.append(dict(k=k, coco_id=iid, split="train2017", caption=caps[iid], orig_size=im.size))
    assert not ({m["coco_id"] for m in out["eval"]} & {m["coco_id"] for m in out["calib"]})
    mp.write_text(json.dumps(out, indent=1)); log("flux data:", len(out["eval"]), len(out["calib"]))


def stage_fluxgen(a):
    zd = a.out / "latents"; zd.mkdir(parents=True, exist_ok=True)
    todo = [m for m in meta_of(a)["eval"] if not (zd / f"{m['k']:04d}.pt").exists()]
    if not todo: log("flux gen: already done"); return
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(M.FLUX_ID, torch_dtype=torch.bfloat16)
    if torch.cuda.get_device_properties(0).total_memory < 40e9: pipe.enable_model_cpu_offload()
    else: pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for j, m in enumerate(todo):
        z = pipe(m["caption"], height=1024, width=1024, num_inference_steps=4, guidance_scale=0.0, max_sequence_length=256,
                 generator=torch.Generator("cpu").manual_seed(FLUX_N_SEED + m["k"]), output_type="latent").images
        z = pipe._unpack_latents(z, 1024, 1024, pipe.vae_scale_factor).float().cpu(); assert torch.isfinite(z).all() and z.shape == (1, 16, 128, 128), z.shape
        torch.save(z, zd / f"{m['k']:04d}.pt")
        if j % 20 == 0: log(f"flux gen {j}/{len(todo)}")


@torch.no_grad()
def stage_fluxdecode(a):
    M.set_family("flux"); meta = meta_of(a)["eval"]
    enc = M.load_vae("orig", a.device); chk = {}
    for name in DECS["flux"]:
        v = enc if name == "orig" else M.load_vae(name, a.device)
        for m in meta:
            k = f"{m['k']:04d}.png"; p1, p2, p3 = (a.out / s / name / k for s in ("png1024/gen", "png/gen", "png/real_enc"))
            for p in (p1, p2, p3): p.parent.mkdir(parents=True, exist_ok=True)
            if not p2.exists():
                x = M.decode(v, name, torch.load(a.out / "latents" / f"{m['k']:04d}.pt").to(a.device)); assert torch.isfinite(x).all() and float(x.std()) > .02
                im = M.to_pil(x); im.save(p1); S.crop(im).save(p2)
            if not p3.exists():
                x = M.to_tensor(Image.open(a.out / "data/real" / k)).to(a.device)
                z = (enc.encode(x).latent_dist.mean - enc.config.shift_factor) * enc.config.scaling_factor
                M.to_pil(M.decode(v, name, z)).save(p3)
        ps = [M.psnr(a.out / "png/real_enc" / name / f"{m['k']:04d}.png", a.out / "data/real" / f"{m['k']:04d}.png") for m in meta[:20]]
        chk[f"roundtrip_psnr_{name}"] = float(np.mean(ps)); log("flux decode", name, chk)
        if np.mean(ps) < (16 if name == "taef1" else 24): sys.exit(f"STOP: {name} round-trip PSNR too low, latent convention wrong: {chk}")
    (a.out / "decode_check.json").write_text(json.dumps(chk))


# ---- scoring
class BFree:   # same steps as the official main_bfree.py; the network itself averages 5 crops for images over 504 px
    def __init__(self, a):
        import yaml
        code = E4.bf_setup(a); sys.path.insert(0, str(code))
        from utils.normalization import get_list_norm
        from networks import get_network, load_weights
        from torchvision.transforms import Compose
        w = code / "weights" / "BFREE_dino2reg4"; c = yaml.safe_load((w / "config.yaml").read_text())
        self.dev = a.device; self.m = load_weights(get_network(c["arch"]), str(w / c["weights_file"])).to(a.device).eval()
        self.tf = Compose(get_list_norm(c["norm_type"])); sys.path.remove(str(code))
        for k in [k for k in sys.modules if k.split(".")[0] in ("networks", "utils")]: del sys.modules[k]   # NPR uses the same names
    @torch.no_grad()
    def __call__(self, im):
        y = self.m(self.tf(im.convert("RGB"))[None].to(self.dev)).cpu(); return float(y[0, 0] if y.shape[1] == 1 else y[0, 1] - y[0, 0])


class Aero:
    def __init__(self, a, vae):
        import lpips
        self.dev, self.vae = a.device, vae; self.lp = lpips.LPIPS(net="vgg", verbose=False).to(a.device).eval()
    @torch.no_grad()
    def __call__(self, im):
        x = M.to_tensor(to8(im)).to(self.dev); r = self.vae.decode(self.vae.encode(x).latent_dist.mean).sample.float().clamp(-1, 1)
        return -float(self.lp(x, r, retPerLayer=True)[1][1].mean().cpu())


class Omni:   # official reward/clean_test.py model and preprocessing, safe weight loading
    def __init__(self, a):
        import argparse as ap
        from huggingface_hub import hf_hub_download
        from torchvision import transforms as T
        sys.path.insert(0, str(a.cache / "OmniAID/reward"))
        from omniaid import OmniAID
        torch.serialization.add_safe_globals([ap.Namespace])
        self.dev = a.device
        self.m = OmniAID(types.SimpleNamespace(CLIP_path="openai/clip-vit-large-patch14-336", num_experts=6, rank_per_expert=1, moe_top_k=2, moe_router_hidden_dim=256, is_hybrid=True))
        sd = torch.load(hf_hub_download("Yunncheng/OmniAID", "ckpt/checkpoint_omniaid_v2.pth"), map_location="cpu", mmap=True, weights_only=True); sd = sd.get("model", sd)
        miss, _ = self.m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}, strict=False); assert not miss, miss[:5]
        self.m.to(a.device).eval()
        self.tf = T.Compose([T.Resize((336, 336)), T.ToTensor(), T.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])])
    @torch.no_grad()
    def __call__(self, im): return float(self.m(self.tf(im.convert("RGB"))[None].to(self.dev)).flatten()[0])


def univfd_probes(a):
    """UnivFD + SD1.5-trained CLIP/DINO probes; refit exactly as in the paper on the stored SD1.5 features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    idx = pd.read_csv(a.sd15 / "feats_index.csv"); tr = idx[(idx.idx < 150) & ((idx.group == "real") | ((idx.group == "gen") & (idx.decoder == "orig")))]
    out = {}
    for name, cls in [("clip", M.ClipFeat), ("dino", M.DinoFeat)]:
        F = np.load(a.sd15 / f"feats_{name}.npy").astype(np.float64)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000)).fit(F[tr.index.values], (tr.group == "gen").astype(int).values)
        out[name] = (cls(a.device), clf)
    wv, b, _ = E4.univfd_head(a)
    def f(im):
        c = out["clip"][0](im).astype(np.float64)[None]; d = out["dino"][0](im).astype(np.float64)[None]
        return dict(univfd=float((c @ wv)[0] + b), probe_clip=float(out["clip"][1].decision_function(c)[0]), probe_dino=float(out["dino"][1].decision_function(d)[0]))
    return f


def npr(a):
    f = M.load_npr(a)
    return f and (lambda im: f(to8(im)))   # NPR needs even sides; COCO photos can be odd


def detectors(a, dets):
    """(name, frames, loader). loader gives a callable image -> float or dict of floats."""
    def vae_of(model):
        if model == "sdxl": return S.load_dec("orig", a.device, False)
        M.set_family("flux"); return M.load_vae("orig", a.device)
    def sd15_vae():
        from diffusers import AutoencoderKL
        return AutoencoderKL.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder="vae").to(a.device).eval()
    L = [("commfor", ["crop", "full"], lambda: V3.CommFor(a)), ("bfree", ["crop", "full"], lambda: BFree(a)), ("npr", ["crop", "full"], lambda: npr(a)),
         ("omniaid", ["crop", "full"], lambda: Omni(a)), ("feats", ["crop"], lambda: univfd_probes(a)),
         ("aero_own", ["crop", "full"], lambda: Aero(a, vae_of(a.model))), ("aero_sd15", ["crop"], lambda: Aero(a, sd15_vae()))]
    return [x for x in L if not dets or x[0] in dets]


def items(a):
    m = meta_of(a); O = a.out
    for k in (x["k"] for x in m["eval"]):
        n = f"{k:04d}.png"
        for d in DECS[a.model]:
            yield "crop", "gen", d, k, O / "png/gen" / d / n
            yield "full", "gen", d, k, O / "png1024/gen" / d / n
            yield "crop", "real_enc", d, k, O / "png/real_enc" / d / n
        yield "crop", "real", "none", k, O / "data/real" / n
        yield "full", "real", "none", k, O / "data/real_full" / n
    for k in (x["k"] for x in m["calib"]):
        yield "crop", "calib", "none", k, O / "data/calib" / f"{k:04d}.png"
        yield "full", "calib", "none", k, O / "data/calib_full" / f"{k:04d}.png"


def stage_score(a):
    (a.out / "scores").mkdir(exist_ok=True)
    for name, frames, mk in detectors(a, a.dets):
        fp = a.out / "scores" / f"{name}.csv"; cols = ["frame", "group", "decoder", "idx", "fmt", "detector", "score"]
        old = pd.read_csv(fp) if fp.exists() else pd.DataFrame(columns=cols)
        have = set(old[cols[:4]].itertuples(index=False, name=None))
        todo = [x for x in items(a) if x[0] in frames and x[:4] not in have]
        miss = [x for x in todo if not x[4].exists()]
        if miss: sys.exit(f"STOP: {len(miss)} images missing, e.g. {miss[0][4]}")
        if not todo: log("score", name, "already done"); continue
        det = mk()
        if det is None: sys.exit(f"STOP: {name} could not be loaded")
        rows = []
        def flush():
            nonlocal old, rows
            old = pd.concat([old, pd.DataFrame(rows, columns=cols)]) if len(old) else pd.DataFrame(rows, columns=cols); rows = []
            tmp = fp.with_suffix(".tmp"); old.to_csv(tmp, index=False); tmp.replace(fp)
        for j, (fr, g, d, i, p) in enumerate(todo):
            im = Image.open(p).convert("RGB")
            for fmt, x in (("png", im), ("q95", J.jpeg(im, 95))):
                y = det(x); y = y if isinstance(y, dict) else {name: y}
                for dn, v in y.items():
                    assert math.isfinite(v), (name, fr, g, d, i); rows.append((fr, g, d, i, fmt, dn, float(v)))
            if j % 500 == 499: flush(); log("score", name, j + 1, "/", len(todo))
        flush(); del det; M.free(a.device); log("score", name, "done", len(old))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--model", choices=["sdxl", "flux"], required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--n", type=int, default=400); ap.add_argument("--calib", type=int, default=1000)
    ap.add_argument("--cache", type=Path, default=Path("cache")); ap.add_argument("--sd15", type=Path, default=Path("runs/n300")); ap.add_argument("--device", default="cuda")
    ap.add_argument("--dets", nargs="*", default=[])
    a = ap.parse_args(); a.fake_models = False; a.run = a.out; a.out.mkdir(parents=True, exist_ok=True)
    globals()[f"stage_{a.stage}"](a)
