"""A1: run the official AEROBLADE code (jonasricker/aeroblade) on the saved images, on MPS.

The official compute_distances / compute_reconstructions / LPIPS code runs unmodified. Only these are patched:
  - model loading: the autoencoder alone instead of the whole pipeline (same files, same fp16)
  - device(): mps; torch.compile and cpu offload: no-ops; joblib disk cache off
  - stabilityai/stable-diffusion-2-base is gone from the Hub, so its sd2-community mirror is loaded
"""
import sys, types, shutil, warnings
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "outputs/ext/aeroblade/src"))
warnings.filterwarnings("ignore")
# unused by the LPIPS path; stubbed to avoid the heavy dependencies
for name, attrs in {"pyiqa": [], "aeroblade.inversion": ["create_pipeline"], "aeroblade.complexities": ["complexity_from_config"]}.items():
    m = types.ModuleType(name)
    for x in attrs:
        setattr(m, x, None)
    sys.modules[name] = m
import diffusers
import aeroblade.misc, aeroblade.image as I, aeroblade.distances as D, aeroblade.high_level_funcs as H
import tqdm

DEV = "mps"
I.device = D.device = lambda: DEV
torch.compile = lambda m, *a, **k: m
D._compute_lpips = D._compute_lpips.func
I.safe_mkdir = lambda p: Path(p).mkdir(parents=True, exist_ok=True)

_cache = {}
class Stub:
    def enable_model_cpu_offload(self): pass

class Loader:
    @staticmethod
    def from_pretrained(repo, torch_dtype, use_safetensors, variant):
        if repo not in _cache:
            s = Stub()
            if "kandinsky" in repo:
                s.movq = diffusers.VQModel.from_pretrained(repo, subfolder="movq", torch_dtype=torch_dtype, use_safetensors=True)
            else:
                rid = repo.replace("stabilityai/stable-diffusion-2-base", "sd2-community/stable-diffusion-2-base")
                s.vae = diffusers.AutoencoderKL.from_pretrained(rid, subfolder="vae", torch_dtype=torch_dtype, variant=variant, use_safetensors=True)
            _cache[repo] = s
        return _cache[repo]

I.AutoPipelineForImage2Image = Loader
I.VQModel = diffusers.VQModel
AES = ["CompVis/stable-diffusion-v1-1", "stabilityai/stable-diffusion-2-base", "kandinsky-community/kandinsky-2-1"]


def run(dirs, out, tmp, amount=None):
    """dirs: {label: Path}; one csv per label, so an interrupted run resumes."""
    out.mkdir(parents=True, exist_ok=True)
    for label, d in dirs.items():
        fp = out / f"{label}.csv"
        if fp.exists():
            print("skip", label, flush=True); continue
        shutil.rmtree(tmp, ignore_errors=True)
        with torch.no_grad():
            df = H.compute_distances(dirs=[d], transforms=["clean"], repo_ids=AES, distance_metrics=["lpips_vgg_2"],
                                     amount=amount, reconstruction_root=tmp, seed=1, batch_size=1, num_workers=0)
        df["file"] = [Path(f).name for f in df.file]
        df[["repo_id", "file", "distance"]].to_csv(fp, index=False)
        print("done", label, len(df), flush=True)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    img = ROOT / "outputs/images/runs/n300"
    dirs = {f"gen_{d}": img / "png/gen" / d for d in ["orig", "ftmse", "taesd", "cons"]}
    dirs |= {"calib_none": img / "data/calib", "real_none": img / "data/real"}
    dirs |= {f"real_enc_{d}": img / "png/real_enc" / d for d in ["orig", "ftmse", "taesd", "cons"]}
    if len(sys.argv) > 1:   # smoke test
        dirs = {k: dirs[k] for k in ["gen_orig", "gen_cons"]}
        run(dirs, ROOT / "outputs/a1_smoke", ROOT / "outputs/tmp_aero_smoke", amount=int(sys.argv[1]))
    else:
        run(dirs, ROOT / "outputs/a1", ROOT / "outputs/tmp_aero")
