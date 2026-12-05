"""Weight check behind the official AEROBLADE result (Sec. 4.1, supplement A1).

Loads the autoencoders exactly as code/v1/official_aeroblade.py loaded them for A1
(diffusers AutoencoderKL, fp16 variant, the local Hugging Face cache that A1 used,
no download) and compares them tensor by tensor with the decoders of the main run:
parameter names, shapes and values, with the largest absolute difference.

Usage: python code/v1/check_vae_weights.py [out.txt]   (default: code/v1/vae_weight_check.txt)
"""
import hashlib, sys
from pathlib import Path
import torch, diffusers, huggingface_hub

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("vae_weight_check.txt")
LINES = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LINES.append(s)

def load(repo, sub, variant):
    """Cached files only; falls back to the other precision if that is the one in the cache.
    All values are rounded to fp16 (the precision A1 used) before comparison."""
    for var in dict.fromkeys([variant, None, "fp16"]):
        fn = "diffusion_pytorch_model" + (f".{var}" if var else "") + ".safetensors"
        try:
            p = Path(huggingface_hub.hf_hub_download(repo, f"{sub}/{fn}" if sub else fn, local_files_only=True))
            m = diffusers.AutoencoderKL.from_pretrained(repo, subfolder=sub or None, torch_dtype=torch.float16, variant=var,
                                                        use_safetensors=True, local_files_only=True)
            break
        except Exception as e:
            err = e
    else:
        raise err
    rev = p.parent.parent.name if sub else p.parent.name
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    say(f"{repo:45s} {sub or '.':4s} {fn:42s} snapshot {rev[:8]} sha256 {sha[:16]}")
    return {k: v.detach().half().float().cpu() for k, v in m.state_dict().items()}

def compare(a_name, A, b_name, B, part):
    pre = {"decoder": ("decoder.", "post_quant_conv."), "encoder": ("encoder.", "quant_conv.")}[part]
    ka = sorted(k for k in A if k.startswith(pre)); kb = sorted(k for k in B if k.startswith(pre))
    names = ka == kb
    shapes = names and all(A[k].shape == B[k].shape for k in ka)
    if not shapes:
        say(f"{a_name} vs {b_name} {part}: names equal {names}, shapes equal {shapes}"); return False
    eq = sum(torch.equal(A[k], B[k]) for k in ka)
    mx = max((A[k] - B[k]).abs().max().item() for k in ka)
    n = sum(A[k].numel() for k in ka)
    say(f"{a_name} vs {b_name} {part}: {len(ka)} tensors ({n:,} values), names and shapes equal, "
        f"{eq}/{len(ka)} tensors bit-identical at fp16, max |diff| = {mx:.3g}")
    return eq == len(ka)

say(f"torch {torch.__version__}, diffusers {diffusers.__version__}, huggingface_hub {huggingface_hub.__version__}")
say("Files as used (A1 loads fp16 variants; ft-MSE has a single fp32 file, cast to fp16 as in the main run):")
W = {
    "SD2-base (A1, sd2-community mirror)": load("sd2-community/stable-diffusion-2-base", "vae", "fp16"),
    "SD1-1 (A1)": load("CompVis/stable-diffusion-v1-1", "vae", "fp16"),
    "sd-vae-ft-mse": load("stabilityai/sd-vae-ft-mse", "", None),
    "SD1.5 (main run, original decoder)": load("stable-diffusion-v1-5/stable-diffusion-v1-5", "vae", None),
}
say("")
r1 = compare("SD2-base", W["SD2-base (A1, sd2-community mirror)"], "sd-vae-ft-mse", W["sd-vae-ft-mse"], "decoder")
compare("SD2-base", W["SD2-base (A1, sd2-community mirror)"], "sd-vae-ft-mse", W["sd-vae-ft-mse"], "encoder")
r2 = compare("SD1-1", W["SD1-1 (A1)"], "SD1.5", W["SD1.5 (main run, original decoder)"], "decoder")
compare("SD1-1", W["SD1-1 (A1)"], "SD1.5", W["SD1.5 (main run, original decoder)"], "encoder")
compare("SD2-base", W["SD2-base (A1, sd2-community mirror)"], "SD1.5", W["SD1.5 (main run, original decoder)"], "decoder")
compare("SD1.5", W["SD1.5 (main run, original decoder)"], "sd-vae-ft-mse", W["sd-vae-ft-mse"], "encoder")
say("")
say("RESULT: SD2-base decoder == sd-vae-ft-mse decoder:", r1, "| SD1-1 decoder == SD1.5 decoder:", r2)
OUT.write_text("\n".join(LINES) + "\n"); print("wrote", OUT)
