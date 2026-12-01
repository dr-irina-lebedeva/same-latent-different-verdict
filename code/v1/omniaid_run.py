"""OmniAID v2 (CLIP ViT-L/14-336, recommended release) on the saved SD1.5 images and the RAISE set.
Model and preprocessing from the official reward/clean_test.py (resize to 336 x 336, CLIP norm).
Its artifact expert was trained on SD1.x-FLUX VAE, TAESD and TAESDXL reconstructions (arXiv 2511.08423), so TAESD
is a seen decoder for it and the Consistency Decoder is the unseen one."""
import sys, types
import pandas as pd, torch
from pathlib import Path
from PIL import Image
from huggingface_hub import hf_hub_download
import raise_run as RR
sys.path.insert(0, str(RR.ROOT / "outputs/ext/OmniAID/reward"))
from omniaid import OmniAID
from torchvision import transforms as T

cfg = types.SimpleNamespace(CLIP_path="openai/clip-vit-large-patch14-336", num_experts=6, rank_per_expert=1,
                            moe_top_k=2, moe_router_hidden_dim=256, is_hybrid=True)   # official "clip" config
tf = T.Compose([T.Resize((336, 336)), T.ToTensor(), T.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])])

def load():
    import argparse; torch.serialization.add_safe_globals([argparse.Namespace])   # plain settings object in the checkpoint; the safe loader stays on
    m = OmniAID(cfg); sd = torch.load(hf_hub_download("Yunncheng/OmniAID", "ckpt/checkpoint_omniaid_v2.pth"), map_location="cpu", mmap=True, weights_only=True)
    sd = sd.get("model", sd); sd = {k.removeprefix("module."): v for k, v in sd.items()}
    miss, unexp = m.load_state_dict(sd, strict=False)
    print("missing", len(miss), miss[:5], "unexpected", len(unexp), unexp[:5], flush=True)
    assert not miss, "weights do not match"
    return m.to(RR.DEV).eval()

def items():
    yield from RR.items()
    for i in range(300): yield "coco", "real", "none", i, RR.IMG / "data/real" / f"{i:04d}.png"
    for d in RR.DECS:
        for i in range(300): yield "coco", "real_enc", d, i, RR.IMG / "png/real_enc" / d / f"{i:04d}.png"

if __name__ == "__main__":
    m = load(); rows = []; smoke = len(sys.argv) > 1
    if not smoke:
        with torch.no_grad():
            RR.score_with("omniaid", lambda im: float(m(tf(im)[None].to(RR.DEV)).flatten()[0]), items())
        print("OMNI_DONE"); sys.exit()
    its = [x for x in items() if x[4].exists()]
    if smoke: its = [x for x in its if x[3] < 4 and x[0] in ("gen", "coco")]
    with torch.no_grad():
        for k, (st, g, d, i, p) in enumerate(its):
            im = Image.open(p).convert("RGB")
            for fmt, x in [("png", im)] + ([] if smoke else [("q95", RR.J.jpeg(im, 95))]):
                y = m(tf(x)[None].to(RR.DEV)); rows.append((st, g, d, i, fmt, float(y.flatten()[0])))
            if k % 500 == 0: print(k, len(its), tuple(y.shape), flush=True)
    df = pd.DataFrame(rows, columns=["set", "group", "decoder", "idx", "fmt", "score"])
    if smoke: print(df.groupby(["set", "group", "decoder"]).score.mean())
    else: df.to_csv(RR.OUT / "scores_omniaid.csv", index=False); print("OMNI_DONE")
