# Per-image scores of the experiments added in the arXiv version

Same format as the other folders in `scores/`: one row per image, the detector score, and the columns that name the condition. Run reports and analysis scripts are in `code/v1/`.

| Folder | Experiment | Paper |
|---|---|---|
| `a1/` | Official AEROBLADE (jonasricker/aeroblade), SD1.5 main run, LPIPS distance per autoencoder (SD1-1, SD2-base, Kandinsky 2.1); the official score is the minimum over the three | Sec. 4.1, Table 3, supplement A1 |
| `raise/` | Never-JPEG RAW control (RAISE-1k): B-Free, Community-Forensics, NPR, OmniAID on untouched and round-tripped RAW photographs, the generated images and the COCO calibration photographs; `raise_manifest.csv` lists the RAISE file names and SHA-256 of the NEF files | Sec. 6, Fig. 4, supplement RAW tables |
| `sdxl/`, `flux/` | SDXL full frame and FLUX.1-schnell (N=400), crop and full frame, all detectors (`feats.csv`: linear-probe scores) | Sec. 5, Table 4, supplement |
| `pod/` | Run reports, decode checks and the pip freeze of the GPU pod run | supplement |

RAISE photographs are not included; download them from the RAISE project under its terms. `code/v1/raise_bootstrap.py` recomputes the RAW intervals (`code/v1/raise_bootstrap.csv`); `code/v1/check_vae_weights.py` checks that the SD2-base decoder used by the official AEROBLADE equals sd-vae-ft-mse (`code/v1/vae_weight_check.txt`).
