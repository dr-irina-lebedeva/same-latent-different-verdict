# RunPod results (2 Dec 2026, A6000/A40, run.log ALL DONE 15:43 UTC). Plan: ../pod/PLAN_POD.md

SDXL regenerated with the paper's prompts and seeds: scores of untouched, calibration and round-trip photos identical; generated images within a median 0.06 s.d. of the paper (not bit-identical).
TPR at nominal 1% FPR, actual FPR 0-3% (8/300 at most). Drop = TPR(orig) - TPR(alt), points [95% CI]; negative = detected more often.

SDXL, TAESDXL vs orig (fp16-fix control moves no detector by more than 3.3 points):
| detector | crop png | crop q95 | full png | full q95 |
| AEROBLADE (SDXL AE) | 75 [61,80] | 37 [19,53] | 83 [69,86] | 22 [10,50] |
| NPR | 16 [7,21] | 0 (TPR 0) | 11 [3,17] | 0 (TPR 0) |
| CLIP probe | -12 [-22,-6] | -29 [-34,-21] | - | - |
| UnivFD (TPR orig 0.22, not usable) | -48 | -33 | - | - |
| OmniAID | 0 | -17 [-23,-11] | -2 | 9 [4,16] |
| CF, B-Free | 0 (TPR 1.00) | 0 | 0 | 0 |
Planned reading (lossless full frame): HOLDS (AEROBLADE, NPR).

FLUX.1-schnell, 1024, N=400, TAEF1 vs FLUX VAE:
| detector | crop png | crop q95 | full png | full q95 |
| AEROBLADE (FLUX AE) | 52 [46,60] | 29 [24,34] | 57 [44,66] | 32 [23,38] |
| NPR | 22 [11,31] | TPR 0 | 12 [4,20] | TPR 0 |
| OmniAID | -2 [-4,0] | -13 [-18,-9] | -13 [-19,-8] | -13 [-18,-10] |
| CLIP probe (SD1.5-trained) | -25 [-29,-14] | -12 | - | - |
| B-Free (TPR orig 0.86) | -3 [-6,0] | -4 | -5 [-9,-2] | -7 [-10,-3] |
| CF | 0 | 0 | 0 | -3 |
Planned reading (lossless full frame): HOLDS (AEROBLADE, NPR, OmniAID).

Round trip of COCO photos (crop, lossless, 1%): SDXL orig: B-Free 294/300, CF 265; TAESDXL: 300, 300.
FLUX VAE: B-Free 108/400, CF 114/400, OmniAID 387/400; TAEF1: B-Free 226, CF 277, OmniAID 398. After q95 FLUX VAE: B-Free 77, CF 23, OmniAID 59.
Limits: full-frame photos are at most 640 px against 1024 px generated images; COCO photos are double-compressed after q95; NPR is unreliable without the clean-image protocol (A2).
