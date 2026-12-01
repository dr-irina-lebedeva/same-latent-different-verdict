# Local v1 experiments: summary (30 Nov to 1 Dec 2026)

Commands: `official_aeroblade.py`, `analyze_a1.py`; `raise_prepare.py`, `raise_run.py decode|score`, `analyze_a2.py`; `omniaid_run.py`, `analyze_omniaid.py`, `omniaid_calibration.py`. Stored tables: `*_report.txt`, `omniaid_calibration.txt`.

| Reviewer question | Result | Reading |
|---|---|---|
| Is the AEROBLADE drop only our reimplementation? | Official default (min of 3 AEs), TPR at 1%: 293 / 299 / 42 / 31 of 300 (orig / ft-MSE / TAESD / Cons). Official SD1-only: 299 / 108 / 47 / 33; ours: 299 / 107 / 47 / 34 | No. TAESD and Cons losses hold. ft-MSE does not drop, because SD2's VAE has ft-MSE's weights |
| Is the round-trip effect only lost JPEG history? | RAW, RAISE-calibrated 1%, SD1.5 VAE, native: B-Free 85% (q95 81%), CF 94% (87%). Short side 448: 98.7 to 99.7% | Fixed rule: holds in part at native scale. Not a JPEG artefact, but scale dependent |
| Does it hold for every decoder? | Consistency Decoder round trip, native: B-Free 43% (40%), CF 52% (21%); short side 448: 83% (66%), 70% (39%) | Much weaker. Generated Consistency images are still caught at 96% or more |
| Is NPR's decoder effect real? | With RAISE thresholds NPR catches few generated images, and none after q95 | Not reliable on RAW; keep it conditional |
| Do COCO thresholds transfer? | CF flags up to 40% of untouched RAW photos at the COCO 1% threshold | No |
| Does a modern detector hold? | OmniAID lossless: 300/300/300/299 of 300. After q95, COCO thresholds: 278/161/203/115; RAISE thresholds: drops of 5-6 / 1 / 9-11 points (ft-MSE / TAESD / Cons) | Post hoc. Direction holds for ft-MSE and Cons, size depends on calibration. TAESD was in its training data, Cons is not listed |

Limits: 1 development pipeline; one camera-raw dataset; generated images and RAISE photos differ in content; near-duplicate RAISE scenes may link calibration and evaluation; SD2-base comes from a mirror; OmniAID uses one JPEG quality.
Left for RunPod: FLUX.1 extension, SDXL full frame.
