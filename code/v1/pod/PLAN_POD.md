# RunPod stage for v1: SDXL full frame and FLUX.1-schnell. Fixed on 1 Dec 2026, before any of these images was scored.

SDXL: same 300 latents as the paper (same prompts, seeds, settings). FLUX.1-schnell: 400 latents, 1024 x 1024, 4 steps, guidance 0, seed 7000+k,
first caption of COCO train2017 photos never used for SDXL calibration; decoders FLUX VAE (orig) and TAEF1 on the same latent.
Two framings of every generated image: crop (448 centre crop, no resizing) and full (whole 1024 frame through each detector's own input step).
Photographs: crop = 448 centre crop, full = whole COCO photo (at most 640 px; COCO has no 1024 px photos, so full framing compares unequal sizes).
UnivFD and the probes read a 224 centre crop, so both framings give them identical pixels: scored once (crop).
AEROBLADE and NPR need sizes divisible by 8 / 2: whole photos are centre-cropped by at most 7 px for them.
Formats: lossless, and one JPEG q95 for every image including calibration (COCO photos are then double-compressed: stated as a limit).
Detectors: AEROBLADE with the generator's own AE (SDXL VAE / FLUX VAE) and, crop only, the SD1.5 AE; NPR, UnivFD, CLIP and DINO probes (trained on SD1.5),
Community-Forensics, B-Free, OmniAID v2. Thresholds: 99th and 95th percentile of 1,000 COCO train2017 photos of the same framing and format, disjoint from all sources.
Reading, per model, framing and format, at 1% FPR: usable = original-decoder TPR >= 0.5; an effect = |paired TPR drop| >= 10 points with a 95% interval excluding 0.
A statement "the effect holds on full frames" needs at least two usable detectors with an effect in the lossless full framing. Every detector is reported, weak ones included.
