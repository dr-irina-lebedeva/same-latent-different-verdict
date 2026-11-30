# A2: never-JPEG photographs (RAISE-1k). Fixed on 30 Nov 2026, before any RAISE score was computed.

Photos: all RAISE-1k NEF files, order shuffled with seed 0. First 300 usable = evaluation, the rest = calibration.
Development (one fixed pipeline, rawpy/LibRaw): AHD demosaic, camera white balance, sRGB, no auto-brightening, 8 bit. No JPEG anywhere.
Two framings of every photo, 448 x 448, PNG:
  native  centre crop of the full-resolution frame (no resampling at all)  -> primary
  ds448   short side reduced to 448 px (PIL Lanczos), then centre crop (COCO-like scale) -> secondary
Round trip of each evaluation photo: SD1.5 encoder (mean latent), then each of the four decoders (orig, ftmse, taesd, cons).
Generated images: the 1,200 stored images of the main run.
Conditions: (i) lossless, (ii) one identical JPEG encode, q95 (PIL), for every image, calibration included.
Detectors: B-Free (official code), Community-Forensics (official transform); same inputs and weights as the paper. NPR if time allows.
Thresholds: 99th and 95th percentile of the RAISE calibration scores, separately per framing and condition. The frozen COCO thresholds are reported next to them.

Reading rule, fixed in advance (1% threshold, native, SD1.5 orig round trip, RAISE calibrated):
  flag rate >= 0.90 in both (i) and (ii): the round-trip effect holds without JPEG history
  0.50 to 0.90: holds in part
  < 0.50: the COCO result depended on processing history
Untouched RAISE evaluation photos must be flagged at <= 5% for the cell to be read. Both detectors, both outcomes are reported.
Secondary: AUROC of generated (decoder d) vs. round-tripped RAISE photos (decoder d).
