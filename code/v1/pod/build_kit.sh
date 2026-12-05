#!/usr/bin/env bash
# assembles the upload folder: bash build_kit.sh <dest>
set -e; R=$(cd "$(dirname "$0")/../../.." && pwd); D=$1; rm -rf "$D"; mkdir -p "$D/runs/n300/png/gen/orig"
cp "$R"/code/v1/pod/{run_all.sh,v1_pod.py,v1_analyze.py,PLAN_POD.md} "$D"; cp "$R"/code/scripts/{dod_mac_pilot,dod_v3,dod_v4,dod_e4,dod_jpeg,dod_extras,dod_bandswap,dod_sdxl}.py "$D"; cp -R "$R/code/scripts/frozen" "$D/"
cp "$R/scores/sdxl_n300/sources_and_calibration_manifest.json" "$D/frozen/sdxl_manifest.json"
cp "$R"/scores/sd15_main_n300_e4/feats_{clip.npy,dino.npy,index.csv} "$D/runs/n300/"
for i in $(seq 0 19); do cp "$R/outputs/images/runs/n300/png/gen/orig/$(printf %04d $i).png" "$D/runs/n300/png/gen/orig/"; done
du -sh "$D"
