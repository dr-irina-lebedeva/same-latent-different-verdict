#!/usr/bin/env bash
# One command on the pod: bash run_all.sh   (rerun it after any interruption; finished work is skipped)
cd "$(dirname "$0")"; mkdir -p runs cache
export HF_HOME="${HF_HOME:-$PWD/hf}" HF_HUB_ENABLE_HF_TRANSFER=0 PYTHONUNBUFFERED=1
if [ "${1:-}" != inner ]; then
  if pgrep -f "run_all.sh inner" >/dev/null; then echo "Already running. Watch: tail -f $PWD/run.log"; exit 0; fi
  if [ -z "${HF_TOKEN:-}" ]; then read -rsp "Paste the Hugging Face READ token (nothing is shown), then Enter: " HF_TOKEN; echo; fi
  export HF_TOKEN
  code=$(curl -s -o /dev/null -w '%{http_code}' -L -r 0-10 -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/black-forest-labs/FLUX.1-schnell/resolve/main/model_index.json)
  if [ "$code" != 200 ] && [ "$code" != 206 ]; then
    echo "FLUX.1-schnell is not reachable with this token (HTTP $code)."
    echo "Open https://huggingface.co/black-forest-labs/FLUX.1-schnell, press Agree, and run this command again."
    read -rp "Or type s to run SDXL only: " x; [ "$x" = s ] || exit 1; export SKIP_FLUX=1
  fi
  nohup bash run_all.sh inner >> run.log 2>&1 &
  echo "Started in the background. You can close the browser tab. Progress: tail -f $PWD/run.log"
  echo "When finished, the log ends with ALL DONE and results_v1_pod.tgz appears here."; exit 0
fi
set -o pipefail
echo "== start $(date -u)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h . | tail -1
[ -f .installed ] || { pip install -q diffusers==0.42.1 transformers==5.22.2 huggingface_hub==2.4.0 accelerate==1.15.0 timm==1.0.31 lpips==0.1.4 \
  safetensors==0.8.0 pandas scikit-learn scipy pyyaml pillow tqdm sentencepiece protobuf scikit-image || exit 1
  python -c "import torch,torchvision,diffusers,transformers;assert torch.cuda.is_available();print(torch.__version__,torchvision.__version__,diffusers.__version__,transformers.__version__)" || exit 1; touch .installed; }
[ -d cache/OmniAID ] || { git clone -q https://github.com/yunncheng/OmniAID cache/OmniAID && git -C cache/OmniAID checkout -q 5217acb525892c33f5a30cdf96d37f08f008a164; } || exit 1
sdxl() { # dir n calib
  for s in data gen decode gate; do python dod_sdxl.py --out "$1" --n "$2" --calib "$3" --stage $s || return 1; done
  python v1_pod.py photos --model sdxl --out "$1" && python v1_pod.py score --model sdxl --out "$1"; }
flux() { for s in fluxdata fluxgen fluxdecode photos score; do python v1_pod.py $s --model flux --out "$1" --n "$2" --calib "$3" || return 1; done; }
finish() {
  python v1_analyze.py runs/sdxl runs/flux > report_v1_pod.txt 2>&1
  pip freeze > pip_freeze_pod.txt
  tar czf results_v1_pod.tgz run.log report_v1_pod.txt pip_freeze_pod.txt PLAN_POD.md $(ls -d runs/*/scores runs/*/*.json runs/*/*.csv runs/*/data/meta.json 2>/dev/null) $(ls runs/{sdxl,flux}/png1024/gen/*/000[0-3].png 2>/dev/null)
  ls -lh results_v1_pod.tgz; }
ok=1
echo "== smoke SDXL $(date -u)"; if sdxl runs/smoke_sdxl 4 8; then echo "== full SDXL $(date -u)"; sdxl runs/sdxl 300 1000 || { ok=0; echo "SDXL FULL FAILED"; }; else ok=0; echo "SDXL SMOKE FAILED"; fi
if [ -z "${SKIP_FLUX:-}" ]; then
  echo "== smoke FLUX $(date -u)"; if flux runs/smoke_flux 4 8; then echo "== full FLUX $(date -u)"; flux runs/flux 400 1000 || { ok=0; echo "FLUX FULL FAILED"; }; else ok=0; echo "FLUX SMOKE FAILED"; fi
fi
finish
[ $ok = 1 ] && echo "ALL DONE $(date -u): download results_v1_pod.tgz, then terminate the pod" || echo "FINISHED WITH ERRORS $(date -u): download results_v1_pod.tgz and send it"
