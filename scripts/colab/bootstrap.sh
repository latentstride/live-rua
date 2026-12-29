#!/usr/bin/env bash
set -euo pipefail

LIVE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${LIVERUA_WORK:-/content/liverua-work}
BACKEND=${LIVERUA_PERCEPTION_BACKEND:-sam3}
case "$BACKEND" in
  sam3|open_vocab_gdino_sam2|fallback|cpu_fallback) ;;
  *) printf 'Unsupported bootstrap perception backend: %s\n' "$BACKEND" >&2; exit 2 ;;
esac
FASTRUA="$W/Fast-RUA"
export W FASTRUA LIVE
export MPLBACKEND=Agg
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
unset HF_TOKEN
mkdir -p "$W"/{envs,models,logs,results,preflight}
test "$(uname -m)" = x86_64
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
df -h "$W"
free -h

apt-get update -qq
apt-get install -y -qq libegl1 libgl1 libglvnd0 libgles2 libglfw3 libgl1-mesa-dri rsync
ldconfig -p | awk '/libEGL[.]so[.]1|libGL[.]so[.]1/'
ls /usr/share/glvnd/egl_vendor.d
if ! command -v uv >/dev/null; then
  python3 -m pip install uv
fi
uv python install 3.11 3.12

git init -q "$FASTRUA"
revision=$(PYTHONPATH="$LIVE/scripts/colab" python3 -c 'import config; print(config.FASTRUA)')
if [ "$(git -C "$FASTRUA" rev-parse --verify HEAD 2>/dev/null || true)" != "$revision" ]; then
  git -C "$FASTRUA" fetch --depth 1 https://github.com/roboterax/Fast-RUA.git "$revision"
  git -C "$FASTRUA" checkout --detach FETCH_HEAD
fi
export PYTHONPATH="$FASTRUA/harness/src"
POLICY="$W/envs/policy/bin/python"
SERVE="$W/envs/vllm/bin/python"
SAM="$W/envs/sam/bin/python"
env_names=(policy vllm)
if [[ "$BACKEND" == sam3 || "$BACKEND" == open_vocab_gdino_sam2 ]]; then
  env_names+=(sam)
fi
for env_name in "${env_names[@]}"; do
  py_version=3.12
  if [ "$env_name" = policy ]; then py_version=3.11; fi
  if [ ! -x "$W/envs/$env_name/bin/python" ]; then
    uv venv "$W/envs/$env_name" --python "$py_version" --seed
  fi
done
"$POLICY" -m pip install -r "$FASTRUA/harness/requirements.txt" -e "$LIVE" huggingface_hub==0.36.2
BASE_PY="$(uv python find --managed-python 3.11)" bash "$FASTRUA/harness/scripts/setup/setup_libero.sh"
source "$FASTRUA/harness/.bench-data/libero-pro/env.sh"
"$LIBERO_BENCH_PY" -m pip install -e "$LIVE" 'httpx==0.28.1' 'Pillow>=10'
"$POLICY" -m liverua.benches.libero.runner --help
"$LIBERO_BENCH_PY" "$LIVE/scripts/colab/preflight.py" "$W/preflight"
"$POLICY" -c 'import cv2, httpx; from rua_harness.runtime.episode import TOOLS; from rua_harness.vision.sam3_client import Sam3Client; import liverua.benches.libero.runner, liverua.tracking, liverua.eval.scorer'
"$LIBERO_BENCH_PY" -c 'import cv2, httpx, mujoco, robosuite, torch; from PIL import Image; from rua_harness.vision.sam3_client import Sam3Client; from rua_harness.vision.rgbd import DepthScene, DepthView; import liverua.benches.libero.server, liverua.tracking, liverua.eval.scorer'

serve_packages=('vllm==0.18.1' 'transformers==4.57.6')
if [[ "$gpu" == *L4* ]]; then
  serve_packages+=('accelerate==1.12.0' 'peft==0.18.1' 'bitsandbytes==0.49.2')
fi
"$SERVE" -m pip install "${serve_packages[@]}" --extra-index-url https://download.pytorch.org/whl/cu129
"$SERVE" -c 'import torch, vllm; from vllm.entrypoints.openai.api_server import run_server; from transformers import AutoModelForImageTextToText, AutoProcessor; from safetensors.torch import load_file; assert vllm.__version__ == "0.18.1"; assert torch.__version__.split("+")[0] == "2.10.0"; assert torch.version.cuda == "12.9"; print(torch.cuda.get_device_capability())'
if [[ "$gpu" == *L4* ]]; then
  "$SERVE" -c 'import accelerate; from peft import PeftModel; from bitsandbytes.nn import Linear4bit; from transformers import AutoModelForImageTextToText'
fi

checked=("policy:$POLICY" "libero:$LIBERO_BENCH_PY" "vllm:$SERVE")
if [[ "$BACKEND" == sam3 || "$BACKEND" == open_vocab_gdino_sam2 ]]; then
  "$SAM" -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
  "$SAM" -c 'import torch, torchvision; assert torch.__version__.split("+")[0] == "2.10.0"; assert torchvision.__version__.split("+")[0] == "0.25.0"; assert torch.version.cuda == "12.8"'
  checked+=("sam:$SAM")
fi
case "$BACKEND" in
  sam3)
    "$SAM" -m pip install setuptools==80.9.0 einops 'opencv-python-headless==4.11.0.86' \
      'pycocotools==2.0.11' 'transformers==4.57.6' \
      'sam3 @ git+https://github.com/facebookresearch/sam3.git@8a0d491a3db545df8ef4a72893a01dbb5de8a33d'
    "$SAM" -c 'from pycocotools import mask; from sam3.model_builder import build_sam3_image_model'
    ;;
  open_vocab_gdino_sam2)
    "$SAM" -m pip install 'transformers==4.57.6' 'numpy==1.26.4' 'Pillow>=10'
    PYTHONPATH="$LIVE/scripts/colab:$PYTHONPATH" "$SAM" -c 'from PIL import Image; from safetensors.torch import load_file; from torchvision.ops import nms; from transformers import AutoProcessor, GroundingDinoForObjectDetection, Sam2Model, Sam2Processor; from open_vocab import Models'
    "$SAM" "$LIVE/scripts/colab/open_vocab.py" --help
    ;;
esac
for item in "${checked[@]}"; do
  runtime_python=${item#*:}
  "$runtime_python" -m pip check
  "$runtime_python" -m pip freeze >"$W/preflight/${item%%:*}-freeze.txt"
done
