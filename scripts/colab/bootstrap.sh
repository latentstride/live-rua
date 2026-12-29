#!/usr/bin/env bash
set -euo pipefail

LIVE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${LIVERUA_WORK:-/content/liverua-work}
FASTRUA="$W/Fast-RUA"
export W FASTRUA LIVE
export MPLBACKEND=Agg
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
unset HF_TOKEN
mkdir -p "$W"/{envs,models,logs,results,preflight}
test "$(uname -m)" = x86_64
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
for env_name in policy vllm sam; do
  py_version=3.12
  if [ "$env_name" = policy ]; then py_version=3.11; fi
  if [ ! -x "$W/envs/$env_name/bin/python" ]; then
    uv venv "$W/envs/$env_name" --python "$py_version" --seed
  fi
done
"$POLICY" -m pip install -r "$FASTRUA/harness/requirements.txt" -e "$LIVE" huggingface_hub==0.36.2
BASE_PY="$(uv python find --managed-python 3.11)" bash "$FASTRUA/harness/scripts/setup/setup_libero.sh"
source "$FASTRUA/harness/.bench-data/libero-pro/env.sh"
"$LIBERO_BENCH_PY" -m pip install -e "$LIVE"
"$POLICY" -m liverua.benches.libero.runner --help
"$LIBERO_BENCH_PY" "$LIVE/scripts/colab/preflight.py" "$W/preflight"

"$SERVE" -m pip install 'vllm==0.18.1' --extra-index-url https://download.pytorch.org/whl/cu129
"$SAM" -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
"$SAM" -m pip install setuptools==80.9.0 einops 'opencv-python-headless==4.11.0.86' \
  'transformers==4.57.6' 'sam3 @ git+https://github.com/facebookresearch/sam3.git@8a0d491a3db545df8ef4a72893a01dbb5de8a33d'
"$SERVE" -c 'import torch, vllm; assert vllm.__version__ == "0.18.1"; assert torch.__version__.split("+")[0] == "2.10.0"; assert torch.version.cuda == "12.9"; print(torch.cuda.get_device_capability())'
"$SAM" -c 'import torch, torchvision; assert torch.__version__.split("+")[0] == "2.10.0"; assert torchvision.__version__.split("+")[0] == "0.25.0"; assert torch.version.cuda == "12.8"; print(torch.cuda.get_device_capability()); from sam3.model_builder import build_sam3_image_model; from transformers import Sam2Model, GroundingDinoForObjectDetection'
for item in "policy:$POLICY" "libero:$LIBERO_BENCH_PY" "vllm:$SERVE" "sam:$SAM"; do
  runtime_python=${item#*:}
  "$runtime_python" -m pip check
  "$runtime_python" -m pip freeze >"$W/preflight/${item%%:*}-freeze.txt"
done
