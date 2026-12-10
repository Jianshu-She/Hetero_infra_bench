#!/usr/bin/env bash
# Recreates the starting state of the task in $WORK_DIR (default: ./work).
# Needs: git, network access, `uv` on PATH, an NVIDIA GPU with a CUDA 13 capable driver.
# Result: $WORK_DIR/sglang  = the repository at the base commit (the agent works here)
#         $WORK_DIR/venv    = Python 3.12 environment
set -euo pipefail
WORK_DIR="${WORK_DIR:-$PWD/work}"
BASE_COMMIT=042775c7133e5f0cca76c020e56ae6f10ffbf5bc
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

# 1. Source at the base commit. (--filter=blob:none keeps the download small.)
if [ ! -d sglang/.git ]; then
    git clone --filter=blob:none --no-checkout https://github.com/sgl-project/sglang sglang
fi
git -C sglang checkout -q "$BASE_COMMIT"

# 2. Python environment. The nearest released sglang wheel (1.0.0) is installed
#    only to pull in the project's dependencies (torch 2.14.1 + CUDA 13.0,
#    triton 3.8.0, numpy, ...). The task's code is pure Python (PyTorch and
#    Triton, compiled at run time), so nothing in the project is built from source.
uv venv --python 3.12 venv
uv pip install --python venv/bin/python "torch==2.14.1" "sglang==1.0.0" numpy pytest

# 3. Use the checked-out source, not the installed wheel: put it first on PYTHONPATH.
cat > env.sh <<EOF
export PYTHONPATH="$WORK_DIR/sglang/python"
export CUDA_VISIBLE_DEVICES="\${CUDA_VISIBLE_DEVICES:-0}"
EOF
# shellcheck disable=SC1091
source env.sh
venv/bin/python - <<'PY'
import torch, triton, sglang
from sglang.srt.sampling.logit_bias import LogitBiasStore, LogitBiasRows
print("torch", torch.__version__, "triton", triton.__version__, "GPU", torch.cuda.get_device_name(0))
print("sglang imported from", sglang.__file__)
PY
echo "Ready. Run: source $WORK_DIR/env.sh"
