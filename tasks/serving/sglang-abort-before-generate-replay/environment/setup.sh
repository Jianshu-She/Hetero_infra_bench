#!/usr/bin/env bash
# Recreates the starting state for this task: the SGLang repository just
# before the source change, plus a Python environment that can import it.
#
# Usage:  WORK_DIR=/some/empty/dir bash setup.sh
# Result: $WORK_DIR/sglang  (repository at the base commit)
#         $WORK_DIR/venv    (Python 3.12 virtual environment)
#
# Needs: git, network access, and `uv` on PATH (https://docs.astral.sh/uv/).
# Disk: about 9 GB (mostly PyTorch and GPU libraries pulled in as
# dependencies; no GPU is needed to run the check). No model weights.
set -euo pipefail

WORK_DIR="${WORK_DIR:?set WORK_DIR to the directory to build in}"
BASE_COMMIT=1348f0c239ea7c03af9e96e4184f3dbbfbf044d5

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

# 1. Source code at the base commit.
if [ ! -d sglang/.git ]; then
  git clone --filter=blob:none https://github.com/sgl-project/sglang.git sglang
fi
git -C sglang checkout --quiet "$BASE_COMMIT"

# 2. Python environment.
# The project is not installed from this checkout (that needs a recent Rust
# compiler for an extension this task does not use). Instead the nearest
# earlier release from PyPI (1.0.0, published five days before the base
# commit) is installed only to get its dependencies, and the checked-out
# Python source is put first on PYTHONPATH (see tests/run_tests.sh), so the
# code under test is the checkout, not the installed release.
uv venv --python 3.12 venv
uv pip install --python venv/bin/python "torch==2.14.1" "sglang==1.0.0" numpy pytest

# 3. Sanity check: the checkout, not the installed release, is what gets imported.
( unset CUDA_VISIBLE_DEVICES; PYTHONPATH="$WORK_DIR/sglang/python" venv/bin/python - <<'PY'
import os, sglang, torch
here = os.path.realpath(sglang.__file__)
assert "/sglang/python/sglang/" in here, here
print("sglang imported from", here)
print("torch", torch.__version__)
PY
)
