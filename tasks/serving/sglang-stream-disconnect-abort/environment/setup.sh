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
BASE_COMMIT=6ec54519545f3255e2678c47464906f241da4ad7

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

# 1. Source code at the base commit.
if [ ! -d sglang/.git ]; then
  git clone --filter=blob:none https://github.com/sgl-project/sglang.git sglang
fi
git -C sglang checkout --quiet "$BASE_COMMIT"

# 2. Python environment.
# The project cannot be installed straight from this checkout without a recent
# Rust compiler (it builds a Rust extension). Instead we install the nearest
# earlier release from PyPI (0.5.23, published ten days before the base commit)
# only to get its dependencies, and put the checked-out Python source first on
# PYTHONPATH (see tests/run_tests.sh), so the code under test is the checkout,
# not the installed release.
# - blake3: a dependency the project added between 0.5.23 and the base commit.
# - starlette / fastapi: pinned, because the behaviour this task is about
#   depends on how the web framework ends a streamed response.
uv venv --python 3.12 venv
uv pip install --python venv/bin/python "sglang==0.5.23" blake3 \
  "starlette==1.10.0" "fastapi==0.168.0" pytest

# 3. Sanity check: the checkout, not the installed release, is what gets imported.
PYTHONPATH="$WORK_DIR/sglang/python" venv/bin/python - <<'PY'
import os, sglang, torch, starlette
here = os.path.realpath(sglang.__file__)
assert "/sglang/python/sglang/" in here, here
print("sglang imported from", here)
print("torch", torch.__version__, "starlette", starlette.__version__)
PY
