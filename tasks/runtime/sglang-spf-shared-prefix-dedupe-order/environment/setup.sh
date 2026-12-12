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
BASE_COMMIT=0bf51f9d0b49c0f1e6e4e0e08ff770cc88f7a50b

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

# 1. Source code at the base commit.
if [ ! -d sglang/.git ]; then
  git clone --filter=blob:none https://github.com/sgl-project/sglang.git sglang
fi
git -C sglang checkout --quiet "$BASE_COMMIT"

# 2. Python environment.
# The project is not installed from this checkout (it builds a Rust
# extension). Instead we install the nearest earlier release from PyPI
# (0.5.23, published 2026-10-29, 18 days before the base commit) only to get
# its dependencies, plus `blake3`, which the base commit imports and that
# release did not yet depend on. The checked-out Python source is put first on
# PYTHONPATH (see tests/run_tests.sh), so the code under test is the checkout,
# not the installed release. The installed release is older than the fix, so
# it does not contain the answer.
uv venv --python 3.12 venv
uv pip install --python venv/bin/python "sglang==0.5.23" blake3 pytest

# 3. Sanity check: the checkout, not the installed release, is what gets imported.
PYTHONPATH="$WORK_DIR/sglang/python" venv/bin/python - <<'PY'
import os, sglang, torch
here = os.path.realpath(sglang.__file__)
assert "/sglang/python/sglang/" in here, here
import sglang.srt.managers.schedule_policy
print("sglang imported from", here)
print("torch", torch.__version__)
PY
