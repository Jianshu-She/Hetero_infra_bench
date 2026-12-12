#!/usr/bin/env bash
# Recreates the starting state of the task from scratch.
#
# Usage: WORK_DIR=/some/empty/dir bash setup.sh
# Result:
#   $WORK_DIR/vllm   the repository at the commit just before the change
#   $WORK_DIR/venv   a Python 3.12 virtual environment with the repository
#                    installed in editable mode (so edits to the Python
#                    source take effect immediately)
#
# Needs: git, network access, and `uv` (https://docs.astral.sh/uv/) on PATH.
# No GPU is needed. Nothing is compiled: VLLM_USE_PRECOMPILED=1 makes the
# project's installer fetch its already-built binary parts from the project's
# wheel server instead of building them. About 2-3 minutes with a warm
# package cache; the dependencies (PyTorch etc.) take several GB of disk.
set -euo pipefail

: "${WORK_DIR:?set WORK_DIR to an empty working directory}"
BASE_COMMIT=76ff0cdff2defded8d912d550299c902ff33cdca

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

# 1. Source code at the starting commit.
git clone --filter=blob:none https://github.com/vllm-project/vllm vllm
git -C vllm checkout -q "$BASE_COMMIT"

# 2. Virtual environment.
uv venv --python 3.12 venv
# shellcheck disable=SC1091
source venv/bin/activate

# 3. The project (editable, pre-built binary parts) and the test tools.
cd vllm
VLLM_USE_PRECOMPILED=1 uv pip install -e . pytest pytest-asyncio pytest-timeout tblib

# 4. Show what was installed.
python -c "import vllm, torch; print('vllm', vllm.__version__, 'from', vllm.__file__); print('torch', torch.__version__)"
git -C "$WORK_DIR/vllm" status --short
