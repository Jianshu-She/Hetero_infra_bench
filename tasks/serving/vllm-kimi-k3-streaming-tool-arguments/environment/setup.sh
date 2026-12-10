#!/usr/bin/env bash
# Recreates the starting state for this task: the vLLM repository just before
# the reference change, plus a Python environment able to import it.
#
# Usage:  WORK_DIR=/some/empty/dir bash setup.sh
# Result: $WORK_DIR/vllm  (repository at the base commit; the agent works here)
#         $WORK_DIR/venv  (Python 3.12 virtual environment)
#
# Needs: git, uv (https://docs.astral.sh/uv/), network access to github.com
# and pypi.org. No GPU is needed. About 10 GB of disk for the environment.
set -euo pipefail

WORK_DIR="${WORK_DIR:?set WORK_DIR to an empty working directory}"
BASE_COMMIT=04b920eca4173e64fb7564dd814fbd4096fde961
# Nearest released vLLM wheel before the base commit. It is installed only to
# get vLLM's third-party dependencies and its pre-compiled extension modules;
# the Python source that is actually imported is the checkout.
VLLM_WHEEL_VERSION=0.34.0

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

# 1. Source code at the starting commit.
git clone --filter=blob:none https://github.com/vllm-project/vllm vllm
git -C vllm checkout -q "$BASE_COMMIT"

# 2. Python environment.
uv venv --python 3.12 venv
VIRTUAL_ENV="$WORK_DIR/venv" uv pip install "vllm==$VLLM_WHEEL_VERSION" pytest

# 3. The checkout has no compiled extension modules (building them needs a
#    CUDA toolchain). Link the ones from the installed wheel, and its generated
#    version file, into the checkout. All of these paths are git-ignored, so
#    `git status` stays clean.
SITE_VLLM="$("$WORK_DIR/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/vllm"
(cd "$SITE_VLLM" && find . \( -name '*.so' -o -name '_version.py' \) -print) | while read -r f; do
    mkdir -p "$WORK_DIR/vllm/vllm/$(dirname "$f")"
    ln -sf "$SITE_VLLM/$f" "$WORK_DIR/vllm/vllm/$f"
done

# 4. Smoke test: the checkout (not the installed wheel) must be what is imported.
cd "$WORK_DIR/vllm"
CUDA_VISIBLE_DEVICES= PYTHONPATH="$WORK_DIR/vllm" "$WORK_DIR/venv/bin/python" - <<'PY'
import os, vllm
from vllm.tool_parsers.kimi_k3_tool_parser import KimiK3ToolParser
assert os.path.realpath(vllm.__file__).startswith(os.path.realpath(os.getcwd())), vllm.__file__
print("setup ok:", vllm.__file__)
PY
