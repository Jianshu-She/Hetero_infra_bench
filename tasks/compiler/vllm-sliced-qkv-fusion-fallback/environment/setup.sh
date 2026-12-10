#!/usr/bin/env bash
# Recreates the starting state of the task: vLLM just before the fix, plus a
# Python environment that can run it.
#
# Usage:   WORK_DIR=/some/empty/dir bash setup.sh
# Needs:   git, uv (https://docs.astral.sh/uv/), network access to GitHub and
#          PyPI, Linux x86_64, one NVIDIA GPU with a CUDA 13 capable driver.
# Result:  $WORK_DIR/vllm   the repository at the base commit (the agent works here)
#          $WORK_DIR/venv   the Python environment
# Use it with:
#          export PYTHONPATH=$WORK_DIR/vllm
#          $WORK_DIR/venv/bin/python -m pytest ...
#
# vLLM contains compiled extension modules that take a long time to build.
# The change in this task is Python only, so instead of building we install the
# nearest earlier release wheel (vllm 0.30.0, 711 commits before the base
# commit, same pinned PyTorch 2.13.0), which brings all dependencies, and copy
# its compiled modules (*.so) into the source checkout. The checkout is then
# put first on PYTHONPATH so that its Python files are the ones that run.
set -euo pipefail

: "${WORK_DIR:?set WORK_DIR to an empty working directory}"
BASE_COMMIT=171d1b9ef6fdfb86a45d2c540b52535e4d5a660f
RELEASE=0.30.0
UV="${UV:-uv}"

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

# 1. Source at the base commit.
if [ ! -d vllm/.git ]; then
    git clone --filter=blob:none https://github.com/vllm-project/vllm.git vllm
fi
git -C vllm checkout --quiet "$BASE_COMMIT"

# 2. Python environment with the nearest release and the test tools.
"$UV" venv --python 3.12 venv
VIRTUAL_ENV="$WORK_DIR/venv" "$UV" pip install \
    "vllm==$RELEASE" pytest tblib pytest-asyncio pytest-timeout

# 3. Copy the compiled modules of the release into the checkout
#    (they are ignored by git, so `git status` stays clean).
SITE_VLLM="$("$WORK_DIR/venv/bin/python" - <<'PY'
import importlib.util
print(importlib.util.find_spec("vllm").submodule_search_locations[0])
PY
)"
( cd "$SITE_VLLM" && find . -name '*.so' -print0 ) | while IFS= read -r -d '' so; do
    mkdir -p "$WORK_DIR/vllm/vllm/$(dirname "$so")"
    cp "$SITE_VLLM/$so" "$WORK_DIR/vllm/vllm/$so"
done

# 4. Smoke test: the checkout (not the wheel) must be the vllm that is imported.
PYTHONPATH="$WORK_DIR/vllm" "$WORK_DIR/venv/bin/python" - <<'PY'
import torch, vllm
from vllm.compilation.passes.utility.split_coalescing import SplitCoalescingPass
print("torch", torch.__version__, "| vllm from", vllm.__path__[0],
      "| cuda available:", torch.cuda.is_available())
assert "site-packages" not in vllm.__path__[0]
PY
echo "setup done: export PYTHONPATH=$WORK_DIR/vllm ; use $WORK_DIR/venv/bin/python"
