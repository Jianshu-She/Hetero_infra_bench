#!/usr/bin/env bash
# Recreates the starting state for the task "vllm-multi-lora-cpu-backend".
#
# Result:  $WORK_DIR/vllm   vLLM source at the base commit (the agent works here)
#          $WORK_DIR/venv   Python 3.12 environment
#
# vLLM is not compiled from source. The nearest released wheel (0.6.6.post1,
# 184 commits before the base commit) is installed to get the dependencies and
# the two compiled libraries, and the checked-out Python source is used in
# place of the wheel's Python files by putting it first on PYTHONPATH.
# Dependencies are resolved as of 2025-01-13 so that later, incompatible
# releases (for example of transformers) are not picked up.
#
# Needs: git, uv (https://docs.astral.sh/uv/), network access to GitHub and PyPI.
set -euo pipefail

WORK_DIR="${WORK_DIR:-$PWD/work}"
BASE_COMMIT=f967e51f386404c7ead21d3c59ddc195cf946975

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

git clone --filter=blob:none https://github.com/vllm-project/vllm.git vllm
git -C vllm checkout -q "$BASE_COMMIT"

uv venv --python 3.12 venv
VIRTUAL_ENV="$WORK_DIR/venv" uv pip install \
  --exclude-newer 2025-01-13T00:00:00Z \
  "vllm==0.6.6.post1" pytest pytest-asyncio

# Make the compiled libraries of the wheel visible from the source checkout
# (only the GPU code path needs them; *.so is git-ignored in the repository).
SITE="$("$WORK_DIR/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
ln -sf "$SITE/vllm/_C.abi3.so" "$WORK_DIR/vllm/vllm/_C.abi3.so"
ln -sf "$SITE/vllm/_moe_C.abi3.so" "$WORK_DIR/vllm/vllm/_moe_C.abi3.so"

cat <<MSG
Done.
  source : $WORK_DIR/vllm  (commit $BASE_COMMIT)
  python : $WORK_DIR/venv/bin/python
Run vLLM code from the checkout with:
  cd $WORK_DIR/vllm && PYTHONPATH=\$PWD $WORK_DIR/venv/bin/python ...
MSG
