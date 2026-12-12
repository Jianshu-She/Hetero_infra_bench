#!/usr/bin/env bash
# Hidden check. Exit code 0 = pass.
#
# Usage: WORK_DIR=/path/used/by/setup.sh bash run_tests.sh
#   WORK_DIR must contain the repository in "vllm/" and the virtual
#   environment in "venv/", as created by environment/setup.sh.
#
# The test file is run from its own directory, not from inside the repository,
# so the repository's own tests/ folder is not used at all. CPU only: GPUs are
# hidden from the process and vLLM is told to use its CPU platform
# (VLLM_TARGET_DEVICE=cpu). No network: the Hugging Face libraries are put in
# offline mode and pointed at an empty cache; the tests build their tokenizer,
# grammar and requests themselves (see so_helpers.py).
# Nothing is timed. The check counts how many elements of a request's token
# history are read (see test_reasoning_scan_cost.py).
set -euo pipefail

: "${WORK_DIR:?set WORK_DIR to the directory used by environment/setup.sh}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck disable=SC1091
source "$WORK_DIR/venv/bin/activate"
export VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES="" VLLM_NO_USAGE_STATS=1

cd "$HERE"
# Make sure the code under test is the checked-out repository.
python - <<PYEOF
import os, vllm
repo = os.path.realpath("$WORK_DIR/vllm")
assert os.path.realpath(vllm.__file__).startswith(repo), vllm.__file__
PYEOF

EMPTY_HUB="$(mktemp -d)"
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$EMPTY_HUB" \
PYTHONHASHSEED=0 python -m pytest \
    -c /dev/null --rootdir "$HERE" -p no:cacheprovider \
    --timeout 300 -q test_reasoning_scan_cost.py
