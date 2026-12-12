#!/usr/bin/env bash
# Hidden check. Exit code 0 = pass.
#
# Usage: WORK_DIR=/path/used/by/setup.sh bash run_tests.sh
#   WORK_DIR must contain the repository in "vllm/" and the virtual
#   environment in "venv/", as created by environment/setup.sh.
#
# The test file is run from its own directory, not from inside the repository,
# so the repository's own tests/conftest.py (which needs extra packages) is
# not loaded. CPU only: GPUs are hidden from the process and vLLM is told to
# use its CPU platform (VLLM_TARGET_DEVICE=cpu), so the result is the same on
# a machine with GPUs and on one without. No network, no model, no child
# process: the tests run the engine loop in a thread against stand-ins
# (see engine_harness.py).
set -euo pipefail

: "${WORK_DIR:?set WORK_DIR to the directory used by environment/setup.sh}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck disable=SC1091
source "$WORK_DIR/venv/bin/activate"
export VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES="" VLLM_NO_USAGE_STATS=1
# The waiting behaviour of the shared-memory queue depends on these; use the defaults.
unset VLLM_USE_SPINLOOP_EXT VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS

# Make sure the code under test is the checked-out repository.
python - <<EOF2
import os, vllm
repo = os.path.realpath("$WORK_DIR/vllm")
assert os.path.realpath(vllm.__file__).startswith(repo), vllm.__file__
EOF2

cd "$HERE"
# --timeout: an engine loop that never comes back must not hang the check.
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m pytest \
    -c /dev/null --rootdir "$HERE" -p no:cacheprovider \
    --timeout 120 -q test_inputs_during_step.py
