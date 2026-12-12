#!/usr/bin/env bash
# Hidden check. Exit code 0 = pass.
#
# Usage: WORK_DIR=/path/used/by/setup.sh bash run_tests.sh
#   WORK_DIR must contain the repository in "vllm/" and the virtual
#   environment in "venv/", as created by environment/setup.sh.
#
# The test files are run from their own directory, not from inside the
# repository, so the repository's own tests/conftest.py (which needs extra
# packages and downloads a tokenizer) is not loaded. CPU only: GPUs are hidden
# from the process. No network, no model files and no engine process are used.
set -euo pipefail

: "${WORK_DIR:?set WORK_DIR to the directory used by environment/setup.sh}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck disable=SC1091
source "$WORK_DIR/venv/bin/activate"

# Make sure the code under test is the checked-out repository.
python - <<EOF2
import os, vllm
repo = os.path.realpath("$WORK_DIR/vllm")
assert os.path.realpath(vllm.__file__).startswith(repo), vllm.__file__
EOF2

cd "$HERE"
# --timeout: a safety net only. The tests bound their own waiting (5 s per
# wait), so on the unfixed code they fail with a message instead of hanging.
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python -m pytest \
    -c /dev/null --rootdir "$HERE" -p no:cacheprovider \
    -o asyncio_mode=strict -o asyncio_default_fixture_loop_scope=function \
    --timeout 120 -q \
    test_streaming_session_end.py test_lb_client_session_abort.py
