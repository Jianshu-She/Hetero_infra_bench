#!/usr/bin/env bash
# Hidden check. Exit code 0 = pass.
#
# Usage: WORK_DIR=/path/used/by/setup.sh bash run_tests.sh
#   WORK_DIR must contain the repository in "vllm/" and the virtual
#   environment in "venv/", as created by environment/setup.sh.
#
# The test file is run from its own directory, not from inside the repository,
# so the repository's own tests/conftest.py (which needs extra packages) is
# not loaded. CPU only: GPUs are hidden from the process.
set -euo pipefail

: "${WORK_DIR:?set WORK_DIR to the directory used by environment/setup.sh}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck disable=SC1091
source "$WORK_DIR/venv/bin/activate"

# Make sure the code under test is the checked-out repository.
python - <<EOF
import os, vllm
repo = os.path.realpath("$WORK_DIR/vllm")
assert os.path.realpath(vllm.__file__).startswith(repo), vllm.__file__
EOF

cd "$HERE"
# --timeout: a safety limit only; the tests take a few seconds in total.
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" python -m pytest \
    -c /dev/null --rootdir "$HERE" -p no:cacheprovider \
    --timeout 120 -q test_same_step_block_hits.py
