#!/usr/bin/env bash
# Hidden check. Exit code 0 = pass.
#
# Usage: WORK_DIR=/path/used/by/setup.sh bash run_tests.sh
#   WORK_DIR must contain the repository in "vllm/" and the virtual
#   environment in "venv/", as created by environment/setup.sh.
#
# The test files are run from their own directory, not from inside the
# repository, so the repository's own tests/conftest.py (which needs extra
# packages) is not loaded. CPU only: GPUs are hidden from the process.
# No network is needed: the Hugging Face libraries are told to stay offline,
# and the tests use stand-ins for the tokenizer and the model.
# VLLM_TARGET_DEVICE=cpu: without it vLLM cannot build its command-line parser
# on a machine that has no GPU libraries.
set -euo pipefail

: "${WORK_DIR:?set WORK_DIR to the directory used by environment/setup.sh}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck disable=SC1091
source "$WORK_DIR/venv/bin/activate"

# Make sure the code under test is the checked-out repository.
python - <<PYEOF
import os, vllm
repo = os.path.realpath("$WORK_DIR/vllm")
assert os.path.realpath(vllm.__file__).startswith(repo), vllm.__file__
PYEOF

cd "$HERE"
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
VLLM_NO_USAGE_STATS=1 VLLM_TARGET_DEVICE=cpu python -m pytest \
    -c /dev/null --rootdir "$HERE" -p no:cacheprovider -o asyncio_mode=auto \
    --timeout 60 -q \
    test_admission_engine.py test_admission_http.py test_admission_config.py
