#!/usr/bin/env bash
# Hidden check. Exit status 0 = pass, anything else = fail.
#
# Usage:  WORK_DIR=<the directory given to environment/setup.sh> bash run_tests.sh
# (or set REPO_DIR and VENV_DIR directly).
#
# The test file is run from this directory, not copied into the repository, so
# the repository's own tests/conftest.py is not loaded and whatever the agent
# did to the repository's test files has no effect on the check.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-${WORK_DIR:?set WORK_DIR or REPO_DIR}/vllm}"
VENV_DIR="${VENV_DIR:-${WORK_DIR:?set WORK_DIR or VENV_DIR}/venv}"

cd "$REPO_DIR"
# CUDA_VISIBLE_DEVICES is emptied so that the check never touches a GPU.
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= PYTHONPATH="$REPO_DIR" "$VENV_DIR/bin/python" -m pytest \
    "$HERE/test_kimi_k3_tool_parser.py" \
    --rootdir="$HERE" -p no:cacheprovider -q
