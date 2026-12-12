#!/usr/bin/env bash
# Hidden check. Exit code 0 = pass.
#
# Usage:  WORK_DIR=/dir/used/for/setup.sh bash run_tests.sh
#   or:   REPO_DIR=/path/to/sglang VENV_DIR=/path/to/venv bash run_tests.sh
#
# Runs on CPU, no network, no model files. About 35 seconds with a correct
# solution; about 90 seconds on the starting code (each missing message is
# waited for).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-${WORK_DIR:?set WORK_DIR or REPO_DIR}/sglang}"
VENV_DIR="${VENV_DIR:-${WORK_DIR:?set WORK_DIR or VENV_DIR}/venv}"

# Use the checked-out source, not the installed release.
export PYTHONPATH="$REPO_DIR/python"

# SGLang's test helpers read the first character of CUDA_VISIBLE_DEVICES and
# crash if the variable is set but empty. The check itself uses the CPU only.
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  unset CUDA_VISIBLE_DEVICES
fi

# Copy the tests out of reach of any conftest.py in the repository.
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cp "$HERE"/early_abort_helpers.py "$HERE"/test_router_early_abort.py \
   "$HERE"/test_single_worker_early_abort.py "$TMP"/

cd "$TMP"
"$VENV_DIR/bin/python" -m pytest -q -p no:cacheprovider \
  test_router_early_abort.py test_single_worker_early_abort.py
