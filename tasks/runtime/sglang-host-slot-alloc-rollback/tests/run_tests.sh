#!/usr/bin/env bash
# Hidden check. Exit code 0 = pass.
#
# Usage:  WORK_DIR=/dir/used/for/setup.sh bash run_tests.sh
#   or:   REPO_DIR=/path/to/sglang VENV_DIR=/path/to/venv bash run_tests.sh
#
# Runs on CPU; takes about 15 seconds, nearly all of it importing the package.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-${WORK_DIR:?set WORK_DIR or REPO_DIR}/sglang}"
VENV_DIR="${VENV_DIR:-${WORK_DIR:?set WORK_DIR or VENV_DIR}/venv}"

# Use the checked-out source, not the installed release.
export PYTHONPATH="$REPO_DIR/python"

# The tests assume the project's default thresholds and normal cache matching.
unset IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD SGLANG_RADIX_FORCE_MISS

# SGLang's helpers read the first character of CUDA_VISIBLE_DEVICES and
# crash if the variable is set but empty. The check itself uses the CPU only.
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  unset CUDA_VISIBLE_DEVICES
fi

# Copy the tests out of reach of any conftest.py in the repository.
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cp "$HERE"/test_host_slot_rollback.py "$TMP"/

cd "$TMP"
# Keep interpreter-shutdown warnings out of the log so its last line is the test summary.
export PYTHONWARNINGS=ignore
"$VENV_DIR/bin/python" -m pytest -q -p no:cacheprovider --disable-warnings -rf test_host_slot_rollback.py
