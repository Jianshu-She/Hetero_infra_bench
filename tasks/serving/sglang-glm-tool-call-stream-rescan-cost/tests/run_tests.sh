#!/usr/bin/env bash
# Hidden check. Exit code 0 = pass.
#
# Usage:  WORK_DIR=/dir/used/for/setup.sh bash run_tests.sh
#   or:   REPO_DIR=/path/to/sglang VENV_DIR=/path/to/venv bash run_tests.sh
#
# Runs on CPU, no network, no model files. About one minute with a correct
# solution; a few minutes on the starting code (the slow path is what is measured).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-${WORK_DIR:?set WORK_DIR or REPO_DIR}/sglang}"
VENV_DIR="${VENV_DIR:-${WORK_DIR:?set WORK_DIR or VENV_DIR}/venv}"

# Use the checked-out source, not the installed release.
export PYTHONPATH="$REPO_DIR/python"

# SGLang's helpers read the first character of CUDA_VISIBLE_DEVICES and crash
# if the variable is set but empty. The check itself uses the CPU only.
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  unset CUDA_VISIBLE_DEVICES
fi
export PYTHONHASHSEED=0
# Third-party libraries print deprecation warnings at interpreter exit; keep the
# pytest summary as the last line of the log.
export PYTHONWARNINGS="ignore::DeprecationWarning"

# Copy the tests out of reach of any conftest.py in the repository.
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cp "$HERE"/conftest.py "$HERE"/regex_accounting.py "$HERE"/glm_cases.py \
   "$HERE"/expected_streams.json "$HERE"/test_glm_stream_equivalence.py \
   "$HERE"/test_glm_stream_work.py "$TMP"/

cd "$TMP"
"$VENV_DIR/bin/python" -m pytest -q -s -p no:cacheprovider --rootdir "$TMP" \
  test_glm_stream_equivalence.py test_glm_stream_work.py
