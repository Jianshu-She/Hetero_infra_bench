#!/usr/bin/env bash
# Hidden check. Exit code 0 = pass.
#
# Usage:  WORK_DIR=/dir/used/for/setup.sh bash run_tests.sh
#   or:   REPO_DIR=/path/to/sglang VENV_DIR=/path/to/venv bash run_tests.sh
#
# Runs on CPU, no network, no model files; takes about one to two minutes.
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
# Nothing here needs the network; make sure no library tries.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Copy the tests out of reach of any conftest.py in the repository.
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cp "$HERE"/test_stream_tool_calls.py "$HERE"/stream_harness.py "$HERE"/tool_call_samples.py "$TMP"/

cd "$TMP"
# The time limit only guards against a solution that never stops sending;
# a normal run needs a small fraction of it.
timeout -k 10 1500 "$VENV_DIR/bin/python" -m pytest -q -p no:cacheprovider \
  --tb=no -o console_output_style=classic test_stream_tool_calls.py 2>&1 | tail -n 400
exit "${PIPESTATUS[0]}"
