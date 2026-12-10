#!/usr/bin/env bash
# Hidden check for the task. Exit code 0 = pass.
#
# Needs:  REPO_DIR  the sglang checkout to judge (default: $WORK_DIR/sglang)
#         PYTHON    the interpreter of the environment made by environment/setup.sh
#                   (default: $WORK_DIR/venv/bin/python)
#         CUDA_VISIBLE_DEVICES  one idle GPU (default: 0)
# Part 1: correctness tests (bit-for-bit against the frozen starting code).
# Part 2: timing against the frozen starting code in the same process.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$PWD}"
REPO_DIR="${REPO_DIR:-$WORK_DIR/sglang}"
PYTHON="${PYTHON:-$WORK_DIR/venv/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# The checked-out source comes first, so it shadows the installed sglang wheel.
export PYTHONPATH="$REPO_DIR/python:$HERE"
export PYTHONDONTWRITEBYTECODE=1

# Thresholds: see VALIDATION.md for how they were chosen (NVIDIA H200).
SPEEDUP_THRESHOLD="${SPEEDUP_THRESHOLD:-2.4}"
SHAPE_THRESHOLD="${SHAPE_THRESHOLD:-2.1}"

"$PYTHON" - <<'PY' || { echo "FAIL: sglang is not imported from REPO_DIR or no GPU"; exit 1; }
import os, sys, torch, sglang
repo = os.path.realpath(os.environ["PYTHONPATH"].split(":")[0])
assert os.path.realpath(sglang.__file__).startswith(repo), sglang.__file__
assert torch.cuda.is_available()
PY

echo "=== Part 1: correctness ==="
"$PYTHON" -m pytest -q -p no:cacheprovider "$HERE/test_correctness.py"
correct=$?

echo "=== Part 2: timing ==="
"$PYTHON" "$HERE/bench_timing.py" --reps 7 \
    --threshold "$SPEEDUP_THRESHOLD" --shape-threshold "$SHAPE_THRESHOLD"
fast=$?

echo "correctness exit=$correct timing exit=$fast"
if [ "$correct" -eq 0 ] && [ "$fast" -eq 0 ]; then echo "RESULT: PASS"; exit 0; fi
echo "RESULT: FAIL"; exit 1
