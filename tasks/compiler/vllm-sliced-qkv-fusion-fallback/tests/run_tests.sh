#!/usr/bin/env bash
# Hidden check. Exit code 0 = pass.
#
# Usage:  WORK_DIR=<dir prepared by environment/setup.sh> bash run_tests.sh
#   optional: CUDA_VISIBLE_DEVICES=<one idle GPU>   (default: 0)
#   optional: STRICT=1  also run the pull request's own test file
#             (pr_tests/test_split_coalescing.py). It compares the rewritten
#             graph node by node with the reference solution, so a different
#             but correct solution can fail it. It is NOT part of the score.
set -euo pipefail

: "${WORK_DIR:?set WORK_DIR to the directory prepared by environment/setup.sh}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$WORK_DIR/vllm"
PY="$WORK_DIR/venv/bin/python"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$REPO"

# 12 of the 42 tests need a GPU and would be skipped without one; refuse to
# give a verdict in that case.
"$PY" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' \
    || { echo "run_tests.sh: no CUDA GPU visible, cannot run the check"; exit 2; }

# The test uses the repository's own helper tests/compile/backend.py, so it is
# run from inside the repository's test tree.
DEST="$REPO/tests/compile/passes/test_hidden_sliced_qkv_partition.py"
cp "$HERE/test_sliced_qkv_partition.py" "$DEST"
trap 'rm -f "$DEST" "$REPO/tests/compile/passes/test_hidden_pr_split_coalescing.py"' EXIT

cd "$REPO"
# -rs prints skipped tests; any skip is treated as a failure of the check.
"$PY" -m pytest "$DEST" -q -p no:warnings -p no:cacheprovider -rs | tee "$WORK_DIR/hidden_test.log"
if grep -q "skipped" "$WORK_DIR/hidden_test.log"; then
    echo "run_tests.sh: some tests were skipped, check is not valid"; exit 2
fi

if [ "${STRICT:-0}" = "1" ]; then
    cp "$HERE/pr_tests/test_split_coalescing.py" \
       "$REPO/tests/compile/passes/test_hidden_pr_split_coalescing.py"
    "$PY" -m pytest "$REPO/tests/compile/passes/test_hidden_pr_split_coalescing.py" \
        -q -p no:warnings -p no:cacheprovider
fi
