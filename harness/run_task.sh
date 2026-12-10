#!/usr/bin/env bash
# One task, start to finish: build image (if missing) -> check the image -> run the agent -> score.
# Usage: run_task.sh <task_dir> <run_id> [time_limit_seconds]
# Needs: OPENCODE_BIN_DIR (folder with the `opencode` binary) and a model server matching harness/opencode.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/env.sh"
TASK_DIR=$(realpath "$1"); RUN_ID=$2; LIMIT=${3:-5400}; TASK_ID=$(basename "$TASK_DIR")
[ -f "$RUN_ROOT/images/$TASK_ID.sqsh" ] || bash "$HERE/build_image.sh" "$TASK_DIR"
echo "== check 1: unchanged starting code must score 0"
bash "$HERE/score.sh" "$TASK_DIR" "check-base-$TASK_ID" /dev/null
echo "== check 2: reference patch must score 1"
bash "$HERE/score.sh" "$TASK_DIR" "check-ref-$TASK_ID" "$TASK_DIR/solution/reference.patch"
echo "== agent run"
bash "$HERE/start_workspace.sh" "$TASK_ID" "$RUN_ID"
bash "$HERE/run_opencode.sh" "$TASK_DIR" "$RUN_ID" "$LIMIT"
bash "$HERE/collect_patch.sh" "$RUN_ID"
echo "== score"
bash "$HERE/score.sh" "$TASK_DIR" "$RUN_ID"
