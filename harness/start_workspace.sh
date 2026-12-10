#!/usr/bin/env bash
# Start the agent's working container ("container A") for one run.
# Usage: start_workspace.sh <task_id> <run_id>
# Creates $RUN_ROOT/runs/<run_id>/workspace  = the agent's copy of the starting repository
# and a container named A-<run_id> created from the task image.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/env.sh"
TASK_ID=$1; RUN_ID=$2; RUN="$RUN_ROOT/runs/$RUN_ID"
mkdir -p "$RUN/workspace"
enroot remove -f "A-$RUN_ID" 2>/dev/null || true
enroot create -n "A-$RUN_ID" "$RUN_ROOT/images/$TASK_ID.sqsh"
enroot start --rw --mount "$RUN/workspace:/workspace/repo" "A-$RUN_ID" \
  bash -c 'cp -a /opt/task/repo/. /workspace/repo/ && cd /workspace/repo && git status --short | wc -l && git log --oneline | wc -l'
echo "$TASK_ID" > "$RUN/task_id"; date -u +%FT%TZ > "$RUN/started_at"
echo "workspace ready: $RUN/workspace"
