#!/usr/bin/env bash
# Continues an EXISTING OpenCode session of a run that was cut off by the time limit: same container
# ("A-<run_id>"), same working copy, same OpenCode home (which holds the session database).
# The state at the cut-off is first copied to <run>/before_continue/. Nothing from the first run is
# overwritten: the continuation writes agent_events_continue.jsonl, agent_stderr_continue.log,
# continue_started_at, continue_finished_at, continue_exit_code, continue_session_id, continue_message.txt.
# Usage: continue_opencode.sh <task_dir> <run_id> [timeout_seconds] [message]
# Needs: OPENCODE_BIN_DIR (folder holding the `opencode` binary). AGENT_GPU as in run_opencode.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/env.sh"
TASK_DIR="$1"; RUN_ID="$2"; LIMIT="${3:-7200}"
MSG="${4:-You were interrupted by a time limit. Continue the task from where you stopped and finish it.}"
RUN="$RUN_ROOT/runs/$RUN_ID"; source "$TASK_DIR/environment/image.env"
[ -f "$RUN/agent_events.jsonl" ] || { echo "no earlier run in $RUN"; exit 2; }
[ -e "$RUN/agent_events_continue.jsonl" ] && { echo "already continued once: $RUN/agent_events_continue.jsonl exists"; exit 2; }
# The session to resume is named explicitly (taken from the first run's events), not "the last one".
SESSION=$(grep -o '"sessionID":"[^"]*"' "$RUN/agent_events.jsonl" | tail -1 | cut -d'"' -f4)
[ -n "$SESSION" ] || { echo "no session id found in $RUN/agent_events.jsonl"; exit 2; }
if [ ! -d "$RUN/before_continue" ]; then
  mkdir -p "$RUN/before_continue"
  cp -p "$RUN/patch.diff" "$RUN/agent_events.jsonl" "$RUN/before_continue/"
fi
echo "$SESSION" > "$RUN/continue_session_id"; printf '%s\n' "$MSG" > "$RUN/continue_message.txt"
GPU=(-e CUDA_VISIBLE_DEVICES=); [ "$NEEDS_GPU" = 1 ] && GPU=(-e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e CUDA_VISIBLE_DEVICES="${AGENT_GPU:-1}")
date -u +%FT%TZ > "$RUN/continue_started_at"
set +e
timeout "$LIMIT" enroot start --rw \
  --mount "$RUN/workspace:/workspace/repo" \
  --mount "$RUN/agent_home:/agent_home" \
  --mount "$RUN/instruction.md:/task/instruction.md" \
  --mount "$RUN/continue_message.txt:/task/continue_message.txt" \
  --mount "${OPENCODE_BIN_DIR:?}:/opt/opencode" \
  -e HOME=/agent_home -e OPENCODE_CONFIG=/agent_home/opencode.json -e SESSION="$SESSION" \
  "${GPU[@]}" -e PYTHONPATH="/workspace/repo${PY_SUBDIR:+/$PY_SUBDIR}" -e PYTHONDONTWRITEBYTECODE=1 -e REPO_NAME="$REPO_NAME" \
  "A-$RUN_ID" \
  bash -c 'export PATH=/opt/venv/bin:/opt/opencode:$PATH WORK_DIR=/tmp/w; mkdir -p /tmp/w && ln -sfn /workspace/repo /tmp/w/$REPO_NAME && ln -sfn /opt/venv /tmp/w/venv && echo "export PYTHONPATH=$PYTHONPATH" > /tmp/w/env.sh; cd /workspace/repo && opencode run --standalone --auto --format json --model local/qwen3.8-27b --session "$SESSION" "$(cat /task/continue_message.txt)"' \
  > "$RUN/agent_events_continue.jsonl" 2> "$RUN/agent_stderr_continue.log"
echo $? > "$RUN/continue_exit_code"
set -e
date -u +%FT%TZ > "$RUN/continue_finished_at"
echo "continued session $SESSION; exit code: $(cat "$RUN/continue_exit_code")  new events: $(wc -l < "$RUN/agent_events_continue.jsonl")"
