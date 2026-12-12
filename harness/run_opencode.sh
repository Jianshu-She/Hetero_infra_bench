#!/usr/bin/env bash
# Runs the OpenCode agent INSIDE the task container (container "A-<run_id>"), in the repository,
# with the task statement as its only input. The container shares the host network so that the
# agent can reach the model server on 127.0.0.1. Nothing from tests/ or solution/ is mounted.
# Usage: run_opencode.sh <task_dir> <run_id> [timeout_seconds]
# Optional: MODEL_PORT (default 8327) = port of the model server to use.
# Needs: OPENCODE_BIN_DIR (folder holding the `opencode` binary).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/env.sh"
TASK_DIR="$1"; RUN_ID="$2"; LIMIT="${3:-3600}"
RUN="$RUN_ROOT/runs/$RUN_ID"; mkdir -p "$RUN/agent_home"; source "$TASK_DIR/environment/image.env"
NOTE=""; CPUENV=()
# vLLM cannot pick a device in a container without a GPU unless told to; say so, so the agent does not lose time on it.
if [ "$NEEDS_GPU" != 1 ] && [ "$REPO_NAME" = vllm ]; then CPUENV=(-e VLLM_TARGET_DEVICE=cpu); NOTE=' No GPU is visible in this container; VLLM_TARGET_DEVICE=cpu is already set in the environment so that vLLM runs on CPU (keep it set when you run tests).'; fi
GPU=(-e CUDA_VISIBLE_DEVICES=); [ "$NEEDS_GPU" = 1 ] && GPU=(-e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e CUDA_VISIBLE_DEVICES="${AGENT_GPU:-1}")
{ cat "$TASK_DIR/instruction.md"; printf '\n\n---\nEnvironment:%s ' "$NOTE"; printf 'the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).\n'; } > "$RUN/instruction.md"
sed "s#127.0.0.1:8327#127.0.0.1:${MODEL_PORT:-8327}#" "$HERE/opencode.json" > "$RUN/agent_home/opencode.json"
date -u +%FT%TZ > "$RUN/started_at"
set +e
timeout "$LIMIT" enroot start --rw \
  --mount "$RUN/workspace:/workspace/repo" \
  --mount "$RUN/agent_home:/agent_home" \
  --mount "$RUN/instruction.md:/task/instruction.md" \
  --mount "${OPENCODE_BIN_DIR:?}:/opt/opencode" \
  "${CPUENV[@]}" -e HOME=/agent_home -e OPENCODE_CONFIG=/agent_home/opencode.json \
  "${GPU[@]}" -e PYTHONPATH="/workspace/repo${PY_SUBDIR:+/$PY_SUBDIR}" -e PYTHONDONTWRITEBYTECODE=1 -e REPO_NAME="$REPO_NAME" \
  "A-$RUN_ID" \
  bash -c 'export PATH=/opt/venv/bin:/opt/opencode:$PATH WORK_DIR=/tmp/w; mkdir -p /tmp/w && ln -sfn /workspace/repo /tmp/w/$REPO_NAME && ln -sfn /opt/venv /tmp/w/venv && echo "export PYTHONPATH=$PYTHONPATH" > /tmp/w/env.sh; cd /workspace/repo && opencode run --standalone --auto --format json --model local/qwen3.8-27b "$(cat /task/instruction.md)"' \
  > "$RUN/agent_events.jsonl" 2> "$RUN/agent_stderr.log"
echo $? > "$RUN/agent_exit_code"
set -e
date -u +%FT%TZ > "$RUN/finished_at"
echo "agent exit code: $(cat "$RUN/agent_exit_code")  events: $(wc -l < "$RUN/agent_events.jsonl")"
