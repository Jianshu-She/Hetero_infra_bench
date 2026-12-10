#!/usr/bin/env bash
# Scores a patch in a NEW container ("container B") that the agent never touched.
# The hidden tests are mounted only here.
# Usage: score.sh <task_dir> <run_id> [patch_file]     (patch_file defaults to the run's patch.diff;
#        pass /dev/null to score the unchanged starting code)
# SCORE_GPU (default 1) = index of the GPU used by tasks that need one.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/env.sh"
TASK_DIR=$(realpath "$1"); RUN_ID=$2; RUN="$RUN_ROOT/runs/$RUN_ID"; mkdir -p "$RUN"
PATCH=${3:-$RUN/patch.diff}; TASK_ID=$(basename "$TASK_DIR"); source "$TASK_DIR/environment/image.env"
S="$RUN/score-$(date -u +%H%M%S)"; mkdir -p "$S/repo" "$S/in"; cp "$PATCH" "$S/in/patch.diff"
GPU=(); [ "$NEEDS_GPU" = 1 ] && GPU=(-e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e CUDA_VISIBLE_DEVICES="${SCORE_GPU:-1}")
enroot remove -f "B-$RUN_ID" 2>/dev/null || true
enroot create -n "B-$RUN_ID" "$RUN_ROOT/images/$TASK_ID.sqsh" >/dev/null 2>&1
set +e
enroot start --rw --mount "$S/repo:/workspace/repo" --mount "$S/in:/in" \
  --mount "$TASK_DIR/tests:/hidden_tests" -e REPO_NAME="$REPO_NAME" -e PY_SUBDIR="$PY_SUBDIR" "${GPU[@]}" "B-$RUN_ID" bash -c '
  cp -a /opt/task/repo/. /workspace/repo/ && cd /workspace/repo || exit 90
  if [ -s /in/patch.diff ]; then git apply --whitespace=nowarn /in/patch.diff || { echo "PATCH DOES NOT APPLY"; exit 91; }; fi
  cp -r /hidden_tests /tmp/hidden_tests
  # layout expected by the tasks'"'"' run_tests.sh: $WORK_DIR/<repo name> and $WORK_DIR/venv
  mkdir -p /tmp/w && ln -sfn /workspace/repo /tmp/w/$REPO_NAME && ln -sfn /opt/venv /tmp/w/venv
  export PATH=/opt/venv/bin:$PATH PYTHONPATH="/workspace/repo${PY_SUBDIR:+/$PY_SUBDIR}"
  WORK_DIR=/tmp/w REPO_DIR=/workspace/repo VENV_DIR=/opt/venv PYTHON=/opt/venv/bin/python bash /tmp/hidden_tests/run_tests.sh' > "$S/output.log" 2>&1
CODE=$?
set -e
enroot remove -f "B-$RUN_ID" >/dev/null 2>&1 || true
REWARD=0; [ $CODE -eq 0 ] && REWARD=1
printf '{"task":"%s","run":"%s","exit_code":%d,"reward":%d,"summary":"%s"}\n' "$TASK_ID" "$RUN_ID" $CODE $REWARD \
  "$(grep -v '^\s*$' "$S/output.log" | tail -1 | tr -d '"=' | sed 's/^ *//;s/ *$//' | cut -c1-200)" | tee "$S/result.json"
