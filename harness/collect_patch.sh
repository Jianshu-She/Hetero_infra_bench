#!/usr/bin/env bash
# Takes the agent's change out of its working copy. Only this file goes on to scoring.
# The diff is taken against the first commit (the task's starting code), so work the agent committed is included.
# Changes under tests/ are left out: the repository's own tests play no part in scoring.
# Usage: collect_patch.sh <run_id>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/env.sh"
RUN_ID=$1; RUN="$RUN_ROOT/runs/$RUN_ID"
enroot start --rw --mount "$RUN/workspace:/workspace/repo" "A-$RUN_ID" \
  bash -c 'cd /workspace/repo && git add -A -N . && git diff "$(git rev-list --max-parents=0 HEAD | tail -1)" --binary -- . ":(exclude)tests"' > "$RUN/patch.diff"
echo "patch: $RUN/patch.diff ($(wc -l < "$RUN/patch.diff") lines)"; grep '^diff --git' "$RUN/patch.diff" || echo "(empty patch)"
