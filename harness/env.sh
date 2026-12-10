# Shared settings for the harness scripts. Source this file.
# RUN_ROOT holds images, containers and run folders (about 10 GB per task image). Default: <repo>/.run
export RUN_ROOT="${RUN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.run}"
export ENROOT_CACHE_PATH="$RUN_ROOT/enroot/cache"
export ENROOT_DATA_PATH="$RUN_ROOT/enroot/data"
export ENROOT_RUNTIME_PATH="$RUN_ROOT/enroot/run"
mkdir -p "$ENROOT_CACHE_PATH" "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH" "$RUN_ROOT/images" "$RUN_ROOT/runs"
