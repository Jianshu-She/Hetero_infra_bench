#!/usr/bin/env bash
# Builds the starting-state image of one task from its environment/image.env.
# Usage: build_image.sh <task_dir>
# Result: $RUN_ROOT/images/<task_id>.sqsh containing
#   /opt/venv        Python 3.12 environment with the project's dependencies
#   /opt/task/repo   the project source at the base commit, as a NEW one-commit git repository
#                    (the original history, which contains the fix, is not in the image)
#   /opt/task/meta   REPO_NAME, PY_SUBDIR, NEEDS_GPU for the other harness scripts
# Nothing from tests/ or solution/ goes into the image. Network is used at build time.
# To publish the image as a layered Docker-format image, see pack_image.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/env.sh"
TASK_DIR=$(realpath "$1"); TASK_ID=$(basename "$TASK_DIR"); source "$TASK_DIR/environment/image.env"
BUILD=build-$TASK_ID; mkdir -p "$RUN_ROOT/images"
[ -f "$ENROOT_CACHE_PATH/python312.sqsh" ] || enroot import -o "$ENROOT_CACHE_PATH/python312.sqsh" docker://python:3.12-slim
enroot remove -f "$BUILD" 2>/dev/null || true
enroot create -n "$BUILD" "$ENROOT_CACHE_PATH/python312.sqsh"
enroot start --root --rw -e REPO_NAME="$REPO_NAME" -e REPO_URL="$REPO_URL" -e BASE_COMMIT="$BASE_COMMIT" \
  -e INSTALL_MODE="$INSTALL_MODE" -e PIP_ARGS="$PIP_ARGS" -e PY_SUBDIR="$PY_SUBDIR" -e NEEDS_GPU="$NEEDS_GPU" \
  "$BUILD" bash -euo pipefail -c '
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git ripgrep build-essential >/dev/null
pip install -q uv
uv venv --python 3.12 /opt/venv
export VIRTUAL_ENV=/opt/venv
mkdir -p /opt/task && cd /opt/task
git clone -q --filter=blob:none "$REPO_URL" src
git -C src checkout -q "$BASE_COMMIT"
if [ "$INSTALL_MODE" = editable_precompiled ]; then
  (cd src && VLLM_USE_PRECOMPILED=1 uv pip install -q -e . $PIP_ARGS)
else
  uv pip install -q $PIP_ARGS
fi
mkdir repo && git -C src archive "$BASE_COMMIT" | tar -x -C repo
PKG_SRC="repo/${PY_SUBDIR:+$PY_SUBDIR/}$REPO_NAME"
if [ "$REPO_NAME" = vllm ]; then
  # compiled parts and the generated version file come from the installed build (all git-ignored)
  if [ "$INSTALL_MODE" = editable_precompiled ]; then FROM=/opt/task/src/vllm; else
    FROM=$(/opt/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()[\"purelib\"])")/vllm; fi
  (cd "$FROM" && find . \( -name "*.so" -o -name "_version.py" \) -print) | while read -r f; do
    mkdir -p "$PKG_SRC/$(dirname "$f")"; cp -L "$FROM/$f" "$PKG_SRC/$f"
  done
fi
rm -rf src
cd repo && git init -q && git config user.email task@local && git config user.name task && git config gc.auto 0 \
  && git add -A && git commit -q -m "starting state"
printf "REPO_NAME=%s\nPY_SUBDIR=%s\nNEEDS_GPU=%s\n" "$REPO_NAME" "$PY_SUBDIR" "$NEEDS_GPU" > /opt/task/meta
chmod -R a+rX /opt
cd /tmp && CUDA_VISIBLE_DEVICES= PYTHONPATH="/opt/task/repo${PY_SUBDIR:+/$PY_SUBDIR}" /opt/venv/bin/python -c "
import importlib,os; m=importlib.import_module(os.environ[\"REPO_NAME\"]); assert m.__file__.startswith(\"/opt/task/repo\"), m.__file__; print(\"image ok:\", m.__file__)"
# the installers keep a download cache (several GB) and apt keeps its package lists; neither is needed again
rm -rf /root/.cache /var/lib/apt/lists/* /var/cache/apt/archives/*.deb
'
rm -f "$RUN_ROOT/images/$TASK_ID.sqsh"
enroot export -o "$RUN_ROOT/images/$TASK_ID.sqsh" "$BUILD"
enroot remove -f "$BUILD"
ls -la "$RUN_ROOT/images/$TASK_ID.sqsh"
