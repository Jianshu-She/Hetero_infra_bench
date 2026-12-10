#!/usr/bin/env bash
# Turns one task image (the .sqsh made by build_image.sh) into a layered Docker-format image and
# pushes it to a registry. Three layers, lowest first:
#   system  the operating system, Python, git, ripgrep, compiler   the SAME file for every task
#   env     /opt/venv (the Python packages)                        shared by tasks with the same package list
#   task    /opt/task (the repository at the base commit)          one per task, small
# Usage: pack_image.sh <task_dir> <registry_prefix>
#   e.g. pack_image.sh tasks/precision/sglang-nvfp4-packed-token-embedding ghcr.io/jianshu-she/hetero-infra-bench
#   Result: <registry_prefix>/<task_id>:v1   (IMAGE_TAG changes the tag)
# Needs: enroot, pigz, crane (https://github.com/google/go-containerregistry; CRANE=/path/to/crane if not on PATH).
# Layer files are kept in $RUN_ROOT/layers (or $LAYER_DIR) and reused by later calls:
#   system.tar.gz       made by the first call, then reused unchanged. The first task you pack must
#                       therefore come from an image that has the full tool set (gcc, ripgrep, git).
#   env-<key>.tar.gz    <key> is a hash of the task's package list, so equal lists give one shared layer
#   task-<task_id>.tar.gz
# Left out of every layer: the package installer's cache (/root/.cache), apt's package lists, /tmp.
# Compiled files (*.so) in the repository that are exact copies of files in /opt/venv are replaced by
# links to them, so that they are not stored twice. They are git-ignored, so the repository stays clean.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/env.sh"
TASK_DIR=$(realpath "$1"); PREFIX=${2%/}; TASK_ID=$(basename "$TASK_DIR"); source "$TASK_DIR/environment/image.env"
IMG="$PREFIX/$TASK_ID:${IMAGE_TAG:-v1}"; CRANE=${CRANE:-crane}
LAYERS="${LAYER_DIR:-$RUN_ROOT/layers}"; mkdir -p "$LAYERS"
INSECURE=(); case "$PREFIX" in 127.0.0.1:*|localhost:*) INSECURE=(--insecure);; esac   # plain http for a local test registry
SQSH="$RUN_ROOT/images/$TASK_ID.sqsh"; [ -f "$SQSH" ] || { echo "no image: $SQSH (run build_image.sh first)"; exit 1; }

C="pack-$TASK_ID"; RF="$ENROOT_DATA_PATH/$C"
enroot remove -f "$C" >/dev/null 2>&1 || true
enroot create -n "$C" "$SQSH" >/dev/null 2>&1
trap 'enroot remove -f "$C" >/dev/null 2>&1 || true' EXIT

# mktar <output file> <tar arguments...>: one gzip-compressed layer from the unpacked image.
# Owner is set to root; file times are kept (Python's compiled-file cache depends on them).
mktar() { local out=$1; shift
  tar --sort=name --owner=0 --group=0 --numeric-owner -C "$RF" -cf - "$@" | pigz -n -6 > "$out.tmp.$$"; mv "$out.tmp.$$" "$out"; }
sysid() { sha256sum "$RF"/usr/local/bin/python3.12 "$RF"/usr/local/lib/libpython3.12.so.1.0 | cut -d' ' -f1 | sha256sum | cut -c1-16; }

# --- layer 1: system (built once, then the same file for every task) ---
SYS="$LAYERS/system.tar.gz"
exec 9>"$LAYERS/.lock"; flock 9
if [ ! -f "$SYS" ]; then
  for tool in usr/bin/gcc usr/bin/rg usr/bin/git usr/local/bin/python3.12; do
    [ -e "$RF/$tool" ] || { echo "cannot build the shared system layer from $TASK_ID: /$tool is missing."
      echo "Pack a task whose image has the full tool set first (any image built by the current build_image.sh)."; exit 1; }
  done
  mktar "$SYS" --anchored --exclude=./opt/venv --exclude=./opt/task --exclude=./root/.cache \
    --exclude='./var/lib/apt/lists/*' --exclude='./var/cache/apt/*' --exclude='./tmp/*' .
  sysid > "$LAYERS/system.id"; echo "$TASK_ID" > "$LAYERS/system.from"
  echo "system layer: built from $TASK_ID"
else
  [ "$(sysid)" = "$(cat "$LAYERS/system.id")" ] || { echo "the Python in $TASK_ID differs from the one in the shared system layer (built from $(cat "$LAYERS/system.from")); rebuild the image or start a new LAYER_DIR"; exit 1; }
  echo "system layer: reused (built from $(cat "$LAYERS/system.from"))"
fi

# --- layer 2: env (shared when the package list is the same) ---
KEYSRC="$INSTALL_MODE|$PIP_ARGS"; [ "$INSTALL_MODE" = editable_precompiled ] && KEYSRC="$KEYSRC|$REPO_URL|$BASE_COMMIT"
KEY=$(printf '%s' "$KEYSRC" | sha256sum | cut -c1-12); ENVL="$LAYERS/env-$KEY.tar.gz"
if [ ! -f "$ENVL" ]; then
  mktar "$ENVL" ./opt/venv
  # checksums of the compiled files of the installed package, used below to find exact copies
  SP=$(cd "$RF" && ls -d opt/venv/lib/python3*/site-packages/"$REPO_NAME" 2>/dev/null | head -1 || true)
  if [ -n "$SP" ]; then (cd "$RF/$SP" && find . -name '*.so' -type f -print0 | sort -z | xargs -0 -r sha256sum) > "$ENVL.sums.tmp.$$"
    { echo "# /$SP"; cat "$ENVL.sums.tmp.$$"; } > "$LAYERS/env-$KEY.sums"; rm -f "$ENVL.sums.tmp.$$"
  else echo "# none" > "$LAYERS/env-$KEY.sums"; fi
  echo "$TASK_ID" > "$LAYERS/env-$KEY.from"; echo "env layer $KEY: built from $TASK_ID"
else
  echo "env layer $KEY: reused (built from $(cat "$LAYERS/env-$KEY.from"))"
fi
flock -u 9

# --- layer 3: task ---
REPO="$RF/opt/task/repo"; PKG="$REPO/${PY_SUBDIR:+$PY_SUBDIR/}$REPO_NAME"
[ -f "$RF/opt/task/meta" ] || printf "REPO_NAME=%s\nPY_SUBDIR=%s\nNEEDS_GPU=%s\n" "$REPO_NAME" "$PY_SUBDIR" "$NEEDS_GPU" > "$RF/opt/task/meta"
BEFORE=$(git -C "$REPO" status --short | wc -l)
SP_ABS=$(head -1 "$LAYERS/env-$KEY.sums" | sed 's/^# //'); LINKED=0
while read -r sum rel; do
  f="$PKG/$rel"
  if [ -f "$f" ] && [ ! -L "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sum" ]; then ln -sfn "$SP_ABS/${rel#./}" "$f"; LINKED=$((LINKED+1)); fi
done < <(grep -v '^#' "$LAYERS/env-$KEY.sums" || true)
AFTER=$(git -C "$REPO" status --short | wc -l)
[ "$BEFORE" = "$AFTER" ] || { echo "linking compiled files changed git status ($BEFORE -> $AFTER lines); stopping"; exit 1; }
echo "task layer: $LINKED compiled files replaced by links into /opt/venv"
TASKL="$LAYERS/task-$TASK_ID.tar.gz"; mktar "$TASKL" ./opt/task

# --- assemble and push ---
"$CRANE" append "${INSECURE[@]}" -f "$SYS" -f "$ENVL" -f "$TASKL" -t "$IMG" >/dev/null
"$CRANE" mutate "${INSECURE[@]}" --set-platform linux/amd64 --workdir /opt/task/repo --cmd bash \
  --env PATH=/opt/venv/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin \
  --label org.opencontainers.image.source=https://github.com/Jianshu-She/Hetero_infra_bench \
  --label org.opencontainers.image.description="Hetero Infra Bench task $TASK_ID (starting state)" \
  -t "$IMG" "$IMG" >/dev/null
printf 'packed %s\n  system %12d bytes  %s\n  env    %12d bytes  %s\n  task   %12d bytes  %s\n' "$IMG" \
  "$(stat -c %s "$SYS")" "$(basename "$SYS")" "$(stat -c %s "$ENVL")" "$(basename "$ENVL")" "$(stat -c %s "$TASKL")" "$(basename "$TASKL")"
