#!/usr/bin/env bash
# Copies the packed task images from one registry to another, by default from a local test registry
# to GitHub's container registry. Layers that the destination already has are not sent again.
# Usage: push_images.sh [source_prefix] [destination_prefix]
#   defaults: 127.0.0.1:5077/hetero-infra-bench  ->  ghcr.io/jianshu-she/hetero-infra-bench
# Needs: crane (CRANE=/path/to/crane if not on PATH), and for ghcr.io the environment variable
#   GHCR_TOKEN = a GitHub personal access token with the "write:packages" permission
#   GHCR_USER  = the GitHub account it belongs to (default Jianshu-She)
# A local source registry can be started with:  crane registry serve --address 127.0.0.1:5077 --disk <folder>
# and filled with:  bash harness/pack_image.sh <task_dir> 127.0.0.1:5077/hetero-infra-bench   (once per task)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC=${1:-127.0.0.1:5077/hetero-infra-bench}; SRC=${SRC%/}
DST=${2:-ghcr.io/jianshu-she/hetero-infra-bench}; DST=${DST%/}
TAG=${IMAGE_TAG:-v1}; CRANE=${CRANE:-crane}
if [ "${DST%%/*}" = ghcr.io ]; then
  [ -n "${GHCR_TOKEN:-}" ] || { echo "GHCR_TOKEN is not set; nothing was pushed."; exit 1; }
  printf '%s' "$GHCR_TOKEN" | "$CRANE" auth login ghcr.io -u "${GHCR_USER:-Jianshu-She}" --password-stdin
fi
FAIL=0
for d in "$HERE"/../tasks/*/*/; do
  T=$(basename "$d")
  # --insecure only allows plain http for the local source; ghcr.io is still reached over https
  "$CRANE" copy --insecure "$SRC/$T:$TAG" "$DST/$T:$TAG"
  A=$("$CRANE" digest --insecure "$SRC/$T:$TAG"); B=$("$CRANE" digest --insecure "$DST/$T:$TAG")
  if [ "$A" = "$B" ]; then echo "ok   $DST/$T:$TAG  $B"; else echo "FAIL $DST/$T:$TAG  source $A  destination $B"; FAIL=1; fi
done
[ $FAIL -eq 0 ] || exit 1
echo "All images copied. On ghcr.io a new package is private until its visibility is changed to"
echo "public on its GitHub package settings page; until then pulling needs a login."
