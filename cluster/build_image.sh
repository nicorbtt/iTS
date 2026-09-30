#!/bin/bash
# Build the image (environment + packages + data, no code), ship it to the cluster and
# convert it to its.sif there. Only needed when environment.yml, packages/, data/ or the
# Dockerfile change -- code changes go through deploy.sh instead.
#
#   cluster/build_image.sh              build, upload, convert
#   cluster/build_image.sh --no-upload  build locally only (e.g. to test the Dockerfile)
#
# The new image is written next to the old one and swapped in with mv, so jobs already
# running keep the file they opened. The previous image is kept as its.sif.prev.
source "$(dirname "$0")/_common.sh"

UPLOAD=1
[ "${1:-}" = "--no-upload" ] && UPLOAD=0

cd "$REPO_DIR"
started=$(mktemp)          # stamp the inputs as they were when the build began

GIT_SHA=$(git rev-parse --short HEAD)
echo "[$(date)] building its (git $GIT_SHA) for linux/amd64"
docker buildx build --platform linux/amd64 \
    --build-arg GIT_SHA="$GIT_SHA" \
    --build-arg BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    -t its --load .

if [ "$UPLOAD" = 0 ]; then
    rm -f "$started"
    echo "built locally, not uploaded"
    exit 0
fi

echo "[$(date)] streaming image to $ITS_HOST:$ITS_ROOT/iTS.tar"
remote "mkdir -p '$ITS_ROOT'"
docker save its | pv | pigz -1 | remote "pigz -d > '$ITS_ROOT/iTS.tar.part' && mv '$ITS_ROOT/iTS.tar.part' '$ITS_ROOT/iTS.tar'"

echo "[$(date)] converting to its.sif on the cluster"
remote "cd '$ITS_ROOT' \
    && $ITS_SINGULARITY build --force its.sif.new docker-archive://iTS.tar \
    && { [ ! -f its.sif ] || mv -f its.sif its.sif.prev; } \
    && mv its.sif.new its.sif \
    && rm -f iTS.tar \
    && $ITS_SINGULARITY inspect its.sif | grep its\\."

mv "$started" "$IMAGE_STAMP"
echo "[$(date)] done"
