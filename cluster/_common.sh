# Sourced by the local helper scripts (build_image.sh, deploy.sh, submit.sh, ...).
set -euo pipefail

CLUSTER_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(dirname "$CLUSTER_DIR")

if [ ! -f "$CLUSTER_DIR/config.env" ]; then
    echo "missing $CLUSTER_DIR/config.env -- copy config.env.example and fill it in" >&2
    exit 1
fi
# shellcheck source=config.env.example
source "$CLUSTER_DIR/config.env"
: "${ITS_HOST:?}" "${ITS_ROOT:?}"
ITS_SINGULARITY=${ITS_SINGULARITY:-singularity}
ITS_CODE_PATHS=${ITS_CODE_PATHS:-"src rebuttal"}

# Written by build_image.sh; deploy.sh compares the image inputs against it.
IMAGE_STAMP="$CLUSTER_DIR/.image_built"

remote() { ssh -o BatchMode=yes "$ITS_HOST" "$@"; }
