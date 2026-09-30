#!/bin/bash
# Pull a result tree back from the cluster, incrementally. Never deletes anything locally.
#
#   cluster/fetch.sh [tree] [glob]
#   cluster/fetch.sh                                   all of trained_models/
#   cluster/fetch.sh trained_models 'lightgbm*'        only matching run folders
#   cluster/fetch.sh trained_models_sensitivity
source "$(dirname "$0")/_common.sh"

TREE=${1:-trained_models}
GLOB=${2:-}
mkdir -p "$REPO_DIR/$TREE"

if [ -z "$GLOB" ]; then
    rsync -avz --progress "$ITS_HOST:$ITS_ROOT/$TREE/" "$REPO_DIR/$TREE/"
else
    rsync -avz --progress "$ITS_HOST:$ITS_ROOT/$TREE/$GLOB" "$REPO_DIR/$TREE/"
fi
