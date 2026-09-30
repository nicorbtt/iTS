#!/bin/bash
# Upload an immutable snapshot of the code plus a job file to the cluster. Nothing is
# submitted; that is submit.sh.
#
#   cluster/deploy.sh cluster/jobs/<name>.slurm [name]
#   ITS_DRY_RUN=1 cluster/deploy.sh ...     stage locally, print the folder, upload nothing
#
# Creates $ITS_ROOT/runs/<run_id>/ on the cluster, where
#     run_id = <YYYYmmdd-HHMMSS>_<name>_<git sha>[-dirty]
# holding
#     code/<path>/     the files of $ITS_CODE_PATHS that git tracks or would track
#                      (so .gitignore'd bulk like src/nic is skipped), minus notebooks
#     job.slurm        the job file with its double-underscore placeholders filled in
#     runtime.sh       cluster/runtime.sh, which job.slurm sources
#     provenance/      git sha, git status and the diff of uncommitted code changes
#     logs/            slurm stdout / stderr
# and prints the run id on the last line of stdout.
#
# A new folder per submission means a job queued now never sees code uploaded later, and
# every result can be traced back to exactly the code that produced it.
source "$(dirname "$0")/_common.sh"

JOB=${1:?usage: deploy.sh <job.slurm> [name]}
[ -f "$JOB" ] || { echo "no such file: $JOB" >&2; exit 1; }
NAME=${2:-$(basename "$JOB" .slurm)}
[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "name must match [A-Za-z0-9._-]+: $NAME" >&2; exit 1; }

bash -n "$JOB" || { echo "syntax error in $JOB" >&2; exit 1; }
grep -q '__RUN_DIR__' "$JOB" && grep -q 'runtime.sh' "$JOB" \
    || { echo "$JOB does not follow cluster/jobs/_template.slurm (needs __RUN_DIR__ and runtime.sh)" >&2; exit 1; }

cd "$REPO_DIR"

# The image carries the environment and the data. Warn -- do not fail -- if either has
# changed since the last build, because the job would then run against stale ones.
if [ -f "$IMAGE_STAMP" ]; then
    stale=$(find environment.yml Dockerfile packages data -newer "$IMAGE_STAMP" -type f \
        ! -path '*/__pycache__/*' ! -name '*.pyc' ! -path '*/.git/*' ! -name .DS_Store 2>/dev/null | head -10)
    if [ -n "$stale" ]; then
        echo "WARNING: changed since the image was last built (cluster/build_image.sh):" >&2
        echo "$stale" | sed 's/^/    /' >&2
    fi
else
    echo "note: no record of an image build from this machine; cannot check it is current" >&2
fi

# Notebooks and the rebuttal's result tables are analysis artefacts, not code a job runs:
# they are neither uploaded nor count towards -dirty.
NOT_CODE='\.(ipynb|html)$|(^| )rebuttal/results/'

# shellcheck disable=SC2086
SHA=$(git rev-parse --short HEAD)
DIRTY=""
[ -n "$(git status --porcelain -- $ITS_CODE_PATHS | grep -Ev "$NOT_CODE")" ] && DIRTY="-dirty"
RUN_ID="$(date +%Y%m%d-%H%M%S)_${NAME}_${SHA}${DIRTY}"
RUN_DIR="$ITS_ROOT/runs/$RUN_ID"

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/code" "$STAGE/logs" "$STAGE/provenance"

# Tracked + untracked-but-not-ignored files, still present on disk.
# shellcheck disable=SC2086
git ls-files -co --exclude-standard -- $ITS_CODE_PATHS \
    | grep -Ev "$NOT_CODE" \
    | while read -r f; do [ -f "$f" ] && echo "$f"; done > "$STAGE/files.txt"
rsync -a --files-from="$STAGE/files.txt" ./ "$STAGE/code/"
rm "$STAGE/files.txt"

git rev-parse HEAD > "$STAGE/provenance/git_sha"
git status --porcelain > "$STAGE/provenance/git_status.txt"
# shellcheck disable=SC2086
git diff HEAD -- $ITS_CODE_PATHS > "$STAGE/provenance/uncommitted.diff"
printf 'deployed %s by %s from %s\n' "$(date)" "$(whoami)" "$(hostname)" > "$STAGE/provenance/deployed.txt"

cp "$CLUSTER_DIR/runtime.sh" "$STAGE/runtime.sh"
if [ -n "${ITS_MAIL_USER:-}" ]; then
    mail_filter=(-e "s|__MAIL_USER__|$ITS_MAIL_USER|g")
else
    mail_filter=(-e '/__MAIL_USER__/d' -e '/--mail-type/d')
fi
sed -e "s|__RUN_DIR__|$RUN_DIR|g" -e "s|__ITS_ROOT__|$ITS_ROOT|g" \
    -e "s|__SINGULARITY__|$ITS_SINGULARITY|g" "${mail_filter[@]}" "$JOB" > "$STAGE/job.slurm"
if grep -q '__[A-Z_]*__' "$STAGE/job.slurm"; then
    echo "unfilled placeholder in $JOB:" >&2
    grep -n '__[A-Z_]*__' "$STAGE/job.slurm" >&2
    exit 1
fi

if [ "${ITS_DRY_RUN:-0}" = 1 ]; then
    trap - EXIT
    echo "dry run: staged in $STAGE ($(find "$STAGE/code" -type f | wc -l | tr -d ' ') code files), nothing uploaded"
    exit 0
fi

remote "mkdir -p '$ITS_ROOT/runs'"
rsync -a "$STAGE/" "$ITS_HOST:$RUN_DIR/"

printf '%s\t%s\t%s\n' "$RUN_ID" "$JOB" "deployed" >> "$CLUSTER_DIR/.runs.log"
echo "uploaded $(find "$STAGE/code" -type f | wc -l | tr -d ' ') code files to $ITS_HOST:$RUN_DIR"
[ -n "$DIRTY" ] && echo "note: uncommitted code changes are included; see provenance/uncommitted.diff" >&2
echo "$RUN_ID"
