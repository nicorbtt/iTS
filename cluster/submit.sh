#!/bin/bash
# Submit a deployed run with sbatch.
#
#   cluster/submit.sh <run_id> [extra sbatch args...]
#
# Extra args override the #SBATCH lines of job.slurm, e.g. a one-task smoke test of an
# array job before the real thing:
#   cluster/submit.sh <run_id> --array=0-0
#
# Resubmitting the same run id is fine (e.g. resumable jobs killed on --time): it runs the
# same frozen code again. Job ids are appended to runs/<run_id>/jobids.
source "$(dirname "$0")/_common.sh"

RUN_ID=${1:?usage: submit.sh <run_id> [sbatch args...]}
shift
RUN_DIR="$ITS_ROOT/runs/$RUN_ID"

extra=""
[ $# -gt 0 ] && extra=$(printf '%q ' "$@")

JOB_ID=$(remote "test -f '$RUN_DIR/job.slurm' || { echo 'no such run on the cluster: $RUN_ID' >&2; exit 1; }
    cd '$ITS_ROOT' && sbatch --parsable $extra '$RUN_DIR/job.slurm'")
JOB_ID=${JOB_ID%%;*}      # --parsable prints "id[;cluster]"

remote "echo '$JOB_ID $(date +%Y-%m-%dT%H:%M:%S) $extra' >> '$RUN_DIR/jobids'"
printf '%s\t%s\t%s\n' "$RUN_ID" "$JOB_ID" "submitted $extra" >> "$CLUSTER_DIR/.runs.log"
echo "submitted $RUN_ID as job $JOB_ID"
echo "$JOB_ID"
