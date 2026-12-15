#!/bin/bash
#SBATCH --job-name=lag-m5
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-63
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --gres=mps:50
#SBATCH --time=3-00:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# TiDE context-length study, M5: 21 context lengths (28 .. 10220) x 3 heads x seeds 0-9 on
# the grid of rebuttal/lag_experiments.py. The small data sets are a separate array,
# cluster/jobs/lag_experiments_small.slurm; both write lag_experiments/.
#
#     M5   630 runs, ~3200 GPU-h (280 min a run at the shortest context, ~360 at the
#     longest); 64 tasks x ~50 h
#
# HSNB at the longer contexts diverges to NaN on most attempts. A diverging attempt dies
# within ~25 min while a good run takes hours, so each task retries a failed cell in place
# (RETRIES, default 5) rather than leaving it for a later round. Cells still missing after
# the array can be frozen and retried until a deadline:
#   python rebuttal/lag_experiments.py --datasets M5 --write_queue rebuttal/lag_queue.json
#   then an array of `lag_experiments.py --cycle --queue_file rebuttal/lag_queue.json
#   --index $SLURM_ARRAY_TASK_ID --n_tasks $SLURM_ARRAY_TASK_COUNT --deadline <epoch>`.
#
# SMOKE TEST: cluster/submit.sh <run_id> --array=0-0 --export=ALL,MAX_RUNS=1
#
# Resumable: a cell counts as done once its folder holds a metrics.json, so resubmitting
# the same run id runs only what is missing.
#
# Afterwards:
#   cluster/fetch.sh lag_experiments     (tens of GB with the forecasts; lag_curves.py
#                                        reads only the json files of each run)
#   python rebuttal/lag_experiments.py --list
#   python rebuttal/lag_curves.py

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="lag_experiments:/opt/lag_experiments"
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

N_SHARDS=${SLURM_ARRAY_TASK_COUNT:-64}
SHARD=${SLURM_ARRAY_TASK_ID:-0}
RETRIES=${RETRIES:-5}
MAX_RUNS=${MAX_RUNS:-}
ARGS=""
[ -n "$MAX_RUNS" ] && ARGS="--max_runs $MAX_RUNS"

# TiDE is a deep global model: GPU, and no --cpu flag.
its_exec python3 rebuttal/lag_experiments.py \
    --datasets M5 --shard "$SHARD" --n_shards "$N_SHARDS" --retries "$RETRIES" \
    --out_root /opt/lag_experiments $ARGS

echo "[$(date)] shard ${SHARD} finished"
