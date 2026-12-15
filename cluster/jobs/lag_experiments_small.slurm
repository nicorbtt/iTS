#!/bin/bash
#SBATCH --job-name=lag-small
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-23
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --gres=mps:50
#SBATCH --time=1-00:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# TiDE context-length study, the four small data sets: one run per (context length, head,
# seed 0-9) on the grid of rebuttal/lag_experiments.py. M5 is a separate array,
# cluster/jobs/lag_experiments_m5.slurm; both write lag_experiments/.
#
#     Auto, carparts, RAF, UCI   69 context lengths x 3 heads x 10 seeds   2070 runs
#     ~345 GPU-h at ~10 min a run; 24 tasks x ~14.5 h
#
# SMOKE TEST: cluster/submit.sh <run_id> --array=0-0 --export=ALL,MAX_RUNS=1
# (a one-task array takes the whole grid, so MAX_RUNS=1 makes it do a single run).
#
# Resumable: a cell counts as done once its folder holds a metrics.json, so resubmitting
# the same run id runs only what is missing. Failed attempts leave folders without
# metrics.json; they are not deleted while tasks write the same tree.
#
# Afterwards:
#   cluster/fetch.sh lag_experiments     (tens of GB with the forecasts; lag_curves.py
#                                        reads only the json files of each run)
#   python rebuttal/lag_experiments.py --list        -> 0 missing
#   python rebuttal/lag_curves.py

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="lag_experiments:/opt/lag_experiments"
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

N_SHARDS=${SLURM_ARRAY_TASK_COUNT:-24}
SHARD=${SLURM_ARRAY_TASK_ID:-0}
MAX_RUNS=${MAX_RUNS:-}
ARGS=""
[ -n "$MAX_RUNS" ] && ARGS="--max_runs $MAX_RUNS"

# TiDE is a deep global model: GPU, and no --cpu flag.
its_exec python3 rebuttal/lag_experiments.py \
    --datasets Auto carparts RAF UCI --shard "$SHARD" --n_shards "$N_SHARDS" \
    --out_root /opt/lag_experiments $ARGS

echo "[$(date)] shard ${SHARD} finished"
