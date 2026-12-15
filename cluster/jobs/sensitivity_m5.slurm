#!/bin/bash
#SBATCH --job-name=sensitivity-m5
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-39
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --gres=mps:100
#SBATCH --time=16:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# Hyperparameter sensitivity, M5: the grid of cluster/jobs/sensitivity.slurm at ONE seed
# per cell, because one M5 run takes hours against minutes on the other data sets.
#
#     M5   full grid, 1 seed   69 runs   ~384 GPU-h
#     40 tasks x ~9.6 h        longest single run ~7.5 h (DeepAR at the long context)
#
# One seed is deliberate: rebuttal/sensitivity_report.py takes the between-seed noise on
# M5 from the paper's 10 runs in trained_models/, so those must exist.
#
# Hence --time=16:00:00 and a full GPU per task: the wide and long-context cells are the
# largest models trained on M5. Resumable as the small-data-set array: resubmit the same
# run id if a task is killed on --time.
#
# Afterwards:
#   cluster/fetch.sh trained_models_sensitivity
#   python rebuttal/sensitivity_report.py --metric wRMSSE      # the M5 measures

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="trained_models_sensitivity:/opt/trained_models_sensitivity"
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

N_SHARDS=${SLURM_ARRAY_TASK_COUNT:-40}
SHARD=${SLURM_ARRAY_TASK_ID:-0}

# Deep global models: GPU, and no --cpu flag.
its_exec python3 rebuttal/sensitivity.py \
    --shard "$SHARD" --n_shards "$N_SHARDS" \
    --preset full --datasets M5 --seeds 0 \
    --head negbin --out_root /opt/trained_models_sensitivity

echo "[$(date)] shard ${SHARD} finished"
