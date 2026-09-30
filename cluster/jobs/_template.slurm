#!/bin/bash
#SBATCH --job-name=CHANGE-ME
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --gres=mps:50
#SBATCH --time=04:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL
##SBATCH --array=0-9

# Copy this file to cluster/jobs/<name>.slurm, then: what it runs, why, expected cost.
#
# Deploy with   cluster/deploy.sh cluster/jobs/<name>.slurm
# Submit with   cluster/submit.sh <run_id>
#
# The double-underscore placeholders are filled in by deploy.sh; leave them as they are.

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
# ITS_EXTRA_BINDS="trained_models_sensitivity:/opt/trained_models_sensitivity"
# ITS_GPU=0
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

# Array jobs: shard the work with the task index and count.
# N_SHARDS=${SLURM_ARRAY_TASK_COUNT:-1}
# SHARD=${SLURM_ARRAY_TASK_ID:-0}

# Deep global models run on GPU, with no --cpu flag (it is type=bool: even "--cpu False" is
# True). Local models and lightgbm run on CPU: set ITS_GPU=0 above and drop --partition and
# --gres. One process per core, so parallelise with --array, not with more cpus-per-task.
its_exec python3 src/global.py -log --dataset_name carparts --model tide \
    --distribution_head negbin --scaling mean-demand --seed 0

echo "[$(date)] finished"
