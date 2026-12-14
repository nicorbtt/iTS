#!/bin/bash
#SBATCH --job-name=rep-cpu-m5
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --time=2-00:00:00
#SBATCH --mem=64G
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# Ten replicas of LightGBMLSS on M5, with the selection bugs of the paper's runs fixed.
#
# lightgbm x 3 heads x M5 x seeds 0-9 = 30 cells: 10 tasks x 3 cells, one after the other,
# from the queue frozen at deploy time. global.py now scores the 100 random configurations
# by the correct validation NLL and saves the selected booster (the paper's code saved
# the last one; --lgbm_legacy reproduces it). Otherwise launched exactly as the paper's
# runs: --cpu True --num_epochs 100, no scaling, 10000 paths, all quantile levels.
#
# MEMORY: --mem=64G. The first replica array ran at the partition default (6 GB) and all
# 30 M5 tasks were OOM-killed within minutes, building the tabular set (610k windows).
# Cost: ~8.5 h per cell, ~26 h per task. qos_compute: 150 submitted / 40 running per user.
# Resumable: resubmitting skips finished cells.

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="trained_models_replicas:/opt/trained_models_replicas"
ITS_GPU=0
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

# replicas.py passes --cpu True itself for lightgbm.
its_exec python3 rebuttal/replicas.py \
    --queue_file rebuttal/replicas_cpu_m5.json --index "${SLURM_ARRAY_TASK_ID:-0}" --n_tasks "${SLURM_ARRAY_TASK_COUNT:-1}" \
    --out_root /opt/trained_models_replicas

echo "[$(date)] finished"
