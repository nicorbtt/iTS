#!/bin/bash
#SBATCH --job-name=rep-m5
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --gres=mps:50
#SBATCH --time=14-00:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# Ten replicas of the paper's global deep models on M5.
#
# 8 models x 3 heads x M5 x seeds 0-9 = 240 cells, split across the tasks below, from the queue frozen at
# deploy time (rebuttal/replicas_gpu_m5.json). Launched exactly as the paper's runs; the
# autoregressive models draw 2000 paths in chunks of 100 / 200 (global.py --ar_samples;
# drawing 2000 in one generate() call runs out of GPU memory on M5). On M5 every
# forecast also carries the nine M5-competition quantile levels. See rebuttal/replicas.py.
#
# Output: trained_models_replicas/, never trained_models/.
#
# QoS LIMITS: qos_gpu allows a user 150 submitted jobs (each array task counts) and
# gres/mps=200 at once, so one task per cell (960 / 240 tasks) is rejected. Instead
# 4 tasks x 60 cells, one after the other, at mps:50 = 200, the per-user GPU cap of
# qos_gpu (mps:50 as in the paper's runs: transformer/informer on M5 do not fit four to
# a V100). These tasks start once the small-data-set array frees the GPU quota.
# ~375 h per task at the paper's timings, which predate the forecasting-loop fix in
# global.py; the limit is the partition maximum, and a killed task resumes on resubmission.
# Cost: ~1500 h serially, 5-8.5 h per run (transformer/informer longest, including
# ~2 h for the 2000 paths).
# Resumable: resubmitting skips finished cells.

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="trained_models_replicas:/opt/trained_models_replicas"
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

# GPU, picked up automatically; never --cpu (type=bool: even "--cpu False" is True).
its_exec python3 rebuttal/replicas.py \
    --queue_file rebuttal/replicas_gpu_m5.json --index "${SLURM_ARRAY_TASK_ID:-0}" --n_tasks "${SLURM_ARRAY_TASK_COUNT:-1}" \
    --out_root /opt/trained_models_replicas

echo "[$(date)] finished"
