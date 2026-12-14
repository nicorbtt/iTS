#!/bin/bash
#SBATCH --job-name=rep-small
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-7
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --gres=mps:25
#SBATCH --time=2-00:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# Ten replicas of the paper's global deep models on the four small data sets.
#
# 8 models (deepAR transformer informer autoformer patchTST tide feedforward dlinear) x
# 3 heads x Auto/carparts/RAF/UCI x seeds 0-9 = 960 cells, split across the tasks below, from the queue
# frozen at deploy time (rebuttal/replicas_gpu_small.json). Each is launched exactly as
# the paper's runs were (global.py ... --scaling mean-demand --seed s); the
# autoregressive models draw 2000 paths (global.py --ar_samples). All quantile levels of
# the paper are saved. See rebuttal/replicas.py.
#
# Output: trained_models_replicas/, never trained_models/.
#
# QoS LIMITS: qos_gpu allows a user 150 submitted jobs (each array task counts) and
# gres/mps=200 at once, so one task per cell (960 / 240 tasks) is rejected. Instead
# 8 tasks x 120 cells, one after the other, at mps:25 = 200, the per-user GPU cap of
# qos_gpu. Estimated ~16 h per task with the paper's timings; less with the
# forecasting-loop fix in global.py.
# Cost: ~128 h serially at the paper's timings, minutes per run.
# Resumable: resubmitting skips finished cells.

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="trained_models_replicas:/opt/trained_models_replicas"
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

# GPU, picked up automatically; never --cpu (type=bool: even "--cpu False" is True).
its_exec python3 rebuttal/replicas.py \
    --queue_file rebuttal/replicas_gpu_small.json --index "${SLURM_ARRAY_TASK_ID:-0}" --n_tasks "${SLURM_ARRAY_TASK_COUNT:-1}" \
    --out_root /opt/trained_models_replicas

echo "[$(date)] finished"
