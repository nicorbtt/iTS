#!/bin/bash
#SBATCH --job-name=m5lv-gpu
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --gres=mps:66
#SBATCH --time=7-00:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# The global deep models of Appendix D on the aggregated M5 levels M5_L11 (item x state,
# 9,147 series) and M5_L10 (item, 3,049 series), built by data/m5_levels.py.
#
# 6 models (feedforward dlinear tide deepAR patchTST autoformer) x 3 heads x 2 data sets
# x seeds 0-9 = 360 cells, with the protocol of rebuttal/replicas.py: one-shot models draw
# 50000 paths, the autoregressive ones 2000, and every forecast carries the nine
# M5-competition levels, so metrics.json has wRMSSE / wSPL with each level's own weights.
# The queue is frozen before deploying; task i of N runs entries i, i+N, ...:
#
#     python rebuttal/replicas.py --datasets M5_L11 M5_L10 \
#         --models feedforward dlinear tide deepAR patchTST autoformer \
#         --out_root trained_models_m5levels --write_queue rebuttal/m5levels_gpu.json
#
# DATA: the image must contain data/M5_L11 and data/M5_L10, i.e. be built after
# `python data/m5_levels.py`. With an older image, rsync data/ to the cluster and set
# ITS_BIND_DATA=1 below, which mounts $ITS_ROOT/data over the image's.
#
# 3 tasks at mps:66, so that two autoformers never share a GPU (two M5 transformers on one
# V100 ran out of memory) and the array fits the qos_gpu cap of mps=200.
# Cost: ~155 h serially (13-57 min per cell, from the M5 replicas scaled by the number of
# series), ~52 h per task.
# Output: trained_models_m5levels/, never trained_models/.
# Resumable: resubmitting skips finished cells.

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="trained_models_m5levels:/opt/trained_models_m5levels"
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

# GPU, picked up automatically; never --cpu (type=bool: even "--cpu False" is True).
its_exec python3 rebuttal/replicas.py \
    --queue_file rebuttal/m5levels_gpu.json --index "${SLURM_ARRAY_TASK_ID:-0}" --n_tasks "${SLURM_ARRAY_TASK_COUNT:-1}" \
    --out_root /opt/trained_models_m5levels

echo "[$(date)] finished"
