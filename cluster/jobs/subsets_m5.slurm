#!/bin/bash
#SBATCH --job-name=subsets-m5
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --gres=mps:50
#SBATCH --time=3-00:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# Global models trained on size-varying subsets of M5 (Level 12), against the local models.
#
# DeepAR-NegBin and TiDE-Tweedie x subset sizes 100, 1000, 3000, 10000 x 10 nested random
# draws (seed = draw) = 80 cells; the full 30,490 series are the runs of
# rebuttal/replicas.py. Each cell trains on its subset with the paper's protocol
# (global.py --subset_size N --subset_draw r), then rebuttal/subsets.py forecasts the
# ENTIRE M5 with it -- the subset's series with their trained id, all others with one
# extra id set to the mean of the trained embeddings -- at 50000 paths (TiDE) / 2000
# (DeepAR), and scores it on the subset, on the unseen series and on all of M5
# (metrics_subset / _unseen / _full.json, incl. wRMSSE / wSPL).
# The queue is frozen before deploying; task i of N runs entries i, i+N, ...:
#
#     python rebuttal/subsets.py --out_root trained_models_subsets \
#         --write_queue rebuttal/subsets_queue.json
#
# 4 tasks x 20 cells at mps:50 (DeepAR and TiDE are small; four fit the qos_gpu cap of
# 200). Largest subsets first.
# Cost: ~45-50 min per cell (training plus the full-M5 forecast), ~64 h serially, ~16 h
# per task.
# Output: trained_models_subsets/, never trained_models/.
# Resumable: resubmitting skips finished cells; a trained but unevaluated cell is evaluated
# without retraining.

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="trained_models_subsets:/opt/trained_models_subsets"
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

# GPU, picked up automatically; never --cpu (type=bool: even "--cpu False" is True).
its_exec python3 rebuttal/subsets.py \
    --queue_file rebuttal/subsets_queue.json --index "${SLURM_ARRAY_TASK_ID:-0}" --n_tasks "${SLURM_ARRAY_TASK_COUNT:-1}" \
    --out_root /opt/trained_models_subsets

echo "[$(date)] finished"
