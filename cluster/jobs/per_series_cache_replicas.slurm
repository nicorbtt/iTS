#!/bin/bash
#SBATCH --job-name=per-series-rep
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00
#SBATCH --mem=48G
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL
# Per-series scores of the 10 replica seeds in trained_models_replicas/ (FNN, DLinear, TiDE,
# DeepAR, PatchTST x 3 heads x 5 data sets), re-forecast with the test-context fix, so that
# the MCS of the global models can average the per-series scores over 20 runs (10 paper +
# 10 replica). Same builder as per_series_cache.slurm. One task per data set.
# Output: per_series_replicas/ under ITS_ROOT, to be fetched into cache/per_series/
# (file names are the run folders, which do not collide with the paper's).

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="per_series_replicas:/opt/per_series_replicas trained_models_replicas:/opt/trained_models_replicas"
ITS_GPU=0
mkdir -p "$ITS_ROOT/per_series_replicas"
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

DATASETS=(M5 UCI Auto carparts RAF)
its_exec python3 rebuttal/per_series_cache.py --root /opt/trained_models_replicas --out /opt/per_series_replicas \
    --models feedforward dlinear tide deepAR patchTST --datasets "${DATASETS[$SLURM_ARRAY_TASK_ID]}"

echo "[$(date)] finished"
