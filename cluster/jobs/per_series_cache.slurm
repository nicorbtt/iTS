#!/bin/bash
#SBATCH --job-name=per-series-cache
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
# Per-series scores for the MCS and the figures (src/model_comparison.py), built where
# the forecasts are: FNN, DLinear, TiDE, DeepAR, PatchTST x 3 heads x 5 data sets x every
# seed in trained_models/. The M5 forecasts are ~40 MB a run, too slow over the VPN; the
# cache is kilobytes a run. One task per data set. Each file is checked against metrics.json.
# Output: per_series/ under ITS_ROOT, to be fetched into cache/per_series/.
# Cost: minutes per data set, M5 under an hour.

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="per_series:/opt/per_series"
ITS_GPU=0
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

DATASETS=(M5 UCI Auto carparts RAF)
its_exec python3 rebuttal/per_series_cache.py --root /opt/trained_models --out /opt/per_series \
    --models feedforward dlinear tide deepAR patchTST --datasets "${DATASETS[$SLURM_ARRAY_TASK_ID]}"

echo "[$(date)] finished"
