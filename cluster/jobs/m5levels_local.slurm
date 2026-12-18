#!/bin/bash
#SBATCH --job-name=m5lv-local
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=4-00:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# The local models on the aggregated M5 levels M5_L11 (9,147 series) and M5_L10 (3,049).
#
# 5 models (ISQ iETS tweedieGP MW gasNB) x 2 data sets = 10 tasks, one run each; local
# models have no seed. Task i runs model i % 5 on data set i / 5. Single-threaded R.
#
# DATA: see m5levels_gpu.slurm.
# Cost: on M5 (30,490 series) ISQ 2 min, MW 1.3 h, iETS 8 h, gasNB 14 h, tweedieGP 36 h;
# roughly linear in the number of series, so tweedieGP ~11 h on L11, ~4 h on L10.
#
# Output: trained_models_m5levels/. Not resumable: a resubmitted task reruns from scratch,
# so resubmit only the failed indices (--array=...).

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="trained_models_m5levels:/opt/trained_models_m5levels"
ITS_GPU=0
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

MODELS=(ISQ iETS tweedieGP MW gasNB)
DATASETS=(M5_L11 M5_L10)
I=${SLURM_ARRAY_TASK_ID:-0}
MODEL=${MODELS[$((I % 5))]}
DATASET=${DATASETS[$((I / 5))]}
echo "[$(date)] $MODEL on $DATASET"

its_exec python3 src/local.py -log --dataset_name "$DATASET" --model "$MODEL" \
    --out_root /opt/trained_models_m5levels

echo "[$(date)] finished"
