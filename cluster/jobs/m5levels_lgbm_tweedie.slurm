#!/bin/bash
#SBATCH --job-name=m5lv-lgbm-tw
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-19
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --mem=120G
#SBATCH --time=10-00:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# LightGBMLSS with the Tweedie head on the aggregated M5 levels M5_L11 and M5_L10.
#
# lightgbm x tweedie x 2 data sets x seeds 0-9 = 20 cells, one per task. Apart from the
# memory, as m5levels_lgbm.slurm: at 32G every Tweedie cell was OOM-killed, because
# Tweedie.log_prob builds a dense matrix that an extreme dispersion in one of the 100
# random configurations blows up. Hence 120G, and up to 6 attempts per cell (an attempt
# redraws the configurations). The queue is frozen before deploying:
#
#     python rebuttal/replicas.py --datasets M5_L11 M5_L10 --models lightgbm \
#         --heads tweedie --out_root trained_models_m5levels \
#         --write_queue rebuttal/m5levels_lgbm_tweedie.json
#
# DATA: see m5levels_gpu.slurm.
# Cost: ~2.5 h per attempt on L11, ~1 h on L10.
# Output: trained_models_m5levels/. Resumable: resubmitting skips finished cells.

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="trained_models_m5levels:/opt/trained_models_m5levels"
ITS_GPU=0
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

# replicas.py passes --cpu True itself for lightgbm.
its_exec python3 rebuttal/replicas.py --retries 6 \
    --queue_file rebuttal/m5levels_lgbm_tweedie.json --index "${SLURM_ARRAY_TASK_ID:-0}" --n_tasks "${SLURM_ARRAY_TASK_COUNT:-1}" \
    --out_root /opt/trained_models_m5levels

echo "[$(date)] finished"
