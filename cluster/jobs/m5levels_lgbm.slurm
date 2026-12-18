#!/bin/bash
#SBATCH --job-name=m5lv-lgbm
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-19
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# LightGBMLSS with the NegBin and HSNB heads on the aggregated M5 levels M5_L11 (9,147
# series) and M5_L10 (3,049); the Tweedie head needs more memory, see
# m5levels_lgbm_tweedie.slurm.
#
# lightgbm x 2 heads x 2 data sets x seeds 0-9 = 40 cells, 20 tasks x 2 cells. As in
# rebuttal/replicas.py: --cpu True --num_epochs 100, configurations selected by the
# validation NLL, selected booster saved, no scaling, 10000 paths, all quantile levels incl.
# the nine M5 ones. The queue is frozen before deploying:
#
#     python rebuttal/replicas.py --datasets M5_L11 M5_L10 --models lightgbm \
#         --heads negbin hsnb --out_root trained_models_m5levels \
#         --write_queue rebuttal/m5levels_lgbm.json
#
# DATA: see m5levels_gpu.slurm.
# MEMORY: M5 needs 64G for its 610k training windows; L11 has 30% of them, so 32G.
# Cost: ~2.5 h per cell on L11, ~1 h on L10; ~35 h serially, a few hours per task.
# Output: trained_models_m5levels/. Resumable: resubmitting skips finished cells.

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="trained_models_m5levels:/opt/trained_models_m5levels"
ITS_GPU=0
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

# replicas.py passes --cpu True itself for lightgbm.
its_exec python3 rebuttal/replicas.py \
    --queue_file rebuttal/m5levels_lgbm.json --index "${SLURM_ARRAY_TASK_ID:-0}" --n_tasks "${SLURM_ARRAY_TASK_COUNT:-1}" \
    --out_root /opt/trained_models_m5levels

echo "[$(date)] finished"
