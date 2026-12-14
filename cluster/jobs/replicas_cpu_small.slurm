#!/bin/bash
#SBATCH --job-name=rep-cpu-small
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --time=1-00:00:00
#SBATCH --mem=8G
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# Ten replicas of LightGBMLSS on the four small data sets, selection bugs fixed.
#
# lightgbm x 3 heads x Auto/carparts/RAF/UCI x seeds 0-9 = 120 cells: 10 tasks x 12 cells,
# one after the other, from the queue frozen at deploy time. Selection by the correct
# validation NLL and the selected booster saved (see replicas_cpu_m5.slurm). --mem=8G: the
# carparts trial ran within the 6 GB default.
# Cost: 15-45 min per cell, ~9 h per task. Resumable: resubmitting skips finished cells.

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="trained_models_replicas:/opt/trained_models_replicas"
ITS_GPU=0
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

# replicas.py passes --cpu True itself for lightgbm.
its_exec python3 rebuttal/replicas.py \
    --queue_file rebuttal/replicas_cpu_small.json --index "${SLURM_ARRAY_TASK_ID:-0}" --n_tasks "${SLURM_ARRAY_TASK_COUNT:-1}" \
    --out_root /opt/trained_models_replicas

echo "[$(date)] finished"
