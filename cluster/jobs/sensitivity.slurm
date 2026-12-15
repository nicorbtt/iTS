#!/bin/bash
#SBATCH --job-name=sensitivity
#SBATCH --output=__RUN_DIR__/logs/%x_%A_%a.out
#SBATCH --error=__RUN_DIR__/logs/%x_%A_%a.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --array=0-23
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --gres=mps:50
#SBATCH --time=08:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# Hyperparameter sensitivity, the four small data sets: one factor at a time around the
# paper's defaults (base, context, width, depth, lr, batch, dropout, patience) for the five
# architectures of Table 3 (tide, dlinear, feedforward, deepAR, patchTST), the NegBin head,
# seeds 0-2. M5 is a separate array, cluster/jobs/sensitivity_m5.slurm; the two write
# disjoint folders of the same tree, so submit both.
#
#     Auto, carparts, RAF, UCI   full grid, 3 seeds   813 runs   ~68 GPU-h
#     24 tasks x ~2.8 h          longest single run ~0.4 h
#
# Run cluster/jobs/sensitivity_smoke.slurm once first. Runs land in
# trained_models_sensitivity/, never in trained_models/: results.ipynb and
# model_comparison.run_table aggregate every run under their root.
#
# Resumable: a cell whose folder holds a metrics.json at that seed is skipped, and a run
# that fails is reported while the shard goes on. Resubmit the same run id if tasks die.
#
# Afterwards:
#   cluster/fetch.sh trained_models_sensitivity
#   python rebuttal/sensitivity.py --list --preset full --datasets Auto carparts RAF UCI --seeds 0 1 2
#   python rebuttal/sensitivity_report.py

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="trained_models_sensitivity:/opt/trained_models_sensitivity"
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

# Shard i takes cells i, i+N, i+2N, ... of the cost-sorted grid. N follows --array, so
# changing --array above is enough.
N_SHARDS=${SLURM_ARRAY_TASK_COUNT:-24}
SHARD=${SLURM_ARRAY_TASK_ID:-0}

# Deep global models: GPU, and no --cpu flag.
its_exec python3 rebuttal/sensitivity.py \
    --shard "$SHARD" --n_shards "$N_SHARDS" \
    --preset full --datasets Auto carparts RAF UCI --seeds 0 1 2 \
    --head negbin --out_root /opt/trained_models_sensitivity

echo "[$(date)] shard ${SHARD} finished"
