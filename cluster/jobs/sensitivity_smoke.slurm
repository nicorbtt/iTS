#!/bin/bash
#SBATCH --job-name=sens-smoke
#SBATCH --output=__RUN_DIR__/logs/%x_%j.out
#SBATCH --error=__RUN_DIR__/logs/%x_%j.err
#SBATCH --chdir=__ITS_ROOT__
#SBATCH --nodes=1
#SBATCH -n1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --gres=mps:50
#SBATCH --time=02:00:00
#SBATCH --mail-user=__MAIL_USER__
#SBATCH --mail-type=END,FAIL

# Smoke test for the hyperparameter sensitivity study: TiDE on carparts, the width factor
# only, 3 seeds. Six runs, ~15 minutes. Run this once before the two arrays.
# (slurm/sensitivity_smoke.slurm ported to the cluster/ layout.)
#
# What to check when it finishes:
#   ls trained_models_sensitivity/
#   -> six folders named tide__carparts__negbin__mean-demand__sens-width-{narrow,wide}__<ts>
#   each holding metrics.json, forecasts/ and an experiment.json whose "tag" field reads
#   sens-width-narrow or sens-width-wide, and whose "seed" is 0, 1 or 2.
#
# See rebuttal/SENSITIVITY.md for the design, rebuttal/sensitivity.py for the grid.

ITS_ROOT=__ITS_ROOT__
ITS_RUN_DIR=__RUN_DIR__
ITS_SINGULARITY=__SINGULARITY__
ITS_EXTRA_BINDS="trained_models_sensitivity:/opt/trained_models_sensitivity"
source "$ITS_RUN_DIR/runtime.sh"

its_provenance

its_exec python3 rebuttal/sensitivity.py \
    --models tide --datasets carparts --factors width --seeds 0 1 2 \
    --head negbin --out_root /opt/trained_models_sensitivity

echo "[$(date)] finished"
