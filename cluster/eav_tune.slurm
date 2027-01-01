#!/bin/bash
#SBATCH --job-name=eav_tune
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --array=0-5
# Per-fold tuning and 5 seeds of one approach (src/eav_tune.py); task k does
# folds 5k .. 5k+4 (subject group k). Resumable: submit again if a task times
# out. Submit from the package root:
#     APPROACH=W2 sbatch cluster/eav_tune.slurm
# Noise floor (after the tuned run):
#     APPROACH=C1 EXTRA=--replica sbatch cluster/eav_tune.slurm
# Variants: EXTRA="--only eeg --ablate", "--protocol p2", "--zero subject", ...
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export OMP_NUM_THREADS=8
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
K=$SLURM_ARRAY_TASK_ID
python -u src/eav_tune.py --approach "$APPROACH" --folds $(seq $((5*K)) $((5*K+4))) ${EXTRA:-}
