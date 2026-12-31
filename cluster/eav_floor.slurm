#!/bin/bash
#SBATCH --job-name=eav_floor
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
# EAV folds (src/eav_splits.py) and floor (src/eav_floor.py): logistic regression
# per feature set, protocol and zero point. Needs the transcripts and features.
#     sbatch cluster/eav_floor.slurm
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export OMP_NUM_THREADS=4
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python -u src/eav_splits.py
python -u -W ignore src/eav_floor.py
