#!/bin/bash
#SBATCH --job-name=eav_eeg_feat
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2:00:00
# EAV EEG features (src/eav_eeg_features.py): DE in 6 bands and frozen CBraMod
# embeddings for all 42 subjects. Submit from the package root:
#     SUBJ=1-1 sbatch --time=0:20:00 cluster/eav_eeg_features.slurm   # smoke
#     sbatch cluster/eav_eeg_features.slurm
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export OMP_NUM_THREADS=8
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python src/eav_eeg_features.py --subjects "${SUBJ:-1-42}"
