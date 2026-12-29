#!/bin/bash
#SBATCH --job-name=eav_av_feat
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --array=0-5
# EAV audio (WavLM-large) or face (vit-face-expression) features per second
# (src/eav_av_features.py); task k does subjects 7k+1 .. 7k+7. Needs both models
# in the HF cache. Submit from the package root:
#     MOD=audio SUBJ=1-1 sbatch --array=0 --time=0:20:00 cluster/eav_av_features.slurm   # smoke
#     MOD=audio sbatch cluster/eav_av_features.slurm
#     MOD=face  sbatch cluster/eav_av_features.slurm
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
K=$SLURM_ARRAY_TASK_ID
python src/eav_av_features.py --modality "$MOD" --subjects "${SUBJ:-$((7*K+1))-$((7*K+7))}"
