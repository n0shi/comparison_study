#!/bin/bash
#SBATCH --job-name=eav_prosody
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --array=0-5
# EAV wordless audio features (src/eav_prosody.py); task k does subjects
# 7k+1 .. 7k+7. Submit from the package root:
#     SUBJ=1-1 sbatch --array=0 --time=0:20:00 cluster/eav_prosody.slurm   # smoke
#     sbatch cluster/eav_prosody.slurm
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export OMP_NUM_THREADS=4
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
K=$SLURM_ARRAY_TASK_ID
python src/eav_prosody.py --subjects "${SUBJ:-$((7*K+1))-$((7*K+7))}"
