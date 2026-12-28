#!/bin/bash
#SBATCH --job-name=eav_audit
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --array=1-42
# EAV raw-data audit (src/eav_audit.py): task k measures subject k's 200 videos,
# 100 wavs and the EEG file; no model. Needs outputs/eav/eav_trials.csv:
#     python src/eav_parse.py --root /mnt/project/perun2601420/eav_data
#     sbatch cluster/eav_audit.slurm
#     python src/eav_audit.py --merge
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export OMP_NUM_THREADS=4
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python src/eav_audit.py --subject "$SLURM_ARRAY_TASK_ID"
