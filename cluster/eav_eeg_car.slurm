#!/bin/bash
#SBATCH --job-name=eav_eeg_car
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=2:00:00
# EAV EEG differential entropy with the average reference (src/eav_eeg_features.py),
# the variant compared with the release's mastoid reference. Submit from the
# package root:
#     sbatch cluster/eav_eeg_car.slurm
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export OMP_NUM_THREADS=8
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python -u src/eav_eeg_features.py --no_cbramod --reference average --out outputs/eav/features/eeg_car
