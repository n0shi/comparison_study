#!/bin/bash
#SBATCH --job-name=eav_c1_in
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --array=0-2
# The EEG input, chosen on the validation cells with C1 (eav_results.md): DE, DE
# with the average reference, CBraMod; default settings, 30 folds, seeds 42-46.
# Submit from the package root:
#     sbatch cluster/eav_c1_inputs.slurm
#     SEEDS="45 46" sbatch cluster/eav_c1_inputs.slurm   # only some seeds
# then: python src/eav_select.py C1_eeg C1_eeg_car C1_cbramod
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export OMP_NUM_THREADS=8
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
E=(eeg eeg_car cbramod)
EEG=${E[$SLURM_ARRAY_TASK_ID]}
python -u src/eav_train.py --approach C1 --eeg "$EEG" --seeds ${SEEDS:-42 43 44 45 46} --tag "_$EEG"
