#!/bin/bash
#SBATCH --job-name=erc_faces
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --array=1-5
# Our own IEMOCAP track: speaker's and listener's face features per utterance
# (src/erc_iemocap_faces.py), one session per task. Needs YuNet in
# erc_data/models and trpakov/vit-face-expression in the HF cache.
# Submit from the package root:
#     SMOKE=1 sbatch --array=1 --time=0:30:00 cluster/erc_faces.slurm   # 1 dialogue
#     sbatch cluster/erc_faces.slurm
# then (login node): python src/erc_iemocap_faces.py --merge
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
export HF_HUB_OFFLINE=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_iemocap_faces.py --session "$SLURM_ARRAY_TASK_ID" --max_dialogs 1 --out_dir outputs/erc/faces_smoke
else
    python src/erc_iemocap_faces.py --session "$SLURM_ARRAY_TASK_ID"
fi
