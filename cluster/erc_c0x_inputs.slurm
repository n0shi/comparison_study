#!/bin/bash
#SBATCH --job-name=erc_c0x_in
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --array=1-5
# C0x inputs (src/erc_c0x_inputs.py), one session per task: 16 JPEG frames of the
# speaker's half and WavLM-large layer-17 tokens per utterance. Needs
# microsoft/wavlm-large in the HF cache.
# Submit from the package root:
#     SMOKE=1 sbatch --array=1 --time=0:20:00 cluster/erc_c0x_inputs.slurm   # 1 dialogue
#     sbatch cluster/erc_c0x_inputs.slurm
#     DATASET=meld sbatch --array=1-7 cluster/erc_c0x_inputs.slurm   # MELD clips, WavLM layer 16
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
export HF_HUB_OFFLINE=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_c0x_inputs.py --session "$SLURM_ARRAY_TASK_ID" --max_dialogs 1 --out_dir outputs/erc/c0x_inputs_smoke
elif [ "${DATASET:-iemocap}" = meld ]; then
    python src/erc_c0x_inputs.py --dataset meld --layer "$(cat outputs/erc/meld/wavlm_layer.txt)" \
        --session "$SLURM_ARRAY_TASK_ID"
else
    python src/erc_c0x_inputs.py --session "$SLURM_ARRAY_TASK_ID"
fi
