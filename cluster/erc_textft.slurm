#!/bin/bash
#SBATCH --job-name=erc_textft
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --array=1-5
# Our own IEMOCAP track: roberta-large fine-tuned out of fold by session
# (src/erc_text_finetune.py); task k encodes session k with a model that did not
# see it. Needs roberta-large in the HF cache (see erc_features.slurm).
# Submit from the package root:
#     SMOKE=1 sbatch --array=1 --time=0:20:00 cluster/erc_textft.slurm   # 1 epoch, outputs/erc/ft_smoke
#     sbatch cluster/erc_textft.slurm
# then (login node): python src/erc_text_finetune.py --merge
# CONTEXT=1: past, future and speaker names (EmoBERTa's input, --context both, 512 tokens)
#     CONTEXT=1 sbatch cluster/erc_textft.slurm
# then: python src/erc_text_finetune.py --merge --out_dir outputs/erc/ft_roberta_ctx --feat_name robertactx
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
export HF_HUB_OFFLINE=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_text_finetune.py --held "$SLURM_ARRAY_TASK_ID" --epochs 1 --out_dir outputs/erc/ft_smoke
elif [ -n "${CONTEXT:-}" ]; then
    python src/erc_text_finetune.py --held "$SLURM_ARRAY_TASK_ID" --context both --max_len 512 \
        --out_dir outputs/erc/ft_roberta_ctx
else
    python src/erc_text_finetune.py --held "$SLURM_ARRAY_TASK_ID"
fi
