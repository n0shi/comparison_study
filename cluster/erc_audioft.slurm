#!/bin/bash
#SBATCH --job-name=erc_audioft
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --array=1-5
# Our own IEMOCAP track: WavLM-large fine-tuned out of fold by session
# (src/erc_audio_finetune.py); task k encodes session k with a model that did not
# see it. Needs microsoft/wavlm-large in the HF cache (see erc_features.slurm).
# Submit from the package root:
#     SMOKE=1 sbatch --array=1 --time=0:30:00 cluster/erc_audioft.slurm   # 64 utterances, 1 epoch
#     sbatch cluster/erc_audioft.slurm
# then (login node): python src/erc_audio_finetune.py --merge
# Second run (the first, 4 epochs, was still improving at its last epoch):
#     EXTRA="--epochs 15 --lr 5e-5 --out_dir outputs/erc/ft_wavlm15" sbatch cluster/erc_audioft.slurm
#     python src/erc_audio_finetune.py --merge --out_dir outputs/erc/ft_wavlm15
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
export HF_HUB_OFFLINE=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_audio_finetune.py --held "$SLURM_ARRAY_TASK_ID" --epochs 1 --max_train 64 --out_dir outputs/erc/ft_smoke_wavlm
else
    python src/erc_audio_finetune.py --held "$SLURM_ARRAY_TASK_ID" ${EXTRA:-}
fi
