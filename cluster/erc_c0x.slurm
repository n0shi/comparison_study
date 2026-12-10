#!/bin/bash
#SBATCH --job-name=erc_c0x
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --array=0-14%8
# C0x = the part-1 (EXIST) cross-attention model on IEMOCAP (src/erc_c0x.py),
# trained on sessions 1-4, session 5 predicted once (erc_results.md, "C0x: plan").
#   tasks 0-4   t a v  (transcript, WavLM tokens, VideoMAE)   seeds 0-4
#   tasks 5-9   t a                                           seeds 0-4
#   tasks 10-14 t v    (part 1's streams that exist here)     seeds 0-4
# Needs outputs/erc/c0x_inputs (cluster/erc_c0x_inputs.slurm) and
# FacebookAI/xlm-roberta-large, MCG-NJU/videomae-base in the HF cache.
# Submit from the package root:
#     SMOKE=1 sbatch --array=0 --time=1:00:00 cluster/erc_c0x.slurm   # 3 epochs, 64 utterances, tag _smoke
#     sbatch cluster/erc_c0x.slurm
#     MODE=held sbatch --array=1-4 cluster/erc_c0x.slurm    # t a, seed 0, held session = task id:
#                                                           # out-of-fold vectors for erc_c0x.py --merge_emb
# MELD (DATASET=meld; inputs from DATASET=meld erc_c0x_inputs.slurm): tasks 0-9 = t a v / t a,
# seeds 0-4; MODE=held --array=1-5 (the five training folds):
#     DATASET=meld sbatch --array=0-9 cluster/erc_c0x.slurm
#     DATASET=meld MODE=held sbatch --array=1-5 cluster/erc_c0x.slurm
PART1_ROOT=/mnt/project/perun2601420/vlm_quad/vlm_quad
VARIANTS=("t a v" "t a" "t v")
V=${VARIANTS[$((SLURM_ARRAY_TASK_ID / 5))]}
SEED=$((SLURM_ARRAY_TASK_ID % 5))
if [ "${MODE:-}" = held ]; then
    export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
    export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
    export HF_HUB_OFFLINE=1
    set -euo pipefail
    cd "$SLURM_SUBMIT_DIR"
    echo "held session ${SLURM_ARRAY_TASK_ID}: mods t a, seed 0"
    exec python src/erc_c0x.py --part1-root "$PART1_ROOT" --dataset "${DATASET:-iemocap}" --mods t a \
        --held "$SLURM_ARRAY_TASK_ID" --seeds 0 --save_emb
fi
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
export HF_HUB_OFFLINE=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "task ${SLURM_ARRAY_TASK_ID}: mods ${V}, seed ${SEED}"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_c0x.py --part1-root "$PART1_ROOT" --mods $V --test --seeds "$SEED" \
        --epochs 3 --max_train 64 --tag _smoke --save_emb
else
    python src/erc_c0x.py --part1-root "$PART1_ROOT" --dataset "${DATASET:-iemocap}" --mods $V --test \
        --seeds "$SEED" --save_emb
fi
