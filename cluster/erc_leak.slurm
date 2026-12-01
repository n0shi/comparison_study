#!/bin/bash
#SBATCH --job-name=erc_leak
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --array=0-8
# Two checks of the our-track result (erc_results.md, "The leak control and the
# seed replica: plan"), test only, nothing chosen.
#   STEP=encode (array 0): roberta-large fine-tuned on sessions 1-4 (as --held 5),
#             every utterance encoded -> outputs/erc/feat_robertains.h5 (in-sample for 1-4)
#   STEP=train (array 0-8):
#     0-6  C1 C1_rep C2 C3 C5 W2 W2nospk on test with the in-sample text (--text robertains)
#     7-8  W2 and C5 on test with the out-of-fold text, seeds 5-9 (tag _rep)
# Submit from the package root:
#     E=$(STEP=encode sbatch --parsable --array=0 cluster/erc_leak.slurm)
#     STEP=train sbatch --dependency=afterok:$E cluster/erc_leak.slurm
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
export HF_HUB_OFFLINE=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [ "${STEP:-}" = encode ]; then
    python src/erc_text_finetune.py --held 5 --encode_all --out_dir outputs/erc/ft_roberta_ins
    exit 0
fi
[ "${STEP:-}" = train ] || { echo "STEP=encode or STEP=train"; exit 1; }
CONFIGS=("C1 --text robertains" "C1 --text robertains --seeds 5 6 7 8 9 --tag _rep" "C2 --text robertains"
         "C3 --text robertains" "C5 --text robertains" "W2 --text robertains" "W2nospk --text robertains"
         "W2 --text robertaft --seeds 5 6 7 8 9 --tag _rep" "C5 --text robertaft --seeds 5 6 7 8 9 --tag _rep")
[ "${#CONFIGS[@]}" = 9 ] || { echo "expected 9 configs, got ${#CONFIGS[@]}"; exit 1; }
read -r A REST <<< "${CONFIGS[${SLURM_ARRAY_TASK_ID}]}"
echo "task ${SLURM_ARRAY_TASK_ID}: $A $REST"
python src/erc_train.py --approach "$A" --features ours --setup six --audio wavlm --wavlm_layer 17 $REST --test
