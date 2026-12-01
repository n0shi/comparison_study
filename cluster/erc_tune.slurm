#!/bin/bash
#SBATCH --job-name=erc_tune
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --array=0-49%10
# Tuning on our IEMOCAP track (erc_results.md, "Tuning: rules"): fine-tuned text +
# WavLM layer 17, hard labels. The same 10 trials (t0 = the settings used so far,
# t1-t9 drawn once with numpy seed 2026 from the grid in the rules) for each of
# C1 C2 C3 C5 W2.
#   MODE=dev  (default) tasks 0-49 = approach (C1 C2 C3 C5 W2) x trial (0-9):
#             leave one session out on sessions 1-4, seeds 0 1 2, folder <A>_t<k>
#   MODE=test tasks 0-4 = C1 C2 C3 C5 W2 with the trial chosen on dev
#             (outputs/erc/tune_chosen.txt from src/erc_tune_select.py), seeds 0-9,
#             folder <A>_tuned in the _test runs
# Submit from the package root:
#     sbatch cluster/erc_tune.slurm
#     python src/erc_tune_select.py
#     MODE=test sbatch --array=0-4 cluster/erc_tune.slurm
#     MODE=leak sbatch --array=0-4 cluster/erc_tune.slurm   # tuned settings, in-sample text
TRIALS=(
"--hidden 256 --layers 2 --dropout 0.3 --feat_dropout 0.2 --lr 0.001 --batch 8 --weight_decay 0.01"
"--hidden 512 --layers 1 --dropout 0.1 --feat_dropout 0.2 --lr 0.001 --batch 8 --weight_decay 0.01"
"--hidden 256 --layers 2 --dropout 0.3 --feat_dropout 0.4 --lr 0.003 --batch 16 --weight_decay 0.1"
"--hidden 512 --layers 1 --dropout 0.5 --feat_dropout 0.2 --lr 0.0003 --batch 4 --weight_decay 0.01"
"--hidden 512 --layers 3 --dropout 0.5 --feat_dropout 0.0 --lr 0.001 --batch 8 --weight_decay 0.1"
"--hidden 128 --layers 2 --dropout 0.3 --feat_dropout 0.4 --lr 0.001 --batch 8 --weight_decay 0.01"
"--hidden 256 --layers 1 --dropout 0.1 --feat_dropout 0.0 --lr 0.0003 --batch 16 --weight_decay 0.1"
"--hidden 128 --layers 2 --dropout 0.1 --feat_dropout 0.2 --lr 0.003 --batch 4 --weight_decay 0.01"
"--hidden 256 --layers 3 --dropout 0.3 --feat_dropout 0.0 --lr 0.0003 --batch 8 --weight_decay 0.1"
"--hidden 128 --layers 2 --dropout 0.3 --feat_dropout 0.0 --lr 0.003 --batch 4 --weight_decay 0.1"
)
APPROACHES=(C1 C2 C3 C5 W2)
[ "${#TRIALS[@]}" = 10 ] || { echo "expected 10 trials"; exit 1; }
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
COMMON="--features ours --setup six --text robertaft --audio wavlm --wavlm_layer 17"
if [ "${MODE:-dev}" = test ] || [ "${MODE:-dev}" = leak ]; then
    A=${APPROACHES[${SLURM_ARRAY_TASK_ID}]}
    K=$(awk -v a="$A" '$1 == a {print $2}' outputs/erc/tune_chosen.txt)
    [ -n "$K" ] || { echo "no chosen trial for $A"; exit 1; }
    # MODE=leak: the same tuned settings with the in-sample text (feat_robertains.h5), the leak control
    [ "$MODE" = leak ] && COMMON="${COMMON/--text robertaft/--text robertains}"
    echo "$MODE: $A trial $K: ${TRIALS[$K]} ($COMMON)"
    python src/erc_train.py --approach "$A" $COMMON ${TRIALS[$K]} --seeds 0 1 2 3 4 5 6 7 8 9 --tag _tuned --test
else
    A=${APPROACHES[$((SLURM_ARRAY_TASK_ID / 10))]}
    K=$((SLURM_ARRAY_TASK_ID % 10))
    echo "dev: $A trial $K: ${TRIALS[$K]}"
    python src/erc_train.py --approach "$A" $COMMON ${TRIALS[$K]} --seeds 0 1 2 --tag "_t$K"
fi
