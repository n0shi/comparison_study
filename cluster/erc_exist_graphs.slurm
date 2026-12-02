#!/bin/bash
#SBATCH --job-name=erc_xg
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --array=0-18
# EXIST's other graphs on our IEMOCAP track (erc_results.md, "EXIST's graphs on
# the dialogues: plan"): fine-tuned text + WavLM layer 17, hard labels, W2's tuned
# trial t3 for every new approach, seeds 0-4, tag _x5.
#   tasks 0-7   dev (leave one session out on sessions 1-4): W1 W4 W5 B1 B1N B4 W2 C1
#   tasks 8-13  test (session 5, once, weights saved for the analysis): W1 W4 W5 B1 B1N B4
#   tasks 14-18 test again for C1 C2 C3 C5 W2 with their own tuned trials (tune_chosen.txt),
#               for the cost log and the saved weights (the results stay those of _tuned)
# Submit from the package root:
#     SMOKE=1 sbatch --array=0,2,3,5 --time=0:30:00 cluster/erc_exist_graphs.slurm   # 2 epochs, seed 0
#     sbatch cluster/erc_exist_graphs.slurm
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
T3=${TRIALS[3]}
TASKS=("dev W1" "dev W4" "dev W5" "dev B1" "dev B1N" "dev B4" "dev W2" "dev C1"
       "test W1" "test W4" "test W5" "test B1" "test B1N" "test B4"
       "cost C1" "cost C2" "cost C3" "cost C5" "cost W2")
read -r MODE A <<< "${TASKS[${SLURM_ARRAY_TASK_ID}]}"
if [ "$MODE" = cost ]; then
    K=$(awk -v a="$A" '$1 == a {print $2}' outputs/erc/tune_chosen.txt)
    [ -n "$K" ] || { echo "no chosen trial for $A"; exit 1; }
    T3=${TRIALS[$K]}
fi
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
COMMON="--features ours --setup six --text robertaft --audio wavlm --wavlm_layer 17 $T3"
echo "task ${SLURM_ARRAY_TASK_ID}: $MODE $A"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_train.py --approach "$A" $COMMON --seeds 0 --epochs 2 --tag _smoke
elif [ "$MODE" = test ] || [ "$MODE" = cost ]; then
    python src/erc_train.py --approach "$A" $COMMON --seeds 0 1 2 3 4 --tag _x5 --test --save_models
else
    python src/erc_train.py --approach "$A" $COMMON --seeds 0 1 2 3 4 --tag _x5
fi
