#!/bin/bash
#SBATCH --job-name=erc_c0x_ctx
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --array=0-3
# Context on top of C0x (erc_results.md, "C0x: results and the context step"):
# C1 C2 C5 W2 with the C0x (t a) utterance vector as the node feature
# (outputs/erc/feat_c0xta.h5 from erc_c0x.py --merge_emb), each with the trial
# chosen on dev for our track (outputs/erc/tune_chosen.txt), seeds 0-9, test.
# Submit from the package root:
#     sbatch cluster/erc_c0x_ctx.slurm
# The 10 trials, as in cluster/erc_tune.slurm.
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
APPROACHES=(C1 C2 C5 W2)
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
A=${APPROACHES[${SLURM_ARRAY_TASK_ID}]}
K=$(awk -v a="$A" '$1 == a {print $2}' outputs/erc/tune_chosen.txt)
[ -n "$K" ] || { echo "no chosen trial for $A"; exit 1; }
echo "$A trial $K: ${TRIALS[$K]} on C0x (t a) vectors"
python src/erc_train.py --approach "$A" --features ours --setup six --text c0xta --audio none \
    ${TRIALS[$K]} --seeds 0 1 2 3 4 5 6 7 8 9 --tag _tuned --test
