#!/bin/bash
#SBATCH --job-name=erc_w3b3_search
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --array=0-5
# W3, W3rnd and B3 on the dialogues: the same 16-trial search as every approach, then
# the test once with seeds 0-4 (erc_results.md, "W3 on the dialogues: plan" and
# "B3 on the dialogues: plan").
# Tasks: 0 iemocap W3, 1 iemocap W3rnd, 2 meld W3, 3 meld W3rnd, 4 iemocap B3, 5 meld B3.
# W3 / W3rnd after cluster/erc_w3_edges.slurm; B3 needs nothing new.
#     sbatch cluster/erc_w3_search.slurm
#     SMOKE=1 sbatch --array=4,5 --time=0:30:00 cluster/erc_w3_search.slurm
DS=(iemocap iemocap meld meld iemocap meld)
AP=(W3 W3rnd W3 W3rnd B3 B3)
DATASET=${DS[${SLURM_ARRAY_TASK_ID}]}
A=${AP[${SLURM_ARRAY_TASK_ID}]}
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
case "$DATASET" in
iemocap) L=17 ;;
meld)    L=$(cat outputs/erc/meld/wavlm_layer.txt) ;;
esac
echo "task ${SLURM_ARRAY_TASK_ID}: $DATASET $A, WavLM layer $L"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_train.py --approach "$A" --features ours --dataset "$DATASET" --text robertaft --audio wavlm \
        --wavlm_layer "$L" --seeds 0 --epochs 2 --out_root runs/erc_smoke --test --save_models --tag _stuned
    python src/erc_train.py --approach "$A" --features ours --dataset "$DATASET" --text robertaft --audio wavlm \
        --wavlm_layer "$L" --seeds 0 --out_root runs/erc_smoke --test --tag _stuned --views runs/erc_smoke/views_$DATASET
else
    python src/erc_search.py --dataset "$DATASET" --approach "$A" --wavlm_layer "$L" --n_test_seeds 5
fi
