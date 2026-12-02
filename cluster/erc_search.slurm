#!/bin/bash
#SBATCH --job-name=erc_search
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --array=0-10
# The same random search (16 trials, the loss among the settings) for every approach,
# then 10 seeds on test (src/erc_search.py; erc_results.md, "Search with the loss as a
# setting: rules"). Task = approach: C1 C2 C3 C5 W2 W1 W4 W5 B1 B1N B4.
# Submit from the package root:
#     DATASET=iemocap sbatch cluster/erc_search.slurm
#     DATASET=meld sbatch cluster/erc_search.slurm     # after the MELD features (erc_meld_prep.slurm)
#     SMOKE=1 DATASET=iemocap sbatch --array=6 --time=0:30:00 cluster/erc_search.slurm
APPROACHES=(C1 C2 C3 C5 W2 W1 W4 W5 B1 B1N B4)
A=${APPROACHES[${SLURM_ARRAY_TASK_ID}]}
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
case "${DATASET:-}" in
iemocap) L=17 ;;
meld)    L=$(cat outputs/erc/meld/wavlm_layer.txt) ;;
*)       echo "DATASET must be iemocap or meld"; exit 1 ;;
esac
echo "task ${SLURM_ARRAY_TASK_ID}: $DATASET $A, WavLM layer $L"
if [ -n "${SMOKE:-}" ]; then
    S=(--approach "$A" --features ours --dataset "$DATASET" --text robertaft --audio wavlm --wavlm_layer "$L"
       --seeds 0 --epochs 2 --out_root runs/erc_smoke)
    python src/erc_train.py "${S[@]}" --loss focal --tag _focal
    python src/erc_train.py "${S[@]}" --loss ce_swfc --tag _swfc
    python src/erc_search.py --dataset "$DATASET" --approach "$A" --wavlm_layer "$L" --n_trials 2 --no_test \
        --out_root runs/erc_smoke
else
    python src/erc_search.py --dataset "$DATASET" --approach "$A" --wavlm_layer "$L"
fi
