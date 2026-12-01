#!/bin/bash
#SBATCH --job-name=erc_reps
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --array=0-6
# Seed replicas on test (seeds 5-9, tag _rep), so every main approach has two
# five-seed sets and its own seed floor (erc_results.md, finding 41). Nothing is
# chosen from them.
#   0-2  our track (fine-tuned text, WavLM layer 17): C2 C3 W2nospk
#   3-6  the literature's features (v1): W2 C5 C2 C3
CONFIGS=("ours C2" "ours C3" "ours W2nospk" "lit W2" "lit C5" "lit C2" "lit C3")
read -r T A <<< "${CONFIGS[${SLURM_ARRAY_TASK_ID}]}"
echo "task ${SLURM_ARRAY_TASK_ID}: $T $A"
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [ "$T" = ours ]; then
    python src/erc_train.py --approach "$A" --features ours --setup six --text robertaft --audio wavlm --wavlm_layer 17 \
        --seeds 5 6 7 8 9 --tag _rep --test
else
    python src/erc_train.py --approach "$A" --features lit --dataset iemocap --seeds 5 6 7 8 9 --tag _rep --test
fi
