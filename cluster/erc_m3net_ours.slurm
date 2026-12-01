#!/bin/bash
#SBATCH --job-name=erc_m3o
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --array=0-19%10
# M3Net's own code on our IEMOCAP track's features (src/erc_m3net.py --features ours):
# faces or zeros as its visual input, full model or no context (none), seeds 0-4.
# README settings, epoch chosen on 10 % of the dialogues of sessions 1-4, session 5
# evaluated once (nothing is chosen, so there is no dev stage).
# Submit from the package root:
#     sbatch cluster/erc_m3net_ours.slurm
# then: python src/erc_report.py --runs runs/erc/iemocap_ours_robertaft_wavlm17_six_test --ref W2
CONFIGS=()
for V in face zeros; do
    for VAR in full none; do
        for S in 0 1 2 3 4; do CONFIGS+=("$V $VAR $S"); done
    done
done
[ "${#CONFIGS[@]}" = 20 ] || { echo "expected 20 configs, got ${#CONFIGS[@]}"; exit 1; }
read -r V VAR S <<< "${CONFIGS[${SLURM_ARRAY_TASK_ID}]}"
echo "task ${SLURM_ARRAY_TASK_ID}: visual $V variant $VAR seed $S"

export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python src/erc_m3net.py --dataset iemocap --features ours --protocol ours --visual "$V" --variant "$VAR" --seed "$S"
