#!/bin/bash
#SBATCH --job-name=erc_ours_st
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --array=0-19%10
# The literature-feature stages repeated on our own features (fine-tuned text,
# WavLM layer 17), DEV ONLY (leave one session out on sessions 1-4), 5 seeds,
# descriptive: nothing here is run on test. Folders next to the main runs in
# runs/erc/iemocap_ours_robertaft_wavlm17_six/.
#   0-7    window: W2 / W2nospk with window 1, 2, 5, 20 (_w<k>)
#   8-15   shifts (stage 2): W2 / C2 _diff, C1 / C5 / W2 / C2 _aux, W2 / C2 _diffaux
#   16-19  M3Net's training recipe: C1 / C2 / C5 / W2 _m3train
# Submit from the package root:
#     SMOKE=1 sbatch --array=8 --time=0:20:00 cluster/erc_ours_stages.slurm
#     sbatch cluster/erc_ours_stages.slurm
CONFIGS=()
for A in W2 W2nospk; do for W in 1 2 5 20; do CONFIGS+=("$A --window $W --tag _w$W"); done; done
CONFIGS+=("W2 --msg gat+diff --tag _diff" "C2 --msg gat+diff --tag _diff")
for A in C1 C5 W2 C2; do CONFIGS+=("$A --shift_aux 0.5 --tag _aux"); done
CONFIGS+=("W2 --msg gat+diff --shift_aux 0.5 --tag _diffaux" "C2 --msg gat+diff --shift_aux 0.5 --tag _diffaux")
for A in C1 C2 C5 W2; do
    CONFIGS+=("$A --lr 1e-4 --batch 16 --epochs 80 --patience 80 --weight_decay 3e-5 --class_weight inv --tag _m3train")
done
[ "${#CONFIGS[@]}" = 20 ] || { echo "expected 20 configs, got ${#CONFIGS[@]}"; exit 1; }
read -r A REST <<< "${CONFIGS[${SLURM_ARRAY_TASK_ID}]}"
echo "task ${SLURM_ARRAY_TASK_ID}: $A $REST"

export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
COMMON="--features ours --setup six --text robertaft --audio wavlm --wavlm_layer 17"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_train.py --approach "$A" $COMMON $REST --seeds 0 --epochs 3 --out_root runs/erc_smoke
else
    python src/erc_train.py --approach "$A" $COMMON $REST
fi
