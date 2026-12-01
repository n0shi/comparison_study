#!/bin/bash
#SBATCH --job-name=erc_stage4
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --array=0-32%10
# ERC stage 4, IEMOCAP, two questions after the M3Net runs:
#  tasks 0-24  M3Net with our WavLM layer 17 in place of openSMILE (src/erc_m3net.py
#              --audio wavlm): ours x full / nogru / noctx / none, paper x full, seeds 0-4
#              -> runs/erc/iemocap_litwavlm17_iemocap[_test]/M3Net*
#  tasks 25-32 our C1 / C2 / C5 / W2 (openSMILE, as v1) with M3Net's training recipe
#              (lr 1e-4, batch 16, 80 epochs, no early stopping, 1 / frequency class
#              weights, weight decay 3e-5), on valid and on test, tag _m3train
#              -> runs/erc/iemocap_lit_iemocap[_test]/<A>_m3train
# Submit from the package root:
#     SMOKE=1 sbatch --array=0,20,25 --time=0:20:00 cluster/erc_stage4.slurm
#     sbatch cluster/erc_stage4.slurm
CONFIGS=()
for V in full nogru noctx none; do
    for S in 0 1 2 3 4; do CONFIGS+=("m3net ours $V $S"); done
done
for S in 0 1 2 3 4; do CONFIGS+=("m3net paper full $S"); done
for T in valid test; do
    for A in C1 C2 C5 W2; do CONFIGS+=("ours $T $A -"); done
done
[ "${#CONFIGS[@]}" = 33 ] || { echo "expected 33 configs, got ${#CONFIGS[@]}"; exit 1; }
read -r KIND X Y Z <<< "${CONFIGS[${SLURM_ARRAY_TASK_ID}]}"
echo "task ${SLURM_ARRAY_TASK_ID}: $KIND $X $Y $Z"

export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
RECIPE="--lr 1e-4 --batch 16 --epochs 80 --patience 80 --weight_decay 3e-5 --class_weight inv --tag _m3train"
if [ "$KIND" = m3net ]; then
    if [ -n "${SMOKE:-}" ]; then
        python src/erc_m3net.py --dataset iemocap --audio wavlm --protocol "$X" --variant "$Y" --seed "$Z" --epochs 2 --out_root runs/erc_smoke
    else
        python src/erc_m3net.py --dataset iemocap --audio wavlm --protocol "$X" --variant "$Y" --seed "$Z"
    fi
else
    TEST=""
    [ "$X" = test ] && TEST="--test"
    if [ -n "${SMOKE:-}" ]; then
        python src/erc_train.py --features lit --dataset iemocap --approach "$Y" $RECIPE $TEST --seeds 0 --epochs 3 --out_root runs/erc_smoke
    else
        python src/erc_train.py --features lit --dataset iemocap --approach "$Y" $RECIPE $TEST
    fi
fi
