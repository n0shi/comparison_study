#!/bin/bash
#SBATCH --job-name=erc_stage1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --array=0-31%8
# ERC, stage 1 of the improvements (after the v1 freeze): variants on the
# literature's features, VALID split only (no --test), 5 seeds each. One
# variant per array task; folders <approach><tag> next to the v1 runs in
# runs/erc/<dataset>_lit_<dataset>/, so erc_report.py reads them together.
#   modalities  C1 / C5 / W2 on text only (_mt) and text + audio (_mta); v1 = t a v
#   window      W2 / W2nospk with window 1, 2, 5, 20 (_w<k>); v1 = 10, C3 = all
#   soft        IEMOCAP: C1 / C5 / C3 / W2 trained on the evaluators' soft labels (_soft)
# Submit from the package root:
#     sbatch cluster/erc_stage1.slurm
#     SMOKE=1 sbatch --array=0 --time=0:20:00 cluster/erc_stage1.slurm   # 1 seed, 3 epochs
# then, per dataset (references: C1 for windows, C1_mt / C1_mta for modalities, C1_soft for soft):
#     python src/erc_report.py --runs runs/erc/iemocap_lit_iemocap
#     python src/erc_report.py --runs runs/erc/iemocap_lit_iemocap --ref C1_mt
CONFIGS=()
for DS in iemocap meld; do
    for A in C1 C5 W2; do
        CONFIGS+=("$DS $A --mods t --tag _mt")
        CONFIGS+=("$DS $A --mods t a --tag _mta")
    done
    for A in W2 W2nospk; do
        for W in 1 2 5 20; do
            CONFIGS+=("$DS $A --window $W --tag _w$W")
        done
    done
done
for A in C1 C5 C3 W2; do
    CONFIGS+=("iemocap $A --target soft --tag _soft")
done
[ "${#CONFIGS[@]}" = 32 ] || { echo "expected 32 configs, got ${#CONFIGS[@]}"; exit 1; }
read -r DS A REST <<< "${CONFIGS[${SLURM_ARRAY_TASK_ID}]}"
echo "task ${SLURM_ARRAY_TASK_ID}: $DS $A $REST"

export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_train.py --features lit --dataset "$DS" --approach "$A" $REST --seeds 0 --epochs 3 --out_root runs/erc_smoke
else
    python src/erc_train.py --features lit --dataset "$DS" --approach "$A" $REST
fi
