#!/bin/bash
#SBATCH --job-name=erc_m3net
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --array=0-49%10
# ERC: M3Net's own code (src/erc_m3net.py; the repo cloned in
# /mnt/project/perun2601420/erc_data/third_party/M3NET), one seed per task.
# Per dataset (IEMOCAP, MELD): protocol "ours" (epoch chosen on valid) for
# full / nogru / noctx / none, and protocol "paper" (epoch chosen on test, as
# their train.py) for full; seeds 0-4 each: 25 tasks per dataset.
# Submit from the package root:
#     SMOKE=1 sbatch --array=0,5,10,15,20,25,30,35,40,45 --time=0:30:00 cluster/erc_m3net.slurm   # 2 epochs, runs/erc_smoke
#     sbatch cluster/erc_m3net.slurm
# then: python src/erc_report.py --runs runs/erc/iemocap_lit_iemocap_test --ref M3Net
CONFIGS=()
for DS in iemocap meld; do
    for V in full nogru noctx none; do
        for S in 0 1 2 3 4; do
            CONFIGS+=("$DS ours $V $S")
        done
    done
    for S in 0 1 2 3 4; do
        CONFIGS+=("$DS paper full $S")
    done
done
[ "${#CONFIGS[@]}" = 50 ] || { echo "expected 50 configs, got ${#CONFIGS[@]}"; exit 1; }
read -r DS P V S <<< "${CONFIGS[${SLURM_ARRAY_TASK_ID}]}"
echo "task ${SLURM_ARRAY_TASK_ID}: $DS $P $V seed $S"

export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_m3net.py --dataset "$DS" --protocol "$P" --variant "$V" --seed "$S" --epochs 2 --out_root runs/erc_smoke
else
    python src/erc_m3net.py --dataset "$DS" --protocol "$P" --variant "$V" --seed "$S"
fi
