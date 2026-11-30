#!/bin/bash
#SBATCH --job-name=erc_stage2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --array=0-17%8
# ERC, stage 2: can the graph learn emotion SHIFTS? (v1's graphs only spread
# the dialogue's mood.) Literature features, VALID split only, 5 seeds each;
# folders next to v1 in runs/erc/<dataset>_lit_<dataset>/.
#   _diff     --msg gat+diff: EdgeConv message MLP([x_i, x_j - x_i]) beside GATv2
#   _aux      --shift_aux 0.5: auxiliary "did the speaker's emotion change" head
#   _diffaux  both
#   _softaux  IEMOCAP: soft labels + the shift head
# Controls: C2 (random edges) gets the same options, C1 / C5 get the shift head:
# a gain counts for the graph only if W2_x beats C2_x and C5_x.
# Submit from the package root:
#     SMOKE=1 sbatch --array=0,2 --time=0:20:00 cluster/erc_stage2.slurm
#     sbatch cluster/erc_stage2.slurm
# then: python src/erc_report.py --runs runs/erc/iemocap_lit_iemocap --ref C2_diff   (etc.)
#       python src/erc_analysis.py --runs runs/erc/meld_lit_meld --dataset meld --extra W2_aux C5_aux ...
CONFIGS=()
for DS in iemocap meld; do
    for A in W2 C2; do
        CONFIGS+=("$DS $A --msg gat+diff --tag _diff")
    done
    for A in C1 C5 W2 C2; do
        CONFIGS+=("$DS $A --shift_aux 0.5 --tag _aux")
    done
    for A in W2 C2; do
        CONFIGS+=("$DS $A --msg gat+diff --shift_aux 0.5 --tag _diffaux")
    done
done
for A in W2 C5; do
    CONFIGS+=("iemocap $A --target soft --shift_aux 0.5 --tag _softaux")
done
[ "${#CONFIGS[@]}" = 18 ] || { echo "expected 18 configs, got ${#CONFIGS[@]}"; exit 1; }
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
