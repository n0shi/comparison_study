#!/bin/bash
#SBATCH --job-name=erc_ours_v
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --array=0-11%10
# Our IEMOCAP track, two more questions (erc_results.md, "Faces and the hybrid:
# rules"). Fine-tuned text + WavLM layer 17, 5 seeds.
#   MODE=dev (default), leave one session out on sessions 1-4:
#     0-7   C0 C5 C1 C1_rep C2 C3 W2 W2nospk with the faces (--visual face)
#     8-11  C1 C2 C3 W2 with a BiGRU before the graph (--pre_gru, tag _gru)
#   MODE=test, only what the rules let through, e.g.
#     MODE=test sbatch --array=0-7 cluster/erc_ours_v.slurm      # faces
#     MODE=test sbatch --array=8-11 cluster/erc_ours_v.slurm     # hybrid
# Submit from the package root:
#     SMOKE=1 sbatch --array=6,11 --time=0:20:00 cluster/erc_ours_v.slurm
#     sbatch cluster/erc_ours_v.slurm
CONFIGS=("C0 --visual face" "C5 --visual face" "C1 --visual face" "C1 --visual face --seeds 5 6 7 8 9 --tag _rep"
         "C2 --visual face" "C3 --visual face" "W2 --visual face" "W2nospk --visual face"
         "C1 --pre_gru --tag _gru" "C2 --pre_gru --tag _gru" "C3 --pre_gru --tag _gru" "W2 --pre_gru --tag _gru")
[ "${#CONFIGS[@]}" = 12 ] || { echo "expected 12 configs, got ${#CONFIGS[@]}"; exit 1; }
MODE=${MODE:-dev}
read -r A REST <<< "${CONFIGS[${SLURM_ARRAY_TASK_ID}]}"
TEST=""
[ "$MODE" = test ] && TEST="--test"
echo "task ${SLURM_ARRAY_TASK_ID} ($MODE): $A $REST $TEST"

export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
COMMON="--features ours --setup six --text robertaft --audio wavlm --wavlm_layer 17"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_train.py --approach "$A" $COMMON $REST $TEST --seeds 0 --epochs 3 --out_root runs/erc_smoke
else
    python src/erc_train.py --approach "$A" $COMMON $REST $TEST
fi
