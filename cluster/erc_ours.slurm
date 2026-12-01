#!/bin/bash
#SBATCH --job-name=erc_ours
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --array=0-14%10
# Our own IEMOCAP track (erc_results.md, "Our IEMOCAP track: plan"): text =
# roberta-large fine-tuned out of fold by session (feat_robertaft.h5), audio =
# WavLM layer 17; no visual. 5 seeds each.
#   MODE=dev  (default) leave-one-session-out on sessions 1-4, tasks 0-14:
#             0-7   C0 C5 C1 C1_rep C2 C3 W2 W2nospk
#             8-11  C1 C5 C3 W2 with --target soft (_soft)
#             12-14 C1 C5 W2 on text only (_mt; diagnostic)
#   MODE=test train on sessions 1-4, evaluate session 5, tasks 0-7 only,
#             with the setting chosen on dev in EXTRA (e.g. EXTRA="--target soft")
# Submit from the package root:
#     SMOKE=1 sbatch --array=6 --time=0:20:00 cluster/erc_ours.slurm
#     sbatch cluster/erc_ours.slurm
#     MODE=test EXTRA="" sbatch --array=0-7 cluster/erc_ours.slurm
# Fine-tuned WavLM (erc_audio_finetune.py) in place of layer 17: AUDIO=wavlmft (tasks 0-7)
# then: python src/erc_report.py --runs runs/erc/iemocap_ours_robertaft_wavlm17_six --utts outputs/erc/iemocap_utterances.csv
CONFIGS=("C0" "C5" "C1" "C1 --seeds 5 6 7 8 9 --tag _rep" "C2" "C3" "W2" "W2nospk"
         "C1 --target soft --tag _soft" "C5 --target soft --tag _soft" "C3 --target soft --tag _soft" "W2 --target soft --tag _soft"
         "C1 --mods t --tag _mt" "C5 --mods t --tag _mt" "W2 --mods t --tag _mt")
[ "${#CONFIGS[@]}" = 15 ] || { echo "expected 15 configs, got ${#CONFIGS[@]}"; exit 1; }
MODE=${MODE:-dev}
if [ "$MODE" = test ] && [ "${SLURM_ARRAY_TASK_ID}" -gt 7 ]; then echo "test runs tasks 0-7 only"; exit 1; fi
read -r A REST <<< "${CONFIGS[${SLURM_ARRAY_TASK_ID}]}"
TEST=""
[ "$MODE" = test ] && TEST="--test ${EXTRA:-}"
echo "task ${SLURM_ARRAY_TASK_ID} ($MODE): $A $REST $TEST"

export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
COMMON="--features ours --setup six --text robertaft --audio ${AUDIO:-wavlm} --wavlm_layer 17"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_train.py --approach "$A" $COMMON $REST $TEST --seeds 0 --epochs 3 --out_root runs/erc_smoke
else
    python src/erc_train.py --approach "$A" $COMMON $REST $TEST
fi
