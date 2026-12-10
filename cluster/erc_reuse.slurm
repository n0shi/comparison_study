#!/bin/bash
#SBATCH --job-name=erc_reuse
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
# The searched trials, unchanged, with other inputs (src/erc_search.py --reuse;
# erc_results.md, "MoCap as a modality, and a contextual text encoder for MELD: plan").
# One task per line "approach|erc_train.py arguments|tag suffix|dev, test or both".
#     LIST=mocap_dev sbatch --array=0-1 cluster/erc_reuse.slurm
#     LIST=mocap_test MOCAP=stat sbatch --array=0-16 cluster/erc_reuse.slurm   # MOCAP = dev's choice
#     LIST=meld_ctx sbatch --array=0-3 cluster/erc_reuse.slurm
#     LIST=iemocap_ctx N_SEEDS=5 sbatch --array=0-3 cluster/erc_reuse.slurm
#     LIST=meld_c0x N_SEEDS=5 sbatch --array=0-3 cluster/erc_reuse.slurm
# N_SEEDS: test seeds 0..N-1 (default 10)
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
case "${LIST:-}" in
mocap_dev)
    DATASET=iemocap
    CONFIGS=("W2|--mocap stat --mods t a m|_mtam|dev" "W2|--mocap tcn --mods t a m|_mtam|dev") ;;
mocap_test)
    DATASET=iemocap
    M=${MOCAP:?MOCAP = the vector dev chose, stat or tcn}
    CONFIGS=()
    for A in C1 C5 W2 B1; do CONFIGS+=("$A|--mocap $M --mods t a m|_mtam|test"); done
    for A in C1 W2; do
        for MS in "t" "a" "m" "t m" "a m"; do CONFIGS+=("$A|--mocap $M --mods $MS|_m${MS// /}|test"); done
    done
    for G in face head hand; do CONFIGS+=("W2|--mocap stat$G --mods t a m|_mtam|test"); done ;;
meld_ctx)
    DATASET=meld
    CONFIGS=()
    for A in C1 C5 W2 B4; do CONFIGS+=("$A|--text robertactx|_ctx|both"); done ;;
iemocap_ctx)
    DATASET=iemocap
    CONFIGS=()
    for A in C1 C5 W2 B1; do CONFIGS+=("$A|--text robertactx|_ctx|both"); done ;;
meld_c0x)
    DATASET=meld
    CONFIGS=()
    for A in C1 C2 C5 W2; do CONFIGS+=("$A|--text c0xta --audio none|_c0x|test"); done ;;
*)  echo "LIST must be mocap_dev, mocap_test, meld_ctx, iemocap_ctx or meld_c0x"; exit 1 ;;
esac
IFS="|" read -r A EXTRA SUF WHAT <<< "${CONFIGS[${SLURM_ARRAY_TASK_ID}]}"
case "$DATASET" in iemocap) L=17 ;; meld) L=$(cat outputs/erc/meld/wavlm_layer.txt) ;; esac
echo "task ${SLURM_ARRAY_TASK_ID} of ${#CONFIGS[@]}: $DATASET $A [$EXTRA] $SUF $WHAT"
FLAGS=()
case "$WHAT" in dev) FLAGS=(--dev --no_test) ;; both) FLAGS=(--dev) ;; test) FLAGS=() ;; esac
python src/erc_search.py --dataset "$DATASET" --approach "$A" --wavlm_layer "$L" --reuse --extra "$EXTRA" \
    --suffix "$SUF" --n_test_seeds "${N_SEEDS:-10}" "${FLAGS[@]}"
