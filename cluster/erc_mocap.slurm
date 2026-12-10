#!/bin/bash
#SBATCH --job-name=erc_mocap
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --array=1-5
# MoCap as a modality on IEMOCAP (src/erc_mocap.py; erc_results.md, "MoCap as a
# modality, and a contextual text encoder for MELD: plan").
#   MODE=extract  (tasks 1-5) session k -> outputs/erc/mocap/seq_s<k>.h5
#   MODE=features (task 0)    functionals -> feat_mocap_stat*.h5, then the probes
#   MODE=tcn      (tasks 1-5) the temporal conv net, held session k; then MODE=merge (task 0)
# Submit from the package root:
#     E=$(MODE=extract sbatch --parsable cluster/erc_mocap.slurm)
#     MODE=features sbatch --array=0 --dependency=afterok:$E cluster/erc_mocap.slurm
#     T=$(MODE=tcn sbatch --parsable --dependency=afterok:$E cluster/erc_mocap.slurm)
#     MODE=merge sbatch --array=0 --dependency=afterok:$T cluster/erc_mocap.slurm
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
K=${SLURM_ARRAY_TASK_ID}
case "${MODE:-}" in
extract)  python src/erc_mocap.py --extract --session "$K" ;;
features) python src/erc_mocap.py --stats && python src/erc_mocap.py --probe ;;
tcn)      python src/erc_mocap.py --tcn --held "$K" ;;
merge)    python src/erc_mocap.py --merge_tcn ;;
*)        echo "MODE must be extract, features, tcn or merge"; exit 1 ;;
esac
