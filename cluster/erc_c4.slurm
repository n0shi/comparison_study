#!/bin/bash
#SBATCH --job-name=erc_c4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
# C4, EXIST's kNN vote, no network (src/erc_c4.py), on both datasets: k and the
# prior weight chosen on dev, the test predicted once.
#     sbatch cluster/erc_c4.slurm
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python src/erc_c4.py --dataset iemocap --text robertaft --wavlm_layer 17
python src/erc_c4.py --dataset meld --text robertaft --wavlm_layer "$(cat outputs/erc/meld/wavlm_layer.txt)"
