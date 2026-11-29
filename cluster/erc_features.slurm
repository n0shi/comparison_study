#!/bin/bash
#SBATCH --job-name=erc_features
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
# ERC extension, step 2: frozen e5 / RoBERTa / WavLM features per IEMOCAP
# utterance (src/erc_iemocap_features.py), then the leave-one-session-out
# probes (src/erc_iemocap_probe.py) for the 6- and 4-class setups.
# Needs outputs/erc/iemocap_utterances.csv (erc_iemocap_parse.py) and the three
# models in the HF cache; compute nodes are offline, so first, on the login node:
#     HF_HOME=/mnt/home/rupyke723/.cache/huggingface $PY -c "from huggingface_hub import snapshot_download as s; [print(s(m)) for m in ('intfloat/multilingual-e5-large', 'roberta-large', 'microsoft/wavlm-large')]"
# Submit from the package root:
#     sbatch cluster/erc_features.slurm
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
export HF_HUB_OFFLINE=1

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python src/erc_iemocap_features.py --stages e5 roberta wavlm
python src/erc_iemocap_probe.py --setup six
python src/erc_iemocap_probe.py --setup four
