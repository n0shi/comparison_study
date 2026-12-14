#!/bin/bash
#SBATCH --job-name=concepts
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2:00:00
# Names of the themes (B4) and relation types of the links each dialogue model uses
# (src/concept_labels.py). prepare + summary in exist_vt (scikit-learn), label in the vLLM env.
#     sbatch cluster/concept_labels.slurm
#     WHAT="iemocap:pairs meld:pairs" sbatch cluster/concept_labels.slurm    # after new views
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin/python
VPY=/mnt/project/perun2601420/envs/exist_vllm011/bin/python
export LD_PRELOAD=/mnt/home/rupyke723/miniconda3/envs/exist_vt/lib/libstdc++.so.6
export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
export HF_HUB_OFFLINE=1
for T in ${WHAT:-exist:themes iemocap:themes meld:themes iemocap:pairs meld:pairs}; do
    D=${T%%:*}; W=${T##*:}
    LD_PRELOAD= "$PY" src/concept_labels.py prepare --dataset "$D" --what "$W"
    "$VPY" src/concept_labels.py label --jobs "outputs/concepts/${D}_${W}_jobs.jsonl"
    LD_PRELOAD= "$PY" src/concept_labels.py summary --dataset "$D" --what "$W"
done
