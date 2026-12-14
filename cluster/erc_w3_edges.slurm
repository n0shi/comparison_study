#!/bin/bash
#SBATCH --job-name=erc_w3_edges
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=8:00:00
# W3 on the dialogues (erc_results.md, "W3 on the dialogues: plan"): Qwen3-VL-30B
# links each turn to the earlier turns it builds on (src/erc_w3_edges.py, text only).
# Submit from the package root:
#     SMOKE=1 sbatch --time=1:00:00 cluster/erc_w3_edges.slurm   # 150 training turns per dataset, aggregates
#     sbatch cluster/erc_w3_edges.slurm                          # every turn of both datasets; resumes
set -euo pipefail
PY=/mnt/project/perun2601420/envs/exist_vllm011/bin/python
export LD_PRELOAD=/mnt/home/rupyke723/miniconda3/envs/exist_vt/lib/libstdc++.so.6
export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
export HF_HUB_OFFLINE=1
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
PROMPT=${PROMPT:-v1}
for DS in ${DATASETS:-iemocap meld}; do
    if [[ -n "${SMOKE:-}" ]]; then
        OUT=outputs/erc/w3/${DS}_smoke_${PROMPT}.jsonl
        "$PY" src/erc_w3_edges.py --dataset "$DS" --prompt "$PROMPT" --sample 150 --out "$OUT" ${EXTRA:-}
    else
        "$PY" src/erc_w3_edges.py --dataset "$DS" --prompt "$PROMPT" ${EXTRA:-}
    fi
done
