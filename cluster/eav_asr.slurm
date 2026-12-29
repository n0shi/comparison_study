#!/bin/bash
#SBATCH --job-name=eav_asr
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --array=0-3
# Whisper large-v3 over the 4200 EAV speaking wavs (src/eav_asr.py), 4 shards.
# Submit from the package root (needs outputs/eav/eav_trials.csv):
#     LIMIT=5 sbatch --array=0 --time=0:20:00 cluster/eav_asr.slurm   # smoke
#     sbatch cluster/eav_asr.slurm
# then (login node): python src/eav_asr.py --merge
set -euo pipefail
PY=/mnt/project/perun2601420/envs/exist_asr/bin/python
export LD_PRELOAD=/mnt/home/rupyke723/miniconda3/envs/exist_vt/lib/libstdc++.so.6
export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
export HF_HUB_OFFLINE=1
NV_LIBS="$("$PY" -c 'import nvidia.cublas.lib as a, nvidia.cudnn.lib as b; print(a.__path__[0] + ":" + b.__path__[0])')"
export LD_LIBRARY_PATH="$NV_LIBS:${LD_LIBRARY_PATH:-}"
cd "$SLURM_SUBMIT_DIR"
"$PY" src/eav_asr.py --shard "$SLURM_ARRAY_TASK_ID" --n-shards 4 ${LIMIT:+--limit "$LIMIT"}
