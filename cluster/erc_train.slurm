#!/bin/bash
#SBATCH --job-name=erc_train
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --array=0-7
# ERC extension: one approach per array task, 5 seeds, leave-one-session-out on
# IEMOCAP sessions 1-4 (src/erc_train.py). Needs outputs/erc/feat_*.h5.
# Submit from the package root (WAVLM_LAYER = the probe's best layer):
#     SMOKE=1 sbatch --array=2 --time=0:20:00 cluster/erc_train.slurm   # C1, 1 seed, 3 epochs
#     WAVLM_LAYER=12 sbatch cluster/erc_train.slurm                     # all seven approaches
#     WAVLM_LAYER=12 EXTRA="--setup four" sbatch cluster/erc_train.slurm
# Literature features (MMGCN / M3Net pickles, their train / valid split; text + audio + visual):
#     SMOKE=1 EXTRA="--features lit --dataset iemocap" sbatch --array=2 --time=0:20:00 cluster/erc_train.slurm
#     EXTRA="--features lit --dataset iemocap" sbatch cluster/erc_train.slurm
#     EXTRA="--features lit --dataset meld" sbatch cluster/erc_train.slurm
# Literature features with our WavLM instead of openSMILE (IEMOCAP; runs/erc/iemocap_litwavlm17_iemocap):
#     WAVLM_LAYER=17 EXTRA="--features lit --dataset iemocap --lit_audio wavlm" sbatch cluster/erc_train.slurm
# then: python src/erc_report.py --runs runs/erc/iemocap_lit_iemocap
# task 7 = C1 again with seeds 5-9 (folder C1_rep): the noise floor of erc_report.py
APPROACHES=(C0 C5 C1 C2 C3 W2 W2nospk C1)
A=${APPROACHES[${SLURM_ARRAY_TASK_ID}]}
REP=""
[ "${SLURM_ARRAY_TASK_ID}" = 7 ] && REP="--seeds 5 6 7 8 9 --tag _rep"

export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -n "${SMOKE:-}" ]; then
    python src/erc_train.py --approach "$A" --seeds 0 --epochs 3 --out_root runs/erc_smoke --wavlm_layer "${WAVLM_LAYER:-12}" ${EXTRA:-}
else
    python src/erc_train.py --approach "$A" --wavlm_layer "${WAVLM_LAYER:-12}" $REP ${EXTRA:-}
fi
