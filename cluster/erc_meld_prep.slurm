#!/bin/bash
#SBATCH --job-name=erc_meld
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --array=0
# Our MELD track from the raw release (erc_results.md, "MELD from the raw release").
#   MODE=parse  (task 0) table + 16 kHz wavs (src/erc_meld_parse.py)
#   MODE=wavlm  (task 0) WavLM-large, every layer, then the layer probe train -> dev
#   MODE=text   (tasks 1-6) roberta-large fine-tuned out of fold: task k = 1-5 fits the
#               other training folds and encodes fold k; task 6 fits all training folds and
#               encodes dev and test (sessions 6 7); then --merge on the login node
# Submit from the package root:
#     P=$(MODE=parse sbatch --parsable cluster/erc_meld_prep.slurm)
#     MODE=wavlm sbatch --dependency=afterok:$P cluster/erc_meld_prep.slurm
#     MODE=text sbatch --dependency=afterok:$P --array=1-6 cluster/erc_meld_prep.slurm
#     MODE=textctx sbatch --array=1-6 cluster/erc_meld_prep.slurm      # contextual encoder
MELD_RAW=/mnt/project/perun2601420/erc_data/meld_raw/MELD.Raw
MELD_WAV=/mnt/project/perun2601420/erc_data/meld_wav
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
export HF_HOME=/mnt/home/rupyke723/.cache/huggingface
export HF_HUB_OFFLINE=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
T=outputs/erc/meld_utterances.csv
case "${MODE:-}" in
parse)
    python src/erc_meld_parse.py --root "$MELD_RAW" --wav_dir "$MELD_WAV" --out "$T" ;;
wavlm)
    mkdir -p outputs/erc/meld
    python src/erc_iemocap_features.py --utts "$T" --out_dir outputs/erc/meld --stages wavlm
    python src/erc_meld_layer.py --utts "$T" --feat outputs/erc/meld/feat_wavlm.h5 ;;
text)
    K=${SLURM_ARRAY_TASK_ID}
    if [ "$K" -le 5 ]; then
        FIT=$(echo 1 2 3 4 5 | tr ' ' '\n' | grep -v "^$K$" | tr '\n' ' ')
        python src/erc_text_finetune.py --utts "$T" --setup seven --fit_sessions $FIT --encode_sessions "$K" \
            --tag "$K" --no_score 7 --out_dir outputs/erc/meld/ft_roberta --feat_dir outputs/erc/meld
    else
        python src/erc_text_finetune.py --utts "$T" --setup seven --fit_sessions 1 2 3 4 5 --encode_sessions 6 7 \
            --tag 67 --no_score 7 --out_dir outputs/erc/meld/ft_roberta --feat_dir outputs/erc/meld
    fi ;;
textctx)
    # contextual encoder (EmoBERTa's input): the same folds, then on the login node:
    #   python src/erc_text_finetune.py --merge --utts outputs/erc/meld_utterances.csv --merge_tags 1 2 3 4 5 67 \
    #       --out_dir outputs/erc/meld/ft_roberta_ctx --feat_dir outputs/erc/meld --feat_name robertactx
    K=${SLURM_ARRAY_TASK_ID}
    C=(--utts "$T" --setup seven --no_score 7 --out_dir outputs/erc/meld/ft_roberta_ctx --feat_dir outputs/erc/meld
       --context both --max_len 512)
    if [ "$K" -le 5 ]; then
        FIT=$(echo 1 2 3 4 5 | tr ' ' '\n' | grep -v "^$K$" | tr '\n' ' ')
        python src/erc_text_finetune.py "${C[@]}" --fit_sessions $FIT --encode_sessions "$K" --tag "$K"
    else
        python src/erc_text_finetune.py "${C[@]}" --fit_sessions 1 2 3 4 5 --encode_sessions 6 7 --tag 67
    fi ;;
*)
    echo "MODE must be parse, wavlm, text or textctx"; exit 1 ;;
esac
