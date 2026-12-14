#!/bin/bash
#SBATCH --job-name=erc_views
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
# What the dialogue graphs look like (erc_results.md, "B3 on the dialogues, and what the
# graphs look like: plan"): each approach's saved test models (_stuned, seeds 0-4) record
# the edges they use (erc_search.py --reuse --views), then src/erc_graph_views.py.
#     sbatch cluster/erc_views.slurm                                  # W2 W4 W5 B1 (+ W3 W3rnd B3 when run)
#     APPROACHES="W3 W3rnd B3" sbatch cluster/erc_views.slurm
export PATH="/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
for DS in ${DATASETS:-iemocap meld}; do
    case "$DS" in
    iemocap) L=17; SETUP=six ;;
    meld)    L=$(cat outputs/erc/meld/wavlm_layer.txt); SETUP=seven ;;
    esac
    V=outputs/erc/views/$DS
    for A in ${APPROACHES:-W2 W4 W5 B1 W3 W3rnd B3}; do
        if [ ! -f "runs/erc/${DS}_ours_robertaft_wavlm${L}_${SETUP}_test/${A}_stuned/summary.json" ]; then
            echo "skip $DS $A: no test run yet"; continue
        fi
        python src/erc_search.py --dataset "$DS" --approach "$A" --wavlm_layer "$L" --reuse --views "$V"
    done
    # matplotlib lives in another env (exist_vt has none)
    /mnt/project/perun2601420/envs/exist_asr/bin/python src/erc_graph_views.py --dataset "$DS" --views "$V"
done
