#!/bin/bash
# Run the remaining EAV experiments (eav_results.md, rules A-E) to the end. The
# cluster limits how many jobs may wait, so this script feeds the queue, waits,
# resubmits what did not finish (everything is resumable, up to 3 passes), then
# computes C4 and the report. Run on the login node from the package root:
#     nohup bash cluster/eav_rest.sh > logs/eav_rest.log 2>&1 &
# EXCLUDE=gpu21 before the command keeps jobs off a broken node.
set -uo pipefail
RUN='export PATH=/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH OMP_NUM_THREADS=8; set -euo pipefail'
SKIP=${EXCLUDE:+--exclude=$EXCLUDE}
ONE="sbatch --parsable $SKIP --partition=gpu_short --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=8:00:00 --output=logs/%x_%j.out --error=logs/%x_%j.err"

queued() { squeue --me -h -o %j | grep -qx "$1"; }
have() { ls $1 2>/dev/null | wc -l; }
submit() {   # wait while the queue is full
    local out
    until out=$("$@" 2>&1); do
        case "$out" in
            *SubmitJobLimit*|*"active array"*) sleep 300 ;;
            *) echo "FAILED to submit: $out"; return 1 ;;
        esac
    done
    echo "$(date '+%d.%m %H:%M') job $out: $*" | cut -c1-120
}
tune() {     # output folder, approach, extra arguments of eav_tune.py
    local want=150
    [[ $1 == *_p2 ]] && want=30
    if [ "$(have "runs/eav/$1*_tuned/f??_s??.npz")" -ge $want ] && [ "$1" = C1_wavlm ]; then return; fi
    if [ "$(have "runs/eav/$1_tuned/f??_s??.npz")" -ge $want ] || queued "eav_t_$1"; then return; fi
    echo "-- $1"
    submit env APPROACH="$2" EXTRA="${3:-}" sbatch --parsable $SKIP --job-name="eav_t_$1" cluster/eav_tune.slurm
}

for pass in 1 2 3; do
    echo "== pass $pass"
    for A in C1t W2t RG RS VG VS B1 B1N B3 B4 DGCNN RGNN; do tune $A $A; done
    for A in C1 W2 C5; do tune ${A}_eeg $A "--only eeg --ablate"; done
    tune W4_eeg W4 "--only eeg"
    for A in C1 W2; do
        tune ${A}_eeg_eeg40 $A "--only eeg --eeg eeg40"
        tune ${A}_eeg_listen $A "--only eeg --task listen"
    done
    for A in C1 W2 C5; do
        tune ${A}_subj $A "--zero subject"
        tune ${A}_p2 $A "--protocol p2"
    done
    if [ "$(have 'runs/eav/C1_sel*/f??_s42.npz')" -lt 120 ] && ! queued eav_sel; then
        submit $ONE --job-name=eav_sel --wrap "$RUN; for L in 12 16 20 24; do python -u src/eav_train.py --approach C1 --audio wavlm\$L --seeds 42 --tag _sel\$L; done"
    fi
    if [ "$(have 'runs/eav/*_official/s??_s??.npz')" -lt 630 ] && ! queued eav_official; then
        submit $ONE --job-name=eav_official --wrap "$RUN; python -u src/eav_official.py"
    fi
    while queued eav_sel; do sleep 300; done
    tune C1_wavlm C1 "--audio auto"
    while squeue --me -h -o %j | grep -q '^eav_'; do sleep 300; done
done

submit $ONE --job-name=eav_c4 --wrap "$RUN; python -u src/eav_neighbors.py; python -u src/eav_report.py"
while queued eav_c4; do sleep 120; done
echo "== done $(date '+%d.%m %H:%M')"
