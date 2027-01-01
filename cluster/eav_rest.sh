#!/bin/bash
# Submit the remaining EAV experiments (eav_results.md, rules A-E). Run on the
# login node from the package root:   bash cluster/eav_rest.sh
# Everything is resumable; the last job computes C4 and the report.
set -euo pipefail
RUN='export PATH=/mnt/home/rupyke723/miniconda3/envs/exist_vt/bin:$PATH OMP_NUM_THREADS=8; set -euo pipefail'
ONE="sbatch --parsable --partition=gpu_short --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=8:00:00 --output=logs/%x_%j.out --error=logs/%x_%j.err"
ids=()
tune() {   # name approach [extra arguments of eav_tune.py] [sbatch dependency]
    ids+=("$(APPROACH=$2 EXTRA="${3:-}" sbatch --parsable ${4:-} --job-name=eav_t_$1 cluster/eav_tune.slurm)")
}
for A in C1t W2t RG RS VG VS B1 B1N B3 B4 DGCNN RGNN; do tune $A $A; done
tune C1_eeg C1 "--only eeg --ablate"
tune W2_eeg W2 "--only eeg --ablate"
tune C5_eeg C5 "--only eeg --ablate"
tune W4_eeg W4 "--only eeg"
for A in C1 W2; do
    tune ${A}_eeg40 $A "--only eeg --eeg eeg40"
    tune ${A}_listen $A "--only eeg --task listen"
done
for A in C1 W2 C5; do
    tune ${A}_subj $A "--zero subject"
    tune ${A}_p2 $A "--protocol p2"
done
sel=$($ONE --job-name=eav_sel --wrap "$RUN; for L in 12 16 20 24; do python -u src/eav_train.py --approach C1 --audio wavlm\$L --seeds 42 --tag _sel\$L; done")
ids+=("$sel")
tune C1_wavlm C1 "--audio auto" "--dependency=afterok:$sel"
ids+=("$($ONE --job-name=eav_official --wrap "$RUN; python -u src/eav_official.py")")
ids+=("$($ONE --job-name=eav_c4 --wrap "$RUN; python -u src/eav_neighbors.py")")
dep=$(IFS=:; echo "${ids[*]}")
$ONE --job-name=eav_report --dependency=afterany:$dep --wrap "$RUN; python -u src/eav_report.py"
echo "submitted ${#ids[@]} jobs and the report"
