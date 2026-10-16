#!/usr/bin/env bash
# Submit only incomplete chunks; rerun after failed jobs finish to resume.
set -euo pipefail
cd /home/h/hongshan/cp4281/as3
bash -n cluster/render_dataset.sbatch

# Prevent two simultaneous submit commands from enqueueing duplicate arrays.
mkdir -p outputs/final_render
exec 9>outputs/final_render/submit.lock
flock -n 9
active_jobs="$(squeue --noheader --user="$USER" --name=as3_final --format='%A')"
if [[ -n "$active_jobs" ]]; then
    printf 'An as3_final array is already queued/running; inspect it before resubmitting:\n%s\n' "$active_jobs" >&2
    exit 1
fi

python3 dataset_jobs.py prepare
pending="$(python3 outputs/final_render/source/dataset_jobs.py pending)"
if [[ -z "$pending" ]]; then
    printf 'All 12500 pairs are already complete. Run the verification command.\n'
    exit 0
fi
job_ref="$(sbatch --parsable --array="${pending}%2" cluster/render_dataset.sbatch)"
printf '%s\n' "$job_ref" >> outputs/final_render/job_ids.txt
printf 'Submitted formal rendering: %s\n' "$job_ref"
printf 'At most 2 tasks run concurrently; each task renders up to 500 samples.\n'
printf 'Data: /home/h/hongshan/cp4281/as3/data/final/\n'
printf 'Logs: outputs/final_render/logs/\n'
