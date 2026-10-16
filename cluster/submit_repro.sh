#!/usr/bin/env bash
set -euo pipefail
cd /home/h/hongshan/cp4281/as3
gpu_request="${1:-gpu:a100-40:1}"
replace_pending_job="${2:-}"
case "$gpu_request" in
    gpu:a100-40:1|gpu:a100-80:1|gpu:h100-47:1|gpu:h100-96:1|gpu:h200-141:1) ;;
    *) printf 'Specify one supported typed GPU resource, e.g. gpu:h100-47:1.\n' >&2; exit 2 ;;
esac
if [[ -n "$replace_pending_job" && ! "$replace_pending_job" =~ ^[0-9]+$ ]]; then
    printf 'The optional pending-job ID must be numeric.\n' >&2
    exit 2
fi
bash -n cluster/repro_check.sbatch
mkdir -p outputs/repro_check
exec 9>outputs/repro_check/submit.lock
flock -n 9
active_jobs="$(squeue --noheader --user="$USER" --name=as3_repro --format='%A')"
if [[ -n "$replace_pending_job" ]]; then
    if [[ "${active_jobs//[[:space:]]/}" != "$replace_pending_job" ]]; then
        printf 'Expected only your pending as3_repro job %s; queue differs. Keep existing jobs and inspect their status.\n' "$replace_pending_job" >&2
        exit 1
    fi
    job_state="$(squeue --noheader --jobs="$replace_pending_job" --format='%T')"
    if [[ "${job_state//[[:space:]]/}" != PENDING ]]; then
        printf 'Job %s is not PENDING (%s); it will not be cancelled.\n' "$replace_pending_job" "$job_state" >&2
        exit 1
    fi
elif [[ -n "$active_jobs" ]]; then
    printf 'A reproduction job is already queued/running: %s\n' "$active_jobs" >&2
    exit 1
fi
python3 outputs/final_render/source/dataset_jobs.py verify
python3 repro_check.py prepare
if [[ -n "$replace_pending_job" ]]; then
    # Preflight is complete. Filter on the controller so a job that has started is kept.
    scancel --ctld --state=PENDING --user="$USER" --name=as3_repro "$replace_pending_job"
    remaining_jobs="$(squeue --noheader --user="$USER" --name=as3_repro --format='%A')"
    if [[ -n "$remaining_jobs" ]]; then
        printf 'A reproduction job is still queued/running (%s); no duplicate will be submitted. Inspect its state.\n' "$remaining_jobs" >&2
        exit 1
    fi
fi
job_ref="$(sbatch --parsable --gres="$gpu_request" cluster/repro_check.sbatch)"
printf '%s\n' "$job_ref" >> outputs/repro_check/job_ids.txt
printf '%s\t%s\n' "$job_ref" "$gpu_request" >> outputs/repro_check/submissions.tsv
printf 'Submitted reproducibility check: %s\n' "$job_ref"
printf 'Requested GPU resource: %s\n' "$gpu_request"
printf 'Results: outputs/repro_check/result.json; logs: outputs/repro_check/logs/\n'
