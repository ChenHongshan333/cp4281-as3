#!/usr/bin/env bash
#SBATCH --partition=gpu-long
#SBATCH --gres=gpu:a100-40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --signal=USR1@180
#SBATCH --no-requeue

set -euo pipefail
cd /home/h/hongshan/cp4281/as3
model="${1:?Expected query_token or film_conv}"
mode="${2:?Expected start or resume}"
case "$model" in query_token|film_conv) ;; *) exit 2 ;; esac
resume_args=()
case "$mode" in start) ;; resume) resume_args=(--resume) ;; *) exit 2 ;; esac

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1
export TORCH_HOME="$PWD/.cache-training/torch"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python=/home/h/hongshan/miniconda3/envs/vipe/bin/python
config="training/configs/${model}.json"
run_dir="checkpoints/${model}_v1"
printf 'Formal run: model=%s mode=%s job=%s host=%s\n' "$model" "$mode" "$SLURM_JOB_ID" "$(hostname)"
printf 'Config: %s; run directory: %s\n' "$config" "$run_dir"
cat "$config"
nvidia-smi -L

# A job step receives sbatch's pre-timeout USR1; the batch shell is not signaled.
srun --unbuffered "$python" -B -s -u train.py --config "$config" \
  --run-dir "$run_dir" --stop-step 40000 "${resume_args[@]}"

# An early graceful save is recoverable, but is not a completed formal run.
/usr/bin/python3 -B - "$run_dir" <<'PY'
import json
import os
from pathlib import Path
import sys

result = json.loads((Path(sys.argv[1]) / "last_invocation.json").read_text())
if (result["job_id"] != os.environ["SLURM_JOB_ID"]
        or not result["formal_training_complete"] or result["step"] != 40000):
    print("FORMAL_RUN_INCOMPLETE: inspect last_invocation.json and resume latest.pt", flush=True)
    sys.exit(3)
print("FORMAL_RUN_COMPLETE: 40000 updates; test/OOD evaluation has not run", flush=True)
PY
