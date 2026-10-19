#!/usr/bin/env bash
#SBATCH --job-name=as3_refiner
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --signal=USR1@120
#SBATCH --no-requeue
#SBATCH --chdir=/home/h/hongshan/cp4281/as3
#SBATCH --output=outputs/optional_artifacts/refiner_%j.log

set -euo pipefail
cd /home/h/hongshan/cp4281/as3
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1
export TORCH_HOME="$PWD/.cache-training/torch"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# A job step receives the pre-timeout USR1; the Python training loop saves
# after its current optimizer update. Cache/check stages use shorter limits.
srun --unbuffered /home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u \
  cluster/train_refiner.py "$@"

/usr/bin/python3 -B - "$SLURM_JOB_ID" <<'PY'
import json
from pathlib import Path
import sys
r = json.loads((Path("outputs/optional_artifacts")/("refiner_"+sys.argv[1]+".json")).read_text())
if r["mode"] == "train" and not r["optional_training_complete"]:
    print("OPTIONAL_RUN_INCOMPLETE: inspect progress and resume latest.pt", flush=True)
    sys.exit(3)
print("Optional stage complete:", r["mode"], flush=True)
PY
