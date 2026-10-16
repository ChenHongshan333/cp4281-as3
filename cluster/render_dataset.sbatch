#!/usr/bin/env bash
#SBATCH --job-name=as3_final
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/h/hongshan/cp4281/as3/outputs/final_render/logs/%A_%a.log
#SBATCH --open-mode=append

set -euo pipefail
cd /home/h/hongshan/cp4281/as3
hostname
python3 -u outputs/final_render/source/dataset_jobs.py task --task-id "$SLURM_ARRAY_TASK_ID"
