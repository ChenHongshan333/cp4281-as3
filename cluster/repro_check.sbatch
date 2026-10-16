#!/usr/bin/env bash
#SBATCH --job-name=as3_repro
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/home/h/hongshan/cp4281/as3/outputs/repro_check/logs/job_%j.log

set -euo pipefail
cd /home/h/hongshan/cp4281/as3
hostname
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
python3 -u outputs/repro_check/source/repro_check.py run
