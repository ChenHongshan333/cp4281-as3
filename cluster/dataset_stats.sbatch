#!/usr/bin/env bash
#SBATCH --job-name=as3_stats
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/home/h/hongshan/cp4281/as3/outputs/dataset_stats/logs/job_%j.log

# Blender image loading uses the CPU; use a known working compute-node environment.
set -euo pipefail
cd /home/h/hongshan/cp4281/as3
hostname
tools/blender-5.0.1-linux-x64/blender -b --factory-startup --python-exit-code 1 \
    --python outputs/dataset_stats/source/analyze_dataset.py
