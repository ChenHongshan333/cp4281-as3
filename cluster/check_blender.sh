#!/usr/bin/env bash
# Compare startup on a Slurm GPU compute node with the failed login-node check.
set -euo pipefail

srun --partition=gpu --gres=gpu:1 --cpus-per-task=2 --mem=4G --time=00:05:00 \
    bash -c '
hostname
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
/home/h/hongshan/cp4281/as3/tools/blender-5.0.1-linux-x64/blender --version
'
