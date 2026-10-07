#!/usr/bin/env bash
# Six fixed diagnostic views; these are not dataset or calibration samples.
set -euo pipefail

cd /home/h/hongshan/cp4281/as3
run_name="${1:-orientation}"
if [[ ! "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    printf 'Use a run name containing only letters, digits, underscores, or hyphens.\n' >&2
    exit 2
fi
mkdir -p "outputs/$run_name"

srun --partition=gpu --gres=gpu:a100-40:1 --cpus-per-task=4 --mem=16G --time=00:15:00 \
    tools/blender-5.0.1-linux-x64/blender -b --factory-startup --python-exit-code 1 \
    --python diagnose_orientation.py -- \
    --config scene_config.json --mesh assets/dragon_recon/dragon_vrip.ply \
    --output-root "outputs/$run_name" --device CUDA \
    2>&1 | tee "outputs/$run_name/render.log"
