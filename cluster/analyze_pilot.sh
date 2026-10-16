#!/usr/bin/env bash
# Read existing PNGs and write statistics/review sheets; does not render a scene.
set -euo pipefail

cd /home/h/hongshan/cp4281/as3
run_name="${1:-pilot_01}"
if [[ ! "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    printf 'Use an alphanumeric run name (underscores/hyphens allowed).\n' >&2
    exit 2
fi
test -f "outputs/$run_name/scene_config.json"
test -f "outputs/$run_name/render_request.json"

# Use the tested compute-node allocation because Blender crashes on the login node.
# Analysis uses the CPU and Blender's bundled NumPy; no Cycles render is launched.
srun --partition=gpu --gres=gpu:a100-40:1 --cpus-per-task=2 --mem=4G --time=00:10:00 \
    tools/blender-5.0.1-linux-x64/blender -b --factory-startup --python-exit-code 1 \
    --python analyze_pilot.py -- \
    --data-root "data/$run_name" --output-root "outputs/$run_name" \
    2>&1 | tee "outputs/$run_name/analysis.log"
