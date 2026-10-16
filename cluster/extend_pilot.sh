#!/usr/bin/env bash
# Append 100 distinct samples, preserving the first pilot and its analysis.
set -euo pipefail

cd /home/h/hongshan/cp4281/as3
python3 prepare_pilot_extension.py --stage prepare

srun --partition=gpu --gres=gpu:a100-40:1 --cpus-per-task=4 --mem=16G --time=01:00:00 \
    tools/blender-5.0.1-linux-x64/blender -b --factory-startup --python-exit-code 1 \
    --python generate.py -- \
    --config outputs/pilot_final/scene_config.json \
    --mesh assets/dragon_recon/dragon_vrip.ply \
    --output-root data/pilot_01 --split pilot --start 100 --count 100 --device CUDA \
    2>&1 | tee -a outputs/pilot_final/render.log

python3 prepare_pilot_extension.py --stage finish | tee -a outputs/pilot_final/render.log

# Compute the final statistics on every stored image, IDs 0-199.
# Reuse the known working allocation for Blender; analysis launches no render.
srun --partition=gpu --gres=gpu:a100-40:1 --cpus-per-task=2 --mem=4G --time=00:10:00 \
    tools/blender-5.0.1-linux-x64/blender -b --factory-startup --python-exit-code 1 \
    --python analyze_pilot.py -- --data-root data/pilot_01 --output-root outputs/pilot_final \
    2>&1 | tee outputs/pilot_final/analysis.log
