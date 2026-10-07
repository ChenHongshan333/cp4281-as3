#!/usr/bin/env bash
# Request a named GPU type listed by this cluster and check Cycles detection.
set -euo pipefail

srun --partition=gpu --gres=gpu:a100-40:1 --cpus-per-task=2 --mem=8G --time=00:05:00 \
    bash -c '
hostname
printf "CUDA_VISIBLE_DEVICES=%s\n" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
/home/h/hongshan/cp4281/as3/tools/blender-5.0.1-linux-x64/blender -b --factory-startup --python-exit-code 1 --python-expr "import bpy; p=bpy.context.preferences.addons[\"cycles\"].preferences; p.compute_device_type=\"CUDA\"; p.get_devices(); print(\"Cycles devices:\", [(d.name,d.type) for d in p.devices]); assert any(d.type==\"CUDA\" for d in p.devices), \"No CUDA GPU detected\""
'
