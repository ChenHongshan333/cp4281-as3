#!/usr/bin/env bash
#SBATCH --job-name=as3_p1audit
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/home/h/hongshan/cp4281/as3/outputs/part1_external_audit/logs/job_%j.log
set -euo pipefail
cd /home/h/hongshan/cp4281/as3
hostname
python_path=tools/blender-5.0.1-linux-x64/5.0/python/bin/python3.11
test -x "$python_path"
# This is the standalone interpreter shipped with Blender, not the Blender application.
"$python_path" -c 'import numpy, OpenImageIO; print("Existing NumPy/OpenImageIO imports passed")'
"$python_path" outputs/part1_external_audit/source/verify_part1_external.py
