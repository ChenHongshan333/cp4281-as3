#!/usr/bin/env bash
# Full-quality calibration pilot. Run only after uploading the upright config.
set -euo pipefail

cd /home/h/hongshan/cp4281/as3
run_name="${1:-pilot_01}"
count="${2:-100}"
if [[ ! "$run_name" =~ ^[a-zA-Z0-9_-]+$ || ! "$count" =~ ^[0-9]+$ ]]; then
    printf 'Use an alphanumeric run name (underscores/hyphens allowed) and an integer count.\n' >&2
    exit 2
fi

python3 - "$run_name" "$count" <<'PY'
import json
import sys
from pathlib import Path

run_name, raw_count = sys.argv[1:]
count = int(raw_count)
if count < 100:
    raise ValueError("Each full-quality pilot round requires at least 100 images")
source = Path("scene_config.json")
config = json.loads(source.read_text(encoding="utf-8"))
if config["asset"]["mesh_rotation_degrees_xyz"] != [90, 0, 0]:
    raise ValueError("Upload the verified upright [90, 0, 0] config before running a pilot")
required = {
    "resolution": 512, "samples": 128, "noise_threshold": 0.01,
    "denoise": True, "view_transform": "AgX", "exposure": 0.0,
    "color_depth": "16", "file_format": "PNG",
}
if any(config["render"].get(key) != value for key, value in required.items()):
    raise ValueError("Pilot config does not match the required full-quality render settings")
run_dir = Path("outputs") / run_name
snapshot = run_dir / "scene_config.json"
request_path = run_dir / "render_request.json"
data_dir = Path("data") / run_name
request = {"run_name": run_name, "split": "pilot", "start": 0, "count": count, "device": "CUDA"}
if snapshot.exists():
    if json.loads(snapshot.read_text(encoding="utf-8")) != config:
        raise ValueError("Working config differs from this round's snapshot; use a new run name")
elif data_dir.exists() and any(data_dir.rglob("*.png")):
    raise ValueError("Existing pilot images have no config snapshot; use a new run name")
if request_path.exists() and json.loads(request_path.read_text(encoding="utf-8")) != request:
    raise ValueError("Pilot request differs from this round's saved request; use a new run name")
for path in (data_dir / "pilot" / "metadata").glob("*.json"):
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["scene_config"] != config or record["render_settings"] != config["render"]:
        raise ValueError(f"Existing sample has different settings: {path}")
run_dir.mkdir(parents=True, exist_ok=True)
if not snapshot.exists():
    snapshot.write_bytes(source.read_bytes())
if not request_path.exists():
    request_path.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
print(f"Pilot prepared: {run_name}; count={count}; rotation=[90, 0, 0]; 512x512, 128 samples, denoised", flush=True)
print(f"Config snapshot: {snapshot}; data: {data_dir}/pilot", flush=True)
PY

srun --partition=gpu --gres=gpu:a100-40:1 --cpus-per-task=4 --mem=16G --time=01:00:00 \
    tools/blender-5.0.1-linux-x64/blender -b --factory-startup --python-exit-code 1 \
    --python generate.py -- \
    --config "outputs/$run_name/scene_config.json" \
    --mesh assets/dragon_recon/dragon_vrip.ply \
    --output-root "data/$run_name" --split pilot --start 0 --count "$count" --device CUDA \
    2>&1 | tee -a "outputs/$run_name/render.log"

python3 - "$run_name" "$count" <<'PY' | tee -a "outputs/$run_name/render.log"
import json
import struct
import sys
from pathlib import Path

run_name, raw_count = sys.argv[1:]
count = int(raw_count)
root = Path("data") / run_name / "pilot"
expected = {f"{index:08d}" for index in range(count)}
if {p.stem for p in (root / "images").glob("*.png")} != expected:
    raise RuntimeError("Pilot image count or sample IDs differ from the saved request")
if {p.stem for p in (root / "metadata").glob("*.json")} != expected:
    raise RuntimeError("Pilot JSON count or sample IDs differ from the saved request")
config = json.loads((Path("outputs") / run_name / "scene_config.json").read_text(encoding="utf-8"))
for stem in sorted(expected):
    with (root / "images" / f"{stem}.png").open("rb") as stream:
        header = stream.read(33)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">IIBB", header[16:26]) != (512, 512, 16, 2):
        raise RuntimeError(f"Expected 512x512 16-bit RGB PNG: {stem}")
    record = json.loads((root / "metadata" / f"{stem}.json").read_text(encoding="utf-8"))
    if (record["sample_id"] != int(stem) or record["split"] != "pilot"
            or record["scene_config"] != config or record["render_settings"] != config["render"]
            or record["render_device"] != "CUDA"):
        raise RuntimeError(f"Pilot metadata differs from the saved request: {stem}")
print(f"Pilot round completed: {run_name}; {count} image/JSON pairs; 512x512 16-bit RGB PNG", flush=True)
PY
