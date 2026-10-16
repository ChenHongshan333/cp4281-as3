"""Prepare, run, and inspect resumable formal-dataset render tasks; standard Python."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
import uuid

from sampler import sample_seed

SPLITS = {"train": 10000, "validation": 1000, "test": 1000, "ood": 500}
BATCH_SIZE = 500
RUN = Path("outputs/final_render")
DATA = Path("data/final")
MESH = Path("assets/dragon_recon/dragon_vrip.ply")
BLENDER = Path("tools/blender-5.0.1-linux-x64/blender")
SOURCES = ("generate.py", "sampler.py", "dataset_jobs.py")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_chunks(splits=None, batch_size=BATCH_SIZE):
    chunks = []
    for split, total in (SPLITS if splits is None else splits).items():
        for start in range(0, total, batch_size):
            chunks.append({"task_id": len(chunks), "split": split, "start": start,
                           "count": min(batch_size, total - start)})
    return chunks


def load_manifest():
    manifest = read_json(RUN / "manifest.json")
    if manifest["splits"] != SPLITS or manifest["chunks"] != build_chunks():
        raise ValueError("Formal dataset plan differs from the required split counts")
    if manifest["data_root"] != DATA.as_posix():
        raise ValueError("Unexpected dataset destination")
    if digest(RUN / "scene_config.json") != manifest["config_sha256"]:
        raise ValueError("Frozen formal config changed")
    for name, checksum in manifest["source_sha256"].items():
        if digest(RUN / "source" / name) != checksum:
            raise ValueError(f"Frozen rendering code changed: {name}")
    if digest(MESH) != manifest["mesh_sha256"]:
        raise ValueError("Mesh differs from the calibrated mesh")
    return manifest


def prepare():
    result = read_json("calibration/result.json")
    calibrated = Path("calibration/scene_config.json")
    if (result["status"] != "complete" or not result["visual_review_pass"]
            or not result["minimum_200_images_pass"] or not all(result["numeric_target_checks"].values())):
        raise ValueError("Final pilot calibration must pass before formal generation")
    if digest(calibrated) != result["config_sha256"]:
        raise ValueError("Calibrated config file hash differs from the completion record")
    if digest(MESH) != result["mesh_sha256"]:
        raise ValueError("PLY differs from the calibrated full-resolution dragon")
    if not BLENDER.is_file():
        raise FileNotFoundError(BLENDER)
    manifest = {
        "version": 1, "data_root": DATA.as_posix(), "splits": SPLITS,
        "chunks": build_chunks(), "batch_size": BATCH_SIZE, "device": "CUDA",
        "config_sha256": digest(calibrated), "mesh_sha256": result["mesh_sha256"],
        "blender_version": "5.0.1",
        "source_sha256": {name: digest(name) for name in SOURCES},
    }
    if (RUN / "manifest.json").exists():
        if read_json(RUN / "manifest.json") != manifest:
            raise ValueError("Existing formal run uses different code/config; preserve it before making changes")
        load_manifest()
        print("Existing formal run matches; compatible resume is available", flush=True)
        return
    if DATA.exists() and any(DATA.iterdir()):
        raise ValueError("Destination contains data without a formal manifest")
    for directory in (RUN / "logs", RUN / "source", RUN / "locks", RUN / "completed", RUN / "partial", DATA):
        directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(calibrated, RUN / "scene_config.json")
    shutil.copyfile("calibration/result.json", RUN / "calibration_result.json")
    for name in SOURCES:
        shutil.copyfile(name, RUN / "source" / name)
    write_json(RUN / "manifest.json", manifest)
    load_manifest()
    print("Formal dataset prepared: 12500 images; 25 tasks of 500; destination data/final", flush=True)


def paths_for(split, sample_id):
    return (DATA / split / "images" / f"{sample_id:08d}.png",
            DATA / split / "metadata" / f"{sample_id:08d}.json")


def check_finite(value):
    if isinstance(value, dict):
        for item in value.values():
            check_finite(item)
    elif isinstance(value, list):
        for item in value:
            check_finite(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite metadata")


def check_pair(split, sample_id, manifest, config):
    image, metadata = paths_for(split, sample_id)
    with image.open("rb") as stream:
        header = stream.read(33)
        stream.seek(-12, 2)
        end = stream.read(12)
    if (header[:8] != b"\x89PNG\r\n\x1a\n"
            or struct.unpack(">IIBB", header[16:26]) != (512, 512, 16, 2)
            or end != b"\x00\x00\x00\x00IEND\xaeB`\x82"):
        raise ValueError(f"Invalid 512x512 16-bit RGB PNG: {image}")
    record = read_json(metadata)
    check_finite(record)
    if (record["sample_id"] != sample_id or record["split"] != split
            or record["seed"] != sample_seed(config["seed"], split, sample_id)
            or record["image"] != f"{split}/images/{sample_id:08d}.png"
            or record["scene_config"] != config or record["render_settings"] != config["render"]
            or record["mesh_sha256"] != manifest["mesh_sha256"]
            or record["blender_version"] != manifest["blender_version"]
            or record["render_device"] != "CUDA"):
        raise ValueError(f"Sample does not match frozen formal run: {metadata}")
    geometry = record["scene_geometry"]
    if ((geometry["vertex_count"], geometry["face_count"]) != (437645, 871414)
            or not math.isclose(geometry["floor_z"], geometry["dragon_bounds_min"][2], abs_tol=1e-6)
            or any(abs(v) > 1.000001 for v in geometry["dragon_bounds_min"] + geometry["dragon_bounds_max"])):
        raise ValueError(f"Unexpected mesh/floor geometry: {metadata}")
    x, y, z = record["camera"]["position"]
    elevation = math.degrees(math.atan2(z, math.hypot(x, y)))
    key = "ood_camera_elevation_degrees" if split == "ood" else "camera_elevation_degrees"
    low, high = config["sampling"][key]
    if not low - 1e-6 <= elevation <= high + 1e-6:
        raise ValueError(f"Camera elevation is outside {split} range: {metadata}")


def inspect_chunk(chunk, manifest, config, repair_partial=False):
    completed = 0
    for sample_id in range(chunk["start"], chunk["start"] + chunk["count"]):
        image, metadata = paths_for(chunk["split"], sample_id)
        if image.exists() and metadata.exists():
            check_pair(chunk["split"], sample_id, manifest, config)
            completed += 1
        elif repair_partial and (image.exists() or metadata.exists()):
            archive = RUN / "partial" / chunk["split"] / f"{sample_id:08d}" / uuid.uuid4().hex
            archive.mkdir(parents=True)
            for path in (image, metadata, metadata.with_suffix(".json.tmp")):
                if path.exists():
                    path.rename(archive / path.name)
            print(f"Archived incomplete pair before deterministic retry: {archive}", flush=True)
    return completed


def run_task(task_id):
    import fcntl  # Slurm workers run on Linux; keep planning/validation portable.

    manifest = load_manifest()
    config = read_json(RUN / "scene_config.json")
    if not 0 <= task_id < len(manifest["chunks"]):
        raise ValueError("Task ID must be in 0-24")
    chunk = manifest["chunks"][task_id]
    with (RUN / "locks" / f"{task_id:02d}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.monotonic()
        complete = inspect_chunk(chunk, manifest, config, repair_partial=True)
        print(f"Task {task_id}: {chunk}; already complete {complete}/{chunk['count']}", flush=True)
        if complete < chunk["count"]:
            command = [str(BLENDER.resolve()), "-b", "--factory-startup", "--python-exit-code", "1",
                       "--python-expr", "import bpy; assert bpy.app.version_string == '5.0.1'",
                       "--python", str((RUN / "source/generate.py").resolve()), "--",
                       "--config", str((RUN / "scene_config.json").resolve()),
                       "--mesh", str(MESH.resolve()), "--output-root", str(DATA.resolve()),
                       "--split", chunk["split"], "--start", str(chunk["start"]),
                       "--count", str(chunk["count"]), "--device", "CUDA"]
            subprocess.run(command, check=True)
        if inspect_chunk(chunk, manifest, config) != chunk["count"]:
            raise RuntimeError("Task finished without all expected image/JSON pairs")
        write_json(RUN / "completed" / f"{task_id:02d}.json", {
            **chunk, "status": "complete", "elapsed_seconds": time.monotonic() - started,
            "slurm_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "slurm_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "config_sha256": manifest["config_sha256"],
        })
        print(f"Formal render task completed: {task_id}; {chunk['split']}; {chunk['count']} pairs", flush=True)


def scan():
    manifest = load_manifest()
    config = read_json(RUN / "scene_config.json")
    counts = {split: 0 for split in SPLITS}
    pending = []
    for chunk in manifest["chunks"]:
        complete = inspect_chunk(chunk, manifest, config)
        counts[chunk["split"]] += complete
        if complete != chunk["count"]:
            pending.append(chunk["task_id"])
    for split, total in SPLITS.items():
        allowed = {f"{i:08d}" for i in range(total)}
        for folder, pattern in (("images", "*.png"), ("metadata", "*.json")):
            if not {p.stem for p in (DATA / split / folder).glob(pattern)} <= allowed:
                raise ValueError(f"Unexpected sample IDs in {split}/{folder}")
    return counts, pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "pending", "task", "status", "verify"])
    parser.add_argument("--task-id", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "task":
        if args.task_id is None:
            parser.error("task requires --task-id")
        run_task(args.task_id)
    else:
        counts, pending = scan()
        if args.command == "pending":
            print(",".join(map(str, pending)))
            return
        summary = {"split_counts": counts, "required_split_counts": SPLITS,
                   "verified_pairs": sum(counts.values()), "required_pairs": 12500,
                   "pending_task_ids": pending, "all_pairs_complete": not pending,
                   "five_training_rerender_checks": "pending"}
        print(json.dumps(summary, indent=2))
        if args.command == "verify":
            if pending:
                raise RuntimeError("Formal dataset is incomplete")
            write_json(RUN / "verification_summary.json", summary)


if __name__ == "__main__":
    main()
