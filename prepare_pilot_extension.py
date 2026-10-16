"""Preserve the first pilot and validate its extension from 100 to 200 images."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

from sampler import sample_seed

BASE = Path("outputs/pilot_01")
FINAL = Path("outputs/pilot_final")
DATA = Path("data/pilot_01/pilot")
MESH = Path("assets/dragon_recon/dragon_vrip.ply")
BASE_REQUEST = {"run_name": "pilot_01", "split": "pilot", "start": 0, "count": 100, "device": "CUDA"}
FINAL_REQUEST = {**BASE_REQUEST, "run_name": "pilot_final", "count": 200}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def preserve_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Existing extension artifact differs: {path}")
    else:
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


def check_pair(sample_id, config, mesh_hash):
    stem = f"{sample_id:08d}"
    image = DATA / "images" / f"{stem}.png"
    metadata = DATA / "metadata" / f"{stem}.json"
    with image.open("rb") as stream:
        header = stream.read(33)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">IIBB", header[16:26]) != (512, 512, 16, 2):
        raise ValueError(f"Expected 512x512 16-bit RGB PNG: {image}")
    record = read_json(metadata)
    if (record["sample_id"] != sample_id or record["split"] != "pilot"
            or record["seed"] != sample_seed(config["seed"], "pilot", sample_id)
            or record["scene_config"] != config or record["render_settings"] != config["render"]
            or record["render_device"] != "CUDA" or record["mesh_sha256"] != mesh_hash):
        raise ValueError(f"Existing sample differs from the fixed pilot config, seed, or mesh: {metadata}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "finish"], required=True)
    args = parser.parse_args()
    config = read_json(BASE / "scene_config.json")
    if read_json(Path("scene_config.json")) != config:
        raise ValueError("Working config differs from the first pilot; extension requires identical settings")
    if read_json(BASE / "render_request.json") != BASE_REQUEST:
        raise ValueError("Expected the original 100-image pilot request; it must remain unchanged")
    if config["asset"]["mesh_rotation_degrees_xyz"] != [90, 0, 0]:
        raise ValueError("Expected the verified upright dragon config")
    required = {"resolution": 512, "samples": 128, "denoise": True, "noise_threshold": .01,
                "view_transform": "AgX", "exposure": 0., "color_depth": "16", "file_format": "PNG"}
    if any(config["render"].get(key) != value for key, value in required.items()):
        raise ValueError("Expected the assignment's full-quality render settings")
    mesh_hash = digest(MESH)
    image_ids = {p.stem for p in (DATA / "images").glob("*.png")}
    metadata_ids = {p.stem for p in (DATA / "metadata").glob("*.json")}
    required_ids = {f"{i:08d}" for i in range(100)}
    allowed_ids = {f"{i:08d}" for i in range(200)}
    if image_ids != metadata_ids or not required_ids <= image_ids or not image_ids <= allowed_ids:
        raise ValueError("Require intact initial IDs 0-99 and complete additional pairs only within IDs 100-199")
    for stem in sorted(image_ids):
        check_pair(int(stem), config, mesh_hash)
    hashes = {}
    for i in range(100):
        for folder, extension in (("images", "png"), ("metadata", "json")):
            path = DATA / folder / f"{i:08d}.{extension}"
            hashes[path.as_posix()] = digest(path)
    manifest = {
        "source_round": "pilot_01", "final_round": "pilot_final", "data_root": "data/pilot_01",
        "append_start": 100, "append_count": 100, "combined_start": 0, "combined_count": 200,
        "mesh_sha256": mesh_hash, "original_pair_sha256": hashes,
        "original_config_file_sha256": digest(BASE / "scene_config.json"),
        "original_request_file_sha256": digest(BASE / "render_request.json"),
    }
    if args.stage == "prepare":
        FINAL.mkdir(parents=True, exist_ok=True)
        preserve_json(FINAL / "scene_config.json", config)
        preserve_json(FINAL / "render_request.json", FINAL_REQUEST)
        preserve_json(FINAL / "extension_manifest.json", manifest)
        print("Pilot extension prepared: preserve IDs 0-99; append IDs 100-199; unchanged config", flush=True)
    else:
        if (read_json(FINAL / "scene_config.json") != config
                or read_json(FINAL / "render_request.json") != FINAL_REQUEST
                or read_json(FINAL / "extension_manifest.json") != manifest):
            raise ValueError("Extension snapshots or original 100 image/JSON pairs changed")
        if image_ids != allowed_ids:
            raise ValueError("Final pilot requires all 200 distinct image/JSON pairs (IDs 0-199)")
        print("Pilot extension completed: 200 image/JSON pairs; original 100 pairs unchanged", flush=True)


if __name__ == "__main__":
    main()
