"""Prepare and run five training-sample JSON re-render checks; standard Python."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

FORMAL = Path("outputs/final_render")
RUN = Path("outputs/repro_check")
SOURCES = ("repro_check.py", "repro_metrics.py", "analyze_pilot.py")
SELECTION_SEED = 4281


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def formal_module():
    source = (FORMAL / "source").resolve()
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location("frozen_formal_jobs", source / "dataset_jobs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def selected_samples():
    return random.Random(SELECTION_SEED).sample(range(10000), 5)


def save_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_originals(selection):
    for item in selection["samples"]:
        if Path(item["original_image"]).resolve() == Path(item["rerender_image"]).resolve():
            raise ValueError("A re-render may not overwrite its original")
        if (digest(item["original_image"]) != item["original_image_sha256"]
                or digest(item["metadata"]) != item["metadata_sha256"]):
            raise ValueError(f"Original image/JSON changed: {item['sample_id']}")


def prepare():
    formal = formal_module()
    manifest = formal.load_manifest()
    verification = read_json(FORMAL / "verification_summary.json")
    if not verification["all_pairs_complete"] or verification["verified_pairs"] != 12500:
        raise ValueError("Save a passing formal dataset verification before re-render checks")
    config = read_json(FORMAL / "scene_config.json")
    samples = []
    for sample_id in selected_samples():
        formal.check_pair("train", sample_id, manifest, config)
        image, metadata = formal.paths_for("train", sample_id)
        samples.append({
            "sample_id": sample_id, "original_image": image.as_posix(), "metadata": metadata.as_posix(),
            "rerender_image": (RUN / "images" / image.name).as_posix(),
            "original_image_sha256": digest(image), "metadata_sha256": digest(metadata),
        })
    selection = {
        "selection_seed": SELECTION_SEED, "sampling": "five distinct random IDs from the entire train split; fixed before re-rendering",
        "samples": samples, "formal_manifest_sha256": digest(FORMAL / "manifest.json"),
        "source_sha256": {name: digest(name) for name in SOURCES},
    }
    if (RUN / "selection.json").exists():
        if read_json(RUN / "selection.json") != selection:
            raise ValueError("Existing reproduction run differs; preserve its results before changing it")
    else:
        for path in (RUN / "images", RUN / "logs", RUN / "source"):
            path.mkdir(parents=True, exist_ok=True)
        for name in SOURCES:
            shutil.copyfile(name, RUN / "source" / name)
        save_json(RUN / "selection.json", selection)
    print(f"Reproduction checks prepared: train IDs {selected_samples()}", flush=True)


def run():
    import fcntl

    with (RUN / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selection = read_json(RUN / "selection.json")
        if digest(FORMAL / "manifest.json") != selection["formal_manifest_sha256"]:
            raise ValueError("Formal manifest changed")
        for name, checksum in selection["source_sha256"].items():
            if digest(RUN / "source" / name) != checksum:
                raise ValueError(f"Frozen reproduction code changed: {name}")
        formal = formal_module()
        manifest = formal.load_manifest()
        config = read_json(FORMAL / "scene_config.json")
        validate_originals(selection)
        for item in selection["samples"]:
            formal.check_pair("train", item["sample_id"], manifest, config)
            command = [str(formal.BLENDER.resolve()), "-b", "--factory-startup", "--python-exit-code", "1",
                       "--python-expr", "import bpy; assert bpy.app.version_string == '5.0.1'",
                       "--python", str((FORMAL / "source/generate.py").resolve()), "--",
                       "--rerender-json", str(Path(item["metadata"]).resolve()),
                       "--output-file", str(Path(item["rerender_image"]).resolve()),
                       "--mesh", str(formal.MESH.resolve()), "--device", "CUDA"]
            log_path = RUN / "logs" / f"{item['sample_id']:08d}.log"
            print(f"Re-rendering train {item['sample_id']:08d}; log: {log_path}", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        command = [str(formal.BLENDER.resolve()), "-b", "--factory-startup", "--python-exit-code", "1",
                   "--python", str((RUN / "source/repro_metrics.py").resolve()), "--",
                   "--selection", str((RUN / "selection.json").resolve()),
                   "--output", str((RUN / "metrics.json").resolve())]
        subprocess.run(command, check=True)
        validate_originals(selection)
        summary = read_json(RUN / "metrics.json")
        summary.update({"original_images_and_json_unchanged": True,
                        "selection_file": (RUN / "selection.json").as_posix(),
                        "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
        save_json(RUN / "result.json", summary)
        if not summary["all_above_40_db"]:
            raise RuntimeError("A JSON re-render is at or below 40 dB; inspect result.json and render logs")
        print("Reproducibility checks passed: 5/5 training samples above 40 dB; originals unchanged", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run"])
    args = parser.parse_args()
    prepare() if args.command == "prepare" else run()
