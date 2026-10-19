"""E4.1 supervisor: frozen orbit JSON, resumable Cycles render and standalone cache audit."""

from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import traceback
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cache_data import digest, read_json, write_json
from evaluation.orbit import FRAME_COUNT, ORBIT_DIRECTORY, committed_frame, first_two_light, make_frames, orbit_spec, validate_frames

DIRECTORY = ROOT / ORBIT_DIRECTORY
NETWORK_SHA = "71c129b69014b60ec7c4ca16536490d28990857d755bad85ce354545857148ec"
FORMAL_SHA = "c8aefe94fd02e23f43bfce5ea06c7e6dda2ef7a9a0c8afff609b93b405a23ea7"
NATIVE_HELPER_SHA = "892df4defd1a1608aad44ce7f21520ceec1f6b195ad8a3168b49013a807de296"
SOURCE_NAMES = ("evaluation/orbit.py", "cluster/render_orbit.py", "cluster/render_orbit_worker.py", "tests/test_orbit.py")


def tests(patterns):
    suite = unittest.TestSuite(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=pattern) for pattern in patterns)
    run = unittest.TextTestRunner(verbosity=2).run(suite)
    result = dict(run=run.testsRun, skipped=len(run.skipped), failures=len(run.failures), errors=len(run.errors))
    if not run.testsRun or not run.wasSuccessful() or run.skipped:
        raise RuntimeError("All orbit/processing tests must pass without skips")
    return result


def verify_protected(contract):
    for name, expected in contract["protected_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError("Protected orbit input changed: " + name)


def prepare():
    protected = {}

    def protect(path, expected=None):
        checksum = digest(path)
        name = path.relative_to(ROOT).as_posix()
        if expected is not None and checksum != expected:
            raise ValueError("Pinned input mismatch: " + name)
        protected[name] = checksum
        return checksum

    network_path = ROOT / "outputs/speed/network_result_971879.json"
    protect(network_path, NETWORK_SHA)
    network = read_json(network_path)
    # Protect established quality/training provenance without importing torch or loading weights.
    for name, checksum in network["protected_sha256"].items():
        protect(ROOT / name, checksum)
    formal_path = ROOT / "outputs/final_render/manifest.json"
    protect(formal_path, FORMAL_SHA)
    formal = read_json(formal_path)
    config_path = ROOT / "outputs/final_render/scene_config.json"
    protect(config_path, formal["config_sha256"])
    config = read_json(config_path)
    if config != read_json(ROOT / "calibration/scene_config.json") or config["render"] != {
        "resolution": 512, "samples": 128, "noise_threshold": .01, "denoise": True,
        "file_format": "PNG", "color_depth": "16", "view_transform": "AgX", "look": "AgX - Base Contrast", "exposure": 0.0,
    }:
        raise ValueError("Unexpected frozen scene/render settings")
    for name, checksum in formal["source_sha256"].items():
        protect(ROOT / "outputs/final_render/source" / name, checksum)
        protect(ROOT / name, checksum)
    mesh = ROOT / "assets/dragon_recon/dragon_vrip.ply"
    protect(mesh, formal["mesh_sha256"])
    protect(ROOT / "cluster/benchmark_cycles_worker.py", NATIVE_HELPER_SHA)
    cache_contract = read_json(ROOT / "data/cache128/contract.json")
    protect(ROOT / "verify_part1_external.py", cache_contract["source_sha256"]["verify_part1_external.py"])
    cache_manifest = read_json(ROOT / "data/cache128/manifest.json")
    sources_path = ROOT / "data/cache128/test/sources.json"
    protect(sources_path, cache_manifest["splits"]["test"]["cache_sha256"]["sources.json"])
    sources = read_json(sources_path)
    if len(sources) != 1000 or [s["sample_id"] for s in sources] != list(range(1000)):
        raise ValueError("Unexpected cached test source order")
    prefix = []
    for index in range(1000):
        path = ROOT / "data/final/test/metadata" / f"{index:08d}.json"
        protect(path, sources[index]["metadata_sha256"])
        record = read_json(path)
        if (record["sample_id"] != index or record["split"] != "test"
                or record["scene_config"] != config or record["render_settings"] != config["render"]
                or record["image"] != f"test/images/{index:08d}.png"
                or record["mesh_sha256"] != formal["mesh_sha256"] or record["blender_version"] != "5.0.1"
                or record["render_device"] != "CUDA"):
            raise ValueError("Test base provenance differs")
        prefix.append(record)
        if len(record["lights"]) == 2:
            break
    base = first_two_light(prefix)
    base_id = base["sample_id"]
    protect(ROOT / "data/final/test/images" / f"{base_id:08d}.png", sources[base_id]["image_sha256"])
    frames = make_frames(base, config)
    metadata_hashes = [hashlib.sha256((json.dumps(r, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()).hexdigest() for r in frames]
    contract = {"orbit_spec": orbit_spec(), "scene_config": config, "mesh_path": mesh.relative_to(ROOT).as_posix(),
                "base_test_sample_id": base_id, "base_metadata_path": f"data/final/test/metadata/{base_id:08d}.json",
                "test_metadata_prefix_checked": list(range(base_id+1)),
                "frame_metadata_sha256": metadata_hashes,
                "source_sha256": {name: protect(ROOT / name) for name in SOURCE_NAMES},
                "checkpoint_identities_for_later_step": network["checkpoint_identities"],
                "protected_sha256": protected}
    path = DIRECTORY / "contract.json"
    if path.exists():
        if read_json(path) != contract:
            raise ValueError("Existing orbit contract differs; preserve it, do not overwrite")
    elif any(p.name != ".render.lock" for p in DIRECTORY.iterdir()):
        raise ValueError("Orbit contents exist without a contract; preserve them")
    else:
        write_json(path, contract)
    for folder in ("metadata", "images", "completed", "partial", "cache128"):
        (DIRECTORY / folder).mkdir(exist_ok=True)
    # Atomic JSON publication can leave a known .tmp file after an interruption.
    for folder in ("metadata", "completed"):
        for index in range(FRAME_COUNT):
            temporary = DIRECTORY / folder / f"{index:08d}.json.tmp"
            if temporary.exists():
                preserved = DIRECTORY / "partial" / (folder + "_" + temporary.name + "." + os.environ["SLURM_JOB_ID"])
                if preserved.exists():
                    raise FileExistsError("Preserve interrupted JSON files: " + str(preserved))
                temporary.rename(preserved)
    for index, record in enumerate(frames):
        path = DIRECTORY / "metadata" / f"{index:08d}.json"
        if path.exists():
            if digest(path) != metadata_hashes[index]:
                raise ValueError("Existing orbit JSON differs; preserve it")
        else:
            write_json(path, record)
    for folder, suffix in (("metadata", ".json"), ("images", ".png"), ("completed", ".json")):
        expected = {f"{i:08d}{suffix}" for i in range(FRAME_COUNT)}
        if any(p.name not in expected for p in (DIRECTORY / folder).iterdir()):
            raise ValueError("Unexpected file in orbit " + folder)
    return contract


def audit():
    """Run only with the existing standalone NumPy/OIIO interpreter, never bpy."""
    import numpy as np
    import OpenImageIO as oiio
    from encoding import encode_record
    from preprocessing import downsample_rgb16, read_rgb16

    if "bpy" in sys.modules:
        raise RuntimeError("Native image audit/preprocessing must run outside Blender")
    unit = tests(("test_encoding.py", "test_preprocessing.py", "test_orbit.py"))
    contract_path = DIRECTORY / "contract.json"
    contract = read_json(contract_path)
    verify_protected(contract)
    contract_sha = digest(contract_path)
    base = read_json(ROOT / contract["base_metadata_path"])
    frames = [read_json(DIRECTORY / "metadata" / f"{i:08d}.json") for i in range(FRAME_COUNT)]
    validate_frames(frames, base)
    images = np.empty((96, 128, 128, 3), dtype=np.uint8)
    inputs = np.empty((96, 62), dtype=np.float32)
    original_hashes = []
    for index, record in enumerate(frames):
        marker = committed_frame(DIRECTORY, index, contract_sha, contract["frame_metadata_sha256"][index])
        if marker is None:
            raise ValueError("Missing committed orbit frame")
        path = DIRECTORY / "images" / f"{index:08d}.png"
        native = read_rgb16(path, resolution=512)
        if native.dtype != np.uint16 or native.shape != (512, 512, 3):
            raise ValueError("Native orbit PNG format differs")
        images[index] = downsample_rgb16(native, output_size=128)
        inputs[index] = encode_record(record)
        original_hashes.append(marker["image_sha256"])
        if digest(path) != marker["image_sha256"]:
            raise ValueError("Orbit image changed during decoding")
    if not np.isfinite(inputs).all() or np.any(np.abs(inputs) > 1+1e-6):
        raise ValueError("Invalid orbit input matrix")
    for name, values in (("images.npy", images), ("inputs.npy", inputs)):
        path = DIRECTORY / "cache128" / name
        if path.exists():
            existing = np.load(path, allow_pickle=False)
            if existing.dtype != values.dtype or not np.array_equal(existing, values):
                raise ValueError("Existing orbit cache differs; preserve it")
        else:
            temporary = path.with_name(name + "." + os.environ["SLURM_JOB_ID"] + ".tmp")
            with temporary.open("xb") as stream:
                np.save(stream, values, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.rename(path)
    # Twelve fixed truth thumbnails for later visual review, in row-major order.
    ids = list(range(0, 96, 8))
    preview = images[ids].reshape(3, 4, 128, 128, 3).transpose(0, 2, 1, 3, 4).reshape(384, 512, 3)
    payload = b"".join(b"\0" + row.tobytes() for row in preview)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind+data) & 0xffffffff)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 512, 384, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(payload)) + chunk(b"IEND", b"")
    preview_path = DIRECTORY / "truth_preview.png"
    if preview_path.exists() and preview_path.read_bytes() != png:
        raise ValueError("Existing truth preview differs; preserve it")
    if not preview_path.exists():
        temporary = DIRECTORY / ("truth_preview." + os.environ["SLURM_JOB_ID"] + ".tmp")
        with temporary.open("xb") as stream:
            stream.write(png)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.rename(preview_path)
    verify_protected(contract)
    result = {"status": "PASS", "analysis_outside_Blender": True, "python": sys.executable,
              "python_version": sys.version, "numpy_version": np.__version__, "openimageio_version": oiio.VERSION_STRING,
              "unit_tests": unit, "contract_sha256": contract_sha, "base_test_sample_id": base["sample_id"],
              "native_frames_decoded": 96, "native_shape": [512, 512, 3], "native_dtype": "uint16",
              "image_shape": list(images.shape), "image_dtype": str(images.dtype),
              "input_shape": list(inputs.shape), "input_dtype": str(inputs.dtype),
              "input_min": float(inputs.min()), "input_max": float(inputs.max()),
              "original_image_sha256": original_hashes, "cache_sha256": {name: digest(DIRECTORY / "cache128" / name) for name in ("images.npy", "inputs.npy")},
              "preview_frame_indices_row_major": ids, "preview_sha256": digest(preview_path),
              "protected_inputs_unchanged": True, "predictions_started": False, "E4_complete": False}
    write_json(DIRECTORY / "audit.json", result)
    print("Standalone E4 native audit/cache: PASS", flush=True)


def run(result):
    import fcntl
    result["unit_tests"] = tests(("test_orbit.py",))
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((DIRECTORY / ".render.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free = shutil.disk_usage(DIRECTORY).free
        if free < 256*1024*1024:
            raise OSError("Require 256 MiB filesystem headroom for orbit outputs; personal quota not measured")
        contract = prepare()
        contract_sha = digest(DIRECTORY / "contract.json")
        result.update(contract_sha256=contract_sha, source_sha256=contract["source_sha256"],
                      base_test_sample_id=contract["base_test_sample_id"], orbit_spec=contract["orbit_spec"],
                      filesystem_free_bytes=free)
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
        environment.pop("PYTHONPATH", None)
        commands = [
            ("blender", [str(ROOT / "tools/blender-5.0.1-linux-x64/blender"), "-b", "--factory-startup", "-t", "2",
                         "--python-exit-code", "1", "--python", str(ROOT / "cluster/render_orbit_worker.py")]),
            ("audit", [str(ROOT / "tools/blender-5.0.1-linux-x64/5.0/python/bin/python3.11"), "-B", "-s", "-u",
                       str(ROOT / "cluster/render_orbit.py"), "--audit"]),
        ]
        for name, command in commands:
            log = DIRECTORY / (name + "_" + result["job_id"] + ".log")
            if log.exists():
                raise FileExistsError("Preserve existing invocation log: " + str(log))
            print("E4.1", name, "log:", log, flush=True)
            with log.open("x", encoding="utf-8") as stream:
                subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)
        render = read_json(DIRECTORY / ("render_" + result["job_id"] + ".json"))
        checked = read_json(DIRECTORY / "audit.json")
        if (render["status"] != "PASS" or render["completed_frames"] != 96 or not render["all_frames_fully_visible"]
                or checked["status"] != "PASS" or checked["native_frames_decoded"] != 96
                or checked["contract_sha256"] != contract_sha or checked["E4_complete"]):
            raise ValueError("E4 ground-truth worker/audit incomplete")
        verify_protected(contract)
        if digest(DIRECTORY / "contract.json") != contract_sha:
            raise ValueError("Orbit contract changed")
        files = {p.relative_to(DIRECTORY).as_posix(): digest(p) for p in DIRECTORY.rglob("*")
                 if p.is_file() and p.name not in {".render.lock", "manifest.json"}}
        write_json(DIRECTORY / "manifest.json", {"status": "PASS", "contract_sha256": contract_sha, "files": files})
        result.update(status="PASS", ground_truth_complete=True, render=render, audit=checked,
                      protected_inputs_unchanged=True, manifest_sha256=digest(DIRECTORY / "manifest.json"),
                      output_directory=str(DIRECTORY), artifact_bytes=sum(p.stat().st_size for p in DIRECTORY.rglob("*") if p.is_file()))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--show-result" and sys.argv[2].isdecimal():
        saved = read_json(ROOT / "outputs/orbit" / ("result_" + sys.argv[2] + ".json"))
        if "render" in saved:
            saved["render"].pop("framing", None)
        if "audit" in saved:
            saved["audit"].pop("original_image_sha256", None)
        print(json.dumps(saved, indent=2, allow_nan=False))
        return 0
    if not os.environ.get("SLURM_JOB_ID", "").isdecimal():
        raise SystemExit("Run E4.1 through a Slurm compute allocation; --show-result JOBID is read-only")
    if sys.argv[1:] == ["--audit"]:
        audit()
        return 0
    if len(sys.argv) != 1:
        raise SystemExit("Usage: render_orbit.py [--show-result JOBID]")
    if "bpy" in sys.modules:
        raise RuntimeError("Run the supervisor outside Blender")
    result = {"status": "FAILED", "scope": "E4.1 ground truth", "job_id": os.environ["SLURM_JOB_ID"],
              "host": platform.node(), "python": sys.executable, "ground_truth_complete": False,
              "E4_complete": False, "predictions_started": False, "video_created": False,
              "training_started": False, "new_downloads": False}
    try:
        def offline(event, args):
            if event in {"urllib.Request", "socket.getaddrinfo", "socket.connect", "socket.sendto"}:
                raise RuntimeError("Offline E4 blocked a network request")
        sys.addaudithook(offline)
        run(result)
    except Exception as error:
        result["error"] = repr(error)
        render_path = DIRECTORY / ("render_" + result["job_id"] + ".json")
        if render_path.exists():
            result["render"] = read_json(render_path)
        traceback.print_exc()
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    path = ROOT / "outputs/orbit" / ("result_" + result["job_id"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, result)
    print("Result:", path, "; status:", result["status"], flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
