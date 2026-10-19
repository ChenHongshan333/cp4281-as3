"""E7.2 supervisor and analysis outside Blender; standard library only."""

from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import time
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def hardware_snapshot():
    output = {}
    for name, command in (("devices", ["nvidia-smi", "-L"]),
                          ("parent_gpu_and_driver", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])):
        response = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
        output[name] = {"exit_code": response.returncode, "stdout": response.stdout.strip(), "stderr": response.stderr.strip()}
    return output


def run(result):
    import fcntl
    from cache_data import digest, json_digest, read_json, write_json
    from encoding import encode_values
    from evaluation.cycles_speed import (FORMAL_MANIFEST_SHA, NETWORK_JOB, NETWORK_RESULT_SHA,
                                         analyze_records, check_native_cuda, check_same_hardware,
                                         compare_networks, cycles_spec, select_scenes, verify_network_cases)

    if "bpy" in sys.modules:
        raise RuntimeError("Cycles statistics/comparison must run outside Blender")
    output = ROOT / "outputs/speed" / ("cycles_" + result["job_id"])
    output.mkdir(parents=True, exist_ok=True)
    protected = {}

    def protect(path, expected=None):
        checksum = digest(path)
        name = str(path.relative_to(ROOT))
        if (expected is not None and checksum != expected) or (name in protected and protected[name] != checksum):
            raise ValueError("Pinned/protected Cycles input differs: " + name)
        protected[name] = checksum
        return checksum

    with ExitStack() as stack:
        lock = stack.enter_context((output / ".run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(p.name != ".run.lock" for p in output.iterdir()):
            raise ValueError("Job-specific Cycles directory contains results; preserve them")
        network_path = ROOT / "outputs/speed" / ("network_result_" + NETWORK_JOB + ".json")
        protect(network_path, NETWORK_RESULT_SHA)
        network = read_json(network_path)
        verify_network_cases(network)
        if (network["unit_tests"] != dict(run=11, skipped=0, failures=0, errors=0)
                or network["model_forward_calls"] != 488 or network["cycles_measured"]
                or not network["protected_inputs_unchanged"]):
            raise ValueError("Network reference is not the reviewed E7.1 run")
        before = hardware_snapshot()
        check_same_hardware(before, network["hardware_before"], platform.node(), network["host"])
        network_dir = ROOT / "outputs/speed" / ("network_" + NETWORK_JOB)
        protect(network_dir / "manifest.json", network["manifest_sha256"])
        network_manifest = read_json(network_dir / "manifest.json")
        if network_manifest["status"] != "PASS" or network_manifest["contract_sha256"] != network["contract_sha256"]:
            raise ValueError("Network artifact manifest differs")
        for name, checksum in network_manifest["files"].items():
            protect(network_dir / name, checksum)
        for name, checksum in network["source_sha256"].items():
            protect(ROOT / name, checksum)
        # Root encoding/cache helpers are pinned to the network quality provenance.
        for name in ("encoding.py", "preprocessing.py", "cache_data.py", "calibration/scene_config.json",
                     "data/cache128/validation/sources.json"):
            protect(ROOT / name, network["protected_sha256"][name])
        formal = ROOT / "outputs/final_render"
        protect(formal / "manifest.json", FORMAL_MANIFEST_SHA)
        manifest = read_json(formal / "manifest.json")
        protect(formal / "scene_config.json", manifest["config_sha256"])
        config = read_json(formal / "scene_config.json")
        if (config != read_json(ROOT / "calibration/scene_config.json") or config["render"]["resolution"] != 512
                or config["render"]["samples"] != 128 or config["render"]["noise_threshold"] != 0.01
                or config["render"]["denoise"] is not True or manifest["blender_version"] != "5.0.1"):
            raise ValueError("Frozen formal render configuration differs")
        for name, checksum in manifest["source_sha256"].items():
            protect(formal / "source" / name, checksum)
            protect(ROOT / name, checksum)
        mesh = ROOT / "assets/dragon_recon/dragon_vrip.ply"
        protect(mesh, manifest["mesh_sha256"])
        sources = read_json(ROOT / "data/cache128/validation/sources.json")
        if len(sources) != 1000 or [r["sample_id"] for r in sources] != list(range(1000)):
            raise ValueError("Validation source IDs differ")
        records, encoding_bytes = [], bytearray()
        for sample_id in range(64):
            path = ROOT / "data/final/validation/metadata" / f"{sample_id:08d}.json"
            protect(path, sources[sample_id]["metadata_sha256"])
            record = read_json(path)
            if (record["sample_id"] != sample_id or record["split"] != "validation"
                    or record["image"] != f"validation/images/{sample_id:08d}.png"
                    or record["scene_config"] != config or record["render_settings"] != config["render"]
                    or record["mesh_sha256"] != manifest["mesh_sha256"] or record["render_device"] != "CUDA"
                    or record["blender_version"] != "5.0.1"):
                raise ValueError("Validation JSON differs from frozen formal records")
            encoding_bytes.extend(struct.pack("<62f", *encode_values(record)))
            records.append(record)
        selected_digest = hashlib.sha256(encoding_bytes).hexdigest()
        if (network["encodings_read"]["split"] != "validation" or network["encodings_read"]["selected_sample_ids"] != list(range(64))
                or selected_digest != network["encodings_read"]["selected_float32_bytes_sha256"]):
            raise ValueError("JSON encodings do not match the exact E7.1 input pool")
        ids = select_scenes(records)
        selection = []
        for sample_id in ids:
            image = ROOT / "data/final/validation/images" / f"{sample_id:08d}.png"
            protect(image, sources[sample_id]["image_sha256"])
            selection.append({"sample_id": sample_id, "record": records[sample_id]})
        source_names = ("evaluation/cycles_speed.py", "cluster/benchmark_cycles.py",
                        "cluster/benchmark_cycles_worker.py", "tests/test_cycles_speed.py")
        code = {name: protect(ROOT / name) for name in source_names}
        reference = {name: network[name] for name in ("host", "cuda", "hardware_before")}
        request = {"cycles_spec": cycles_spec(), "network_result_sha256": NETWORK_RESULT_SHA,
                   "network_reference": reference, "selected_input_pool_sha256": selected_digest,
                   "scene_config": config, "mesh_path": str(mesh.relative_to(ROOT)),
                   "selection": selection, "source_sha256": code, "protected_sha256": dict(protected)}
        request_path = output / "request.json"
        write_json(request_path, request)
        protect(request_path)
        blender = ROOT / "tools/blender-5.0.1-linux-x64/blender"
        if not blender.is_file():
            raise FileNotFoundError(blender)
        command = [str(blender), "-b", "--factory-startup", "-t", "2", "--python-exit-code", "1",
                   "--python", str(ROOT / "cluster/benchmark_cycles_worker.py"), "--", "--request", str(request_path)]
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
        environment.pop("PYTHONPATH", None)
        log_path = output / "blender.log"
        print("E7.2 selected validation IDs:", ids, flush=True)
        print("Launching frozen Blender CUDA on", platform.node(), "; progress:", log_path, flush=True)
        started = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as stream:
            subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)
        process_seconds = time.perf_counter()-started
        raw_path = output / "raw.json"
        raw = read_json(raw_path)
        if (raw["status"] != "PASS" or raw["job_id"] != result["job_id"] or raw["host"] != network["host"]
                or raw["request_sha256"] != digest(request_path) or raw["blender_version"] != "5.0.1"
                or raw["render_backend"] != "CUDA" or raw["render_calls"] != 104
                or len(raw["warmup_records"]) != 8 or raw["images_written"]
                or raw["statistical_analysis_performed"] or not raw["protected_inputs_unchanged"]):
            raise ValueError("Cycles worker did not complete the prescribed measurement")
        check_native_cuda(raw["native_cuda"], network)
        warmups = [(r["resolution"], r["light_count"]) for r in raw["warmup_records"]]
        if warmups != [(res, n) for res in (128, 512) for n in range(1, 5)]:
            raise ValueError("Warmup coverage differs")
        summary = analyze_records(raw["records"], selection)
        comparison = compare_networks(summary, network)
        after = hardware_snapshot()
        check_same_hardware(after, network["hardware_before"], platform.node(), network["host"])
        if list(output.rglob("*.png")) or list(output.rglob("*.blend")):
            raise ValueError("Unexpected image/scene export in the timing output")
        for name, checksum in protected.items():
            if digest(ROOT / name) != checksum:
                raise ValueError("Protected original/cache/source/network result changed: " + name)
        # All summaries and CSV files are computed after Blender exits, with no bpy import.
        with (output / "per_render.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("resolution", "repeat", "sample_id", "light_count", "render_seconds", "preparation_seconds"))
            writer.writeheader()
            writer.writerows(raw["records"])
        analysis = {"status": "PASS", "scope": "E7", "E7_complete": True,
                    "cycles_spec": cycles_spec(), "cycles_summary": summary, "comparison": comparison,
                    "analysis_outside_Blender": True, "network_result_sha256": NETWORK_RESULT_SHA}
        write_json(output / "summary.json", analysis)
        files = {str(p.relative_to(output)): digest(p) for p in output.rglob("*") if p.is_file() and p.name != ".run.lock"}
        write_json(output / "manifest.json", {"status": "PASS", "files": files, "request_sha256": digest(request_path)})
        result.update(status="PASS", scope="E7.2", E7_complete=True, cycles_measured=True,
                      cycles_spec=cycles_spec(), selected_validation_ids=ids, cycles_summary=summary, comparison=comparison,
                      native_cuda=raw["native_cuda"], hardware_before=before, hardware_after=after,
                      blender_version=raw["blender_version"], render_backend="CUDA", scene_settings=raw["scene_settings"],
                      source_sha256=code, protected_inputs_unchanged=True, protected_sha256=protected,
                      network_result_sha256=NETWORK_RESULT_SHA, checkpoint_identities=network["checkpoint_identities"],
                      render_calls=104, warmup_render_calls=8, measured_render_calls=96,
                      blender_process_seconds_including_startup_warmup_and_IO=process_seconds,
                      output_directory=str(output), manifest_sha256=digest(output / "manifest.json"),
                      artifact_bytes=sum(p.stat().st_size for p in output.rglob("*") if p.is_file()))


def main():
    from cache_data import read_json, write_json
    if len(sys.argv) == 3 and sys.argv[1] == "--show-result" and sys.argv[2].isdecimal():
        path = ROOT / "outputs/speed" / ("cycles_result_" + sys.argv[2] + ".json")
        saved = read_json(path)
        print(json.dumps({k: v for k, v in saved.items() if k != "protected_sha256"}, indent=2, allow_nan=False))
        return 0
    if len(sys.argv) != 1:
        raise SystemExit("Usage: benchmark_cycles.py [--show-result JOBID]")
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id or not job_id.isdecimal():
        raise SystemExit("Run the standard-Python supervisor through a Slurm compute GPU allocation")
    result = {"status": "FAILED", "job_id": job_id, "host": platform.node(),
              "analysis_python": sys.executable, "analysis_python_version": sys.version,
              "analysis_outside_Blender": True, "E7_complete": False, "cycles_measured": False,
              "images_written": False, "training_started": False, "new_downloads": False,
              "model_forward_calls": 0, "E4_started": False}
    try:
        def audit(event, args):
            if event in {"urllib.Request", "socket.getaddrinfo", "socket.connect", "socket.sendto"}:
                raise RuntimeError("Offline E7.2 blocked a network operation: " + event)
        sys.addaudithook(audit)
        suite = unittest.TestSuite()
        for pattern in ("test_speed.py", "test_cycles_speed.py"):
            suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=pattern))
        tests = unittest.TextTestRunner(verbosity=2).run(suite)
        result["unit_tests"] = {"run": tests.testsRun, "skipped": len(tests.skipped),
                                "failures": len(tests.failures), "errors": len(tests.errors)}
        if tests.testsRun != 23 or not tests.wasSuccessful() or tests.skipped:
            raise RuntimeError("All 23 timing/selection/hardware/comparison tests must pass without skips")
        run(result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    destination = ROOT / "outputs/speed" / ("cycles_result_" + job_id + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, result)
    print(json.dumps({k: v for k, v in result.items() if k != "protected_sha256"}, indent=2, allow_nan=False), flush=True)
    print("Result:", destination, flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
