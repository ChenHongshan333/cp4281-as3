"""CPU-only Slurm entry point: build all four formal caches with existing dependencies."""

import fcntl
import os
from pathlib import Path
import platform
import shutil
import sys
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cache_data import COUNTS, build_split, digest, read_json, write_json
from encoding import encoding_spec, validate_training_config
from preprocessing import preprocessing_spec

CACHE = ROOT / "data/cache128"


def run(result):
    import numpy as np
    import OpenImageIO as oiio

    if not os.environ.get("SLURM_JOB_ID") or "bpy" in sys.modules:
        raise RuntimeError("Run standalone Python in a Slurm CPU job")
    result.update(numpy_version=np.__version__, openimageio_version=oiio.VERSION_STRING)
    suite = unittest.TestSuite(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=pattern)
                               for pattern in ("test_encoding.py", "test_preprocessing.py", "test_cache_data.py"))
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    result["unit_tests"] = {"run": tests.testsRun, "skipped": len(tests.skipped),
                            "failures": len(tests.failures), "errors": len(tests.errors)}
    if not tests.wasSuccessful() or tests.skipped or not tests.testsRun:
        raise RuntimeError("All cache/encoding/preprocessing tests must pass without skips")
    config_path = ROOT / "calibration/scene_config.json"
    config = read_json(config_path)
    validate_training_config(config)
    formal_path = ROOT / "outputs/final_render/manifest.json"
    formal = read_json(formal_path)
    # Pin to the completed Part 1 run, not an arbitrary matching dataset layout.
    if (digest(formal_path) != "c8aefe94fd02e23f43bfce5ea06c7e6dda2ef7a9a0c8afff609b93b405a23ea7"
            or formal["splits"] != COUNTS or formal["data_root"] != "data/final"
            or digest(config_path) != formal["config_sha256"]
            or digest(ROOT / "outputs/final_render/scene_config.json") != formal["config_sha256"]):
        raise ValueError("Frozen formal manifest/config mismatch")
    for name, checksum in formal["source_sha256"].items():
        if digest(ROOT / "outputs/final_render/source" / name) != checksum:
            raise ValueError("Frozen rendering source changed: " + name)
    source_names = ("cache_data.py", "encoding.py", "preprocessing.py", "verify_part1_external.py",
                    "cluster/build_cache.py", "tests/test_cache_data.py",
                    "tests/test_encoding.py", "tests/test_preprocessing.py")
    contract = {"version": "cache128_v1", "counts": COUNTS, "row_order": "row i = sample_id i",
                "source_root": "data/final", "formal_manifest_sha256": digest(formal_path),
                "scene_config": config, "config_sha256": digest(config_path),
                "encoding": encoding_spec(), "preprocessing": preprocessing_spec(),
                "source_sha256": {name: digest(ROOT / name) for name in source_names},
                "numpy_version": np.__version__, "openimageio_version": oiio.VERSION_STRING}
    CACHE.mkdir(parents=True, exist_ok=True)
    # Kernel lock releases even on SIGKILL/time limit; the lock file is harmless persistent metadata.
    with (CACHE / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract_path = CACHE / "contract.json"
        if contract_path.exists():
            if read_json(contract_path) != contract:
                raise ValueError("Cache contract differs; existing caches will not be overwritten")
        elif any(path.name != ".build.lock" for path in CACHE.iterdir()):
            raise ValueError("Cache contents exist without a contract; preserve them")
        else:
            write_json(contract_path, contract)
        # Conservative estimate: existing incomplete arrays may be rebuilt in place.
        required = sum(count * (128 * 128 * 3 + 62 * 4) for split, count in COUNTS.items()
                       if not (CACHE / split).exists()) + 8 * 1024 * 1024
        free = shutil.disk_usage(CACHE).free
        result["storage_preflight"] = {"filesystem_free_bytes": free,
                                       "required_free_bytes": required,
                                       "personal_quota_measured": False}
        if free < required:
            raise OSError("Insufficient filesystem free space for incomplete splits")
        result["contract"] = contract
        result["splits"] = {}
        for split, count in COUNTS.items():
            result["splits"][split] = build_split(ROOT / "data/final", CACHE, split, count, contract)
        # Confirm source code/config/manifest did not change while the job ran.
        if (any(digest(ROOT / name) != checksum for name, checksum in contract["source_sha256"].items())
                or digest(config_path) != contract["config_sha256"]
                or digest(formal_path) != contract["formal_manifest_sha256"]):
            raise ValueError("Processing code or provenance changed during the job")
        result.update(status="PASS", total_records=sum(COUNTS.values()),
                      total_array_bytes=sum(row["array_bytes"] for row in result["splits"].values()),
                      source_pairs_hash_verified=sum(COUNTS.values()), originals_unchanged=True)
        write_json(CACHE / "manifest.json", result)


def main():
    job_id = os.environ.get("SLURM_JOB_ID", "manual")
    if job_id != "manual" and not job_id.isdigit():
        raise SystemExit("Invalid job identifier")
    result = {"status": "FAILED", "job_id": job_id, "host": platform.node(),
              "python": sys.executable, "python_version": sys.version, "cache_root": str(CACHE),
              "training_started": False, "augmentation": False,
              "resume_policy": "verify/reuse completed splits; rebuild interrupted split"}
    try:
        run(result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    destination = ROOT / "outputs/cache_build" / f"result_{job_id}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, result)
    print("Result: " + str(destination), flush=True)
    print("Status: " + result["status"], flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
