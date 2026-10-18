"""Run encoder unit tests and read-only checks on all formal JSON metadata."""

import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import traceback
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXPECTED_COUNTS = {"train": 10000, "validation": 1000, "test": 1000, "ood": 500}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(result):
    import numpy as np
    from encoding import encode_record, encoding_spec, validate_training_config

    config_path = ROOT / "calibration/scene_config.json"
    validate_training_config(json.loads(config_path.read_text(encoding="utf-8")))
    result["encoding_spec"] = encoding_spec()
    result["numpy_version"] = np.__version__
    result["source_sha256"] = {str(path.relative_to(ROOT)): digest(path) for path in (
        ROOT / "encoding.py", ROOT / "tests/test_encoding.py", ROOT / "sampler.py",
        Path(__file__).resolve(), config_path)}
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_encoding.py")
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    result["unit_tests"] = {"run": tests.testsRun, "skipped": len(tests.skipped),
                            "failures": len(tests.failures), "errors": len(tests.errors)}
    if not tests.wasSuccessful() or tests.skipped or not tests.testsRun:
        raise ValueError("All encoder unit tests, including NumPy adapters, must pass without skips")

    result["splits"] = {}
    for split, expected_count in EXPECTED_COUNTS.items():
        directory = ROOT / "data/final" / split / "metadata"
        paths = sorted(directory.glob("*.json"))
        if len(paths) != expected_count:
            raise ValueError(f"{split}: expected {expected_count} metadata files, found {len(paths)}")
        summary = {"records": 0, "shape": [62], "dtype": "float32",
                   "light_counts": {str(count): 0 for count in range(1, 5)},
                   "input_min": None, "input_max": None,
                   "records_outside_minus1_plus1": 0}
        result["splits"][split] = summary
        for index, path in enumerate(paths):
            if path.name != f"{index:08d}.json":
                raise ValueError(f"{split}: unexpected filename {path.name}")
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["split"] != split or record["sample_id"] != index:
                raise ValueError(f"{path}: split/sample_id mismatch")
            vector = encode_record(record)
            count = len(record["lights"])
            if vector.shape != (62,) or vector.dtype != np.dtype("float32") or not np.isfinite(vector).all():
                raise ValueError(f"{path}: shape/dtype/finiteness check failed")
            if not np.array_equal(vector[10::13], [1] * count + [0] * (4 - count)):
                raise ValueError(f"{path}: active-slot flags mismatch")
            if not np.all(vector[10 + count * 13:] == 0):
                raise ValueError(f"{path}: inactive slots are not all zero")
            if vector[6] < 0 or any(vector[17 + 13 * slot] < 0 for slot in range(count)):
                raise ValueError(f"{path}: negative canonical quaternion w")
            outside = bool(np.any((vector < -1 - 1e-6) | (vector > 1 + 1e-6)))
            if outside and split != "ood":
                raise ValueError(f"{path}: in-distribution input is outside [-1,1]")
            summary["records"] += 1
            summary["light_counts"][str(count)] += 1
            low, high = float(vector.min()), float(vector.max())
            summary["input_min"] = low if summary["input_min"] is None else min(summary["input_min"], low)
            summary["input_max"] = high if summary["input_max"] is None else max(summary["input_max"], high)
            summary["records_outside_minus1_plus1"] += int(outside)
        print(f"Metadata encoding passed: {split}, {expected_count} records", flush=True)
    result["formal_records_encoded"] = sum(item["records"] for item in result["splits"].values())
    result["status"] = "PASS"


def main():
    job_id = os.environ.get("SLURM_JOB_ID", "manual")
    if job_id != "manual" and not job_id.isdigit():
        raise SystemExit("Unexpected Slurm job identifier")
    result = {"status": "FAILED", "job_id": job_id, "host": platform.node(),
              "python": sys.executable, "python_version": sys.version,
              "images_read": False, "image_cache_created": False,
              "input_matrix_saved": False, "training_started": False}
    try:
        check(result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    destination = ROOT / "outputs/encoding_check" / f"result_{job_id}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    print("Result: " + str(destination), flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
