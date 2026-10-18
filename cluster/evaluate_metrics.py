"""E1/E2/E5 for fixed EMA models and training-only baselines; resumable, no training."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def main():
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id or not job_id.isdecimal():
        raise SystemExit("Use vipe Python through Slurm on a compute GPU node")
    from cache_data import write_json
    result = {"status": "FAILED", "job_id": job_id, "host": platform.node(),
              "python": sys.executable, "python_version": sys.version, "splits_read": [],
              "training_started": False, "optimizer_created": False, "parameter_updates": 0,
              "new_downloads": False, "checkpoint_selection_changed": False}
    try:
        # Synthetic tests run before actual test/OOD arrays are read.
        suite = unittest.TestSuite()
        for pattern in ("test_evaluation.py", "test_evaluation_run.py"):
            suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=pattern))
        tests = unittest.TextTestRunner(verbosity=2).run(suite)
        result["unit_tests"] = {"run": tests.testsRun, "skipped": len(tests.skipped),
                                "failures": len(tests.failures), "errors": len(tests.errors)}
        if tests.testsRun != 29 or not tests.wasSuccessful() or tests.skipped:
            raise RuntimeError("All 29 evaluation/baseline/recovery tests must pass without skips")
        from evaluation.runner import run
        run(ROOT, result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    destination = ROOT / "outputs/evaluation" / ("result_" + job_id + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, result)
    # Protected file hashes live in the saved JSON; print the smaller metric summary.
    print(json.dumps({key: value for key, value in result.items() if key != "protected_sha256"},
                     indent=2, allow_nan=False), flush=True)
    print("Result:", destination, flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
