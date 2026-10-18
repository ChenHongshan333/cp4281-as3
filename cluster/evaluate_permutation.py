"""Run only E6 through Slurm with the existing vipe environment; no downloads."""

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
              "new_downloads": False, "lpips_weights_loaded": False,
              "checkpoint_selection_changed": False, "model_forward_calls": 0}
    try:
        def audit(event, args):
            if event in {"urllib.Request", "socket.getaddrinfo", "socket.connect", "socket.sendto"}:
                raise RuntimeError("Offline E6 blocked a network operation: " + event)
        sys.addaudithook(audit)
        suite = unittest.TestSuite()
        for pattern in ("test_evaluation.py", "test_permutation.py"):
            suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=pattern))
        tests = unittest.TextTestRunner(verbosity=2).run(suite)
        result["unit_tests"] = {"run": tests.testsRun, "skipped": len(tests.skipped),
                                "failures": len(tests.failures), "errors": len(tests.errors)}
        if tests.testsRun != 28 or not tests.wasSuccessful() or tests.skipped:
            raise RuntimeError("All 28 metric/permutation/recovery tests must pass without skips")
        from evaluation.permutation_runner import run
        run(ROOT, result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    destination = ROOT / "outputs/permutation" / ("result_" + job_id + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, result)
    print(json.dumps({key: value for key, value in result.items() if key != "protected_sha256"},
                     indent=2, allow_nan=False), flush=True)
    print("Result:", destination, flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
