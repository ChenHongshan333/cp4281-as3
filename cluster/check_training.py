"""Check training/resume on tiny train/validation subsets, in separate processes.

Each model: a continuous 3-update run versus 1 update + a fresh-process resume
to update 3. These diagnostic checkpoints never enter the formal run directory.
"""

from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def equal_tree(first, second, path="state"):
    import torch

    if torch.is_tensor(first):
        if not torch.is_tensor(second) or not torch.equal(first, second):
            difference = (first.double() - second.double()).abs().max().item() if first.numel() else 0
            raise ValueError(f"Resume tensor mismatch: {path}, max_abs={difference}")
    elif isinstance(first, dict):
        if first.keys() != second.keys():
            raise ValueError("Resume mapping mismatch: " + path)
        for key in first:
            equal_tree(first[key], second[key], path + "." + str(key))
    elif isinstance(first, (list, tuple)):
        if len(first) != len(second):
            raise ValueError("Resume sequence length mismatch: " + path)
        for index, (a, b) in enumerate(zip(first, second)):
            equal_tree(a, b, path + f"[{index}]")
    elif first != second:
        raise ValueError("Resume value mismatch: " + path)


def check(result):
    import torch
    from cache_data import digest, read_json, write_json
    from training.config import TrainConfig
    from training.core import load_checkpoint

    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Use the existing vipe interpreter through typed Slurm GPU allocation")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    result.update(torch_version=str(torch.__version__), device=torch.cuda.get_device_name(0))
    sources = ["train.py", *[str(path.relative_to(ROOT)).replace("\\", "/")
                            for path in sorted((ROOT / "training").glob("*.py"))],
               "tests/test_training.py", "cluster/check_training.py",
               "models/query_token.py", "models/film_conv.py"]
    result["source_sha256"] = {name: digest(ROOT / name) for name in sources}
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_training.py")
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    result["unit_tests"] = {"run": tests.testsRun, "skipped": len(tests.skipped),
                            "failures": len(tests.failures), "errors": len(tests.errors)}
    if not tests.wasSuccessful() or tests.skipped or tests.testsRun != 17:
        raise RuntimeError("All 17 training tests must pass without skips")
    directory = ROOT / "outputs/training_check" / ("job_" + result["job_id"])
    if directory.exists():
        raise ValueError("This job's diagnostic directory already exists; preserve it")
    directory.mkdir(parents=True)
    free = shutil.disk_usage(directory).free
    result["filesystem_free_bytes"] = free
    if free < 3 * 1024**3:
        raise OSError("Allow 3 GiB filesystem headroom for diagnostic checkpoints")
    cache_paths = [ROOT / "data/cache128" / split / name for split in ("train", "validation")
                   for name in ("images.npy", "inputs.npy", "sources.json", "manifest.json")]
    before = {str(path.relative_to(ROOT)): digest(path) for path in cache_paths}
    result["models"] = {}
    for name in ("query_token", "film_conv"):
        # Full channel/depth defaults, with the assignment's 64x64 debug mode.
        config = replace(TrainConfig(), model=name, purpose="smoke", image_size=64,
                         batch_size=2, micro_batch=1, validation_every=2, validation_batch=2,
                         save_every=1, log_every=1, train_limit=8, validation_limit=4,
                         attention_backend="math")
        config_path = directory / (name + ".json")
        write_json(config_path, config.to_dict())
        continuous, resumed = directory / (name + "_continuous"), directory / (name + "_resumed")
        phases = []
        for run_directory, stop, resume in ((continuous, 3, False), (resumed, 1, False), (resumed, 3, True)):
            command = [sys.executable, "-B", "-s", "-u", str(ROOT / "train.py"),
                       "--config", str(config_path), "--run-dir", str(run_directory), "--stop-step", str(stop)]
            if resume:
                command.append("--resume")
            print("Diagnostic subprocess:", " ".join(command), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
            phase = read_json(run_directory / "last_invocation.json")
            if phase["step"] != stop or phase["stop_reason"] != "requested_step":
                raise ValueError("Diagnostic process stopped unexpectedly")
            phases.append(phase)
        first, second = load_checkpoint(continuous / "latest.pt"), load_checkpoint(resumed / "latest.pt")
        for key in ("schema", "config", "provenance", "model", "ema", "optimizer", "stream", "rng",
                    "step", "validation_history", "train_history", "last_update"):
            equal_tree(first[key], second[key], name + "." + key)
        for key in ("step", "score", "filename"):
            equal_tree(first["best"][key], second["best"][key], name + ".best." + key)
        best_first = load_checkpoint(continuous / first["best"]["filename"])
        best_second = load_checkpoint(resumed / second["best"]["filename"])
        equal_tree(best_first, best_second, name + ".best_ema_checkpoint")
        if first["step"] != 3 or first["best"]["step"] != 2 or len(first["validation_history"]) != 1:
            raise ValueError("Unexpected diagnostic optimizer/validation schedule")
        if (not first["optimizer"]["state"]
                or not all(int(state["step"].item()) == 3 for state in first["optimizer"]["state"].values())):
            raise ValueError("Optimizer update counters differ from completed steps")
        result["models"][name] = {"status": "PASS", "config": config.to_dict(), "phases": phases,
                                  "resume_exact": True, "best_ema_exact": True,
                                  "continuous_latest_sha256": digest(continuous / "latest.pt"),
                                  "resumed_latest_sha256": digest(resumed / "latest.pt")}
        del first, second, best_first, best_second
    if before != {str(path.relative_to(ROOT)): digest(path) for path in cache_paths}:
        raise ValueError("Training/validation caches changed during the diagnostic")
    if any(digest(ROOT / name) != checksum for name, checksum in result["source_sha256"].items()):
        raise ValueError("Source code changed during the check")
    result.update(status="PASS", cache_unchanged=True, checkpoint_root=str(directory),
                  diagnostic_model_optimizer_updates_total=12,
                  artifact_bytes=sum(path.stat().st_size for path in directory.rglob("*") if path.is_file()))


def main():
    from cache_data import write_json

    job_id = os.environ.get("SLURM_JOB_ID", "manual")
    if job_id != "manual" and not job_id.isdigit():
        raise SystemExit("Invalid job identifier")
    result = {"status": "FAILED", "job_id": job_id, "host": platform.node(),
              "python": sys.executable, "python_version": sys.version,
              "purpose": "training_resume_diagnostic", "formal_training_started": False,
              "test_ood_read": False, "new_downloads": False}
    try:
        check(result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    destination = ROOT / "outputs/training_check" / f"result_{job_id}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    print("Result:", str(destination), flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
