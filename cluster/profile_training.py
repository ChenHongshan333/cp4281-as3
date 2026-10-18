"""Bounded 128px training-resource probes; no formal run or test/OOD access."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from cache_data import digest, read_json, write_json
from training.config import TrainConfig
from training.profile_plan import choose_candidate, estimate_run, has_headroom

WARMUP = 2
TIMED = 5
CANDIDATES = (64, 32, 16, 8, 4, 2, 1)


def worker(args):
    import torch
    from training.core import Trainer, seed_everything
    from training.data import CachedSplit
    from training.loss import RenderLoss, offline_lpips
    from training.runner import build_model

    config = replace(TrainConfig(), model=args.model, purpose="smoke", micro_batch=args.micro_batch,
                     image_size=128, precision="bf16", attention_backend="auto", validation_limit=64)
    output = args.output.resolve()
    allowed = (ROOT / "outputs/training_profile").resolve()
    if not output.is_relative_to(allowed) or output.exists():
        raise ValueError("Use a new worker result path under outputs/training_profile")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {"status": "ERROR", "model": args.model, "micro_batch": args.micro_batch,
              "config": config.to_dict(), "formal_training_started": False,
              "test_ood_read": False, "warmup_updates_completed": 0, "timed_updates_completed": 0}
    train_data = validation_data = None
    stage = "setup"
    try:
        if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
            raise RuntimeError("Use verified vipe Python through typed Slurm GPU allocation")
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        seed_everything(config.seed)
        free, total = torch.cuda.mem_get_info()
        result.update(gpu_free_before_model_bytes=free, gpu_total_bytes=total,
                      device=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
                      cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                      capability=list(torch.cuda.get_device_capability(0)))
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The verified A100 allocation must support bf16")
        cache = ROOT / "data/cache128"
        contract = read_json(cache / "contract.json")
        if digest(ROOT / "calibration/scene_config.json") != contract["config_sha256"]:
            raise ValueError("Frozen configuration differs from the cache")
        train_data, validation_data = CachedSplit(cache, "train"), CachedSplit(cache, "validation", 64)
        model = build_model(config).to("cuda")
        perceptual, weights = offline_lpips(ROOT, "cuda")
        trainer = Trainer(model, RenderLoss(perceptual, config.lpips_weight), config,
                          train_data, validation_data, "cuda",
                          {"purpose": "resource_profile_only", "train": train_data.identity,
                           "validation": validation_data.identity, "loss_weights": weights})
        torch.cuda.reset_peak_memory_stats()
        stage = "training"
        for _ in range(WARMUP):
            trainer.update()
            torch.cuda.synchronize()
            result["warmup_updates_completed"] += 1
        durations = []
        for _ in range(TIMED):
            torch.cuda.synchronize()
            start = time.perf_counter()
            trainer.update()
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - start)
            result["timed_updates_completed"] += 1
        result.update(update_seconds=durations, mean_update_seconds=statistics.mean(durations),
                      median_update_seconds=statistics.median(durations),
                      samples_per_second=config.batch_size / statistics.mean(durations))
        stage = "validation"
        with torch.no_grad():
            scene, _ = validation_data.batch(list(range(config.validation_batch)), "cuda", 128)
            trainer.ema.model(scene)  # Warm float32 inference kernels, outside measurement.
        del scene, _
        torch.cuda.synchronize()
        start = time.perf_counter()
        trainer.validate()  # Score is incidental; selection below uses time/memory only.
        torch.cuda.synchronize()
        result.update(validation_images=64, validation_seconds=time.perf_counter() - start,
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
        safe = has_headroom(result["peak_cuda_allocated_bytes"], result["peak_cuda_reserved_bytes"], free)
        result["headroom_safe"] = safe
        if safe:
            stage = "checkpoint"
            start = time.perf_counter()
            trainer.save(output.parent / "checkpoint")
            torch.cuda.synchronize()
            result["checkpoint_seconds_full_plus_best"] = time.perf_counter() - start
            result["checkpoint_bytes"] = sum(path.stat().st_size for path in (output.parent / "checkpoint").glob("*.pt"))
        result["status"] = "FIT"
    except torch.OutOfMemoryError as error:
        result.update(status="OOM", stage=stage, error=str(error),
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
        print(f"Expected capacity probe OOM: {args.model}, micro={args.micro_batch}, stage={stage}", flush=True)
    except Exception as error:
        result.update(status="ERROR", stage=stage, error=repr(error))
        traceback.print_exc()
    finally:
        if train_data is not None:
            train_data.close()
        if validation_data is not None:
            validation_data.close()
    write_json(output, result)
    print({key: result.get(key) for key in ("model", "micro_batch", "status", "headroom_safe", "mean_update_seconds")}, flush=True)
    return 1 if result["status"] == "ERROR" else 0


def profile(result):
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_profile_plan.py")
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    if not tests.wasSuccessful() or tests.skipped or tests.testsRun != 5:
        raise RuntimeError("All five planning tests must pass")
    result["planning_tests"] = {"run": tests.testsRun, "failures": 0, "errors": 0, "skipped": 0}
    folder = ROOT / "outputs/training_profile" / ("job_" + result["job_id"])
    if folder.exists():
        raise ValueError("Profile folder already exists; preserve the previous attempt")
    folder.mkdir(parents=True)
    if shutil.disk_usage(folder).free < 4 * 1024**3:
        raise OSError("Allow 4 GiB filesystem headroom for isolated probe checkpoints")
    sources = ["cluster/profile_training.py", "training/profile_plan.py", "tests/test_profile_plan.py",
               "train.py", "training/core.py", "training/runner.py", "training/data.py", "training/loss.py",
               "training/config.py", "models/query_token.py", "models/film_conv.py"]
    result["source_sha256"] = {name: digest(ROOT / name) for name in sources}
    cache_paths = [ROOT / "data/cache128" / split / name for split in ("train", "validation")
                   for name in ("images.npy", "inputs.npy", "sources.json", "manifest.json")]
    before = {str(path.relative_to(ROOT)): digest(path) for path in cache_paths}
    result["models"] = {}
    for model in ("query_token", "film_conv"):
        entry = {"trials": []}
        result["models"][model] = entry
        for micro in CANDIDATES:
            output = folder / model / f"micro_{micro}" / "result.json"
            command = [sys.executable, "-B", "-s", "-u", str(Path(__file__).resolve()),
                       "--worker", "--model", model, "--micro-batch", str(micro), "--output", str(output)]
            process = subprocess.run(command, cwd=ROOT, check=False)
            if not output.is_file():
                raise RuntimeError("Worker failed before writing its report: " + str(output))
            trial = read_json(output)
            entry["trials"].append(trial)
            if process.returncode or trial["status"] == "ERROR":
                raise RuntimeError("Non-capacity worker failure: " + str(output))
            safe_count = sum(value["status"] == "FIT" and value["headroom_safe"] for value in entry["trials"])
            if safe_count >= 2:
                break
        chosen = choose_candidate(entry["trials"])
        formal = replace(TrainConfig(), model=model, micro_batch=chosen["micro_batch"])
        config_path = folder / (model + "_proposed_formal.json")
        write_json(config_path, formal.to_dict())
        entry.update(proposed_config=formal.to_dict(), proposed_config_path=str(config_path),
                     selected_micro_batch=chosen["micro_batch"],
                     estimate=estimate_run(formal, chosen["mean_update_seconds"], chosen["validation_seconds"],
                                           chosen["validation_images"], chosen["checkpoint_seconds_full_plus_best"]))
    if before != {str(path.relative_to(ROOT)): digest(path) for path in cache_paths}:
        raise ValueError("Train/validation caches changed during the profile")
    if any(digest(ROOT / name) != checksum for name, checksum in result["source_sha256"].items()):
        raise ValueError("Sources changed during the profile")
    result.update(status="PASS", cache_unchanged=True, profile_root=str(folder),
                  artifact_bytes=sum(path.stat().st_size for path in folder.rglob("*") if path.is_file()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", choices=("query_token", "film_conv"))
    parser.add_argument("--micro-batch", type=int, choices=CANDIDATES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        if args.model is None or args.micro_batch is None or args.output is None:
            parser.error("Worker arguments missing")
        return worker(args)
    job = os.environ.get("SLURM_JOB_ID")
    if not job or not job.isdigit():
        raise SystemExit("Submit this resource profile through Slurm")
    result = {"status": "FAILED", "job_id": job, "host": platform.node(), "python": sys.executable,
              "formal_training_started": False, "test_ood_read": False, "new_downloads": False,
              "protocol": {"image_size": 128, "effective_batch": 64, "precision": "bf16", "attention_backend": "auto",
                           "warmup_updates": WARMUP, "timed_updates": TIMED, "candidate_micro_batches": list(CANDIDATES),
                           "stop_after_safe_candidates_per_model": 2, "validation_timing_images": 64,
                           "selection": "fastest mean update among measured candidates with allocated<=85% and reserved<=95% of initial free GPU memory"}}
    try:
        profile(result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    destination = ROOT / "outputs/training_profile" / f"result_{job}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    print("Result:", str(destination), flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
