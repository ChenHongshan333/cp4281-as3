"""Validate selected EMA checkpoints/metrics using validation only; no test/OOD reads."""

from datetime import datetime, timezone
import importlib.metadata as metadata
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

from cache_data import digest, read_json, write_json
from evaluation.protocol import metric_spec, validate_completion, validate_ema_metadata


def check(result):
    import numpy as np
    import torch
    from evaluation.metrics import per_image_psnr, per_image_ssim, per_image_lpips, mean_scores
    from training.config import TrainConfig
    from training.core import load_checkpoint, seed_everything
    from training.data import CachedSplit
    from training.loss import offline_lpips
    from training.runner import build_model

    if not torch.cuda.is_available():
        raise RuntimeError("Use the verified vipe Python in a typed Slurm GPU allocation")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_everything(4281)
    spec = metric_spec()
    sources = ("evaluation/__init__.py", "evaluation/protocol.py", "evaluation/metrics.py",
               "tests/test_evaluation.py", "cluster/check_evaluation.py")
    result.update(metric_spec=spec, source_sha256={name: digest(ROOT / name) for name in sources},
                  versions={name: metadata.version(name) for name in
                            ("torch", "torchvision", "lpips", "numpy", "scikit-image", "scipy")},
                  cuda={"runtime": torch.version.cuda, "device": torch.cuda.get_device_name(0),
                        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
                  inference={"dtype": "float32", "attention_backend": "auto", "batch_size": 8,
                             "deterministic_algorithms": True, "tf32": False})
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_evaluation.py")
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    result["unit_tests"] = {"run": tests.testsRun, "skipped": len(tests.skipped),
                            "failures": len(tests.failures), "errors": len(tests.errors)}
    if tests.testsRun != 15 or not tests.wasSuccessful() or tests.skipped:
        raise RuntimeError("All 15 evaluation tests must pass without skips")

    expected = read_json(ROOT / "report/training_completion_969358_969359.reported.json")
    if expected["status"] != "COMPLETION_REPORTED":
        raise ValueError("Expected the reviewed formal-training completion record")
    protected = {}

    def protect(path):
        checksum = digest(path)
        key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        if key in protected and protected[key] != checksum:
            raise ValueError("Protected input changed between checks: " + key)
        protected[key] = checksum
        return checksum

    protect(ROOT / "report/training_completion_969358_969359.reported.json")
    for name in ("contract.json", "manifest.json", "validation/manifest.json",
                 "validation/images.npy", "validation/inputs.npy", "validation/sources.json"):
        if name.startswith("validation/") and "validation" not in result["splits_read"]:
            result["splits_read"].append("validation")
        protect(ROOT / "data/cache128" / name)
    validation = CachedSplit(ROOT / "data/cache128", "validation")
    metric, weight_identity = offline_lpips(ROOT, "cuda")
    result["loss_weights"] = weight_identity
    protect(ROOT / ".cache-training/torch/hub/checkpoints/vgg16-397923af.pth")
    protect(Path(metadata.distribution("lpips").locate_file("lpips/weights/v0.1/vgg.pth")))
    result["models"] = {}
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.inference_mode():
            # Confirm actual LPIPS assets are usable through the evaluation range wrapper.
            image = torch.linspace(0, 1, 3 * 128 * 128, device="cuda").reshape(1, 3, 128, 128)
            same = per_image_lpips(metric, image, image)
            different = per_image_lpips(metric, image, 1 - image)
            if abs(same[0]) > 1e-7 or different[0] <= 0:
                raise ValueError("Actual offline LPIPS identity/distinct-image sanity failed")
            result["synthetic_lpips"] = {"identical": same.tolist(), "different": different.tolist()}
            del image
            for name in ("query_token", "film_conv"):
                directory = ROOT / "checkpoints" / (name + "_v1")
                protect(directory / "last_invocation.json")
                protect(directory / "run.json")
                invocation = read_json(directory / "last_invocation.json")
                run = read_json(directory / "run.json")
                selected = validate_completion(invocation, expected["models"][name])
                config = TrainConfig(**run["config"])
                if config.to_dict() != TrainConfig(model=name).to_dict():
                    raise ValueError("Formal config differs from the reviewed default recipe")
                if validation.identity != run["provenance"]["validation"]:
                    raise ValueError("Validation cache differs from the training identity")
                for filename, checksum in run["provenance"]["source_sha256"].items():
                    if protect(ROOT / filename) != checksum:
                        raise ValueError("Source differs from training: " + filename)
                runtime = {"torch": str(torch.__version__), "numpy": np.__version__,
                           "lpips": metadata.version("lpips"), "torchvision": metadata.version("torchvision"),
                           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                           "capability": list(torch.cuda.get_device_capability(0))}
                if runtime != run["provenance"]["runtime"] or weight_identity != run["provenance"]["loss_weights"]:
                    raise ValueError("Training runtime or perceptual weights differ")
                checkpoint = directory / selected["filename"]
                checksum = protect(checkpoint)
                if checksum != selected["sha256"]:
                    raise ValueError("Selected EMA checkpoint hash mismatch")
                state = load_checkpoint(checkpoint)  # weights_only=True, CPU map_location.
                validate_ema_metadata(state, config.to_dict(), run["provenance"], selected)
                model = build_model(config).to("cuda").eval().requires_grad_(False)
                model.load_state_dict(state["model"], strict=True)
                if model.architecture() != run["architecture"]:
                    raise ValueError("Architecture differs from training")
                del state
                torch_total = numpy_total = 0.0
                maximum_delta = 0.0
                prefix = None
                for start in range(0, validation.size, 8):
                    ids = list(range(start, min(start + 8, validation.size)))
                    scene, target = validation.batch(ids, "cuda", 128)
                    prediction = model(scene)
                    if prediction.dtype != torch.float32 or not torch.isfinite(prediction).all().item():
                        raise ValueError("Expected finite float32 prediction")
                    torch_scores = -10 * (prediction.double() - target.double()).square().mean(
                        (1, 2, 3)).clamp_min(1e-12).log10()
                    predicted_array, target_array = prediction.cpu().numpy(), target.cpu().numpy()
                    numpy_scores = per_image_psnr(predicted_array, target_array)
                    maximum_delta = max(maximum_delta, float(np.max(np.abs(torch_scores.cpu().numpy() - numpy_scores))))
                    torch_total += torch_scores.sum().item()
                    numpy_total += numpy_scores.sum().item()
                    if start == 0:
                        if not torch.equal(prediction, model(scene)):
                            raise ValueError("Selected EMA inference is not repeatable")
                        prefix = {"sample_ids": ids, "scope": "validation prefix only; not E1/test results",
                                  "psnr": numpy_scores.tolist(),
                                  "ssim": per_image_ssim(predicted_array, target_array).tolist(),
                                  "lpips": per_image_lpips(metric, prediction, target).tolist()}
                        prefix["mean"] = {key: mean_scores(prefix[key]) for key in ("psnr", "ssim", "lpips")}
                    del scene, target, prediction, torch_scores, predicted_array, target_array
                score, numpy_score = torch_total / validation.size, numpy_total / validation.size
                delta = abs(score - selected["score"])
                model_result = {"checkpoint": str(checkpoint), "sha256": checksum, "weights": "EMA",
                                "step": selected["step"], "training_job_id": invocation["job_id"],
                                "recorded_validation_psnr": selected["score"], "recomputed_validation_psnr": score,
                                "numpy_validation_psnr": numpy_score, "absolute_delta_db": delta,
                                "torch_numpy_per_image_max_delta_db": maximum_delta,
                                "validation_images": validation.size, "repeated_forward_exact": True,
                                "parameter_count": sum(p.numel() for p in model.parameters()),
                                "validation_prefix_metrics": prefix}
                result["models"][name] = model_result
                if (delta > spec["validation_reproduction_absolute_tolerance_db"]
                        or maximum_delta > spec["torch_numpy_psnr_absolute_tolerance_db"]):
                    raise ValueError("Validation PSNR reproduction or independent NumPy cross-check failed: " + name)
                print(name, "validation PSNR:", score, "delta:", delta, flush=True)
                del model
                torch.cuda.empty_cache()
        # external package calibration is read-only, outside the project tree.
        for filename, checksum in protected.items():
            if digest(ROOT / filename) != checksum:
                raise ValueError("Protected input changed: " + filename)
        for filename, checksum in result["source_sha256"].items():
            if digest(ROOT / filename) != checksum:
                raise ValueError("Evaluation source changed while checking: " + filename)
        result.update(protected_sha256=protected, protected_inputs_unchanged=True,
                      validation_cache_identity=validation.identity,
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    finally:
        validation.close()


def main():
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id or not job_id.isdecimal():
        raise SystemExit("Run via Slurm on a compute node, not on login")
    result = {"status": "FAILED", "job_id": job_id, "host": platform.node(),
              "python": sys.executable, "python_version": sys.version,
              "splits_read": [], "test_ood_read": False,
              "formal_test_evaluation_started": False, "training_started": False,
              "optimizer_created": False, "parameter_updates": 0,
              "new_downloads": False, "predictions_saved": False}
    try:
        check(result)
        result["status"] = "PASS"
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    destination = ROOT / "outputs/evaluation_check" / ("result_" + job_id + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    print("Result:", destination, flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
