"""Synthetic CUDA checks for Model 1; no dataset, optimizer or parameter updates."""

import copy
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
# Set before importing torch/CUDA. This checker uses deterministic math SDPA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gradients(model):
    import torch

    maxima = {}
    for name, value in model.named_parameters():
        if value.grad is None or not torch.isfinite(value.grad).all().item():
            raise ValueError("Missing/nonfinite gradient: " + name)
        group = name.split(".")[0]
        maxima[group] = max(maxima.get(group, 0.0), value.grad.abs().max().item())
    if any(maximum <= 0 for maximum in maxima.values()):
        raise ValueError("A model component received only zero gradients")
    return maxima


def check(result):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from encoding import encode_values, validate_training_config
    from sampler import sample_record
    from models.query_token import QueryTokenRenderer

    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Use vipe Python in a typed Slurm GPU allocation")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    result.update(torch_version=torch.__version__, seed=4281,
                  cuda={"runtime": torch.version.cuda, "device": torch.cuda.get_device_name(0),
                        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                        "bf16_supported": torch.cuda.is_bf16_supported()},
                  attention_backend="MATH for reproducible correctness checks; not a speed benchmark",
                  deterministic_algorithms=True, tf32=False)
    source_paths = ("models/__init__.py", "models/query_token.py", "tests/test_query_token.py",
                    "cluster/check_query_token.py", "encoding.py", "sampler.py",
                    "calibration/scene_config.json")
    result["source_sha256"] = {name: digest(ROOT / name) for name in source_paths}
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_query_token.py")
        tests = unittest.TextTestRunner(verbosity=2).run(suite)
        result["unit_tests"] = {"run": tests.testsRun, "skipped": len(tests.skipped),
                                "failures": len(tests.failures), "errors": len(tests.errors)}
        if not tests.wasSuccessful() or tests.skipped or tests.testsRun != 16:
            raise RuntimeError("All 16 model tests must pass without skips")

        torch.manual_seed(4281)
        torch.cuda.manual_seed_all(4281)
        torch.cuda.reset_peak_memory_stats()
        config = json.loads((ROOT / "calibration/scene_config.json").read_text(encoding="utf-8"))
        validate_training_config(config)
        if result["source_sha256"]["calibration/scene_config.json"] != (
                "d04aa0ba86b18dd93a4248131f249d930eac2be37e4569917e4d9d445780f9f6"):
            raise ValueError("Frozen configuration differs from the verified Part 1 run")
        records = []
        for count in range(1, 5):
            proposal_config = copy.deepcopy(config)
            proposal_config["sampling"]["light_count"] = [count, count]
            # Only in-memory synthetic proposals; not formal images or experiments.
            records.append(sample_record(proposal_config, "train", 4281 + count))
        scene = torch.tensor([encode_values(record) for record in records], dtype=torch.float32, device="cuda")
        model = QueryTokenRenderer().to("cuda").eval()
        result["architecture"] = model.architecture()
        result["parameter_count"] = sum(value.numel() for value in model.parameters())
        result["parameter_count_by_component"] = {
            name: sum(value.numel() for value in module.parameters()) for name, module in model.named_children()}
        result["parameter_count_by_component"]["queries"] = model.queries.numel()
        if (result["parameter_count"] != 24_693_040 or
                sum(result["parameter_count_by_component"].values()) != result["parameter_count"]):
            raise ValueError("Unexpected reference-model parameter count")
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        with torch.no_grad():
            first, second = model(scene), model(scene)
            model.train()
            training_mode_output = model(scene)
        if first.shape != (4, 3, 128, 128) or not torch.isfinite(first).all().item():
            raise ValueError("Invalid full-model output")
        if first.min().item() < 0 or first.max().item() > 1:
            raise ValueError("Output is outside [0,1]")
        result["forward"] = {"input_shape": list(scene.shape), "light_counts": [1, 2, 3, 4],
                             "output_shape": list(first.shape), "dtype": str(first.dtype),
                             "min": first.min().item(), "max": first.max().item(),
                             "repeated_exact": torch.equal(first, second),
                             "train_eval_exact": torch.equal(first, training_mode_output)}
        if not result["forward"]["repeated_exact"] or not result["forward"]["train_eval_exact"]:
            raise ValueError("Repeated or train/eval outputs differ")
        del first, second, training_mode_output

        probe = scene[-1:].detach().clone().requires_grad_(True)
        prediction = model(probe)
        # A scalar probe only, not the training recipe or a reported quality metric.
        target = torch.linspace(0, 1, prediction.numel(), device="cuda").reshape_as(prediction)
        loss = (prediction - target).abs().mean()
        loss.backward()
        if (not torch.isfinite(loss).item() or not torch.isfinite(probe.grad).all().item()
                or probe.grad.abs().max().item() <= 0):
            raise ValueError("Invalid float32 input gradient")
        result["float32_backward"] = {"status": "PASS", "synthetic_probe_loss": loss.item(),
                                      "input_gradient_max_abs": probe.grad.abs().max().item(),
                                      "parameter_gradient_max_abs_by_component": gradients(model)}
        del prediction, loss
        model.zero_grad(set_to_none=True)
        if not result["cuda"]["bf16_supported"]:
            raise RuntimeError("Expected verified A100 allocation with bfloat16 support")
        probe = scene[-1:].detach().clone().requires_grad_(True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            prediction = model(probe)
        if prediction.dtype != torch.bfloat16 or not torch.isfinite(prediction).all().item():
            raise ValueError("Invalid autocast output")
        loss = (prediction.float() - target).abs().mean()
        loss.backward()
        if (not torch.isfinite(loss).item() or not torch.isfinite(probe.grad).all().item()
                or probe.grad.abs().max().item() <= 0):
            raise ValueError("Invalid autocast input gradient")
        result["bfloat16_backward"] = {"status": "PASS", "output_dtype": str(prediction.dtype),
                                       "synthetic_probe_loss": loss.item(),
                                       "input_gradient_max_abs": probe.grad.abs().max().item(),
                                       "parameter_gradient_max_abs_by_component": gradients(model)}
        if not all(torch.equal(value, before[name]) for name, value in model.named_parameters()):
            raise ValueError("Parameters changed despite no optimizer updates")
        result["parameters_unchanged"] = True
        torch.cuda.synchronize()
        result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    if any(digest(ROOT / name) != checksum for name, checksum in result["source_sha256"].items()):
        raise ValueError("Source code/config changed during the check")
    result["status"] = "PASS"


def main():
    job_id = os.environ.get("SLURM_JOB_ID", "manual")
    if job_id != "manual" and not job_id.isdigit():
        raise SystemExit("Invalid job identifier")
    result = {"status": "FAILED", "job_id": job_id, "host": platform.node(),
              "python": sys.executable, "python_version": sys.version,
              "synthetic_only": True, "dataset_read": False, "cache_modified": False,
              "pretrained_weights_loaded": False, "model_weights_written": False,
              "optimizer_created": False, "parameter_updates": 0, "training_started": False}
    try:
        check(result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    destination = ROOT / "outputs/model1_check" / f"result_{job_id}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    print("Result: " + str(destination), flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
