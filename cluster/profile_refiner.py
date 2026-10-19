"""Synthetic-only refiner correctness/capacity/timing probe, not an experiment."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from cache_data import digest, read_json, write_json

SOURCES = ("optional_artifacts/refiner.py", "tests/test_residual_refiner.py",
           "cluster/profile_refiner.py", "optional_artifacts/frozen_inputs.json")


def run(result):
    import torch
    from optional_artifacts.refiner import ResidualRefiner, residual_gradient_loss
    from training.core import EMA, seed_everything
    from training.loss import offline_lpips, RenderLoss

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use the validated vipe interpreter on the typed A100 allocation")
    frozen = read_json(ROOT / "optional_artifacts/frozen_inputs.json")
    protected = dict(frozen["sources"], **frozen["records"])
    for name, checksum in protected.items():
        if digest(ROOT/name) != checksum:
            raise ValueError("Mandatory frozen input differs: " + name)
    sources = {name: digest(ROOT/name) for name in SOURCES}
    result.update(source_sha256=sources, torch_version=torch.__version__,
                  cuda={"runtime": torch.version.cuda, "device": torch.cuda.get_device_name(0),
                        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
                  seed=428104, deterministic_algorithms=True, tf32=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tests = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(
        str(ROOT / "tests"), pattern="test_residual_refiner.py"))
    result["unit_tests"] = dict(run=tests.testsRun, skipped=len(tests.skipped),
                                failures=len(tests.failures), errors=len(tests.errors))
    if tests.testsRun != 9 or tests.skipped or not tests.wasSuccessful():
        raise RuntimeError("All nine refiner tests must pass without skips")
    result["unit_test_optimizer_updates"] = 1
    seed_everything(428104)
    model = ResidualRefiner().cuda()
    result["architecture"] = model.architecture()
    result["parameter_count"] = sum(p.numel() for p in model.parameters())
    metric, weights = offline_lpips(ROOT, "cuda")
    criterion = RenderLoss(metric)
    result["loss_weights"] = weights
    # Timing inputs are synthetic float32 arrays copied to CUDA each update.
    # They are NOT an augmented dataset or a reconstruction-quality experiment.
    base_cpu = torch.rand(64, 3, 128, 128) * .8 + .1
    target_cpu = (base_cpu + .015 * torch.randn_like(base_cpu)).clamp(0, 1)
    probe = base_cpu[:2].cuda()
    with torch.no_grad():
        float32_out = model(probe)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bf16_out = model(probe)
    if not torch.equal(float32_out, probe) or not torch.equal(bf16_out, probe):
        raise ValueError("Zero-head initialization must be exact float32 identity, including autocast")
    result["initial_identity_float32_and_bf16"] = True
    del float32_out, bf16_out, probe
    ema = EMA(model, .999)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=.01,
                                 betas=(.9, .999), foreach=False)
    result["optimizer_created"] = True
    torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for index in range(12):
        torch.cuda.synchronize()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        base, target = base_cpu.cuda(), target_cpu.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(base)
        terms = criterion(prediction, target)
        gradient = residual_gradient_loss(prediction, target)
        loss = terms["loss"] + .1 * gradient
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite synthetic loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True, foreach=False)
        optimizer.step()
        ema.update(model)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        result["synthetic_parameter_updates"] += 1
        record = {"step": index+1, "loss": loss.item(), "l1": terms["l1"].item(),
                  "lpips": terms["lpips"].item(), "gradient_l1": gradient.item(),
                  "gradient_norm": norm.item()}
        losses.append(record)
        if index >= 2:
            times.append(elapsed)
        print("Synthetic probe:", record, "seconds:", elapsed, flush=True)
    for name, p in model.named_parameters():
        if (not torch.isfinite(p).all().item() or p.grad is None
                or not torch.isfinite(p.grad).all().item() or p.grad.abs().max().item() == 0):
            raise ValueError("Invalid parameter/gradient after synthetic updates: " + name)
    if not model.head.weight.abs().max().item() > 0:
        raise ValueError("Synthetic optimizer did not change the refiner")
    if not all(not p.requires_grad and p.grad is None for p in metric.parameters()):
        raise ValueError("Perceptual weights must remain frozen")
    # Float32 EMA validation timing includes an image PSNR reduction, but does
    # not select any weights or evaluate reconstruction quality on real data.
    del base, target, prediction, terms, gradient, loss, optimizer
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    validation_times = []
    val_base, val_target = base_cpu[:8].cuda(), target_cpu[:8].cuda()
    with torch.inference_mode():
        first = ema.model(val_base)
        if not torch.equal(first, ema.model(val_base)) or not torch.isfinite(first).all().item():
            raise ValueError("Repeated EMA inference differs or is nonfinite")
        for index in range(7):
            torch.cuda.synchronize()
            started = time.perf_counter()
            output = ema.model(val_base)
            score = -10 * (output.double()-val_target.double()).square().mean((1,2,3)).clamp_min(1e-12).log10()
            if not torch.isfinite(score).all().item() or output.min().item() < 0 or output.max().item() > 1:
                raise ValueError("Invalid EMA validation probe")
            torch.cuda.synchronize()
            if index >= 2:
                validation_times.append(time.perf_counter()-started)
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    capacity = torch.cuda.get_device_properties(0).total_memory
    if reserved > .85 * capacity:
        raise RuntimeError("Insufficient memory margin for batch 64")
    result.update(peak_cuda_allocated_bytes=peak, peak_cuda_reserved_bytes=reserved,
                  repeated_ema_output_exact=True, finite_nonzero_final_gradients=True,
                  perceptual_parameters_frozen=True,
                  training_probe={"effective_batch":64, "micro_batch":64, "precision":"bf16 model / float32 residual and loss",
                                  "warmup_updates":2, "timed_updates":10, "seconds_per_update":times,
                                  "mean_seconds_per_update":statistics.mean(times),
                                  "synthetic_losses":losses,
                                  "includes":"CPU-to-CUDA copies, L1 + 0.15 LPIPS + 0.1 first-difference matching, backward, clipping, AdamW, EMA",
                                  "excludes":"disk IO, random dataset indexing, base renderer inference, checkpoints and full validation"},
                  validation_probe={"batch":8,"warmups":2,"timed_batches":5,
                                    "seconds_per_batch":validation_times,"mean_seconds_per_batch":statistics.mean(validation_times),
                                    "includes":"resident float32 EMA inference and float64 PSNR reduction"})
    # A proposal, not an executed training recipe. Queue/implementation and cache
    # generation are not measured here. The 25% multiplier is only planning slack.
    seconds = 5000*statistics.mean(times) + 11*125*statistics.mean(validation_times)
    result["proposed_budget"] = {"training_steps":5000,"effective_batch":64,"validation_every":500,
                                 "validation_passes_including_identity":11,
                                 "profile_based_seconds":seconds,"with_25_percent_planning_slack_seconds":seconds*1.25,
                                 "excludes":"queue, code preparation, train prediction cache, checkpoint IO and final full-metric/visual review",
                                 "not_a_quality_prediction":True}
    for name, checksum in {**protected, **sources}.items():
        if digest(ROOT/name) != checksum:
            raise ValueError("Protected file changed: " + name)
    result.update(status="PASS", protected_inputs_unchanged=True, protected_mandatory_source_count=len(frozen["sources"]))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--show-result" and sys.argv[2].isdecimal():
        print(json.dumps(read_json(ROOT/"outputs/optional_artifacts"/("profile_"+sys.argv[2]+".json")), indent=2))
        return 0
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdecimal() or len(sys.argv) != 1:
        raise SystemExit("Use Slurm vipe Python; --show-result JOBID is read-only")
    out = ROOT / "outputs/optional_artifacts"
    destination = out/("profile_"+job+".json")
    if destination.exists():
        raise SystemExit("Existing profile result preserved")
    result = dict(status="FAILED",job_id=job,host=platform.node(),python=sys.executable,
                  synthetic_only=True,dataset_read=False,mandatory_renderer_loaded=False,
                  optimizer_created=False,synthetic_parameter_updates=0,unit_test_optimizer_updates=0,
                  formal_optional_training_started=False,model_checkpoint_written=False,
                  improvement_demonstrated=False,optional_complete=False,new_downloads=False)
    def audit(event, args):
        if event in {"urllib.Request","socket.getaddrinfo","socket.connect","socket.sendto"}:
            raise RuntimeError("Offline synthetic profile blocked network access")
        if event == "open" and args and isinstance(args[0], (str,bytes,os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(ROOT/"data") or path.is_relative_to(ROOT/"checkpoints"):
                raise RuntimeError("Synthetic profile blocked dataset/checkpoint access")
    sys.addaudithook(audit)
    try:
        run(result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    out.mkdir(parents=True, exist_ok=True)
    write_json(destination, result)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
