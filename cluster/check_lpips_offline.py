"""Verify cached LPIPS-VGG on synthetic CUDA images without downloads or training."""

from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import sys
import traceback


BACKBONE_SHA256 = "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"
CALIBRATION_SHA256 = "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install_network_guard(attempts):
    """Block Python URL/DNS/connect/sendto operations before importing torch."""
    def audit(event, args):
        if event in {"urllib.Request", "socket.getaddrinfo", "socket.connect", "socket.sendto"}:
            attempts.append(event)
            raise RuntimeError("Offline check blocked network operation: " + event)

    sys.addaudithook(audit)


def check(root, record, attempts):
    cache = root / ".cache-training/torch"
    backbone = cache / "hub/checkpoints/vgg16-397923af.pth"
    calibration = Path(metadata.distribution("lpips").locate_file("lpips/weights/v0.1/vgg.pth"))
    for name, path, expected in (
        ("backbone", backbone, BACKBONE_SHA256),
        ("calibration", calibration, CALIBRATION_SHA256),
    ):
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(name + " SHA-256 differs from the recorded file; refusing to load")
        record[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": actual}

    os.environ["TORCH_HOME"] = str(cache)
    install_network_guard(attempts)
    import urllib.request
    import torch
    import torchvision
    import lpips

    def deny_download(*args, **kwargs):
        attempts.append("download_entry_point")
        raise RuntimeError("Offline check blocked a download attempt")

    urllib.request.urlopen = deny_download
    torch.hub.urlopen = deny_download
    torch.hub.download_url_to_file = deny_download
    torch.hub.set_dir(str(cache / "hub"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the current allocation")

    record["versions"] = {name: metadata.version(name) for name in (
        "torch", "torchvision", "lpips", "numpy", "scipy", "Pillow", "matplotlib", "tqdm")}
    record["torch_home"] = str(cache)
    record["cuda"] = {"runtime": torch.version.cuda,
                      "device": torch.cuda.get_device_name(0),
                      "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory}
    torch.manual_seed(4281)
    torch.cuda.manual_seed_all(4281)
    torch.cuda.reset_peak_memory_stats()
    metric = lpips.LPIPS(net="vgg", version="0.1", pretrained=True,
                         pnet_rand=False, pnet_tune=False, model_path=str(calibration),
                         eval_mode=True, verbose=True).to("cuda").eval()
    metric.requires_grad_(False)
    if any(module.training for module in metric.modules()):
        raise RuntimeError("LPIPS submodule unexpectedly remains in training mode")

    # Values are display RGB in [0,1]; only the LPIPS branch is rescaled to [-1,1].
    prediction = torch.rand(1, 3, 128, 128, device="cuda", requires_grad=True)
    target = torch.rand_like(prediction, requires_grad=False)
    with torch.no_grad():
        identical = metric(2 * target - 1, 2 * target - 1)
    if not torch.isfinite(identical).all().item() or identical.abs().max().item() > 1e-6:
        raise RuntimeError("Identical-image LPIPS check failed")

    distances = metric(2 * prediction - 1, 2 * target - 1)
    if tuple(distances.shape) != (1, 1, 1, 1):
        raise RuntimeError("Unexpected LPIPS output shape: " + str(tuple(distances.shape)))
    perceptual = distances.mean()
    if not torch.isfinite(perceptual).item() or perceptual.item() <= 0:
        raise RuntimeError("Different-image LPIPS is not finite and positive")
    with torch.no_grad():
        repeated = metric(2 * prediction - 1, 2 * target - 1)
    if not torch.allclose(distances.detach(), repeated, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Repeated eval-mode forward is inconsistent")

    perceptual_gradient = torch.autograd.grad(perceptual, prediction, retain_graph=True)[0]
    if not torch.isfinite(perceptual_gradient).all().item() or not perceptual_gradient.abs().max().item() > 0:
        raise RuntimeError("LPIPS input gradient is not finite and nonzero")
    l1 = (prediction - target).abs().mean()
    combined = l1 + 0.15 * perceptual
    combined.backward()
    torch.cuda.synchronize()
    if prediction.grad is None or not torch.isfinite(prediction.grad).all().item():
        raise RuntimeError("Combined-loss input gradient is missing or non-finite")
    if not prediction.grad.abs().max().item() > 0:
        raise RuntimeError("Combined-loss input gradient is zero")
    if any(parameter.requires_grad or parameter.grad is not None for parameter in metric.parameters()):
        raise RuntimeError("LPIPS parameters were not fully frozen")
    if attempts:
        raise RuntimeError("Network attempts occurred during the offline check")

    record.update({
        "status": "PASS",
        "synthetic_shape": list(prediction.shape),
        "dtype": str(prediction.dtype),
        "identical_image_lpips": identical.item(),
        "different_image_lpips": perceptual.item(),
        "l1": l1.item(),
        "combined_loss": combined.item(),
        "lpips_input_gradient_max_abs": perceptual_gradient.abs().max().item(),
        "combined_input_gradient_max_abs": prediction.grad.abs().max().item(),
        "repeated_forward_consistent": True,
        "loss_parameters_frozen": True,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    })


def main():
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id or not job_id.isdigit():
        raise SystemExit("Run this check through Slurm, not on the login node")
    root = Path(__file__).resolve().parents[1]
    attempts = []
    record = {
        "status": "FAILED", "job_id": job_id, "host": platform.node(),
        "python": sys.executable, "python_version": sys.version,
        "synthetic_only": True, "training_started": False,
        "optimizer_created": False, "parameter_updates": 0,
        "network_guard": "Python audit hook and URL/download entry-point blockers",
    }
    try:
        check(root, record, attempts)
    except Exception as error:
        record["error"] = repr(error)
        traceback.print_exc()
    record["blocked_network_attempts"] = attempts
    record["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    destination = root / "outputs/training_env" / ("lpips_offline_" + job_id + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
    print("Result: " + str(destination), flush=True)
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
