"""Inspect the existing training environment; never install or download anything."""

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def emit(label, value):
    print(label + ": " + json.dumps(value, ensure_ascii=True), flush=True)


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=30)
        emit("command", {"args": args, "exit_code": result.returncode,
                         "stdout": result.stdout.strip(), "stderr": result.stderr.strip()})
    except (OSError, subprocess.TimeoutExpired) as error:
        emit("command_error", {"args": args, "error": str(error)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Run only inside a GPU allocation")
    args = parser.parse_args()
    if args.gpu and not os.environ.get("SLURM_JOB_ID"):
        parser.error("--gpu requires a Slurm job; do not probe CUDA on the login node")

    emit("mode", "slurm_gpu" if args.gpu else "login_inventory")
    emit("python", {"executable": sys.executable, "version": sys.version,
                    "prefix": sys.prefix, "base_prefix": sys.base_prefix,
                    "meets_python_3_10": sys.version_info >= (3, 10)})
    emit("host", {"hostname": platform.node(), "platform": platform.platform(),
                  "machine": platform.machine(), "cwd": str(Path.cwd())})
    emit("environment", {key: os.environ.get(key) for key in (
        "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CUDA_VISIBLE_DEVICES",
        "CUDA_HOME", "SLURM_JOB_ID", "SLURM_JOB_PARTITION", "TORCH_HOME", "XDG_CACHE_HOME")})
    tool_names = ("python3", "python", "pip3", "pip", "conda", "mamba",
                  "micromamba", "uv", "nvidia-smi", "nvcc", "ffmpeg", "sbatch")
    emit("tools", {name: shutil.which(name) for name in tool_names})
    emit("stdlib_tools", {name: importlib.util.find_spec(name) is not None
                          for name in ("venv", "ensurepip")})
    packages = ("pip", "torch", "torchvision", "lpips", "numpy", "OpenImageIO",
                "opencv-python", "opencv-python-headless", "Pillow", "imageio",
                "scipy", "scikit-image", "matplotlib", "tqdm")
    for name in packages:
        try:
            emit("package", {"name": name, "version": importlib.metadata.version(name)})
        except importlib.metadata.PackageNotFoundError:
            emit("package", {"name": name, "version": None})
    # Filenames only: do not instantiate LPIPS/VGG or trigger weight retrieval.
    torch_home = Path(os.environ.get("TORCH_HOME", str(
        Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "torch")))
    checkpoint_dir = torch_home / "hub" / "checkpoints"
    emit("cached_vgg_weights", {"directory": str(checkpoint_dir), "files": [
        {"name": path.name, "bytes": path.stat().st_size}
        for path in sorted(checkpoint_dir.glob("vgg*.pth")) if path.is_file()]})
    command(["df", "-h", "."])
    command(["free", "-h"])

    if not args.gpu:
        command([sys.executable, "-m", "pip", "--version"])
        for manager in ("conda", "micromamba"):
            if shutil.which(manager):
                command([manager, "env", "list"])
        print("LOGIN_INVENTORY_COMPLETE (GPU status not checked)", flush=True)
        return 0

    if shutil.which("nvidia-smi"):
        command(["nvidia-smi", "-L"])
        command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                 "--format=csv,noheader"])
    if shutil.which("nvcc"):
        command(["nvcc", "--version"])
    try:
        import torch

        emit("torch_runtime", {"version": torch.__version__, "file": torch.__file__,
                               "built_cuda": torch.version.cuda,
                               "cudnn": torch.backends.cudnn.version(),
                               "cuda_available": torch.cuda.is_available(),
                               "device_count": torch.cuda.device_count()})
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA is unavailable in this allocation")
        props = torch.cuda.get_device_properties(0)
        emit("cuda_device", {"name": props.name, "total_memory_bytes": props.total_memory,
                             "capability": list(torch.cuda.get_device_capability(0)),
                             "bf16_supported": torch.cuda.is_bf16_supported()})
        # Tiny synthetic operation and gradient check; no model, optimizer or dataset.
        tensor = torch.randn(32, 32, device="cuda", requires_grad=True)
        loss = (tensor @ tensor.T).square().mean()
        loss.backward()
        torch.cuda.synchronize()
        if not torch.isfinite(loss).item() or not torch.isfinite(tensor.grad).all().item():
            raise RuntimeError("Non-finite CUDA result or gradient")
        emit("cuda_arithmetic", "PASS: float32 matrix multiply and backward")
    except Exception as error:
        emit("gpu_probe", {"status": "FAILED", "error": repr(error)})
        return 1

    import_failures = []
    for name in ("numpy", "torchvision", "lpips", "OpenImageIO"):
        try:
            module = importlib.import_module(name)
            emit("import", {"name": name, "status": "PASS", "file": module.__file__})
        except Exception as error:
            import_failures.append(name)
            emit("import", {"name": name, "status": "FAILED", "error": repr(error)})
    emit("gpu_probe", {"status": "CUDA_PASS", "dependency_import_failures": import_failures,
                       "weights_loaded": False, "training_started": False})
    return 0


if __name__ == "__main__":
    sys.exit(main())
