"""Single-process Slurm runner; never opens test/OOD, never downloads weights."""

from contextlib import nullcontext
import fcntl
import importlib.metadata as metadata
import os
from pathlib import Path
import signal

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from cache_data import digest, read_json, write_json
from training.core import Trainer, seed_everything
from training.data import CachedSplit
from training.loss import RenderLoss, offline_lpips


def build_model(config):
    if config.model == "query_token":
        from models.query_token import QueryTokenRenderer
        return QueryTokenRenderer(image_size=config.image_size)
    from models.film_conv import FiLMConvRenderer
    return FiLMConvRenderer(image_size=config.image_size)


def run(root, config, directory, stop_step, resume=False):
    root, directory = Path(root).resolve(), Path(directory).resolve()
    allowed = root / ("checkpoints" if config.purpose == "formal" else "outputs/training_check")
    if directory == allowed or not directory.is_relative_to(allowed):
        raise ValueError("Use a dedicated run directory under " + str(allowed))
    if not 1 <= stop_step <= config.total_steps:
        raise ValueError("Explicit stop-step must be within the configured schedule")
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Run via Slurm using the verified vipe CUDA interpreter")
    if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Configured bf16 is unsupported on this allocation")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_everything(config.seed)
    directory.mkdir(parents=True, exist_ok=True)
    train_data = validation_data = None
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and any(path.name != ".run.lock" for path in directory.iterdir()):
            raise ValueError("Run directory is not empty; use --resume for an existing run")
        if resume and not (directory / "latest.pt").is_file():
            raise FileNotFoundError("No complete latest.pt to resume")
        try:
            cache_root = root / "data/cache128"
            contract = read_json(cache_root / "contract.json")
            if digest(root / "calibration/scene_config.json") != contract["config_sha256"]:
                raise ValueError("Frozen configuration differs from the cache")
            train_data = CachedSplit(cache_root, "train", config.train_limit)
            validation_data = CachedSplit(cache_root, "validation", config.validation_limit)
            model = build_model(config).to("cuda")
            metric, weights = offline_lpips(root, "cuda")
            criterion = RenderLoss(metric, config.lpips_weight)
            sources = ["train.py", "training/__init__.py", "training/config.py", "training/data.py",
                       "training/core.py", "training/loss.py", "training/runner.py", "models/__init__.py",
                       "models/query_token.py" if config.model == "query_token" else "models/film_conv.py",
                       "encoding.py", "preprocessing.py", "cache_data.py", "calibration/scene_config.json"]
            provenance = {"source_sha256": {name: digest(root / name) for name in sources},
                          "train": train_data.identity, "validation": validation_data.identity,
                          "loss_weights": weights,
                          "runtime": {"torch": str(torch.__version__), "numpy": np.__version__,
                                      "lpips": metadata.version("lpips"), "torchvision": metadata.version("torchvision"),
                                      "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                                      "capability": list(torch.cuda.get_device_capability(0))}}
            trainer = Trainer(model, criterion, config, train_data, validation_data, "cuda", provenance)
            if resume:
                trainer.resume(directory)
            else:
                write_json(directory / "run.json", {"config": config.to_dict(), "provenance": provenance,
                           "architecture": model.architecture()})
            if trainer.step > stop_step:
                raise ValueError("Checkpoint is beyond the requested stop-step")
            started = trainer.step
            saved_step = trainer.step if resume else None
            stopped = [False]

            def request_stop(signum, frame):
                stopped[0] = True

            handlers = {kind: signal.signal(kind, request_stop) for kind in (signal.SIGUSR1, signal.SIGTERM)}
            torch.cuda.reset_peak_memory_stats()
            try:
                context = sdpa_kernel(backends=[SDPBackend.MATH]) if config.attention_backend == "math" else nullcontext()
                with context:
                    while trainer.step < stop_step and not stopped[0]:
                        record = trainer.update()
                        if trainer.step == 1 or trainer.step % config.log_every == 0:
                            print({key: value for key, value in record.items() if key != "batch_ids"}, flush=True)
                        validated = trainer.step % config.validation_every == 0 or trainer.step == config.total_steps
                        if validated:
                            print("Validation (EMA):", trainer.validate(), flush=True)
                        if validated or trainer.step % config.save_every == 0 or stopped[0]:
                            trainer.save(directory)
                            saved_step = trainer.step
                    if saved_step != trainer.step:
                        trainer.save(directory)
            finally:
                for kind, handler in handlers.items():
                    signal.signal(kind, handler)
            if any(digest(root / name) != value for name, value in provenance["source_sha256"].items()):
                raise ValueError("Training sources changed while running")
            torch.cuda.synchronize()
            result = {"purpose": config.purpose, "start_step": started, "step": trainer.step,
                      "updates_this_invocation": trainer.step - started,
                      "stop_reason": "signal" if stopped[0] else "requested_step",
                      "formal_training_complete": config.purpose == "formal" and trainer.step == config.total_steps,
                      "last_update": trainer.last_update, "best": trainer.best,
                      "validation_history": trainer.validation_history, "dataset_splits": ["train", "validation"],
                      "test_ood_read": False, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "latest": str(directory / "latest.pt"), "job_id": os.environ["SLURM_JOB_ID"]}
            write_json(directory / "last_invocation.json", result)
            return result
        finally:
            if train_data is not None:
                train_data.close()
            if validation_data is not None:
                validation_data.close()
