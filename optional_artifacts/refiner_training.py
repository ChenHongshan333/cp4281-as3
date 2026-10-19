"""Isolated optional training using the already verified recovery machinery."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cache_data import digest
from optional_artifacts.refiner import ResidualRefiner, residual_gradient_loss
from training.core import Trainer
from training.data import CachedSplit
from training.loss import RenderLoss


@dataclass(frozen=True)
class RefinerConfig:
    purpose: str = "optional_refiner"
    image_size: int = 128
    seed: int = 428104
    total_steps: int = 5000
    warmup_steps: int = 250
    batch_size: int = 64
    micro_batch: int = 64
    learning_rate: float = 2e-4
    min_lr_ratio: float = .05
    weight_decay: float = .01
    betas: tuple = (.9, .999)
    grad_clip: float = 1.
    lpips_weight: float = .15
    gradient_weight: float = .1
    ema_decay: float = .999
    validation_every: int = 500
    validation_batch: int = 8
    save_every: int = 250
    log_every: int = 50
    precision: str = "bf16"

    def __post_init__(self):
        for key in ("total_steps", "batch_size", "micro_batch", "validation_every", "validation_batch", "save_every", "log_every"):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError("Positive integer required: " + key)
        if (self.purpose != "optional_refiner" or self.image_size not in (64, 128)
                or self.precision not in ("bf16", "fp32") or self.micro_batch > self.batch_size
                or not isinstance(self.warmup_steps, int) or isinstance(self.warmup_steps, bool)
                or not 0 <= self.warmup_steps < self.total_steps
                or not isinstance(self.seed, int) or isinstance(self.seed, bool) or not 0 <= self.seed < 2**32):
            raise ValueError("Invalid refiner scope, resolution, precision, seed or warmup")
        if not isinstance(self.betas, (tuple, list)) or len(self.betas) != 2:
            raise ValueError("Two AdamW betas required")
        for value in (self.learning_rate, self.min_lr_ratio, self.weight_decay, self.grad_clip,
                      self.lpips_weight, self.gradient_weight, self.ema_decay, *self.betas):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Finite recipe values required")
        if (self.learning_rate <= 0 or not 0 < self.min_lr_ratio <= 1 or self.weight_decay < 0
                or self.grad_clip <= 0 or min(self.lpips_weight, self.gradient_weight) < 0
                or not 0 <= self.ema_decay < 1 or any(not 0 <= x < 1 for x in self.betas)):
            raise ValueError("Invalid refiner optimizer/loss recipe")

    def to_dict(self):
        value = asdict(self)
        value["betas"] = list(value["betas"])
        return value


class RefinerLoss(nn.Module):
    def __init__(self, perceptual, config):
        super().__init__()
        self.render = RenderLoss(perceptual, config.lpips_weight)
        self.gradient_weight = config.gradient_weight

    def forward(self, prediction, target):
        terms = self.render(prediction, target)
        return {**terms, "loss": terms["loss"] + self.gradient_weight * residual_gradient_loss(prediction, target)}


class PredictionSplit:
    """Verified frozen predictions and original targets, resident in CPU RAM.

    Resident copies avoid random network-filesystem IO on every optimizer step.
    Targets follow the original NHWC uint8 -> BCHW CUDA float32 / 255 path.
    """

    def __init__(self, root, directory, split, manifest):
        if split not in ("train", "validation"):
            raise ValueError("Only train/validation allowed")
        root, directory = Path(root), Path(directory)
        expected = manifest["splits"][split]
        path = directory / (split + ".npy")
        if digest(path) != expected["sha256"]:
            raise ValueError("Prediction cache hash mismatch")
        original = CachedSplit(root / "data/cache128", split)
        array = None
        try:
            if original.identity != expected["target_identity"]:
                raise ValueError("Target cache identity mismatch")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.shape != (original.size, 3, 128, 128) or array.dtype != np.float32:
                raise ValueError("Expected complete unquantized float32 prediction cache")
            for start in range(0, original.size, 64):
                part = array[start:start+64]
                if not np.isfinite(part).all() or part.min() < 0 or part.max() > 1:
                    raise ValueError("Invalid cached prediction values")
            self.predictions = np.array(array, copy=True)
            self.images = np.array(original.images, copy=True)
            self.size = original.size
            self.identity = {"split": split, "rows_used": self.size,
                             "target": original.identity, "prediction_sha256": expected["sha256"],
                             "prediction_contract_sha256": manifest["contract_sha256"]}
        finally:
            if array is not None:
                array._mmap.close()
            original.close()

    def batch(self, indices, device, image_size):
        if image_size != 128:
            raise ValueError("Actual optional training requires 128px targets")
        base = torch.from_numpy(np.array(self.predictions[indices], copy=True)).to(device)
        target = torch.from_numpy(np.array(self.images[indices], copy=True)).permute(0, 3, 1, 2).contiguous()
        target = target.to(device=device, dtype=torch.float32).div_(255)
        return base, target

    def close(self):
        self.predictions, self.images = None, None


def make_trainer(config, train, validation, criterion, device, provenance, width=32):
    model = ResidualRefiner(width=width, image_size=config.image_size).to(device)
    # The mandatory engine accepts a serializable recipe and a batch adapter.
    # Its implementation is reused unchanged: AdamW, clipping, EMA, float64
    # validation PSNR, atomic save, exact RNG/shuffle resume and earliest best.
    return Trainer(model, criterion, config, train, validation, device, provenance)


class SyntheticSplit:
    """Recovery-test data only; never a source of reportable quality scores."""
    def __init__(self, size, image_size, seed):
        generator = torch.Generator().manual_seed(seed)
        self.base = torch.rand(size, 3, image_size, image_size, generator=generator) * .8 + .1
        phase = torch.tensor([0., 1., 0., -1.]).repeat(image_size // 4)
        self.target = (self.base + .015 * phase.reshape(1, 1, 1, image_size)).clamp(0, 1)
        self.size = size

    def batch(self, indices, device, image_size):
        if image_size != self.base.shape[-1]:
            raise ValueError("Synthetic size mismatch")
        return self.base[indices].to(device), self.target[indices].to(device)


def compare_trees(left, right, path="state"):
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or left.dtype != right.dtype or not torch.equal(left.cpu(), right.cpu()):
            raise AssertionError("Tensor differs: " + path)
    elif isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise AssertionError("Dictionary differs: " + path)
        for key in left:
            compare_trees(left[key], right[key], path + "." + str(key))
    elif isinstance(left, (list, tuple)):
        if type(left) is not type(right) or len(left) != len(right):
            raise AssertionError("Sequence differs: " + path)
        for index, (a, b) in enumerate(zip(left, right)):
            compare_trees(a, b, path + "." + str(index))
    elif left != right:
        raise AssertionError("Value differs: " + path)


def advance_probe(trainer, directory, stop):
    """Shared checkpoint/recovery probe, including a selected identity baseline."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if trainer.step == 0 and not trainer.validation_history:
        trainer.validate()
        trainer.save(directory)
    while trainer.step < stop:
        trainer.update()
        if trainer.step % trainer.config.validation_every == 0:
            trainer.validate()
        trainer.save(directory)


def compare_recovery_states(left, right, left_dir, right_dir):
    from training.core import load_checkpoint
    a = load_checkpoint(Path(left_dir)/"latest.pt")
    b = load_checkpoint(Path(right_dir)/"latest.pt")
    compare_trees(left.model.state_dict(), a["model"], "live_left")
    compare_trees(right.model.state_dict(), b["model"], "live_right")
    # Check tensor/optimizer/RNG content, not serialization byte identity.
    for state in (a, b):
        if state["best"] is not None:
            state["best"] = {k: v for k, v in state["best"].items() if k != "sha256"}
    compare_trees(a, b)
    compare_trees(load_checkpoint(Path(left_dir)/left.best["filename"]),
                  load_checkpoint(Path(right_dir)/right.best["filename"]), "best_EMA")
