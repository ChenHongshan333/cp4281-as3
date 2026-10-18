"""Serializable training recipe and one-based learning-rate schedule; stdlib only."""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class TrainConfig:
    model: str = "query_token"
    purpose: str = "formal"
    image_size: int = 128
    seed: int = 4281
    total_steps: int = 40000
    warmup_steps: int = 1000
    batch_size: int = 64
    micro_batch: int = 64
    learning_rate: float = 2e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    grad_clip: float = 1.0
    lpips_weight: float = 0.15
    ema_decay: float = 0.999
    validation_every: int = 2000
    validation_batch: int = 8
    save_every: int = 1000
    log_every: int = 50
    precision: str = "bf16"
    attention_backend: str = "auto"
    train_limit: int | None = None
    validation_limit: int | None = None

    def __post_init__(self):
        if self.model not in ("query_token", "film_conv") or self.purpose not in ("formal", "smoke"):
            raise ValueError("Unknown model or run purpose")
        for key in ("total_steps", "batch_size", "micro_batch", "validation_every", "validation_batch", "save_every", "log_every"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Positive integer required: " + key)
        if (isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int)
                or not 0 <= self.warmup_steps < self.total_steps or self.micro_batch > self.batch_size):
            raise ValueError("Invalid warmup or micro-batch")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be a uint32 integer")
        if (isinstance(self.image_size, bool) or not isinstance(self.image_size, int) or self.image_size not in (64, 128)
                or self.precision not in ("fp32", "bf16") or self.attention_backend not in ("auto", "math")):
            raise ValueError("Invalid image size, precision or attention backend")
        if not isinstance(self.betas, (tuple, list)) or len(self.betas) != 2:
            raise ValueError("AdamW requires two beta values")
        for value in (self.learning_rate, self.min_lr_ratio, self.grad_clip, self.lpips_weight, self.ema_decay, self.weight_decay, *self.betas):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Recipe values must be finite numbers")
        if (self.learning_rate <= 0 or self.grad_clip <= 0 or self.lpips_weight < 0 or self.weight_decay < 0
                or not 0 < self.min_lr_ratio <= 1 or not 0 <= self.ema_decay < 1
                or len(self.betas) != 2 or any(not 0 <= value < 1 for value in self.betas)):
            raise ValueError("Invalid training recipe")
        for value in (self.train_limit, self.validation_limit):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError("Data limits must be positive integers or null")
        if self.purpose == "formal" and (self.image_size != 128 or self.train_limit is not None or self.validation_limit is not None):
            raise ValueError("Formal runs require 128x128 and complete train/validation splits")

    def to_dict(self):
        value = asdict(self)
        value["betas"] = list(value["betas"])
        return value


def learning_rate(step, config):
    """LR used by optimizer update `step`, numbered 1..total_steps."""
    if not 1 <= step <= config.total_steps:
        raise ValueError("Learning-rate step outside the configured schedule")
    if config.warmup_steps and step <= config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    if config.warmup_steps:
        progress = (step - config.warmup_steps) / (config.total_steps - config.warmup_steps)
    else:
        progress = (step - 1) / max(1, config.total_steps - 1)
    factor = config.min_lr_ratio + (1 - config.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return config.learning_rate * factor
