"""Optimizer-step state, EMA, validation and atomic resumable checkpoints."""

from contextlib import nullcontext
import copy
import os
from pathlib import Path
import random

import numpy as np
import torch

from cache_data import digest, write_json
from training.config import learning_rate


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    numpy = np.random.get_state()
    return {"python": random.getstate(), "numpy": [numpy[0], numpy[1].tolist(), *numpy[2:]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy[0], np.asarray(numpy[1], dtype=np.uint32), *numpy[2:]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


class BatchStream:
    """A shuffle stream with no dropped remainder and its own saved CPU RNG."""
    def __init__(self, size, seed):
        if size < 1:
            raise ValueError("Nonempty training split required")
        self.size, self.cursor, self.epoch = size, 0, -1
        self.generator = torch.Generator().manual_seed(seed)
        self.order = None

    def next(self, count):
        if count < 1:
            raise ValueError("Nonempty batch required")
        parts = []
        while count:
            if self.order is None or self.cursor == self.size:
                self.order = torch.randperm(self.size, generator=self.generator)
                self.cursor = 0
                self.epoch += 1
            take = min(count, self.size - self.cursor)
            parts.append(self.order[self.cursor:self.cursor + take])
            self.cursor += take
            count -= take
        return torch.cat(parts).tolist()

    def state_dict(self):
        return {"size": self.size, "cursor": self.cursor, "epoch": self.epoch,
                "order": None if self.order is None else self.order.clone(),
                "generator": self.generator.get_state()}

    def load_state_dict(self, state):
        if state["size"] != self.size or not 0 <= state["cursor"] <= self.size:
            raise ValueError("Incompatible batch stream")
        if state["order"] is not None and sorted(state["order"].tolist()) != list(range(self.size)):
            raise ValueError("Corrupt saved permutation")
        self.cursor, self.epoch = state["cursor"], state["epoch"]
        self.order = state["order"]
        self.generator.set_state(state["generator"])


class EMA:
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        current = dict(model.named_parameters())
        for name, value in self.model.named_parameters():
            value.mul_(self.decay).add_(current[name], alpha=1 - self.decay)
        current_buffers = dict(model.named_buffers())
        for name, value in self.model.named_buffers():
            value.copy_(current_buffers[name])


def atomic_save(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class Trainer:
    def __init__(self, model, loss, config, train_data, validation_data, device, provenance):
        self.model, self.loss, self.config = model, loss, config
        self.train_data, self.validation_data = train_data, validation_data
        self.device, self.provenance = device, provenance
        self.ema = EMA(model, config.ema_decay)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                           betas=tuple(config.betas), weight_decay=config.weight_decay,
                                           foreach=False)
        self.stream = BatchStream(train_data.size, config.seed)
        self.step, self.best, self.pending_best = 0, None, None
        self.validation_history, self.train_history = [], []
        self.last_update = None

    def update(self):
        config = self.config
        rate = learning_rate(self.step + 1, config)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        indices = self.stream.next(config.batch_size)
        totals = {"loss": 0.0, "l1": 0.0, "lpips": 0.0}
        for start in range(0, config.batch_size, config.micro_batch):
            ids = indices[start:start + config.micro_batch]
            scene, target = self.train_data.batch(ids, self.device, config.image_size)
            context = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                       if config.precision == "bf16" else nullcontext())
            with context:
                prediction = self.model(scene)
            terms = self.loss(prediction, target)
            if not all(torch.isfinite(value).item() for value in terms.values()):
                raise FloatingPointError("Nonfinite loss; optimizer not updated")
            fraction = len(ids) / config.batch_size
            (terms["loss"] * fraction).backward()
            for key in totals:
                totals[key] += terms[key].detach().item() * fraction
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.grad_clip,
                                              error_if_nonfinite=True, foreach=False)
        self.optimizer.step()
        self.ema.update(self.model)
        self.step += 1
        self.last_update = dict(totals, step=self.step, lr=rate,
                                gradient_norm_before_clip=norm.item(), batch_ids=indices)
        if self.step == 1 or self.step % config.log_every == 0:
            self.train_history.append({key: value for key, value in self.last_update.items() if key != "batch_ids"})
        return self.last_update

    @torch.no_grad()
    def validate(self):
        # Float32 EMA inference and per-image float64 MSE/PSNR accumulation.
        self.ema.model.eval()
        total, count = 0.0, 0
        for start in range(0, self.validation_data.size, self.config.validation_batch):
            ids = list(range(start, min(start + self.config.validation_batch, self.validation_data.size)))
            scene, target = self.validation_data.batch(ids, self.device, self.config.image_size)
            prediction = self.ema.model(scene)
            mse = (prediction.double() - target.double()).square().mean(dim=(1, 2, 3))
            psnr = -10 * mse.clamp_min(1e-12).log10()
            if not torch.isfinite(psnr).all().item():
                raise FloatingPointError("Nonfinite validation PSNR")
            total += psnr.sum().item()
            count += len(ids)
        score = total / count
        record = {"step": self.step, "mean_image_psnr": score, "images": count,
                  "weights": "EMA", "purpose": self.config.purpose}
        self.validation_history.append(record)
        if self.best is None or score > self.best["score"]:
            self.pending_best = {"step": self.step, "score": score,
                                 "filename": f"best_step_{self.step:08d}.pt"}
        return record

    def state_dict(self):
        return {"schema": 1, "config": self.config.to_dict(), "provenance": self.provenance,
                "model": self.model.state_dict(), "ema": self.ema.model.state_dict(),
                "optimizer": self.optimizer.state_dict(), "stream": self.stream.state_dict(),
                "rng": rng_state(), "step": self.step, "best": self.best,
                "validation_history": self.validation_history, "train_history": self.train_history,
                "last_update": self.last_update}

    def save(self, directory):
        directory = Path(directory)
        previous = self.best
        if self.pending_best is not None:
            candidate = self.pending_best
            path = directory / candidate["filename"]
            atomic_save(path, {"schema": 1, "config": self.config.to_dict(), "provenance": self.provenance,
                               "step": candidate["step"], "validation_psnr": candidate["score"],
                               "weights": "EMA", "model": self.ema.model.state_dict()})
            self.best = dict(candidate, sha256=digest(path))
            self.pending_best = None
        atomic_save(directory / "latest.pt", self.state_dict())
        # Latest is the commit record. An interrupted write cannot replace it.
        if previous is not None and self.best["filename"] != previous["filename"]:
            old = directory / previous["filename"]
            if old.parent.resolve() != directory.resolve() or not old.name.startswith("best_step_"):
                raise ValueError("Unexpected obsolete checkpoint path")
            old.unlink(missing_ok=True)
        write_json(directory / "progress.json", {"step": self.step, "best": self.best,
                   "last_update": self.last_update, "validation_history": self.validation_history,
                   "train_history": self.train_history, "purpose": self.config.purpose})

    def resume(self, directory):
        directory = Path(directory)
        state = load_checkpoint(directory / "latest.pt")
        if (state["schema"] != 1 or state["config"] != self.config.to_dict()
                or state["provenance"] != self.provenance or not 0 <= state["step"] <= self.config.total_steps):
            raise ValueError("Checkpoint config/source/cache/runtime differs; refusing resume")
        if state["best"] is not None:
            path = directory / state["best"]["filename"]
            if path.parent.resolve() != directory.resolve() or digest(path) != state["best"]["sha256"]:
                raise ValueError("Referenced best EMA checkpoint is missing or corrupt")
        self.model.load_state_dict(state["model"], strict=True)
        self.ema.model.load_state_dict(state["ema"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.stream.load_state_dict(state["stream"])
        self.step, self.best = state["step"], state["best"]
        self.validation_history, self.train_history = state["validation_history"], state["train_history"]
        self.last_update = state["last_update"]
        restore_rng(state["rng"])
