"""Resource-planning arithmetic; no torch imports or empirical claims."""

import math


def has_headroom(allocated, reserved, initial_free):
    return (initial_free > 0 and 0 <= allocated <= 0.85 * initial_free
            and allocated <= reserved <= 0.95 * initial_free)


def choose_candidate(trials):
    safe = [trial for trial in trials if trial["status"] == "FIT" and trial.get("headroom_safe")]
    if not safe:
        raise ValueError("No measured candidate has the required memory headroom")
    return min(safe, key=lambda trial: trial["mean_update_seconds"])


def estimate_run(config, update_seconds, validation_seconds, validation_images, checkpoint_seconds):
    if any(not math.isfinite(value) or value <= 0 for value in (update_seconds, validation_seconds, checkpoint_seconds)) or validation_images < 1:
        raise ValueError("Positive finite measurements required")
    steps, val_every, save_every = config.total_steps, config.validation_every, config.save_every
    validations = math.ceil(steps / val_every)
    # Union of periodic save and validation steps, plus the final step if needed.
    saves = steps // val_every + steps // save_every - steps // math.lcm(val_every, save_every)
    saves += int(bool(steps % val_every and steps % save_every))
    training = steps * update_seconds
    validation = validations * validation_seconds * 1000 / validation_images
    checkpoint = saves * checkpoint_seconds  # Conservatively charge full+best at every save.
    total = training + validation + checkpoint
    budget = math.ceil(total * 1.25 + 900)
    return {"training_seconds": training, "validation_seconds": validation,
            "checkpoint_seconds_conservative": checkpoint, "validation_passes": validations,
            "checkpoint_writes": saves, "estimated_seconds": total, "estimated_hours": total / 3600,
            "planning_budget_seconds": budget,
            "suggested_partition": "gpu" if budget <= 3 * 3600 else "gpu-long" if budget <= 3 * 86400 else None,
            "estimate_only": True, "excludes": "queue time; startup; future node/filesystem contention"}
