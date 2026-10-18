"""Metric constants and validation-only checkpoint selection checks; stdlib only."""

import math
import re


def metric_spec():
    return {
        "version": "rgb128_metrics_v1", "image_size": 128,
        "input": "cached uint8 RGB / 255, float32 BCHW; no augmentation/color transform",
        "prediction": "selected EMA, eval mode, float32, no autocast, no clipping or quantization",
        "psnr": {"data_range": 1.0, "mse_dtype": "float64", "mse_floor": 1e-12,
                 "spatial_channels": "one MSE over all RGB pixels per image", "identity_cap_db": 120.0},
        "ssim": {"implementation": "skimage.metrics.structural_similarity", "win_size": 11,
                 "gaussian_weights": True, "sigma": 1.5, "data_range": 1.0,
                 "K1": 0.01, "K2": 0.03, "use_sample_covariance": False,
                 "arithmetic": "float64; per-channel SSIM then RGB mean; 5-pixel valid crop"},
        "lpips": {"net": "vgg", "version": "0.1", "arithmetic": "float32",
                  "input_mapping": "2*x-1", "weights": "previously approved offline files",
                  "report": "raw distance per image, without the training loss coefficient 0.15"},
        "aggregation": "arithmetic mean of per-image scores; equal weight per image",
        "validation_reproduction_absolute_tolerance_db": 1e-4,
        "torch_numpy_psnr_absolute_tolerance_db": 1e-8,
        "selection": "validation only; earliest step attaining the maximum recorded PSNR",
    }


def validate_completion(result, expected):
    """Resolve the selected EMA from a completed invocation, without opening tensors."""
    if (result["purpose"] != "formal" or result["job_id"] != expected["job_id"]
            or result["step"] != 40000 or result["formal_training_complete"] is not True
            or result["stop_reason"] != "requested_step"
            or result["dataset_splits"] != ["train", "validation"] or result["test_ood_read"] is not False):
        raise ValueError("Unexpected/incomplete formal run or prior test/OOD access")
    best = result["best"]
    if (best["filename"] != f"best_step_{expected['best_step']:08d}.pt"
            or best["step"] != expected["best_step"]
            or best["score"] != expected["best_validation_psnr_db"]
            or re.fullmatch(r"[0-9a-f]{64}", best["sha256"]) is None):
        raise ValueError("Selected EMA identity differs from the reported validation selection")
    history = result["validation_history"]
    if [row["step"] for row in history] != list(range(2000, 40001, 2000)):
        raise ValueError("Expected all 20 scheduled validation records")
    for row in history:
        if (row["images"] != 1000 or row["weights"] != "EMA" or row["purpose"] != "formal"
                or not math.isfinite(row["mean_image_psnr"])):
            raise ValueError("Unexpected validation scope or nonfinite score")
    chosen = max(history, key=lambda row: row["mean_image_psnr"])
    if chosen["step"] != best["step"] or chosen["mean_image_psnr"] != best["score"]:
        raise ValueError("Best pointer is not the earliest validation maximum")
    return dict(best)


def validate_ema_metadata(state, config, provenance, selected):
    if (state["schema"] != 1 or state["weights"] != "EMA" or state["step"] != selected["step"]
            or state["validation_psnr"] != selected["score"] or state["config"] != config
            or state["provenance"] != provenance or "optimizer" in state or "ema" in state):
        raise ValueError("Expected the selected EMA-only checkpoint with matching provenance")
    if not isinstance(state["model"], dict) or not state["model"]:
        raise ValueError("Missing EMA state_dict")
