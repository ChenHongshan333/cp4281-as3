"""Per-image RGB metrics with explicit ranges; never loads weights or opens data."""

import numpy as np
from skimage.metrics import structural_similarity

from evaluation.protocol import metric_spec


def _rgb_pair(prediction, target):
    prediction, target = np.asarray(prediction), np.asarray(target)
    if (prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 3
            or not prediction.shape[0] or not prediction.shape[2] or not prediction.shape[3]):
        raise ValueError("Expected matching nonempty BCHW RGB arrays")
    for value in (prediction, target):
        if (not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all()
                or value.min() < 0 or value.max() > 1):
            raise ValueError("Expected finite floating RGB in [0,1]; no implicit rescaling/clipping")
    return prediction.astype(np.float64), target.astype(np.float64)


def per_image_psnr(prediction, target):
    prediction, target = _rgb_pair(prediction, target)
    mse = np.square(prediction - target).mean(axis=(1, 2, 3), dtype=np.float64)
    return -10 * np.log10(np.maximum(mse, metric_spec()["psnr"]["mse_floor"]))


def per_image_ssim(prediction, target):
    prediction, target = _rgb_pair(prediction, target)
    if min(prediction.shape[2:]) < 11:
        raise ValueError("SSIM requires image dimensions >= 11")
    return np.asarray([
        structural_similarity(p, t, channel_axis=0, data_range=1.0, win_size=11,
                              gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
                              K1=0.01, K2=0.03)
        for p, t in zip(prediction, target)
    ], dtype=np.float64)


def mean_scores(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite per-image scores")
    return values.mean(dtype=np.float64).item()


def per_image_lpips(metric, prediction, target):
    import torch

    if (prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 3
            or not prediction.shape[0] or min(prediction.shape[2:]) < 32):
        raise ValueError("Expected matching RGB BCHW with dimensions >= 32")
    for value in (prediction, target):
        if (value.dtype != torch.float32 or not torch.isfinite(value).all().item()
                or value.min().item() < 0 or value.max().item() > 1):
            raise ValueError("LPIPS requires finite float32 RGB in [0,1]")
    if metric.training or any(parameter.requires_grad for parameter in metric.parameters()):
        raise ValueError("LPIPS parameters must be frozen and in eval mode")
    with torch.inference_mode():
        scores = metric(2 * prediction - 1, 2 * target - 1).reshape(-1)
    if scores.shape != (prediction.shape[0],) or not torch.isfinite(scores).all().item():
        raise ValueError("Invalid per-image LPIPS output")
    return scores.detach().cpu().numpy().astype(np.float64)
