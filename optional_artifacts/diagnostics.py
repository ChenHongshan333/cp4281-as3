"""Validation-only artifact probes; a grid proxy is not a quilting verdict."""

import math
import random

RANDOM_SEED = 428103


def phase_summary(sums, counts):
    if (len(sums) != 4 or len(counts) != 4
            or any(not math.isfinite(v) or v < 0 for v in sums)
            or any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in counts)):
        raise ValueError("Four finite nonnegative phase sums and positive integer counts required")
    boundary = sums[0] / counts[0]
    interior = math.fsum(sums[1:]) / sum(counts[1:])
    return {"phase_sums": list(sums), "phase_counts": list(counts),
            "phase_means": [s/n for s, n in zip(sums, counts)],
            "boundary_mean": boundary, "interior_mean": interior,
            "boundary_excess": boundary-interior,
            "boundary_to_interior_ratio": boundary/interior if interior else None}


def residual_profile(prediction, target):
    import numpy as np
    if prediction.shape != (3, 128, 128) or target.shape != prediction.shape:
        raise ValueError("Expected CHW RGB 128px pairs")
    for v in (prediction, target):
        if not np.issubdtype(v.dtype, np.floating) or not np.isfinite(v).all() or v.min() < 0 or v.max() > 1:
            raise ValueError("Expected finite floating RGB in [0,1]")
    residual = prediction.astype(np.float64)-target.astype(np.float64)
    result = {"l1": float(np.abs(residual).mean())}
    for name, axis in (("x", 2), ("y", 1)):
        difference = np.abs(np.diff(residual, axis=axis))
        sums, counts = [], []
        for phase in range(4):
            indices = np.flatnonzero(np.arange(1, 128) % 4 == phase)
            group = np.take(difference, indices, axis=axis)
            sums.append(float(group.sum(dtype=np.float64)))
            counts.append(int(group.size))
        result[name] = phase_summary(sums, counts)
    result["combined"] = phase_summary(
        [result["x"]["phase_sums"][i]+result["y"]["phase_sums"][i] for i in range(4)],
        [result["x"]["phase_counts"][i]+result["y"]["phase_counts"][i] for i in range(4)])
    return result


def aggregate_profiles(rows):
    if not rows:
        raise ValueError("Nonempty profiles required")
    return {axis: phase_summary(
        [math.fsum(r["residual_profile"][axis]["phase_sums"][i] for r in rows) for i in range(4)],
        [sum(r["residual_profile"][axis]["phase_counts"][i] for r in rows) for i in range(4)])
        for axis in ("x", "y", "combined")}


def select_rows(rows):
    if len(rows) < 8 or [r["sample_id"] for r in rows] != list(range(len(rows))):
        raise ValueError("Complete validation row order required")
    if any(not math.isfinite(r["psnr"]) or not math.isfinite(r["residual_profile"]["combined"]["boundary_excess"]) for r in rows):
        raise ValueError("Finite scores required")
    return {"random_01": random.Random(RANDOM_SEED).sample(range(len(rows)), 8)[:4],
            "random_02": random.Random(RANDOM_SEED).sample(range(len(rows)), 8)[4:],
            "worst_psnr": [r["sample_id"] for r in sorted(rows, key=lambda r: (r["psnr"], r["sample_id"]))[:4]],
            "largest_grid_excess": [r["sample_id"] for r in sorted(rows, key=lambda r: (-r["residual_profile"]["combined"]["boundary_excess"], r["sample_id"]))[:4]]}


def render_validation_page(strips, rows, selection_name):
    from PIL import Image, ImageDraw, ImageFont
    if len(strips) != 4 or len(rows) != 4 or any(s.mode != "RGB" or s.size != (384, 128) for s in strips):
        raise ValueError("Four native RGB triptychs required")
    page = Image.new("RGB", (1280, 1810), "white")
    draw = ImageDraw.Draw(page)
    def label(x, y, value, size):
        font = ImageFont.load_default(size=size)
        if draw.textbbox((x, y), value, font=font)[2]-x > 1180:
            raise ValueError("Caption exceeds page")
        draw.text((x, y), value, fill=(24, 24, 24), font=font)
    label(50, 24, "VALIDATION only | Query-token EMA 40000 | "+selection_name, 24)
    label(50, 66, "Artifact diagnosis; no training. Grid proxy is not proof of quilting.", 18)
    for x, text in zip((50, 448, 846), ("Ground truth", "Prediction", "Absolute error x4 (clipped)")):
        label(x, 106, text, 20)
    for strip, row, y in zip(strips, rows, (154, 564, 974, 1384)):
        label(50, y-24, f"Validation {row['sample_id']:08d} | PSNR {row['psnr']:.3f} | SSIM {row['ssim']:.4f} | LPIPS {row['lpips']:.4f}", 17)
        for i, x in enumerate((50, 448, 846)):
            panel = strip.crop((128*i, 0, 128*(i+1), 128))
            page.paste(panel.resize((384, 384), Image.Resampling.NEAREST), (x, y))
    label(50, 1788, "128px RGB; 3x nearest display. Error gain fixed at x4. Repeated selections are retained.", 13)
    return page
