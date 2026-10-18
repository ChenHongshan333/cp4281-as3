"""Fixed E3 selections and lossless image montages; no model/metric imports."""

import math
import random

RANDOM_IDS = [734, 61, 34, 405, 119, 621, 367, 995]
PAGE_SIZE = (1280, 1810)
PANEL_X = (50, 448, 846)
PANEL_Y = (154, 564, 974, 1384)


def qualitative_spec():
    return {"version": "e3_v1", "scope": "E3; test only; reuse evaluation 971300",
            "random_seed": 4281, "common_random_ids": list(RANDOM_IDS),
            "random_selection": "Python Random(4281).sample(range(1000),8); fixed before viewing images",
            "worst_count_per_model": 4, "worst_order": "lowest saved test PSNR; sample_id breaks ties",
            "overlap": "retain any random/worst overlap; no resampling",
            "panels": ["ground truth", "prediction", "absolute error x4"],
            "display": "RGB uint8, floor(255*x+0.5); original metrics/predictions unchanged",
            "error": "clip(4*abs(float32_prediction - float32_cached_uint8/255),0,1); no per-image rescaling",
            "native_triptych_shape": [128, 384, 3], "page_size": list(PAGE_SIZE),
            "page_zoom": "3x nearest; no crop, flip, smoothing or color transform",
            "pages_per_model": 3, "page_contents": ["random IDs 1-4", "random IDs 5-8", "4 worst IDs"]}


def select_examples(rows, seed=4281, random_count=8, worst_count=4):
    if len(rows) < max(random_count, worst_count) or random_count < 1 or worst_count < 1:
        raise ValueError("Insufficient rows for the requested random/worst selections")
    if [row["sample_id"] for row in rows] != list(range(len(rows))):
        raise ValueError("Expected complete row i = sample_id i score records")
    for row in rows:
        if row["light_count"] not in (1, 2, 3, 4):
            raise ValueError("Invalid light count")
        if any(not math.isfinite(row[key]) for key in ("psnr", "ssim", "lpips")):
            raise ValueError("Nonfinite saved metric")
    random_ids = random.Random(seed).sample(range(len(rows)), random_count)
    worst_ids = [row["sample_id"] for row in sorted(rows, key=lambda row: (row["psnr"], row["sample_id"]))[:worst_count]]
    return {"random_ids": random_ids, "worst_ids": worst_ids,
            "overlap_ids": sorted(set(random_ids) & set(worst_ids))}


def native_triptych(target, prediction):
    import numpy as np

    if (target.ndim != 3 or target.shape[-1] != 3 or target.dtype != np.uint8
            or prediction.shape != (3, *target.shape[:2]) or prediction.dtype != np.float32
            or not np.isfinite(prediction).all() or prediction.min() < 0 or prediction.max() > 1):
        raise ValueError("Expected uint8 HWC truth and matching float32 CHW RGB prediction in [0,1]")
    predicted = prediction.transpose(1, 2, 0)
    truth_float = target.astype(np.float32) / np.float32(255)
    error = np.float32(4) * np.abs(predicted - truth_float)

    def display(values):
        return np.floor(np.clip(values, 0, 1) * np.float32(255) + np.float32(0.5)).astype(np.uint8)

    return np.concatenate((target, display(predicted), display(error)), axis=1)


def render_page(strips, rows, title, subtitle):
    """Compose native 384x128 RGB strips at exactly 3x integer display zoom."""
    from PIL import Image, ImageDraw, ImageFont

    if len(strips) != 4 or len(rows) != 4:
        raise ValueError("Each page contains exactly four triptychs")
    if any(strip.mode != "RGB" or strip.size != (384, 128) for strip in strips):
        raise ValueError("Expected native 384x128 RGB strips")
    page = Image.new("RGB", PAGE_SIZE, "white")
    draw = ImageDraw.Draw(page)

    def text(x, y, value, size, maximum_width=None):
        # Pillow's bundled scalable default font: no font download/installation.
        font = ImageFont.load_default(size=size)
        if maximum_width is not None and draw.textbbox((0, 0), value, font=font)[2] > maximum_width:
            raise ValueError("Figure label exceeds the available width")
        draw.text((x, y), value, fill=(24, 24, 24), font=font)

    text(50, 24, title, 26, 1180)
    text(50, 66, subtitle, 18, 1180)
    for x, label in zip(PANEL_X, ("Ground truth", "Prediction", "Absolute error x4 (clipped)")):
        text(x, 106, label, 20, 384)
    for strip, row, y in zip(strips, rows, PANEL_Y):
        caption = (f"Test {row['sample_id']:08d} | lights {row['light_count']} | "
                   f"PSNR {row['psnr']:.3f} dB | SSIM {row['ssim']:.4f} | LPIPS {row['lpips']:.4f}")
        text(50, y-24, caption, 17, 1180)
        for index, x in enumerate(PANEL_X):
            panel = strip.crop((index*128, 0, (index+1)*128, 128))
            page.paste(panel.resize((384, 384), resample=Image.Resampling.NEAREST), (x, y))
    text(50, 1788, "128x128 RGB, 3x nearest zoom. Error = clip(4*|prediction - truth|,0,1). Metrics copied from saved E1.", 13, 1180)
    return page


def save_pdf(pages, path):
    """Embed PNG page pixels into PDF without JPEG compression or smoothing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path, metadata={"Title": "CP4281 E3 qualitative comparisons", "CreationDate": None, "ModDate": None}) as pdf:
        for page in pages:
            figure = plt.figure(figsize=(PAGE_SIZE[0]/160, PAGE_SIZE[1]/160), dpi=160)
            try:
                axis = figure.add_axes((0, 0, 1, 1))
                axis.imshow(page, interpolation="none", origin="upper")
                axis.set_axis_off()
                pdf.savefig(figure, dpi=160)
            finally:
                plt.close(figure)
