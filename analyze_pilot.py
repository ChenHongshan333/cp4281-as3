"""Analyze stored 16-bit pilot PNGs with Blender's bundled NumPy; no rendering."""

from __future__ import annotations

import argparse
import json
import random
import struct
import sys
from pathlib import Path

import bpy
import numpy as np


def load_stored_rgb(path: Path) -> np.ndarray:
    """Read encoded PNG channel values, without sRGB linearization or AgX."""
    image = bpy.data.images.load(str(path.resolve()), check_existing=False)
    try:
        image.colorspace_settings.name = "Non-Color"
        width, height = image.size
        buffer = np.empty(width * height * image.channels, dtype=np.float32)
        image.pixels.foreach_get(buffer)
        rgb = buffer.reshape(height, width, image.channels)[..., :3].copy()
        if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError(f"Invalid stored channel values: {path}")
        return rgb
    finally:
        bpy.data.images.remove(image)


def exposure_summary(rows: list[dict]) -> dict:
    means = np.array([row["mean_rgb"] for row in rows], dtype=np.float64)
    clipped = sum(row["saturated_fraction"] > 0.01 for row in rows)
    median = float(np.median(means))
    p05, p95 = map(float, np.percentile(means, [5, 95], method="linear"))
    fraction = clipped / len(rows)
    checks = {
        "median_mean_in_0.40_to_0.60": 0.4 <= median <= 0.6,
        "p05_mean_at_least_0.20": p05 >= 0.2,
        "p95_mean_at_most_0.80": p95 <= 0.8,
        "fraction_of_saturated_images_at_most_0.01": fraction <= 0.01,
    }
    return {
        "image_count": len(rows), "median_image_mean": median,
        "p05_image_mean": p05, "p95_image_mean": p95,
        "min_image_mean": float(means.min()), "max_image_mean": float(means.max()),
        "images_with_more_than_1pct_saturated_values": clipped,
        "fraction_of_images_with_more_than_1pct_saturated_values": fraction,
        "numeric_target_checks": checks, "numeric_targets_pass": all(checks.values()),
        "has_at_least_200_images": len(rows) >= 200,
        "visual_review": "pending: upright posture, framing, and dragon/floor separation",
        "final_calibration_gate": "pending: requires >=200 images, numeric targets, and visual review",
    }


# Small numeric labels avoid adding font or imaging package dependencies on the cluster.
DIGITS = (
    ("111", "101", "101", "101", "111"),
    ("010", "110", "010", "010", "111"),
    ("111", "001", "111", "100", "111"),
    ("111", "001", "111", "001", "111"),
    ("101", "101", "111", "001", "001"),
    ("111", "100", "111", "001", "111"),
    ("111", "100", "111", "101", "111"),
    ("111", "001", "010", "010", "010"),
    ("111", "101", "111", "101", "111"),
    ("111", "101", "111", "001", "111"),
)


def save_contact_sheet(path: Path, ids: list[int], previews: dict, columns: int):
    tile, label_height, scale = 128, 20, 2
    row_count = (len(ids) + columns - 1) // columns
    canvas = np.ones((row_count * (tile + label_height), columns * tile, 4), dtype=np.float32)
    for index, sample_id in enumerate(ids):
        row, column = divmod(index, columns)
        # Blender image buffers start at the bottom; fill sheet rows from its top.
        y = (row_count - row - 1) * (tile + label_height)
        x = column * tile
        canvas[y:y + tile, x:x + tile, :3] = previews[sample_id]
        for digit_index, digit in enumerate(f"{sample_id:04d}"):
            for glyph_row, pattern in enumerate(DIGITS[int(digit)]):
                for glyph_column, bit in enumerate(pattern):
                    if bit == "1":
                        gy = y + tile + label_height - 4 - (glyph_row + 1) * scale
                        gx = x + 6 + digit_index * 8 + glyph_column * scale
                        canvas[gy:gy + scale, gx:gx + scale, :3] = 0
    image = bpy.data.images.new("Pilot review sheet", width=canvas.shape[1], height=canvas.shape[0], float_buffer=True)
    try:
        image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(canvas.ravel())
        image.file_format = "PNG"
        image.filepath_raw = str(path.resolve())
        image.save()
    finally:
        bpy.data.images.remove(image)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Round root, e.g. data/pilot_01")
    parser.add_argument("--output-root", type=Path, required=True, help="Round artifacts, e.g. outputs/pilot_01")
    args = parser.parse_args(argv)
    config = json.loads((args.output_root / "scene_config.json").read_text(encoding="utf-8"))
    request = json.loads((args.output_root / "render_request.json").read_text(encoding="utf-8"))
    expected = {f"{index:08d}" for index in range(request["start"], request["start"] + request["count"])}
    if request["count"] < 100:
        raise ValueError("Exposure calibration rounds require at least 100 images")
    images = args.data_root / "pilot" / "images"
    metadata = args.data_root / "pilot" / "metadata"
    if {p.stem for p in images.glob("*.png")} != expected or {p.stem for p in metadata.glob("*.json")} != expected:
        raise ValueError("Image/JSON sets differ from the saved render request")
    rows, previews = [], {}
    for stem in sorted(expected):
        path = images / f"{stem}.png"
        with path.open("rb") as stream:
            header = stream.read(33)
        if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">IIBB", header[16:26]) != (512, 512, 16, 2):
            raise ValueError(f"Expected 512x512 16-bit RGB PNG: {path}")
        record = json.loads((metadata / f"{stem}.json").read_text(encoding="utf-8"))
        if (record["scene_config"] != config or record["render_settings"] != config["render"]
                or record["sample_id"] != int(stem) or record["split"] != "pilot"
                or record["render_device"] != request["device"]):
            raise ValueError(f"Metadata differs from the round snapshot: {stem}")
        rgb = load_stored_rgb(path)
        if rgb.shape != (512, 512, 3):
            raise ValueError(f"Unexpected decoded shape: {path}")
        sample_id = int(stem)
        rows.append({
            "sample_id": sample_id, "mean_rgb": float(rgb.mean(dtype=np.float64)),
            "saturated_fraction": float(np.count_nonzero(rgb > 0.98) / rgb.size),
            "light_count": len(record["lights"]), "camera_attempts": record["camera_attempts"],
        })
        previews[sample_id] = rgb.reshape(128, 4, 128, 4, 3).mean(axis=(1, 3))
    summary = exposure_summary(rows)
    random_ids = random.Random(4281).sample([row["sample_id"] for row in rows], 25)
    groups = {
        "darkest": sorted(rows, key=lambda row: (row["mean_rgb"], row["sample_id"]))[:4],
        "brightest": sorted(rows, key=lambda row: (-row["mean_rgb"], row["sample_id"]))[:4],
        "most_saturated": sorted(rows, key=lambda row: (-row["saturated_fraction"], row["sample_id"]))[:4],
    }
    extreme_ids = [row["sample_id"] for group in groups.values() for row in group]
    summary.update({
        "run_name": request["run_name"],
        "measurement": "Stored 16-bit PNG RGB / 65535; Non-Color read; no linearization; alpha excluded",
        "saturation_value_threshold": 0.98, "saturated_image_fraction_threshold": 0.01,
        "percentile_method": "linear", "contact_sheet_seed": 4281,
        "random_contact_sheet_ids": random_ids,
        "extremes_sheet_rows": {key: [row["sample_id"] for row in group] for key, group in groups.items()},
        "light_count_histogram": {str(n): sum(row["light_count"] == n for row in rows) for n in range(1, 5)},
        "max_camera_attempts": max(row["camera_attempts"] for row in rows),
    })
    save_contact_sheet(args.output_root / "contact_sheet.png", random_ids, previews, 5)
    save_contact_sheet(args.output_root / "extremes_sheet.png", extreme_ids, previews, 4)
    for filename, value in (("pilot_stats.json", summary), ("per_image_stats.json", rows)):
        (args.output_root / filename).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Pilot analysis completed: {request['run_name']}; {len(rows)} images", flush=True)


if __name__ == "__main__":
    main()
