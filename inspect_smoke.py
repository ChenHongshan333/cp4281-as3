"""Check copied smoke-test files and create a labeled contact sheet."""

import argparse
import json
import math
import struct
from pathlib import Path

from PIL import Image, ImageDraw

from sampler import sample_record, sample_seed


def check_finite(value):
    if isinstance(value, dict):
        for item in value.values():
            check_finite(item)
    elif isinstance(value, list):
        for item in value:
            check_finite(item)
    elif isinstance(value, float):
        assert math.isfinite(value), "Non-finite metadata value"


def check_equal(actual, expected, path):
    if isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), f"Sampler mismatch: {path}"
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), f"Schema mismatch: {path}"
        for key in expected:
            check_equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), f"Length mismatch: {path}"
        for index, (a, e) in enumerate(zip(actual, expected)):
            check_equal(a, e, f"{path}[{index}]")
    else:
        assert actual == expected, f"Sampler mismatch: {path}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "outputs" / "smoke_review")
    root = parser.parse_args().root.resolve()
    images = sorted((root / "pilot" / "images").glob("*.png"))
    metadata = sorted((root / "pilot" / "metadata").glob("*.json"))
    assert len(images) == len(metadata) == 5, "Expected five images and five JSON records"
    assert {p.stem for p in images} == {p.stem for p in metadata}, "Image/JSON names differ"
    sheet = Image.new("RGB", (5 * 256, 288), "white")
    draw = ImageDraw.Draw(sheet)
    results = []
    config = json.loads(Path(__file__).with_name("scene_config.json").read_text(encoding="utf-8"))
    for column, image_path in enumerate(images):
        record = json.loads((root / "pilot" / "metadata" / f"{image_path.stem}.json").read_text(encoding="utf-8"))
        header = image_path.read_bytes()[:33]
        assert header[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG signature"
        width, height, depth, color_type, compression, filtering, interlace = struct.unpack(
            ">IIBBBBB", header[16:29]
        )
        assert (width, height, depth, color_type) == (64, 64, 16, 2), "Expected 64x64 16-bit RGB PNG"
        check_finite(record)
        assert record["scene_config"] == config, "Copied metadata config differs from local config"
        assert record["sample_id"] == int(image_path.stem)
        assert record["seed"] == sample_seed(config["seed"], "pilot", record["sample_id"])
        assert record["render_device"] == "CUDA"
        settings = record["render_settings"]
        assert (settings["resolution"], settings["samples"], settings["denoise"]) == (64, 4, False)
        assert 1 <= len(record["lights"]) <= 4
        if "scene_geometry" in record:
            geometry = record["scene_geometry"]
            assert math.isclose(geometry["floor_z"], geometry["dragon_bounds_min"][2], abs_tol=1e-6)
            assert all(-1 - 1e-6 <= x <= 1 + 1e-6 for x in geometry["dragon_bounds_min"] + geometry["dragon_bounds_max"])
        for pose in [record["camera"], *record["lights"]]:
            q = pose["orientation_quaternion_xyzw"]
            assert abs(sum(x * x for x in q) - 1) < 1e-6
            assert q[3] >= 0
            assert pose["position"][2] > 0
        if record["camera_attempts"] == 1:
            expected = sample_record(config, "pilot", record["sample_id"])
            for key in expected:
                check_equal(record[key], expected[key], key)
        with Image.open(image_path) as im:
            preview = im.convert("RGB").resize((256, 256), Image.Resampling.NEAREST)
            sheet.paste(preview, (column * 256, 32))
        draw.text((column * 256 + 8, 8), f"Sample {record['sample_id']} | {len(record['lights'])} lights", fill="black")
        results.append({
            "sample_id": record["sample_id"],
            "image_dimensions": [width, height],
            "png_bit_depth": depth,
            "lights": len(record["lights"]),
            "camera_attempts": record["camera_attempts"],
            "metadata_checks": "passed",
        })
    sheet.save(root / "contact_sheet.png")
    (root / "file_checks.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Contact sheet: {root / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
