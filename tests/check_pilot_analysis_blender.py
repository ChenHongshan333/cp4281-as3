"""Check exact 16-bit PNG reading, threshold rules, and a 100-image analysis."""

import json
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyze_pilot import exposure_summary, load_stored_rgb, main, save_contact_sheet


def write_rgb16(path, values):
    height, width, _ = values.shape

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = b"".join(b"\0" + row.astype(">u2").tobytes() for row in values)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def check():
    with tempfile.TemporaryDirectory(prefix="pilot_analysis_check_", dir=ROOT / "outputs") as scratch:
        scratch = Path(scratch)
        # Non-8-bit-aligned values plus samples straddling the 0.98 threshold.
        values = np.array([[[12345, 32768, 64224], [64225, 65535, 0]],
                           [[20000, 10000, 30000], [40000, 50000, 60000]]], dtype=np.uint16)
        source = scratch / "precision.png"
        write_rgb16(source, values)
        decoded = load_stored_rgb(source)
        np.testing.assert_allclose(decoded, values[::-1].astype(np.float64) / 65535, rtol=0, atol=1e-7)
        assert np.count_nonzero(decoded > .98) == 2
        print("16-bit encoded RGB precision, vertical ordering, and >0.98 threshold checks passed", flush=True)

        rows = [{"mean_rgb": .5, "saturated_fraction": .01} for _ in range(100)]
        assert exposure_summary(rows)["images_with_more_than_1pct_saturated_values"] == 0
        rows[0]["saturated_fraction"] = .01001
        assert exposure_summary(rows)["numeric_targets_pass"]
        rows[1]["saturated_fraction"] = .01001
        assert not exposure_summary(rows)["numeric_targets_pass"]
        print("Strict >1% image rule and <=1% population rule checks passed", flush=True)

        # Asymmetric colors detect sheet flips; saving must preserve encoded values.
        preview = np.full((128, 128, 3), [.2, .4, .6], dtype=np.float32)
        preview[64:] = [.7, .3, .1]
        sheet = scratch / "preview.png"
        save_contact_sheet(sheet, [0], {0: preview}, 1)
        saved = load_stored_rgb(sheet)
        np.testing.assert_allclose(saved[10, 10], [.2, .4, .6], atol=1/255)
        np.testing.assert_allclose(saved[100, 10], [.7, .3, .1], atol=1/255)
        print("Contact-sheet orientation and encoded-color preservation checks passed", flush=True)

        data = scratch / "data" / "pilot"
        (data / "images").mkdir(parents=True)
        (data / "metadata").mkdir()
        output = scratch / "output"
        output.mkdir()
        config = json.loads((ROOT / "scene_config.json").read_text(encoding="utf-8"))
        (output / "scene_config.json").write_text(json.dumps(config), encoding="utf-8")
        request = {"run_name": "fixture", "start": 0, "count": 100, "device": "CUDA"}
        (output / "render_request.json").write_text(json.dumps(request), encoding="utf-8")
        levels = [19661, 26214, 32768, 39321, 45875]
        for index in range(100):
            image = np.full((512, 512, 3), levels[index % len(levels)], dtype=np.uint16)
            write_rgb16(data / "images" / f"{index:08d}.png", image)
            record = {"sample_id": index, "split": "pilot", "scene_config": config,
                      "render_settings": config["render"], "render_device": "CUDA",
                      "lights": [{}] * (index % 4 + 1), "camera_attempts": 1}
            (data / "metadata" / f"{index:08d}.json").write_text(json.dumps(record), encoding="utf-8")
        original_argv = sys.argv
        try:
            sys.argv = ["check", "--", "--data-root", str(data.parent), "--output-root", str(output)]
            main()
        finally:
            sys.argv = original_argv
        result = json.loads((output / "pilot_stats.json").read_text())
        assert result["image_count"] == 100 and result["numeric_targets_pass"]
        assert not result["has_at_least_200_images"] and result["visual_review"].startswith("pending")
        assert abs(result["median_image_mean"] - 32768/65535) < 1e-7
        assert abs(result["p05_image_mean"] - 19661/65535) < 1e-7
        assert abs(result["p95_image_mean"] - 45875/65535) < 1e-7
        assert result["light_count_histogram"] == {str(n): 25 for n in range(1, 5)}
        assert len(set(result["random_contact_sheet_ids"])) == 25
        assert (output / "contact_sheet.png").exists() and (output / "extremes_sheet.png").exists()
        assert len(json.loads((output / "per_image_stats.json").read_text())) == 100
        print("Full 100-image analysis checks passed; final calibration remains pending at 100 images", flush=True)
    print("PILOT ANALYSIS CHECKS PASSED; temporary fixture files removed", flush=True)


if __name__ == "__main__":
    check()
