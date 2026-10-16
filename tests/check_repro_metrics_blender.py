"""Check RGB PSNR precision/thresholds and original-file protection without rendering."""

import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from analyze_pilot import load_stored_rgb
from check_pilot_analysis_blender import write_rgb16
from repro_check import digest, selected_samples, validate_originals
from repro_metrics import compare_rgb


def main():
    ids = selected_samples()
    assert len(ids) == len(set(ids)) == 5 and all(0 <= sample_id < 10000 for sample_id in ids)
    assert ids == selected_samples()
    with tempfile.TemporaryDirectory(prefix="repro_metrics_check_", dir=ROOT / "outputs") as scratch:
        scratch = Path(scratch)
        original = scratch / "original.png"
        rerender = scratch / "rerender.png"
        metadata = scratch / "record.json"
        base = np.full((2, 4, 3), 20000, dtype=np.uint16)
        write_rgb16(original, base)
        rgb = load_stored_rgb(original)
        identical = compare_rgb(rgb, rgb.copy())
        assert identical["mse"] == 0 and identical["psnr_db"] is None
        assert identical["psnr_display"] == "inf" and identical["above_40_db"]
        json.dumps(identical, allow_nan=False)
        for difference, expected_pass in ((1, True), (655, True), (656, False)):
            write_rgb16(rerender, base + difference)
            metrics = compare_rgb(rgb, load_stored_rgb(rerender))
            expected = -20 * math.log10(difference / 65535)
            assert abs(metrics["psnr_db"] - expected) < .01, (metrics, expected)
            assert metrics["above_40_db"] == expected_pass
        try:
            compare_rgb(rgb, rgb[:, :1])
        except ValueError:
            pass
        else:
            raise AssertionError("Different image shapes must be rejected")
        metadata.write_text('{"source":"fixture"}', encoding="utf-8")
        item = {"sample_id": ids[0], "original_image": str(original), "rerender_image": str(rerender),
                "metadata": str(metadata), "original_image_sha256": digest(original), "metadata_sha256": digest(metadata)}
        selection = {"samples": [item]}
        validate_originals(selection)
        same_target = {**item, "rerender_image": str(original.resolve())}
        try:
            validate_originals({"samples": [same_target]})
        except ValueError as error:
            assert "overwrite" in str(error)
        else:
            raise AssertionError("Original image must be protected from overwrite")
        metadata.write_text('{"source":"changed"}', encoding="utf-8")
        try:
            validate_originals(selection)
        except ValueError as error:
            assert "changed" in str(error)
        else:
            raise AssertionError("Original JSON modification must be detected")
    print(f"Fixed random selection: {ids}", flush=True)
    print("REPRO METRICS CHECKS PASSED: 16-bit precision, >40 dB thresholds, identical images, source guards; no rendering", flush=True)


if __name__ == "__main__":
    main()
