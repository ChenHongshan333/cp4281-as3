"""Validate formal-statistics calculations and bounds on synthetic four-split data."""

import copy
import json
import math
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"tests"))
from analyze_dataset import analyze_split, check_bounds, scalar_summary
from check_pilot_analysis_blender import write_rgb16
import dataset_jobs as formal
from sampler import sample_record


def main():
    stats = scalar_summary([1., 2., 3., 4.], [0, 5])
    assert stats["mean"] == stats["median"] == 2.5
    assert math.isclose(stats["p05"], 1.15) and sum(stats["histogram_counts"]) == 4
    config = json.loads((ROOT/"calibration/scene_config.json").read_text(encoding="utf-8"))
    manifest = {"mesh_sha256": "synthetic", "blender_version": "5.0.1"}
    geometry = {"vertex_count": 437645, "face_count": 871414, "floor_z": -.7,
                "dragon_bounds_min": [-1., -.45, -.7], "dragon_bounds_max": [1., .45, .7]}
    levels = [19661, 26214, 32768, 39321]
    with tempfile.TemporaryDirectory(prefix="dataset_stats_check_", dir=ROOT/"outputs") as scratch:
        scratch = Path(scratch)
        seeds = set()
        with patch.object(formal, "DATA", scratch/"data"):
            for split in formal.SPLITS:
                for index, value in enumerate(levels):
                    image, metadata = formal.paths_for(split, index)
                    image.parent.mkdir(parents=True, exist_ok=True)
                    metadata.parent.mkdir(parents=True, exist_ok=True)
                    write_rgb16(image, np.full((512,512,3), value, dtype=np.uint16))
                    record = sample_record(config, split, index)
                    record.update({"image": f"{split}/images/{index:08d}.png", "scene_config": config,
                                   "render_settings": config["render"], "mesh_sha256": "synthetic",
                                   "blender_version": "5.0.1", "render_device": "CUDA", "scene_geometry": geometry})
                    metadata.write_text(json.dumps(record), encoding="utf-8")
                output = scratch/"summary"/split
                summary, parameters = analyze_split(split, 4, formal, manifest, config, output, seeds)
                assert summary["decoded_image_count"] == 4 and summary["metadata_bounds_checks_pass"]
                expected = np.array(levels,dtype=np.float64)/65535
                assert abs(summary["median_image_mean"]-np.median(expected)) < 1e-7
                assert summary["images_with_more_than_1pct_saturated_values"] == 0
                assert "final_calibration_gate" not in summary
                for group in summary["image_stats_by_light_count"].values():
                    assert "final_calibration_gate" not in group
                assert parameters["camera_radius"]["count"] == 4
                light_total = sum(int(key)*value for key,value in summary["light_count_histogram"].items())
                assert parameters["light_energy_watts"]["count"] == light_total
                assert sum(parameters["light_energy_watts"]["histogram_counts"]) == light_total
                low, high = (60,70) if split=="ood" else (12,50)
                assert low <= parameters["camera_elevation_degrees"]["min"] <= parameters["camera_elevation_degrees"]["max"] <= high
                assert (output/"contact_sheet.png").exists() and (output/"extremes_sheet.png").exists()
                print(f"Synthetic {split}: RGB statistics, distributions, OOD bounds, and sheets passed", flush=True)
        assert len(seeds) == 16
        bad = sample_record(config, "train", 0)
        bad["scene_geometry"] = geometry
        try:
            check_bounds(bad, "ood", config)
        except ValueError as error:
            assert "elevation" in str(error)
        else:
            raise AssertionError("In-distribution camera must not pass OOD bounds")
        bad = copy.deepcopy(bad)
        bad["lights"][0]["energy_watts"] = 181/math.sqrt(len(bad["lights"]))
        try:
            check_bounds(bad, "train", config)
        except ValueError as error:
            assert "energy before count scaling" in str(error)
        else:
            raise AssertionError("Out-of-range unscaled energy must be rejected")
    print("DATASET STATISTICS CHECKS PASSED; synthetic fixtures removed; no rendering", flush=True)


if __name__ == "__main__":
    main()
