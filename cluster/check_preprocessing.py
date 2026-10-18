"""Verify preprocessing on fixtures and eight train PNGs; never build a cache."""

import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import traceback
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(result):
    import numpy as np
    import OpenImageIO as oiio
    from preprocessing import downsample_rgb16, preprocessing_spec, quantize_u16_sum, read_rgb16

    if "bpy" in sys.modules:
        raise RuntimeError("This check must run outside Blender")
    result.update(numpy_version=np.__version__, openimageio_version=oiio.VERSION_STRING,
                  preprocessing_spec=preprocessing_spec())
    result["source_sha256"] = {str(path.relative_to(ROOT)): digest(path) for path in (
        ROOT / "preprocessing.py", ROOT / "tests/test_preprocessing.py",
        ROOT / "verify_part1_external.py", Path(__file__).resolve())}
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_preprocessing.py")
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    result["unit_tests"] = {"run": tests.testsRun, "skipped": len(tests.skipped),
                            "failures": len(tests.failures), "errors": len(tests.errors)}
    if not tests.wasSuccessful() or tests.skipped or not tests.testsRun:
        raise RuntimeError("All preprocessing tests must pass without skips")

    baseline_path = ROOT / "outputs/dataset_stats/train/per_image_stats.json"
    baseline = {row["sample_id"]: row for row in json.loads(baseline_path.read_text(encoding="utf-8"))}
    result["part1_baseline_sha256"] = digest(baseline_path)
    ids = random.Random(4281).sample(range(10000), 8)
    result.update(selection_seed=4281, selection_split="train", selected_ids=ids, samples=[])
    indices = np.arange(0, 512, 4)
    for sample_id in ids:
        image = ROOT / "data/final/train/images" / f"{sample_id:08d}.png"
        metadata = ROOT / "data/final/train/metadata" / f"{sample_id:08d}.json"
        before = {"image": digest(image), "metadata": digest(metadata)}
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if record["sample_id"] != sample_id or record["split"] != "train":
            raise ValueError("Unexpected sample identity: " + str(metadata))
        raw = read_rgb16(image)
        if raw.shape != (512, 512, 3) or raw.dtype != np.dtype("uint16"):
            raise ValueError("Native source shape/dtype mismatch")
        processed = downsample_rgb16(raw, 128)
        if processed.shape != (128, 128, 3) or processed.dtype != np.dtype("uint8"):
            raise ValueError("Output shape/dtype mismatch")
        # An independent spatial reduction avoids reusing the production reshape.
        reference = np.add.reduceat(raw.astype(np.float64), indices, axis=0)
        reference = np.add.reduceat(reference, indices, axis=1) / (16 * 65535)
        error = float(np.max(np.abs(processed.astype(np.float64) / 255 - reference)))
        if error > 0.5 / 255 + 1e-12:
            raise ValueError("Output exceeds a half-step quantization error: " + str(image))
        source_means = raw.mean(axis=(0, 1), dtype=np.float64) / 65535
        if not np.allclose(reference.mean(axis=(0, 1)), source_means, rtol=0, atol=1e-12):
            raise ValueError("Area reduction did not preserve channel means")
        if np.max(np.abs(processed.mean(axis=(0, 1), dtype=np.float64) / 255 - source_means)) > 0.5 / 255 + 1e-12:
            raise ValueError("Quantized channel mean drift exceeds the rounding bound")
        # Check exact tie-breaking with separately sliced windows and Python sums.
        for y, x in ((0, 0), (0, 127), (127, 0), (127, 127), (64, 64), (31, 97)):
            for channel in range(3):
                total = sum(int(value) for value in raw[4*y:4*y+4, 4*x:4*x+4, channel].flat)
                if int(processed[y, x, channel]) != quantize_u16_sum(total, 16):
                    raise ValueError("Exact block reference mismatch")
        raw_mean = float(raw.mean(dtype=np.float64) / 65535)
        mean_difference = abs(raw_mean - baseline[sample_id]["mean_rgb"])
        if mean_difference > 1e-7:
            raise ValueError("Native mean differs from prior Part 1 analysis")
        if before != {"image": digest(image), "metadata": digest(metadata)}:
            raise ValueError("Original source files changed during this check")
        result["samples"].append({
            "sample_id": sample_id, "original_sha256": before,
            "source_mean": raw_mean, "uint8_output_mean": float(processed.mean() / 255),
            "difference_from_part1_mean": mean_difference,
            "max_normalized_quantization_error": error,
            "native_values_off_u8_expanded_grid": int(np.count_nonzero(raw % 257)),
        })
        print(f"Preprocessing passed: train/{sample_id:08d}", flush=True)
    result.update(status="PASS", images_checked=len(ids), source_shape=[512, 512, 3],
                  output_shape=[128, 128, 3], originals_unchanged=True,
                  max_normalized_quantization_error=max(row["max_normalized_quantization_error"] for row in result["samples"]))


def main():
    job_id = os.environ.get("SLURM_JOB_ID", "manual")
    if job_id != "manual" and not job_id.isdigit():
        raise SystemExit("Unexpected Slurm job identifier")
    result = {"status": "FAILED", "job_id": job_id, "host": platform.node(),
              "python": sys.executable, "python_version": sys.version,
              "full_cache_created": False, "sample_images_saved": False,
              "input_matrix_saved": False, "training_started": False}
    try:
        check(result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    destination = ROOT / "outputs/preprocessing_check" / f"result_{job_id}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    print("Result: " + str(destination), flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
