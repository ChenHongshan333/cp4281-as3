"""Recheck Part 1 pixels outside Blender with its existing standalone Python packages."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import OpenImageIO as oiio

OUT = Path("outputs/part1_external_audit")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rgb16(path, resolution=512):
    """Read native PNG integers, without color transforms or a Blender process."""
    stream = oiio.ImageInput.open(str(path))
    if stream is None:
        raise ValueError(f"Cannot open {path}: {oiio.geterror()}")
    try:
        spec = stream.spec()
        if (spec.width, spec.height, spec.nchannels, str(spec.format)) != (resolution, resolution, 3, "uint16"):
            raise ValueError(f"Expected {resolution}x{resolution} RGB16 PNG: {path}")
        pixels = stream.read_image(format=oiio.UINT16)
        if pixels is None:
            raise ValueError(f"Cannot decode {path}: {stream.geterror()}")
        return np.asarray(pixels, dtype=np.uint16)
    finally:
        stream.close()


def pixel_stats(pixels):
    return {"mean_rgb": float(pixels.mean(dtype=np.float64) / 65535),
            "saturated_fraction": float(np.count_nonzero(pixels > .98 * 65535) / pixels.size)}


def summarize(rows):
    means = np.array([r["mean_rgb"] for r in rows], dtype=np.float64)
    count = sum(r["saturated_fraction"] > .01 for r in rows)
    return {"image_count": len(rows), "median_image_mean": float(np.median(means)),
            "p05_image_mean": float(np.percentile(means, 5)),
            "p95_image_mean": float(np.percentile(means, 95)),
            "min_image_mean": float(means.min()), "max_image_mean": float(means.max()),
            "images_with_more_than_1pct_saturated_values": count}


def compare_pixels(original, rerender):
    if original.shape != rerender.shape:
        raise ValueError("Re-render shape mismatch")
    difference = (original.astype(np.float64) - rerender.astype(np.float64)) / 65535
    mse = float(np.mean(difference * difference))
    return {"mse": mse, "psnr_db": -10 * math.log10(mse) if mse else None,
            "identical_pixels": mse == 0,
            "max_abs_channel_difference": float(np.max(np.abs(difference))),
            "above_40_db": mse == 0 or -10 * math.log10(mse) > 40}


def check_previous(summary, previous):
    for key, value in summary.items():
        if key.endswith("count") or key == "images_with_more_than_1pct_saturated_values":
            if value != previous[key]:
                raise ValueError(f"Count differs for {key}: {value} vs {previous[key]}")
        elif abs(value - previous[key]) > 1e-7:
            raise ValueError(f"Pixel statistics differ for {key}: {value} vs {previous[key]}")


def collect_parameters(record, config, split, values):
    def add(key, value):
        values.setdefault(key, []).append(value)
    def within(value, bounds):
        if not bounds[0]-1e-6 <= value <= bounds[1]+1e-6:
            raise ValueError(f"Metadata outside range: {value}, {bounds}")
    sampling = config["sampling"]
    for kind, poses in (("camera", [record["camera"]]), ("light", record["lights"])):
        for pose in poses:
            x, y, z = pose["position"]
            radius = math.sqrt(x*x+y*y+z*z)
            elevation = math.degrees(math.atan2(z, math.hypot(x, y)))
            add(f"{kind}_radius", radius)
            add(f"{kind}_azimuth_degrees", math.degrees(math.atan2(y, x)) % 360)
            add(f"{kind}_elevation_degrees", elevation)
            within(radius, sampling[f"{kind}_radius"])
            elevation_key = "ood_camera_elevation_degrees" if kind == "camera" and split == "ood" else f"{kind}_elevation_degrees"
            within(elevation, sampling[elevation_key])
            q = pose["orientation_quaternion_xyzw"]
            if abs(sum(v*v for v in q)-1) > 1e-6 or q[3] < 0 or z <= record["scene_geometry"]["floor_z"]:
                raise ValueError("Invalid pose")
            for axis, value in zip("xyz", pose["position"]):
                add(f"{kind}_position_{axis}", value)
            for axis, value in zip("xyzw", q):
                add(f"{kind}_quaternion_{axis}", value)
    for key, value in (("focal_length_mm", record["camera"]["focal_length_mm"]),
                       ("ambient_strength", record["world"]["ambient_strength"]),
                       ("roughness", record["material"]["roughness"]),
                       ("light_count", len(record["lights"]))):
        within(value, sampling[key])
        add(key, value)
    within(record["camera_attempts"], [1, sampling["max_camera_attempts"]])
    add("camera_attempts", record["camera_attempts"])
    add("total_light_energy_watts", sum(light["energy_watts"] for light in record["lights"]))
    for light in record["lights"]:
        within(light["energy_watts"]*math.sqrt(len(record["lights"])), sampling["light_energy_watts"])
        within(light["square_size"], sampling["light_size"])
        add("light_energy_watts", light["energy_watts"])
        add("light_square_size", light["square_size"])
        for channel, value in zip("rgb", light["color_linear_rgb"]):
            within(value, [sampling["light_color_min_channel"], 1])
            add(f"light_color_{channel}", value)


def check_distributions(values, previous):
    if set(values) != set(previous):
        raise ValueError("Parameter-distribution keys differ")
    for key, items in values.items():
        v = np.asarray(items, dtype=np.float64)
        old = previous[key]
        measured = {"count": len(items), "min": float(v.min()), "max": float(v.max()),
                    "mean": float(v.mean()), "std": float(v.std()), "median": float(np.median(v)),
                    "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))}
        if any(not math.isclose(value, old[name], rel_tol=1e-10, abs_tol=1e-12) for name, value in measured.items()):
            raise ValueError(f"Parameter statistics differ: {key}")
        counts, _ = np.histogram(v, bins=old["histogram_edges"])
        if counts.tolist() != old["histogram_counts"] or int(counts.sum()) != len(items):
            raise ValueError(f"Parameter histogram differs: {key}")


def main():
    if "bpy" in sys.modules:
        raise RuntimeError("Run with standalone Python, not Blender")
    request = read(OUT / "request.json")
    if digest(__file__) != request["verifier_sha256"]:
        raise ValueError("Audit source differs from frozen request")
    for path, checksum in request["baseline_sha256"].items():
        if digest(path) != checksum:
            raise ValueError(f"Baseline changed: {path}")
    source = Path("outputs/final_render/source").resolve()
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location("formal_external", source / "dataset_jobs.py")
    formal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(formal)
    manifest = formal.load_manifest()
    config = read("outputs/final_render/scene_config.json")
    baseline = read("outputs/dataset_stats/dataset_summary.json")
    seed_set, summaries, max_mean_difference = set(), {}, 0.0
    for split, count in formal.SPLITS.items():
        prior = read(f"outputs/dataset_stats/{split}/per_image_stats.json")
        if [r["sample_id"] for r in prior] != list(range(count)):
            raise ValueError(f"Invalid previous sample IDs: {split}")
        for folder, suffix in (("images", "png"), ("metadata", "json")):
            actual = {p.stem for p in (formal.DATA / split / folder).glob(f"*.{suffix}")}
            if actual != {f"{i:08d}" for i in range(count)}:
                raise ValueError(f"Invalid file set: {split}/{folder}")
        rows, parameters = [], {}
        for sample_id in range(count):
            formal.check_pair(split, sample_id, manifest, config)
            image, metadata = formal.paths_for(split, sample_id)
            record = read(metadata)
            collect_parameters(record, config, split, parameters)
            if record["seed"] in seed_set:
                raise ValueError("Duplicate seed")
            seed_set.add(record["seed"])
            values = pixel_stats(load_rgb16(image))
            delta = abs(values["mean_rgb"] - prior[sample_id]["mean_rgb"])
            max_mean_difference = max(max_mean_difference, delta)
            if delta > 1e-7 or values["saturated_fraction"] != prior[sample_id]["saturated_fraction"]:
                raise ValueError(f"Decoded pixels disagree with prior statistics: {split}/{sample_id}")
            rows.append({"sample_id": sample_id, **values})
            if (sample_id + 1) % 500 == 0:
                print(f"External audit: {split} {sample_id+1}/{count}", flush=True)
        summaries[split] = summarize(rows)
        check_previous(summaries[split], baseline["splits"][split])
        check_distributions(parameters, read(f"outputs/dataset_stats/{split}/parameter_distributions.json"))
    pilots = {}
    for run_name, count in (("pilot_01", 100), ("pilot_final", 200)):
        old = read(f"outputs/{run_name}/pilot_stats.json")
        rows = [pixel_stats(load_rgb16(Path(f"data/pilot_01/pilot/images/{i:08d}.png"))) for i in range(count)]
        pilots[run_name] = summarize(rows)
        check_previous(pilots[run_name], old)
    final = pilots["pilot_final"]
    if not (.4 <= final["median_image_mean"] <= .6 and final["p05_image_mean"] >= .2
            and final["p95_image_mean"] <= .8 and final["images_with_more_than_1pct_saturated_values"] / 200 <= .01):
        raise ValueError("Final pilot targets failed")
    selection = read("outputs/repro_check/selection.json")
    old_repro = read("outputs/repro_check/result.json")
    ids = [r["sample_id"] for r in selection["samples"]]
    if ids != random.Random(4281).sample(range(10000), 5):
        raise ValueError("Re-render selection differs from fixed random selection")
    old_samples = {r["sample_id"]: r for r in old_repro["samples"]}
    reproduction = []
    for item in selection["samples"]:
        paths = {key: Path(item[key]) for key in ("original_image", "metadata", "rerender_image")}
        before = {key: digest(path) for key, path in paths.items()}
        if any(before[key] != item[f"{key}_sha256"] for key in ("original_image", "metadata")):
            raise ValueError("Original image/metadata differs from pre-render hash")
        metrics = compare_pixels(load_rgb16(paths["original_image"]), load_rgb16(paths["rerender_image"]))
        if not metrics["above_40_db"]:
            raise ValueError("Re-render PSNR below threshold")
        previous = old_samples[item["sample_id"]]["psnr_db"]
        if previous is not None and metrics["psnr_db"] is not None and abs(previous - metrics["psnr_db"]) > .1:
            raise ValueError("Raw-integer and prior float32 PSNR differ by more than 0.1 dB")
        if before != {key: digest(path) for key, path in paths.items()}:
            raise ValueError("Input files changed during pixel comparison")
        reproduction.append({"sample_id": item["sample_id"], **metrics})
    result = {"status": "passed", "execution": "Standalone Python; bpy absent; no rendering",
              "python_version": sys.version, "numpy_version": np.__version__, "openimageio_version": oiio.VERSION_STRING,
              "measurement": "Native uint16 PNG RGB /65535 in float64; no color transform or alpha",
              "formal_pairs_decoded": sum(r["image_count"] for r in summaries.values()),
              "distinct_seed_count": len(seed_set), "splits": summaries, "pilots": pilots,
              "all_124_parameter_distributions_recomputed": True,
              "maximum_per_image_mean_difference_from_prior": max_mean_difference,
              "reproduction": reproduction, "originals_unchanged": True,
              "psnr_precision_note": "Native integer PSNR may differ slightly from earlier Blender float32-decoded PSNR; both must exceed 40 dB.",
              "request_sha256": digest(OUT / "request.json")}
    destination = OUT / "result.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print("External Part 1 audit passed: 12500 formal pairs, both pilots, five re-renders; no Blender process", flush=True)


if __name__ == "__main__":
    main()
