"""Read all formal PNG/JSON pairs and produce dataset statistics with bundled NumPy."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_pilot import exposure_summary, load_stored_rgb, save_contact_sheet

FORMAL = Path("outputs/final_render")
OUT = Path("outputs/dataset_stats")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def describe_images(rows):
    summary = exposure_summary(rows)
    for key in ("has_at_least_200_images", "visual_review", "final_calibration_gate"):
        summary.pop(key)
    summary["numeric_checks_are_descriptive_pilot_references"] = True
    return summary


def scalar_summary(values, limits, bins=20):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite parameter values")
    counts, edges = np.histogram(values, bins=bins, range=limits)
    if int(counts.sum()) != values.size:
        raise ValueError(f"Parameter falls outside histogram bounds {limits}")
    return {"count": int(values.size), "min": float(values.min()), "max": float(values.max()),
            "mean": float(values.mean()), "std": float(values.std()), "median": float(np.median(values)),
            "p05": float(np.percentile(values, 5)), "p95": float(np.percentile(values, 95)),
            "histogram_counts": counts.tolist(), "histogram_edges": edges.tolist()}


def spherical(position):
    x, y, z = position
    radius = math.sqrt(x*x + y*y + z*z)
    return radius, math.degrees(math.atan2(y, x)) % 360, math.degrees(math.atan2(z, math.hypot(x, y)))


def parameter_values(record):
    values = {}
    for kind, poses in (("camera", [record["camera"]]), ("light", record["lights"])):
        for pose in poses:
            radius, azimuth, elevation = spherical(pose["position"])
            for key, value in (("radius", radius), ("azimuth_degrees", azimuth), ("elevation_degrees", elevation)):
                values.setdefault(f"{kind}_{key}", []).append(value)
            for axis, value in zip("xyz", pose["position"]):
                values.setdefault(f"{kind}_position_{axis}", []).append(value)
            for axis, value in zip("xyzw", pose["orientation_quaternion_xyzw"]):
                values.setdefault(f"{kind}_quaternion_{axis}", []).append(value)
    for key, value in (
        ("focal_length_mm", record["camera"]["focal_length_mm"]),
        ("ambient_strength", record["world"]["ambient_strength"]),
        ("roughness", record["material"]["roughness"]),
        ("light_count", len(record["lights"])), ("camera_attempts", record["camera_attempts"]),
        ("total_light_energy_watts", sum(light["energy_watts"] for light in record["lights"])),
    ):
        values[key] = [value]
    for light in record["lights"]:
        values.setdefault("light_energy_watts", []).append(light["energy_watts"])
        values.setdefault("light_square_size", []).append(light["square_size"])
        for channel, value in zip("rgb", light["color_linear_rgb"]):
            values.setdefault(f"light_color_{channel}", []).append(value)
    return values


def parameter_limits(config):
    s = config["sampling"]
    limits = {
        "camera_radius": s["camera_radius"], "camera_azimuth_degrees": [0, 360],
        "camera_elevation_degrees": [min(s["camera_elevation_degrees"]), max(s["ood_camera_elevation_degrees"])],
        "focal_length_mm": s["focal_length_mm"], "ambient_strength": s["ambient_strength"],
        "roughness": s["roughness"], "light_count": [.5, 4.5],
        "light_radius": s["light_radius"], "light_azimuth_degrees": [0, 360],
        "light_elevation_degrees": s["light_elevation_degrees"], "light_square_size": s["light_size"],
        "light_energy_watts": [s["light_energy_watts"][0]/2, s["light_energy_watts"][1]],
        "total_light_energy_watts": [s["light_energy_watts"][0], s["light_energy_watts"][1]*2],
    }
    for kind in ("camera", "light"):
        distance = s[f"{kind}_radius"][1]
        for axis in "xyz":
            limits[f"{kind}_position_{axis}"] = [-distance, distance]
        for axis in "xyzw":
            limits[f"{kind}_quaternion_{axis}"] = [-1, 1]
    for channel in "rgb":
        limits[f"light_color_{channel}"] = [s["light_color_min_channel"], 1]
    return limits


def check_bounds(record, split, config):
    s = config["sampling"]

    def within(value, bounds, name):
        if not bounds[0] - 1e-6 <= value <= bounds[1] + 1e-6:
            raise ValueError(f"{split}/{record['sample_id']}: {name} outside sampling bounds")

    n = len(record["lights"])
    within(n, [1, 4], "light_count")
    within(record["camera_attempts"], [1, s["max_camera_attempts"]], "camera_attempts")
    within(record["camera"]["focal_length_mm"], s["focal_length_mm"], "focal length")
    within(record["world"]["ambient_strength"], s["ambient_strength"], "ambient")
    within(record["material"]["roughness"], s["roughness"], "roughness")
    for kind, poses in (("camera", [record["camera"]]), ("light", record["lights"])):
        for pose in poses:
            radius, _, elevation = spherical(pose["position"])
            within(radius, s[f"{kind}_radius"], f"{kind} radius")
            elevation_key = "ood_camera_elevation_degrees" if kind == "camera" and split == "ood" else f"{kind}_elevation_degrees"
            within(elevation, s[elevation_key], f"{kind} elevation")
            q = pose["orientation_quaternion_xyzw"]
            if not math.isclose(sum(value*value for value in q), 1, abs_tol=1e-6) or q[3] < 0:
                raise ValueError("Expected a canonical unit quaternion")
            if pose["position"][2] <= record["scene_geometry"]["floor_z"]:
                raise ValueError("Camera/light is below the floor")
    for light in record["lights"]:
        within(light["energy_watts"]*math.sqrt(n), s["light_energy_watts"], "light energy before count scaling")
        within(light["square_size"], s["light_size"], "light size")
        for value in light["color_linear_rgb"]:
            within(value, [s["light_color_min_channel"], 1], "light color")


def analyze_split(split, total, formal, manifest, config, output, seen_seeds):
    output.mkdir(parents=True, exist_ok=True)
    random_ids = random.Random(4281 + list(formal.SPLITS).index(split)).sample(range(total), min(25, total))
    rows, previews, distributions = [], {}, {}
    image_bytes = metadata_bytes = 0
    for sample_id in range(total):
        formal.check_pair(split, sample_id, manifest, config)
        image, metadata = formal.paths_for(split, sample_id)
        record = read_json(metadata)
        check_bounds(record, split, config)
        if record["seed"] in seen_seeds:
            raise ValueError("Duplicate sample seed across formal splits")
        seen_seeds.add(record["seed"])
        rgb = load_stored_rgb(image)
        if rgb.shape != (512, 512, 3):
            raise ValueError(f"Unexpected decoded image shape: {image}")
        values = parameter_values(record)
        rows.append({"sample_id": sample_id, "seed": record["seed"],
                     "mean_rgb": float(rgb.mean(dtype=np.float64)),
                     "saturated_fraction": float(np.count_nonzero(rgb > .98) / rgb.size),
                     **{key: value[0] for key, value in values.items() if key.startswith("camera_") or key in
                        ("focal_length_mm", "ambient_strength", "roughness", "light_count", "total_light_energy_watts")}})
        for key, items in values.items():
            distributions.setdefault(key, []).extend(items)
        if sample_id in random_ids:
            previews[sample_id] = rgb.reshape(128, 4, 128, 4, 3).mean(axis=(1, 3))
        image_bytes += image.stat().st_size
        metadata_bytes += metadata.stat().st_size
        if (sample_id + 1) % 500 == 0 or sample_id + 1 == total:
            print(f"Dataset analysis: {split} {sample_id+1}/{total}", flush=True)
    summary = describe_images(rows)
    summary.update({"split": split, "decoded_image_count": total, "metadata_bounds_checks_pass": True,
                    "image_bytes": image_bytes, "metadata_bytes": metadata_bytes,
                    "light_count_histogram": {str(n): sum(row["light_count"] == n for row in rows) for n in range(1,5)},
                    "camera_attempts_histogram": {str(n): sum(row["camera_attempts"] == n for row in rows)
                                                  for n in sorted({row["camera_attempts"] for row in rows})},
                    "random_contact_sheet_ids": random_ids,
                    "image_stats_by_light_count": {str(n): describe_images([row for row in rows if row["light_count"] == n])
                                                  for n in range(1,5) if any(row["light_count"] == n for row in rows)}})
    limits = parameter_limits(config)
    max_attempts = int(max(distributions["camera_attempts"]))
    limits["camera_attempts"] = [.5, max_attempts+.5]
    parameter_stats = {key: scalar_summary(values, limits[key], bins=4 if key == "light_count" else
                                           max_attempts if key == "camera_attempts" else 20)
                       for key, values in distributions.items()}
    groups = {
        "darkest": sorted(rows, key=lambda row: (row["mean_rgb"], row["sample_id"]))[:4],
        "brightest": sorted(rows, key=lambda row: (-row["mean_rgb"], row["sample_id"]))[:4],
        "most_saturated": sorted(rows, key=lambda row: (-row["saturated_fraction"], row["sample_id"]))[:4],
    }
    extreme_ids = [row["sample_id"] for group in groups.values() for row in group]
    for sample_id in set(extreme_ids) - previews.keys():
        image, _ = formal.paths_for(split, sample_id)
        previews[sample_id] = load_stored_rgb(image).reshape(128, 4, 128, 4, 3).mean(axis=(1,3))
    summary["extremes_sheet_rows"] = {key: [row["sample_id"] for row in group] for key, group in groups.items()}
    save_contact_sheet(output/"contact_sheet.png", random_ids, previews, 5)
    save_contact_sheet(output/"extremes_sheet.png", extreme_ids, previews, 4)
    write_json(output/"summary.json", summary)
    write_json(output/"per_image_stats.json", rows)
    write_json(output/"parameter_distributions.json", parameter_stats)
    return summary, parameter_stats


def main():
    source = (FORMAL/"source").resolve()
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location("frozen_stats_formal", source/"dataset_jobs.py")
    formal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(formal)
    manifest = formal.load_manifest()
    config = read_json(FORMAL/"scene_config.json")
    analysis_request = read_json(OUT/"request.json")
    if formal.digest(FORMAL/"manifest.json") != analysis_request["formal_manifest_sha256"]:
        raise ValueError("Formal manifest changed after analysis preparation")
    for name, checksum in analysis_request["source_sha256"].items():
        if formal.digest(OUT/"source"/name) != checksum:
            raise ValueError(f"Frozen analysis code changed: {name}")
    summaries, parameter_stats, seeds = {}, {}, set()
    for split, total in formal.SPLITS.items():
        expected = {f"{i:08d}" for i in range(total)}
        for folder, suffix in (("images", "png"), ("metadata", "json")):
            if {p.stem for p in (formal.DATA/split/folder).glob(f"*.{suffix}")} != expected:
                raise ValueError(f"Unexpected {split}/{folder} sample IDs")
        summaries[split], parameter_stats[split] = analyze_split(
            split, total, formal, manifest, config, OUT/split, seeds)
    report = {"image_count": sum(value["image_count"] for value in summaries.values()),
              "all_12500_pngs_decoded": len(seeds) == 12500,
              "distinct_sample_seed_count": len(seeds), "split_counts": manifest["splits"],
              "config_sha256": manifest["config_sha256"], "mesh_sha256": manifest["mesh_sha256"],
              "measurement": "All original 512x512 16-bit stored PNG RGB values /65535; no linearization or alpha",
              "distribution_histograms": "20 equal-width bins except categorical light counts and integer camera attempts",
              "ood_changed_parameter": "camera elevation only: 60-70 degrees vs 12-50 in distribution; same scene/config otherwise",
              "light_energy_rule": "Uniform(45,180) / sqrt(light_count); unconditional possible range 22.5-180 W",
              "total_image_bytes": sum(value["image_bytes"] for value in summaries.values()),
              "total_metadata_bytes": sum(value["metadata_bytes"] for value in summaries.values()),
              "splits": summaries}
    write_json(OUT/"dataset_summary.json", report)
    write_json(OUT/"reproduction_result.json", read_json("outputs/repro_check/result.json"))
    write_json(OUT/"reproduction_selection.json", read_json("outputs/repro_check/selection.json"))
    write_json(OUT/"formal_verification.json", read_json(FORMAL/"verification_summary.json"))
    (OUT/"scene_config.json").write_bytes((FORMAL/"scene_config.json").read_bytes())
    lines = ["# Formal dataset summary", "", "All 12,500 original PNG/JSON pairs were decoded and checked.", "",
             "| Split | Images | Median RGB mean | P05 | P95 | Saturated images | Camera elevation range |", "|---|---|---|---|---|---|---|"]
    for split, value in summaries.items():
        elev = parameter_stats[split]["camera_elevation_degrees"]
        lines.append(f"| {split} | {value['image_count']} | {value['median_image_mean']:.6f} | {value['p05_image_mean']:.6f} | "
                     f"{value['p95_image_mean']:.6f} | {value['images_with_more_than_1pct_saturated_values']} | {elev['min']:.3f}-{elev['max']:.3f} deg |")
    lines += ["", "These describe the generated data; they do not retune the calibrated configuration.",
              "Histogram counts and bin edges are in each split's parameter_distributions.json.",
              "Preview labels are sample IDs; extreme-sheet rows are darkest, brightest, most saturated.",
              "The OOD split changes only the camera elevation range. Light energy is divided by sqrt(light count).", ""]
    reproduction = read_json("outputs/repro_check/result.json")
    lines += ["## Reproducibility", "", "| Train ID | PSNR (dB) | Above 40 dB |", "|---|---|---|"]
    for row in reproduction["samples"]:
        lines.append(f"| {row['sample_id']} | {row['psnr_display']} | {row['above_40_db']} |")
    lines += ["", f"Original files unchanged: {reproduction['original_images_and_json_unchanged']}.", ""]
    (OUT/"dataset_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    print("Dataset statistics completed: 12500 image/JSON pairs decoded and summarized", flush=True)


if __name__ == "__main__":
    main()
