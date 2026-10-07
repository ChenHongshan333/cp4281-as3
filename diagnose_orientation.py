"""Render fixed diagnostic views of three mesh orientations using Blender."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from generate import (
    apply_record, camera_fits, configure_device, render_png, setup_render,
    setup_scene, sha256_file, validate_config, write_json,
)
from sampler import look_at_quaternion_xyzw

ORIENTATIONS = (
    ("current", None),
    ("x_plus_90", [90.0, 0.0, 0.0]),
    ("x_minus_90", [-90.0, 0.0, 0.0]),
)
VIEWS = (
    ("from_minus_y", [0.0, -5.2, 1.8]),
    ("from_plus_x", [5.2, 0.0, 1.8]),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "scene_config.json")
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/orientation"))
    parser.add_argument("--device", choices=["CUDA", "OPTIX", "CPU"], default="CUDA")
    parser.add_argument("--check-only", action="store_true", help="Validate geometry and views without rendering")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    validate_config(config)
    mesh_path = args.mesh.resolve()
    mesh_hash = sha256_file(mesh_path)
    if not args.check_only:
        for label, _ in ORIENTATIONS:
            for view, _ in VIEWS:
                stem = f"{label}_{view}"
                for folder, suffix in (("images", ".png"), ("metadata", ".json")):
                    path = args.output_root / folder / (stem + suffix)
                    if path.exists():
                        raise FileExistsError(f"Diagnostic already exists: {path}; use a new output directory")

    lights = []
    for position, energy, size in (([3.0, -4.0, 5.0], 200.0, 2.0), ([-3.0, 2.0, 4.0], 100.0, 2.0)):
        lights.append({
            "position": position,
            "orientation_quaternion_xyzw": look_at_quaternion_xyzw(position),
            "energy_watts": energy,
            "square_size": size,
            "color_linear_rgb": [1.0, 1.0, 1.0],
        })
    count = 0
    for label, rotation in ORIENTATIONS:
        candidate = copy.deepcopy(config)
        if rotation is not None:
            candidate["asset"]["mesh_rotation_degrees_xyz"] = rotation
        scene, dragon, camera, material = setup_scene(candidate, mesh_path)
        settings = copy.deepcopy(candidate["render"])
        settings.update(resolution=256, samples=32, denoise=True)
        setup_render(scene, settings)
        backend = "CHECK_ONLY" if args.check_only else configure_device(scene, args.device)
        scene.cycles.seed = 0
        bpy.context.view_layer.update()
        points = [dragon.matrix_world @ vertex.co for vertex in dragon.data.vertices]
        low = [min(point[axis] for point in points) for axis in range(3)]
        high = [max(point[axis] for point in points) for axis in range(3)]
        floor_z = bpy.data.objects["Floor"].location.z
        if not math.isclose(floor_z, low[2], abs_tol=1e-6):
            raise RuntimeError(f"Floor mismatch for {label}")
        if any(abs(value) > 1.000001 for value in low + high):
            raise RuntimeError(f"Normalization failed for {label}")
        geometry = {
            "dragon_bounds_min": low, "dragon_bounds_max": high, "floor_z": floor_z,
            "vertex_count": len(dragon.data.vertices), "face_count": len(dragon.data.polygons),
        }
        print(f"Orientation {label}: rotation={candidate['asset']['mesh_rotation_degrees_xyz']}; "
              f"dragon bottom={low[2]:.6f}; floor z={floor_z:.6f}", flush=True)
        for view, position in VIEWS:
            stem = f"{label}_{view}"
            camera_record = {
                "position": position,
                "orientation_quaternion_xyzw": look_at_quaternion_xyzw(position),
                "focal_length_mm": 45.0,
            }
            if not camera_fits(scene, dragon, camera, camera_record, candidate["sampling"]):
                raise RuntimeError(f"Fixed diagnostic camera does not frame the mesh: {stem}")
            record = {
                "sample_id": count, "split": "orientation_diagnostic", "seed": 0,
                "diagnostic_only": True, "orientation_label": label, "view_label": view,
                "camera": camera_record, "world": {"ambient_strength": 0.2},
                "material": {"roughness": 0.5}, "lights": lights,
                "image": f"images/{stem}.png", "mesh_path": str(mesh_path),
                "mesh_sha256": mesh_hash, "blender_version": bpy.app.version_string,
                "scene_config": candidate, "render_settings": settings,
                "render_device": backend, "scene_geometry": geometry,
            }
            if not args.check_only:
                apply_record(scene, camera, material, record)
                render_png(scene, args.output_root / record["image"])
                write_json(args.output_root / "metadata" / f"{stem}.json", record)
            count += 1
            print(f"{'Checked' if args.check_only else 'Completed'} diagnostic {stem}", flush=True)
    print(f"Orientation diagnostics {'checked' if args.check_only else 'completed'}: {count}/6", flush=True)


if __name__ == "__main__":
    main()
