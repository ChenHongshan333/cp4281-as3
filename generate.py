"""Blender/Cycles dataset generator. Run with blender -b --python generate.py -- ..."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sampler import sample_record  # noqa: E402


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("scene_config.json"))
    parser.add_argument("--mesh", type=Path, help="Path to the Stanford dragon .ply mesh")
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=["pilot", "train", "validation", "test", "ood"], default="pilot")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--resolution", type=int, help="Override image width/height for a smoke test")
    parser.add_argument("--samples", type=int, help="Override Cycles samples for a smoke test")
    parser.add_argument("--no-denoise", action="store_true", help="Disable denoising for a smoke test")
    parser.add_argument("--device", choices=["OPTIX", "CUDA", "CPU", "AUTO"], default="AUTO")
    parser.add_argument("--rerender-json", type=Path, help="Render this record instead of sampling")
    parser.add_argument("--output-file", type=Path, help="Required with --rerender-json; leave original image intact")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing generated image/JSON")
    parser.add_argument("--dry-run", action="store_true", help="Print one deterministic sample without rendering")
    args = parser.parse_args(argv)
    if args.start < 0 or args.count < 1:
        parser.error("--start must be >= 0 and --count must be >= 1")
    if args.resolution is not None and args.resolution < 1:
        parser.error("--resolution must be positive")
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be positive")
    if args.rerender_json and not args.output_file:
        parser.error("--output-file is required with --rerender-json")
    if args.output_file and not args.rerender_json:
        parser.error("--output-file requires --rerender-json")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_config(config: dict) -> None:
    if config.get("version") != 1:
        raise ValueError("Expected scene config version 1")
    s = config["sampling"]
    for key in (
        "camera_radius", "focal_length_mm", "ambient_strength", "roughness",
        "light_radius", "light_energy_watts", "light_size",
    ):
        low, high = s[key]
        if not (math.isfinite(low) and math.isfinite(high) and 0 < low < high):
            raise ValueError(f"Invalid positive sampling range: {key}")
    if s["light_count"] != [1, 4]:
        raise ValueError("This assignment requires 1–4 light slots")
    if s["camera_elevation_degrees"][1] >= s["ood_camera_elevation_degrees"][0]:
        raise ValueError("OOD elevation must be above the training range")


def configure_device(scene, requested: str) -> str:
    if requested == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    choices = [requested] if requested != "AUTO" else ["OPTIX", "CUDA"]
    for backend in choices:
        try:
            preferences.compute_device_type = backend
            preferences.get_devices()
            matching = [d for d in preferences.devices if d.type == backend]
            if not matching:
                continue
            for device in preferences.devices:
                device.use = device.type == backend
            scene.cycles.device = "GPU"
            print(f"Using Cycles {backend}: {', '.join(d.name for d in matching)}")
            return backend
        except (TypeError, RuntimeError) as exc:
            print(f"Cycles {backend} unavailable: {exc}")
    raise RuntimeError("No compatible GPU found. Use --device CPU explicitly for a small smoke test.")


def setup_render(scene, settings: dict) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(settings["samples"])
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = float(settings["noise_threshold"])
    scene.cycles.use_denoising = bool(settings["denoise"])
    bpy.context.view_layer.cycles.use_denoising = bool(settings["denoise"])
    scene.render.resolution_x = int(settings["resolution"])
    scene.render.resolution_y = int(settings["resolution"])
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = settings["file_format"]
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = settings["color_depth"]
    scene.view_settings.view_transform = settings["view_transform"]
    scene.view_settings.look = settings["look"]
    scene.view_settings.exposure = float(settings["exposure"])
    scene.view_settings.gamma = 1.0
    scene.render.use_motion_blur = False


def principled_material(name: str, color: list[float], roughness: float):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = roughness
    return material


def setup_scene(config: dict, mesh_path: Path):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    fixed = config["fixed_scene"]
    scene.render.engine = "CYCLES"

    bpy.ops.wm.ply_import(filepath=str(mesh_path))
    dragon = bpy.context.view_layer.objects.active
    if dragon is None or dragon.type != "MESH":
        raise RuntimeError("PLY import did not produce a mesh")
    dragon.name = "Stanford Dragon"
    rotation = Euler(tuple(math.radians(x) for x in config["asset"]["mesh_rotation_degrees_xyz"]), "XYZ").to_matrix()
    coordinates = [rotation @ vertex.co for vertex in dragon.data.vertices]
    low = Vector(tuple(min(v[axis] for v in coordinates) for axis in range(3)))
    high = Vector(tuple(max(v[axis] for v in coordinates) for axis in range(3)))
    center = (low + high) / 2.0
    scale = 2.0 / max(high - low)
    for vertex, point in zip(dragon.data.vertices, coordinates):
        vertex.co = (point - center) * scale
    dragon.data.update()
    if config["asset"]["smooth_shading"]:
        for polygon in dragon.data.polygons:
            polygon.use_smooth = True
    dragon_material = principled_material("Dragon", fixed["dragon_base_color_linear_rgb"], 0.5)
    dragon.data.materials.clear()
    dragon.data.materials.append(dragon_material)

    # Mesh edits can leave Object.bound_box cached at the source PLY scale.
    # Place the floor using actual normalized vertices, after updating the scene.
    bpy.context.view_layer.update()
    floor_z = min((dragon.matrix_world @ vertex.co).z for vertex in dragon.data.vertices)
    bpy.ops.mesh.primitive_plane_add(size=float(fixed["floor_size"]), location=(0, 0, floor_z))
    floor = bpy.context.object
    floor.name = "Floor"
    floor.data.materials.append(principled_material("Floor", fixed["floor_base_color_linear_rgb"], fixed["floor_roughness"]))

    world = bpy.data.worlds.new("Uniform World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    scene.world = world

    camera_data = bpy.data.cameras.new("Camera")
    camera = bpy.data.objects.new("Camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera_data.type = "PERSP"
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.sensor_width = fixed["sensor_width_mm"]
    camera_data.dof.use_dof = False
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    return scene, dragon, camera, dragon_material


def set_pose(obj, position: list[float], quat_xyzw: list[float]) -> None:
    obj.location = position
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Quaternion((quat_xyzw[3], *quat_xyzw[:3]))


def camera_fits(scene, dragon, camera, camera_record: dict, sampling: dict) -> bool:
    set_pose(camera, camera_record["position"], camera_record["orientation_quaternion_xyzw"])
    camera.data.lens = camera_record["focal_length_mm"]
    bpy.context.view_layer.update()
    projected = [world_to_camera_view(scene, camera, dragon.matrix_world @ Vector(corner)) for corner in dragon.bound_box]
    if any(point.z <= 0 for point in projected):
        return False
    xs = [point.x for point in projected]
    ys = [point.y for point in projected]
    margin = sampling["camera_frame_margin"]
    return (
        min(xs) >= margin and max(xs) <= 1 - margin
        and min(ys) >= margin and max(ys) <= 1 - margin
        and max(max(xs) - min(xs), max(ys) - min(ys)) >= sampling["camera_min_bbox_fraction"]
    )


def apply_record(scene, camera, dragon_material, record: dict) -> None:
    set_pose(camera, record["camera"]["position"], record["camera"]["orientation_quaternion_xyzw"])
    camera.data.lens = record["camera"]["focal_length_mm"]
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = record["world"]["ambient_strength"]
    dragon_material.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = record["material"]["roughness"]
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)
    for index, item in enumerate(record["lights"]):
        light_data = bpy.data.lights.new(f"Area {index}", "AREA")
        light_data.shape = "SQUARE"
        light_data.energy = item["energy_watts"]
        light_data.color = item["color_linear_rgb"]
        light_data.size = item["square_size"]
        light = bpy.data.objects.new(f"Area {index}", light_data)
        scene.collection.objects.link(light)
        set_pose(light, item["position"], item["orientation_quaternion_xyzw"])


def render_png(scene, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(path.resolve())
    bpy.ops.render.render(write_still=True)


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.rerender_json:
        record = json.loads(args.rerender_json.read_text(encoding="utf-8"))
        config = record["scene_config"]
        settings = record["render_settings"]
        mesh_path = args.mesh or Path(record["mesh_path"])
        original_image = Path(record["image"])
        if not original_image.is_absolute():
            original_image = args.rerender_json.resolve().parents[2] / original_image
        if args.output_file.resolve() == original_image.resolve():
            raise ValueError("Re-render output must differ from the original image")
    else:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        settings = copy.deepcopy(config["render"])
        if args.resolution is not None:
            settings["resolution"] = args.resolution
        if args.samples is not None:
            settings["samples"] = args.samples
        if args.no_denoise:
            settings["denoise"] = False
        mesh_path = args.mesh
    validate_config(config)
    if args.dry_run:
        record = sample_record(config, args.split, args.start)
        print(json.dumps(record, indent=2))
        return
    if mesh_path is None:
        raise ValueError("Pass --mesh /path/to/dragon_vrip.ply")
    mesh_path = mesh_path.resolve()
    if not mesh_path.is_file():
        raise FileNotFoundError(mesh_path)
    mesh_hash = sha256_file(mesh_path)
    if args.rerender_json and mesh_hash != record["mesh_sha256"]:
        raise ValueError("Mesh SHA-256 differs from the mesh used for the original render")
    scene, dragon, camera, dragon_material = setup_scene(config, mesh_path)
    setup_render(scene, settings)
    backend = configure_device(scene, args.device)
    bpy.context.view_layer.update()
    corners = [dragon.matrix_world @ Vector(corner) for corner in dragon.bound_box]
    geometry = {
        "dragon_bounds_min": [min(point[axis] for point in corners) for axis in range(3)],
        "dragon_bounds_max": [max(point[axis] for point in corners) for axis in range(3)],
        "floor_z": bpy.data.objects["Floor"].location.z,
        "vertex_count": len(dragon.data.vertices),
        "face_count": len(dragon.data.polygons),
    }
    print(f"Mesh: {mesh_path}; vertices: {len(dragon.data.vertices)}; device: {backend}")
    print(f"Scene geometry: dragon bottom={geometry['dragon_bounds_min'][2]:.6f}; floor z={geometry['floor_z']:.6f}")
    if args.rerender_json:
        apply_record(scene, camera, dragon_material, record)
        render_png(scene, args.output_file)
        return

    for sample_id in range(args.start, args.start + args.count):
        image_path = args.output_root / args.split / "images" / f"{sample_id:08d}.png"
        json_path = args.output_root / args.split / "metadata" / f"{sample_id:08d}.json"
        if image_path.exists() or json_path.exists():
            if image_path.exists() and json_path.exists() and not args.overwrite:
                print(f"Skipping complete sample {args.split}/{sample_id}")
                continue
            if not args.overwrite:
                raise FileExistsError(f"Partial or existing sample: {image_path}, {json_path}; use --overwrite to replace")
        record = sample_record(
            config, args.split, sample_id,
            lambda candidate: camera_fits(scene, dragon, camera, candidate, config["sampling"]),
        )
        record.update({
            "image": f"{args.split}/images/{sample_id:08d}.png",
            "mesh_path": str(mesh_path),
            "mesh_sha256": mesh_hash,
            "blender_version": bpy.app.version_string,
            "scene_config": config,
            "render_settings": settings,
            "render_device": backend,
            "scene_geometry": geometry,
        })
        apply_record(scene, camera, dragon_material, record)
        render_png(scene, image_path)
        write_json(json_path, record)
        print(f"Completed {args.split}/{sample_id}; camera attempts: {record['camera_attempts']}")


if __name__ == "__main__":
    main()
