"""Blender worker: preflight all E4 cameras, then render/resume ground-truth PNGs."""

from datetime import datetime, timezone
import importlib.util
import math
import os
from pathlib import Path
import platform
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import bpy
    from cache_data import digest, read_json, write_json
    from cluster.benchmark_cycles_worker import native_cuda_device
    from evaluation.orbit import FRAME_COUNT, ORBIT_DIRECTORY, check_png, committed_frame, orbit_spec

    directory = ROOT / ORBIT_DIRECTORY
    contract_path = directory / "contract.json"
    contract = read_json(contract_path)
    contract_sha = digest(contract_path)
    if not os.environ.get("SLURM_JOB_ID") or bpy.app.version_string != "5.0.1" or contract["orbit_spec"] != orbit_spec():
        raise RuntimeError("Use the frozen Blender and E4 contract through Slurm")
    for name, expected in contract["protected_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError("Protected E4 input changed: " + name)
    native = native_cuda_device()
    source = ROOT / "outputs/final_render/source/generate.py"
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location("frozen_e4_generator", source)
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    config = contract["scene_config"]
    renderer.validate_config(config)
    scene, dragon, camera, material = renderer.setup_scene(config, ROOT / contract["mesh_path"])
    renderer.setup_render(scene, config["render"])
    scene.render.threads_mode, scene.render.threads = "FIXED", 2
    backend = renderer.configure_device(scene, "CUDA")
    devices = [{"name": d.name, "type": d.type, "id": d.id, "use": bool(d.use)}
               for d in bpy.context.preferences.addons["cycles"].preferences.devices]
    enabled = [d for d in devices if d["use"]]
    if backend != "CUDA" or len(enabled) != 1 or enabled[0]["type"] != "CUDA":
        raise ValueError("Expected one CUDA render device, no CPU fallback")
    base = read_json(ROOT / contract["base_metadata_path"])
    geometry = base["scene_geometry"]
    if (len(dragon.data.vertices) != 437645 or len(dragon.data.polygons) != 871414
            or not math.isclose(bpy.data.objects["Floor"].location.z, geometry["floor_z"], abs_tol=1e-6)):
        raise ValueError("Orbit mesh/floor differs")
    settings = {"resolution": scene.render.resolution_x, "resolution_y": scene.render.resolution_y,
                "percentage": scene.render.resolution_percentage, "file_format": scene.render.image_settings.file_format,
                "color_mode": scene.render.image_settings.color_mode, "color_depth": scene.render.image_settings.color_depth,
                "samples": scene.cycles.samples, "adaptive": bool(scene.cycles.use_adaptive_sampling),
                "noise_threshold": scene.cycles.adaptive_threshold, "denoise": bool(scene.cycles.use_denoising),
                "view_layer_denoise": bool(bpy.context.view_layer.cycles.use_denoising),
                "denoiser": scene.cycles.denoiser, "denoising_use_gpu": getattr(scene.cycles, "denoising_use_gpu", None),
                "cycles_seed": scene.cycles.seed, "animated_seed": scene.cycles.use_animated_seed,
                "persistent_data": bool(scene.render.use_persistent_data),
                "view_transform": scene.view_settings.view_transform, "look": scene.view_settings.look,
                "exposure": scene.view_settings.exposure, "gamma": scene.view_settings.gamma,
                "cpu_threads": scene.render.threads}
    if (settings["resolution"] != 512 or settings["resolution_y"] != 512 or settings["percentage"] != 100
            or settings["file_format"] != "PNG" or settings["color_mode"] != "RGB" or settings["color_depth"] != "16"
            or settings["samples"] != 128 or not settings["adaptive"]
            or not math.isclose(settings["noise_threshold"], .01, abs_tol=1e-8)
            or not settings["denoise"] or not settings["view_layer_denoise"] or settings["persistent_data"]
            or settings["view_transform"] != config["render"]["view_transform"]
            or settings["look"] != config["render"]["look"] or settings["exposure"] != 0 or settings["gamma"] != 1):
        raise ValueError("Actual render/color settings differ from frozen dataset")
    frames = []
    for index in range(FRAME_COUNT):
        path = directory / "metadata" / f"{index:08d}.json"
        if digest(path) != contract["frame_metadata_sha256"][index]:
            raise ValueError("Orbit frame JSON differs from contract")
        frames.append(read_json(path))
    framing = []
    for index, record in enumerate(frames):
        fits_training_margin = renderer.camera_fits(scene, dragon, camera, record["camera"], config["sampling"])
        projected = [renderer.world_to_camera_view(scene, camera, dragon.matrix_world @ renderer.Vector(corner))
                     for corner in dragon.bound_box]
        item = {"frame_index": index, "min_x": min(p.x for p in projected), "max_x": max(p.x for p in projected),
                "min_y": min(p.y for p in projected), "max_y": max(p.y for p in projected),
                "min_depth": min(p.z for p in projected), "fits_training_margin": fits_training_margin}
        item["fully_visible"] = (item["min_depth"] > 0 and item["min_x"] >= 0 and item["max_x"] <= 1
                                 and item["min_y"] >= 0 and item["max_y"] <= 1)
        framing.append(item)
    run = {"status": "PREFLIGHT", "job_id": os.environ["SLURM_JOB_ID"], "host": platform.node(),
           "contract_sha256": contract_sha, "native_cuda": native, "render_backend": backend,
           "blender_version": bpy.app.version_string, "cycles_devices": devices, "scene_settings": settings,
           "framing": framing, "all_frames_fully_visible": all(f["fully_visible"] for f in framing),
           "frames_fitting_training_margin": sum(f["fits_training_margin"] for f in framing),
           "rendered_this_job": 0, "reused_frames": 0, "completed_frames": 0}
    destination = directory / ("render_" + os.environ["SLURM_JOB_ID"] + ".json")
    write_json(destination, run)
    if not run["all_frames_fully_visible"]:
        raise ValueError("Fixed midpoint orbit clips bounding boxes; stopped before rendering, camera unchanged")
    for index, record in enumerate(frames):
        expected = contract["frame_metadata_sha256"][index]
        if committed_frame(directory, index, contract_sha, expected) is not None:
            run["reused_frames"] += 1
        else:
            final = directory / "images" / f"{index:08d}.png"
            # An image without a commit is never accepted as a completed frame.
            if final.exists():
                partial = directory / "partial"
                partial.mkdir(exist_ok=True)
                final.rename(partial / (final.stem + "." + uuid.uuid4().hex + ".png"))
            temporary = directory / "partial" / (f"{index:08d}." + uuid.uuid4().hex + ".png")
            renderer.apply_record(scene, camera, material, record)
            bpy.context.view_layer.update()
            started = time.perf_counter()
            renderer.render_png(scene, temporary)
            elapsed = time.perf_counter()-started
            check_png(temporary)
            temporary.rename(final)
            write_json(directory / "completed" / f"{index:08d}.json",
                       {"frame_index": index, "contract_sha256": contract_sha, "metadata_sha256": expected,
                        "image_sha256": digest(final), "job_id": os.environ["SLURM_JOB_ID"],
                        "render_and_png_write_seconds": elapsed})
            run["rendered_this_job"] += 1
        run["completed_frames"] += 1
        write_json(destination, run)
        print(f"E4 ground truth {index+1}/96; new={run['rendered_this_job']} reused={run['reused_frames']}", flush=True)
    for name, expected in contract["protected_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError("Protected E4 input changed: " + name)
    run.update(status="PASS", protected_inputs_unchanged=True, completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(destination, run)


if __name__ == "__main__":
    main()
