"""Blender-only E7.2 measurement worker; all statistical analysis runs outside bpy."""

import argparse
import ctypes
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def native_cuda_device():
    driver = ctypes.CDLL("libcuda.so.1")

    class DeviceUUID(ctypes.Structure):
        _fields_ = [("data", ctypes.c_ubyte*16)]

    def call(name, types, *args):
        function = getattr(driver, name)
        function.argtypes, function.restype = types, ctypes.c_int
        status = function(*args)
        if status != 0:
            raise RuntimeError(f"CUDA driver {name} failed with code {status}")

    call("cuInit", [ctypes.c_uint], 0)
    count, device, version = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    call("cuDeviceGetCount", [ctypes.POINTER(ctypes.c_int)], ctypes.byref(count))
    if count.value != 1:
        raise RuntimeError("Expected one CUDA-visible GPU/MIG device")
    call("cuDeviceGet", [ctypes.POINTER(ctypes.c_int), ctypes.c_int], ctypes.byref(device), 0)
    call("cuDriverGetVersion", [ctypes.POINTER(ctypes.c_int)], ctypes.byref(version))
    memory, identity = ctypes.c_size_t(), DeviceUUID()
    name = ctypes.create_string_buffer(256)
    call("cuDeviceTotalMem_v2", [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int], ctypes.byref(memory), device.value)
    call("cuDeviceGetUuid_v2", [ctypes.POINTER(DeviceUUID), ctypes.c_int], ctypes.byref(identity), device.value)
    call("cuDeviceGetName", [ctypes.c_void_p, ctypes.c_int, ctypes.c_int], name, len(name), device.value)
    return {"device_count": count.value, "name": name.value.decode(), "driver_api_version": version.value,
            "total_memory_bytes": memory.value, "uuid": str(uuid.UUID(bytes=bytes(identity.data)))}


def run(request, raw, raw_path):
    import bpy
    from cache_data import digest, read_json, write_json
    from evaluation.cycles_speed import RESOLUTIONS, THREADS, check_native_cuda, cycles_spec, schedules

    if bpy.app.version_string != "5.0.1" or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Use frozen Blender 5.0.1 through Slurm")
    if platform.node() != request["network_reference"]["host"] or request["cycles_spec"] != cycles_spec():
        raise ValueError("Worker host/protocol differs")
    for name, checksum in request["protected_sha256"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError("Protected worker input differs: " + name)
    native = native_cuda_device()
    check_native_cuda(native, request["network_reference"])
    raw["native_cuda"] = native
    # Load the frozen source read-only; never edit or invoke its image-writing CLI.
    source = ROOT / "outputs/final_render/source/generate.py"
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location("frozen_cycles_speed_generator", source)
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    config = request["scene_config"]
    renderer.validate_config(config)
    setup_start = time.perf_counter()
    scene, dragon, camera, material = renderer.setup_scene(config, ROOT / request["mesh_path"])
    scene.render.threads_mode, scene.render.threads = "FIXED", THREADS
    if scene.render.use_persistent_data:
        raise ValueError("Expected factory-default persistent data disabled, as in formal generation")
    if len(dragon.data.vertices) != 437645 or len(dragon.data.polygons) != 871414:
        raise ValueError("Dragon mesh geometry differs")
    if not math.isclose(bpy.data.objects["Floor"].location.z,
                        request["selection"][0]["record"]["scene_geometry"]["floor_z"], abs_tol=1e-6):
        raise ValueError("Floor geometry differs from original JSON")
    backend = renderer.configure_device(scene, "CUDA")
    devices = [{"name": d.name, "type": d.type, "id": d.id, "use": bool(d.use)}
               for d in bpy.context.preferences.addons["cycles"].preferences.devices]
    enabled = [d for d in devices if d["use"]]
    if backend != "CUDA" or len(enabled) != 1 or enabled[0]["type"] != "CUDA":
        raise ValueError("Expected exactly one selected Cycles CUDA device, without CPU fallback")
    raw.update(blender_version=bpy.app.version_string, blender_build_hash=bpy.app.build_hash.decode(),
               render_backend=backend, cycles_devices=devices, setup_seconds=time.perf_counter()-setup_start,
               persistent_data=False, cpu_threads=THREADS, scene_settings={}, render_calls=0)
    by_id = {item["sample_id"]: item["record"] for item in request["selection"]}
    ordered_ids = sorted(by_id)
    warmup_ids = [next(i for i in ordered_ids if len(by_id[i]["lights"]) == n) for n in range(1, 5)]
    completed = []

    def render_one(resolution, repeat, sample_id, warmup):
        record = by_id[sample_id]
        begin = time.perf_counter()
        renderer.apply_record(scene, camera, material, record)
        bpy.context.view_layer.update()
        preparation = time.perf_counter()-begin
        before = len(completed)
        begin = time.perf_counter()
        status = bpy.ops.render.render('EXEC_DEFAULT', animation=False, write_still=False, use_viewport=False)
        seconds = time.perf_counter()-begin
        if "FINISHED" not in status or len(completed) != before+1:
            raise RuntimeError("Blocking render did not emit exactly one render-complete event")
        raw["render_calls"] += 1
        item = {"resolution": resolution, "repeat": repeat, "sample_id": sample_id,
                "light_count": len(record["lights"]), "render_seconds": seconds,
                "preparation_seconds": preparation}
        raw["warmup_records" if warmup else "records"].append(item)
        write_json(raw_path, raw)
        print("E7.2", "warmup" if warmup else "measured", resolution, repeat, sample_id,
              f"render_seconds={seconds:.6f}", flush=True)

    def complete(scene, *args):
        completed.append(True)

    bpy.app.handlers.render_complete.append(complete)
    try:
        for resolution in RESOLUTIONS:
            settings = dict(config["render"])
            settings["resolution"] = resolution
            renderer.setup_render(scene, settings)
            actual = {"resolution": scene.render.resolution_x, "resolution_y": scene.render.resolution_y,
                      "percentage": scene.render.resolution_percentage, "samples": scene.cycles.samples,
                      "adaptive": bool(scene.cycles.use_adaptive_sampling), "noise_threshold": scene.cycles.adaptive_threshold,
                      "denoise": bool(scene.cycles.use_denoising),
                      "view_layer_denoise": bool(bpy.context.view_layer.cycles.use_denoising),
                      "denoiser": scene.cycles.denoiser,
                      "denoising_use_gpu": getattr(scene.cycles, "denoising_use_gpu", None),
                      "cycles_seed": scene.cycles.seed, "animated_seed": getattr(scene.cycles, "use_animated_seed", None),
                      "persistent_data": bool(scene.render.use_persistent_data),
                      "cpu_threads": scene.render.threads, "cpu_threads_mode": scene.render.threads_mode}
            if (actual["resolution"] != resolution or actual["resolution_y"] != resolution or actual["percentage"] != 100
                    or actual["samples"] != 128 or not actual["adaptive"] or not actual["denoise"]
                    or not actual["view_layer_denoise"] or not math.isclose(actual["noise_threshold"], 0.01, abs_tol=1e-8)
                    or actual["persistent_data"] or actual["cpu_threads"] != THREADS):
                raise ValueError("Actual renderer settings differ from prescribed comparison")
            raw["scene_settings"][str(resolution)] = actual
            for sample_id in warmup_ids:
                render_one(resolution, -1, sample_id, True)
            for repeat, order in enumerate(schedules(ordered_ids)):
                for sample_id in order:
                    render_one(resolution, repeat, sample_id, False)
    finally:
        bpy.app.handlers.render_complete.remove(complete)
    if raw["render_calls"] != 104 or len(raw["warmup_records"]) != 8 or len(raw["records"]) != 96:
        raise ValueError("Unexpected Cycles render/warmup count")
    for name, checksum in request["protected_sha256"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError("Protected input changed in Blender worker: " + name)
    raw.update(status="PASS", protected_inputs_unchanged=True, images_written=False)


def main():
    from cache_data import digest, read_json, write_json
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    request = read_json(args.request)
    raw_path = args.request.parent / "raw.json"
    raw = {"status": "FAILED", "job_id": os.environ.get("SLURM_JOB_ID"), "host": platform.node(),
           "request_sha256": digest(args.request), "records": [], "warmup_records": [],
           "images_written": False, "statistical_analysis_performed": False}
    try:
        run(request, raw, raw_path)
    except Exception as error:
        raw["error"] = repr(error)
        traceback.print_exc()
        raise
    finally:
        raw["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(raw_path, raw)


if __name__ == "__main__":
    main()
