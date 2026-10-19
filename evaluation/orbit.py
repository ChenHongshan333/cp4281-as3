"""E4 ground-truth orbit: fixed camera geometry and render artifact validation."""

import copy
import math
from pathlib import Path
import struct
import zlib

from encoding import encode_values, validate_training_config
from sampler import look_at_quaternion_xyzw

FRAME_COUNT = 96
ORBIT_DIRECTORY = "outputs/orbit/e4_v1"


def orbit_spec():
    radius, elevation = 4.1, 31.0
    return {
        "version": "e4_orbit_v1", "scope": "E4.1 ground truth only",
        "base_scene": "lowest test sample_id with exactly two lights; preserve JSON light order, ambient and roughness",
        "frames": FRAME_COUNT, "azimuth_degrees": "frame_index * 3.75; 0..356.25; no repeated closing frame",
        "radius": radius, "elevation_degrees": elevation, "focal_length_mm": 45.0,
        "height": radius * math.sin(math.radians(elevation)),
        "horizontal_radius": radius * math.cos(math.radians(elevation)),
        "camera_choice": "midpoints of training radius, elevation and focal ranges; height derived from radius/elevation",
        "orientation": "local -Z towards origin, local +Y up, zero roll; canonical xyzw quaternion w>=0",
        "render": "frozen Blender 5.0.1 CUDA, 512x512 RGB16 PNG, 128 samples, adaptive threshold 0.01, denoising",
        "preprocessing": "outside Blender; frozen native uint16 loader and exact 4x4 area average, then one uint8 quantization",
        "cache": "images.npy uint8 NHWC (96,128,128,3); inputs.npy float32 (96,62); row i = frame i",
        "framing": "check all 96 bounding boxes before rendering; stop on clipping/behind-camera; record training-margin checks without changing camera",
        "resume": "reuse only committed hash-verified frames under the identical contract; preserve incomplete images separately",
        "predictions_started": False, "video_created": False, "E4_complete": False,
    }


def first_two_light(records):
    """Require the complete prefix, so the selected test scene really is the first."""
    for index, record in enumerate(records):
        if record["sample_id"] != index or record["split"] != "test":
            raise ValueError("Expected the test metadata prefix in sample_id order")
        if len(record["lights"]) == 2:
            return record
    raise ValueError("No two-light test scene in supplied prefix")


def make_frames(base, config):
    validate_training_config(config)
    s = config["sampling"]
    if (list(s["camera_elevation_degrees"]) != [12.0, 50.0]
            or base["split"] != "test" or len(base["lights"]) != 2):
        raise ValueError("Unexpected camera training range or orbit base scene")
    spec = orbit_spec()
    frames = []
    for index in range(FRAME_COUNT):
        angle = math.radians(index * 3.75)
        position = [spec["horizontal_radius"] * math.cos(angle),
                    spec["horizontal_radius"] * math.sin(angle), spec["height"]]
        record = copy.deepcopy(base)
        record.update(split="orbit", sample_id=index, source_test_sample_id=base["sample_id"],
                      orbit_frame_index=index, orbit_azimuth_degrees=index * 3.75,
                      camera_attempts=0, image=f"{ORBIT_DIRECTORY}/images/{index:08d}.png")
        record["camera"] = {"position": position,
                            "orientation_quaternion_xyzw": look_at_quaternion_xyzw(tuple(position)),
                            "focal_length_mm": spec["focal_length_mm"]}
        frames.append(record)
    validate_frames(frames, base)
    return frames


def validate_frames(frames, base):
    if len(frames) != FRAME_COUNT:
        raise ValueError("Expected exactly 96 orbit records")
    spec = orbit_spec()
    for index, record in enumerate(frames):
        if (record["sample_id"] != index or record["orbit_frame_index"] != index
                or record["split"] != "orbit" or record["source_test_sample_id"] != base["sample_id"]
                or record["orbit_azimuth_degrees"] != index * 3.75
                or record["image"] != f"{ORBIT_DIRECTORY}/images/{index:08d}.png"):
            raise ValueError("Orbit frame identity/order differs")
        for field in ("lights", "world", "material", "seed", "scene_config", "render_settings",
                      "mesh_sha256", "scene_geometry", "blender_version", "render_device"):
            if record[field] != base[field]:
                raise ValueError("Orbit changed frozen base field: " + field)
        camera = record["camera"]
        angle = math.radians(index * 3.75)
        expected = [spec["horizontal_radius"]*math.cos(angle),
                    spec["horizontal_radius"]*math.sin(angle), spec["height"]]
        if (not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in zip(camera["position"], expected))
                or len(camera["position"]) != 3 or camera["focal_length_mm"] != 45.0):
            raise ValueError("Orbit camera geometry differs")
        expected_q = look_at_quaternion_xyzw(tuple(expected))
        if not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
                   for a, b in zip(camera["orientation_quaternion_xyzw"], expected_q)):
            raise ValueError("Orbit camera orientation differs")
        values = encode_values(record)
        if (not all(-1-1e-6 <= x <= 1+1e-6 for x in values)
                or values[10] != 1 or values[23] != 1 or any(values[36:])):
            raise ValueError("Orbit input encoding/ranges/padding differ")


def check_png(path):
    """Check RGB16 dimensions, chunk CRCs and IEND; native decoding follows outside bpy."""
    with Path(path).open("rb") as stream:
        if stream.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError("Invalid PNG signature")
        index, idat = 0, False
        while True:
            header = stream.read(8)
            if len(header) != 8:
                raise ValueError("Incomplete PNG")
            size, kind = struct.unpack(">I4s", header)
            if size > 16*1024*1024:
                raise ValueError("Unexpected oversized PNG chunk")
            data, checksum = stream.read(size), stream.read(4)
            if (len(data) != size or len(checksum) != 4
                    or zlib.crc32(kind+data) & 0xffffffff != struct.unpack(">I", checksum)[0]):
                raise ValueError("PNG chunk CRC mismatch")
            if index == 0 and (kind != b"IHDR" or data != struct.pack(">IIBBBBB", 512, 512, 16, 2, 0, 0, 0)):
                raise ValueError("Expected non-interlaced 512x512 16-bit RGB PNG")
            idat |= kind == b"IDAT"
            if kind == b"IEND":
                if size or not idat or stream.read(1):
                    raise ValueError("Invalid PNG ending")
                return
            index += 1


def committed_frame(directory, index, contract_sha256, metadata_sha256):
    from cache_data import digest, read_json
    directory = Path(directory)
    marker = directory / "completed" / f"{index:08d}.json"
    if not marker.exists():
        return None
    value = read_json(marker)
    image = directory / "images" / f"{index:08d}.png"
    metadata = directory / "metadata" / f"{index:08d}.json"
    if (value["frame_index"] != index or value["contract_sha256"] != contract_sha256
            or value["metadata_sha256"] != metadata_sha256 or digest(metadata) != metadata_sha256
            or digest(image) != value["image_sha256"]):
        raise ValueError("Committed orbit frame changed; preserve it")
    check_png(image)
    return value
