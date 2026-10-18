"""Assignment 3 scene encoding, using fixed training constants for every split."""

from __future__ import annotations

import math


INPUT_DIM = 62
CAMERA_DIM = 10
MAX_LIGHTS = 4
LIGHT_DIM = 13
POSITION_SCALE = 4.8
FOCAL_RANGE = (36.0, 54.0)
AMBIENT_RANGE = (0.10, 0.35)
ROUGHNESS_RANGE = (0.20, 0.85)
# Actual power after Uniform(45,180)/sqrt(light_count), across counts 1..4.
ENERGY_RANGE = (22.5, 180.0)
SIZE_RANGE = (0.40, 1.20)


def encoding_spec() -> dict:
    """Return a fresh serializable specification; never infer ranges from data."""
    return {
        "version": "scene62_v1", "input_dim": INPUT_DIM,
        "camera_dim": CAMERA_DIM, "max_lights": MAX_LIGHTS, "light_dim": LIGHT_DIM,
        "position_scale": POSITION_SCALE,
        "focal_length_mm": list(FOCAL_RANGE), "ambient_strength": list(AMBIENT_RANGE),
        "roughness": list(ROUGHNESS_RANGE), "actual_energy_watts": list(ENERGY_RANGE),
        "square_size": list(SIZE_RANGE), "quaternion": "xyzw; negate only if w < 0",
        "color": "unchanged linear RGB", "light_order": "preserve JSON order",
        "empty_slots": "all zeros", "clip": False, "output_dtype": "float32",
        "scalar_mapping": "linear; no sampled scalar is log-uniform",
    }


def validate_training_config(config: dict) -> None:
    """Check the frozen sampling ranges without changing any encoder constant."""
    sampling = config["sampling"]
    expected = {
        "camera_radius": (3.4, 4.8), "light_radius": (2.0, 4.0),
        "light_count": (1, 4), "light_energy_watts": (45.0, 180.0),
        "focal_length_mm": FOCAL_RANGE, "ambient_strength": AMBIENT_RANGE,
        "roughness": ROUGHNESS_RANGE, "light_size": SIZE_RANGE,
    }
    for key, bounds in expected.items():
        if tuple(sampling[key]) != bounds:
            raise ValueError(f"Frozen training range differs from scene62_v1: {key}")


def _number(value, label: str) -> float:
    if isinstance(value, (str, bytes, bool)):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _vector(value, length: int, label: str) -> list[float]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must have {length} components")
    try:
        if len(value) != length:
            raise ValueError(f"{label} must have {length} components")
        return [_number(component, label) for component in value]
    except TypeError as error:
        raise ValueError(f"{label} must have {length} components") from error


def _quaternion(value, label: str) -> list[float]:
    quaternion = _vector(value, 4, label)
    norm = math.hypot(*quaternion)
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-5):
        raise ValueError(f"{label} must be a unit quaternion; no silent renormalization")
    return [-component for component in quaternion] if quaternion[3] < 0 else quaternion


def _scale(value, bounds: tuple[float, float], label: str) -> float:
    # No clipping: future OOD scalars may legitimately leave [0,1].
    return (_number(value, label) - bounds[0]) / (bounds[1] - bounds[0])


def encode_values(record: dict) -> tuple[float, ...]:
    """Compute the 62 values in Python precision, without modifying the JSON.

    Split labels, embedded configs and observed data extrema never affect scaling.
    Camera: xyz/D, xyzw, focal, ambient, roughness. Each active light: flag,
    xyz/D, xyzw, energy, RGB, size. Quaternion handling changes only its sign.
    """
    camera = record["camera"]
    lights = record["lights"]
    if not isinstance(lights, list) or not 1 <= len(lights) <= MAX_LIGHTS:
        raise ValueError("lights must be a list of 1..4 active lights")
    values = [0.0] * INPUT_DIM
    values[0:3] = [x / POSITION_SCALE for x in _vector(camera["position"], 3, "camera.position")]
    values[3:7] = _quaternion(camera["orientation_quaternion_xyzw"], "camera.quaternion")
    values[7] = _scale(camera["focal_length_mm"], FOCAL_RANGE, "camera.focal_length_mm")
    values[8] = _scale(record["world"]["ambient_strength"], AMBIENT_RANGE, "world.ambient_strength")
    values[9] = _scale(record["material"]["roughness"], ROUGHNESS_RANGE, "material.roughness")
    for index, light in enumerate(lights):
        start = CAMERA_DIM + LIGHT_DIM * index
        values[start] = 1.0
        values[start + 1:start + 4] = [x / POSITION_SCALE for x in _vector(
            light["position"], 3, f"light[{index}].position")]
        values[start + 4:start + 8] = _quaternion(
            light["orientation_quaternion_xyzw"], f"light[{index}].quaternion")
        values[start + 8] = _scale(light["energy_watts"], ENERGY_RANGE, f"light[{index}].energy")
        values[start + 9:start + 12] = _vector(light["color_linear_rgb"], 3, f"light[{index}].color")
        values[start + 12] = _scale(light["square_size"], SIZE_RANGE, f"light[{index}].size")
    if len(values) != INPUT_DIM or not all(math.isfinite(value) for value in values):
        raise ValueError("Encoded values must be 62 finite numbers")
    return tuple(values)


def encode_record(record: dict):
    """Return a fresh NumPy float32 vector of shape (62,); no augmentation."""
    import numpy as np

    with np.errstate(over="ignore", invalid="ignore"):
        vector = np.asarray(encode_values(record), dtype=np.float32)
    if not np.isfinite(vector).all():
        raise ValueError("Encoded values cannot be represented as finite float32")
    return vector
