"""Deterministic scene parameter sampling; pure Python, no Blender dependency."""

from __future__ import annotations

import hashlib
import math
import random
from typing import Callable


def sample_seed(global_seed: int, split: str, sample_id: int) -> int:
    payload = f"{global_seed}:{split}:{sample_id}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _unit(v: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(sum(x * x for x in v))
    return tuple(x / length for x in v)


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def look_at_quaternion_xyzw(
    position: tuple[float, float, float], target: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> list[float]:
    """Blender camera/area-light rotation: local -Z faces target, local +Y is up."""
    z = _unit(tuple(p - t for p, t in zip(position, target)))
    x = _unit(_cross((0.0, 0.0, 1.0), z))
    y = _cross(z, x)
    # Matrix rows, from the three world-space basis vectors (columns).
    m = ((x[0], y[0], z[0]), (x[1], y[1], z[1]), (x[2], y[2], z[2]))
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        qx = (m[2][1] - m[1][2]) / s
        qy = (m[0][2] - m[2][0]) / s
        qz = (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        w = (m[2][1] - m[1][2]) / s
        qx = 0.25 * s
        qy = (m[0][1] + m[1][0]) / s
        qz = (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        w = (m[0][2] - m[2][0]) / s
        qx = (m[0][1] + m[1][0]) / s
        qy = 0.25 * s
        qz = (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        w = (m[1][0] - m[0][1]) / s
        qx = (m[0][2] + m[2][0]) / s
        qy = (m[1][2] + m[2][1]) / s
        qz = 0.25 * s
    q = [qx, qy, qz, w]
    if q[3] < 0:
        q = [-v for v in q]
    return q


def _spherical(radius: float, azimuth_degrees: float, elevation_degrees: float) -> tuple[float, float, float]:
    azimuth = math.radians(azimuth_degrees)
    elevation = math.radians(elevation_degrees)
    return (
        radius * math.cos(elevation) * math.cos(azimuth),
        radius * math.cos(elevation) * math.sin(azimuth),
        radius * math.sin(elevation),
    )


def _draw(rng: random.Random, bounds: list[float]) -> float:
    return rng.uniform(bounds[0], bounds[1])


def sample_record(
    config: dict,
    split: str,
    sample_id: int,
    camera_is_valid: Callable[[dict], bool] | None = None,
) -> dict:
    """Sample one record. Only OOD camera elevation differs from the training distribution."""
    if split not in {"train", "validation", "test", "ood", "pilot"}:
        raise ValueError(f"Unknown split: {split}")
    s = config["sampling"]
    seed = sample_seed(config["seed"], split, sample_id)
    rng = random.Random(seed)
    elevation_range = s["ood_camera_elevation_degrees"] if split == "ood" else s["camera_elevation_degrees"]
    for attempt in range(1, s["max_camera_attempts"] + 1):
        camera_position = _spherical(
            _draw(rng, s["camera_radius"]),
            _draw(rng, s["camera_azimuth_degrees"]),
            _draw(rng, elevation_range),
        )
        camera = {
            "position": list(camera_position),
            "orientation_quaternion_xyzw": look_at_quaternion_xyzw(camera_position),
            "focal_length_mm": _draw(rng, s["focal_length_mm"]),
        }
        if camera_is_valid is None or camera_is_valid(camera):
            break
    else:
        raise RuntimeError(f"Could not find a camera that frames the dragon after {s['max_camera_attempts']} attempts")

    light_count = rng.randint(*s["light_count"])
    lights = []
    for _ in range(light_count):
        position = _spherical(
            _draw(rng, s["light_radius"]),
            _draw(rng, s["light_azimuth_degrees"]),
            _draw(rng, s["light_elevation_degrees"]),
        )
        color = [rng.uniform(s["light_color_min_channel"], 1.0) for _ in range(3)]
        # Total energy grows slower than light count to reduce blown highlights.
        energy = _draw(rng, s["light_energy_watts"]) / math.sqrt(light_count)
        lights.append({
            "position": list(position),
            "orientation_quaternion_xyzw": look_at_quaternion_xyzw(position),
            "energy_watts": energy,
            "color_linear_rgb": color,
            "square_size": _draw(rng, s["light_size"]),
        })

    return {
        "sample_id": sample_id,
        "split": split,
        "seed": seed,
        "camera_attempts": attempt,
        "camera": camera,
        "world": {"ambient_strength": _draw(rng, s["ambient_strength"])},
        "material": {"roughness": _draw(rng, s["roughness"])},
        "lights": lights,
    }
