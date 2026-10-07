"""Checks for the deterministic metadata sampler; run with python -m unittest discover -s tests."""

import json
import math
import unittest
from pathlib import Path

from sampler import sample_record, sample_seed


CONFIG = json.loads(Path(__file__).resolve().parents[1].joinpath("scene_config.json").read_text(encoding="utf-8"))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def rotate(q, vector):
    xyz = q[:3]
    t = [2 * x for x in cross(xyz, vector)]
    c = cross(xyz, t)
    return [vector[i] + q[3] * t[i] + c[i] for i in range(3)]


class SamplerTests(unittest.TestCase):
    def test_seed_and_record_are_stable(self):
        first = sample_record(CONFIG, "train", 42)
        self.assertEqual(first, sample_record(CONFIG, "train", 42))
        self.assertNotEqual(sample_seed(CONFIG["seed"], "train", 42), sample_seed(CONFIG["seed"], "test", 42))
        self.assertNotEqual(first, sample_record(CONFIG, "train", 43))

    def test_camera_and_lights_are_above_floor_and_quaternions_are_unit(self):
        for sample_id in range(100):
            record = sample_record(CONFIG, "train", sample_id)
            self.assertGreater(record["camera"]["position"][2], -1.0)
            self.assertGreaterEqual(len(record["lights"]), 1)
            self.assertLessEqual(len(record["lights"]), 4)
            for pose in [record["camera"], *record["lights"]]:
                self.assertGreater(pose["position"][2], -1.0)
                q = pose["orientation_quaternion_xyzw"]
                self.assertAlmostEqual(sum(x * x for x in q), 1.0, places=12)
                self.assertGreaterEqual(q[3], 0.0)
                self.assertTrue(all(math.isfinite(x) for x in q))
                direction = rotate(q, (0.0, 0.0, -1.0))
                target = [-x for x in pose["position"]]
                length = math.sqrt(sum(x * x for x in target))
                self.assertGreater(sum(a * b for a, b in zip(direction, target)) / length, 1 - 1e-12)

    def test_ood_only_uses_higher_camera_elevation_range(self):
        s = CONFIG["sampling"]
        for sample_id in range(100):
            train = sample_record(CONFIG, "train", sample_id)
            ood = sample_record(CONFIG, "ood", sample_id)
            for record, bounds in ((train, s["camera_elevation_degrees"]), (ood, s["ood_camera_elevation_degrees"])):
                x, y, z = record["camera"]["position"]
                elevation = math.degrees(math.atan2(z, math.hypot(x, y)))
                self.assertGreaterEqual(elevation, bounds[0])
                self.assertLessEqual(elevation, bounds[1])
                self.assertGreaterEqual(record["world"]["ambient_strength"], s["ambient_strength"][0])
                self.assertLessEqual(record["world"]["ambient_strength"], s["ambient_strength"][1])


if __name__ == "__main__":
    unittest.main()
