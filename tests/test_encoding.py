"""Scene62 boundary/schema tests; NumPy adapter checks require existing NumPy."""

import copy
import importlib.util
import json
import math
from pathlib import Path
import unittest

from encoding import encode_record, encode_values, encoding_spec, validate_training_config
from sampler import sample_record


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "calibration/scene_config.json").read_text(encoding="utf-8"))
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def fixture(count=2):
    return {
        "camera": {"position": [2.4, -1.2, 3.6],
                   "orientation_quaternion_xyzw": [0.0, 0.0, -0.6, -0.8],
                   "focal_length_mm": 45.0},
        "world": {"ambient_strength": 0.225}, "material": {"roughness": 0.525},
        "lights": [{"position": [-1.2 + 0.2 * index, 0.6, 2.4],
                    "orientation_quaternion_xyzw": [0.0, -0.6, 0.0, -0.8],
                    "energy_watts": 45.0 / math.sqrt(count),
                    "color_linear_rgb": [0.75, 0.875, 1.0], "square_size": 0.8}
                   for index in range(count)],
    }


class EncodingTests(unittest.TestCase):
    def assert_values_close(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for index, (left, right) in enumerate(zip(actual, expected)):
            self.assertAlmostEqual(left, right, places=12, msg=f"component {index}")

    def test_frozen_training_constants(self):
        validate_training_config(CONFIG)
        spec = encoding_spec()
        self.assertEqual(spec["input_dim"], 62)
        self.assertEqual(spec["position_scale"], max(CONFIG["sampling"]["camera_radius"][1],
                                                    CONFIG["sampling"]["light_radius"][1]))
        self.assertEqual(spec["actual_energy_watts"], [22.5, 180.0])
        self.assertEqual(spec["actual_energy_watts"][0], 45 / math.sqrt(4))
        for field, key in (("focal_length_mm", "focal_length_mm"),
                           ("ambient_strength", "ambient_strength"),
                           ("roughness", "roughness"), ("square_size", "light_size")):
            self.assertEqual(spec[field], CONFIG["sampling"][key])
        changed = copy.deepcopy(CONFIG)
        changed["sampling"]["light_energy_watts"] = [50, 180]
        with self.assertRaises(ValueError):
            validate_training_config(changed)
        spec["actual_energy_watts"][0] = 45
        self.assertEqual(encoding_spec()["actual_energy_watts"][0], 22.5)

    def test_hand_calculated_index_layout(self):
        record = fixture()
        record["lights"][0]["energy_watts"] = 101.25
        vector = encode_values(record)
        self.assert_values_close(vector[:10], (0.5, -0.25, 0.75, 0, 0, 0.6, 0.8, 0.5, 0.5, 0.5))
        self.assert_values_close(vector[10:23],
                                 (1, -0.25, 0.125, 0.5, 0, 0.6, 0, 0.8, 0.5, 0.75, 0.875, 1, 0.5))
        self.assertEqual(vector[36:], (0.0,) * 26)

    def test_all_light_counts_flags_and_exact_zero_padding(self):
        for count in range(1, 5):
            with self.subTest(count=count):
                vector = encode_values(fixture(count))
                self.assertEqual(len(vector), 62)
                self.assertEqual([vector[10 + 13 * slot] for slot in range(4)],
                                 [1.0] * count + [0.0] * (4 - count))
                self.assertEqual(sum(vector[10::13]), count)
                self.assertEqual(vector[10 + 13 * count:], (0.0,) * (13 * (4 - count)))
                self.assertTrue(all(math.isfinite(value) and -1 <= value <= 1 for value in vector))

    def test_scalar_endpoints_and_power_is_global_after_count_scaling(self):
        record = fixture(4)
        record["camera"]["focal_length_mm"] = 36
        record["world"]["ambient_strength"] = 0.10
        record["material"]["roughness"] = 0.20
        record["lights"][0]["square_size"] = 0.40
        vector = encode_values(record)
        self.assertEqual([vector[i] for i in (7, 8, 9, 18, 22)], [0.0] * 5)
        record["camera"]["focal_length_mm"] = 54
        record["world"]["ambient_strength"] = 0.35
        record["material"]["roughness"] = 0.85
        record["lights"][0]["square_size"] = 1.20
        self.assertEqual([encode_values(record)[i] for i in (7, 8, 9, 22)], [1.0] * 4)
        for count in range(1, 5):
            record = fixture(count)
            for power in (45 / math.sqrt(count), 180 / math.sqrt(count)):
                record["lights"][0]["energy_watts"] = power
                self.assertAlmostEqual(encode_values(record)[18], (power - 22.5) / 157.5, places=12)
        record = fixture(1)
        self.assertAlmostEqual(encode_values(record)[18], 1 / 7, places=12)  # 45 W is not global zero.
        record["lights"][0]["energy_watts"] = 180
        self.assertEqual(encode_values(record)[18], 1.0)

    def test_quaternion_sign_equivalence_without_mutating_json(self):
        record = fixture()
        opposite = copy.deepcopy(record)
        for pose in [opposite["camera"], *opposite["lights"]]:
            pose["orientation_quaternion_xyzw"] = [-x for x in pose["orientation_quaternion_xyzw"]]
        self.assertEqual(encode_values(record), encode_values(opposite))
        vector = encode_values(record)
        self.assertGreaterEqual(vector[6], 0)
        for slot in range(2):
            self.assertGreaterEqual(vector[17 + slot * 13], 0)
        record["camera"]["orientation_quaternion_xyzw"] = [1, 0, 0, 0]
        self.assertEqual(encode_values(record)[3:7], (1, 0, 0, 0))

    def test_light_order_is_preserved_for_permutation_evaluation(self):
        record = fixture(3)
        vector = encode_values(record)
        reversed_record = copy.deepcopy(record)
        reversed_record["lights"].reverse()
        reverse = encode_values(reversed_record)
        self.assertEqual(reverse[:10], vector[:10])
        for slot in range(3):
            self.assertEqual(reverse[10 + 13 * slot:23 + 13 * slot],
                             vector[10 + 13 * (2 - slot):23 + 13 * (2 - slot)])
        self.assertEqual(reverse[49:], (0.0,) * 13)

    def test_ood_split_and_embedded_config_do_not_refit_or_clip(self):
        record = fixture()
        baseline = encode_values(record)
        record["split"] = "ood"
        record["scene_config"] = {"sampling": {"focal_length_mm": [1, 1000]}}
        self.assertEqual(encode_values(record), baseline)
        record["camera"]["focal_length_mm"] = 63
        record["lights"][0]["energy_watts"] = 337.5
        self.assertEqual(encode_values(record)[7], 1.5)
        self.assertEqual(encode_values(record)[18], 2.0)

    def test_higher_ood_camera_does_not_require_out_of_bounds_features(self):
        record = sample_record(CONFIG, "ood", 42)
        x, y, z = record["camera"]["position"]
        self.assertGreater(math.degrees(math.atan2(z, math.hypot(x, y))), 50)
        vector = encode_values(record)
        self.assert_values_close(vector[:3], (x / 4.8, y / 4.8, z / 4.8))
        self.assertTrue(all(-1 <= value <= 1 for value in vector))

    def test_sampler_proposals_are_finite_and_in_distribution_bounded(self):
        counts = set()
        for split in ("train", "validation", "test", "ood"):
            for index in range(128):
                with self.subTest(split=split, sample_id=index):
                    record = sample_record(CONFIG, split, index)
                    counts.add(len(record["lights"]))
                    vector = encode_values(record)
                    self.assertEqual(len(vector), 62)
                    self.assertEqual(sum(vector[10::13]), len(record["lights"]))
                    self.assertTrue(all(math.isfinite(value) for value in vector))
                    if split != "ood":
                        self.assertTrue(all(-1 <= value <= 1 for value in vector))
        self.assertEqual(counts, {1, 2, 3, 4})

    def test_records_are_not_modified_and_encoding_is_deterministic(self):
        record = fixture()
        before = copy.deepcopy(record)
        self.assertEqual(encode_values(record), encode_values(record))
        self.assertEqual(record, before)

    def test_invalid_light_counts_are_rejected(self):
        for lights in ([], fixture(4)["lights"] + fixture(1)["lights"], None, {}):
            record = fixture()
            record["lights"] = lights
            with self.subTest(lights=lights), self.assertRaises(ValueError):
                encode_values(record)

    def test_invalid_vector_shapes_and_quaternion_norm_are_rejected(self):
        cases = (("camera", "position", [1, 2]),
                 ("camera", "orientation_quaternion_xyzw", [0, 0, 0, 0]),
                 ("camera", "orientation_quaternion_xyzw", [0, 0, 0, 2]),
                 ("light", "position", None),
                 ("light", "orientation_quaternion_xyzw", [0, 0, 1]),
                 ("light", "color_linear_rgb", [0.75, 1.0]))
        for group, key, value in cases:
            record = fixture()
            pose = record["camera"] if group == "camera" else record["lights"][0]
            pose[key] = value
            with self.subTest(group=group, key=key, value=value), self.assertRaises(ValueError):
                encode_values(record)

    def test_nonfinite_and_nonnumeric_values_are_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf"), "45", True, None):
            record = fixture()
            record["lights"][0]["energy_watts"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                encode_values(record)
        record = fixture()
        record["camera"]["position"][0] = float("nan")
        with self.assertRaises(ValueError):
            encode_values(record)
        record = fixture()
        record["lights"][0]["color_linear_rgb"][1] = float("inf")
        with self.assertRaises(ValueError):
            encode_values(record)

    @unittest.skipUnless(HAS_NUMPY, "NumPy absent locally; run adapter checks on the cluster")
    def test_numpy_shape_dtype_finiteness_flags_and_padding(self):
        import numpy as np
        for count in range(1, 5):
            vector = encode_record(fixture(count))
            self.assertEqual(vector.shape, (62,))
            self.assertEqual(vector.dtype, np.dtype("float32"))
            self.assertTrue(np.isfinite(vector).all())
            self.assertTrue(((vector >= -1) & (vector <= 1)).all())
            self.assertEqual(vector[10::13].sum(), count)
            self.assertTrue((vector[10 + 13 * count:] == 0).all())

    @unittest.skipUnless(HAS_NUMPY, "NumPy absent locally; run adapter checks on the cluster")
    def test_numpy_output_is_fresh_and_rejects_float32_overflow(self):
        record = fixture()
        vector = encode_record(record)
        vector[0] = 99
        self.assertAlmostEqual(encode_record(record)[0], 0.5)
        self.assertEqual(record["camera"]["position"][0], 2.4)
        record["camera"]["focal_length_mm"] = 1e100
        with self.assertRaises(ValueError):
            encode_record(record)


if __name__ == "__main__":
    unittest.main()
