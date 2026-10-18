"""Cache I/O, interruption, identity and integrity tests on tiny synthetic splits."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from cache_data import build_split, digest, json_digest, read_json, verify_split, write_json
from sampler import sample_record


ROOT = Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
    def test_contract_hash_ignores_dictionary_insertion_order(self):
        self.assertEqual(json_digest({"a": 1, "b": [2, 3]}),
                         json_digest({"b": [2, 3], "a": 1}))
        self.assertNotEqual(json_digest({"a": 1}), json_digest({"a": 2}))

    def test_contract_rejects_nonfinite_values(self):
        with self.assertRaises(ValueError):
            json_digest({"range": float("nan")})


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is required for array cache tests")
class CacheTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        scratch = ROOT / "outputs/cache_build/scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data, self.cache = self.root / "data", self.root / "cache"
        self.config = read_json(ROOT / "calibration/scene_config.json")
        self.contract = {"version": "synthetic_test", "scene_config": self.config}
        self.count = 4
        for folder in ("images", "metadata"):
            (self.data / "train" / folder).mkdir(parents=True)
        # Deliberately create in reverse order: filenames/IDs must control row order.
        for index in reversed(range(self.count)):
            record = sample_record(self.config, "train", index)
            record["scene_config"] = self.config
            record["image"] = f"train/images/{index:08d}.png"
            write_json(self.data / "train/metadata" / f"{index:08d}.json", record)
            (self.data / "train/images" / f"{index:08d}.png").write_bytes(bytes([index]))
        self.originals = {str(path): digest(path) for path in self.data.rglob("*") if path.is_file()}

    def loader(self, path):
        value = path.read_bytes()[0]
        return self.np.full((128, 128, 3), value, dtype="uint8")

    def build(self, loader=None):
        return build_split(self.data, self.cache, "train", self.count, self.contract,
                           self.loader if loader is None else loader)

    def test_roundtrip_row_order_and_originals_preserved(self):
        from encoding import encode_record
        summary = self.build()
        self.assertEqual(summary["action"], "created")
        self.assertEqual(summary["input_rows_verified"], self.count)
        with (self.cache / "train/images.npy").open("rb") as stream:
            images = self.np.load(stream, allow_pickle=False)
        inputs = self.np.load(self.cache / "train/inputs.npy", allow_pickle=False)
        self.assertEqual(images.shape, (4, 128, 128, 3))
        self.assertEqual(images.dtype, self.np.dtype("uint8"))
        self.assertEqual(inputs.dtype, self.np.dtype("float32"))
        for index in range(self.count):
            self.assertTrue(self.np.all(images[index] == index))
            record = read_json(self.data / "train/metadata" / f"{index:08d}.json")
            self.np.testing.assert_array_equal(inputs[index], encode_record(record))
        self.assertEqual(self.originals,
                         {str(path): digest(path) for path in self.data.rglob("*") if path.is_file()})

    def test_interrupted_split_is_not_published_and_can_resume(self):
        def fail_at_second(path):
            if path.stem == "00000001":
                raise RuntimeError("simulated interruption")
            return self.loader(path)
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            self.build(fail_at_second)
        self.assertFalse((self.cache / "train").exists())
        self.assertTrue((self.cache / ".train.partial").is_dir())
        self.assertEqual(self.build()["action"], "created")
        self.assertFalse((self.cache / ".train.partial").exists())

    def test_completed_split_reused_without_rewriting_arrays(self):
        self.build()
        path = self.cache / "train/images.npy"
        before = path.stat().st_mtime_ns, digest(path)
        self.assertEqual(self.build()["action"], "verified_existing")
        self.assertEqual(before, (path.stat().st_mtime_ns, digest(path)))

    def test_corrupt_cache_is_rejected_and_preserved(self):
        self.build()
        path = self.cache / "train/images.npy"
        with path.open("r+b") as stream:
            stream.seek(-1, 2)
            stream.write(b"\xff")
        corrupted_hash = digest(path)
        with self.assertRaisesRegex(ValueError, "Cached file hash mismatch"):
            self.build()
        self.assertEqual(digest(path), corrupted_hash)

    def test_changed_source_is_rejected(self):
        self.build()
        path = self.data / "train/images/00000000.png"
        path.write_bytes(b"\x08")
        with self.assertRaisesRegex(ValueError, "Source changed"):
            self.build()

    def test_changed_contract_is_rejected(self):
        self.build()
        self.contract["version"] = "different"
        with self.assertRaisesRegex(ValueError, "Incompatible completed cache"):
            self.build()

    def test_metadata_identity_mismatch_does_not_publish(self):
        path = self.data / "train/metadata/00000000.json"
        record = read_json(path)
        record["sample_id"] = 99
        write_json(path, record)
        with self.assertRaisesRegex(ValueError, "identity/config mismatch"):
            self.build()
        self.assertFalse((self.cache / "train").exists())

    def test_unexpected_inventory_rejected(self):
        (self.data / "train/images/00000099.png").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.build()
        self.assertFalse((self.cache / "train").exists())

    def test_image_spot_check_detects_incorrect_cached_pixels(self):
        self.build()
        path = self.cache / "train/images.npy"
        images = self.np.load(path, mmap_mode="r+", allow_pickle=False)
        images[0] = 123
        images.flush()
        images._mmap.close()
        # Update the file hash to isolate semantic validation from byte corruption detection.
        manifest_path = self.cache / "train/manifest.json"
        manifest = read_json(manifest_path)
        manifest["sha256"]["images.npy"] = digest(path)
        write_json(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "Image spot-check mismatch"):
            verify_split(self.data, self.cache, "train", self.count, self.contract, self.loader)


if __name__ == "__main__":
    unittest.main()
