"""Verify extension preserves existing pairs and rejects changed settings/data."""

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sampler import sample_seed


class PilotExtensionTest(unittest.TestCase):
    def test_extend_and_preserve_original_pairs(self):
        config = json.loads((ROOT / "scene_config.json").read_text(encoding="utf-8"))
        original_request = {"run_name": "pilot_01", "split": "pilot", "start": 0, "count": 100, "device": "CUDA"}

        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        row = b"\0" + struct.pack(">HHH", 32768, 32768, 32768) * 512
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 512, 512, 16, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(row * 512)) + chunk(b"IEND", b""))
        with tempfile.TemporaryDirectory(prefix="pilot_extension_check_", dir=ROOT / "outputs") as scratch:
            scratch = Path(scratch)
            source = scratch / "outputs/pilot_01"
            source.mkdir(parents=True)
            working = scratch / "scene_config.json"
            working.write_text(json.dumps(config), encoding="utf-8")
            (source / "scene_config.json").write_bytes(working.read_bytes())
            (source / "render_request.json").write_text(json.dumps(original_request), encoding="utf-8")
            mesh = scratch / "assets/dragon_recon/dragon_vrip.ply"
            mesh.parent.mkdir(parents=True)
            mesh.write_bytes(b"synthetic mesh hash fixture; no Blender import")
            mesh_hash = hashlib.sha256(mesh.read_bytes()).hexdigest()
            data = scratch / "data/pilot_01/pilot"
            (data / "images").mkdir(parents=True)
            (data / "metadata").mkdir()

            def add_pairs(start, end):
                for index in range(start, end):
                    (data / "images" / f"{index:08d}.png").write_bytes(png)
                    record = {"sample_id": index, "split": "pilot", "seed": sample_seed(config["seed"], "pilot", index),
                              "scene_config": config, "render_settings": config["render"],
                              "render_device": "CUDA", "mesh_sha256": mesh_hash}
                    (data / "metadata" / f"{index:08d}.json").write_text(json.dumps(record), encoding="utf-8")

            def run(stage):
                return subprocess.run([sys.executable, str(ROOT / "prepare_pilot_extension.py"), "--stage", stage],
                                      cwd=scratch, capture_output=True, text=True)

            add_pairs(0, 100)
            before = {path.relative_to(scratch): path.read_bytes() for path in data.rglob("*") if path.is_file()}
            prepared = run("prepare")
            self.assertEqual(prepared.returncode, 0, prepared.stderr)
            self.assertEqual(run("prepare").returncode, 0)  # Preparation can resume.
            changed = json.loads(json.dumps(config))
            changed["sampling"]["ambient_strength"][0] += .01
            working.write_text(json.dumps(changed), encoding="utf-8")
            rejected = run("prepare")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("identical settings", rejected.stderr)
            working.write_text(json.dumps(config), encoding="utf-8")
            self.assertNotEqual(run("finish").returncode, 0)  # Still only 100 images.
            add_pairs(100, 200)
            finished = run("finish")
            self.assertEqual(finished.returncode, 0, finished.stderr)
            self.assertIn("original 100 pairs unchanged", finished.stdout)
            for path, contents in before.items():
                self.assertEqual((scratch / path).read_bytes(), contents)
            self.assertEqual(json.loads((source / "render_request.json").read_text()), original_request)
            final_request = json.loads((scratch / "outputs/pilot_final/render_request.json").read_text())
            self.assertEqual(final_request["count"], 200)
            # A semantically identical JSON edit must still violate byte preservation.
            original_metadata = data / "metadata/00000000.json"
            original_metadata.write_bytes(original_metadata.read_bytes() + b"\n")
            modified = run("finish")
            self.assertNotEqual(modified.returncode, 0)
            self.assertIn("original 100 image/JSON pairs changed", modified.stderr)


if __name__ == "__main__":
    unittest.main()
