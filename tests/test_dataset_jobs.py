"""Check formal split coverage, frozen-run guards, and interrupted-pair recovery."""

import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dataset_jobs as jobs
from sampler import sample_record


def png_fixture():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    row = b"\0" + struct.pack(">HHH", 32768, 32768, 32768) * 512
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 512, 512, 16, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * 512)) + chunk(b"IEND", b""))


class DatasetJobsTest(unittest.TestCase):
    def test_disjoint_complete_split_coverage(self):
        chunks = jobs.build_chunks()
        self.assertEqual(len(chunks), 25)
        self.assertEqual([chunk["task_id"] for chunk in chunks], list(range(25)))
        pairs = [(chunk["split"], i) for chunk in chunks
                 for i in range(chunk["start"], chunk["start"] + chunk["count"])]
        expected = {(split, i) for split, count in jobs.SPLITS.items() for i in range(count)}
        self.assertEqual(len(pairs), 12500)
        self.assertEqual(len(set(pairs)), 12500)
        self.assertEqual(set(pairs), expected)
        self.assertEqual(chunks[-1], {"task_id": 24, "split": "ood", "start": 0, "count": 500})

    def test_prepare_and_resume_use_immutable_snapshots(self):
        with tempfile.TemporaryDirectory(prefix="dataset_plan_check_", dir=ROOT / "outputs") as scratch:
            scratch = Path(scratch)
            for name in jobs.SOURCES:
                shutil.copyfile(ROOT / name, scratch / name)
            shutil.copytree(ROOT / "calibration", scratch / "calibration")
            mesh = scratch / jobs.MESH
            mesh.parent.mkdir(parents=True)
            mesh.write_bytes(b"synthetic mesh fixture; no Blender execution")
            result_path = scratch / "calibration/result.json"
            result = json.loads(result_path.read_text())
            result["mesh_sha256"] = hashlib.sha256(mesh.read_bytes()).hexdigest()
            result_path.write_text(json.dumps(result), encoding="utf-8")
            blender = scratch / jobs.BLENDER
            blender.parent.mkdir(parents=True)
            blender.write_text("not executable: preparation must not render", encoding="utf-8")

            def run(command, frozen=False):
                script = scratch / (jobs.RUN / "source/dataset_jobs.py" if frozen else Path("dataset_jobs.py"))
                return subprocess.run([sys.executable, str(script), command], cwd=scratch, capture_output=True, text=True)

            first = run("prepare")
            self.assertEqual(first.returncode, 0, first.stderr)
            before = (scratch / jobs.RUN / "manifest.json").read_bytes()
            self.assertEqual(run("prepare").returncode, 0)
            self.assertEqual((scratch / jobs.RUN / "manifest.json").read_bytes(), before)
            pending = run("pending", frozen=True)
            self.assertEqual(pending.returncode, 0, pending.stderr)
            self.assertEqual(pending.stdout.strip(), ",".join(map(str, range(25))))
            self.assertNotEqual(run("verify", frozen=True).returncode, 0)
            # Later edits to root code cannot change an already prepared worker snapshot.
            with (scratch / "generate.py").open("a", encoding="utf-8") as stream:
                stream.write("\n# changed root code\n")
            rejected = run("prepare")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("different code/config", rejected.stderr)
            self.assertEqual(run("pending", frozen=True).returncode, 0)
            mesh.write_bytes(b"changed mesh")
            rejected_mesh = run("status", frozen=True)
            self.assertNotEqual(rejected_mesh.returncode, 0)
            self.assertIn("Mesh differs", rejected_mesh.stderr)

    def test_partial_pair_archived_and_valid_pair_kept(self):
        config = json.loads((ROOT / "calibration/scene_config.json").read_text())
        manifest = {"mesh_sha256": "fixture", "blender_version": "5.0.1"}
        chunk = {"task_id": 0, "split": "train", "start": 0, "count": 2}
        with tempfile.TemporaryDirectory(prefix="dataset_recovery_check_", dir=ROOT / "outputs") as scratch:
            scratch = Path(scratch)
            with patch.object(jobs, "DATA", scratch / "data/final"), patch.object(jobs, "RUN", scratch / "run"):
                image, metadata = jobs.paths_for("train", 0)
                image.parent.mkdir(parents=True)
                metadata.parent.mkdir(parents=True)
                image.write_bytes(b"interrupted PNG")
                temporary = metadata.with_suffix(".json.tmp")
                temporary.write_bytes(b"interrupted JSON")
                self.assertEqual(jobs.inspect_chunk(chunk, manifest, config, repair_partial=True), 0)
                self.assertFalse(image.exists())
                archived = list((scratch / "run/partial/train/00000000").glob("*"))
                self.assertEqual(len(archived), 1)
                self.assertEqual((archived[0] / image.name).read_bytes(), b"interrupted PNG")
                self.assertEqual((archived[0] / temporary.name).read_bytes(), b"interrupted JSON")
                image.write_bytes(png_fixture())
                record = sample_record(config, "train", 0)
                record.update({"image": "train/images/00000000.png", "scene_config": config,
                               "render_settings": config["render"], "mesh_sha256": "fixture",
                               "render_device": "CUDA", "blender_version": "5.0.1",
                               "scene_geometry": {"vertex_count": 437645, "face_count": 871414,
                                   "floor_z": -.7, "dragon_bounds_min": [-1., -.45, -.7],
                                   "dragon_bounds_max": [1., .45, .7]}})
                metadata.write_text(json.dumps(record), encoding="utf-8")
                before = image.read_bytes(), metadata.read_bytes()
                self.assertEqual(jobs.inspect_chunk(chunk, manifest, config, repair_partial=True), 1)
                self.assertEqual((image.read_bytes(), metadata.read_bytes()), before)
                record["seed"] += 1
                metadata.write_text(json.dumps(record), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "does not match frozen"):
                    jobs.inspect_chunk(chunk, manifest, config, repair_partial=True)


if __name__ == "__main__":
    unittest.main()
