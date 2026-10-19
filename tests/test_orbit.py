"""E4 geometry, first-scene selection, fixed illumination and committed-frame integrity."""

import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from cache_data import digest, write_json
from encoding import encode_values
from evaluation.orbit import check_png, committed_frame, first_two_light, make_frames, orbit_spec, validate_frames
from sampler import sample_record

ROOT = Path(__file__).resolve().parents[1]


def base_scene():
    config = json.loads((ROOT / "calibration/scene_config.json").read_text())
    for index in range(1000):
        record = sample_record(config, "test", index)
        if len(record["lights"]) == 2:
            break
    # Synthetic metadata fixture, never a claim about the formal first test scene.
    record.update(scene_config=config, render_settings=copy.deepcopy(config["render"]),
                  mesh_sha256="fixture", blender_version="5.0.1", render_device="CUDA",
                  scene_geometry={"floor_z": -1, "vertex_count": 437645, "face_count": 871414})
    return record, config


def rotate(q, vector):
    x, y, z, w = q
    u = (x, y, z)
    dot = sum(a*b for a, b in zip(u, vector))
    cross = (y*vector[2]-z*vector[1], z*vector[0]-x*vector[2], x*vector[1]-y*vector[0])
    return [2*dot*a+(2*w*w-1)*b+2*w*c for a, b, c in zip(u, vector, cross)]


def png_fixture(depth=16):
    def chunk(kind, data):
        return struct.pack(">I", len(data))+kind+data+struct.pack(">I", zlib.crc32(kind+data)&0xffffffff)
    payload = (b"\0"+bytes(512*3*(depth//8)))*512
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", struct.pack(">IIBBBBB",512,512,depth,2,0,0,0))
            +chunk(b"IDAT",zlib.compress(payload))+chunk(b"IEND",b""))


class OrbitTests(unittest.TestCase):
    def test_protocol_uses_midpoints_and_preserves_later_step_boundary(self):
        spec = orbit_spec()
        self.assertEqual((spec["frames"],spec["radius"],spec["elevation_degrees"],spec["focal_length_mm"]),(96,4.1,31,45))
        self.assertAlmostEqual(spec["height"], 4.1*math.sin(math.radians(31)))
        for flag in ("predictions_started","video_created","E4_complete"):
            self.assertFalse(spec[flag])

    def test_selection_is_first_two_light_record_in_complete_test_prefix(self):
        records = [{"sample_id":i,"split":"test","lights":[None]*n} for i,n in enumerate((1,4,2,2))]
        self.assertIs(first_two_light(records),records[2])

    def test_selection_rejects_missing_earlier_ids_wrong_split_and_no_two_lights(self):
        for records in ([{"sample_id":1,"split":"test","lights":[0,0]}],
                        [{"sample_id":0,"split":"train","lights":[0,0]}],
                        [{"sample_id":0,"split":"test","lights":[0]}]):
            with self.assertRaises(ValueError):
                first_two_light(records)

    def test_frame_order_and_angles_do_not_duplicate_closing_frame(self):
        base,config=base_scene()
        frames=make_frames(base,config)
        self.assertEqual([r["sample_id"] for r in frames],list(range(96)))
        self.assertEqual([r["orbit_azimuth_degrees"] for r in frames],[i*3.75 for i in range(96)])
        self.assertEqual(frames[-1]["orbit_azimuth_degrees"],356.25)
        self.assertNotEqual(frames[0]["camera"]["position"],frames[-1]["camera"]["position"])
        self.assertGreater(frames[1]["camera"]["position"][1],0)

    def test_all_camera_radii_heights_focal_lengths_are_constant(self):
        base,config=base_scene()
        for record in make_frames(base,config):
            position=record["camera"]["position"]
            self.assertAlmostEqual(math.hypot(*position),4.1,places=12)
            self.assertAlmostEqual(position[2],orbit_spec()["height"],places=12)
            self.assertEqual(record["camera"]["focal_length_mm"],45)

    def test_quaternions_are_unit_canonical_look_at_and_zero_roll(self):
        base,config=base_scene()
        for record in make_frames(base,config):
            q=record["camera"]["orientation_quaternion_xyzw"]
            self.assertAlmostEqual(math.hypot(*q),1,places=12)
            self.assertGreaterEqual(q[3],0)
            forward=rotate(q,(0,0,-1))
            target=[-x/4.1 for x in record["camera"]["position"]]
            for a,b in zip(forward,target):
                self.assertAlmostEqual(a,b,places=12)
            self.assertAlmostEqual(rotate(q,(1,0,0))[2],0,places=12)
            self.assertGreater(rotate(q,(0,1,0))[2],0)

    def test_lights_world_material_and_original_record_are_unchanged(self):
        base,config=base_scene()
        before=copy.deepcopy(base)
        frames=make_frames(base,config)
        self.assertEqual(base,before)
        for record in frames:
            for field in ("lights","world","material","render_settings","scene_config","seed"):
                self.assertEqual(record[field],before[field])
        frames[0]["lights"][0]["energy_watts"]=-1
        self.assertEqual(base,before)
        self.assertEqual(frames[1]["lights"],before["lights"])

    def test_encodings_have_fixed_non_camera_values_and_exact_empty_slots(self):
        base,config=base_scene()
        original=encode_values(base)
        for record in make_frames(base,config):
            values=encode_values(record)
            self.assertEqual(len(values),62)
            self.assertEqual(values[8:],original[8:])
            self.assertEqual(values[7],.5)
            self.assertEqual(values[36:],(0.,)*26)
            self.assertTrue(all(math.isfinite(x) and -1<=x<=1 for x in values))

    def test_validation_rejects_changed_lighting_focal_orientation_and_order(self):
        base,config=base_scene()
        for field in ("light","focal","orientation","order","missing"):
            frames=make_frames(base,config)
            if field=="light":frames[0]["lights"].reverse()
            elif field=="focal":frames[0]["camera"]["focal_length_mm"]=46
            elif field=="orientation":frames[0]["camera"]["orientation_quaternion_xyzw"]=[0,0,0,1]
            elif field=="order":frames.reverse()
            else:frames.pop()
            with self.assertRaises(ValueError):validate_frames(frames,base)

    def test_make_frames_rejects_unapproved_range_or_wrong_light_count(self):
        base,config=base_scene()
        config["sampling"]["camera_radius"]=[3,5]
        with self.assertRaises(ValueError):make_frames(base,config)
        base,config=base_scene()
        base["lights"].pop()
        with self.assertRaises(ValueError):make_frames(base,config)

    def test_native_png_guard_checks_depth_crc_truncation_and_trailing_data(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"frame.png"
            path.write_bytes(png_fixture())
            check_png(path)
            bad_crc=bytearray(png_fixture());bad_crc[30]^=1
            for data in (png_fixture(8),png_fixture()[:-5],png_fixture()+b"extra",bytes(bad_crc)):
                path.write_bytes(data)
                with self.assertRaises(ValueError):check_png(path)

    def test_resume_requires_commit_and_checks_contract_metadata_and_image_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            for name in ("images","metadata","completed"):(directory/name).mkdir()
            path=directory/"images/00000000.png";path.write_bytes(png_fixture())
            meta=directory/"metadata/00000000.json";write_json(meta,{"frame":0})
            meta_sha=digest(meta)
            self.assertIsNone(committed_frame(directory,0,"contract",meta_sha))
            marker={"frame_index":0,"contract_sha256":"contract","metadata_sha256":meta_sha,"image_sha256":digest(path)}
            write_json(directory/"completed/00000000.json",marker)
            self.assertEqual(committed_frame(directory,0,"contract",meta_sha),marker)
            with self.assertRaises(ValueError):committed_frame(directory,0,"other",meta_sha)
            meta.write_text('changed')
            with self.assertRaises(ValueError):committed_frame(directory,0,"contract",meta_sha)
            write_json(meta,{"frame":0});path.write_bytes(png_fixture()+b"changed")
            with self.assertRaises(ValueError):committed_frame(directory,0,"contract",meta_sha)


if __name__ == "__main__":
    unittest.main()
