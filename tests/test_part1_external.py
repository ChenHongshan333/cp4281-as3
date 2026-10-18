"""Check native 16-bit precision, saturation and PSNR outside Blender."""

import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_part1_external import compare_pixels, load_rgb16, pixel_stats


def write_fixture(path, pixels):
    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))
    height, width, _ = pixels.shape
    raw = b"".join(b"\0" + row.astype(">u2").tobytes() for row in pixels)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class ExternalPixelTests(unittest.TestCase):
    def test_native_precision_color_and_orientation(self):
        values = np.array([[[12345, 32768, 64224], [64225, 65535, 0]],
                           [[1, 255, 256], [40000, 50000, 60000]]], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.png"
            write_fixture(path, values)
            decoded = load_rgb16(path, resolution=2)
        np.testing.assert_array_equal(decoded, values)
        stats = pixel_stats(decoded)
        self.assertEqual(stats["saturated_fraction"], 2 / values.size)
        self.assertAlmostEqual(stats["mean_rgb"], values.astype(np.float64).mean()/65535, places=15)
        self.assertNotIn("bpy", sys.modules)

    def test_single_quantization_step_psnr(self):
        original = np.full((2, 2, 3), 12345, dtype=np.uint16)
        changed = original.copy()
        changed[0, 0, 0] += 1
        actual = compare_pixels(original, changed)
        self.assertAlmostEqual(actual["psnr_db"], 10*math.log10(12*65535**2), places=12)
        self.assertEqual(actual["max_abs_channel_difference"], 1/65535)
        self.assertTrue(actual["above_40_db"])
        identical = compare_pixels(original, original)
        self.assertIsNone(identical["psnr_db"])
        self.assertTrue(identical["identical_pixels"])


if __name__ == "__main__":
    unittest.main()
