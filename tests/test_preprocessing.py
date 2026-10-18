"""Precision, color/order, low-pass and quantization tests with existing packages."""

from fractions import Fraction
import importlib.util
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest
import zlib

from preprocessing import downsample_rgb16, preprocess_png, preprocessing_spec, quantize_u16_sum, read_rgb16


ROOT = Path(__file__).resolve().parents[1]
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_OIIO = importlib.util.find_spec("OpenImageIO") is not None


def write_fixture(path, pixels, bits=16, gamma=False):
    """Write known PNG scanline bytes independently of the decoder under test."""
    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload)))
    height, width, channels = pixels.shape
    if channels not in (3, 4) or bits not in (8, 16):
        raise ValueError("Test fixture supports RGB/RGBA at 8/16 bits")
    raw = b"".join(b"\0" + row.astype(">u2" if bits == 16 else "uint8").tobytes() for row in pixels)
    header = struct.pack(">IIBBBBB", width, height, bits, 2 if channels == 3 else 6, 0, 0, 0)
    color_chunks = chunk(b"gAMA", struct.pack(">I", 45455)) + chunk(b"sRGB", b"\0") if gamma else b""
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + color_chunks
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class QuantizationTests(unittest.TestCase):
    def test_spec_records_fixed_policy(self):
        spec = preprocessing_spec()
        self.assertEqual((spec["source_size"], spec["training_size"], spec["debug_size"]), (512, 128, 64))
        self.assertEqual(spec["training_block"], [4, 4])
        self.assertFalse(spec["augmentation"])
        spec["training_block"][0] = 99
        self.assertEqual(preprocessing_spec()["training_block"], [4, 4])

    def test_endpoints_and_half_up_ties(self):
        for count in (1, 4, 16, 64):
            self.assertEqual(quantize_u16_sum(0, count), 0)
            self.assertEqual(quantize_u16_sum(65535 * count, count), 255)
        self.assertEqual(quantize_u16_sum(2055, 16), 0)
        self.assertEqual(quantize_u16_sum(2056, 16), 1)  # Exactly half an output step.
        self.assertEqual(quantize_u16_sum(2057, 16), 1)
        self.assertEqual(quantize_u16_sum(65535 * 8, 16), 128)

    def test_against_exact_rational_reference(self):
        rng = random.Random(4281)
        for count in (1, 4, 16, 64):
            for _ in range(128):
                total = rng.randrange(65535 * count + 1)
                expected = math.floor(Fraction(255 * total, 65535 * count) + Fraction(1, 2))
                self.assertEqual(quantize_u16_sum(total, count), expected)

    def test_early_eight_bit_conversion_changes_the_answer(self):
        # Eight 0s and eight 256s: final area quantization is 0, premature
        # conversion to 0/1 then area averaging with half-up rounding gives 1.
        self.assertEqual(quantize_u16_sum(8 * 256, 16), 0)
        early = math.floor(Fraction(8 * quantize_u16_sum(256, 1), 16) + Fraction(1, 2))
        self.assertEqual(early, 1)

    def test_invalid_sums_and_counts_are_rejected(self):
        for total, count in ((-1, 16), (65535 * 16 + 1, 16), (0, 0), (0, -1),
                             (1.0, 16), (0, True), (True, 16), (0, "16")):
            with self.subTest(total=total, count=count), self.assertRaises(ValueError):
                quantize_u16_sum(total, count)


@unittest.skipUnless(HAS_NUMPY, "Existing NumPy required; run on cluster without installing")
class AreaFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        cls.np = np

    def test_checkerboard_is_low_passed(self):
        np = self.np
        board = ((np.indices((8, 8)).sum(axis=0) % 2) * 65535).astype(np.uint16)
        rgb = np.repeat(board[:, :, None], 3, axis=2)
        np.testing.assert_array_equal(downsample_rgb16(rgb, 2), np.full((2, 2, 3), 128, dtype=np.uint8))

    def test_asymmetric_colors_and_orientation(self):
        np = self.np
        corners = np.array([[[257, 514, 771], [10000, 20000, 30000]],
                            [[65535, 0, 0], [0, 65535, 32768]]], dtype=np.uint16)
        rgb = corners.repeat(4, axis=0).repeat(4, axis=1)
        expected = np.array([[[1, 2, 3], [39, 78, 117]],
                             [[255, 0, 0], [0, 255, 128]]], dtype=np.uint8)
        np.testing.assert_array_equal(downsample_rgb16(rgb, 2), expected)

    def test_vectorized_result_matches_explicit_block_reference(self):
        np = self.np
        rgb = np.random.default_rng(4281).integers(0, 65536, (16, 16, 3), dtype=np.uint16)
        actual = downsample_rgb16(rgb, 4)
        for y in range(4):
            for x in range(4):
                for channel in range(3):
                    total = sum(int(value) for value in rgb[4*y:4*y+4, 4*x:4*x+4, channel].flat)
                    self.assertEqual(int(actual[y, x, channel]), quantize_u16_sum(total, 16))
        low_bits = np.zeros((4, 4, 3), dtype=np.uint16)
        low_bits[::2] = 256
        np.testing.assert_array_equal(downsample_rgb16(low_bits, 1), np.zeros((1, 1, 3), dtype=np.uint8))

    def test_training_and_debug_shapes_dtype_and_constant_preservation(self):
        np = self.np
        rgb = np.empty((512, 512, 3), dtype=np.uint16)
        rgb[:] = [0, 32768, 65535]
        for size in (128, 64):
            actual = downsample_rgb16(rgb, size)
            self.assertEqual(actual.shape, (size, size, 3))
            self.assertEqual(actual.dtype, np.dtype("uint8"))
            np.testing.assert_array_equal(actual, np.tile([0, 128, 255], (size, size, 1)))

    def test_wrong_precision_shapes_or_scale_are_rejected(self):
        np = self.np
        for rgb in (np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((8, 8, 3), dtype=np.float64),
                    np.zeros((8, 8, 4), dtype=np.uint16), np.zeros((8, 12, 3), dtype=np.uint16),
                    np.zeros((8, 8), dtype=np.uint16)):
            with self.subTest(shape=rgb.shape, dtype=str(rgb.dtype)), self.assertRaises(ValueError):
                downsample_rgb16(rgb, 2)
        rgb = np.zeros((8, 8, 3), dtype=np.uint16)
        for size in (0, -1, 3, 16, 2.0, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                downsample_rgb16(rgb, size)

    def test_source_unchanged_and_output_fresh_deterministic(self):
        np = self.np
        rgb = np.random.default_rng(4281).integers(0, 65536, (8, 8, 3), dtype=np.uint16)
        before = rgb.copy()
        first, second = downsample_rgb16(rgb, 2), downsample_rgb16(rgb, 2)
        np.testing.assert_array_equal(first, second)
        first[:] = 0
        np.testing.assert_array_equal(rgb, before)


@unittest.skipUnless(HAS_NUMPY and HAS_OIIO, "Existing NumPy/OpenImageIO required; use standalone Blender Python")
class NativePngTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        scratch_root = (ROOT / "outputs/preprocessing_check/scratch").resolve()
        scratch_root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="png_test_", dir=scratch_root)
        self.directory = Path(temporary.name).resolve()
        if not self.directory.is_relative_to(scratch_root):
            raise RuntimeError("Test temporary directory escaped the intended scratch root")
        self.addCleanup(temporary.cleanup)

    def test_native_precision_color_orientation_and_gamma_metadata(self):
        np = self.np
        y, x = np.indices((8, 8))
        rgb = np.stack((1 + y * 4097 + x * 257, 65535 - y * 4097 - x * 257,
                        128 + y * 811 + x * 2003), axis=-1).astype(np.uint16)
        path = self.directory / "native.png"
        write_fixture(path, rgb, gamma=True)
        before = path.read_bytes()
        actual = read_rgb16(path, resolution=8)
        self.assertEqual(actual.dtype, np.dtype("uint16"))
        np.testing.assert_array_equal(actual, rgb)
        self.assertEqual(path.read_bytes(), before)
        self.assertNotIn("bpy", sys.modules)

    def test_early_rgb8_alpha_and_wrong_resolution_are_rejected(self):
        np = self.np
        for bits, channels in ((8, 3), (16, 4)):
            path = self.directory / f"invalid_{bits}_{channels}.png"
            write_fixture(path, np.zeros((8, 8, channels), dtype=np.uint16), bits=bits)
            with self.subTest(bits=bits, channels=channels), self.assertRaises(ValueError):
                read_rgb16(path, resolution=8)
        path = self.directory / "small.png"
        write_fixture(path, np.zeros((8, 8, 3), dtype=np.uint16))
        with self.assertRaises(ValueError):
            read_rgb16(path)

    def test_complete_png_to_uint8_path(self):
        np = self.np
        rgb = np.random.default_rng(4281).integers(0, 65536, (512, 512, 3), dtype=np.uint16)
        path = self.directory / "full.png"
        write_fixture(path, rgb, gamma=True)
        expected = downsample_rgb16(rgb, 128)
        np.testing.assert_array_equal(preprocess_png(path), expected)


if __name__ == "__main__":
    unittest.main()
