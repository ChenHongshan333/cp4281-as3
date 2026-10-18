"""Native RGB16 -> exact area average -> one final uint8 quantization."""

import operator


def preprocessing_spec():
    return {
        "version": "rgb16_area_v1", "source_size": 512, "training_size": 128,
        "debug_size": 64, "input": "uint16 HWC RGB PNG",
        "filter": "non-overlapping area/box average in stored RGB values",
        "training_block": [4, 4], "normalization": "native uint16 / 65535",
        "quantization": "round-half-up to uint8 after averaging; no early 8-bit conversion",
        "integer_formula": "floor((2*S + 257*n) / (2*257*n)), S=sum of n uint16 values",
        "color_transform": "none; no gamma conversion or linearization",
        "orientation_transform": "none; no flip, rotation, crop or channel permutation",
        "output": "uint8 HWC RGB", "augmentation": False,
    }


def _integer(value, label):
    if isinstance(value, bool):
        raise ValueError(label + " must be an integer")
    try:
        return operator.index(value)
    except TypeError as error:
        raise ValueError(label + " must be an integer") from error


def quantize_u16_sum(total, count):
    """Independent scalar interface for the exact final-quantization rule.

    255/65535 = 1/257, so no floating-point rounding is required. Integer
    half-up rounding also defines ties explicitly, unlike bankers' rounding.
    """
    total, count = _integer(total, "total"), _integer(count, "count")
    if count <= 0 or not 0 <= total <= 65535 * count:
        raise ValueError("Require count > 0 and 0 <= total <= 65535*count")
    denominator = 257 * count
    return (2 * total + denominator) // (2 * denominator)


def read_rgb16(path, resolution=512):
    """Reuse the independently verified native OpenImageIO loader, outside Blender."""
    from verify_part1_external import load_rgb16

    return load_rgb16(path, resolution=resolution)


def downsample_rgb16(pixels, output_size=128):
    """Return a fresh uint8 RGB image; source must be square, native uint16.

    Area averaging is exact for the integer scale factors 512/128 and 512/64.
    No intermediate uint8 image or color-management operation is involved.
    """
    import numpy as np

    image = np.asarray(pixels)
    size = _integer(output_size, "output_size")
    if image.dtype != np.dtype("uint16"):
        raise ValueError("Input must be native uint16; do not supply pre-quantized or float data")
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] != image.shape[1]:
        raise ValueError("Input must be a square HWC RGB array")
    side = image.shape[0]
    if side == 0 or size <= 0 or size > side or side % size:
        raise ValueError("Output size must be a positive integer divisor of the source size")
    factor = side // size
    count = factor * factor
    sums = image.reshape(size, factor, size, factor, 3).sum(axis=(1, 3), dtype=np.uint64)
    two = np.uint64(2)  # Keep scalar arithmetic unsigned on both NumPy 1.x and 2.x.
    denominator = np.uint64(257 * count)
    return ((two * sums + denominator) // (two * denominator)).astype(np.uint8)


def preprocess_png(path, output_size=128):
    """The production entry point for future caches and E4 frames; no files written."""
    return downsample_rgb16(read_rgb16(path, resolution=512), output_size=output_size)
