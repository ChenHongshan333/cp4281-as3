"""Measure full-resolution stored-PNG RGB PSNR for five JSON re-renders in Blender."""

import argparse
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_pilot import load_stored_rgb


def compare_rgb(original, rerender):
    if original.shape != rerender.shape or original.ndim != 3 or original.shape[-1] != 3:
        raise ValueError("Expected matching RGB arrays")
    if not np.isfinite(original).all() or not np.isfinite(rerender).all():
        raise ValueError("Non-finite image values")
    difference = original.astype(np.float64) - rerender.astype(np.float64)
    mse = float(np.mean(difference * difference))
    identical = mse == 0.0
    psnr = None if identical else -10.0 * math.log10(mse)
    return {
        "mse": mse, "psnr_db": psnr, "psnr_display": "inf" if identical else f"{psnr:.6f}",
        "identical_pixels": identical, "max_abs_channel_difference": float(np.max(np.abs(difference))),
        "above_40_db": identical or psnr > 40.0,
    }


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    rows = []
    for item in selection["samples"]:
        original = load_stored_rgb(Path(item["original_image"]))
        rerender = load_stored_rgb(Path(item["rerender_image"]))
        if original.shape != (512, 512, 3):
            raise ValueError("Formal reproduction checks require full 512x512 images")
        row = {"sample_id": item["sample_id"], **compare_rgb(original, rerender)}
        rows.append(row)
        print(f"Train {row['sample_id']:08d}: PSNR={row['psnr_display']} dB; "
              f"max difference={row['max_abs_channel_difference']:.8g}; pass={row['above_40_db']}", flush=True)
    if len(rows) != 5 or len({row["sample_id"] for row in rows}) != 5:
        raise ValueError("Expected five distinct training samples")
    finite_psnrs = [row["psnr_db"] for row in rows if row["psnr_db"] is not None]
    summary = {
        "selection_seed": selection["selection_seed"], "sample_count": 5,
        "measurement": "PSNR of full 512x512 stored 16-bit PNG RGB normalized to [0,1]; no linearization; alpha excluded",
        "formula": "PSNR = -10 log10(mean((original - rerender)^2)); data range 1",
        "infinite_psnr_representation": "psnr_db=null and psnr_display=inf indicate identical pixels",
        "blender_version": bpy.app.version_string, "threshold_db": 40.0,
        "samples": rows, "min_psnr_db": min(finite_psnrs) if finite_psnrs else None,
        "min_psnr_display": f"{min(finite_psnrs):.6f}" if finite_psnrs else "inf",
        "all_above_40_db": all(row["above_40_db"] for row in rows),
    }
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
