"""E4.2 fixed-model sequence metrics and immutable completed-model verification."""

import math
from pathlib import Path

MODELS = ("query_token", "film_conv")
BATCH_SIZE = 8
FRAMES = 96
PAIRS = 95
MODEL_FILES = ("predictions.npy", "per_frame.json", "per_frame.csv", "per_pair.json", "per_pair.csv", "summary.json")


def prediction_spec():
    return {
        "version": "e4_predictions_v1", "scope": "E4.2 predictions and numerical metrics only",
        "models": list(MODELS), "frames": FRAMES, "batch_size": BATCH_SIZE,
        "weights": "original validation-selected EMA; query_token step 40000, film_conv step 22000",
        "prediction": "float32, eval, inference_mode, no autocast; deterministic, TF32 off, auto SDPA",
        "target": "same cached uint8 orbit RGB, training.data.prepare_batch on CUDA at 128px; float32 / 255",
        "psnr": "frozen E1 per_image_psnr; float64 joint RGB MSE, floor 1e-12, cap 120 dB; arithmetic mean per frame",
        "temporal": "float64 after reading unquantized float32 predictions and float32 targets; mean abs((p[t+1]-p[t])-(y[t+1]-y[t])) over RGB pixels, then over 95 pairs",
        "temporal_pairs": PAIRS, "first_pair": [0, 1], "last_pair": [94, 95], "closing_pair_included": False,
        "repeatability": "repeat the first batch once for each newly evaluated model; require bitwise-equal float32 outputs",
        "output": "raw float32 BCHW predictions, per-frame PSNR and per-pair temporal JSON/CSV, summaries and hashes",
        "resume": "verify/reuse complete model artifacts under identical contract; preserve incomplete model directory before retry",
        "video_created": False, "plots_created": False, "E4_complete": False,
    }


def reference_scores(prediction, target):
    """Independent scalar reference for tests: sequence of flat finite RGB frames."""
    if len(prediction) != len(target) or len(prediction) < 2:
        raise ValueError("Expected matching sequences with at least two frames")
    width = len(prediction[0])
    if width == 0:
        raise ValueError("Empty frame")
    for frame in (*prediction, *target):
        if len(frame) != width or any(not math.isfinite(x) or not 0 <= x <= 1 for x in frame):
            raise ValueError("Expected equal-size finite frames in [0,1]")
    psnr = [-10*math.log10(max(math.fsum((p-y)**2 for p, y in zip(a, b))/width, 1e-12))
            for a, b in zip(prediction, target)]
    temporal = [math.fsum(abs((b-a)-(d-c)) for a, b, c, d in
                          zip(prediction[t], prediction[t+1], target[t], target[t+1]))/width
                for t in range(len(prediction)-1)]
    return psnr, temporal


def summarize_scores(frame_rows, pair_rows):
    if len(frame_rows) != FRAMES or len(pair_rows) != PAIRS:
        raise ValueError("Expected exactly 96 frames and 95 adjacent pairs")
    for index, row in enumerate(frame_rows):
        if (row["frame_index"] != index or row["azimuth_degrees"] != index*3.75
                or not math.isfinite(row["psnr_db"]) or not 0 <= row["psnr_db"] <= 120):
            raise ValueError("Invalid per-frame identity/order/PSNR")
    for index, row in enumerate(pair_rows):
        if (row["from_frame"] != index or row["to_frame"] != index+1
                or not math.isfinite(row["temporal_error"]) or not 0 <= row["temporal_error"] <= 2):
            raise ValueError("Invalid pair order or temporal error")
    psnr = [row["psnr_db"] for row in frame_rows]
    temporal = [row["temporal_error"] for row in pair_rows]
    return {"frames": FRAMES, "temporal_pairs": PAIRS,
            "mean_image_psnr_db": math.fsum(psnr)/FRAMES,
            "min_frame_psnr_db": min(psnr), "min_psnr_frame": psnr.index(min(psnr)),
            "max_frame_psnr_db": max(psnr), "max_psnr_frame": psnr.index(max(psnr)),
            "E_temp": math.fsum(temporal)/PAIRS, "max_pair_temporal_error": max(temporal),
            "max_temporal_pair": [temporal.index(max(temporal)), temporal.index(max(temporal))+1],
            "closing_pair_included": False}


def sequence_scores(prediction, target):
    import numpy as np
    from evaluation.metrics import _rgb_pair, per_image_psnr

    prediction64, target64 = _rgb_pair(prediction, target)
    if prediction64.shape[0] != FRAMES:
        raise ValueError("Formal E4 requires 96 frames")
    # Cast BEFORE differencing, so subtraction is evaluated in float64.
    delta = np.diff(prediction64, axis=0) - np.diff(target64, axis=0)
    temporal = np.abs(delta).mean(axis=(1, 2, 3), dtype=np.float64)
    psnr = per_image_psnr(prediction, target)
    frames = [{"frame_index": i, "azimuth_degrees": i*3.75, "psnr_db": float(value)}
              for i, value in enumerate(psnr)]
    pairs = [{"from_frame": i, "to_frame": i+1, "temporal_error": float(value)}
             for i, value in enumerate(temporal)]
    return frames, pairs, summarize_scores(frames, pairs)


def records_match(actual, expected):
    """Permit only float64 last-bit variation; identifiers and schemas remain exact."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(records_match(actual[k], expected[k]) for k in actual)
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(records_match(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, float) and isinstance(expected, float):
        return math.isfinite(actual) and math.isfinite(expected) and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    return type(actual) is type(expected) and actual == expected


def completed_model(directory, contract_sha256, model_name):
    from cache_data import digest, read_json
    directory = Path(directory)
    path = directory / "manifest.json"
    if not path.exists():
        return None
    record = read_json(path)
    if (model_name not in MODELS or record["status"] != "PASS"
            or record["contract_sha256"] != contract_sha256 or record["model"] != model_name
            or set(record["files"]) != set(MODEL_FILES)
            or not record["first_batch_repeated_exact"] or record["primary_forward_calls"] != 12
            or record["repeat_control_forward_calls"] != 1):
        raise ValueError("Completed orbit prediction contract/controls differ")
    for name, expected in record["files"].items():
        if digest(directory / name) != expected:
            raise ValueError("Completed orbit prediction artifact changed: " + name)
    summary = summarize_scores(read_json(directory / "per_frame.json"), read_json(directory / "per_pair.json"))
    if not records_match(summary, record["summary"]) or not records_match(read_json(directory / "summary.json"), summary):
        raise ValueError("Stored orbit metrics disagree")
    return record
