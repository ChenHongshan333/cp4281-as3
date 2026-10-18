"""Fixed E7.1 network timing protocol; timer and summaries require only stdlib."""

import math
import statistics

BATCHES = (1, 64)
WARMUP = 20
REPETITIONS = 100


def speed_spec():
    return {
        "version": "e7_network_v1", "scope": "E7.1 network only; Cycles comparison pending",
        "batch_sizes": list(BATCHES), "warmup_forwards_per_case": WARMUP,
        "timed_forwards_per_case": REPETITIONS, "case_order": "query_token:1,64; film_conv:1,64",
        "inputs": "validation encoded rows 0..63; batch 1 uses row 0; resident float32 CUDA tensors",
        "prediction": "fixed validation-selected EMA; 128x128; eval; inference_mode; float32; no autocast; TF32 off; deterministic; auto SDPA",
        "timer": "each forward separately synchronized before/after; perf_counter wall time and paired CUDA events",
        "primary": "mean synchronized wall milliseconds per image, including Python launch/event/synchronization overhead",
        "secondary": "CUDA-event milliseconds per image; mean/median/p05/p95/min/max/std retained for both timers",
        "normalization": "per-batch milliseconds / batch size; throughput = 1000*batch_size / mean wall batch milliseconds",
        "excluded": "model/checkpoint loading, encoding, H2D/D2H transfers, target/image IO, metrics, disk writes, event initialization and warmup",
        "statistics": "all 100 timed samples retained; linear-interpolated quantiles at (n-1)*q; no outlier removal or fastest-run selection",
        "batch_policy": "fixed 1 and 64; OOM fails without automatic smaller-batch substitution",
        "artifact_policy": "one job-specific directory; never combine timing samples from different allocations",
        "cycles": "not measured here; existing dataset chunk wall time is not isolated Cycles latency",
    }


def sample_statistics(values):
    values = list(values)
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Expected nonempty finite positive timing samples")
    ordered = sorted(values)

    def quantile(q):
        index = (len(ordered)-1)*q
        low, high = math.floor(index), math.ceil(index)
        return ordered[low] + (ordered[high]-ordered[low])*(index-low)

    return {"count": len(values), "mean": math.fsum(values)/len(values),
            "median": statistics.median(values), "p05": quantile(0.05), "p95": quantile(0.95),
            "min": ordered[0], "max": ordered[-1], "std_population": statistics.pstdev(values)}


def summarize_timing(wall_ms, cuda_ms, batch_size):
    wall_ms, cuda_ms = list(wall_ms), list(cuda_ms)
    if type(batch_size) is not int or batch_size < 1 or len(wall_ms) != len(cuda_ms):
        raise ValueError("Expected matching timing arrays and a positive integer batch size")
    wall = sample_statistics(wall_ms)
    return {"wall_ms_per_batch": wall, "cuda_ms_per_batch": sample_statistics(cuda_ms),
            "wall_ms_per_image": sample_statistics([v/batch_size for v in wall_ms]),
            "cuda_ms_per_image": sample_statistics([v/batch_size for v in cuda_ms]),
            "images_per_second_from_mean_wall": 1000*batch_size/wall["mean"]}


def measure_forwards(forward, synchronize, event_factory, clock, warmup=WARMUP, repetitions=REPETITIONS):
    """Callers prepare input/model and enter inference_mode before calling this timer."""
    if any(type(n) is not int or n < 1 for n in (warmup, repetitions)):
        raise ValueError("Positive integer warmup and measurement counts required")
    # CUDA events initialize lazily on first record: prime them outside measurement.
    start, end = event_factory(), event_factory()
    start.record()
    end.record()
    synchronize()
    for _ in range(warmup):
        output = forward()
        del output
    synchronize()
    wall_ms, cuda_ms = [], []
    for _ in range(repetitions):
        synchronize()
        begin = clock()
        start.record()
        output = forward()
        end.record()
        synchronize()
        wall_ms.append(1000*(clock()-begin))
        cuda_ms.append(float(start.elapsed_time(end)))
        del output
    sample_statistics(wall_ms)
    sample_statistics(cuda_ms)
    return {"warmup_forwards": warmup, "timed_forwards": repetitions,
            "wall_batch_ms_samples": wall_ms, "cuda_batch_ms_samples": cuda_ms}


def validate_case(record):
    if (record["batch_size"] not in BATCHES or record["warmup_forwards"] != WARMUP
            or record["timed_forwards"] != REPETITIONS
            or len(record["wall_batch_ms_samples"]) != REPETITIONS
            or len(record["cuda_batch_ms_samples"]) != REPETITIONS):
        raise ValueError("Timing case differs from fixed E7.1 scope")
    expected = summarize_timing(record["wall_batch_ms_samples"], record["cuda_batch_ms_samples"], record["batch_size"])
    if record["summary"] != expected:
        raise ValueError("Timing summary differs from raw samples")
