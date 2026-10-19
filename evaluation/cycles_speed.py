"""Fixed Cycles timing selection, integrity checks and outside-Blender analysis."""

import math
import random
import re

from evaluation.speed import sample_statistics, summarize_timing

RESOLUTIONS = (128, 512)
REPEATS = 3
PER_LIGHT_COUNT = 4
THREADS = 2
NETWORK_JOB = "971879"
NETWORK_RESULT_SHA = "71c129b69014b60ec7c4ca16536490d28990857d755bad85ce354545857148ec"
FORMAL_MANIFEST_SHA = "c8aefe94fd02e23f43bfce5ea06c7e6dda2ef7a9a0c8afff609b93b405a23ea7"


def cycles_spec():
    return {
        "version": "e7_cycles_v1", "scope": "E7.2 Cycles timing and comparison; no E4",
        "network_job_id": NETWORK_JOB, "resolutions": list(RESOLUTIONS),
        "primary_comparison": "direct Cycles 128x128 versus network 128x128; equal output dimensions, not identical images to 512-to-128 cached targets",
        "secondary_reference": "Cycles 512x512 at frozen dataset settings; different-resolution production-cost reference, without PNG/downsampling cost",
        "selection": "first four validation IDs of each light count within IDs 0..63; 16 fixed scenes, shared with the network input pool",
        "warmup": "one scene of each light count per resolution; four unmeasured renders",
        "repeats": REPEATS, "order": "shuffle the 16 fixed IDs using Random(4281+repeat_index); same order at both resolutions",
        "timed_renders_per_resolution": 48, "total_render_calls_including_warmup": 104,
        "renderer": "frozen Blender 5.0.1 generator helpers; explicit CUDA GPU only; 128 samples; noise threshold 0.01; denoising on",
        "settings_changes": "only render resolution in a copied settings dict; two fixed CPU threads; persistent data remains disabled",
        "timing": "perf_counter around blocking bpy.ops.render.render(EXEC_DEFAULT, write_still=False); includes in-call scene sync/BVH/render/denoise",
        "excluded": "Blender launch, mesh/scene setup, JSON application/depsgraph update, warmup, PNG encoding/writing and downsampling",
        "preparation": "per-frame JSON application and explicit depsgraph update timed separately, outside primary render time",
        "analysis": "standard Python outside Blender; all samples retained; equal-call means and separate light-count groups",
        "hardware": "same host, exact nvidia-smi device/MIG inventory and driver as network job; native CUDA UUID/memory/count checked before rendering",
        "comparison": "speedup = mean Cycles render seconds * 1000 / mean synchronized network wall milliseconds per image",
        "output": "JSON/CSV/logs only; no images, video, new network forwards, training or downloads",
    }


def select_scenes(records):
    if len(records) != 64 or [r["sample_id"] for r in records] != list(range(64)):
        raise ValueError("Expected validation records 0..63 in canonical order")
    groups = {n: [] for n in range(1, 5)}
    for record in records:
        count = len(record["lights"])
        if record["split"] != "validation" or count not in groups:
            raise ValueError("Invalid validation split/light count")
        groups[count].append(record["sample_id"])
    if any(len(ids) < PER_LIGHT_COUNT for ids in groups.values()):
        raise ValueError("The prescribed first-64 pool lacks four scenes of each light count; do not adapt selection silently")
    return sorted(sample for ids in groups.values() for sample in ids[:PER_LIGHT_COUNT])


def schedules(selected_ids):
    selected_ids = list(selected_ids)
    if len(selected_ids) != 16 or selected_ids != sorted(set(selected_ids)) or any(not 0 <= i < 64 for i in selected_ids):
        raise ValueError("Expected 16 unique ordered validation IDs within 0..63")
    result = []
    for repeat in range(REPEATS):
        order = list(selected_ids)
        random.Random(4281+repeat).shuffle(order)
        result.append(order)
    return result


def check_same_hardware(current, reference, host, expected_host):
    if host != expected_host:
        raise ValueError("Cycles must run on the same host as the network timing")
    for name in ("devices", "parent_gpu_and_driver"):
        if (current[name].get("exit_code") != 0 or reference[name].get("exit_code") != 0
                or current[name]["stdout"] != reference[name]["stdout"]):
            raise ValueError("GPU/MIG inventory or driver differs from network timing")


def check_native_cuda(device, network):
    expected = re.findall(r'MIG-([0-9a-fA-F-]{36})', network["hardware_before"]["devices"]["stdout"])
    if (len(expected) != 1 or device["device_count"] != 1 or device["uuid"].lower() != expected[0].lower()
            or device["total_memory_bytes"] != network["cuda"]["usable_memory_bytes"]):
        raise ValueError("Native CUDA-visible device is not the exact E7.1 MIG allocation")


def verify_network_cases(network):
    expected = {f"{model}/batch_{batch}" for model in ("query_token", "film_conv") for batch in (1, 64)}
    if network["status"] != "PASS" or network["job_id"] != NETWORK_JOB or set(network["cases"]) != expected:
        raise ValueError("Expected the four reviewed network timing cases")
    for name, case in network["cases"].items():
        batch = int(name.rsplit("_", 1)[1])
        if (case["batch_size"] != batch or case["warmup_forwards"] != 20 or case["timed_forwards"] != 100
                or case["output_dtype"] != "float32" or case["output_shape"] != [batch, 3, 128, 128]
                or not case["repeated_output_exact"] or len(case["wall_batch_ms_samples"]) != 100
                or len(case["cuda_batch_ms_samples"]) != 100):
            raise ValueError("Unexpected network timing case")
        expected_summary = summarize_timing(case["wall_batch_ms_samples"], case["cuda_batch_ms_samples"], batch)
        for timer, values in expected_summary.items():
            pairs = ((values, case["summary"][timer]),) if not isinstance(values, dict) else (
                (value, case["summary"][timer][key]) for key, value in values.items())
            if any(not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in pairs):
                raise ValueError("Network raw timing summary differs")


def analyze_records(records, selection):
    counts = {item["sample_id"]: len(item["record"]["lights"]) for item in selection}
    ids = sorted(counts)
    orders = schedules(ids)
    expected = [(resolution, repeat, sample_id) for resolution in RESOLUTIONS
                for repeat, order in enumerate(orders) for sample_id in order]
    actual = [(r["resolution"], r["repeat"], r["sample_id"]) for r in records]
    if actual != expected:
        raise ValueError("Missing, duplicated or reordered Cycles measurements")
    for record in records:
        if (record["light_count"] != counts[record["sample_id"]]
                or not math.isfinite(record["render_seconds"]) or record["render_seconds"] <= 0
                or not math.isfinite(record["preparation_seconds"]) or record["preparation_seconds"] < 0):
            raise ValueError("Invalid Cycles timing record")
    summaries = {}
    for resolution in RESOLUTIONS:
        rows = [r for r in records if r["resolution"] == resolution]
        summaries[str(resolution)] = {
            "unique_scenes": len(ids), "timed_render_calls": len(rows),
            "render_seconds_per_image": sample_statistics(r["render_seconds"] for r in rows),
            "mean_preparation_seconds": math.fsum(r["preparation_seconds"] for r in rows)/len(rows),
            "by_light_count": {str(n): {"unique_scenes": sum(c == n for c in counts.values()),
                                       "render_seconds_per_image": sample_statistics(r["render_seconds"] for r in rows if r["light_count"] == n)}
                               for n in range(1, 5)},
        }
    return summaries


def compare_networks(cycles_summary, network):
    output = {}
    for resolution in RESOLUTIONS:
        seconds = cycles_summary[str(resolution)]["render_seconds_per_image"]["mean"]
        output[str(resolution)] = {
            "comparison_kind": "matched_output_dimensions" if resolution == 128 else "different_resolution_dataset_reference",
            "cycles_mean_seconds_per_image": seconds,
            "network_wall_ms_per_image": {name: case["summary"]["wall_ms_per_image"]["mean"] for name, case in network["cases"].items()},
            "speedup_vs_network_wall": {name: 1000*seconds/case["summary"]["wall_ms_per_image"]["mean"] for name, case in network["cases"].items()},
        }
    return output
