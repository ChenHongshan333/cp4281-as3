"""E7.2 fixed scene selection, exact hardware matching, timing coverage and units."""

import copy
import unittest

from evaluation.cycles_speed import (analyze_records, check_native_cuda, check_same_hardware,
                                     compare_networks, cycles_spec, schedules, select_scenes, verify_network_cases)
from evaluation.speed import summarize_timing


def scene_pool():
    return [{"sample_id": i, "split": "validation", "lights": [None]*(1+i%4)} for i in range(64)]


def selected():
    pool = scene_pool()
    return [{"sample_id": i, "record": pool[i]} for i in select_scenes(pool)]


def raw_records():
    counts = {row["sample_id"]: len(row["record"]["lights"]) for row in selected()}
    return [{"resolution": res, "repeat": repeat, "sample_id": sample_id,
             "light_count": counts[sample_id], "render_seconds": float(counts[sample_id])*(1 if res == 128 else 2),
             "preparation_seconds": 0.1}
            for res in (128, 512) for repeat, order in enumerate(schedules(sorted(counts))) for sample_id in order]


def network_fixture():
    cases = {}
    for model in ("query_token", "film_conv"):
        for batch in (1, 64):
            wall, cuda = [10.0*batch]*100, [9.0*batch]*100
            cases[f"{model}/batch_{batch}"] = {
                "batch_size": batch, "warmup_forwards": 20, "timed_forwards": 100,
                "output_dtype": "float32", "output_shape": [batch, 3, 128, 128], "repeated_output_exact": True,
                "wall_batch_ms_samples": wall, "cuda_batch_ms_samples": cuda,
                "summary": summarize_timing(wall, cuda, batch),
            }
    return {"status": "PASS", "job_id": "971879", "cases": cases}


def hardware_fixture():
    return {"devices": {"exit_code": 0, "stdout": "GPU A\n MIG-3af8eeb1-2643-5f66-94ee-a230095dcb8d"},
            "parent_gpu_and_driver": {"exit_code": 0, "stdout": "GPU A, 580.178.04, 81920 MiB"}}


class CyclesSpeedTests(unittest.TestCase):
    def test_fixed_protocol_has_resolutions_repeats_and_no_E4_or_image_export(self):
        spec = cycles_spec()
        self.assertEqual(spec["resolutions"], [128, 512])
        self.assertEqual(spec["repeats"], 3)
        self.assertEqual(spec["timed_renders_per_resolution"], 48)
        self.assertEqual(spec["total_render_calls_including_warmup"], 104)
        self.assertIn("no E4", spec["scope"])
        self.assertIn("no images", spec["output"])
        self.assertIn("not identical", spec["primary_comparison"])

    def test_selection_uses_first_four_of_each_light_count_without_mutation(self):
        pool = scene_pool()
        before = copy.deepcopy(pool)
        self.assertEqual(select_scenes(pool), list(range(16)))
        self.assertEqual(pool, before)
        self.assertEqual([sum(len(pool[i]["lights"]) == n for i in select_scenes(pool)) for n in range(1, 5)], [4]*4)

    def test_bad_pool_order_split_or_insufficient_groups_is_rejected(self):
        pools = [scene_pool()[:63], list(reversed(scene_pool()))]
        changed = scene_pool()
        changed[0]["split"] = "test"
        pools.append(changed)
        changed = scene_pool()
        for record in changed:
            record["lights"] = [None]
        pools.append(changed)
        for pool in pools:
            with self.assertRaises(ValueError):
                select_scenes(pool)

    def test_schedules_are_deterministic_complete_and_do_not_replace_samples(self):
        ids = list(range(16))
        orders = schedules(ids)
        self.assertEqual(orders, schedules(ids))
        self.assertEqual(ids, list(range(16)))
        self.assertEqual(len(orders), 3)
        for order in orders:
            self.assertEqual(sorted(order), ids)
        self.assertNotEqual(orders[0], orders[1])
        for bad in (ids[:-1], [0]*16, list(reversed(ids))):
            with self.assertRaises(ValueError):
                schedules(bad)

    def test_exact_host_GPU_MIG_and_driver_match_is_required(self):
        reference = hardware_fixture()
        check_same_hardware(copy.deepcopy(reference), reference, "xgph12", "xgph12")
        with self.assertRaises(ValueError):
            check_same_hardware(reference, reference, "xgpg5", "xgph12")
        for field in reference:
            changed = copy.deepcopy(reference)
            changed[field]["stdout"] += " different"
            with self.assertRaises(ValueError):
                check_same_hardware(changed, reference, "xgph12", "xgph12")
        changed = copy.deepcopy(reference)
        changed["devices"]["exit_code"] = 1
        with self.assertRaises(ValueError):
            check_same_hardware(changed, reference, "xgph12", "xgph12")

    def test_native_cuda_UUID_memory_and_single_device_are_checked(self):
        network = {"hardware_before": hardware_fixture(), "cuda": {"usable_memory_bytes": 42144366592}}
        device = {"device_count": 1, "total_memory_bytes": 42144366592, "uuid": "3af8eeb1-2643-5f66-94ee-a230095dcb8d"}
        check_native_cuda(device, network)
        for key, value in (("device_count", 2), ("total_memory_bytes", 80*1024**3), ("uuid", "different")):
            changed = dict(device, **{key: value})
            with self.assertRaises(ValueError):
                check_native_cuda(changed, network)

    def test_network_case_stats_allow_only_last_bit_cross_Python_rounding(self):
        network = network_fixture()
        network["cases"]["query_token/batch_1"]["summary"]["wall_ms_per_image"]["std_population"] += 5e-17
        verify_network_cases(network)

    def test_corrupted_network_statistics_dtype_or_sample_counts_are_rejected(self):
        for key, value in (("output_dtype", "bfloat16"), ("timed_forwards", 99), ("repeated_output_exact", False)):
            network = network_fixture()
            network["cases"]["query_token/batch_1"][key] = value
            with self.assertRaises(ValueError):
                verify_network_cases(network)
        network = network_fixture()
        network["cases"]["film_conv/batch_64"]["summary"]["wall_ms_per_image"]["mean"] = 0.1
        with self.assertRaises(ValueError):
            verify_network_cases(network)

    def test_equal_scene_repeats_and_light_groups_have_correct_coverage_and_means(self):
        result = analyze_records(raw_records(), selected())
        for resolution, mean in (("128", 2.5), ("512", 5.0)):
            case = result[resolution]
            self.assertEqual(case["unique_scenes"], 16)
            self.assertEqual(case["timed_render_calls"], 48)
            self.assertEqual(case["render_seconds_per_image"]["mean"], mean)
            self.assertAlmostEqual(case["mean_preparation_seconds"], 0.1)
            self.assertEqual([case["by_light_count"][str(n)]["render_seconds_per_image"]["count"] for n in range(1, 5)], [12]*4)

    def test_missing_duplicate_or_reordered_render_records_are_rejected(self):
        rows = raw_records()
        bads = [rows[:-1], [rows[0]]+rows, list(reversed(rows))]
        for bad in bads:
            with self.assertRaises(ValueError):
                analyze_records(bad, selected())

    def test_invalid_render_durations_preparation_or_light_counts_are_rejected(self):
        for key, value in (("render_seconds", 0), ("render_seconds", -1), ("render_seconds", float("nan")),
                           ("preparation_seconds", -1), ("light_count", 9)):
            rows = raw_records()
            rows[0][key] = value
            with self.assertRaises(ValueError):
                analyze_records(rows, selected())

    def test_speedup_converts_seconds_to_ms_and_labels_512_reference(self):
        summary = analyze_records(raw_records(), selected())
        comparison = compare_networks(summary, network_fixture())
        self.assertEqual(comparison["128"]["comparison_kind"], "matched_output_dimensions")
        self.assertEqual(comparison["512"]["comparison_kind"], "different_resolution_dataset_reference")
        self.assertEqual(comparison["128"]["speedup_vs_network_wall"]["query_token/batch_1"], 250)
        self.assertEqual(comparison["512"]["speedup_vs_network_wall"]["film_conv/batch_64"], 500)


if __name__ == "__main__":
    unittest.main()
