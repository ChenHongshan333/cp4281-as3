"""Timing units, statistical reporting, warmup exclusion and synchronization order."""

import copy
import unittest

from evaluation.speed import (BATCHES, WARMUP, REPETITIONS, measure_forwards,
                              sample_statistics, speed_spec, summarize_timing, validate_case)


class FakeGPU:
    def __init__(self):
        self.trace = []
        self.calls = self.events = self.ticks = 0
        self.event_ms = 1.25

    def event(self):
        gpu, number = self, self.events
        self.events += 1
        self.trace.append("create" + str(number))

        class Event:
            def record(self):
                gpu.trace.append("event" + str(number))

            def elapsed_time(self, other):
                gpu.trace.append("elapsed")
                return gpu.event_ms

        return Event()

    def synchronize(self):
        self.trace.append("sync")

    def forward(self):
        self.trace.append("forward")
        self.calls += 1
        return object()

    def clock(self):
        self.trace.append("clock")
        value = self.ticks*0.002
        self.ticks += 1
        return value

    def measure(self, **kwargs):
        return measure_forwards(self.forward, self.synchronize, self.event, self.clock, **kwargs)


class SpeedTests(unittest.TestCase):
    def test_fixed_batch_counts_precision_and_scope(self):
        spec = speed_spec()
        self.assertEqual(spec["batch_sizes"], [1, 64])
        self.assertEqual(spec["warmup_forwards_per_case"], 20)
        self.assertEqual(spec["timed_forwards_per_case"], 100)
        self.assertIn("float32", spec["prediction"])
        self.assertIn("Cycles comparison pending", spec["scope"])
        self.assertIn("OOM fails", spec["batch_policy"])

    def test_batch_milliseconds_are_divided_by_images_not_calls_again(self):
        result = summarize_timing([64, 128], [32, 64], 64)
        self.assertEqual(result["wall_ms_per_batch"]["mean"], 96)
        self.assertEqual(result["wall_ms_per_image"]["mean"], 1.5)
        self.assertEqual(result["cuda_ms_per_image"]["mean"], 0.75)
        self.assertAlmostEqual(result["images_per_second_from_mean_wall"], 1000/1.5)

    def test_statistics_keep_all_samples_and_use_declared_quantiles(self):
        values = [4, 1, 3, 2]
        result = sample_statistics(values)
        self.assertEqual(values, [4, 1, 3, 2])
        self.assertEqual(result["mean"], 2.5)
        self.assertEqual(result["median"], 2.5)
        self.assertAlmostEqual(result["p05"], 1.15)
        self.assertAlmostEqual(result["p95"], 3.85)
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["min"], 1)
        self.assertEqual(result["max"], 4)

    def test_nonfinite_nonpositive_mismatched_or_invalid_batches_fail(self):
        for values in ([], [0], [-1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                sample_statistics(values)
        for batch in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                summarize_timing([1], [1], batch)
        with self.assertRaises(ValueError):
            summarize_timing([1, 2], [1], 64)

    def test_warmup_is_excluded_and_default_counts_are_exact(self):
        gpu = FakeGPU()
        result = gpu.measure()
        self.assertEqual(gpu.calls, WARMUP+REPETITIONS)
        self.assertEqual(result["warmup_forwards"], WARMUP)
        self.assertEqual(result["timed_forwards"], REPETITIONS)
        self.assertEqual(len(result["wall_batch_ms_samples"]), 100)
        self.assertEqual(result["cuda_batch_ms_samples"], [1.25]*100)
        for wall in result["wall_batch_ms_samples"]:
            self.assertAlmostEqual(wall, 2.0)

    def test_each_timed_forward_is_bracketed_by_clock_events_and_sync(self):
        gpu = FakeGPU()
        gpu.measure(warmup=2, repetitions=3)
        first_clock = gpu.trace.index("clock")
        measured_trace = gpu.trace[first_clock-1:]
        interval = ["sync", "clock", "event0", "forward", "event1", "sync", "clock", "elapsed"]
        self.assertEqual(measured_trace, interval*3)

    def test_lazy_event_initialization_is_primed_before_warmup(self):
        gpu = FakeGPU()
        gpu.measure(warmup=1, repetitions=1)
        self.assertEqual(gpu.events, 2)
        self.assertEqual(gpu.trace[:7], ["create0", "create1", "event0", "event1", "sync", "forward", "sync"])

    def test_invalid_warmup_or_measurement_counts_fail_before_forward(self):
        for key in ("warmup", "repetitions"):
            for value in (0, -1, 1.5, True):
                gpu = FakeGPU()
                with self.assertRaises(ValueError):
                    gpu.measure(**{key: value})
                self.assertEqual(gpu.calls, 0)

    def test_bad_event_or_wall_clock_measurements_are_rejected(self):
        gpu = FakeGPU()
        gpu.event_ms = float("nan")
        with self.assertRaises(ValueError):
            gpu.measure(warmup=1, repetitions=1)
        gpu = FakeGPU()
        with self.assertRaises(ValueError):
            measure_forwards(gpu.forward, gpu.synchronize, gpu.event, lambda: 0, warmup=1, repetitions=1)

    def test_case_summary_and_sample_count_corruption_is_rejected(self):
        record = {"batch_size": 64, "warmup_forwards": 20, "timed_forwards": 100,
                  "wall_batch_ms_samples": [64.0]*100, "cuda_batch_ms_samples": [32.0]*100}
        record["summary"] = summarize_timing(record["wall_batch_ms_samples"], record["cuda_batch_ms_samples"], 64)
        validate_case(record)
        for key, value in (("batch_size", 32), ("warmup_forwards", 0), ("timed_forwards", 99),
                           ("wall_batch_ms_samples", [64.0]*99)):
            changed = copy.deepcopy(record)
            changed[key] = value
            with self.assertRaises(ValueError):
                validate_case(changed)
        changed = copy.deepcopy(record)
        changed["summary"]["wall_ms_per_image"]["mean"] = 0.1
        with self.assertRaises(ValueError):
            validate_case(changed)

    def test_single_sample_statistics_have_defined_zero_spread(self):
        result = sample_statistics([2.0])
        self.assertEqual(result["std_population"], 0)
        self.assertEqual([result[k] for k in ("mean", "median", "p05", "p95", "min", "max")], [2.0]*6)


if __name__ == "__main__":
    unittest.main()
