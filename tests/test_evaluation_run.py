"""Baseline geometry, equal-image aggregation and resumable score/prediction commits."""

import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from evaluation.run_protocol import aggregate_records, validate_batch

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_NUMPY:
    import numpy as np
    from cache_data import digest, json_digest, read_json, write_json
    from evaluation.artifacts import PhaseStore
    from evaluation.baselines import mean_training_image, nearest_training_rows


def batch(start, lights, psnr):
    return {"contract_sha256": "abc", "predictor": "query_token", "split": "test",
            "start": start, "stop": start+len(lights), "sample_ids": list(range(start, start+len(lights))),
            "light_counts": lights, "metrics": {"psnr": psnr, "ssim": [0.5]*len(lights), "lpips": [0.2]*len(lights)}}


class ScoreContractTests(unittest.TestCase):
    def test_valid_batch_preserves_ids_and_groups(self):
        record = batch(8, [1, 4], [20.0, 30.0])
        validate_batch(record, "abc", "query_token", "test", 8, 10, [1, 4])

    def test_wrong_contract_split_ids_or_groups_are_rejected(self):
        record = batch(0, [1, 2], [20.0, 30.0])
        for key, value in (("contract_sha256", "other"), ("split", "ood"),
                           ("sample_ids", [1, 0]), ("light_counts", [2, 1])):
            changed = copy.deepcopy(record)
            changed[key] = value
            with self.assertRaises(ValueError):
                validate_batch(changed, "abc", "query_token", "test", 0, 2, [1, 2])

    def test_missing_or_nonfinite_score_rows_are_rejected(self):
        for values in ([1.0], [1.0, float("nan")], [1.0, float("inf")]):
            record = batch(0, [1, 2], [20.0, 30.0])
            record["metrics"]["lpips"] = values
            with self.assertRaises(ValueError):
                validate_batch(record, "abc", "query_token", "test", 0, 2, [1, 2])

    def test_unequal_batches_and_groups_keep_equal_image_weights(self):
        result = aggregate_records([batch(0, [1]*8, [10.0]*8), batch(8, [2]*2, [30.0]*2)])
        self.assertEqual(result["overall"]["count"], 10)
        self.assertEqual(result["overall"]["psnr"], 14.0)
        self.assertEqual(result["by_light_count"]["1"]["count"], 8)
        self.assertEqual(result["by_light_count"]["2"]["psnr"], 30.0)

    def test_empty_group_has_no_fabricated_metric(self):
        group = aggregate_records([batch(0, [1], [10.0])])["by_light_count"]["4"]
        self.assertEqual(group, dict(count=0, psnr=None, ssim=None, lpips=None))

    def test_duplicate_or_missing_sample_rows_are_rejected(self):
        for next_start in (0, 2):
            with self.assertRaises(ValueError):
                aggregate_records([batch(0, [1], [10.0]), batch(next_start, [1], [20.0])])


@unittest.skipUnless(HAS_NUMPY, "Requires existing NumPy")
class BaselineAndArtifactTests(unittest.TestCase):
    def test_exact_training_mean_and_no_source_mutation(self):
        images = np.asarray([[[[0, 64, 255]]], [[[255, 128, 0]]]], dtype=np.uint8)
        before = images.copy()
        expected = np.asarray([0.5, 96/255, 0.5], dtype=np.float32).reshape(3, 1, 1)
        np.testing.assert_array_equal(mean_training_image(images, block_size=1), expected)
        np.testing.assert_array_equal(images, before)

    def test_nearest_matches_direct_geometry_and_lowest_id_ties_across_blocks(self):
        training = np.zeros((5, 62), dtype=np.float32)
        training[:, 0] = [-1, 1, 1, 4, 2]
        queries = np.zeros((3, 62), dtype=np.float32)
        queries[:, 0] = [0, 1, 3]
        for block in (1, 2, 5):
            indices, distances = nearest_training_rows(training, queries, query_block=2, train_block=block)
            np.testing.assert_array_equal(indices, [0, 1, 3])
            np.testing.assert_array_equal(distances, [1.0, 0.0, 1.0])

    def test_near_duplicate_distance_does_not_use_cancelling_norm_dot_formula(self):
        training = np.full((2, 62), 0.5, dtype=np.float64)
        training[:, -1] += [4e-10, 1e-10]
        query = np.full((1, 62), 0.5, dtype=np.float64)
        query[0, -1] += 1.1e-10
        indices, _ = nearest_training_rows(training, query, train_block=1)
        self.assertEqual(indices.tolist(), [1])

    def test_invalid_baseline_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            mean_training_image(np.zeros((2, 2, 2, 3), dtype=np.float32))
        for bad in (np.zeros((0, 62)), np.zeros((2, 61)), np.full((2, 62), np.nan)):
            with self.assertRaises(ValueError):
                nearest_training_rows(np.zeros((2, 62)), bad)

    def test_resume_committed_predictions_retry_uncommitted_and_finish_once(self):
        with tempfile.TemporaryDirectory() as temp:
            counts = [1]*8 + [2]*2
            first = np.full((8, 3, 2, 2), 0.25, dtype=np.float32)
            store = PhaseStore(temp, "abc", "query_token", "test", counts, True, (3, 2, 2))
            store.commit(0, 8, first, batch(0, counts[:8], [10.0]*8)["metrics"], "1")
            store.predictions[8:] = 0.75  # Simulate unfinished work without a score commit.
            store.predictions.flush()
            store.close()
            store = PhaseStore(temp, "abc", "query_token", "test", counts, True, (3, 2, 2))
            one = store.load(0, 8)
            self.assertIsNone(store.load(8, 10))
            two = store.commit(8, 10, np.full((2, 3, 2, 2), 0.5, dtype=np.float32),
                               batch(8, counts[8:], [30.0]*2)["metrics"], "2")
            manifest = store.finish([one, two])
            self.assertEqual(manifest["summary"]["overall"]["psnr"], 14.0)
            with self.assertRaises(ValueError):
                store.commit(0, 8, first, one["metrics"], "3")
            store.close()
            store = PhaseStore(temp, "abc", "query_token", "test", counts, True, (3, 2, 2))
            self.assertEqual(store.finish([store.load(0, 8), store.load(8, 10)]), manifest)
            np.testing.assert_array_equal(store.predictions[8:], 0.5)
            store.close()

    def test_changed_contract_or_corrupted_score_commit_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            store = PhaseStore(temp, "abc", "query_token", "test", [1], False, (3, 2, 2))
            record = store.commit(0, 1, np.zeros((1, 3, 2, 2), dtype=np.float32), batch(0, [1], [10.0])["metrics"], "1")
            with self.assertRaises(ValueError):
                PhaseStore(temp, "different", "query_token", "test", [1], False, (3, 2, 2))
            record["metrics"]["psnr"][0] = 20.0
            write_json(store.path(0), record)
            with self.assertRaisesRegex(ValueError, "checksum"):
                store.load(0, 1)
            store.close()

    def test_corrupt_committed_prediction_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            store = PhaseStore(temp, "abc", "query_token", "test", [1], True, (3, 2, 2))
            store.commit(0, 1, np.zeros((1, 3, 2, 2), dtype=np.float32), batch(0, [1], [10.0])["metrics"], "1")
            store.predictions[0, 0, 0, 0] = 1.0
            store.predictions.flush()
            with self.assertRaisesRegex(ValueError, "prediction"):
                store.load(0, 1)
            store.close()

    @unittest.skipUnless(HAS_TORCH, "Requires existing torch")
    def test_test_cache_loader_preserves_rows_and_rejects_corrupt_payload(self):
        from evaluation import data
        from encoding import encoding_spec
        from preprocessing import preprocessing_spec
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(data, "COUNTS", {"test": 2}):
            root = Path(temp)
            (root / "test").mkdir()
            images = np.zeros((2, 128, 128, 3), dtype=np.uint8)
            images[1, 0, 0] = [10, 20, 30]
            inputs = np.zeros((2, 62), dtype=np.float32)
            inputs[:, 10] = 1
            inputs[1, 23] = 1
            np.save(root / "test/images.npy", images)
            np.save(root / "test/inputs.npy", inputs)
            write_json(root / "test/sources.json", [{"sample_id": 0}, {"sample_id": 1}])
            contract = {"counts": {"test": 2}, "encoding": encoding_spec(), "preprocessing": preprocessing_spec(),
                        "formal_manifest_sha256": "c8aefe94fd02e23f43bfce5ea06c7e6dda2ef7a9a0c8afff609b93b405a23ea7"}
            hashes = {name: digest(root / "test" / name) for name in ("images.npy", "inputs.npy", "sources.json")}
            write_json(root / "contract.json", contract)
            write_json(root / "manifest.json", {"status": "PASS", "contract": contract, "splits": {"test": {"cache_sha256": hashes}}})
            write_json(root / "test/manifest.json", {"status": "complete", "split": "test", "count": 2,
                       "contract_sha256": json_digest(contract), "sha256": hashes})
            split = data.EvaluationSplit(root, "test")
            self.assertEqual(split.light_counts.tolist(), [1, 2])
            _, target = split.batch([1], "cpu")
            np.testing.assert_allclose(target.numpy()[0, :, 0, 0], np.asarray([10, 20, 30])/255, rtol=1e-7)
            split.close()
            with (root / "test/images.npy").open("r+b") as handle:
                handle.seek(-1, 2)
                handle.write(b"\x01")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                data.EvaluationSplit(root, "test")


if __name__ == "__main__":
    unittest.main()
