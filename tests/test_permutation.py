"""E6 slot semantics, paired subset metrics and interrupted/corrupt batch recovery."""

import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

from evaluation.permutation import (SCORES, PermutationStore, permutation_spec,
                                    reverse_active_slots, summarize, validate_record)
from cache_data import read_json, write_json

HAS_NUMERIC = all(importlib.util.find_spec(name) is not None for name in ("numpy", "skimage"))
if HAS_NUMERIC:
    import numpy as np
    from evaluation.metrics import per_image_psnr


def fixture(start=0, counts=(1, 2, 3, 4), before=20.0):
    ids = [start+i for i, n in enumerate(counts) if n >= 2]
    return {"contract_sha256": "abc", "model": "query_token", "start": start, "stop": start+len(counts),
            "sample_ids": ids, "light_counts": [n for n in counts if n >= 2],
            "scores": {SCORES[0]: [before]*len(ids), SCORES[1]: [before-1]*len(ids), SCORES[2]: [50.0]*len(ids)},
            "one_light_control": {"count": counts.count(1), "max_abs_difference": 0.0},
            "eligible_prediction_max_abs_difference": 0.1, "evaluation_job_id": "123"}


class PermutationContractTests(unittest.TestCase):
    def test_fixed_pairing_and_precision_contract(self):
        spec = permutation_spec()
        self.assertEqual(spec["split"], "test")
        self.assertEqual(spec["batch_size"], 8)
        self.assertEqual(spec["scores"], list(SCORES))
        self.assertIn("746", spec["eligible"])
        self.assertIn("120", spec["psnr"])

    def test_only_multi_light_rows_are_scored(self):
        record = fixture()
        validate_record(record, "abc", "query_token", 0, 4, [1, 2, 3, 4])
        self.assertEqual(record["sample_ids"], [1, 2, 3])
        self.assertEqual(record["light_counts"], [2, 3, 4])

    def test_identity_scores_control_and_subset_corruption_are_rejected(self):
        for key, value in [("contract_sha256", "other"), ("model", "film_conv"),
                           ("sample_ids", [0, 1, 2]), ("light_counts", [4, 3, 2])]:
            record = fixture()
            record[key] = value
            with self.assertRaises(ValueError):
                validate_record(record, "abc", "query_token", 0, 4, [1, 2, 3, 4])
        for values in ([20], [20, float("nan"), 20], [121, 20, 20]):
            record = fixture()
            record["scores"][SCORES[0]] = values
            with self.assertRaises(ValueError):
                validate_record(record, "abc", "query_token", 0, 4, [1, 2, 3, 4])
        record = fixture()
        record["one_light_control"]["max_abs_difference"] = 1e-3
        with self.assertRaisesRegex(ValueError, "control"):
            validate_record(record, "abc", "query_token", 0, 4, [1, 2, 3, 4])

    def test_aggregation_weights_images_and_excludes_one_light(self):
        first = fixture(0, [1, 2, 3, 4, 2, 3, 4, 2], 20)
        last = fixture(8, [1, 2], 40)
        rows, result = summarize([first, last])
        self.assertEqual([r["sample_id"] for r in rows], [1, 2, 3, 4, 5, 6, 7, 9])
        self.assertEqual(result["overall"]["count"], 8)
        self.assertEqual(result["overall"][SCORES[0]], 22.5)
        self.assertEqual(result["overall"]["delta_ground_truth_psnr_db"], -1)
        self.assertEqual(result["by_light_count"]["2"]["count"], 4)
        self.assertEqual(result["one_light_control"]["count"], 2)

    def test_missing_duplicate_reordered_or_empty_batches_are_rejected(self):
        for records in ([], [fixture(1)], [fixture(), fixture(0)], [fixture(), fixture(5)]):
            with self.assertRaises(ValueError):
                summarize(records)
        with self.assertRaises(ValueError):
            summarize([fixture(0, [1, 1])])


@unittest.skipUnless(HAS_NUMERIC, "Requires existing NumPy and scikit-image")
class PermutationNumericTests(unittest.TestCase):
    def inputs(self):
        values = np.zeros((4, 62), dtype=np.float32)
        values[:, :10] = np.arange(10, dtype=np.float32)/10
        for i, count in enumerate((1, 2, 3, 4)):
            for slot in range(count):
                values[i, 10+13*slot:23+13*slot] = np.asarray([1]+[slot+j/20 for j in range(1, 13)], dtype=np.float32)
        return values

    def test_complete_active_blocks_reverse_for_all_light_counts(self):
        original = self.inputs()
        reversed_values, counts = reverse_active_slots(original)
        np.testing.assert_array_equal(counts, [1, 2, 3, 4])
        np.testing.assert_array_equal(reversed_values[:, :10], original[:, :10])
        for i, n in enumerate(counts):
            slots = original[i, 10:].reshape(4, 13)
            np.testing.assert_array_equal(reversed_values[i, 10:].reshape(4, 13)[:n], slots[:n][::-1])

    def test_reversal_is_an_involution_and_preserves_input_and_empty_slots(self):
        original = self.inputs()
        before = original.copy()
        reversed_values, counts = reverse_active_slots(original)
        restored, _ = reverse_active_slots(reversed_values)
        np.testing.assert_array_equal(restored, original)
        np.testing.assert_array_equal(original, before)
        self.assertFalse(np.shares_memory(original, reversed_values))
        np.testing.assert_array_equal(reversed_values[0], original[0])
        for i, n in enumerate(counts):
            self.assertTrue((reversed_values[i, 10+13*n:] == 0).all())

    def test_nonprefix_flags_and_nonzero_empty_slots_are_rejected(self):
        for column, value in [(10, 0), (23, 0.5), (49, 1), (24, 0.1)]:
            values = self.inputs()
            row = 0 if column == 24 else 1
            values[row, column] = value
            with self.assertRaises(ValueError):
                reverse_active_slots(values)

    def test_wrong_shape_dtype_empty_or_nonfinite_inputs_are_rejected(self):
        for values in (np.zeros((0, 62), np.float32), np.zeros((2, 61), np.float32),
                       self.inputs().astype(np.float64), np.full((1, 62), np.nan, np.float32)):
            with self.assertRaises(ValueError):
                reverse_active_slots(values)

    def test_paired_psnr_uses_float64_mse_and_existing_identity_cap(self):
        truth = np.zeros((2, 3, 2, 2), np.float32)
        before = np.full_like(truth, 0.25)
        changed = before.copy()
        changed[1] = 0.5
        np.testing.assert_allclose(per_image_psnr(before, truth), [12.041199826559248]*2, atol=1e-12)
        np.testing.assert_allclose(per_image_psnr(changed, truth), [12.041199826559248, 6.020599913279624], atol=1e-12)
        np.testing.assert_allclose(per_image_psnr(before, changed), [120, 12.041199826559248], atol=1e-12)

    def test_resume_reuses_commits_retries_uncommitted_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            counts = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
            store = PermutationStore(temporary, "abc", "query_token", counts, (3, 2, 2))
            first = fixture(0, counts[:8])
            saved = store.commit(first, np.full((6, 3, 2, 2), 0.25, np.float32))
            np.save(store.paths(8)[1], np.full((1, 3, 2, 2), 0.75, np.float32))
            restored = PermutationStore(temporary, "abc", "query_token", counts, (3, 2, 2))
            self.assertEqual(restored.load(0, 8), saved)
            self.assertIsNone(restored.load(8, 10))
            last = restored.commit(fixture(8, counts[8:]), np.full((1, 3, 2, 2), 0.5, np.float32))
            np.testing.assert_array_equal(np.load(restored.paths(8)[1]), 0.5)
            self.assertEqual(len(summarize([saved, last])[0]), 7)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                restored.commit(first, np.full((6, 3, 2, 2), 0.25, np.float32))

    def test_committed_metadata_prediction_or_contract_corruption_is_rejected(self):
        for corruption in ("metadata", "prediction", "contract"):
            with tempfile.TemporaryDirectory() as temporary:
                store = PermutationStore(temporary, "abc", "query_token", [1, 2, 3, 4], (3, 2, 2))
                store.commit(fixture(), np.full((3, 3, 2, 2), 0.25, np.float32))
                path, array = store.paths(0)
                if corruption == "metadata":
                    value = read_json(path)
                    value["scores"][SCORES[1]][0] += 1
                    write_json(path, value)
                elif corruption == "prediction":
                    np.save(array, np.full((3, 3, 2, 2), 0.5, np.float32))
                else:
                    store = PermutationStore(temporary, "different", "query_token", [1, 2, 3, 4], (3, 2, 2))
                with self.assertRaises(ValueError):
                    store.load(0, 4)

    def test_invalid_prediction_or_eligibility_cannot_be_committed(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = PermutationStore(temporary, "abc", "query_token", [1, 2, 3, 4], (3, 2, 2))
            for value in (np.zeros((4, 3, 2, 2), np.float32), np.zeros((3, 3, 2, 2), np.float64),
                          np.full((3, 3, 2, 2), np.nan, np.float32), np.full((3, 3, 2, 2), 1.1, np.float32)):
                with self.assertRaises(ValueError):
                    store.commit(fixture(), value)
            bad = copy.deepcopy(fixture())
            bad["sample_ids"][0] = 0
            with self.assertRaises(ValueError):
                store.commit(bad, np.zeros((3, 3, 2, 2), np.float32))


if __name__ == "__main__":
    unittest.main()
