"""Independent closed-form temporal tests, numeric precision and artifact integrity."""

import copy
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

from cache_data import digest, write_json
from evaluation.orbit_prediction import MODEL_FILES, completed_model, prediction_spec, records_match, reference_scores, sequence_scores, summarize_scores

HAS_NUMERIC=all(importlib.util.find_spec(name) is not None for name in ("numpy","skimage"))
if HAS_NUMERIC:
    import numpy as np


def rows():
    frames=[{"frame_index":i,"azimuth_degrees":i*3.75,"psnr_db":40.0} for i in range(96)]
    pairs=[{"from_frame":i,"to_frame":i+1,"temporal_error":.1} for i in range(95)]
    return frames,pairs


def completed_fixture(directory):
    frames,pairs=rows()
    summary=summarize_scores(frames,pairs)
    write_json(directory/"per_frame.json",frames)
    write_json(directory/"per_pair.json",pairs)
    write_json(directory/"summary.json",summary)
    for name in ("predictions.npy","per_frame.csv","per_pair.csv"):
        (directory/name).write_bytes(b"fixture payload; actual dtype/shape checked separately in the runner")
    manifest={"status":"PASS","model":"query_token","contract_sha256":"contract",
              "first_batch_repeated_exact":True,"primary_forward_calls":12,"repeat_control_forward_calls":1,
              "summary":summary,"files":{name:digest(directory/name) for name in MODEL_FILES}}
    write_json(directory/"manifest.json",manifest)
    return manifest


class OrbitReferenceTests(unittest.TestCase):
    def test_protocol_has_fixed_weights_batch_and_no_closing_pair_or_video(self):
        spec=prediction_spec()
        self.assertEqual((spec["frames"],spec["batch_size"],spec["temporal_pairs"]),(96,8,95))
        self.assertEqual(spec["first_pair"],[0,1]);self.assertEqual(spec["last_pair"],[94,95])
        self.assertIn("40000",spec["weights"]);self.assertIn("22000",spec["weights"])
        for field in ("closing_pair_included","video_created","plots_created","E4_complete"):
            self.assertFalse(spec[field])

    def test_identical_sequences_have_capped_psnr_and_zero_temporal_error(self):
        target=[[.1,.2,.3],[.8,.7,.6],[.4,.4,.4]]
        psnr,temporal=reference_scores(copy.deepcopy(target),target)
        self.assertEqual(psnr,[120.]*3);self.assertEqual(temporal,[0.,0.])

    def test_constant_spatial_bias_has_nonzero_image_error_but_zero_temporal_error(self):
        target=[[.25,.25],[.5,.5],[.625,.625]]
        prediction=[[x+.125 for x in frame] for frame in target]
        psnr,temporal=reference_scores(prediction,target)
        for value in psnr:self.assertAlmostEqual(value,-20*math.log10(.125),places=12)
        self.assertEqual(temporal,[0.,0.])

    def test_signed_frame_changes_are_subtracted_before_absolute_value(self):
        _,temporal=reference_scores([[.2],[.4],[.3]],[[.3],[.1],[.2]])
        self.assertAlmostEqual(temporal[0],.4,places=12)
        self.assertAlmostEqual(temporal[1],.2,places=12)
        self.assertAlmostEqual(sum(temporal)/2,.3,places=12)

    def test_one_last_frame_error_is_divided_by_95_without_closing_pair(self):
        prediction=[[0.] for _ in range(96)];prediction[-1]=[.5]
        target=[[0.] for _ in range(96)]
        _,temporal=reference_scores(prediction,target)
        self.assertEqual(len(temporal),95)
        self.assertEqual(temporal[:-1],[0.]*94)
        self.assertAlmostEqual(math.fsum(temporal)/95,.5/95,places=15)

    def test_temporal_pixel_average_is_not_sum_or_squared_error(self):
        _,temporal=reference_scores([[0.,0.,0.,0.],[.1,.2,.3,.4]],[[0.]*4,[0.]*4])
        self.assertAlmostEqual(temporal[0],.25,places=15)

    def test_reference_rejects_bad_lengths_ranges_and_nonfinite_values(self):
        for prediction,target in (([],[]),([[0.]],[[0.]]),([[0.],[0.]],[[0.]]),
                                  ([[],[]],[[],[]]),([[0.],[0.,0.]],[[0.],[0.]]),
                                  ([[0.],[1.1]],[[0.],[0.]]),([[0.],[float("nan")]],[[0.],[0.]])):
            with self.assertRaises(ValueError):reference_scores(prediction,target)

    def test_summary_checks_full_frame_and_adjacent_pair_order(self):
        for kind in ("missing_frame","missing_pair","closing_pair","frame_order","pair_order","nan"):
            frames,pairs=rows()
            if kind=="missing_frame":frames.pop()
            elif kind=="missing_pair":pairs.pop()
            elif kind=="closing_pair":pairs[-1].update(from_frame=95,to_frame=0)
            elif kind=="frame_order":frames.reverse()
            elif kind=="pair_order":pairs.reverse()
            else:pairs[0]["temporal_error"]=float("nan")
            with self.assertRaises(ValueError):summarize_scores(frames,pairs)

    def test_summary_equal_weight_means_and_ties_use_first_frame(self):
        frames,pairs=rows()
        frames[1]["psnr_db"]=20.;frames[2]["psnr_db"]=20.
        pairs[-1]["temporal_error"]=.5
        summary=summarize_scores(frames,pairs)
        self.assertAlmostEqual(summary["mean_image_psnr_db"],(40*94+20*2)/96,places=12)
        self.assertAlmostEqual(summary["E_temp"],(.1*94+.5)/95,places=12)
        self.assertEqual(summary["min_psnr_frame"],1)
        self.assertEqual(summary["max_temporal_pair"],[94,95])

    def test_float_tolerance_allows_last_bits_without_relaxing_ids_or_meaningful_scores(self):
        self.assertTrue(records_match({"frame":1,"error":.1},{"frame":1,"error":.1+5e-17}))
        self.assertFalse(records_match({"frame":1},{"frame":1.0}))
        self.assertFalse(records_match([1,2],[2,1]))
        self.assertFalse(records_match({"error":.1},{"error":.100001}))
        self.assertFalse(records_match(float("nan"),float("nan")))

    def test_completed_model_requires_manifest_and_validates_all_file_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            self.assertIsNone(completed_model(directory,"contract","query_token"))
            expected=completed_fixture(directory)
            self.assertEqual(completed_model(directory,"contract","query_token"),expected)
            (directory/"predictions.npy").write_bytes(b"changed")
            with self.assertRaises(ValueError):completed_model(directory,"contract","query_token")

    def test_completed_model_rejects_wrong_contract_controls_model_or_file_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            original=completed_fixture(directory)
            for key,value in (("contract_sha256","wrong"),("first_batch_repeated_exact",False),
                              ("primary_forward_calls",11),("model","film_conv"),("files",{"../bad":"a"*64})):
                changed=copy.deepcopy(original);changed[key]=value
                write_json(directory/"manifest.json",changed)
                with self.assertRaises(ValueError):completed_model(directory,"contract","query_token")


@unittest.skipUnless(HAS_NUMERIC,"Requires existing NumPy/scikit-image; no installation")
class OrbitNumericTests(unittest.TestCase):
    def test_vectorized_scores_match_independent_scalar_reference(self):
        rng=np.random.default_rng(4281)
        p=rng.random((96,3,2,2),dtype=np.float32);y=rng.random((96,3,2,2),dtype=np.float32)
        frame_rows,pair_rows,summary=sequence_scores(p,y)
        psnr,temporal=reference_scores([row.astype(np.float64).ravel().tolist() for row in p],
                                       [row.astype(np.float64).ravel().tolist() for row in y])
        np.testing.assert_allclose([r["psnr_db"] for r in frame_rows],psnr,atol=1e-12,rtol=0)
        np.testing.assert_allclose([r["temporal_error"] for r in pair_rows],temporal,atol=1e-14,rtol=0)
        self.assertAlmostEqual(summary["E_temp"],math.fsum(temporal)/95,places=14)

    def test_identity_and_constant_bias_preserve_zero_temporal_error(self):
        y=np.full((96,3,2,2),.25,dtype=np.float32)
        self.assertEqual(sequence_scores(y,y)[2]["mean_image_psnr_db"],120.)
        self.assertEqual(sequence_scores(y,y)[2]["E_temp"],0.)
        summary=sequence_scores(y+.125,y)[2]
        self.assertAlmostEqual(summary["mean_image_psnr_db"],-20*math.log10(.125),places=12)
        self.assertEqual(summary["E_temp"],0.)

    def test_temporal_difference_uses_signed_changes(self):
        p=np.zeros((96,3,1,1),dtype=np.float64);y=p.copy()
        p[1]=.2;y[1]=-.0
        _,pairs,summary=sequence_scores(p,y)
        self.assertAlmostEqual(pairs[0]["temporal_error"],.2)
        self.assertAlmostEqual(pairs[1]["temporal_error"],.2)
        self.assertAlmostEqual(summary["E_temp"],.4/95)

    def test_last_frame_change_has_only_one_pair(self):
        p=np.zeros((96,3,1,1),dtype=np.float32);y=p.copy();p[-1]=.5
        _,pairs,summary=sequence_scores(p,y)
        self.assertEqual(len(pairs),95)
        self.assertEqual(pairs[-1],{"from_frame":94,"to_frame":95,"temporal_error":.5})
        self.assertAlmostEqual(summary["E_temp"],.5/95,places=15)

    def test_subtraction_casts_to_float64_before_differencing(self):
        p=np.empty((96,3,1,1),dtype=np.float32);y=p.copy()
        p[::2]=.1;p[1::2]=.9;y[::2]=.2;y[1::2]=.3
        expected=abs((float(p[1,0,0,0])-float(p[0,0,0,0]))-(float(y[1,0,0,0])-float(y[0,0,0,0])))
        naive=float(np.abs(np.diff(p,axis=0)-np.diff(y,axis=0)).mean())
        actual=sequence_scores(p,y)[2]["E_temp"]
        self.assertAlmostEqual(actual,expected,places=14)
        self.assertGreater(abs(actual-naive),1e-9)

    def test_invalid_frame_count_shape_dtype_range_and_nan_are_rejected(self):
        valid=np.zeros((96,3,1,1),dtype=np.float32)
        for bad in (valid[:-1],valid[:1],valid.astype(np.uint8),valid[:,:1],valid+1.1,valid+np.nan):
            with self.assertRaises(ValueError):sequence_scores(bad,valid if bad.shape==valid.shape else bad)


if __name__=="__main__":
    unittest.main()
