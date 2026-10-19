"""Paired-direction and figure-scale controls; no model training."""

import copy
import importlib.util
import unittest

from optional_artifacts.diagnostics import phase_summary
from optional_artifacts.refiner_evaluation import paired_summary, native_comparison, render_comparison_page, PANEL_X, PANEL_Y


def row(index,base=1.,refined=2.):
    def scores(value):
        p=phase_summary([2.,1.,1.,1.],[1,1,1,1])
        return {"psnr":value,"ssim":value/10,"lpips":1/value,"l1":1/value,
                "residual_profile":{"x":copy.deepcopy(p),"y":copy.deepcopy(p),
                                    "combined":phase_summary([4.,2.,2.,2.],[2,2,2,2])}}
    return {"sample_id":index,"base":scores(base),"refined":scores(refined)}


class RefinerEvaluationTests(unittest.TestCase):
    def test_paired_directions_and_mean(self):
        result=paired_summary([row(0,1,2),row(1,3,2)])
        self.assertEqual(result["base"]["metrics"]["psnr"],2.)
        self.assertEqual(result["metric_delta_refined_minus_base"]["psnr"],0.)
        self.assertEqual(result["per_image_directions"]["psnr"],{"improved":1,"worse":1,"same":0})
        self.assertEqual(result["per_image_directions"]["lpips"],{"improved":1,"worse":1,"same":0})
        self.assertEqual(result["combined_grid_changes"]["boundary_reduction_percent"],0.)

    def test_reject_unordered_or_nonfinite_pairs(self):
        with self.assertRaises(ValueError):paired_summary([row(1)])
        bad=row(0);bad["refined"]["psnr"]=float("nan")
        with self.assertRaises(ValueError):paired_summary([bad])

    def test_five_panel_page_placement(self):
        from PIL import Image
        colors=[(250,0,0),(0,250,0),(0,0,250),(250,250,0),(0,250,250)]
        strip=Image.new("RGB",(640,128))
        for i,color in enumerate(colors):strip.paste(Image.new("RGB",(128,128),color),(i*128,0))
        page=render_comparison_page([strip]*4,[row(i) for i in range(4)],"layout control")
        self.assertEqual(page.size,(1480,1440))
        for y in PANEL_Y:
            for x,color in zip(PANEL_X,colors):self.assertEqual(page.getpixel((x+10,y+10)),color)

    @unittest.skipUnless(importlib.util.find_spec("numpy") is not None,"Existing cluster NumPy required")
    def test_native_panel_order_rgb_and_error_gain(self):
        import numpy as np
        truth=np.empty((128,128,3),np.uint8);truth[:]=[64,128,192]
        out=native_comparison(truth,np.full((3,128,128),.5,np.float32),np.full((3,128,128),.25,np.float32))
        self.assertEqual(out.shape,(128,640,3))
        for i,expected in enumerate(([64,128,192],[128,128,128],[64,64,64],[254,2,255],[1,255,255])):
            self.assertEqual(out[0,i*128].tolist(),expected)


if __name__=="__main__":unittest.main()
