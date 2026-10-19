"""E4 timing, native panel layout, export commands and saved-score plot tests."""

import copy
import importlib.util
import io
import math
from pathlib import Path
import tempfile
import unittest

from evaluation.orbit_media import (CONTENT_TOP,WIDTH,HEIGHT,_read_frame,compose_frame,contact_sheet,
                                    ffmpeg_command,media_spec,probe_command,save_psnr_plot,validate_probe)

HAS_PIL=importlib.util.find_spec("PIL") is not None
HAS_PLOT=all(importlib.util.find_spec(n) is not None for n in ("numpy","matplotlib","PIL"))


def probe_fixture(delivery=False):
    stream={"width":WIDTH,"height":HEIGHT,"codec_name":"h264" if delivery else "ffv1",
            "pix_fmt":"yuv420p" if delivery else "bgr0","nb_read_frames":"96",
            "r_frame_rate":"12/1","avg_frame_rate":"12/1"}
    if delivery:stream.update(color_space="bt709",color_range="tv",color_primaries="bt709",color_transfer="iec61966-2-1")
    return {"streams":[stream],"format":{"duration":"8.000000"},
            "frames":[{"best_effort_timestamp_time":f"{i/12:.6f}"} for i in range(96)]}


def strip_fixture():
    from PIL import Image
    strip=Image.new("RGB",(384,128))
    for i,color in enumerate(((255,0,0),(0,255,0),(0,0,255))):
        strip.paste(color,(128*i,0,128*(i+1),128))
        strip.putpixel((128*i,0),(255,255,0))
    return strip


class OrbitMediaProtocolTests(unittest.TestCase):
    def test_spec_has_all_frames_fixed_error_scale_and_no_inference(self):
        s=media_spec()
        self.assertEqual((s["frames"],s["fps"],s["duration_seconds"]),(96,12,8))
        self.assertEqual(s["video_dimensions"],[1152,512])
        self.assertEqual(s["review_frames"],list(range(0,96,8)))
        self.assertEqual(s["model_forward_calls"],0)
        self.assertFalse(s["E4_complete"]);self.assertFalse(s["visual_review_complete"])
        self.assertIn("no per-frame normalization",s["error"])

    def test_master_command_is_lossless_rgb_source_without_interpolation_or_cut(self):
        c=ffmpeg_command("ffmpeg","master",destination="a path/master.mkv")
        self.assertEqual(c[c.index("-framerate")+1],"12")
        self.assertEqual(c[c.index("-c:v")+1],"ffv1")
        self.assertEqual(c[c.index("-fps_mode")+1],"passthrough")
        self.assertIn("rgb24",c);self.assertIn("bgr0",c);self.assertIn("1152x512",c)
        self.assertNotIn("-frames:v",c);self.assertNotIn("-r",c)
        self.assertEqual(c[-1],"a path/master.mkv")

    def test_delivery_and_decode_commands_preserve_timing_and_explicit_color_ranges(self):
        c=ffmpeg_command("ffmpeg","delivery",source="master.mkv",destination="out.mp4")
        self.assertEqual(c[c.index("-c:v")+1],"libx264")
        self.assertEqual(c[c.index("-pix_fmt")+1],"yuv420p")
        self.assertEqual(c[c.index("-crf")+1],"16")
        self.assertIn("out_color_matrix=bt709",c[c.index("-vf")+1])
        self.assertIn("setparams=range=limited:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709",c[c.index("-vf")+1])
        self.assertEqual(c[c.index("-fps_mode")+1],"passthrough")
        self.assertNotIn("-frames:v",c)
        self.assertIn("scale=in_color_matrix=bt709:in_range=tv:out_range=pc",ffmpeg_command("ffmpeg","decode_delivery",source="out.mp4"))
        self.assertNotIn("-vf",ffmpeg_command("ffmpeg","decode_master",source="master.mkv"))
        self.assertIn("-count_frames",probe_command("ffprobe","out.mp4"))
        with self.assertRaises(ValueError):ffmpeg_command("ffmpeg","unknown")

    def test_probe_accepts_exact_and_matroska_millisecond_timestamps(self):
        self.assertEqual(validate_probe(probe_fixture())["frames"],96)
        self.assertEqual(validate_probe(probe_fixture(True),True)["fps"],12)
        p=probe_fixture()
        p["frames"]=[{"best_effort_timestamp_time":f"{i/12:.3f}"} for i in range(96)]
        validate_probe(p)

    def test_probe_rejects_dimensions_counts_rate_duration_and_wrong_codec(self):
        for key,value in (("width",384),("height",513),("nb_read_frames","95"),("avg_frame_rate","24/1"),("codec_name","mpeg4")):
            p=probe_fixture();p["streams"][0][key]=value
            with self.assertRaises(ValueError):validate_probe(p)
        p=probe_fixture();p["format"]["duration"]="8.1"
        with self.assertRaises(ValueError):validate_probe(p)

    def test_probe_rejects_missing_duplicate_reversed_pts_and_wrong_color_tags(self):
        for mode in ("missing","duplicate","reverse","color"):
            p=probe_fixture(True)
            if mode=="missing":p["frames"].pop()
            elif mode=="duplicate":p["frames"][48]=copy.deepcopy(p["frames"][47])
            elif mode=="reverse":p["frames"].reverse()
            else:p["streams"][0]["color_space"]="smpte170m"
            with self.assertRaises(ValueError):validate_probe(p,True)

    def test_raw_reader_accumulates_partial_reads_and_rejects_eof(self):
        class Partial(io.BytesIO):
            def read(self,n):return super().read(min(3,n))
        self.assertEqual(_read_frame(Partial(b"abcdefg"),7),b"abcdefg")
        with self.assertRaises(ValueError):_read_frame(io.BytesIO(b"abc"),4)


@unittest.skipUnless(HAS_PIL,"Requires existing Pillow")
class OrbitMediaLayoutTests(unittest.TestCase):
    def test_video_content_is_exact_threefold_nearest_without_crop_or_flip(self):
        from PIL import Image
        strip=strip_fixture()
        summary={"mean_image_psnr_db":120.,"E_temp":.123456}
        for model,step in (("query_token",40000),("film_conv",22000)):
            for i in (0,48,95):
                row={"frame_index":i,"azimuth_degrees":i*3.75,"psnr_db":120.}
                image=compose_frame(strip,model,step,row,summary)
                self.assertEqual(image.size,(WIDTH,HEIGHT))
                expected=strip.resize((WIDTH,384),Image.Resampling.NEAREST)
                self.assertEqual(image.crop((0,CONTENT_TOP,WIDTH,CONTENT_TOP+384)).tobytes(),expected.tobytes())

    def test_contact_sheet_keeps_fixed_ids_and_native_triptych_pixels(self):
        strips=[strip_fixture() for _ in range(12)]
        rows=[{"frame_index":i,"azimuth_degrees":i*3.75,"psnr_db":40.} for i in range(0,96,8)]
        image=contact_sheet(strips,rows,"query_token",40000)
        self.assertEqual(image.size,(1184,720))
        for k,strip in enumerate(strips):
            x,y=16+(k%3)*384,96+(k//3)*156
            self.assertEqual(image.crop((x,y,x+384,y+128)).tobytes(),strip.tobytes())
        with self.assertRaises(ValueError):contact_sheet(strips,list(reversed(rows)),"query_token",40000)

    def test_invalid_native_panel_dimensions_and_frame_identity_are_rejected(self):
        from PIL import Image
        row={"frame_index":95,"azimuth_degrees":356.25,"psnr_db":40.}
        summary={"mean_image_psnr_db":40.,"E_temp":.01}
        with self.assertRaises(ValueError):compose_frame(Image.new("RGB",(128,128)),"query_token",40000,row,summary)
        row["azimuth_degrees"]=360
        with self.assertRaises(ValueError):compose_frame(strip_fixture(),"query_token",40000,row,summary)


@unittest.skipUnless(HAS_PLOT,"Requires existing NumPy/matplotlib/Pillow")
class OrbitMediaPlotTests(unittest.TestCase):
    def test_saved_score_plot_exports_png_and_vector_svg(self):
        from PIL import Image
        rows={name:[{"frame_index":i,"psnr_db":offset+math.sin(i/10)} for i in range(96)] for name,offset in (("query_token",40),("film_conv",33))}
        summaries={name:{"mean_image_psnr_db":offset,"E_temp":.01} for name,offset in (("query_token",40),("film_conv",33))}
        with tempfile.TemporaryDirectory() as temp:
            png,svg=Path(temp)/"synthetic_plot.png",Path(temp)/"synthetic_plot.svg"
            save_psnr_plot(rows,summaries,png,svg)
            with Image.open(png) as im:self.assertEqual(im.size,(1800,1000))
            self.assertIn("<svg",svg.read_text())


if __name__=="__main__":
    unittest.main()
