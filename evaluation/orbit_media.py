"""E4.3 display layout, FFmpeg commands, timing checks and saved-score plot."""

from fractions import Fraction
from functools import lru_cache
import math

FPS, FRAMES = 12, 96
WIDTH, HEIGHT = 1152, 512
CONTENT_TOP = 64
MODEL_LABELS = {"query_token": "Query-token transformer", "film_conv": "FiLM convolutional decoder"}


def media_spec():
    return {
        "version": "e4_media_v1", "scope": "E4.3 saved-prediction plot/video generation only",
        "source_prediction_job": "975301", "frames": FRAMES, "fps": FPS, "duration_seconds": 8,
        "video_dimensions": [WIDTH, HEIGHT], "native_panel_dimensions": [128, 128],
        "panels": ["ground truth", "prediction", "absolute error x4 (clipped)"],
        "display": "frozen E3 native_triptych; uint8 round-half-up; 3x nearest display only; no frame interpolation/closing duplicate",
        "error": "clip(4*abs(float32_prediction - float32_cached_uint8/255),0,1); fixed scale, no per-frame normalization",
        "master": "FFV1 level 3, bgr0 Matroska; decode all 96 RGB frames and require exact source bytes",
        "delivery": "H.264 High / libx264, CRF 16, medium, yuv420p MP4 faststart; full-RGB to limited-range BT.709 matrix, sRGB transfer tag",
        "timing": "12 fps; passthrough timestamps; verify every PTS, frame count and full decode; no audio",
        "plot": "both models' 96 saved frame PSNRs; PNG and SVG, shared axes; no smoothing/re-evaluation",
        "review_frames": list(range(0, 96, 8)), "decoded_delivery_keyframes": [0, 48, 95],
        "model_forward_calls": 0, "model_weights_loaded": False, "cycles_render_started": False,
        "visual_review_complete": False, "E4_complete": False,
    }


def ffmpeg_command(ffmpeg, operation, source=None, destination=None):
    command = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin"]
    if operation == "master":
        return command + ["-n", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
                          "-framerate", str(FPS), "-i", "pipe:0", "-map", "0:v:0", "-an", "-c:v", "ffv1",
                          "-level", "3", "-g", "1", "-pix_fmt", "bgr0", "-threads", "2",
                          "-fps_mode", "passthrough", "-f", "matroska", str(destination)]
    if operation == "delivery":
        return command + ["-n", "-i", str(source), "-map", "0:v:0", "-an", "-vf",
                          "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,setparams=range=limited:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709",
                          "-c:v", "libx264", "-profile:v", "high", "-preset", "medium", "-crf", "16",
                          "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
                          "-color_trc", "iec61966-2-1", "-color_range", "tv", "-threads", "2",
                          "-fps_mode", "passthrough", "-movflags", "+faststart", str(destination)]
    if operation in ("decode_master", "decode_delivery"):
        command += ["-threads", "2", "-i", str(source), "-map", "0:v:0", "-an"]
        if operation == "decode_delivery":
            command += ["-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc"]
        return command + ["-fps_mode", "passthrough", "-threads", "2", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raise ValueError("Unknown media operation")


def probe_command(ffprobe, source):
    return [str(ffprobe), "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_frames",
            "-show_entries", "stream=codec_name,profile,pix_fmt,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,color_space,color_range,color_transfer,color_primaries:format=duration:frame=best_effort_timestamp_time",
            "-of", "json", str(source)]


def validate_probe(probe, delivery=False):
    streams, frames = probe["streams"], probe["frames"]
    if len(streams) != 1:
        raise ValueError("Expected one selected video stream")
    stream = streams[0]
    if ((stream["width"], stream["height"]) != (WIDTH, HEIGHT)
            or stream["codec_name"] != ("h264" if delivery else "ffv1")
            or stream["pix_fmt"] != ("yuv420p" if delivery else "bgr0")
            or int(stream["nb_read_frames"]) != FRAMES or len(frames) != FRAMES
            or Fraction(stream["r_frame_rate"]) != FPS or Fraction(stream["avg_frame_rate"]) != FPS
            or not math.isclose(float(probe["format"]["duration"]), FRAMES/FPS, abs_tol=.002)):
        raise ValueError("Unexpected video dimensions/codec/pixel format/count/rate/duration")
    if delivery and (stream.get("color_space") != "bt709" or stream.get("color_range") != "tv"
                     or stream.get("color_primaries") != "bt709" or stream.get("color_transfer") != "iec61966-2-1"):
        raise ValueError("Delivery color tags differ")
    for index, frame in enumerate(frames):
        timestamp = float(frame["best_effort_timestamp_time"])
        if not math.isfinite(timestamp) or not math.isclose(timestamp, index/FPS, abs_tol=.0011):
            raise ValueError("Video timestamp/order differs; no frame duplication/interpolation is allowed")
    return {"codec": stream["codec_name"], "pixel_format": stream["pix_fmt"], "dimensions": [WIDTH, HEIGHT],
            "frames": len(frames), "fps": FPS, "duration_seconds": float(probe["format"]["duration"]),
            "all_timestamps_checked": True}


@lru_cache(maxsize=8)
def _font(size):
    from PIL import ImageFont
    return ImageFont.load_default(size=size)


def _text(draw, xy, value, size, maximum_width):
    font = _font(size)
    box = draw.textbbox((0, 0), value, font=font)
    if box[2]-box[0] > maximum_width:
        raise ValueError("Orbit video/figure caption exceeds available width")
    draw.text(xy, value, font=font, fill=(24, 24, 24))


def compose_frame(strip, model, step, row, summary):
    from PIL import Image, ImageDraw
    if strip.mode != "RGB" or strip.size != (384, 128) or model not in MODEL_LABELS:
        raise ValueError("Expected native RGB triptych and known model")
    index = row["frame_index"]
    if not 0 <= index < FRAMES or row["azimuth_degrees"] != index*3.75 or not math.isfinite(row["psnr_db"]):
        raise ValueError("Invalid video frame identity/score")
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(canvas)
    title = (f"{MODEL_LABELS[model]} | EMA {step} | Mean PSNR {summary['mean_image_psnr_db']:.3f} dB"
             f" | E_temp {summary['E_temp']:.6f}")
    _text(draw, (16, 6), title, 22, WIDTH-32)
    for x, label in zip((16, 400, 784), ("Ground truth", "Prediction", "Absolute error x4 (clipped)")):
        _text(draw, (x, 38), label, 18, 352)
    canvas.paste(strip.resize((WIDTH, 384), Image.Resampling.NEAREST), (0, CONTENT_TOP))
    _text(draw, (16, 454), f"Frame {index:02d}/95 | Azimuth {row['azimuth_degrees']:.2f} deg | PSNR {row['psnr_db']:.3f} dB", 20, WIDTH-32)
    _text(draw, (16, 486), "128x128 RGB per panel, 3x nearest display | Error fixed x4, clipped | 96 frames at 12 fps", 14, WIDTH-32)
    return canvas


def contact_sheet(strips, rows, model, step):
    from PIL import Image, ImageDraw
    if len(strips) != 12 or [row["frame_index"] for row in rows] != list(range(0, 96, 8)):
        raise ValueError("Expected the twelve predeclared review frames")
    page = Image.new("RGB", (1184, 720), "white")
    draw = ImageDraw.Draw(page)
    _text(draw, (16, 8), f"{MODEL_LABELS[model]} | EMA {step} | Orbit review, 12 sampled views", 22, 1152)
    _text(draw, (16, 40), "Each strip: ground truth | prediction | absolute error x4 (clipped). Native 128x128 panels.", 15, 1152)
    for k, (strip, row) in enumerate(zip(strips, rows)):
        if strip.mode != "RGB" or strip.size != (384, 128):
            raise ValueError("Expected native RGB triptychs")
        x, y = 16+(k%3)*384, 72+(k//3)*156
        _text(draw, (x, y), f"Frame {row['frame_index']:02d} | {row['azimuth_degrees']:.1f} deg | PSNR {row['psnr_db']:.3f} dB", 14, 380)
        page.paste(strip, (x, y+24))
    return page


def save_psnr_plot(frame_rows, summaries, png, svg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if set(frame_rows) != set(MODEL_LABELS) or any(len(rows) != FRAMES for rows in frame_rows.values()):
        raise ValueError("Expected both complete saved PSNR sequences")
    fig, axis = plt.subplots(figsize=(9, 5), dpi=200)
    try:
        fig.subplots_adjust(left=.10, right=.97, bottom=.20, top=.78)
        for model, color in (("query_token", "#1769aa"), ("film_conv", "#d05a11")):
            rows = frame_rows[model]
            axis.plot([row["frame_index"] for row in rows], [row["psnr_db"] for row in rows],
                      color=color, linewidth=1.7, marker=".", markersize=3,
                      label=f"{MODEL_LABELS[model]} (mean {summaries[model]['mean_image_psnr_db']:.3f} dB)")
        axis.set(xlabel="Frame index", ylabel="PSNR (dB)", xlim=(0, 95))
        axis.set_xticks([0, 24, 48, 72, 95])
        axis.grid(True, color="#dddddd", linewidth=.6)
        axis.legend(loc="best", fontsize=9)
        top = axis.secondary_xaxis("top", functions=(lambda x: x*3.75, lambda x: x/3.75))
        top.set_xlabel("Camera azimuth (degrees)")
        top.set_xticks([0, 90, 180, 270, 356.25])
        fig.suptitle("96-frame orbit | fixed two-light test scene 00000001", fontsize=12, y=.98)
        fig.text(.10, .065, f"E_temp over 95 adjacent pairs: query-token {summaries['query_token']['E_temp']:.6f}; FiLM {summaries['film_conv']['E_temp']:.6f}.", fontsize=9)
        fig.text(.10, .025, "Original EMA checkpoints and saved scores from job 975301. No smoothing or new model evaluation.", fontsize=8)
        fig.savefig(png, dpi=200, metadata={"Software": "CP4281 E4 saved-score plot"})
        fig.savefig(svg, metadata={"Date": None})
    finally:
        plt.close(fig)


def _read_frame(stream, count):
    chunks = []
    remaining = count
    while remaining:
        value = stream.read(remaining)
        if not value:
            raise ValueError("Unexpected EOF in decoded video")
        chunks.append(value)
        remaining -= len(value)
    return b"".join(chunks)


def make_videos(ffmpeg, ffprobe, frame_factory, master, delivery, log_directory, label):
    """Encode once, fully decode both outputs; no NumPy, torch or model access."""
    import hashlib
    import json
    from pathlib import Path
    import subprocess
    from PIL import Image, ImageChops, ImageStat

    master, delivery, logs = Path(master), Path(delivery), Path(log_directory)
    if master.exists() or delivery.exists():
        raise FileExistsError("Preserve existing video outputs")
    with (logs / (label+"_encode_master.log")).open("x") as log:
        process = subprocess.Popen(ffmpeg_command(ffmpeg,"master",destination=master),stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        try:
            source_hashes = []
            for image in frame_factory():
                if image.mode != "RGB" or image.size != (WIDTH,HEIGHT) or len(source_hashes) >= FRAMES:
                    raise ValueError("Invalid encoder source frame/count")
                payload = image.tobytes()
                source_hashes.append(hashlib.sha256(payload).hexdigest())
                process.stdin.write(payload)
            process.stdin.close()
            if len(source_hashes) != FRAMES or process.wait(timeout=180) != 0:
                raise RuntimeError("FFV1 master encoding failed")
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
    with (logs / (label+"_encode_delivery.log")).open("x") as log:
        subprocess.run(ffmpeg_command(ffmpeg,"delivery",source=master,destination=delivery),stdout=subprocess.DEVNULL,stderr=log,check=True,timeout=180)
    results = {}
    all_frame_records = {}
    for kind, path in (("master",master),("delivery",delivery)):
        probed = subprocess.run(probe_command(ffprobe,path),capture_output=True,text=True,check=True,timeout=90)
        probe = json.loads(probed.stdout)
        checked = validate_probe(probe,delivery=kind=="delivery")
        (logs / (label+"_"+kind+"_probe.json")).write_text(json.dumps(probe,indent=2)+"\n",encoding="utf-8")
        rows = []
        with (logs / (label+"_decode_"+kind+".log")).open("x") as log:
            process = subprocess.Popen(ffmpeg_command(ffmpeg,"decode_"+kind,source=path),stdout=subprocess.PIPE,stderr=log)
            try:
                for index, expected_image in enumerate(frame_factory()):
                    raw = _read_frame(process.stdout,WIDTH*HEIGHT*3)
                    expected = expected_image.tobytes()
                    expected_sha = hashlib.sha256(expected).hexdigest()
                    if index >= FRAMES or expected_sha != source_hashes[index]:
                        raise ValueError("RGB source frame content/order changed during verification")
                    exact = raw == expected
                    if kind == "master" and not exact:
                        raise ValueError("Lossless master differs from its original RGB canvas")
                    decoded = Image.frombytes("RGB",(WIDTH,HEIGHT),raw)
                    difference = ImageChops.difference(decoded,expected_image)
                    means = ImageStat.Stat(difference).mean
                    row = {"frame_index":index,"source_rgb_sha256":expected_sha,
                           "decoded_rgb_sha256":hashlib.sha256(raw).hexdigest(),"exact_rgb_match":exact,
                           "codec_rgb_mean_abs_code_difference":math.fsum(means)/3,
                           "codec_rgb_max_abs_code_difference":max(upper for lower,upper in difference.getextrema())}
                    rows.append(row)
                    if kind == "delivery" and index in (0,48,95):
                        decoded.save(logs / (label+f"_decoded_{index:03d}.png"),format="PNG")
                if len(rows) != FRAMES or process.stdout.read(1) or process.wait(timeout=90) != 0:
                    raise ValueError("Decoded video has missing/extra frames or decoder error")
            except BaseException:
                if process.poll() is None:
                    process.kill()
                process.wait()
                raise
            finally:
                process.stdout.close()
        results[kind] = {**checked,"decoded_frames":len(rows),"exact_rgb_matches":sum(r["exact_rgb_match"] for r in rows),
                         "codec_rgb_mean_abs_code_difference":math.fsum(r["codec_rgb_mean_abs_code_difference"] for r in rows)/FRAMES,
                         "codec_rgb_max_abs_code_difference":max(r["codec_rgb_max_abs_code_difference"] for r in rows)}
        all_frame_records[kind] = rows
    return {"summary":results,"per_frame_codec_checks":all_frame_records}
