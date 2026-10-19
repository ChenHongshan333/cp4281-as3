"""E4.3 CPU-only exports from committed orbit predictions; no torch/model imports."""

from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("MPLBACKEND","Agg")
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"outputs/orbit/.mplconfig_media"))

REPORT_SHA = "818da602078eb8c7c3fc666724f343fd9ebd81871fce57b3e16f1352320ebfb2"
REVIEW_SHA = "3f625c87aba5ccb06fe7ed0e922b00cfd363f8f4ced3d3a42348ec4860f33041"
QUALITATIVE_SHA = "463d6e406dd84be0bcee888a8851e68dff43a1b094ffff7fd6595f9171580d02"
SOURCES = ("evaluation/orbit_media.py","cluster/make_orbit_media.py","tests/test_orbit_media.py")


def preflight_tools():
    tools = {}
    for name in ("ffmpeg","ffprobe"):
        path = shutil.which(name)
        if path is None:
            raise FileNotFoundError("Required existing tool unavailable: "+name+"; no automatic installation")
        result = subprocess.run([path,"-version"],capture_output=True,text=True,check=True,timeout=15)
        tools[name] = {"path":path,"version":result.stdout.splitlines()[0]}
    for encoder,pixel in (("ffv1","bgr0"),("libx264","yuv420p")):
        result = subprocess.run([tools["ffmpeg"]["path"],"-hide_banner","-h","encoder="+encoder],capture_output=True,text=True,check=True,timeout=15)
        if "Encoder "+encoder not in result.stdout or pixel not in result.stdout:
            raise RuntimeError("Existing FFmpeg lacks required encoder/pixel format: "+encoder)
        tools[encoder] = {"pixel_format_required":pixel,"available":True}
    return tools


def run(result):
    import fcntl
    import numpy as np
    from PIL import Image
    from cache_data import digest,json_digest,read_json,write_json
    from evaluation.orbit_media import contact_sheet,compose_frame,make_videos,media_spec,save_psnr_plot
    from evaluation.orbit_prediction import MODELS,completed_model,records_match
    from evaluation.qualitative import native_triptych

    if "torch" in sys.modules or "bpy" in sys.modules:
        raise RuntimeError("Media generation must not import torch or Blender")
    result["tools"] = preflight_tools()
    versions = {name:metadata.version(name) for name in ("numpy","Pillow","matplotlib")}
    if versions != {"numpy":"2.1.2","Pillow":"11.0.0","matplotlib":"3.9.0"}:
        raise ValueError("Media environment differs from the existing validated vipe image stack")
    output = ROOT/"outputs/orbit"/("e4_media_"+result["job_id"])
    output.mkdir(parents=True,exist_ok=True)
    if not output.resolve().is_relative_to(ROOT/"outputs/orbit"):
        raise ValueError("Media output must remain in the project orbit directory")
    predictions_dir = ROOT/"outputs/orbit/e4_predictions_v1"
    truth_dir = ROOT/"outputs/orbit/e4_v1"
    protected = {}

    def protect(path,expected=None):
        checksum = digest(path)
        name = path.relative_to(ROOT).as_posix()
        if (expected is not None and checksum != expected) or (name in protected and checksum != protected[name]):
            raise ValueError("Pinned/protected media input differs: "+name)
        protected[name] = checksum
        return checksum

    def save_png(image,path):
        if path.exists():
            raise FileExistsError("Preserve existing exported image: "+str(path))
        image.save(path,format="PNG")
        with Image.open(path) as loaded:
            loaded.load()
            if loaded.mode != image.mode or loaded.size != image.size or loaded.tobytes() != image.tobytes():
                raise ValueError("Export PNG round-trip differs")

    with ExitStack() as stack:
        for path,mode,kind in ((output/".run.lock","a",fcntl.LOCK_EX),
                              (predictions_dir/".run.lock","r",fcntl.LOCK_SH),
                              (truth_dir/".render.lock","r",fcntl.LOCK_SH)):
            lock = stack.enter_context(path.open(mode))
            fcntl.flock(lock,kind|fcntl.LOCK_NB)
        if any(p.name != ".run.lock" for p in output.iterdir()):
            raise ValueError("Job-specific media output exists; preserve it")
        if shutil.disk_usage(output).free < 512*1024**2:
            raise OSError("Require 512 MiB filesystem headroom for masters/exports (not a quota check)")
        report_path = ROOT/"report/orbit_predictions_975301.reported.json"
        protect(report_path,REPORT_SHA)
        reported = read_json(report_path)
        review_path = ROOT/"report/orbit_predictions_975301.review.json"
        protect(review_path,REVIEW_SHA)
        review = read_json(review_path)
        if reported["status"] != "PASS" or reported["job_id"] != "975301" or not reported["numerical_evaluation_complete"] or review["status"] != "PASS":
            raise ValueError("Expected reviewed numerical orbit evaluation")
        for name,checksum in reported["source_sha256"].items():
            protect(ROOT/name,checksum)
        protect(ROOT/"evaluation/qualitative.py",QUALITATIVE_SHA)
        protect(predictions_dir/"manifest.json",reported["manifest_sha256"])
        prediction_manifest = read_json(predictions_dir/"manifest.json")
        if prediction_manifest["status"] != "PASS" or prediction_manifest["contract_sha256"] != reported["contract_sha256"]:
            raise ValueError("Prediction manifest differs")
        for name,checksum in prediction_manifest["files"].items():
            protect(predictions_dir/name,checksum)
        prediction_contract = read_json(predictions_dir/"contract.json")
        if json_digest(prediction_contract) != reported["contract_sha256"]:
            raise ValueError("Prediction contract differs")
        for name,checksum in prediction_contract["protected_sha256"].items():
            protect(ROOT/name,checksum)
        protect(truth_dir/"manifest.json",prediction_contract["ground_truth_manifest_sha256"])
        truth_manifest = read_json(truth_dir/"manifest.json")
        if truth_manifest["contract_sha256"] != reported["ground_truth_contract_sha256"]:
            raise ValueError("Ground-truth manifest differs")
        for name,checksum in truth_manifest["files"].items():
            protect(truth_dir/name,checksum)
        for filename,checksum in reported["ground_truth_cache_sha256"].items():
            protect(truth_dir/"cache128"/filename,checksum)
        images = np.load(truth_dir/"cache128/images.npy",mmap_mode="r",allow_pickle=False)
        stack.callback(images._mmap.close)
        if images.shape != (96,128,128,3) or images.dtype != np.uint8:
            raise ValueError("Expected the completed orbit truth cache")
        frame_rows,pair_rows,summaries,predictions = {},{},{},{}
        for name in MODELS:
            directory = predictions_dir/name
            saved = completed_model(directory,reported["contract_sha256"],name)
            if saved is None or not records_match(saved["summary"],reported["models"][name]["summary"]):
                raise ValueError("Saved model metrics do not match the reviewed numerical evaluation")
            protect(directory/"manifest.json",reported["models"][name]["manifest_sha256"])
            protect(directory/"predictions.npy",reported["models"][name]["predictions_sha256"])
            prediction = np.load(directory/"predictions.npy",mmap_mode="r",allow_pickle=False)
            stack.callback(prediction._mmap.close)
            if prediction.shape != (96,3,128,128) or prediction.dtype != np.float32 or not np.isfinite(prediction).all() or prediction.min()<0 or prediction.max()>1:
                raise ValueError("Invalid raw float32 orbit predictions")
            frame_rows[name] = read_json(directory/"per_frame.json")
            pair_rows[name] = read_json(directory/"per_pair.json")
            for filename,rows in (("per_frame.csv",frame_rows[name]),("per_pair.csv",pair_rows[name])):
                with (directory/filename).open(newline="",encoding="utf-8") as stream:
                    csv_rows = list(csv.DictReader(stream))
                if len(csv_rows) != len(rows) or any({k:str(v) for k,v in row.items()} != csv_row for row,csv_row in zip(rows,csv_rows)):
                    raise ValueError("Original CSV and JSON metric rows disagree")
            summaries[name],predictions[name] = saved["summary"],prediction
        sources = {name:protect(ROOT/name) for name in SOURCES}
        contract = {"media_spec":media_spec(),"source_sha256":sources,"versions":versions,"tools":result["tools"],
                    "prediction_contract_sha256":reported["contract_sha256"],"prediction_manifest_sha256":reported["manifest_sha256"],
                    "checkpoint_identities":reported["checkpoint_identities"],"summaries":summaries,"protected_sha256":dict(protected)}
        write_json(output/"contract.json",contract)
        contract_sha = json_digest(contract)
        result.update(media_spec=media_spec(),source_sha256=sources,versions=versions,contract_sha256=contract_sha,
                      source_prediction_contract_sha256=reported["contract_sha256"],checkpoint_identities=reported["checkpoint_identities"],
                      output_directory=str(output),models={})
        for name in MODELS:
            step = reported["checkpoint_identities"][name]["step"]

            def native(index):
                return Image.fromarray(native_triptych(images[index],predictions[name][index]),mode="RGB")

            def frames():
                for i in range(96):
                    yield compose_frame(native(i),name,step,frame_rows[name][i],summaries[name])

            master,delivery = output/(name+"_master.mkv"),output/(name+"_orbit.mp4")
            print("Encoding and fully decoding",name,flush=True)
            checked = make_videos(result["tools"]["ffmpeg"]["path"],result["tools"]["ffprobe"]["path"],frames,master,delivery,output,name)
            write_json(output/(name+"_codec_checks.json"),checked)
            selected = list(range(0,96,8))
            sheet = contact_sheet([native(i) for i in selected],[frame_rows[name][i] for i in selected],name,step)
            save_png(sheet,output/(name+"_contact_sheet.png"))
            result["models"][name] = {"EMA_step":step,"scores":summaries[name],"videos":checked["summary"],
                                      "delivery_video":delivery.name,"master_video":master.name,
                                      "delivery_bytes":delivery.stat().st_size,"master_bytes":master.stat().st_size}
        save_psnr_plot(frame_rows,summaries,output/"orbit_psnr.png",output/"orbit_psnr.svg")
        with Image.open(output/"orbit_psnr.png") as plot:
            plot.load()
            if plot.size != (1800,1000) or plot.mode not in ("RGB","RGBA"):
                raise ValueError("Unexpected PSNR plot dimensions/mode")
        for filename,records in (("per_frame_psnr.csv",frame_rows),("per_pair_temporal.csv",pair_rows)):
            with (output/filename).open("x",newline="",encoding="utf-8") as stream:
                first = records[MODELS[0]][0]
                writer = csv.DictWriter(stream,fieldnames=["model","EMA_step",*first])
                writer.writeheader()
                for name in MODELS:
                    for row in records[name]:
                        writer.writerow({"model":name,"EMA_step":reported["checkpoint_identities"][name]["step"],**row})
        summary = {"status":"PASS","media_generation_complete":True,"E4_complete":False,"visual_review_complete":False,
                   "source_prediction_job":"975301","media_spec":media_spec(),"models":result["models"]}
        write_json(output/"summary.json",summary)
        (output/"DELIVERY_README.txt").write_text(
            "CP4281 Assignment 3 - E4 orbit artifacts\n\n"
            "Submit the two *_orbit.mp4 videos with the final report.\n"
            "Each video has 96 frames at 12 fps (8 seconds), with ground truth, prediction and absolute error x4.\n"
            "Panels originate at 128x128 RGB and use 3x nearest display zoom. Error is clipped to [0,1] at a fixed x4 gain.\n"
            "MP4 is a compressed YUV420p delivery copy; lossless RGB FFV1 masters remain on the cluster.\n"
            "PSNR PNG/SVG and CSVs use the original unquantized prediction scores from job 975301.\n"
            "Codec pixel-difference checks describe video compression, not model evaluation metrics.\n"
            "Contact sheets and decoded keyframes are for review; no raw dataset PNGs are included.\n",
            encoding="utf-8")
        for name,checksum in protected.items():
            if digest(ROOT/name) != checksum:
                raise ValueError("Protected media input changed: "+name)
        if "torch" in sys.modules or "bpy" in sys.modules:
            raise ValueError("Unexpected model/Blender import during CPU media export")
        review_names = ["orbit_psnr.png","orbit_psnr.svg","per_frame_psnr.csv","per_pair_temporal.csv","summary.json","DELIVERY_README.txt"]
        for name in MODELS:
            review_names.extend([name+"_orbit.mp4",name+"_contact_sheet.png",name+"_codec_checks.json"])
            review_names.extend(name+f"_decoded_{i:03d}.png" for i in (0,48,95))
        review_manifest = {"status":"PASS","contract_sha256":contract_sha,"files":{name:digest(output/name) for name in review_names},
                           "remote_only_masters":{name+"_master.mkv":digest(output/(name+"_master.mkv")) for name in MODELS}}
        write_json(output/"review_manifest.json",review_manifest)
        bundle = output/"review_bundle.zip"
        with zipfile.ZipFile(bundle,"x",compression=zipfile.ZIP_DEFLATED) as archive:
            for name in (*review_names,"review_manifest.json"):
                archive.write(output/name,arcname=name)
        with zipfile.ZipFile(bundle) as archive:
            if archive.testzip() is not None:
                raise ValueError("Review ZIP integrity check failed")
        files = {p.relative_to(output).as_posix():digest(p) for p in output.rglob("*") if p.is_file() and p.name not in {"manifest.json",".run.lock"}}
        write_json(output/"manifest.json",{"status":"PASS","contract_sha256":contract_sha,"files":files})
        result.update(status="PASS",media_generation_complete=True,automated_media_checks_passed=True,
                      protected_inputs_unchanged=True,source_summaries_revalidated=True,
                      plots={"png":"orbit_psnr.png","svg":"orbit_psnr.svg","PNG_dimensions":[1800,1000]},
                      review_bundle={"filename":bundle.name,"bytes":bundle.stat().st_size,"sha256":digest(bundle),"members":len(review_names)+1,
                                     "manifest_sha256":digest(output/"review_manifest.json")},
                      manifest_sha256=digest(output/"manifest.json"),artifact_bytes=sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
                      protected_sha256=protected)


def main():
    from cache_data import read_json,write_json
    if len(sys.argv)==3 and sys.argv[1]=="--show-result" and sys.argv[2].isdecimal():
        saved = read_json(ROOT/"outputs/orbit"/("media_result_"+sys.argv[2]+".json"))
        print(json.dumps({k:v for k,v in saved.items() if k!="protected_sha256"},indent=2,allow_nan=False))
        return 0
    job_id = os.environ.get("SLURM_JOB_ID","")
    if not job_id.isdecimal() or len(sys.argv)!=1:
        raise SystemExit("Use existing vipe through a Slurm CPU job; --show-result JOBID is read-only")
    result = {"status":"FAILED","scope":"E4.3 plot/video generation","job_id":job_id,"host":platform.node(),
              "python":sys.executable,"python_version":sys.version,"E4_complete":False,"visual_review_complete":False,
              "media_generation_complete":False,"model_forward_calls":0,"model_weights_loaded":False,
              "cycles_render_started":False,"training_started":False,"new_downloads":False}
    try:
        def offline(event,args):
            if event in {"urllib.Request","socket.getaddrinfo","socket.connect","socket.sendto"}:
                raise RuntimeError("Offline media generation blocked a network request")
        sys.addaudithook(offline)
        suite = unittest.TestSuite(unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern=pattern)
                                   for pattern in ("test_qualitative.py","test_orbit_media.py"))
        tested = unittest.TextTestRunner(verbosity=2).run(suite)
        result["unit_tests"] = {"run":tested.testsRun,"skipped":len(tested.skipped),"failures":len(tested.failures),"errors":len(tested.errors)}
        if tested.testsRun != 22 or not tested.wasSuccessful() or tested.skipped:
            raise RuntimeError("All 22 montage/media tests must pass without skips")
        run(result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    directory = ROOT/"outputs/orbit";directory.mkdir(parents=True,exist_ok=True)
    path = directory/("media_result_"+job_id+".json")
    write_json(path,result)
    print(json.dumps({k:v for k,v in result.items() if k!="protected_sha256"},indent=2,allow_nan=False),flush=True)
    print("Result:",path,flush=True)
    return 0 if result["status"]=="PASS" else 1


if __name__=="__main__":
    sys.exit(main())
