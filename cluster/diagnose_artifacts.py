"""Optional first step: frozen query-token EMA, validation diagnosis only."""

import csv
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import traceback
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from cache_data import digest, read_json, write_json


def run(result):
    import fcntl
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from evaluation.metrics import per_image_psnr, per_image_ssim, per_image_lpips
    from evaluation.protocol import validate_completion, validate_ema_metadata
    from evaluation.qualitative import native_triptych
    from optional_artifacts.diagnostics import residual_profile, aggregate_profiles, select_rows, render_validation_page, RANDOM_SEED
    from training.config import TrainConfig
    from training.core import load_checkpoint, seed_everything
    from training.data import CachedSplit
    from training.loss import offline_lpips
    from models.query_token import QueryTokenRenderer

    if not torch.cuda.is_available():
        raise RuntimeError("Use the validated vipe CUDA interpreter in a typed Slurm GPU job")
    frozen = read_json(ROOT / "optional_artifacts/frozen_inputs.json")
    protected = {}
    def protect(path, expected=None):
        path = Path(path)
        name = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        checksum = digest(path)
        if (expected is not None and checksum != expected) or (name in protected and protected[name] != checksum):
            raise ValueError("Frozen input differs: "+name)
        protected[name] = checksum
        return checksum
    for name, checksum in frozen["sources"].items():
        protect(ROOT / name, checksum)
    for name, checksum in frozen["records"].items():
        protect(ROOT / name, checksum)
    sources = {name: protect(ROOT/name) for name in (
        "cluster/diagnose_artifacts.py", "optional_artifacts/__init__.py",
        "optional_artifacts/diagnostics.py", "optional_artifacts/frozen_inputs.json", "tests/test_artifact_diagnostics.py")}
    readiness = read_json(ROOT / "optional_artifacts/evidence/evaluation_check_971044.reported.json")
    completion = read_json(ROOT / "optional_artifacts/evidence/training_completion_969358_969359.reported.json")
    if readiness["status"] != "PASS" or completion["status"] != "COMPLETION_REPORTED":
        raise ValueError("Expected reviewed mandatory completion/readiness")
    versions = {name: metadata.version(name) for name in readiness["versions"]}
    if versions != readiness["versions"]:
        raise ValueError("Validated environment versions differ")
    versions["Pillow"] = metadata.version("Pillow")
    if versions["Pillow"] != "11.0.0":
        raise ValueError("Expected the existing validated Pillow 11.0.0")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_everything(4281)
    tests = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(
        str(ROOT / "tests"), pattern="test_artifact_diagnostics.py"))
    result["unit_tests"] = dict(run=tests.testsRun, skipped=len(tests.skipped), failures=len(tests.failures), errors=len(tests.errors))
    if tests.testsRun != 9 or tests.skipped or not tests.wasSuccessful():
        raise RuntimeError("All nine artifact-diagnostic tests must pass without skips")
    directory = ROOT / "outputs/optional_artifacts" / ("validation_"+result["job_id"])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(p.name != ".run.lock" for p in directory.iterdir()):
            raise ValueError("Preserve existing optional diagnosis outputs")
        if shutil.disk_usage(directory).free < 768*1024**2:
            raise OSError("Need 768 MiB filesystem headroom; this is not a personal-quota check")
        run_dir = ROOT / "checkpoints/query_token_v1"
        for name in ("run.json", "last_invocation.json"):
            protect(run_dir/name)
        record = read_json(run_dir/"run.json")
        selected = validate_completion(read_json(run_dir/"last_invocation.json"), completion["models"]["query_token"])
        known = readiness["models"]["query_token"]
        if selected["sha256"] != known["sha256"] or selected["step"] != 40000:
            raise ValueError("Use the original selected query-token EMA only")
        config = TrainConfig(**record["config"])
        if config.to_dict() != TrainConfig(model="query_token").to_dict():
            raise ValueError("Formal model config differs")
        for name, checksum in record["provenance"]["source_sha256"].items():
            protect(ROOT/name, checksum)
        for name in ("contract.json", "manifest.json", "validation/manifest.json", "validation/sources.json", "validation/images.npy", "validation/inputs.npy"):
            protect(ROOT / "data/cache128" / name)
        validation = CachedSplit(ROOT/"data/cache128", "validation")
        predictions = None
        try:
            if validation.identity != readiness["validation_cache_identity"] or validation.identity != record["provenance"]["validation"]:
                raise ValueError("Validation cache identity differs")
            checkpoint = run_dir / selected["filename"]
            protect(checkpoint, known["sha256"])
            state = load_checkpoint(checkpoint)
            validate_ema_metadata(state, config.to_dict(), record["provenance"], selected)
            model = QueryTokenRenderer().to("cuda").eval().requires_grad_(False)
            model.load_state_dict(state["model"], strict=True)
            del state
            if model.architecture() != record["architecture"] or sum(p.numel() for p in model.parameters()) != 24693040:
                raise ValueError("Frozen model architecture differs")
            metric, weights = offline_lpips(ROOT, "cuda")
            if weights != readiness["loss_weights"]:
                raise ValueError("Offline perceptual assets differ")
            protect(ROOT/".cache-training/torch/hub/checkpoints/vgg16-397923af.pth", weights["backbone"]["sha256"])
            protect(Path(metadata.distribution("lpips").locate_file("lpips/weights/v0.1/vgg.pth")), weights["calibration"]["sha256"])
            contract = {"version":"optional_validation_diagnosis_v1", "split":"validation", "count":1000,
                        "model":"query_token", "EMA_step":40000, "checkpoint_sha256":known["sha256"],
                        "validation_identity":validation.identity, "source_sha256":sources, "versions":versions,
                        "inference":readiness["inference"], "random_seed":RANDOM_SEED,
                        "grid_proxy":"absolute residual first differences grouped by right/lower pixel coordinate modulo 4; phase 0 is patch boundary",
                        "interpretation":"Boundary excess is a descriptive proxy; scene geometry/alignment can affect it. Visual confirmation required; no automatic quilting verdict.",
                        "protected_sha256":dict(protected)}
            write_json(directory/"contract.json", contract)
            predictions = np.lib.format.open_memmap(directory/"predictions.npy", mode="w+", dtype=np.float32, shape=(1000,3,128,128))
            rows, error_sum = [], np.zeros((128,128), np.float64)
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                for start in range(0, 1000, 8):
                    ids = list(range(start, min(start+8, 1000)))
                    scene, target = validation.batch(ids, "cuda", 128)
                    prediction = model(scene)
                    result["model_forward_calls"] += 1
                    if prediction.dtype != torch.float32 or not torch.isfinite(prediction).all().item():
                        raise ValueError("Expected finite float32 predictions")
                    if start == 0:
                        if not torch.equal(prediction, model(scene)):
                            raise ValueError("Repeated frozen-model inference differs")
                        result["model_forward_calls"] += 1
                    a, b = prediction.cpu().numpy(), target.cpu().numpy()
                    psnr, ssim, lpips = per_image_psnr(a,b), per_image_ssim(a,b), per_image_lpips(metric,prediction,target)
                    predictions[ids] = a
                    for j, sample_id in enumerate(ids):
                        profile = residual_profile(a[j], b[j])
                        rows.append({"sample_id":sample_id,"split":"validation", "psnr":float(psnr[j]),
                                     "ssim":float(ssim[j]),"lpips":float(lpips[j]),"residual_profile":profile})
                        error_sum += np.abs(a[j].astype(np.float64)-b[j].astype(np.float64)).mean(axis=0)
                    if start % 200 == 0:
                        print("Validation diagnosis:",start+len(ids),"/ 1000",flush=True)
            predictions.flush()
            means = {key:math.fsum(r[key] for r in rows)/1000 for key in ("psnr","ssim","lpips")}
            means["l1"] = math.fsum(r["residual_profile"]["l1"] for r in rows)/1000
            if abs(means["psnr"]-known["recorded_validation_psnr"]) > 1e-4:
                raise ValueError("Frozen validation PSNR did not reproduce")
            selections = select_rows(rows)
            for name, ids in selections.items():
                strips = [Image.fromarray(native_triptych(np.array(validation.images[i],copy=True),np.array(predictions[i],copy=True))) for i in ids]
                render_validation_page(strips,[rows[i] for i in ids],name).save(directory/(name+".png"))
            heat = np.floor(np.clip(error_sum/1000*20,0,1)*255+.5).astype(np.uint8)
            canvas = Image.new("RGB",(640,592),"white")
            draw = ImageDraw.Draw(canvas)
            draw.text((16,10),"VALIDATION mean absolute RGB error x20",font=ImageFont.load_default(size=21),fill="black")
            draw.text((16,40),"1000 views; fixed gain, clipped; not an object mask",font=ImageFont.load_default(size=17),fill="black")
            canvas.paste(Image.fromarray(heat).convert("RGB").resize((512,512),Image.Resampling.NEAREST),(64,72))
            canvas.save(directory/"mean_abs_error_x20.png")
            write_json(directory/"per_image.json",rows)
            write_json(directory/"selection.json",selections)
            with (directory/"per_image.csv").open("w",newline="",encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["sample_id","split","psnr","ssim","lpips","l1","boundary_error","interior_error","boundary_excess","boundary_to_interior_ratio","phase0","phase1","phase2","phase3"])
                for r in rows:
                    p = r["residual_profile"]["combined"]
                    writer.writerow([r["sample_id"],"validation",r["psnr"],r["ssim"],r["lpips"],r["residual_profile"]["l1"],p["boundary_mean"],p["interior_mean"],p["boundary_excess"],p["boundary_to_interior_ratio"],*p["phase_means"]])
            summary = {"status":"PASS","scope":"validation-only diagnosis; no optional training/improvement claim",
                       "model":"query_token","EMA_step":40000,"checkpoint_sha256":known["sha256"],"images":1000,
                       "metrics":means,"validation_psnr_delta_db":abs(means["psnr"]-known["recorded_validation_psnr"]),
                       "residual_grid_profile":aggregate_profiles(rows),"selection":selections,
                       "grid_proxy_caveat":contract["interpretation"],"artifact_confirmed":False,"visual_review_complete":False,"optional_complete":False}
            write_json(directory/"summary.json",summary)
            predictions._mmap.close()
            predictions = None
            for name, checksum in protected.items():
                if digest(ROOT/name) != checksum:
                    raise ValueError("Protected input changed: "+name)
            names = ["contract.json","summary.json","per_image.json","per_image.csv","selection.json","mean_abs_error_x20.png",*[key+".png" for key in selections]]
            review = {"status":"PASS","files":{name:digest(directory/name) for name in names},
                      "remote_predictions":{"filename":"predictions.npy","sha256":digest(directory/"predictions.npy"),"bytes":(directory/"predictions.npy").stat().st_size}}
            write_json(directory/"review_manifest.json",review)
            bundle = directory/"review_bundle.zip"
            with zipfile.ZipFile(bundle,"x",compression=zipfile.ZIP_DEFLATED) as archive:
                for name in [*names,"review_manifest.json"]:
                    archive.write(directory/name,arcname=name)
            result.update(status="PASS",source_sha256=sources,versions=versions,summary=summary,
                          output_directory=str(directory),contract_sha256=digest(directory/"contract.json"),
                          protected_sha256=protected,protected_inputs_unchanged=True,
                          first_batch_repeated_exact=True,primary_validation_images=1000,control_images=8,
                          predictions_sha256=review["remote_predictions"]["sha256"],
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                          cuda={"runtime":torch.version.cuda,"device":torch.cuda.get_device_name(0),"total_memory_bytes":torch.cuda.get_device_properties(0).total_memory},
                          review_bundle={"bytes":bundle.stat().st_size,"sha256":digest(bundle),"members":len(names)+1,"manifest_sha256":digest(directory/"review_manifest.json")})
        finally:
            if predictions is not None:
                predictions._mmap.close()
            validation.close()


def main():
    if len(sys.argv)==3 and sys.argv[1]=="--show-result" and sys.argv[2].isdecimal():
        saved = read_json(ROOT/"outputs/optional_artifacts"/("result_"+sys.argv[2]+".json"))
        print(json.dumps({k:v for k,v in saved.items() if k!="protected_sha256"},indent=2,allow_nan=False))
        return 0
    job_id = os.environ.get("SLURM_JOB_ID","")
    if not job_id.isdecimal() or len(sys.argv)!=1:
        raise SystemExit("Use Slurm with the verified vipe interpreter; --show-result JOBID is read-only")
    if (ROOT/"outputs/optional_artifacts"/("result_"+job_id+".json")).exists():
        raise SystemExit("Existing job result preserved; use --show-result JOBID")
    result = dict(status="FAILED",job_id=job_id,host=platform.node(),python=sys.executable,python_version=sys.version,
                  splits_read=["validation"],test_ood_read=False,train_images_read=False,model_forward_calls=0,
                  training_started=False,optimizer_created=False,parameter_updates=0,new_downloads=False,
                  improvement_demonstrated=False,optional_complete=False,blocked_network_attempts=[])
    def audit(event,args):
        if event in {"urllib.Request","socket.getaddrinfo","socket.connect","socket.sendto"}:
            result["blocked_network_attempts"].append(event)
            raise RuntimeError("Offline optional diagnosis blocked network access")
        if event=="open" and args and isinstance(args[0],(str,bytes,os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            for folder in ("data/final","data/cache128/train","data/cache128/test","data/cache128/ood"):
                if path.is_relative_to(ROOT/folder):
                    raise RuntimeError("Validation-only diagnosis blocked a different image split")
    sys.addaudithook(audit)
    try:
        run(result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    out = ROOT/"outputs/optional_artifacts"
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/("result_"+job_id+".json"),result)
    print(json.dumps({k:v for k,v in result.items() if k!="protected_sha256"},indent=2,allow_nan=False),flush=True)
    return 0 if result["status"]=="PASS" else 1


if __name__=="__main__":
    sys.exit(main())
