"""Frozen selected optional EMA: validation-only paired metrics and figures."""

import csv
from datetime import datetime, timezone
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
sys.path.insert(0,str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from cache_data import digest, read_json, write_json


def run(result):
    import fcntl
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from evaluation.metrics import per_image_psnr, per_image_ssim, per_image_lpips
    from evaluation.protocol import metric_spec, validate_ema_metadata
    from optional_artifacts.diagnostics import residual_profile, select_rows
    from optional_artifacts.refiner import ResidualRefiner
    from optional_artifacts.refiner_training import RefinerConfig, PredictionSplit
    from optional_artifacts.refiner_pipeline import setup, verify_unchanged, CACHE, RUN
    from optional_artifacts.refiner_evaluation import paired_summary, native_comparison, render_comparison_page
    from training.core import load_checkpoint
    from training.loss import offline_lpips

    protected,sources,readiness,_ = setup(ROOT,result)
    pins = read_json(ROOT/"optional_artifacts/refiner_evaluation_inputs.json")
    for name,checksum in pins["dependencies"].items():
        if digest(ROOT/name)!=checksum:
            raise ValueError("Evaluation dependency differs: "+name)
        protected[name]=checksum
    evaluation_sources={name:digest(ROOT/name) for name in (
        "cluster/evaluate_refiner.py","optional_artifacts/refiner_evaluation.py",
        "optional_artifacts/refiner_evaluation_inputs.json","tests/test_refiner_evaluation.py")}
    result["evaluation_source_sha256"]=evaluation_sources
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(
        str(ROOT/"tests"),pattern="test_refiner_evaluation.py"))
    result["unit_tests"]=dict(run=tests.testsRun,skipped=len(tests.skipped),failures=len(tests.failures),errors=len(tests.errors))
    if tests.testsRun!=4 or tests.skipped or not tests.wasSuccessful():
        raise RuntimeError("All four paired-evaluation tests must pass without skips")
    def protect(path,expected=None):
        path=Path(path)
        checksum=digest(path)
        if expected is not None and checksum!=expected:
            raise ValueError("Protected validation input differs: "+str(path))
        protected[str(path.relative_to(ROOT))]=checksum
        return checksum
    trained=read_json(ROOT/"optional_artifacts/evidence/refiner_training_979063.reported.json")
    if (trained["status"]!="PASS" or not trained["optional_training_complete"]
            or trained["completed_steps"]!=5000 or trained["source_sha256"]!=sources
            or trained["test_ood_read"] or trained["best"]["sha256"]!=pins["selected_ema_sha256"]):
        raise ValueError("Expected frozen reviewed optional run 979063")
    history=trained["validation_history"]
    if [r["step"] for r in history]!=list(range(0,5001,500)):
        raise ValueError("Incomplete validation selection history")
    chosen=max(history,key=lambda r:r["mean_image_psnr"])
    if chosen["step"]!=trained["best"]["step"] or chosen["mean_image_psnr"]!=trained["best"]["score"]:
        raise ValueError("Selected EMA is not the earliest validation maximum")
    run_dir=ROOT/RUN
    with (run_dir/".run.lock").open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        for name in ("run.json","last_invocation.json"):
            protect(run_dir/name)
        record=read_json(run_dir/"run.json")
        if (read_json(run_dir/"last_invocation.json")!=trained
                or record["config"]!=RefinerConfig().to_dict()
                or record["provenance"]["source_sha256"]!=sources
                or record["base_sha256"]!=readiness["models"]["query_token"]["sha256"]):
            raise ValueError("Optional run metadata differs from reviewed completion")
        checkpoint=run_dir/trained["best"]["filename"]
        protect(checkpoint,pins["selected_ema_sha256"])
        state=load_checkpoint(checkpoint)
        validate_ema_metadata(state,record["config"],record["provenance"],trained["best"])
        model=ResidualRefiner().cuda().eval().requires_grad_(False)
        model.load_state_dict(state["model"],strict=True)
        if model.architecture()!=record["architecture"] or sum(p.numel() for p in model.parameters())!=39907:
            raise ValueError("Selected refiner architecture differs")
        cache_dir=ROOT/CACHE
        protect(cache_dir/"manifest.json",record["provenance"]["prediction_manifest_sha256"])
        manifest=read_json(cache_dir/"manifest.json")
        protect(cache_dir/"contract.json",manifest["contract_sha256"])
        contract=read_json(cache_dir/"contract.json")
        if (manifest["status"]!="PASS" or contract["base_sha256"]!=record["base_sha256"]
                or contract["prediction"]!={"dtype":"float32","layout":"NCHW","image_size":128,"batch":8,
                    "autocast":False,"attention_backend":"auto","deterministic":True,"tf32":False,"quantization":False}
                or contract["source_sha256"]!=sources):
            raise ValueError("Frozen base-prediction contract differs")
        protect(cache_dir/"validation.npy",manifest["splits"]["validation"]["sha256"])
        for name in ("contract.json","manifest.json","validation/manifest.json","validation/images.npy","validation/inputs.npy","validation/sources.json"):
            protect(ROOT/"data/cache128"/name)
        diagnosis=ROOT/"outputs/optional_artifacts/validation_978783"
        for name,checksum in pins["diagnosis_files"].items():
            protect(diagnosis/name,checksum)
        prior_rows=read_json(diagnosis/"per_image.json")
        prior_summary=read_json(diagnosis/"summary.json")
        selections=read_json(diagnosis/"selection.json")
        if selections!=pins["fixed_selections"] or selections!=select_rows(prior_rows):
            raise ValueError("Keep the pre-existing baseline sample selections")
        data=PredictionSplit(ROOT,cache_dir,"validation",manifest)
        try:
            if data.identity!=record["provenance"]["validation"] or data.size!=1000:
                raise ValueError("Validation identity differs from training")
            metric,weights=offline_lpips(ROOT,"cuda")
            if weights!=readiness["loss_weights"]:
                raise ValueError("Offline perceptual weights differ")
            directory=ROOT/"outputs/optional_artifacts"/("validation_eval_"+result["job_id"])
            if directory.exists():
                raise ValueError("Preserve existing evaluation output")
            directory.mkdir(parents=True)
            if shutil.disk_usage(directory).free<128*1024**2:
                raise OSError("Need 128 MiB filesystem headroom for metrics/figures")
            evaluation_contract={"scope":"validation only, selected EMA frozen; no training/test/OOD",
                "training_job":"979063","selected_EMA":trained["best"],"base_sha256":record["base_sha256"],
                "validation_identity":data.identity,"metric_spec":metric_spec(),
                "inference":{"batch":8,"dtype":"float32","autocast":False,"tf32":False,"deterministic":True},
                "error_display":"shared fixed x4; floor(255*clip(value,0,1)+0.5); 2x nearest",
                "fixed_selections":selections,"source_sha256":sources,"evaluation_sources":evaluation_sources,
                "versions":result["versions"],"loss_weights":weights,
                "metric_spec_note":"Refiner architecture clamps its RGB output; evaluation applies no further clipping/quantization."}
            write_json(directory/"contract.json",evaluation_contract)
            wanted=set(i for ids in selections.values() for i in ids)
            saved,rows={},[]
            error_sum={name:np.zeros((128,128),np.float64) for name in ("base","refined","correction")}
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                for start in range(0,1000,8):
                    ids=list(range(start,min(start+8,1000)))
                    base,target=data.batch(ids,"cuda",128)
                    refined=model(base)
                    if start==0:
                        if not torch.equal(refined,model(base)):
                            raise ValueError("Repeated selected-EMA inference differs")
                        result["repeated_forward_exact"]=True
                    arrays={"base":base.cpu().numpy(),"refined":refined.cpu().numpy()}
                    truth=target.cpu().numpy()
                    batch={}
                    for name,prediction in (("base",base),("refined",refined)):
                        array=arrays[name]
                        batch[name] = (per_image_psnr(array,truth),per_image_ssim(array,truth),per_image_lpips(metric,prediction,target))
                        error_sum[name]+=np.abs(array.astype(np.float64)-truth.astype(np.float64)).mean(axis=1).sum(axis=0)
                    error_sum["correction"]+=np.abs(arrays["refined"].astype(np.float64)-arrays["base"].astype(np.float64)).mean(axis=1).sum(axis=0)
                    for j,sample_id in enumerate(ids):
                        row={"sample_id":sample_id,"split":"validation"}
                        for name in ("base","refined"):
                            profile=residual_profile(arrays[name][j],truth[j])
                            psnr,ssim,lpips=batch[name]
                            row[name]={"psnr":float(psnr[j]),"ssim":float(ssim[j]),"lpips":float(lpips[j]),
                                       "l1":profile["l1"],"residual_profile":profile}
                        rows.append(row)
                        if sample_id in wanted:saved[sample_id]=arrays["refined"][j].copy()
                    if start%200==0:print("Paired validation:",start+len(ids),"/ 1000",flush=True)
            summary=paired_summary(rows)
            if abs(summary["refined"]["metrics"]["psnr"]-trained["best"]["score"])>1e-4:
                raise ValueError("Selected validation PSNR did not reproduce")
            if abs(summary["base"]["metrics"]["psnr"]-history[0]["mean_image_psnr"])>1e-4:
                raise ValueError("Original baseline did not reproduce")
            max_base_delta={key:max(abs(row["base"][key]-old[key]) for row,old in zip(rows,prior_rows)) for key in ("psnr","ssim","lpips")}
            if len(prior_rows)!=1000 or any(max_base_delta[k]>(1e-4 if k=="psnr" else 1e-6) for k in max_base_delta):
                raise ValueError("Baseline scores differ materially from previous diagnosis")
            for axis in ("x","y","combined"):
                for key in ("boundary_mean","interior_mean"):
                    if abs(summary["base"]["residual_grid_profile"][axis][key]-prior_summary["residual_grid_profile"][axis][key])>1e-7:
                        raise ValueError("Baseline grid profile differs materially")
            write_json(directory/"per_image.json",rows)
            write_json(directory/"selection.json",selections)
            with (directory/"per_image.csv").open("w",newline="",encoding="utf-8") as stream:
                writer=csv.writer(stream)
                keys=("psnr","ssim","lpips","l1")
                writer.writerow(["sample_id","split"]+[n+"_"+k for n in ("base","refined") for k in (*keys,"boundary","interior","excess","ratio")])
                for row in rows:
                    values=[row["sample_id"],"validation"]
                    for name in ("base","refined"):
                        score=row[name];profile=score["residual_profile"]["combined"]
                        values.extend([score[k] for k in keys]+[profile[k] for k in ("boundary_mean","interior_mean","boundary_excess","boundary_to_interior_ratio")])
                    writer.writerow(values)
            for name,ids in selections.items():
                strips=[Image.fromarray(native_comparison(data.images[i],data.predictions[i],saved[i])) for i in ids]
                render_comparison_page(strips,[rows[i] for i in ids],name).save(directory/(name+".png"))
            canvas=Image.new("RGB",(1648,632),"white");draw=ImageDraw.Draw(canvas)
            draw.text((24,12),"VALIDATION mean absolute RGB error and correction | 1000 images",font=ImageFont.load_default(size=24),fill="black")
            for x,name,label,gain in ((24,"base","Original error x20",20),(568,"refined","Refined error x20",20),(1112,"correction","Absolute correction x100",100)):
                draw.text((x,62),label,font=ImageFont.load_default(size=21),fill="black")
                pixels=np.floor(np.clip(error_sum[name]/1000*gain,0,1)*255+.5).astype(np.uint8)
                canvas.paste(Image.fromarray(pixels).convert("RGB").resize((512,512),Image.Resampling.NEAREST),(x,96))
            canvas.save(directory/"mean_error_comparison.png")
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig,axis=plt.subplots(figsize=(8,4.5),layout="constrained")
            try:
                positions=np.arange(4)
                for offset,name,label in ((-.18,"base","Original"),(.18,"refined","Refined EMA 5000")):
                    axis.bar(positions+offset,summary[name]["residual_grid_profile"]["combined"]["phase_means"],width=.36,label=label)
                axis.set_xticks(positions,["0: patch boundary","1: interior","2: interior","3: interior"])
                axis.set_ylim(bottom=0);axis.set_ylabel("Mean absolute residual first difference")
                axis.set_title("Validation residual gradient by 4px phase (x/y combined)");axis.legend()
                fig.savefig(directory/"phase_profile.png",dpi=180)
                fig.savefig(directory/"phase_profile.svg")
            finally:plt.close(fig)
            for name,value in model.state_dict().items():
                if not torch.equal(value.detach().cpu(),state["model"][name]):
                    raise ValueError("Selected model state changed during evaluation")
            summary.update(status="PASS",images=1000,selected_EMA=trained["best"],
                           original_diagnosis_max_metric_delta=max_base_delta,
                           baseline_prediction_bytes_identical_to_diagnosis=manifest["splits"]["validation"]["sha256"]==pins["diagnosis_prediction_sha256"],
                           visual_review_complete=False,artifact_reduction_confirmed=False,optional_complete=False,
                           caveat="Paired validation measurements only; visual artifact assessment pending. No test/OOD generalization claim.")
            write_json(directory/"summary.json",summary)
            names=["contract.json","summary.json","per_image.json","per_image.csv","selection.json",
                   "mean_error_comparison.png","phase_profile.png","phase_profile.svg",*[name+".png" for name in selections]]
            files={name:{"sha256":digest(directory/name),"bytes":(directory/name).stat().st_size} for name in names}
            write_json(directory/"review_manifest.json",{"status":"PASS","files":files,"selected_EMA_sha256":pins["selected_ema_sha256"]})
            bundle=directory/"review_bundle.zip"
            with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as archive:
                for name in names+["review_manifest.json"]:archive.write(directory/name,name)
            with zipfile.ZipFile(bundle) as archive:
                if archive.testzip() is not None:raise ValueError("Review ZIP CRC failed")
            verify_unchanged(ROOT,protected,{**sources,**evaluation_sources})
            result.update(status="PASS",summary=summary,model_state_unchanged=True,protected_inputs_unchanged=True,
                          evaluation_directory=str(directory),selected_EMA_sha256=pins["selected_ema_sha256"],
                          review_bundle={"path":str(bundle),"bytes":bundle.stat().st_size,"sha256":digest(bundle),
                                         "members":len(names)+1,"manifest_sha256":digest(directory/"review_manifest.json")},
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),loss_weights=weights)
        finally:data.close()


def main():
    if len(sys.argv)==3 and sys.argv[1]=="--show-result" and sys.argv[2].isdecimal():
        print(json.dumps(read_json(ROOT/"outputs/optional_artifacts"/("evaluation_"+sys.argv[2]+".json")),indent=2))
        return 0
    job=os.environ.get("SLURM_JOB_ID","")
    if not job.isdecimal() or len(sys.argv)!=1:
        raise SystemExit("Use typed Slurm GPU with vipe Python; --show-result JOBID is read-only")
    out=ROOT/"outputs/optional_artifacts";destination=out/("evaluation_"+job+".json")
    if destination.exists():raise SystemExit("Existing evaluation result preserved")
    result=dict(status="FAILED",job_id=job,host=platform.node(),python=sys.executable,split="validation",
                test_ood_read=False,train_images_read=False,optimizer_created=False,parameter_updates=0,
                training_started=False,new_downloads=False,visual_review_complete=False,optional_complete=False)
    def audit(event,args):
        if event in {"urllib.Request","socket.getaddrinfo","socket.connect","socket.sendto"}:
            raise RuntimeError("Offline evaluation blocked network access")
        if event=="open" and args and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve()
            denied=("data/final","data/cache128/train","data/cache128/test","data/cache128/ood","checkpoints",
                    "outputs/optional_artifacts/prediction_cache_v1/train.npy")
            if any(path.is_relative_to(ROOT/p) for p in denied):raise RuntimeError("Validation-only split guard")
            writing=len(args)>2 and isinstance(args[2],int) and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT)
            if writing and any(path.is_relative_to(ROOT/p) for p in ("data","calibration","outputs/optional_artifacts/refiner_v1","outputs/optional_artifacts/prediction_cache_v1")):
                raise RuntimeError("Evaluation inputs are read-only")
    sys.addaudithook(audit)
    try:run(result)
    except Exception as error:
        result["error"]=repr(error);traceback.print_exc()
    result["completed_at_utc"]=datetime.now(timezone.utc).isoformat()
    out.mkdir(parents=True,exist_ok=True);write_json(destination,result)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
    return 0 if result["status"]=="PASS" else 1


if __name__=="__main__":sys.exit(main())
