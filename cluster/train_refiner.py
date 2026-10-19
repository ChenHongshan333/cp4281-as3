"""Explicit check/cache/train stages for the optional artifact-removal experiment."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from cache_data import digest, read_json, write_json


def check_recovery(result, readiness):
    import torch
    from optional_artifacts.refiner_training import (RefinerConfig, RefinerLoss, SyntheticSplit,
        make_trainer, advance_probe, compare_recovery_states)
    from training.core import seed_everything
    from training.loss import offline_lpips
    suite = unittest.TestSuite(unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern=p)
                               for p in ("test_residual_refiner.py","test_refiner_training.py"))
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    result["unit_tests"] = dict(run=tests.testsRun,skipped=len(tests.skipped),
                                failures=len(tests.failures),errors=len(tests.errors))
    if tests.testsRun != 14 or tests.skipped or not tests.wasSuccessful():
        raise RuntimeError("All fourteen model/training tests must pass without skips")
    result["unit_test_synthetic_optimizer_updates"] = 13
    metric, weights = offline_lpips(ROOT,"cuda")
    if weights != readiness["loss_weights"]:
        raise ValueError("Approved offline perceptual assets differ")
    result["loss_weights"] = weights
    config = replace(RefinerConfig(),total_steps=4,warmup_steps=1,batch_size=2,micro_batch=1,
                     validation_every=2,validation_batch=2,save_every=1,log_every=1)
    data = SyntheticSplit(7,128,1), SyntheticSplit(4,128,2)
    criterion = RefinerLoss(metric,config)
    directory = ROOT/"outputs/optional_artifacts"/("recovery_"+result["job_id"])
    if directory.exists():
        raise ValueError("Preserve existing diagnostic checkpoints")
    directory.mkdir(parents=True)
    a, b = directory/"continuous", directory/"resumed"
    provenance = {"synthetic_only":True,"source_sha256":result["source_sha256"],"loss_weights":weights}
    torch.cuda.reset_peak_memory_stats()
    seed_everything(config.seed)
    continuous = make_trainer(config,*data,criterion,"cuda",provenance)
    advance_probe(continuous,a,4)
    seed_everything(config.seed)
    interrupted = make_trainer(config,*data,criterion,"cuda",provenance)
    advance_probe(interrupted,b,2)
    resumed = make_trainer(config,*data,criterion,"cuda",provenance)
    resumed.resume(b)
    advance_probe(resumed,b,4)
    compare_recovery_states(continuous,resumed,a,b)
    if not all(not p.requires_grad and p.grad is None for p in metric.parameters()):
        raise ValueError("Perceptual parameters changed gradient status")
    result.update(gpu_recovery_exact=True,gpu_synthetic_optimizer_updates=8,
                  diagnostic_checkpoints_written=True,perceptual_parameters_frozen=True,
                  compared_states=["online","EMA","AdamW","RNG","shuffle/cursor","step",
                                   "loss/LR history","validation history","selected EMA tensors"],
                  checkpoint_root=str(directory),
                  diagnostic_artifact_bytes=sum(p.stat().st_size for p in directory.rglob("*") if p.is_file()),
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                  proposed_config=RefinerConfig().to_dict())


def main():
    if len(sys.argv)==3 and sys.argv[1]=="--show-result" and sys.argv[2].isdecimal():
        print(json.dumps(read_json(ROOT/"outputs/optional_artifacts"/("refiner_"+sys.argv[2]+".json")),indent=2))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",required=True,choices=("check","cache","train"))
    parser.add_argument("--recovery-job",type=str)
    parser.add_argument("--stop-step",type=int)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID","")
    if not job.isdecimal():
        parser.error("Use Slurm with the verified vipe CUDA interpreter")
    if args.mode != "train" and (args.resume or args.stop_step is not None):
        parser.error("--resume and --stop-step are training-only")
    if args.mode != "check" and (not args.recovery_job or not args.recovery_job.isdecimal()):
        parser.error("An explicit passed --recovery-job JOBID is required before cache/train")
    out = ROOT/"outputs/optional_artifacts"
    destination = out/("refiner_"+job+".json")
    if destination.exists():
        raise SystemExit("Existing job result preserved")
    result = dict(status="FAILED",job_id=job,mode=args.mode,host=platform.node(),python=sys.executable,
                  synthetic_only=args.mode=="check",dataset_read=args.mode!="check",
                  splits_read=[] if args.mode=="check" else ["train","validation"],
                  test_ood_read=False,new_downloads=False,mandatory_renderer_loaded=False,
                  base_parameter_updates=0,optional_training_started=False,optional_training_complete=False,
                  improvement_demonstrated=False,optional_complete=False)
    def audit(event, values):
        if event in {"urllib.Request","socket.getaddrinfo","socket.connect","socket.sendto"}:
            raise RuntimeError("Offline optional workflow blocked network access")
        if event == "open" and values and isinstance(values[0],(str,bytes,os.PathLike)):
            path = Path(os.fsdecode(values[0])).resolve()
            folders = ("data","checkpoints") if args.mode=="check" else ("data/final","data/cache128/test","data/cache128/ood")
            if any(path.is_relative_to(ROOT/folder) for folder in folders):
                raise RuntimeError("Stage/split guard blocked dataset or checkpoint access")
            writing = (len(values)>2 and isinstance(values[2],int)
                       and values[2] & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT))
            if writing and any(path.is_relative_to(ROOT/folder) for folder in ("data","checkpoints","calibration")):
                raise RuntimeError("Original data/checkpoint/config writes are forbidden")
    sys.addaudithook(audit)
    try:
        from optional_artifacts.refiner_pipeline import setup, verify_unchanged, build_cache, train
        protected,sources,readiness,pins = setup(ROOT,result)
        if args.mode=="check":
            check_recovery(result,readiness)
        else:
            check_path = out/("refiner_"+args.recovery_job+".json")
            checked = read_json(check_path)
            if (checked["status"]!="PASS" or checked["mode"]!="check" or not checked["gpu_recovery_exact"]
                    or checked["source_sha256"]!=sources or checked["unit_tests"]!={"run":14,"skipped":0,"failures":0,"errors":0}):
                raise ValueError("Recovery check must pass on these exact sources before cache/train")
            result.update(recovery_check_job=args.recovery_job,recovery_check_sha256=digest(check_path))
            if args.mode=="cache":
                build_cache(ROOT,result,protected,sources,readiness,pins)
            else:
                train(ROOT,result,protected,sources,readiness,pins,args.stop_step,args.resume)
        verify_unchanged(ROOT,protected,sources)
        result.update(status="PASS",protected_inputs_unchanged=True,protected_mandatory_source_count=38)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    out.mkdir(parents=True,exist_ok=True)
    write_json(destination,result)
    if args.mode=="train" and result["status"]=="PASS":
        write_json(ROOT/"outputs/optional_artifacts/refiner_v1/last_invocation.json",result)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
    return 0 if result["status"]=="PASS" else 1


if __name__=="__main__":
    sys.exit(main())
