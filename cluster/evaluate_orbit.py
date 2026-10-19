"""Slurm entry point for E4.2; numerical orbit evaluation only, no video or renders."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def main():
    from cache_data import read_json, write_json
    if len(sys.argv)==3 and sys.argv[1]=="--show-result" and sys.argv[2].isdecimal():
        saved=read_json(ROOT/"outputs/orbit"/("prediction_result_"+sys.argv[2]+".json"))
        print(json.dumps({k:v for k,v in saved.items() if k!="protected_sha256"},indent=2,allow_nan=False))
        return 0
    job_id=os.environ.get("SLURM_JOB_ID","")
    if not job_id.isdecimal() or len(sys.argv)!=1:
        raise SystemExit("Use existing vipe through Slurm; --show-result JOBID is read-only")
    result={"status":"FAILED","scope":"E4.2 numerical orbit evaluation","job_id":job_id,"host":platform.node(),
            "python":sys.executable,"python_version":sys.version,"numerical_evaluation_complete":False,
            "E4_complete":False,"video_created":False,"plots_created":False,"training_started":False,
            "optimizer_created":False,"parameter_updates":0,"new_downloads":False,"lpips_weights_loaded":False,
            "checkpoint_selection_changed":False,"model_forward_calls":0,"cycles_render_started":False}
    try:
        def offline(event,args):
            if event in {"urllib.Request","socket.getaddrinfo","socket.connect","socket.sendto"}:
                raise RuntimeError("Offline E4.2 blocked a network operation")
        sys.addaudithook(offline)
        suite=unittest.TestSuite(unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern=pattern)
                                 for pattern in ("test_evaluation.py","test_orbit_prediction.py"))
        tested=unittest.TextTestRunner(verbosity=2).run(suite)
        result["unit_tests"]={"run":tested.testsRun,"skipped":len(tested.skipped),"failures":len(tested.failures),"errors":len(tested.errors)}
        if tested.testsRun != 33 or not tested.wasSuccessful() or tested.skipped:
            raise RuntimeError("All 33 original metric/selection and new orbit metric tests must pass without skips")
        from evaluation.orbit_prediction_runner import run
        run(ROOT,result)
    except Exception as error:
        result["error"]=repr(error)
        traceback.print_exc()
    result["completed_at_utc"]=datetime.now(timezone.utc).isoformat()
    directory=ROOT/"outputs/orbit";directory.mkdir(parents=True,exist_ok=True)
    path=directory/("prediction_result_"+job_id+".json")
    write_json(path,result)
    print(json.dumps({k:v for k,v in result.items() if k!="protected_sha256"},indent=2,allow_nan=False),flush=True)
    print("Result:",path,flush=True)
    return 0 if result["status"]=="PASS" else 1


if __name__=="__main__":
    sys.exit(main())
