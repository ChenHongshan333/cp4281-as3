"""Prediction-cache preparation and an isolated, resumable optional run."""

from contextlib import contextmanager
import fcntl
import importlib.metadata as metadata
import math
import os
from pathlib import Path
import shutil
import signal
import time

import numpy as np
import torch

from cache_data import digest, read_json, write_json
from optional_artifacts.refiner_training import RefinerConfig, RefinerLoss, PredictionSplit, make_trainer
from training.core import load_checkpoint, seed_everything
from training.data import CachedSplit
from training.loss import offline_lpips

SOURCES = ("cluster/train_refiner.py", "cluster/train_refiner.sbatch", "optional_artifacts/refiner.py",
           "optional_artifacts/refiner_training.py", "optional_artifacts/refiner_pipeline.py",
           "optional_artifacts/refiner_inputs.json", "tests/test_refiner_training.py")
CACHE = "outputs/optional_artifacts/prediction_cache_v1"
RUN = "outputs/optional_artifacts/refiner_v1"


def setup(root, result):
    root = Path(root)
    frozen = read_json(root/"optional_artifacts/frozen_inputs.json")
    pins = read_json(root/"optional_artifacts/refiner_inputs.json")
    protected = {**frozen["sources"], **frozen["records"], **pins["dependencies"], **pins["profile_sources"]}
    for name, checksum in protected.items():
        if digest(root/name) != checksum:
            raise ValueError("Pinned input differs: " + name)
    profile = read_json(root/"optional_artifacts/evidence/refiner_profile_978959.reported.json")
    if (profile["status"] != "PASS" or profile["source_sha256"] != pins["profile_sources"]
            or profile["unit_tests"] != {"run":9,"skipped":0,"failures":0,"errors":0}
            or profile["parameter_count"] != 39907):
        raise ValueError("Expected the passed, pinned refiner capacity/correctness profile")
    sources = {name: digest(root/name) for name in SOURCES}
    readiness = read_json(root/"optional_artifacts/evidence/evaluation_check_971044.reported.json")
    versions = {name: metadata.version(name) for name in readiness["versions"]}
    if versions != readiness["versions"]:
        raise ValueError("Validated vipe environment versions differ")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use the existing vipe interpreter on typed A100 Slurm GPU")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_everything(428104)
    result.update(source_sha256=sources, versions=versions, seed=428104,
                  deterministic_algorithms=True, tf32=False,
                  cuda={"runtime":torch.version.cuda,"device":torch.cuda.get_device_name(0),
                        "total_memory_bytes":torch.cuda.get_device_properties(0).total_memory})
    return protected, sources, readiness, pins


def verify_unchanged(root, protected, sources):
    for name, checksum in {**protected, **sources}.items():
        if digest(Path(root)/name) != checksum:
            raise ValueError("Protected input changed: " + name)


@contextmanager
def locked(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def base_metadata(root, protected, readiness, pins):
    from evaluation.protocol import validate_completion
    from training.config import TrainConfig
    root = Path(root)
    run_dir = root/"checkpoints/query_token_v1"
    for name in ("run.json", "last_invocation.json"):
        protected[str((run_dir/name).relative_to(root))] = digest(run_dir/name)
    run = read_json(run_dir/"run.json")
    completion = read_json(root/"optional_artifacts/evidence/training_completion_969358_969359.reported.json")
    selected = validate_completion(read_json(run_dir/"last_invocation.json"), completion["models"]["query_token"])
    known = readiness["models"]["query_token"]
    if (selected["sha256"] != known["sha256"] or selected["sha256"] != pins["base_sha256"]
            or selected["step"] != 40000 or run["config"] != TrainConfig(model="query_token").to_dict()):
        raise ValueError("Expected original validation-selected query-token EMA 40000")
    for name, checksum in run["provenance"]["source_sha256"].items():
        if digest(root/name) != checksum:
            raise ValueError("Mandatory training source differs: " + name)
        protected[name] = checksum
    checkpoint = run_dir/selected["filename"]
    if digest(checkpoint) != selected["sha256"]:
        raise ValueError("Original selected EMA hash mismatch")
    protected[str(checkpoint.relative_to(root))] = selected["sha256"]
    return run, selected, checkpoint


@contextmanager
def cache_context(root, protected, sources, readiness, pins):
    root = Path(root)
    run, selected, checkpoint = base_metadata(root, protected, readiness, pins)
    splits = {}
    try:
        for split in ("train", "validation"):
            splits[split] = CachedSplit(root/"data/cache128", split)
            if splits[split].identity != run["provenance"][split]:
                raise ValueError("Original target cache identity differs")
            for name in ("manifest.json", "sources.json", "images.npy", "inputs.npy"):
                path = root/"data/cache128"/split/name
                protected[str(path.relative_to(root))] = digest(path)
        for name in ("contract.json", "manifest.json"):
            path = root/"data/cache128"/name
            protected[str(path.relative_to(root))] = digest(path)
        contract = {"schema":1,"base_sha256":selected["sha256"],"base_step":40000,
                    "base_config":run["config"],"base_provenance":run["provenance"],
                    "source_sha256":sources,"targets":{s:v.identity for s,v in splits.items()},
                    "prediction":{"dtype":"float32","layout":"NCHW","image_size":128,
                                  "batch":8,"autocast":False,"attention_backend":"auto",
                                  "deterministic":True,"tf32":False,"quantization":False},
                    "splits":["train","validation"],"test_ood_read":False}
        yield contract, splits, run, selected, checkpoint
    finally:
        for data in splits.values():
            data.close()


def verify_manifest(directory, contract):
    directory = Path(directory)
    if read_json(directory/"contract.json") != contract:
        raise ValueError("Prediction-cache contract differs; preserve this cache")
    manifest = read_json(directory/"manifest.json")
    if (manifest["status"] != "PASS" or manifest["contract_sha256"] != digest(directory/"contract.json")
            or set(manifest["splits"]) != {"train", "validation"}):
        raise ValueError("Prediction-cache completion mismatch")
    for split, record in manifest["splits"].items():
        if (record["status"] != "PASS" or record["count"] != contract["targets"][split]["rows_used"]
                or record["target_identity"] != contract["targets"][split]
                or digest(directory/(split+".npy")) != record["sha256"]):
            raise ValueError("Completed prediction cache differs: " + split)
    return manifest


def build_cache(root, result, protected, sources, readiness, pins):
    from models.query_token import QueryTokenRenderer
    from evaluation.protocol import validate_ema_metadata
    root = Path(root)
    directory = root/CACHE
    with locked(directory), cache_context(root, protected, sources, readiness, pins) as context:
        contract, splits, run, selected, checkpoint = context
        if (directory/"manifest.json").exists():
            manifest = verify_manifest(directory, contract)
            result.update(prediction_cache_complete=True, cache_reused=True, manifest=manifest)
            return
        if shutil.disk_usage(directory).free < 3*1024**3:
            raise OSError("Need 3 GiB filesystem headroom; not a personal quota measurement")
        if (directory/"contract.json").exists():
            if read_json(directory/"contract.json") != contract:
                raise ValueError("Existing prediction-cache contract differs")
        else:
            write_json(directory/"contract.json", contract)
        contract_sha = digest(directory/"contract.json")
        state = load_checkpoint(checkpoint)
        validate_ema_metadata(state, run["config"], run["provenance"], selected)
        base = QueryTokenRenderer().cuda().eval().requires_grad_(False)
        base.load_state_dict(state["model"], strict=True)
        del state
        if base.architecture() != run["architecture"]:
            raise ValueError("Base architecture differs")
        result["mandatory_renderer_loaded"] = True
        records = {}
        for split, data in splits.items():
            path = directory/(split+".npy")
            info = directory/(split+".json")
            if info.exists() and path.exists():
                record = read_json(info)
                if (record["contract_sha256"] != contract_sha or record["target_identity"] != data.identity
                        or record["sha256"] != digest(path)):
                    raise ValueError("Completed split cache differs")
                records[split] = record
                continue
            if path.exists():
                raise ValueError("Uncommitted prediction array exists; preserve it for inspection")
            partial = directory/(split+".partial.npy")
            output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32,
                                               shape=(data.size,3,128,128))
            scores = []
            try:
                with torch.inference_mode():
                    for start in range(0, data.size, 8):
                        ids = list(range(start,min(start+8,data.size)))
                        scene, target = data.batch(ids, "cuda", 128)
                        prediction = base(scene)
                        if prediction.dtype != torch.float32 or not torch.isfinite(prediction).all().item():
                            raise ValueError("Invalid frozen float32 base prediction")
                        if start == 0 and not torch.equal(prediction, base(scene)):
                            raise ValueError("Base inference is not repeatable")
                        output[ids] = prediction.cpu().numpy()
                        if split == "validation":
                            mse = (prediction.double()-target.double()).square().mean((1,2,3))
                            scores.extend((-10*mse.clamp_min(1e-12).log10()).tolist())
                        if start % 1000 == 0:
                            print("Frozen prediction cache:",split,start+len(ids),"/",data.size,flush=True)
                output.flush()
            finally:
                output._mmap.close()
            baseline = math.fsum(scores)/len(scores) if scores else None
            if split == "validation" and abs(baseline-readiness["models"]["query_token"]["recorded_validation_psnr"]) > 1e-4:
                raise ValueError("Validation base PSNR did not reproduce")
            partial.replace(path)
            record = {"status":"PASS","count":data.size,"target_identity":data.identity,
                      "contract_sha256":contract_sha,"sha256":digest(path),"bytes":path.stat().st_size,
                      "validation_base_psnr":baseline}
            write_json(info,record)
            records[split] = record
        manifest = {"status":"PASS","contract_sha256":contract_sha,"splits":records,
                    "array_bytes":sum(r["bytes"] for r in records.values()),"job_id":result["job_id"]}
        write_json(directory/"manifest.json",manifest)
        result.update(prediction_cache_complete=True,cache_reused=False,manifest=manifest)


def train(root, result, protected, sources, readiness, pins, stop_step, resume):
    root = Path(root)
    config = RefinerConfig()
    if stop_step is None or not 1 <= stop_step <= config.total_steps:
        raise ValueError("An explicit --stop-step within 1..5000 is required")
    directory, cache_dir = root/RUN, root/CACHE
    data = {}
    with locked(directory):
        if not resume and any(p.name != ".run.lock" for p in directory.iterdir()):
            raise ValueError("Existing optional run preserved; use --resume")
        if resume and not (directory/"latest.pt").exists():
            raise ValueError("No optional latest.pt to resume")
        with cache_context(root,protected,sources,readiness,pins) as context:
            manifest = verify_manifest(cache_dir,context[0])
        for name in ("contract.json","manifest.json"):
            path = cache_dir/name
            protected[str(path.relative_to(root))] = digest(path)
        for split in ("train","validation"):
            protected[str((cache_dir/(split+".npy")).relative_to(root))] = manifest["splits"][split]["sha256"]
        try:
            for split in ("train","validation"):
                data[split] = PredictionSplit(root,cache_dir,split,manifest)
            metric, weights = offline_lpips(root,"cuda")
            if weights != readiness["loss_weights"]:
                raise ValueError("Perceptual assets differ")
            provenance = {"source_sha256":sources,"protected_sha256":dict(protected),
                          "prediction_manifest_sha256":digest(cache_dir/"manifest.json"),
                          "train":data["train"].identity,"validation":data["validation"].identity,
                          "loss_weights":weights,"versions":result["versions"],
                          "runtime":{"cuda":torch.version.cuda,"cudnn":torch.backends.cudnn.version(),
                                     "capability":list(torch.cuda.get_device_capability(0))}}
            seed_everything(config.seed)
            trainer = make_trainer(config,data["train"],data["validation"],RefinerLoss(metric,config),"cuda",provenance)
            result["optimizer_created"] = True
            if resume:
                trainer.resume(directory)
            else:
                write_json(directory/"run.json",{"config":config.to_dict(),"provenance":provenance,
                           "architecture":trainer.model.architecture(),"base_sha256":pins["base_sha256"],
                           "selection":"earliest maximum validation PSNR of EMA; step 0 identity included"})
                initial = trainer.validate()
                expected = readiness["models"]["query_token"]["recorded_validation_psnr"]
                if abs(initial["mean_image_psnr"]-expected) > 1e-4:
                    raise ValueError("Refiner identity baseline did not reproduce")
                trainer.save(directory)
                print("Identity baseline:",initial,flush=True)
            if trainer.step > stop_step:
                raise ValueError("Existing checkpoint is beyond requested stop-step")
            result.update(optional_training_started=True,completed_steps=trainer.step)
            started, saved_step = trainer.step, trainer.step
            stopped = [False]
            def stop(signum,frame):
                stopped[0] = True
            previous = {s:signal.signal(s,stop) for s in (signal.SIGUSR1,signal.SIGTERM)}
            torch.cuda.reset_peak_memory_stats()
            begun = time.perf_counter()
            try:
                while trainer.step < stop_step and not stopped[0]:
                    update = trainer.update()
                    result["completed_steps"] = trainer.step
                    if trainer.step == 1 or trainer.step % config.log_every == 0:
                        print({k:v for k,v in update.items() if k!="batch_ids"},flush=True)
                    validated = trainer.step % config.validation_every == 0 or trainer.step == config.total_steps
                    if validated:
                        print("Validation EMA:",trainer.validate(),flush=True)
                    if validated or trainer.step % config.save_every == 0 or stopped[0]:
                        trainer.save(directory)
                        saved_step = trainer.step
                if saved_step != trainer.step:
                    trainer.save(directory)
            finally:
                for kind,handler in previous.items():
                    signal.signal(kind,handler)
            torch.cuda.synchronize()
            result.update(optional_training_started=True,optional_training_complete=trainer.step==config.total_steps,
                          completed_steps=trainer.step,updates_this_invocation=trainer.step-started,
                          stop_reason="signal" if stopped[0] else "requested_step",
                          training_loop_seconds=time.perf_counter()-begun,best=trainer.best,
                          validation_history=trainer.validation_history,run_directory=str(directory),
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                          selected_identity_baseline=trainer.best["step"]==0)
        finally:
            for split in data.values():
                split.close()
