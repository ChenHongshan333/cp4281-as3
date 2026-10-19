"""E4.2 CUDA inference; existing orbit assets and prior evaluations stay read-only."""

from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata as metadata
from pathlib import Path
import shutil
import uuid

import numpy as np
import torch

from cache_data import digest, json_digest, read_json, write_json
from encoding import encode_record
from evaluation.artifacts import atomic_numpy
from evaluation.orbit import ORBIT_DIRECTORY, orbit_spec, validate_frames
from evaluation.orbit_prediction import BATCH_SIZE, FRAMES, MODELS, MODEL_FILES, completed_model, prediction_spec, records_match, sequence_scores
from evaluation.protocol import metric_spec, validate_completion, validate_ema_metadata
from training.config import TrainConfig
from training.core import load_checkpoint, seed_everything
from training.data import prepare_batch
from training.runner import build_model

FORMAL_REPORT_SHA = "781d3e081165ba839b571d046fde6355ff8c9d6e381e71ab20bf4addf2979872"
TRUTH_REPORT_SHA = "9f0fa5840e7425f626ed9257ad1234f67952325b17fe5eafcc3c5c3dbef4fe6e"
VISUAL_REPORT_SHA = "7ea29e13d5ba6fc438f6ee8ee04741050995e35f1349ce02621e28b7abfcdec4"
SOURCES = ("evaluation/orbit_prediction.py", "evaluation/orbit_prediction_runner.py", "cluster/evaluate_orbit.py", "tests/test_orbit_prediction.py")


def _write_metrics(directory, prediction, target):
    frame_rows, pair_rows, summary = sequence_scores(prediction, target)
    write_json(directory / "per_frame.json", frame_rows)
    write_json(directory / "per_pair.json", pair_rows)
    write_json(directory / "summary.json", summary)
    for name, rows in (("per_frame.csv", frame_rows), ("per_pair.csv", pair_rows)):
        with (directory / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summary


def _predict(model, inputs, result):
    prediction = np.empty((FRAMES, 3, 128, 128), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, FRAMES, BATCH_SIZE):
            stop = start+BATCH_SIZE
            scene = torch.from_numpy(np.array(inputs[start:stop], copy=True)).to("cuda")
            pixels = model(scene)
            result["model_forward_calls"] += 1
            if (pixels.dtype != torch.float32 or tuple(pixels.shape) != (BATCH_SIZE, 3, 128, 128)
                    or not torch.isfinite(pixels).all().item() or pixels.min().item() < 0 or pixels.max().item() > 1):
                raise ValueError("Expected finite unquantized float32 RGB predictions in [0,1]")
            if start == 0:
                repeated = model(scene)
                result["model_forward_calls"] += 1
                if not torch.equal(pixels, repeated):
                    raise ValueError("Orbit first-batch repeatability check failed")
                del repeated
            prediction[start:stop] = pixels.cpu().numpy()
            del scene, pixels
    return prediction


def run(root, result):
    root = Path(root).resolve()
    truth_dir = root / ORBIT_DIRECTORY
    output = root / "outputs/orbit/e4_predictions_v1"
    output.mkdir(parents=True, exist_ok=True)
    protected = {}

    def protect(path, expected=None):
        checksum = digest(path)
        name = path.relative_to(root).as_posix()
        if (expected is not None and checksum != expected) or (name in protected and checksum != protected[name]):
            raise ValueError("Pinned/protected orbit input changed: " + name)
        protected[name] = checksum
        return checksum

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Use existing vipe Python through Slurm with one typed GPU")
    if shutil.disk_usage(output).free < 256*1024**2:
        raise OSError("Require 256 MiB shared-filesystem headroom (not a personal quota check)")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_everything(4281)
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        for path, mode, kind in ((output / ".run.lock", "a", fcntl.LOCK_EX),
                                 (truth_dir / ".render.lock", "r", fcntl.LOCK_SH)):
            lock = stack.enter_context(path.open(mode))
            fcntl.flock(lock, kind | fcntl.LOCK_NB)
        formal_path = root / "report/evaluation_metrics_971300.reported.json"
        protect(formal_path, FORMAL_REPORT_SHA)
        formal = read_json(formal_path)
        truth_report_path = root / "report/orbit_ground_truth_973453.reported.json"
        protect(truth_report_path, TRUTH_REPORT_SHA)
        truth = read_json(truth_report_path)
        visual_path = root / "report/orbit_truth_visual_973453.local.json"
        protect(visual_path, VISUAL_REPORT_SHA)
        visual = read_json(visual_path)
        if (formal["status"] != "PASS" or formal["job_id"] != "971300"
                or truth["status"] != "PASS" or truth["job_id"] != "973453" or not truth["ground_truth_complete"]
                or visual["status"] != "PASS" or not visual["ground_truth_stage_complete"]
                or visual["sha256"] != truth["audit"]["preview_sha256"]):
            raise ValueError("Expected completed original evaluation and reviewed ground truth")
        for name, checksum in formal["source_sha256"].items():
            protect(root / name, checksum)
        for name, checksum in truth["source_sha256"].items():
            protect(root / name, checksum)
        protect(truth_dir / "manifest.json", truth["manifest_sha256"])
        truth_manifest = read_json(truth_dir / "manifest.json")
        if truth_manifest["status"] != "PASS" or truth_manifest["contract_sha256"] != truth["contract_sha256"]:
            raise ValueError("Ground-truth manifest differs")
        for name, checksum in truth_manifest["files"].items():
            protect(truth_dir / name, checksum)
        protect(truth_dir / "contract.json", truth["contract_sha256"])
        truth_contract = read_json(truth_dir / "contract.json")
        if truth_contract["orbit_spec"] != orbit_spec():
            raise ValueError("Ground-truth orbit protocol differs")
        for name, checksum in truth_contract["protected_sha256"].items():
            protect(root / name, checksum)
        versions = {name: metadata.version(name) for name in formal["versions"]}
        if versions != formal["versions"]:
            raise ValueError("Runtime package versions differ from formal evaluation")
        runtime = {"torch": str(torch.__version__), "numpy": np.__version__,
                   "lpips": metadata.version("lpips"), "torchvision": metadata.version("torchvision"),
                   "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                   "capability": list(torch.cuda.get_device_capability(0))}
        completion = read_json(root / "report/training_completion_969358_969359.reported.json")
        runs, selections = {}, {}
        for name in MODELS:
            directory = root / "checkpoints" / (name+"_v1")
            lock = stack.enter_context((directory / ".run.lock").open("r"))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            for filename in ("run.json", "last_invocation.json"):
                path = directory / filename
                protect(path, formal["protected_sha256"][path.relative_to(root).as_posix()])
            run_record = read_json(directory / "run.json")
            chosen = validate_completion(read_json(directory / "last_invocation.json"), completion["models"][name])
            pinned = formal["checkpoint_identities"][name]
            if (TrainConfig(**run_record["config"]).to_dict() != TrainConfig(model=name).to_dict()
                    or run_record["provenance"]["runtime"] != runtime or chosen["sha256"] != pinned["sha256"]
                    or chosen["step"] != pinned["step"] or pinned != truth_contract["checkpoint_identities_for_later_step"][name]
                    or (directory / chosen["filename"]).relative_to(root).as_posix() != pinned["checkpoint"]):
                raise ValueError("Fixed EMA/config/runtime differs")
            protect(root / pinned["checkpoint"], pinned["sha256"])
            for filename, checksum in run_record["provenance"]["source_sha256"].items():
                protect(root / filename, checksum)
            runs[name], selections[name] = run_record, chosen
        for filename, expected in truth["audit"]["cache_sha256"].items():
            protect(truth_dir / "cache128" / filename, expected)
        images = np.load(truth_dir / "cache128/images.npy", mmap_mode="r", allow_pickle=False)
        inputs = np.load(truth_dir / "cache128/inputs.npy", mmap_mode="r", allow_pickle=False)
        stack.callback(images._mmap.close)
        stack.callback(inputs._mmap.close)
        if images.shape != (96,128,128,3) or images.dtype != np.uint8 or inputs.shape != (96,62) or inputs.dtype != np.float32:
            raise ValueError("Orbit cache shapes/dtypes differ")
        frames = [read_json(truth_dir / "metadata" / f"{i:08d}.json") for i in range(FRAMES)]
        base = read_json(root / truth_contract["base_metadata_path"])
        validate_frames(frames, base)
        for i, record in enumerate(frames):
            if not np.array_equal(inputs[i], encode_record(record)):
                raise ValueError("Orbit input row differs from its JSON")
        # Use the established CUDA uint8->float32 division, preserving E1 normalization.
        target = np.empty((FRAMES,3,128,128), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, FRAMES, BATCH_SIZE):
                scene, pixels = prepare_batch(images, inputs, list(range(start,start+BATCH_SIZE)), "cuda", 128)
                target[start:start+BATCH_SIZE] = pixels.cpu().numpy()
                del scene, pixels
        target.setflags(write=False)
        sources = {name: protect(root / name) for name in SOURCES}
        contract = {"prediction_spec": prediction_spec(), "metric_spec": metric_spec(), "source_sha256": sources,
                    "ground_truth_contract_sha256": truth["contract_sha256"], "ground_truth_manifest_sha256": truth["manifest_sha256"],
                    "ground_truth_cache_sha256": truth["audit"]["cache_sha256"], "visual_review_sha256": VISUAL_REPORT_SHA,
                    "checkpoint_identities": formal["checkpoint_identities"], "versions": versions, "runtime": runtime,
                    "target_float32_bytes_sha256": hashlib.sha256(target.tobytes()).hexdigest(),
                    "protected_sha256": dict(protected)}
        contract_sha = json_digest(contract)
        path = output / "contract.json"
        if path.exists():
            if read_json(path) != contract:
                raise ValueError("Existing E4 prediction contract differs; preserve it")
        elif any(p.name not in {".run.lock", "contract.json.tmp"} for p in output.iterdir()):
            raise ValueError("Unrecognized E4 prediction output without contract")
        else:
            write_json(path, contract)
        completed_path = output / "manifest.json"
        if completed_path.exists():
            completed = read_json(completed_path)
            if completed["status"] != "PASS" or completed["contract_sha256"] != contract_sha:
                raise ValueError("Completed orbit prediction manifest differs")
            for filename, checksum in completed["files"].items():
                if digest(output / filename) != checksum:
                    raise ValueError("Completed orbit prediction output changed: " + filename)
        result.update(prediction_spec=prediction_spec(), contract_sha256=contract_sha,
                      checkpoint_identities=formal["checkpoint_identities"], source_sha256=sources,
                      versions=versions, runtime=runtime, output_directory=str(output), models={},
                      cuda={"device":torch.cuda.get_device_name(0),"usable_memory_bytes":torch.cuda.get_device_properties(0).total_memory},
                      ground_truth_contract_sha256=truth["contract_sha256"], ground_truth_cache_sha256=truth["audit"]["cache_sha256"],
                      target_float32_bytes_sha256=contract["target_float32_bytes_sha256"])
        for name in MODELS:
            directory = output / name
            if not directory.resolve().is_relative_to(output):
                raise ValueError("Model output must stay inside the fixed prediction directory")
            saved = completed_model(directory, contract_sha, name)
            new = saved is None
            if new:
                if directory.exists() and any(directory.iterdir()):
                    partial = output / "partial"
                    partial.mkdir(exist_ok=True)
                    # Both resolved paths stay in this fixed prediction workspace.
                    destination = partial / (name+"_"+result["job_id"]+"_"+uuid.uuid4().hex)
                    if not directory.resolve().is_relative_to(output) or not destination.resolve().is_relative_to(output):
                        raise ValueError("Unsafe partial-result preservation path")
                    directory.rename(destination)
                directory.mkdir(exist_ok=True)
                state = load_checkpoint(root / formal["checkpoint_identities"][name]["checkpoint"])
                validate_ema_metadata(state, runs[name]["config"], runs[name]["provenance"], selections[name])
                model = build_model(TrainConfig(**runs[name]["config"])).eval().requires_grad_(False)
                model.load_state_dict(state["model"], strict=True)
                del state
                if (model.architecture() != runs[name]["architecture"]
                        or sum(p.numel() for p in model.parameters()) != formal["checkpoint_identities"][name]["parameter_count"]):
                    raise ValueError("Model architecture/parameter count differs")
                model.to("cuda")
                try:
                    prediction = _predict(model, inputs, result)
                finally:
                    model.cpu()
                    del model
                    torch.cuda.empty_cache()
                atomic_numpy(directory / "predictions.npy", prediction)
                summary = _write_metrics(directory, prediction, target)
                saved = {"status":"PASS", "model":name, "contract_sha256":contract_sha,
                         "evaluation_job_id":result["job_id"], "summary":summary,
                         "primary_forward_calls":12,"repeat_control_forward_calls":1,"first_batch_repeated_exact":True,
                         "files":{filename:digest(directory/filename) for filename in MODEL_FILES}}
                write_json(directory / "manifest.json", saved)
                del prediction
            saved = completed_model(directory, contract_sha, name)
            prediction = np.load(directory / "predictions.npy", mmap_mode="r", allow_pickle=False)
            try:
                if prediction.dtype != np.float32 or prediction.shape != (96,3,128,128):
                    raise ValueError("Saved orbit predictions shape/dtype differ")
                frames_scored, pairs_scored, summary = sequence_scores(prediction,target)
                if (not records_match(summary, saved["summary"])
                        or not records_match(frames_scored, read_json(directory/"per_frame.json"))
                        or not records_match(pairs_scored, read_json(directory/"per_pair.json"))):
                    raise ValueError("Saved unquantized predictions do not reproduce their metrics")
                summary = saved["summary"]  # Preserve original stored scores across a resumed allocation.
            finally:
                prediction._mmap.close()
            result["models"][name] = {"summary":summary,"new_frames":96 if new else 0,"reused_frames":0 if new else 96,
                                      "evaluation_job_id":saved["evaluation_job_id"],"first_batch_repeated_exact":True,
                                      "predictions_sha256":saved["files"]["predictions.npy"],
                                      "manifest_sha256":digest(directory/"manifest.json")}
            print(name, "mean orbit PSNR", summary["mean_image_psnr_db"], "E_temp", summary["E_temp"], flush=True)
        for name, expected in protected.items():
            if digest(root/name) != expected:
                raise ValueError("Protected orbit input changed: "+name)
        if json_digest(read_json(output / "contract.json")) != contract_sha:
            raise ValueError("Orbit prediction contract changed during evaluation")
        summary = {"status":"PASS","numerical_evaluation_complete":True,"E4_complete":False,
                   "video_created":False,"plots_created":False,"contract_sha256":contract_sha,
                   "checkpoint_identities":formal["checkpoint_identities"],
                   "models":{name:item["summary"] for name,item in result["models"].items()}}
        write_json(output/"summary.json",summary)
        files = {p.relative_to(output).as_posix():digest(p) for p in output.rglob("*")
                 if p.is_file() and p.name not in {".run.lock"} and p != output/"manifest.json"}
        write_json(output/"manifest.json",{"status":"PASS","contract_sha256":contract_sha,"files":files})
        result.update(status="PASS", numerical_evaluation_complete=True, protected_inputs_unchanged=True,
                      protected_sha256=protected, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                      manifest_sha256=digest(output/"manifest.json"),
                      artifact_bytes=sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
                      completed_at_utc=datetime.now(timezone.utc).isoformat())
