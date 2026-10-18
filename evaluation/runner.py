"""Single frozen E1/E2/E5 run with reusable batch commits; no training or selection."""

from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import importlib.metadata as metadata
from pathlib import Path
import shutil

import numpy as np
import torch

from cache_data import digest, json_digest, read_json, write_json
from evaluation.artifacts import PhaseStore, atomic_numpy
from evaluation.baselines import mean_training_image, nearest_training_rows
from evaluation.data import EvaluationSplit
from evaluation.metrics import per_image_psnr, per_image_ssim, per_image_lpips
from evaluation.protocol import metric_spec, validate_completion, validate_ema_metadata
from evaluation.run_protocol import BATCH_SIZE, PREDICTORS, SPLITS, evaluation_spec
from training.config import TrainConfig
from training.core import load_checkpoint, seed_everything
from training.loss import offline_lpips
from training.runner import build_model


def _baseline_artifacts(directory, contract_sha, training, datasets):
    directory.mkdir(exist_ok=True)
    destination = directory / "manifest.json"
    if destination.exists():
        manifest = read_json(destination)
        if manifest["contract_sha256"] != contract_sha or manifest["status"] != "PASS":
            raise ValueError("Baseline artifact contract differs")
        for name, checksum in manifest["files"].items():
            if digest(directory / name) != checksum:
                raise ValueError("Saved baseline artifact changed: " + name)
    else:
        print("Fit baseline: exact mean of all 10000 training images", flush=True)
        atomic_numpy(directory / "mean_training_image.npy", mean_training_image(training.images))
        for split in SPLITS:
            print("Find nearest training rows for", split, "(float64, fixed 62-D)", flush=True)
            indices, distances = nearest_training_rows(training.inputs, datasets[split].inputs)
            atomic_numpy(directory / ("nearest_" + split + ".npz"),
                         {"sample_ids": np.arange(datasets[split].size, dtype=np.int64),
                          "training_sample_ids": indices, "euclidean_distance": distances}, archive=True)
        manifest = {"status": "PASS", "contract_sha256": contract_sha,
                    "files": {name: digest(directory / name) for name in
                              ("mean_training_image.npy", "nearest_test.npz", "nearest_ood.npz")}}
        write_json(destination, manifest)
    mean = np.load(directory / "mean_training_image.npy", allow_pickle=False)
    if mean.shape != (3, 128, 128) or mean.dtype != np.float32 or not np.isfinite(mean).all() or mean.min() < 0 or mean.max() > 1:
        raise ValueError("Invalid mean baseline artifact")
    nearest = {}
    for split in SPLITS:
        with np.load(directory / ("nearest_" + split + ".npz"), allow_pickle=False) as saved:
            ids, indices, distance = (saved[key].copy() for key in ("sample_ids", "training_sample_ids", "euclidean_distance"))
        if (not np.array_equal(ids, np.arange(datasets[split].size)) or indices.shape != ids.shape
                or indices.dtype != np.int64 or indices.min() < 0 or indices.max() >= training.size
                or distance.shape != ids.shape or distance.dtype != np.float64
                or not np.isfinite(distance).all() or distance.min() < 0):
            raise ValueError("Invalid nearest-training artifact")
        nearest[split] = indices
    return mean, nearest


def _score_phase(directory, contract_sha, predictor, split, data, training, model, mean, nearest, metric, job_id):
    store = PhaseStore(directory, contract_sha, predictor, split, data.light_counts, model is not None)
    records = []
    new_images = reused_images = 0
    try:
        with torch.inference_mode():
            for start in range(0, data.size, BATCH_SIZE):
                stop = min(start+BATCH_SIZE, data.size)
                record = store.load(start, stop)
                if record is not None:
                    reused_images += stop-start
                else:
                    scene, target = data.batch(list(range(start, stop)), "cuda")
                    if model is not None:
                        prediction = model(scene)
                    elif predictor == "mean_training":
                        prediction = torch.from_numpy(np.broadcast_to(mean, (stop-start, *mean.shape)).copy()).to("cuda")
                    elif predictor == "nearest_training":
                        _, prediction = training.batch(nearest[split][start:stop].tolist(), "cuda")
                    else:
                        raise ValueError("Unknown predictor")
                    if prediction.dtype != torch.float32:
                        raise ValueError("Formal prediction must remain float32")
                    pixels, target_pixels = prediction.cpu().numpy(), target.cpu().numpy()
                    values = {"psnr": per_image_psnr(pixels, target_pixels),
                              "ssim": per_image_ssim(pixels, target_pixels),
                              "lpips": per_image_lpips(metric, prediction, target)}
                    record = store.commit(start, stop, pixels, values, job_id)
                    new_images += stop-start
                    del scene, target, prediction, pixels, target_pixels
                records.append(record)
                if stop % 128 == 0 or stop == data.size:
                    print(predictor, split, f"{stop}/{data.size}",
                          f"new={new_images} reused={reused_images}", flush=True)
        manifest = store.finish(records)
        jobs = sorted({row["evaluation_job_id"] for row in records})
        return manifest, {"new_images": new_images, "reused_images": reused_images, "evaluation_job_ids": jobs}
    finally:
        store.close()


def run(root, result):
    root = Path(root).resolve()
    directory = root / "outputs/evaluation/formal_v1"
    directory.mkdir(parents=True, exist_ok=True)
    protected = {}

    def protect(path, expected=None):
        path = Path(path)
        checksum = digest(path)
        key = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        if (expected is not None and checksum != expected) or (key in protected and protected[key] != checksum):
            raise ValueError("Pinned/protected input differs: " + key)
        protected[key] = checksum
        return checksum

    with ExitStack() as stack:
        lock = stack.enter_context((directory / ".run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not torch.cuda.is_available():
            raise RuntimeError("Use verified vipe Python in a typed GPU Slurm allocation")
        if shutil.disk_usage(root).free < 2 * 1024**3:
            raise RuntimeError("Need 2 GiB shared-filesystem headroom for evaluation outputs (not a quota check)")
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        seed_everything(4281)
        readiness_path = root / "report/evaluation_check_971044.reported.json"
        readiness_sha = protect(readiness_path)
        readiness = read_json(readiness_path)
        if (readiness["status"] != "PASS" or readiness["job_id"] != "971044"
                or readiness["test_ood_read"] or readiness["metric_spec"] != metric_spec()):
            raise ValueError("Expected the reviewed validation-only readiness PASS 971044")
        for name, checksum in readiness["source_sha256"].items():
            protect(root / name, checksum)
        for name, checksum in readiness["protected_sha256"].items():
            if not name.startswith("data/cache128/validation/"):
                protect(root / name, checksum)
        versions = {name: metadata.version(name) for name in readiness["versions"]}
        if versions != readiness["versions"]:
            raise ValueError("Numerical/runtime versions differ from validated metrics")
        sources = ("evaluation/__init__.py", "evaluation/protocol.py", "evaluation/metrics.py",
                   "evaluation/run_protocol.py", "evaluation/baselines.py", "evaluation/data.py",
                   "evaluation/artifacts.py", "evaluation/runner.py", "cluster/evaluate_metrics.py",
                   "tests/test_evaluation.py", "tests/test_evaluation_run.py", "cluster/check_evaluation.py")
        source_hashes = {name: protect(root / name) for name in sources}
        completion = read_json(root / "report/training_completion_969358_969359.reported.json")
        runtime = {"torch": str(torch.__version__), "numpy": np.__version__,
                   "lpips": metadata.version("lpips"), "torchvision": metadata.version("torchvision"),
                   "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                   "capability": list(torch.cuda.get_device_capability(0))}
        metric, weights = offline_lpips(root, "cuda")
        models, selected_models, runs = {}, {}, {}
        # Validate/load both EMA states before any test/OOD cache access.
        for name in ("query_token", "film_conv"):
            run_dir = root / "checkpoints" / (name + "_v1")
            training_lock = stack.enter_context((run_dir / ".run.lock").open("r"))
            fcntl.flock(training_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            invocation, run_record = read_json(run_dir / "last_invocation.json"), read_json(run_dir / "run.json")
            selected = validate_completion(invocation, completion["models"][name])
            checkpoint = run_dir / selected["filename"]
            pinned = readiness["models"][name]
            if (protect(checkpoint, selected["sha256"]) != pinned["sha256"] or selected["step"] != pinned["step"]
                    or run_record["provenance"]["runtime"] != runtime
                    or run_record["provenance"]["loss_weights"] != weights):
                raise ValueError("Selected EMA/runtime differs from readiness check")
            config = TrainConfig(**run_record["config"])
            if config.to_dict() != TrainConfig(model=name).to_dict():
                raise ValueError("Formal config changed")
            state = load_checkpoint(checkpoint)
            validate_ema_metadata(state, config.to_dict(), run_record["provenance"], selected)
            model = build_model(config).eval().requires_grad_(False)
            model.load_state_dict(state["model"], strict=True)
            if model.architecture() != run_record["architecture"]:
                raise ValueError("Architecture differs from trained model")
            del state
            models[name], runs[name] = model, run_record
            selected_models[name] = {"checkpoint": str(checkpoint.relative_to(root)), "sha256": pinned["sha256"],
                                     "step": selected["step"], "weights": "EMA",
                                     "parameter_count": sum(p.numel() for p in model.parameters())}
        datasets = {}
        for split in ("train", *SPLITS):
            result["splits_read"].append(split)
            for filename in ("manifest.json", "sources.json", "images.npy", "inputs.npy"):
                protect(root / "data/cache128" / split / filename)
            data = EvaluationSplit(root / "data/cache128", split)
            stack.callback(data.close)
            datasets[split] = data
        for run_record in runs.values():
            if run_record["provenance"]["train"] != datasets["train"].identity:
                raise ValueError("Training baseline cache differs from model training")
        contract = {"evaluation_spec": evaluation_spec(), "metric_spec": metric_spec(),
                    "readiness_sha256": readiness_sha, "checkpoints": selected_models, "versions": versions,
                    "runtime": runtime, "source_sha256": source_hashes, "loss_weights": weights,
                    "cache_identities": {name: data.identity for name, data in datasets.items()}}
        contract_sha = json_digest(contract)
        contract_path = directory / "contract.json"
        if contract_path.exists():
            if read_json(contract_path) != contract:
                raise ValueError("Existing evaluation contract differs; no automatic rerun/tuning")
        else:
            if any(p.name not in (".run.lock", "contract.json.tmp") for p in directory.iterdir()):
                raise ValueError("Unrecognized existing evaluation outputs; preserve them")
            write_json(contract_path, contract)
        completed_path = directory / "manifest.json"
        completed = read_json(completed_path) if completed_path.exists() else None
        if completed is not None:
            if completed["status"] != "PASS" or completed["contract_sha256"] != contract_sha:
                raise ValueError("Completed evaluation contract differs")
            for name, checksum in completed["files"].items():
                if digest(directory / name) != checksum:
                    raise ValueError("Completed evaluation artifact changed: " + name)
        mean, nearest = _baseline_artifacts(directory / "baselines", contract_sha, datasets["train"], datasets)
        result.update(contract_sha256=contract_sha, source_sha256=source_hashes,
                      output_directory=str(directory), checkpoint_identities=selected_models,
                      versions=versions, cuda={"runtime": torch.version.cuda, "device": torch.cuda.get_device_name(0),
                                             "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
                      phase_work={})
        scores, phase_files, jobs = {split: {} for split in SPLITS}, {}, set()
        torch.cuda.reset_peak_memory_stats()
        for predictor in PREDICTORS:
            model = models.get(predictor)
            if model is not None:
                model.to("cuda")
            for split in SPLITS:
                relative = Path(predictor) / split
                manifest, work = _score_phase(directory / relative, contract_sha, predictor, split,
                                              datasets[split], datasets["train"], model, mean, nearest,
                                              metric, result["job_id"])
                scores[split][predictor] = manifest["summary"]
                result["phase_work"][predictor + "/" + split] = work
                jobs.update(work["evaluation_job_ids"])
                phase_files[str(relative / "manifest.json")] = digest(directory / relative / "manifest.json")
                for name, checksum in {**manifest["files"], **manifest["batch_sha256"]}.items():
                    phase_files[str(relative / name)] = checksum
            if model is not None:
                model.cpu()
                torch.cuda.empty_cache()
        for name, checksum in protected.items():
            if digest(root / name) != checksum:
                raise ValueError("Protected source/cache/checkpoint/weight changed: " + name)
        for split in SPLITS:
            for predictor in PREDICTORS:
                entry = scores[split][predictor]
                if (entry["overall"]["count"] != datasets[split].size
                        or sum(row["count"] for row in entry["by_light_count"].values()) != datasets[split].size):
                    raise ValueError("Overall/group count mismatch")
        summary_path = directory / "summary.json"
        if completed is None:
            summary = {"status": "PASS", "scope": ["E1", "E2", "E5"], "contract_sha256": contract_sha,
                       "metric_spec": metric_spec(), "evaluation_spec": evaluation_spec(),
                       "checkpoint_identities": selected_models, "scores": scores,
                       "evaluation_job_ids": sorted(jobs), "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                       "protected_inputs_unchanged": True, "training_started": False, "parameter_updates": 0}
            write_json(summary_path, summary)
            baseline_manifest = read_json(directory / "baselines/manifest.json")
            files = {"contract.json": digest(contract_path), "summary.json": digest(summary_path),
                     "baselines/manifest.json": digest(directory / "baselines/manifest.json"), **phase_files,
                     **{"baselines/"+name: checksum for name, checksum in baseline_manifest["files"].items()}}
            write_json(completed_path, {"status": "PASS", "contract_sha256": contract_sha, "files": files,
                                       "evaluation_job_ids": sorted(jobs)})
        else:
            summary = read_json(summary_path)
            if summary["scores"] != scores or summary["checkpoint_identities"] != selected_models:
                raise ValueError("Completed summary differs from committed scores")
        result.update(status="PASS", scope=["E1", "E2", "E5"], scores=scores,
                      protected_inputs_unchanged=True, protected_sha256=protected,
                      summary=str(summary_path), manifest=str(completed_path),
                      manifest_sha256=digest(completed_path),
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                      artifact_bytes=sum(p.stat().st_size for p in directory.rglob("*") if p.is_file()))
