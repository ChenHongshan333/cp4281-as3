"""E7.1 fixed-EMA network speed; validation encodings only, no targets or metrics."""

from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata as metadata
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from cache_data import COUNTS, digest, json_digest, read_json, write_json
from encoding import encoding_spec
from preprocessing import preprocessing_spec
from evaluation.protocol import validate_completion, validate_ema_metadata
from evaluation.speed import BATCHES, WARMUP, REPETITIONS, measure_forwards, speed_spec, summarize_timing, validate_case
from training.config import TrainConfig
from training.core import load_checkpoint, seed_everything
from training.runner import build_model

REPORT_SHA = "781d3e081165ba839b571d046fde6355ff8c9d6e381e71ab20bf4addf2979872"


def hardware_snapshot():
    result = {}
    for name, args in (("devices", ["nvidia-smi", "-L"]),
                       ("parent_gpu_and_driver", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])):
        try:
            response = subprocess.run(args, capture_output=True, text=True, timeout=15, check=False)
            result[name] = {"exit_code": response.returncode, "stdout": response.stdout.strip(), "stderr": response.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired) as error:
            result[name] = {"error": repr(error)}
    return result


def run(root, result):
    root = Path(root).resolve()
    output = root / "outputs/speed" / ("network_" + result["job_id"])
    output.mkdir(parents=True, exist_ok=True)
    protected = {}

    def protect(path, expected=None):
        checksum = digest(path)
        name = str(path.relative_to(root))
        if (expected is not None and checksum != expected) or (name in protected and protected[name] != checksum):
            raise ValueError("Pinned/protected speed input differs: " + name)
        protected[name] = checksum
        return checksum

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Use the verified vipe interpreter in a one-GPU Slurm allocation")
    if os.environ.get("CUDA_LAUNCH_BLOCKING", "0") not in ("", "0"):
        raise RuntimeError("Unset CUDA_LAUNCH_BLOCKING for the prescribed timing protocol")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_everything(4281)
    properties = torch.cuda.get_device_properties(0)
    cuda = {"runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": torch.cuda.get_device_name(0), "usable_memory_bytes": properties.total_memory,
            "capability": list(torch.cuda.get_device_capability(0)), "uuid": str(getattr(properties, "uuid", "unavailable"))}
    with ExitStack() as stack:
        lock = stack.enter_context((output / ".run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Never mix a partial case or a completed timing set with a later allocation.
        if any(p.name != ".run.lock" for p in output.iterdir()):
            raise ValueError("Job-specific speed directory already contains results; preserve it, do not overwrite")
        report_path = root / "report/evaluation_metrics_971300.reported.json"
        protect(report_path, REPORT_SHA)
        reported = read_json(report_path)
        if reported["status"] != "PASS" or reported["job_id"] != "971300":
            raise ValueError("Expected the reviewed fixed-checkpoint evaluation")
        for name, checksum in reported["source_sha256"].items():
            protect(root / name, checksum)
        readiness_path = root / "report/evaluation_check_971044.reported.json"
        protect(readiness_path, reported["protected_sha256"][str(readiness_path.relative_to(root))])
        readiness = read_json(readiness_path)
        if readiness["status"] != "PASS" or readiness["job_id"] != "971044" or readiness["test_ood_read"]:
            raise ValueError("Expected passing validation-only readiness")
        completion_path = root / "report/training_completion_969358_969359.reported.json"
        protect(completion_path, reported["protected_sha256"][str(completion_path.relative_to(root))])
        completion = read_json(completion_path)
        versions = {name: metadata.version(name) for name in reported["versions"]}
        if versions != reported["versions"]:
            raise ValueError("Runtime versions differ from formal quality evaluation")
        runtime = {"torch": str(torch.__version__), "numpy": np.__version__,
                   "lpips": metadata.version("lpips"), "torchvision": metadata.version("torchvision"),
                   "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                   "capability": list(torch.cuda.get_device_capability(0))}

        cache = root / "data/cache128"
        for relative in ("contract.json", "manifest.json", "validation/manifest.json", "validation/inputs.npy", "validation/sources.json"):
            path = cache / relative
            protect(path, readiness["protected_sha256"][str(path.relative_to(root))])
        cache_contract = read_json(cache / "contract.json")
        completed_cache = read_json(cache / "manifest.json")
        validation_manifest = read_json(cache / "validation/manifest.json")
        identity = {"split": "validation", "rows_used": 1000, "sha256": validation_manifest["sha256"],
                    "contract_sha256": digest(cache / "contract.json")}
        if (completed_cache["status"] != "PASS" or completed_cache["contract"] != cache_contract
                or cache_contract["counts"] != COUNTS or cache_contract["encoding"] != encoding_spec()
                or cache_contract["preprocessing"] != preprocessing_spec()
                or validation_manifest["status"] != "complete" or validation_manifest["split"] != "validation"
                or validation_manifest["count"] != 1000 or validation_manifest["contract_sha256"] != json_digest(cache_contract)
                or identity != readiness["validation_cache_identity"]):
            raise ValueError("Validation encoding cache identity differs")
        rows = read_json(cache / "validation/sources.json")
        if len(rows) != 1000 or [r["sample_id"] for r in rows] != list(range(1000)):
            raise ValueError("Validation input rows are not row i = sample_id i")
        inputs = np.load(cache / "validation/inputs.npy", mmap_mode="r", allow_pickle=False)
        stack.callback(inputs._mmap.close)
        if inputs.shape != (1000, 62) or inputs.dtype != np.float32 or not np.isfinite(inputs).all():
            raise ValueError("Invalid validation input matrix")
        scenes = np.array(inputs[:64], copy=True)
        result["encodings_read"] = {"split": "validation", "selected_sample_ids": list(range(64)),
                                    "selected_float32_bytes_sha256": hashlib.sha256(scenes.tobytes()).hexdigest()}
        runs, selected = {}, {}
        for name in ("query_token", "film_conv"):
            directory = root / "checkpoints" / (name + "_v1")
            lock = stack.enter_context((directory / ".run.lock").open("r"))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            for filename in ("run.json", "last_invocation.json"):
                path = directory / filename
                protect(path, reported["protected_sha256"][str(path.relative_to(root))])
            run_record = read_json(directory / "run.json")
            chosen = validate_completion(read_json(directory / "last_invocation.json"), completion["models"][name])
            pinned = reported["checkpoint_identities"][name]
            if (TrainConfig(**run_record["config"]).to_dict() != TrainConfig(model=name).to_dict()
                    or run_record["provenance"]["runtime"] != runtime
                    or run_record["provenance"]["validation"] != identity
                    or chosen["sha256"] != pinned["sha256"] or chosen["step"] != pinned["step"]
                    or str((directory / chosen["filename"]).relative_to(root)) != pinned["checkpoint"]):
                raise ValueError("Selected EMA, quality configuration, cache or runtime differs")
            protect(root / pinned["checkpoint"], pinned["sha256"])
            for filename, checksum in run_record["provenance"]["source_sha256"].items():
                protect(root / filename, checksum)
            runs[name], selected[name] = run_record, chosen
        sources = {name: protect(root / name) for name in
                   ("evaluation/speed.py", "evaluation/speed_runner.py", "cluster/benchmark_network.py", "tests/test_speed.py")}
        environment = {name: os.environ.get(name) for name in
                       ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES",
                        "CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
        contract = {"speed_spec": speed_spec(), "source_sha256": sources, "versions": versions,
                    "runtime": runtime, "cuda": cuda, "environment": environment, "formal_report_sha256": REPORT_SHA,
                    "checkpoint_identities": reported["checkpoint_identities"],
                    "validation_input_selection": result["encodings_read"], "protected_inputs": dict(protected)}
        contract_sha = json_digest(contract)
        write_json(output / "contract.json", contract)
        result.update(speed_spec=speed_spec(), checkpoint_identities=reported["checkpoint_identities"],
                      source_sha256=sources, versions=versions, cuda=cuda, environment=environment,
                      contract_sha256=contract_sha, hardware_before=hardware_snapshot(), cases={}, output_directory=str(output))
        for name in ("query_token", "film_conv"):
            run_record = runs[name]
            state = load_checkpoint(root / reported["checkpoint_identities"][name]["checkpoint"])
            validate_ema_metadata(state, run_record["config"], run_record["provenance"], selected[name])
            model = build_model(TrainConfig(**run_record["config"])).eval().requires_grad_(False)
            model.load_state_dict(state["model"], strict=True)
            del state
            if (model.architecture() != run_record["architecture"]
                    or sum(p.numel() for p in model.parameters()) != reported["checkpoint_identities"][name]["parameter_count"]):
                raise ValueError("Architecture/parameter count differs from selected model")
            model.to("cuda")
            try:
                with torch.inference_mode():
                    for batch_size in BATCHES:
                        scene = torch.from_numpy(scenes[:batch_size].copy()).to("cuda")
                        # Output validation and repeatability are outside all timed intervals.
                        first, second = model(scene), model(scene)
                        result["model_forward_calls"] += 2
                        if (first.shape != (batch_size, 3, 128, 128) or first.dtype != torch.float32
                                or not torch.isfinite(first).all().item() or first.min().item() < 0 or first.max().item() > 1
                                or not torch.equal(first, second)):
                            raise ValueError("Invalid/non-repeatable float32 128px inference")
                        del first, second
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        measurement = measure_forwards(lambda: model(scene), torch.cuda.synchronize,
                                                       lambda: torch.cuda.Event(enable_timing=True), time.perf_counter)
                        result["model_forward_calls"] += WARMUP+REPETITIONS
                        measurement.update(model=name, batch_size=batch_size, output_shape=[batch_size, 3, 128, 128],
                                           output_dtype="float32", repeated_output_exact=True,
                                           input_sample_ids=list(range(batch_size)),
                                           peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                                           peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                                           contract_sha256=contract_sha, benchmark_job_id=result["job_id"])
                        measurement["summary"] = summarize_timing(measurement["wall_batch_ms_samples"],
                                                                  measurement["cuda_batch_ms_samples"], batch_size)
                        validate_case(measurement)
                        key = name + "/batch_" + str(batch_size)
                        result["cases"][key] = measurement
                        directory = output / name
                        directory.mkdir(exist_ok=True)
                        write_json(directory / ("batch_" + str(batch_size) + ".json"), measurement)
                        print(key, "mean wall ms/image", measurement["summary"]["wall_ms_per_image"]["mean"],
                              "mean CUDA ms/image", measurement["summary"]["cuda_ms_per_image"]["mean"], flush=True)
                        del scene
            finally:
                model.cpu()
                del model
                torch.cuda.empty_cache()
        if len(result["cases"]) != 4 or result["model_forward_calls"] != 488:
            raise ValueError("Expected four fixed timing cases, 488 sanity/warmup/measured forwards")
        result["hardware_after"] = hardware_snapshot()
        for filename, checksum in protected.items():
            if digest(root / filename) != checksum:
                raise ValueError("Protected speed input changed: " + filename)
        summary = {"status": "PASS", "scope": "E7.1 network only", "contract_sha256": contract_sha,
                   "cuda": cuda, "checkpoint_identities": reported["checkpoint_identities"],
                   "cases": {key: value["summary"] for key, value in result["cases"].items()},
                   "cycles_measured": False, "E7_complete": False,
                   "completed_at_utc": datetime.now(timezone.utc).isoformat()}
        write_json(output / "summary.json", summary)
        files = {str(p.relative_to(output)): digest(p) for p in output.rglob("*") if p.is_file() and p.name != ".run.lock"}
        write_json(output / "manifest.json", {"status": "PASS", "contract_sha256": contract_sha, "files": files})
        result.update(status="PASS", scope="E7.1 network only", protected_inputs_unchanged=True,
                      protected_sha256=protected, manifest_sha256=digest(output / "manifest.json"),
                      artifact_bytes=sum(p.stat().st_size for p in output.rglob("*") if p.is_file()))
