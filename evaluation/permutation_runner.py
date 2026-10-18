"""Frozen E6 evaluation only; original E1 predictions and artifacts stay read-only."""

from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import importlib.metadata as metadata
from math import fsum, isclose
from pathlib import Path
import shutil

import numpy as np
import torch

from cache_data import digest, json_digest, read_json, write_json
from evaluation.data import EvaluationSplit
from evaluation.metrics import per_image_psnr
from evaluation.permutation import (BATCH_SIZE, SCORES, PermutationStore, permutation_spec,
                                    reverse_active_slots, summarize, write_scores)
from evaluation.protocol import metric_spec, validate_completion, validate_ema_metadata
from training.config import TrainConfig
from training.core import load_checkpoint, seed_everything
from training.runner import build_model

REPORT_SHA = "781d3e081165ba839b571d046fde6355ff8c9d6e381e71ab20bf4addf2979872"
MODELS = ("query_token", "film_conv")


def run(root, result):
    root = Path(root).resolve()
    formal = root / "outputs/evaluation/formal_v1"
    output = root / "outputs/permutation/e6_v1"
    output.mkdir(parents=True, exist_ok=True)
    protected = {}

    def protect(path, expected=None):
        checksum = digest(path)
        name = str(path.relative_to(root))
        if (expected is not None and checksum != expected) or (name in protected and protected[name] != checksum):
            raise ValueError("Pinned/protected input differs: " + name)
        protected[name] = checksum
        return checksum

    if not torch.cuda.is_available():
        raise RuntimeError("Use the verified vipe interpreter in a typed Slurm GPU allocation")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_everything(4281)
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        lock = stack.enter_context((output / ".run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock = stack.enter_context((formal / ".run.lock").open("r"))
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        report_path = root / "report/evaluation_metrics_971300.reported.json"
        protect(report_path, REPORT_SHA)
        reported = read_json(report_path)
        if reported["status"] != "PASS" or reported["job_id"] != "971300":
            raise ValueError("Expected reviewed formal evaluation 971300")
        for name, checksum in reported["source_sha256"].items():
            protect(root / name, checksum)
        # Verify relevant existing provenance without opening other split arrays or LPIPS assets.
        for name, checksum in reported["protected_sha256"].items():
            if name.startswith("/") or name.startswith(".cache-training/"):
                continue
            if name.startswith("data/cache128/") and name not in ("data/cache128/contract.json", "data/cache128/manifest.json") and not name.startswith("data/cache128/test/"):
                continue
            protect(root / name, checksum)
        protect(formal / "manifest.json", reported["manifest_sha256"])
        original_manifest = read_json(formal / "manifest.json")
        if original_manifest["status"] != "PASS" or original_manifest["contract_sha256"] != reported["contract_sha256"]:
            raise ValueError("Formal manifest identity differs")

        def formal_file(relative):
            path = formal / relative
            protect(path, original_manifest["files"][relative])
            return path

        formal_contract = read_json(formal_file("contract.json"))
        formal_summary = read_json(formal_file("summary.json"))
        if (json_digest(formal_contract) != reported["contract_sha256"]
                or formal_summary["scores"] != reported["scores"]
                or formal_summary["checkpoint_identities"] != reported["checkpoint_identities"]
                or formal_contract["metric_spec"] != metric_spec()
                or formal_contract["evaluation_spec"]["batch_size"] != BATCH_SIZE):
            raise ValueError("Formal evaluation contract/summary differs")
        versions = {name: metadata.version(name) for name in reported["versions"]}
        if versions != reported["versions"]:
            raise ValueError("Runtime package versions differ from E1")
        runtime = {"torch": str(torch.__version__), "numpy": np.__version__,
                   "lpips": metadata.version("lpips"), "torchvision": metadata.version("torchvision"),
                   "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                   "capability": list(torch.cuda.get_device_capability(0))}
        if runtime != formal_contract["runtime"]:
            raise ValueError("CUDA/runtime differs from the frozen formal contract")
        completion = read_json(root / "report/training_completion_969358_969359.reported.json")
        runs, selections = {}, {}
        for name in MODELS:
            directory = root / "checkpoints" / (name + "_v1")
            lock = stack.enter_context((directory / ".run.lock").open("r"))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            invocation = read_json(directory / "last_invocation.json")
            run_record = read_json(directory / "run.json")
            selected = validate_completion(invocation, completion["models"][name])
            identity = reported["checkpoint_identities"][name]
            config = TrainConfig(**run_record["config"])
            if (config.to_dict() != TrainConfig(model=name).to_dict()
                    or selected["sha256"] != identity["sha256"] or selected["step"] != identity["step"]
                    or str((directory / selected["filename"]).relative_to(root)) != identity["checkpoint"]
                    or run_record["provenance"]["runtime"] != runtime):
                raise ValueError("Validation-selected EMA/config/runtime differs")
            protect(root / identity["checkpoint"], identity["sha256"])
            for filename, checksum in run_record["provenance"]["source_sha256"].items():
                protect(root / filename, checksum)
            runs[name], selections[name] = run_record, selected

        data = EvaluationSplit(root / "data/cache128", "test")
        stack.callback(data.close)
        result["splits_read"] = ["test"]
        if data.identity != formal_contract["cache_identities"]["test"]:
            raise ValueError("Test cache differs from E1")
        _, counts = reverse_active_slots(data.inputs)
        if not np.array_equal(counts, data.light_counts) or [int((counts == n).sum()) for n in (1, 2, 3, 4)] != [254, 253, 264, 229]:
            raise ValueError("Unexpected test light counts")
        original_predictions, original_scores = {}, {}
        for name in MODELS:
            relative = name + "/test/"
            phase = read_json(formal_file(relative + "manifest.json"))
            if (phase["status"] != "PASS" or phase["phase"]["contract_sha256"] != reported["contract_sha256"]
                    or phase["phase"]["predictor"] != name or phase["phase"]["split"] != "test"
                    or phase["phase"]["count"] != 1000 or phase["phase"]["batch_size"] != BATCH_SIZE):
                raise ValueError("Unexpected original test phase")
            rows = read_json(formal_file(relative + "per_image.json"))
            if len(rows) != data.size or [row["sample_id"] for row in rows] != list(range(data.size)) or [row["light_count"] for row in rows] != counts.tolist():
                raise ValueError("Saved E1 rows/IDs/light counts differ")
            for key in ("psnr", "ssim", "lpips"):
                if not isclose(fsum(row[key] for row in rows)/data.size,
                               reported["scores"]["test"][name]["overall"][key], rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError("Original per-image scores differ from E1")
            path = formal_file(relative + "predictions.npy")
            prediction = np.load(path, mmap_mode="r", allow_pickle=False)
            stack.callback(prediction._mmap.close)
            if prediction.shape != (1000, 3, 128, 128) or prediction.dtype != np.float32:
                raise ValueError("Expected unquantized float32 E1 predictions")
            original_predictions[name], original_scores[name] = prediction, rows
        sources = {name: protect(root / name) for name in
                   ("evaluation/permutation.py", "evaluation/permutation_runner.py",
                    "cluster/evaluate_permutation.py", "tests/test_permutation.py")}
        contract = {"permutation_spec": permutation_spec(), "source_sha256": sources,
                    "versions": versions, "runtime": runtime, "formal_report_sha256": REPORT_SHA,
                    "formal_contract_sha256": reported["contract_sha256"],
                    "formal_manifest_sha256": reported["manifest_sha256"],
                    "checkpoint_identities": reported["checkpoint_identities"], "protected_inputs": dict(protected)}
        contract_sha = json_digest(contract)
        contract_path = output / "contract.json"
        if contract_path.exists():
            if read_json(contract_path) != contract:
                raise ValueError("Existing E6 contract differs; preserve existing outputs")
        else:
            if any(p.name not in (".run.lock", "contract.json.tmp") for p in output.iterdir()):
                raise ValueError("Unrecognized existing E6 outputs")
            write_json(contract_path, contract)
        completed_path = output / "manifest.json"
        completed = read_json(completed_path) if completed_path.exists() else None
        if completed is not None:
            if completed["status"] != "PASS" or completed["contract_sha256"] != contract_sha:
                raise ValueError("Completed E6 manifest differs")
            for filename, checksum in completed["files"].items():
                if digest(output / filename) != checksum:
                    raise ValueError("Completed E6 file checksum mismatch: " + filename)
        elif shutil.disk_usage(root).free < 1024**3:
            raise RuntimeError("Need 1 GiB shared free space for E6 outputs (not a quota check)")
        result.update(permutation_spec=permutation_spec(), contract_sha256=contract_sha,
                      source_sha256=sources, checkpoint_identities=reported["checkpoint_identities"],
                      versions=versions, cuda={"runtime": torch.version.cuda, "device": torch.cuda.get_device_name(0),
                                             "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
                      phase_work={}, scores={}, output_directory=str(output))
        for name in MODELS:
            directory = output / name
            store = PermutationStore(directory, contract_sha, name, counts.tolist())
            records, model = [], None
            new_rows = reused_rows = forward_images = 0
            try:
                with torch.inference_mode():
                    for start in range(0, data.size, BATCH_SIZE):
                        stop = min(start+BATCH_SIZE, data.size)
                        record = store.load(start, stop)
                        if record is not None:
                            reused_rows += len(record["sample_ids"])
                        else:
                            if completed is not None:
                                raise ValueError("Missing committed E6 batch in completed output")
                            if model is None:
                                run_record = runs[name]
                                state = load_checkpoint(root / reported["checkpoint_identities"][name]["checkpoint"])
                                validate_ema_metadata(state, run_record["config"], run_record["provenance"], selections[name])
                                model = build_model(TrainConfig(**run_record["config"])).eval().requires_grad_(False)
                                model.load_state_dict(state["model"], strict=True)
                                if model.architecture() != run_record["architecture"] or sum(p.numel() for p in model.parameters()) != reported["checkpoint_identities"][name]["parameter_count"]:
                                    raise ValueError("Trained architecture/parameter count differs")
                                model.to("cuda")
                                del state
                            reversed_scene, batch_counts = reverse_active_slots(data.inputs[start:stop])
                            eligible = batch_counts >= 2
                            changed = model(torch.from_numpy(reversed_scene).to("cuda"))
                            result["model_forward_calls"] += 1
                            forward_images += stop-start
                            if changed.dtype != torch.float32:
                                raise ValueError("Expected float32 inference; autocast is not allowed")
                            changed = changed.cpu().numpy()
                            before = np.asarray(original_predictions[name][start:stop])
                            # Match E1's CUDA float32 /255 arithmetic exactly, rather than
                            # substituting a CPU NumPy division with potentially different rounding.
                            original_scene, target = data.batch(list(range(start, stop)), "cuda")
                            truth = target.cpu().numpy()
                            del original_scene, target
                            original = per_image_psnr(before, truth)
                            saved = np.asarray([row["psnr"] for row in original_scores[name][start:stop]])
                            if np.max(np.abs(original-saved)) > permutation_spec()["saved_before_psnr_tolerance_db"]:
                                raise ValueError("Saved original prediction PSNR does not reproduce E1")
                            if not np.isfinite(changed).all() or changed.min() < 0 or changed.max() > 1:
                                raise ValueError("Invalid reversed predictions")
                            controls = ~eligible
                            control_max = float(np.max(np.abs(changed[controls]-before[controls]))) if controls.any() else 0.0
                            values = {SCORES[0]: saved[eligible].tolist(),
                                      SCORES[1]: per_image_psnr(changed[eligible], truth[eligible]).tolist() if eligible.any() else [],
                                      SCORES[2]: per_image_psnr(before[eligible], changed[eligible]).tolist() if eligible.any() else []}
                            record = {"contract_sha256": contract_sha, "model": name, "start": start, "stop": stop,
                                      "sample_ids": np.arange(start, stop)[eligible].tolist(),
                                      "light_counts": batch_counts[eligible].tolist(), "scores": values,
                                      "one_light_control": {"count": int(controls.sum()), "max_abs_difference": control_max},
                                      "eligible_prediction_max_abs_difference": float(np.max(np.abs(changed[eligible]-before[eligible]))) if eligible.any() else 0.0,
                                      "evaluation_job_id": result["job_id"]}
                            record = store.commit(record, changed[eligible])
                            new_rows += int(eligible.sum())
                        records.append(record)
                        if stop % 128 == 0 or stop == data.size:
                            print(name, "E6", f"{stop}/{data.size}", f"new eligible={new_rows} reused={reused_rows}", flush=True)
                rows, summary = summarize(records)
                if (len(rows) != 746 or [row["sample_id"] for row in rows] != np.flatnonzero(counts >= 2).tolist()
                        or [summary["by_light_count"][str(n)]["count"] for n in (2, 3, 4)] != [253, 264, 229]
                        or summary["one_light_control"]["count"] != 254):
                    raise ValueError("E6 subset/group/control count mismatch")
                expected_files = {p.name for start in range(0, data.size, BATCH_SIZE) for p in store.paths(start)}
                actual_files = {p.name for p in directory.iterdir() if p.suffix in (".npy", ".json") and p.name.startswith(("batch_", "reversed_"))}
                if actual_files != expected_files:
                    raise ValueError("Unexpected/missing E6 batch files")
                if completed is None:
                    write_scores(directory, rows, summary)
                elif read_json(directory / "summary.json") != summary or read_json(directory / "per_image.json") != rows:
                    raise ValueError("Completed E6 score summary differs")
                result["scores"][name] = summary
                result["phase_work"][name] = {"new_eligible_images": new_rows, "reused_eligible_images": reused_rows,
                                             "new_forward_images_including_controls": forward_images,
                                             "evaluation_job_ids": sorted({row["evaluation_job_id"] for row in records})}
            finally:
                if model is not None:
                    model.cpu()
                    del model
                    torch.cuda.empty_cache()
        for filename, checksum in protected.items():
            if digest(root / filename) != checksum:
                raise ValueError("Protected E1/cache/checkpoint/source changed: " + filename)
        if completed is None:
            summary = {"status": "PASS", "scope": "E6", "contract_sha256": contract_sha,
                       "checkpoint_identities": reported["checkpoint_identities"], "scores": result["scores"],
                       "completed_at_utc": datetime.now(timezone.utc).isoformat()}
            write_json(output / "summary.json", summary)
            files = {str(p.relative_to(output)): digest(p) for p in output.rglob("*")
                     if p.is_file() and p.name not in (".run.lock", "manifest.json") and not p.name.endswith(".tmp")}
            write_json(completed_path, {"status": "PASS", "contract_sha256": contract_sha, "files": files})
        elif read_json(output / "summary.json")["scores"] != result["scores"]:
            raise ValueError("Completed E6 overall summary differs")
        result.update(status="PASS", scope="E6", protected_inputs_unchanged=True, protected_sha256=protected,
                      manifest_sha256=digest(completed_path), reused_completed_output=completed is not None,
                      artifact_bytes=sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
