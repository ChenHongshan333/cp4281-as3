"""Submit independent formal runs, after local and Slurm validation; stdlib only."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.config import TrainConfig

PYTHON = Path("/home/h/hongshan/miniconda3/envs/vipe/bin/python")
MODELS = {"query_token": ("as3_qtok", "12:00:00"), "film_conv": ("as3_film", "06:00:00")}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preflight(root, models, resume):
    report = read_json(root / "report/training_profile_result.reported.json")
    if report["status"] != "PASS" or report["job_id"] != "969218":
        raise ValueError("Expected the reviewed resource-profile result 969218")
    for name, expected in report["source_sha256"].items():
        if sha256(root / name) != expected:
            raise ValueError("Source differs from the reviewed resource profile: " + name)
    for model in models:
        config = read_json(root / "training/configs" / (model + ".json"))
        if (TrainConfig(**config).to_dict() != TrainConfig(model=model).to_dict()
                or config != report["models"][model]["proposed_config"]):
            raise ValueError("Formal config differs from the reviewed recipe: " + model)
        directory = root / "checkpoints" / (model + "_v1")
        if resume:
            if not (directory / "latest.pt").is_file():
                raise FileNotFoundError("No latest.pt to resume: " + str(directory))
        elif directory.exists() and any(p.name != ".run.lock" for p in directory.iterdir()):
            raise ValueError("Existing run; inspect it and use --resume: " + str(directory))
    if not os.access(PYTHON, os.X_OK):
        raise FileNotFoundError("Verified vipe interpreter missing: " + str(PYTHON))
    # Do not import torch on the login node. The runner verifies weights and caches on compute.
    for name in ("data/cache128/manifest.json", "data/cache128/contract.json",
                 ".cache-training/torch/hub/checkpoints/vgg16-397923af.pth"):
        if not (root / name).is_file():
            raise FileNotFoundError("Required existing artifact missing: " + name)
    if shutil.disk_usage(root).free < 4 * 1024**3:
        raise RuntimeError("Need 4 GiB shared-filesystem headroom for checkpoints (not a quota check)")


def command(root, model, resume):
    name, duration = MODELS[model]
    return ["sbatch", "--parsable", "--job-name=" + name, "--time=" + duration,
            "--chdir=" + str(root), "--output=" + str(root / "outputs/training" / (model + "_%j.log")),
            str(root / "cluster/train.sbatch"), model, "resume" if resume else "start"]


def checked(args, root):
    result = subprocess.run(args, cwd=root, text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError("Command failed: " + " ".join(args) + "\n" + result.stdout + result.stderr)
    return result


def submit(root, models, resume=False, check_only=False):
    """Caller holds the submission lock. Validate all jobs before submitting any."""
    preflight(root, models, resume)
    checked(["bash", "-n", str(root / "cluster/train.sbatch")], root)
    active = checked(["squeue", "--noheader", "--user=" + str(os.getuid()),
                      "--name=" + ",".join(MODELS[m][0] for m in models),
                      "--format=%j|%A|%T"], root).stdout.strip()
    if active:
        raise RuntimeError("Selected formal job already queued/running; inspect before resubmitting:\n" + active)
    commands = [command(root, model, resume) for model in models]
    for args in commands:
        result = checked([args[0], "--test-only", *args[1:]], root)
        print("Slurm validation:", result.stdout.strip(), result.stderr.strip(), flush=True)
    if check_only:
        print("CHECK_ONLY_PASS: no job submitted", flush=True)
        return []
    receipts = []
    for model, args in zip(models, commands):
        result = checked(args, root)
        response = result.stdout.strip()
        job_id = response.split(";", 1)[0]
        # Print the raw scheduler reply first: retain it even if receipt writing fails.
        print("SBATCH_RESPONSE", model, response, flush=True)
        if not job_id.isdecimal():
            raise RuntimeError("Unexpected sbatch response; inspect squeue before retrying: " + response)
        receipt = {"submitted_at_utc": datetime.now(timezone.utc).isoformat(), "job_id": job_id,
                   "model": model, "mode": "resume" if resume else "start", "command": args,
                   "config_sha256": sha256(root / "training/configs" / (model + ".json")),
                   "batch_script_sha256": sha256(root / "cluster/train.sbatch"),
                   "log": str(root / "outputs/training" / (model + "_" + job_id + ".log")),
                   "run_dir": str(root / "checkpoints" / (model + "_v1"))}
        with (root / "outputs/training/submissions.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(receipt, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        receipts.append(receipt)
        print(json.dumps(receipt, indent=2), flush=True)
    return receipts


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["both", *MODELS], default="both")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.resume and args.model == "both":
        parser.error("Resume one inspected run at a time with --model")
    models = list(MODELS) if args.model == "both" else [args.model]
    (ROOT / "outputs/training").mkdir(parents=True, exist_ok=True)
    with (ROOT / "outputs/training/.submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        submit(ROOT, models, args.resume, args.check_only)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print("SUBMISSION_STOPPED:", error, file=sys.stderr, flush=True)
        print("Inspect outputs/training/submissions.jsonl and squeue before retrying. "
              "A previously submitted job is not cancelled.", file=sys.stderr, flush=True)
        sys.exit(1)
