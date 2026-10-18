"""E3 figures from committed test predictions; CPU only, no model/metric evaluation."""

from contextlib import ExitStack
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs/qualitative/.mplconfig"))


def check(result):
    import fcntl
    import numpy as np
    from PIL import Image
    from cache_data import digest, json_digest, read_json, write_json
    from evaluation.qualitative import (PAGE_SIZE, RANDOM_IDS, native_triptych, qualitative_spec,
                                        render_page, save_pdf, select_examples)

    formal = ROOT / "outputs/evaluation/formal_v1"
    output = ROOT / "outputs/qualitative/e3_v1"
    output.mkdir(parents=True, exist_ok=True)
    protected = {}

    def protect(path, expected=None):
        checksum = digest(path)
        name = str(path.relative_to(ROOT))
        if (expected is not None and expected != checksum) or (name in protected and protected[name] != checksum):
            raise ValueError("Pinned/protected input differs: " + name)
        protected[name] = checksum
        return checksum

    def publish(temporary, final):
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        temporary.replace(final)

    def save_png(image, path):
        temporary = path.with_name(path.name + ".tmp")
        image.save(temporary, format="PNG")
        publish(temporary, path)
        with Image.open(path) as decoded:
            if decoded.mode != "RGB" or not np.array_equal(np.asarray(decoded), np.asarray(image)):
                raise ValueError("Lossless PNG round-trip check failed")

    with ExitStack() as stack:
        lock = stack.enter_context((output / ".run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source_lock = stack.enter_context((formal / ".run.lock").open("r"))
        fcntl.flock(source_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if shutil.disk_usage(ROOT).free < 256 * 1024**2:
            raise RuntimeError("Need 256 MiB shared free space for figures (not a quota check)")
        report_path = ROOT / "report/evaluation_metrics_971300.reported.json"
        report_sha = protect(report_path)
        reported = read_json(report_path)
        if reported["status"] != "PASS" or reported["job_id"] != "971300":
            raise ValueError("Expected reviewed E1/E2/E5 PASS 971300")
        for name, checksum in reported["source_sha256"].items():
            protect(ROOT / name, checksum)
        protect(formal / "manifest.json", reported["manifest_sha256"])
        manifest = read_json(formal / "manifest.json")
        if manifest["status"] != "PASS" or manifest["contract_sha256"] != reported["contract_sha256"]:
            raise ValueError("Formal evaluation manifest differs")

        def formal_file(relative):
            path = formal / relative
            protect(path, manifest["files"][relative])
            return path

        contract = read_json(formal_file("contract.json"))
        if json_digest(contract) != reported["contract_sha256"]:
            raise ValueError("Formal evaluation contract differs")
        summary = read_json(formal_file("summary.json"))
        if summary["scores"] != reported["scores"] or summary["checkpoint_identities"] != reported["checkpoint_identities"]:
            raise ValueError("Formal score/checkpoint summary differs from reported evaluation")
        truth_path = ROOT / "data/cache128/test/images.npy"
        protect(truth_path, reported["protected_sha256"]["data/cache128/test/images.npy"])
        truth = np.load(truth_path, mmap_mode="r", allow_pickle=False)
        stack.callback(truth._mmap.close)
        if truth.shape != (1000, 128, 128, 3) or truth.dtype != np.uint8:
            raise ValueError("Expected the original verified test cache")
        models = {}
        selections = {}
        for name in ("query_token", "film_conv"):
            relative = name + "/test/"
            phase = read_json(formal_file(relative + "manifest.json"))
            if (phase["status"] != "PASS" or phase["phase"]["contract_sha256"] != reported["contract_sha256"]
                    or phase["phase"]["predictor"] != name or phase["phase"]["split"] != "test"
                    or phase["phase"]["count"] != 1000):
                raise ValueError("Unexpected test prediction phase")
            rows = read_json(formal_file(relative + "per_image.json"))
            if len(rows) != 1000:
                raise ValueError("Expected all 1000 saved per-image score rows")
            selected = select_examples(rows)
            if selected["random_ids"] != RANDOM_IDS:
                raise ValueError("Random selection differs from the fixed E3 IDs")
            for metric in ("psnr", "ssim", "lpips"):
                if not math.isclose(math.fsum(row[metric] for row in rows)/1000,
                                    reported["scores"]["test"][name]["overall"][metric], abs_tol=1e-12, rel_tol=1e-12):
                    raise ValueError("Saved per-image score mean differs from E1")
            prediction_path = formal_file(relative + "predictions.npy")
            prediction = np.load(prediction_path, mmap_mode="r", allow_pickle=False)
            stack.callback(prediction._mmap.close)
            if prediction.shape != (1000, 3, 128, 128) or prediction.dtype != np.float32:
                raise ValueError("Expected saved float32 BCHW model predictions")
            selected["rows"] = {kind: [rows[i] for i in selected[kind + "_ids"]] for kind in ("random", "worst")}
            selections[name] = selected
            models[name] = prediction
        source_names = ("evaluation/qualitative.py", "cluster/make_qualitative.py", "tests/test_qualitative.py")
        sources = {name: protect(ROOT / name) for name in source_names}
        versions = {name: metadata.version(name) for name in ("numpy", "Pillow", "matplotlib")}
        output_contract = {"qualitative_spec": qualitative_spec(), "source_sha256": sources, "versions": versions,
                           "formal_report_sha256": report_sha, "formal_manifest_sha256": reported["manifest_sha256"],
                           "formal_contract_sha256": reported["contract_sha256"],
                           "checkpoint_identities": reported["checkpoint_identities"],
                           "protected_inputs": dict(protected), "selection": selections}
        output_contract_sha = json_digest(output_contract)
        contract_path = output / "contract.json"
        if contract_path.exists():
            if read_json(contract_path) != output_contract:
                raise ValueError("Existing E3 output contract differs; preserve existing figures")
        else:
            if any(p.name not in (".run.lock", "contract.json.tmp") for p in output.iterdir()):
                raise ValueError("Unrecognized E3 output contents; preserve them")
            write_json(contract_path, output_contract)
        completed_path = output / "manifest.json"
        completed = read_json(completed_path) if completed_path.exists() else None
        reused_outputs = completed is not None
        if completed is not None:
            if completed["status"] != "PASS" or completed["contract_sha256"] != output_contract_sha:
                raise ValueError("Completed E3 manifest differs")
            for name, checksum in completed["files"].items():
                if digest(output / name) != checksum:
                    raise ValueError("Completed E3 file changed: " + name)
        else:
            write_json(output / "selection.json", {"spec": qualitative_spec(), "models": selections})
            for name, predictions in models.items():
                model_dir = output / name
                (model_dir / "native").mkdir(parents=True, exist_ok=True)
                pages = []
                step = reported["checkpoint_identities"][name]["step"]
                label = "Query-token transformer" if name == "query_token" else "FiLM convolutional renderer"
                for kind in ("random", "worst"):
                    strips = []
                    rows = selections[name]["rows"][kind]
                    for index, row in enumerate(rows):
                        sample_id = row["sample_id"]
                        strip = Image.fromarray(native_triptych(np.asarray(truth[sample_id]), np.asarray(predictions[sample_id])))
                        save_png(strip, model_dir / "native" / f"{kind}_{index+1:02d}_id{sample_id:08d}.png")
                        strips.append(strip)
                    for start in range(0, len(strips), 4):
                        title = f"{label} - {kind} test samples {start+1}-{start+4}"
                        subtitle = f"EMA step {step} | " + ("seed 4281; same random samples for both models" if kind == "random" else "lowest saved test PSNR; sample ID breaks ties")
                        page = render_page(strips[start:start+4], rows[start:start+4], title, subtitle)
                        save_png(page, model_dir / f"{kind}_{start//4+1:02d}.png")
                        pages.append(page)
                pdf_path = model_dir / "comparisons.pdf"
                temporary = pdf_path.with_name(pdf_path.name + ".tmp")
                save_pdf(pages, temporary)
                publish(temporary, pdf_path)
                if not pdf_path.read_bytes().startswith(b"%PDF-"):
                    raise ValueError("Invalid PDF export")
                print(name, "E3: 8 random + 4 worst; 3 pages; 12 native triptychs", flush=True)
            expected_counts = (len(list(output.glob("*/*_??.png"))), len(list(output.glob("*/native/*.png"))), len(list(output.glob("*/*.pdf"))))
            if expected_counts != (6, 24, 2):
                raise ValueError("Unexpected figure/page counts: " + str(expected_counts))
        if "torch" in sys.modules:
            raise RuntimeError("Unexpected torch import in CPU visualization; no model should be loaded")
        for name, checksum in protected.items():
            if digest(ROOT / name) != checksum:
                raise ValueError("Protected E1/cache/source input changed: " + name)
        if completed is None:
            files = {str(path.relative_to(output)): digest(path) for path in output.rglob("*")
                     if path.is_file() and path.name not in (".run.lock", "manifest.json") and not path.name.endswith(".tmp")}
            completed = {"status": "PASS", "scope": "E3 generation; visual review pending",
                         "contract_sha256": output_contract_sha, "files": files, "selection": selections,
                         "page_png_count": 6, "native_triptych_count": 24, "pdf_count": 2,
                         "page_size": list(PAGE_SIZE), "png_roundtrip_exact": True,
                         "protected_inputs_unchanged": True, "model_forward_calls": 0}
            write_json(completed_path, completed)
        result.update(status="PASS", output_directory=str(output), source_sha256=sources,
                      protected_sha256=protected, protected_inputs_unchanged=True,
                      selection=selections, qualitative_spec=qualitative_spec(), versions=versions,
                      contract_sha256=output_contract_sha, manifest_sha256=digest(completed_path),
                      page_png_count=6, native_triptych_count=24, pdf_count=2, png_roundtrip_exact=True,
                      reused_outputs=reused_outputs,
                      artifact_bytes=sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
                      visual_review_pending=True)


def main():
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id or not job_id.isdecimal():
        raise SystemExit("Run this CPU check through Slurm using existing vipe Python")
    from cache_data import write_json
    result = {"status": "FAILED", "job_id": job_id, "host": platform.node(), "python": sys.executable,
              "model_forward_calls": 0, "image_metrics_recomputed": False, "training_started": False,
              "parameter_updates": 0, "new_downloads": False, "checkpoint_files_opened": False}
    try:
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_qualitative.py")
        tests = unittest.TextTestRunner(verbosity=2).run(suite)
        result["unit_tests"] = {"run": tests.testsRun, "skipped": len(tests.skipped),
                                "failures": len(tests.failures), "errors": len(tests.errors)}
        if tests.testsRun != 11 or not tests.wasSuccessful() or tests.skipped:
            raise RuntimeError("All 11 E3 tests must pass without skips")
        check(result)
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    destination = ROOT / "outputs/qualitative" / ("result_" + job_id + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, result)
    print(json.dumps({key: value for key, value in result.items() if key != "protected_sha256"}, indent=2, allow_nan=False), flush=True)
    print("Result:", destination, flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
