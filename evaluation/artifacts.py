"""Atomic batch commits and unquantized prediction arrays for resumable evaluation."""

import csv
import hashlib
import os
from pathlib import Path
import numpy as np

from cache_data import digest, json_digest, read_json, write_json
from evaluation.run_protocol import BATCH_SIZE, METRICS, aggregate_records, validate_batch


def atomic_numpy(path, values, archive=False):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        if archive:
            np.savez(handle, **values)
        else:
            np.save(handle, values, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def array_sha256(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


class PhaseStore:
    def __init__(self, directory, contract_sha256, predictor, split, light_counts,
                 save_predictions, image_shape=(3, 128, 128)):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "batches").mkdir(exist_ok=True)
        self.light_counts = np.asarray(light_counts, dtype=np.int64)
        self.size = len(self.light_counts)
        if self.size < 1 or not np.isin(self.light_counts, (1, 2, 3, 4)).all():
            raise ValueError("Nonempty valid light counts required")
        self.identity = {"contract_sha256": contract_sha256, "predictor": predictor, "split": split,
                         "count": self.size, "batch_size": BATCH_SIZE, "save_predictions": save_predictions,
                         "image_shape": list(image_shape), "prediction_dtype": "float32"}
        phase = self.directory / "phase.json"
        if phase.exists():
            if read_json(phase) != self.identity:
                raise ValueError("Existing phase differs; preserve existing outputs")
        else:
            if any(path.name not in ("batches",) for path in self.directory.iterdir()):
                raise ValueError("Unrecognized phase contents; preserve them")
            write_json(phase, self.identity)
        self.predictions = None
        if save_predictions:
            path = self.directory / "predictions.npy"
            if path.exists():
                mode = "r" if (self.directory / "manifest.json").exists() else "r+"
                self.predictions = np.load(path, mmap_mode=mode, allow_pickle=False)
                if self.predictions.shape != (self.size, *image_shape) or self.predictions.dtype != np.float32:
                    raise ValueError("Existing prediction array shape/dtype differs")
            else:
                if list((self.directory / "batches").glob("*.json")) or (self.directory / "manifest.json").exists():
                    raise FileNotFoundError("Prediction array missing for committed scores")
                self.predictions = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                                            shape=(self.size, *image_shape))
                self.predictions.flush()
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())

    def path(self, start):
        return self.directory / "batches" / f"batch_{start:06d}.json"

    def load(self, start, stop):
        path = self.path(start)
        if not path.exists():
            if (self.directory / "manifest.json").exists():
                raise FileNotFoundError("Committed batch missing from a completed phase")
            return None
        record = read_json(path)
        checksum = record.pop("record_sha256")
        if json_digest(record) != checksum:
            raise ValueError("Committed batch metadata checksum mismatch")
        validate_batch(record, self.identity["contract_sha256"], self.identity["predictor"],
                       self.identity["split"], start, stop, self.light_counts[start:stop].tolist())
        if self.predictions is not None and array_sha256(self.predictions[start:stop]) != record["prediction_sha256"]:
            raise ValueError("Committed prediction rows changed")
        record["record_sha256"] = checksum
        return record

    def commit(self, start, stop, prediction, metrics, job_id):
        if self.path(start).exists() or (self.directory / "manifest.json").exists():
            raise ValueError("Refusing to overwrite a committed/completed evaluation batch")
        expected = (stop-start, *self.identity["image_shape"])
        if (prediction.shape != expected or prediction.dtype != np.float32
                or not np.isfinite(prediction).all() or prediction.min() < 0 or prediction.max() > 1):
            raise ValueError("Prediction batch must be finite unquantized float32 RGB in [0,1]")
        record = {"contract_sha256": self.identity["contract_sha256"], "predictor": self.identity["predictor"],
                  "split": self.identity["split"], "start": start, "stop": stop,
                  "sample_ids": list(range(start, stop)), "light_counts": self.light_counts[start:stop].tolist(),
                  "metrics": {key: np.asarray(metrics[key], dtype=np.float64).tolist() for key in METRICS},
                  "prediction_sha256": array_sha256(prediction), "evaluation_job_id": str(job_id)}
        validate_batch(record, self.identity["contract_sha256"], self.identity["predictor"],
                       self.identity["split"], start, stop, self.light_counts[start:stop].tolist())
        if self.predictions is not None:
            self.predictions[start:stop] = prediction
            self.predictions.flush()
            with (self.directory / "predictions.npy").open("rb") as handle:
                os.fsync(handle.fileno())
        # Score commit follows flushed prediction rows. A crash cannot publish unfinished rows.
        record["record_sha256"] = json_digest(record)
        write_json(self.path(start), record)
        return record

    def finish(self, records):
        if [r["start"] for r in records] != list(range(0, self.size, BATCH_SIZE)):
            raise ValueError("Cannot finish a phase with missing/reordered batches")
        expected_files = {self.path(r["start"]).name for r in records}
        if {p.name for p in (self.directory / "batches").glob("*.json")} != expected_files:
            raise ValueError("Unexpected/missing committed batch files")
        for record in records:
            validate_batch(record, self.identity["contract_sha256"], self.identity["predictor"],
                           self.identity["split"], record["start"], min(record["start"]+BATCH_SIZE, self.size),
                           self.light_counts[record["start"]:record["stop"]].tolist())
        summary = aggregate_records(records)
        if summary["overall"]["count"] != self.size:
            raise ValueError("Phase row count differs")
        destination = self.directory / "manifest.json"
        if destination.exists():
            manifest = read_json(destination)
            if manifest["phase"] != self.identity or manifest["summary"] != summary or manifest["status"] != "PASS":
                raise ValueError("Completed phase metadata differs")
            for name, checksum in {**manifest["files"], **manifest["batch_sha256"]}.items():
                if digest(self.directory / name) != checksum:
                    raise ValueError("Completed phase file checksum mismatch: " + name)
            return manifest
        rows = []
        for record in records:
            for index, sample_id in enumerate(record["sample_ids"]):
                rows.append({"sample_id": sample_id, "light_count": record["light_counts"][index],
                             **{key: record["metrics"][key][index] for key in METRICS}})
        write_json(self.directory / "per_image.json", rows)
        csv_path = self.directory / "per_image.csv"
        temporary = csv_path.with_name(csv_path.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("sample_id", "light_count", *METRICS))
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(csv_path)
        files = {name: digest(self.directory / name) for name in ("per_image.json", "per_image.csv")}
        if self.predictions is not None:
            files["predictions.npy"] = digest(self.directory / "predictions.npy")
        manifest = {"status": "PASS", "phase": self.identity, "summary": summary, "files": files,
                    "batch_sha256": {str(self.path(r["start"]).relative_to(self.directory)): digest(self.path(r["start"]))
                                     for r in records}}
        write_json(destination, manifest)
        return manifest

    def close(self):
        if self.predictions is not None:
            self.predictions._mmap.close()
