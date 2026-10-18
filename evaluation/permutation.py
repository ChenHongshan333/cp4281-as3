"""E6 active-slot reversal, paired PSNR summaries and resumable batch artifacts."""

import csv
import math
import os
from pathlib import Path

from cache_data import digest, json_digest, read_json, write_json

BATCH_SIZE = 8
SCORES = ("before_vs_ground_truth_psnr_db", "reversed_vs_ground_truth_psnr_db",
          "before_vs_reversed_psnr_db")


def permutation_spec():
    return {
        "version": "e6_v1", "split": "test", "test_rows": 1000,
        "eligible": "at least two active lights; 746 rows (2:253, 3:264, 4:229)",
        "permutation": "reverse complete 13-D active slots only; keep camera/global, empty slots and scalar encodings unchanged",
        "before": "reuse unquantized float32 test predictions and original PSNR from E1 job 971300",
        "inference": "selected EMA; float32, eval, no autocast, deterministic, TF32 off, auto SDPA",
        "batch_size": BATCH_SIZE,
        "batch_layout": "same consecutive batches of 8 as E1; one-light rows unchanged as numerical controls, excluded from E6 scores",
        "psnr": "RGB float64 MSE per image; floor 1e-12, identity cap 120 dB; arithmetic mean of image PSNRs",
        "scores": list(SCORES), "report": "eligible overall and separate counts 2/3/4; delta is after minus before",
        "saved_before_psnr_tolerance_db": 1e-8,
        "one_light_control_max_abs_tolerance": 1e-5,
        "recovery": "reuse checksum-verified committed batches; retry only uncommitted batches; never change original evaluation",
        "selection": "fixed validation-selected EMA; no training or test tuning",
    }


def reverse_active_slots(inputs):
    import numpy as np

    x = np.asarray(inputs)
    if x.ndim != 2 or x.shape[1] != 62 or not len(x) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite float32 N x 62 inputs")
    slots = x[:, 10:].reshape(-1, 4, 13)
    flags = slots[:, :, 0]
    if not np.isin(flags, (0, 1)).all():
        raise ValueError("Active flags must be binary")
    counts = flags.sum(axis=1).astype(np.int64)
    if not np.isin(counts, (1, 2, 3, 4)).all():
        raise ValueError("Expected one to four active lights")
    active = np.arange(4)[None, :] < counts[:, None]
    if not np.array_equal(flags, active.astype(np.float32)) or np.any(slots[~active] != 0):
        raise ValueError("Active slots must be a prefix; empty slots must be all zero")
    result = x.copy()
    output = result[:, 10:].reshape(-1, 4, 13)
    for i, count in enumerate(counts):
        output[i, :count] = slots[i, :count][::-1]
    return result, counts


def validate_record(record, contract_sha, model, start, stop, counts):
    ids = [start+i for i, count in enumerate(counts) if count >= 2]
    eligible_counts = [count for count in counts if count >= 2]
    if (not counts or any(count not in (1, 2, 3, 4) for count in counts)
            or len(counts) != stop-start or stop-start > BATCH_SIZE
            or record["contract_sha256"] != contract_sha or record["model"] != model
            or record["start"] != start or record["stop"] != stop
            or record["sample_ids"] != ids or record["light_counts"] != eligible_counts):
        raise ValueError("Permutation batch identity/eligibility differs")
    for key in SCORES:
        values = record["scores"][key]
        if len(values) != len(ids) or any(not math.isfinite(v) or not 0 <= v <= 120+1e-8 for v in values):
            raise ValueError("Invalid per-image PSNR scores")
    control = record["one_light_control"]
    if (control["count"] != counts.count(1) or not math.isfinite(control["max_abs_difference"])
            or not 0 <= control["max_abs_difference"] <= permutation_spec()["one_light_control_max_abs_tolerance"]):
        raise ValueError("Unchanged one-light numerical control failed")
    maximum = record["eligible_prediction_max_abs_difference"]
    if not math.isfinite(maximum) or not 0 <= maximum <= 1:
        raise ValueError("Invalid eligible prediction difference")


def summarize(records):
    if not records:
        raise ValueError("Missing E6 batches")
    rows, expected = [], 0
    for record in records:
        if record["start"] != expected or not expected < record["stop"] <= expected+BATCH_SIZE:
            raise ValueError("Missing, duplicated or reordered permutation batches")
        expected = record["stop"]
        for i, sample_id in enumerate(record["sample_ids"]):
            rows.append({"sample_id": sample_id, "light_count": record["light_counts"][i],
                         **{key: record["scores"][key][i] for key in SCORES}})
    if not rows:
        raise ValueError("No eligible E6 samples")

    def average(selected):
        count = len(selected)
        result = {"count": count, **{k: math.fsum(row[k] for row in selected)/count if count else None for k in SCORES}}
        result["delta_ground_truth_psnr_db"] = (result[SCORES[1]]-result[SCORES[0]]) if count else None
        return result

    return rows, {"overall": average(rows),
                  "eligible_prediction_max_abs_difference": max(r["eligible_prediction_max_abs_difference"] for r in records),
                  "by_light_count": {str(n): average([row for row in rows if row["light_count"] == n]) for n in (2, 3, 4)},
                  "one_light_control": {"count": sum(r["one_light_control"]["count"] for r in records),
                                        "max_abs_difference": max(r["one_light_control"]["max_abs_difference"] for r in records)}}


class PermutationStore:
    """A prediction file is flushed before its checksum-bearing JSON commit."""

    def __init__(self, directory, contract_sha, model, counts, image_shape=(3, 128, 128)):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.contract_sha, self.model = contract_sha, model
        self.counts, self.image_shape = list(counts), tuple(image_shape)
        if not self.counts or any(n not in (1, 2, 3, 4) for n in self.counts):
            raise ValueError("Expected valid nonempty light counts")

    def paths(self, start):
        return (self.directory / f"batch_{start:06d}.json", self.directory / f"reversed_{start:06d}.npy")

    def load(self, start, stop):
        import numpy as np

        path, prediction_path = self.paths(start)
        if not path.exists():
            return None
        record = read_json(path)
        checksum = record.pop("record_sha256")
        if json_digest(record) != checksum:
            raise ValueError("Committed E6 metadata checksum mismatch")
        validate_record(record, self.contract_sha, self.model, start, stop, self.counts[start:stop])
        if digest(prediction_path) != record["reversed_prediction_sha256"]:
            raise ValueError("Committed E6 prediction checksum mismatch")
        values = np.load(prediction_path, allow_pickle=False)
        self._check_prediction(values, len(record["sample_ids"]))
        record["record_sha256"] = checksum
        return record

    def _check_prediction(self, values, count):
        import numpy as np

        if (values.shape != (count, *self.image_shape) or values.dtype != np.float32
                or not np.isfinite(values).all() or (values.size and (values.min() < 0 or values.max() > 1))):
            raise ValueError("Invalid reversed float32 RGB predictions")

    def commit(self, record, prediction):
        import numpy as np

        record = dict(record)
        start, stop = record["start"], record["stop"]
        validate_record(record, self.contract_sha, self.model, start, stop, self.counts[start:stop])
        self._check_prediction(prediction, len(record["sample_ids"]))
        path, prediction_path = self.paths(start)
        if path.exists():
            raise ValueError("Refusing to overwrite a committed E6 batch")
        temporary = prediction_path.with_suffix(".npy.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, prediction, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(prediction_path)
        record["reversed_prediction_sha256"] = digest(prediction_path)
        record["record_sha256"] = json_digest(record)
        write_json(path, record)
        return record


def write_scores(directory, rows, summary):
    directory = Path(directory)
    write_json(directory / "per_image.json", rows)
    write_json(directory / "summary.json", summary)
    path = directory / "per_image.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("sample_id", "light_count", *SCORES))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
