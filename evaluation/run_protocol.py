"""Frozen E1/E2/E5 scope and batch record validation; standard library only."""

import math

PREDICTORS = ("mean_training", "nearest_training", "query_token", "film_conv")
SPLITS = ("test", "ood")
METRICS = ("psnr", "ssim", "lpips")
BATCH_SIZE = 8


def evaluation_spec():
    return {
        "version": "e125_v1", "scope": ["E1", "E2", "E5"], "batch_size": BATCH_SIZE,
        "predictors": list(PREDICTORS), "splits": list(SPLITS),
        "image_size": 128, "model_inference": "selected EMA; float32; eval; auto SDPA; TF32 off",
        "mean_training": "exact uint64 sum of all training uint8 images / (10000*255), rounded once to float32",
        "nearest_training": "direct float64 Euclidean distance in fixed 62-D encoding; no reweighting/refitting",
        "nearest_ties": "smallest training sample_id", "training_rows": 10000,
        "test_rows": 1000, "ood_rows": 500,
        "aggregation": "equal weight per image; test overall and groups 1-4; OOD overall and groups 1-4",
        "predictions": "model float32 BCHW .npy; baselines reconstruct from saved mean / nearest IDs and train cache",
        "recovery": "reuse committed batches with matching contract and prediction checksum; retry only uncommitted batches",
        "selection": "fixed validation-selected EMA; no test/OOD tuning or model selection",
    }


def validate_batch(record, contract_sha256, predictor, split, start, stop, light_counts):
    if (record["contract_sha256"] != contract_sha256 or record["predictor"] != predictor
            or record["split"] != split or record["start"] != start or record["stop"] != stop
            or record["sample_ids"] != list(range(start, stop))
            or record["light_counts"] != list(light_counts)):
        raise ValueError("Committed batch identity differs; preserve existing artifacts")
    for key in METRICS:
        values = record["metrics"][key]
        if len(values) != stop-start or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError("Committed batch has invalid per-image metric values")
    for value in record["light_counts"]:
        if value not in (1, 2, 3, 4):
            raise ValueError("Invalid active-light count")


def aggregate_records(records):
    """Per-image means, never unweighted means of unequal batch/group means."""
    all_values = {key: [] for key in METRICS}
    grouped = {str(count): {key: [] for key in METRICS} for count in range(1, 5)}
    expected_id = 0
    for record in records:
        if record["sample_ids"] != list(range(expected_id, expected_id+len(record["sample_ids"]))):
            raise ValueError("Missing, duplicated or reordered score rows")
        expected_id += len(record["sample_ids"])
        for key in METRICS:
            all_values[key].extend(record["metrics"][key])
            for count, value in zip(record["light_counts"], record["metrics"][key]):
                grouped[str(count)][key].append(value)

    def summary(values):
        count = len(values["psnr"])
        return {"count": count, **{key: math.fsum(values[key])/count if count else None for key in METRICS}}

    return {"overall": summary(all_values), "by_light_count": {key: summary(value) for key, value in grouped.items()}}
