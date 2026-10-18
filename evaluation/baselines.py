"""Training-only baselines; no implicit input normalization or data augmentation."""

import numpy as np


def mean_training_image(images, block_size=256):
    if images.ndim != 4 or images.shape[-1] != 3 or not images.shape[0] or images.dtype != np.uint8 or block_size < 1:
        raise ValueError("Expected nonempty uint8 NHWC RGB training images")
    total = np.zeros(images.shape[1:], dtype=np.uint64)
    for start in range(0, len(images), block_size):
        total += np.sum(images[start:start+block_size], axis=0, dtype=np.uint64)
    return (total.astype(np.float64) / (len(images)*255.0)).astype(np.float32).transpose(2, 0, 1).copy()


def nearest_training_rows(training, queries, query_block=16, train_block=1024):
    if (training.ndim != 2 or queries.ndim != 2 or training.shape[1] != 62 or queries.shape[1] != 62
            or not len(training) or not len(queries) or query_block < 1 or train_block < 1):
        raise ValueError("Expected nonempty N x 62 arrays and positive block sizes")
    for value in (training, queries):
        if not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all():
            raise ValueError("Scene inputs must be finite floating point")
    ids = np.empty(len(queries), dtype=np.int64)
    squared_distances = np.empty(len(queries), dtype=np.float64)
    for start in range(0, len(queries), query_block):
        query = np.asarray(queries[start:start+query_block], dtype=np.float64)
        best = np.full(len(query), np.inf, dtype=np.float64)
        indices = np.full(len(query), -1, dtype=np.int64)
        for train_start in range(0, len(training), train_block):
            candidates = np.asarray(training[train_start:train_start+train_block], dtype=np.float64)
            difference = query[:, None, :] - candidates[None, :, :]
            distance = np.sum(difference*difference, axis=-1, dtype=np.float64)
            local = np.argmin(distance, axis=1)
            values = distance[np.arange(len(query)), local]
            better = values < best  # Strict comparison keeps the lowest training ID on ties.
            best[better], indices[better] = values[better], train_start + local[better]
        stop = start + len(query)
        ids[start:stop], squared_distances[start:stop] = indices, best
    return ids, np.sqrt(squared_distances)
