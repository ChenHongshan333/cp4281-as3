"""Build and verify split-wise NumPy caches without modifying source PNG/JSON files."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random

from encoding import encode_record
from preprocessing import preprocess_png


COUNTS = {"train": 10000, "validation": 1000, "test": 1000, "ood": 500}


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Replace only a cache/report JSON file, after flushing its temporary file."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@contextmanager
def mapped(path, **kwargs):
    import numpy as np

    array = (np.lib.format.open_memmap(path, **kwargs) if kwargs.get("mode") == "w+"
             else np.load(path, mmap_mode="r", allow_pickle=False))
    try:
        yield array
    finally:
        if kwargs.get("mode") == "w+":
            array.flush()
        array._mmap.close()


def _stamp(path):
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _paths(data_root, split, sample_id):
    base = Path(data_root) / split
    return (base / "images" / f"{sample_id:08d}.png",
            base / "metadata" / f"{sample_id:08d}.json")


def _record(path, split, sample_id, config):
    contents = path.read_bytes()
    record = json.loads(contents)
    if (record["split"] != split or record["sample_id"] != sample_id
            or record["image"] != f"{split}/images/{sample_id:08d}.png"
            or record["scene_config"] != config):
        raise ValueError(f"Source identity/config mismatch: {path}")
    return record, hashlib.sha256(contents).hexdigest()


def _inventory(data_root, split, count):
    # Row i always means sample_id i, independent of filesystem enumeration order.
    for folder, extension in (("images", "png"), ("metadata", "json")):
        names = {path.name for path in (Path(data_root) / split / folder).glob("*." + extension)}
        expected = {f"{index:08d}.{extension}" for index in range(count)}
        if names != expected:
            raise ValueError(f"Unexpected {split}/{folder} inventory")


def verify_split(data_root, cache_root, split, count, contract, image_loader=preprocess_png,
                 directory=None):
    """Check all file hashes and input rows; decode a fixed image spot-check only."""
    import numpy as np

    directory = Path(cache_root) / split if directory is None else Path(directory)
    manifest = read_json(directory / "manifest.json")
    if (manifest["status"] != "complete" or manifest["contract_sha256"] != json_digest(contract)
            or manifest["split"] != split or manifest["count"] != count):
        raise ValueError(f"Incompatible completed cache: {directory}")
    _inventory(data_root, split, count)
    for name in ("images.npy", "inputs.npy", "sources.json"):
        if digest(directory / name) != manifest["sha256"][name]:
            raise ValueError(f"Cached file hash mismatch: {directory / name}")
    sources = read_json(directory / "sources.json")
    if len(sources) != count:
        raise ValueError("Source-index length mismatch")
    selected = sorted(random.Random(4281).sample(range(count), min(8 if split == "train" else 2, count)))
    light_counts = {str(number): 0 for number in range(1, 5)}
    with mapped(directory / "images.npy") as images, mapped(directory / "inputs.npy") as inputs:
        if (images.shape != (count, 128, 128, 3) or images.dtype != np.dtype("uint8")
                or inputs.shape != (count, 62) or inputs.dtype != np.dtype("float32")
                or not images.flags.c_contiguous or not inputs.flags.c_contiguous
                or not np.isfinite(inputs).all()):
            raise ValueError("Cache shape/dtype/layout/finiteness mismatch")
        for index, source in enumerate(sources):
            image_path, metadata_path = _paths(data_root, split, index)
            before = _stamp(image_path), _stamp(metadata_path)
            record, metadata_hash = _record(metadata_path, split, index, contract["scene_config"])
            expected = {"sample_id": index, "image_sha256": digest(image_path),
                        "metadata_sha256": metadata_hash}
            if source != expected:
                raise ValueError(f"Source changed: {split}/{index:08d}")
            if not np.array_equal(inputs[index], encode_record(record)):
                raise ValueError(f"Input row mismatch: {split}/{index:08d}")
            if split != "ood" and np.any(np.abs(inputs[index]) > 1 + 1e-6):
                raise ValueError("In-distribution input outside [-1,1]")
            light_counts[str(len(record["lights"]))] += 1
            if index in selected and not np.array_equal(images[index], image_loader(image_path)):
                raise ValueError(f"Image spot-check mismatch: {split}/{index:08d}")
            if before != (_stamp(image_path), _stamp(metadata_path)):
                raise ValueError("Source changed during verification")
        summary = {"count": count, "image_shape": list(images.shape), "image_dtype": str(images.dtype),
                   "input_shape": list(inputs.shape), "input_dtype": str(inputs.dtype),
                   "array_bytes": images.nbytes + inputs.nbytes,
                   "input_min": float(inputs.min()), "input_max": float(inputs.max()),
                   "light_counts": light_counts, "image_spot_check_ids": selected,
                   "source_pairs_hash_verified": count, "input_rows_verified": count,
                   "cache_sha256": manifest["sha256"]}
    return summary


def build_split(data_root, cache_root, split, count, contract, image_loader=preprocess_png):
    """Publish a whole split by directory rename; completed splits are never overwritten.

    The caller must hold the cache-root lock. A failed split remains .SPLIT.partial;
    rerunning rebuilds that split, while previously completed splits are verified/reused.
    """
    import numpy as np

    if split not in COUNTS or count <= 0:
        raise ValueError("Unknown split or nonpositive count")
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    final = cache_root / split
    if final.exists():
        summary = verify_split(data_root, cache_root, split, count, contract, image_loader)
        return dict(summary, action="verified_existing")
    _inventory(data_root, split, count)
    partial = cache_root / ("." + split + ".partial")
    partial.mkdir(exist_ok=True)
    state_path = partial / "state.json"
    state = {"contract_sha256": json_digest(contract), "split": split, "count": count}
    if state_path.exists() and read_json(state_path) != state:
        raise ValueError("Partial cache has a different source/processing contract; preserve it")
    if not state_path.exists() and any(partial.iterdir()):
        raise ValueError("Unrecognized partial-cache contents; preserve them")
    write_json(state_path, state)
    sources = []
    with mapped(partial / "images.npy", mode="w+", dtype="uint8", shape=(count, 128, 128, 3)) as images, \
            mapped(partial / "inputs.npy", mode="w+", dtype="float32", shape=(count, 62)) as inputs:
        for index in range(count):
            image_path, metadata_path = _paths(data_root, split, index)
            before = _stamp(image_path), _stamp(metadata_path)
            record, metadata_hash = _record(metadata_path, split, index, contract["scene_config"])
            image_hash = digest(image_path)
            pixels = image_loader(image_path)
            if pixels.shape != (128, 128, 3) or pixels.dtype != np.dtype("uint8"):
                raise ValueError("Preprocessing returned the wrong shape/dtype")
            images[index] = pixels
            inputs[index] = encode_record(record)
            if before != (_stamp(image_path), _stamp(metadata_path)):
                raise ValueError("Source changed while caching")
            sources.append({"sample_id": index, "image_sha256": image_hash,
                            "metadata_sha256": metadata_hash})
            if (index + 1) % 250 == 0 or index + 1 == count:
                print(f"Cached {split}: {index + 1}/{count}", flush=True)
    # Flush arrays to storage before publishing a completion manifest.
    for name in ("images.npy", "inputs.npy"):
        with (partial / name).open("rb") as stream:
            os.fsync(stream.fileno())
    write_json(partial / "sources.json", sources)
    write_json(partial / "manifest.json", dict(state, status="complete",
               sha256={name: digest(partial / name) for name in ("images.npy", "inputs.npy", "sources.json")}))
    summary = verify_split(data_root, cache_root, split, count, contract, image_loader,
                           directory=partial)
    partial.rename(final)
    return dict(summary, action="created")
