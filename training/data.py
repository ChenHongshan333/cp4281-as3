"""Read-only, hash-checked train/validation caches; no raw images or augmentation."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cache_data import COUNTS, digest, json_digest, read_json
from encoding import encoding_spec
from preprocessing import preprocessing_spec


def prepare_batch(images, inputs, indices, device, image_size):
    # Copies prevent torch views from writing to the read-only mmap arrays.
    scene = torch.from_numpy(np.array(inputs[indices], copy=True)).to(device)
    target = torch.from_numpy(np.array(images[indices], copy=True)).permute(0, 3, 1, 2).contiguous()
    target = target.to(device=device, dtype=torch.float32).div_(255)
    if image_size == 64:
        # Temporary debug targets only; formal 128 targets and stored caches are unchanged.
        target = F.avg_pool2d(target, 2)
    elif image_size != 128:
        raise ValueError("Only 64 debug or 128 formal resolution is supported")
    return scene, target


class CachedSplit:
    def __init__(self, cache_root, split, limit=None):
        if split not in ("train", "validation"):
            raise ValueError("Training framework opens only train and validation caches")
        root = Path(cache_root)
        contract = read_json(root / "contract.json")
        completed = read_json(root / "manifest.json")
        manifest = read_json(root / split / "manifest.json")
        if (completed["status"] != "PASS" or completed["contract"] != contract
                or contract["counts"] != COUNTS or contract["encoding"] != encoding_spec()
                or contract["preprocessing"] != preprocessing_spec()
                or contract["formal_manifest_sha256"] != "c8aefe94fd02e23f43bfce5ea06c7e6dda2ef7a9a0c8afff609b93b405a23ea7"
                or manifest["status"] != "complete" or manifest["split"] != split
                or manifest["count"] != COUNTS[split] or manifest["contract_sha256"] != json_digest(contract)
                or manifest["sha256"] != completed["splits"][split]["cache_sha256"]):
            raise ValueError("Cache provenance/specification mismatch")
        for name in ("images.npy", "inputs.npy", "sources.json"):
            if digest(root / split / name) != manifest["sha256"][name]:
                raise ValueError("Cache hash mismatch: " + split + "/" + name)
        self.images = np.load(root / split / "images.npy", mmap_mode="r", allow_pickle=False)
        self.inputs = np.load(root / split / "inputs.npy", mmap_mode="r", allow_pickle=False)
        n = COUNTS[split]
        if (self.images.shape != (n, 128, 128, 3) or self.images.dtype != np.dtype("uint8")
                or self.inputs.shape != (n, 62) or self.inputs.dtype != np.dtype("float32")
                or not np.isfinite(self.inputs).all()):
            raise ValueError("Cache array shape/dtype/finiteness mismatch")
        if limit is not None and not 1 <= limit <= n:
            raise ValueError("Debug data limit exceeds the split")
        self.size = n if limit is None else limit
        self.identity = {"split": split, "rows_used": self.size, "sha256": manifest["sha256"],
                         "contract_sha256": digest(root / "contract.json")}

    def batch(self, indices, device, image_size):
        return prepare_batch(self.images, self.inputs, indices, device, image_size)

    def close(self):
        self.images._mmap.close()
        self.inputs._mmap.close()
