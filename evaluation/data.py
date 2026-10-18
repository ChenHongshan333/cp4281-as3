"""Read-only verified train/test/OOD cache access; training's loader stays unchanged."""

from pathlib import Path
import numpy as np

from cache_data import COUNTS, digest, json_digest, read_json
from encoding import encoding_spec
from preprocessing import preprocessing_spec
from training.data import prepare_batch


class EvaluationSplit:
    def __init__(self, root, split):
        if split not in ("train", "test", "ood"):
            raise ValueError("This evaluation opens only train/test/OOD caches")
        root = Path(root)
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
            raise ValueError("Evaluation cache contract/manifest differs")
        for name in ("images.npy", "inputs.npy", "sources.json"):
            if digest(root / split / name) != manifest["sha256"][name]:
                raise ValueError("Evaluation cache hash mismatch: " + split + "/" + name)
        sources = read_json(root / split / "sources.json")
        self.size = COUNTS[split]
        if len(sources) != self.size or [row["sample_id"] for row in sources] != list(range(self.size)):
            raise ValueError("Cache source index is not row i = sample_id i")
        self.images = np.load(root / split / "images.npy", mmap_mode="r", allow_pickle=False)
        self.inputs = np.load(root / split / "inputs.npy", mmap_mode="r", allow_pickle=False)
        if (self.images.shape != (self.size, 128, 128, 3) or self.images.dtype != np.dtype("uint8")
                or self.inputs.shape != (self.size, 62) or self.inputs.dtype != np.dtype("float32")
                or not np.isfinite(self.inputs).all()):
            raise ValueError("Invalid evaluation cache shapes/dtypes/values")
        flags = np.asarray(self.inputs[:, (10, 23, 36, 49)])
        self.light_counts = flags.sum(axis=1).astype(np.int64)
        if not np.isin(flags, (0, 1)).all() or not np.isin(self.light_counts, (1, 2, 3, 4)).all():
            raise ValueError("Invalid encoded active-light flags")
        self.identity = {"split": split, "rows_used": self.size, "sha256": manifest["sha256"],
                         "contract_sha256": digest(root / "contract.json")}

    def batch(self, indices, device):
        return prepare_batch(self.images, self.inputs, indices, device, 128)

    def close(self):
        self.images._mmap.close()
        self.inputs._mmap.close()
