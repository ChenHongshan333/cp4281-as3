"""Fetch only the reviewed official VGG16 file, after explicit download approval."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen


URL = "https://download.pytorch.org/models/vgg16-397923af.pth"
HASH_PREFIX = "397923af"
RELATIVE_TARGET = Path(".cache-training/torch/hub/checkpoints/vgg16-397923af.pth")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-approved", action="store_true",
                        help="Use only after the user approves this URL and destination")
    args = parser.parse_args()
    if not args.download_approved:
        parser.error("Explicit download approval required; no network request or file write performed")

    root = Path(__file__).resolve().parents[1]
    target = root / RELATIVE_TARGET
    downloaded = False
    final_url = None
    if target.exists():
        digest = file_hash(target)
        if not digest.startswith(HASH_PREFIX):
            raise RuntimeError("Existing target hash mismatch; refusing to overwrite: " + str(target))
    else:
        if shutil.disk_usage(root).free < 1024**3:
            raise RuntimeError("Less than 1 GiB filesystem space available; personal quota is separate")
        partial = target.with_suffix(".pth.part")
        if partial.exists():
            raise RuntimeError("Partial file exists; preserve and review before retrying: " + str(partial))
        target.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading only: " + URL, flush=True)
        print("Destination: " + str(target), flush=True)
        digest_builder = hashlib.sha256()
        count = 0
        reported = 0
        # Exclusive creation preserves any pre-existing partial file.
        with partial.open("xb") as output:
            with urlopen(URL, timeout=60) as response:
                final_url = response.geturl()
                content_length = response.headers.get("Content-Length")
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    output.write(chunk)
                    digest_builder.update(chunk)
                    count += len(chunk)
                    if count - reported >= 64 * 1024**2:
                        print("Received bytes: " + str(count), flush=True)
                        reported = count
        if content_length is not None and count != int(content_length):
            raise RuntimeError("Incomplete response; partial file preserved")
        digest = digest_builder.hexdigest()
        if not digest.startswith(HASH_PREFIX):
            raise RuntimeError("Official SHA-256 prefix mismatch; partial file preserved")
        if target.exists():
            raise RuntimeError("Target appeared during download; partial file preserved")
        # Both paths share a directory; rename publishes only a verified complete file.
        partial.rename(target)
        downloaded = True

    record = {
        "status": "download_verified" if downloaded else "existing_file_prefix_verified",
        "expected_source_url": URL,
        "response_url": final_url,
        "path": str(target),
        "bytes": target.stat().st_size,
        "sha256": digest,
        "expected_sha256_prefix": HASH_PREFIX,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_loaded": False,
        "training_started": False,
    }
    manifest = root / "outputs/training_env/vgg16_download.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
