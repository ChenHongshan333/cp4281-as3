"""Train/resume an explicitly configured run; an explicit stopping step is required."""

import argparse
import json
import os
from pathlib import Path

# Must precede importing torch or training modules.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stop-step", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from training.config import TrainConfig
    from training.runner import run

    root = Path(__file__).resolve().parent
    config = TrainConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    result = run(root, config, args.run_dir, args.stop_step, args.resume)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
