"""Use positional reads for the same verified Granite weights on Windows."""
import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from safetensors import safe_open

from . import granite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-development", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    dev = args.output / "development-validation"
    if args.validate_development:
        with patch("transformers.modeling_utils.safe_open", partial(safe_open, backend="pread")):
            granite.run(args.local_snapshot, dev)
        return
    if not dev.exists():
        subprocess.run([sys.executable, "-m", "secondlook.granite_pread", "--local-snapshot", str(args.local_snapshot),
                        "--output", str(args.output), "--validate-development"], check=True)
    def records(path):
        return [json.loads(line) for line in path.read_text().splitlines()]
    if records(dev / "predictions.jsonl") != records(Path("results/granite-dev/predictions.jsonl")):
        raise ValueError("Granite predictions differ from the development reference")
    print("All 146 development verdicts and risk scores reproduced.", flush=True)
    with patch("transformers.modeling_utils.safe_open", partial(safe_open, backend="pread")):
        granite.run(args.local_snapshot, args.output / "held-out", split="held-out")


if __name__ == "__main__":
    main()
