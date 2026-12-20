"""Run the final A0/A3 configuration on all 100 development sentences."""

import argparse
from pathlib import Path
import subprocess
import sys

import smoke_a0_a3


OUTPUT = smoke_a0_a3.ROOT / "results/development_a0_a3_qwen3_8b.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=smoke_a0_a3.QWEN_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    inputs = smoke_a0_a3.by_id(smoke_a0_a3.read_jsonl(smoke_a0_a3.INPUTS))
    if len(inputs) != 100:
        raise ValueError("Expected 100 development IDs")

    runner_args = [
        "--backend", "transformers", "--model", str(args.model),
        "--a3-prompt", "contextual", "--protect-names",
        "--output", str(args.output), "--ids", *inputs,
    ]
    if args.dry_run:
        runner_args.append("--dry-run")
    return subprocess.run(
        [sys.executable, "-B", smoke_a0_a3.__file__, *runner_args],
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
