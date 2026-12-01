"""CLI dispatcher (`vigilrt-eval`) for VigilRT evaluation suites."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run VigilRT evaluation benchmarks.")
    parser.add_argument(
        "--suite",
        required=True,
        choices=["ci", "agentdojo", "bfcl", "context-rot", "serving"],
        help="Benchmark suite to run.",
    )
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    args, unknown = parser.parse_known_args(argv)

    root = Path(__file__).resolve().parents[3]
    mapping = {
        "ci": root / "benchmarks" / "ci_smoke_eval.py",
        "agentdojo": root / "benchmarks" / "agentdojo_eval.py",
        "bfcl": root / "benchmarks" / "bfcl_careful_eval.py",
        "context-rot": root / "benchmarks" / "context_rot_eval.py",
        "serving": root / "benchmarks" / "vllm_serving_bench.py",
    }
    script = mapping[args.suite]
    cmd = [sys.executable, str(script), *unknown]
    if args.output:
        cmd.extend(["--output", args.output])
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
