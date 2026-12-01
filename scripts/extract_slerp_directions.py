"""Extract unit grounded-instruction SLERP directions from clean vs. context-rotted pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vigilrt.interventions.slerp import extract_grounded_direction
from vigilrt.probes.shard_dataset import iter_ring_shuffled_records


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract SLERP steering directions per layer.")
    parser.add_argument("--shard-dir", default="data/shards/dryrun")
    parser.add_argument("--output", default="artifacts/slerp_directions.json")
    args = parser.parse_args()

    records = list(iter_ring_shuffled_records(args.shard_dir, ring_capacity=1024))
    if not records:
        raise SystemExit(f"No shard records found in {args.shard_dir}")

    layers = sorted(records[0]["residuals"].keys())
    clean = [r for r in records if r["label"] == 0]
    rotted = [r for r in records if r["label"] > 0]
    if not clean or not rotted:
        raise SystemExit("Need both clean (label=0) and failure (label>0) activations")

    directions = {}
    for layer in layers:
        c_arr = np.stack([r["residuals"][layer] for r in clean]).astype(np.float32)
        r_arr = np.stack([r["residuals"][layer] for r in rotted]).astype(np.float32)
        directions[str(layer)] = extract_grounded_direction(c_arr, r_arr).tolist()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"directions": directions}, indent=2))
    print(f"Saved SLERP directions for layers {layers} to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
