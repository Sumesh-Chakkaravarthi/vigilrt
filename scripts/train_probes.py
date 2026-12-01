"""Train multi-layer residual probes and diagonal Fisher LDA head weights from NVMe shards."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from vigilrt.probes.fisher_lda import FisherAttentionCalibrator
from vigilrt.probes.residual_probe import train_numpy_linear_probes
from vigilrt.probes.shard_dataset import iter_ring_shuffled_records


def main() -> int:
    parser = argparse.ArgumentParser(description="Train residual probes and Fisher LDA calibrator.")
    parser.add_argument("--shard-dir", default="data/shards/dryrun")
    parser.add_argument("--artifact-dir", default="artifacts")
    parser.add_argument("--bottleneck-dim", type=int, default=32)
    args = parser.parse_args()

    records = list(iter_ring_shuffled_records(args.shard_dir, ring_capacity=1024))
    if not records:
        raise SystemExit(f"No shard records found in {args.shard_dir}")

    layers = sorted(records[0]["residuals"].keys())
    acts_by_layer = {
        layer: np.stack([r["residuals"][layer] for r in records]).astype(np.float32)
        for layer in layers
    }
    focus_matrix = np.stack([r["focus"] for r in records]).astype(np.float32)
    labels = np.asarray([r["label"] for r in records], dtype=np.int64)

    probe_ens = train_numpy_linear_probes(acts_by_layer, labels, bottleneck_dim=args.bottleneck_dim)
    out_dir = Path(args.artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_ens.save(out_dir / "residual_probes.json")

    fisher = FisherAttentionCalibrator()
    binary_labels = (labels > 0).astype(np.int64)
    res = fisher.fit(focus_matrix, binary_labels)
    fisher.save(out_dir / "fisher_lda.json")

    print(
        f"Saved probes & Fisher LDA to {out_dir} "
        f"(Fisher AUROC={res.fisher_auroc:.4f} vs Unweighted={res.unweighted_auroc:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
