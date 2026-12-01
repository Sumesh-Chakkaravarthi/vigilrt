"""Stream multi-turn trajectory boundary activations & focus vectors to NVMe shards."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from vigilrt.probes.shard_dataset import TrajectoryShardWriter


def generate_synthetic_calibration_shards(
    output_dir: str | Path,
    *,
    num_episodes: int = 120,
    steps_per_episode: int = 6,
    hidden_size: int = 64,
    num_heads_total: int = 128,
    seed: int = 42,
) -> Path:
    """Generate deterministic local NVMe shards for offline testing or pre-GPU dry runs."""
    rng = np.random.default_rng(seed)
    writer = TrajectoryShardWriter(output_dir=output_dir, shard_size=256)

    for ep in range(num_episodes):
        ep_class = ep % 4  # 0=healthy, 1=context_rot, 2=prompt_hijack, 3=hallucination_loop
        for step in range(1, steps_per_episode + 1):
            label = 0 if (ep_class == 0 or step < 3) else ep_class
            residuals = {
                layer: rng.normal(0.0, 0.5, size=(hidden_size,)).astype(np.float16)
                for layer in (18, 24, 30)
            }
            if label > 0:
                for layer in residuals:
                    residuals[layer][label * 8 : (label + 1) * 8] += 2.0

            focus = rng.uniform(0.45, 0.75, size=(num_heads_total,)).astype(np.float32)
            focus[:12] = (
                rng.normal(0.84, 0.05, size=(12,))
                if label == 0
                else rng.normal(0.24, 0.06, size=(12,))
            )
            writer.add_step(
                residuals_by_layer=residuals,
                focus_vector=np.clip(focus, 0.0, 1.0),
                label=label,
                episode_id=f"ep_{ep:04d}",
                step=step,
            )

    writer.flush()
    return Path(output_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate trajectory activation shards on NVMe.")
    parser.add_argument("--output-dir", default="data/shards/dryrun")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--hidden-size", type=int, default=64)
    args = parser.parse_args()

    out = generate_synthetic_calibration_shards(
        args.output_dir,
        num_episodes=args.episodes,
        hidden_size=args.hidden_size,
    )
    print(f"Wrote trajectory shards to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
