"""NVMe streaming shard writer and ring-buffer shuffled IterableDataset for trajectory activations."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np


class TrajectoryShardWriter:
    """Streams activation captures to local NVMe shards (`safetensors` if available, else `.npz`)."""

    def __init__(self, output_dir: str | Path, shard_size: int = 512) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self._shard_idx = 0
        self._buffer: list[dict[str, Any]] = []

    def add_step(
        self,
        *,
        residuals_by_layer: dict[int, np.ndarray],
        focus_vector: np.ndarray,
        label: int,
        episode_id: str,
        step: int,
    ) -> Path | None:
        self._buffer.append(
            {
                "residuals": residuals_by_layer,
                "focus": np.asarray(focus_vector, dtype=np.float32),
                "label": int(label),
                "episode_id": episode_id,
                "step": int(step),
            }
        )
        if len(self._buffer) >= self.shard_size:
            return self.flush()
        return None

    def flush(self) -> Path | None:
        if not self._buffer:
            return None

        layers = sorted(self._buffer[0]["residuals"].keys())
        tensors: dict[str, np.ndarray] = {
            f"layer_{layer}": np.stack([item["residuals"][layer] for item in self._buffer]).astype(np.float16)
            for layer in layers
        }
        tensors["focus"] = np.stack([item["focus"] for item in self._buffer]).astype(np.float32)
        tensors["label"] = np.asarray([item["label"] for item in self._buffer], dtype=np.int64)
        meta = [{"episode_id": item["episode_id"], "step": item["step"]} for item in self._buffer]

        stem = f"shard_{self._shard_idx:05d}"
        meta_path = self.output_dir / f"{stem}.meta.json"
        meta_path.write_text(json.dumps(meta))

        try:
            from safetensors.numpy import save_file

            shard_path = self.output_dir / f"{stem}.safetensors"
            save_file(tensors, str(shard_path))
        except ImportError:
            shard_path = self.output_dir / f"{stem}.npz"
            np.savez(shard_path, **tensors)

        self._shard_idx += 1
        self._buffer.clear()
        return shard_path


def _load_shard_arrays(shard_path: Path) -> dict[str, np.ndarray]:
    if shard_path.suffix == ".safetensors":
        from safetensors.numpy import load_file

        return load_file(str(shard_path))
    with np.load(shard_path) as data:
        return {k: data[k] for k in data.files}


def iter_ring_shuffled_records(
    shard_dir: str | Path,
    *,
    ring_capacity: int = 1024,
    seed: int = 42,
) -> Iterator[dict[str, Any]]:
    """Yield trajectory step records using bounded-memory ring-buffer shuffling."""
    rng = np.random.default_rng(seed)
    root = Path(shard_dir)
    shard_paths = sorted(list(root.glob("shard_*.safetensors")) + list(root.glob("shard_*.npz")))
    ring: list[dict[str, Any]] = []

    for shard_path in shard_paths:
        arrays = _load_shard_arrays(shard_path)
        n = int(arrays["label"].shape[0])
        layer_keys = [k for k in arrays if k.startswith("layer_")]
        for i in range(n):
            rec = {
                "residuals": {int(k.split("_")[1]): arrays[k][i] for k in layer_keys},
                "focus": arrays["focus"][i],
                "label": int(arrays["label"][i]),
            }
            if len(ring) < ring_capacity:
                ring.append(rec)
            else:
                swap_idx = int(rng.integers(0, ring_capacity))
                yield ring[swap_idx]
                ring[swap_idx] = rec

    rng.shuffle(ring)  # type: ignore[arg-type]
    yield from ring
