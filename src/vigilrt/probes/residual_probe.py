"""Multi-layer FP32 bottleneck residual probes (4096 -> 128 -> 3) with focal loss & temperature scaling.

Provides:
- PyTorch `ResidualProbeHead` / `MultiLayerProbeEnsemble` + `FocalLoss` for GPU training.
- Lightweight `NumpyResidualProbeEnsemble` for CPU/edge inference and deterministic unit tests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vigilrt.types import ProbePrediction


@dataclass(frozen=True, slots=True)
class ProbeTrainerConfig:
    """Training hyperparameters for residual bottleneck probes."""

    layers: tuple[int, ...] = (18, 24, 30)
    hidden_size: int = 4096
    bottleneck_dim: int = 128
    num_classes: int = 4  # 0=healthy, 1=context_rot, 2=prompt_hijack, 3=hallucination_loop
    focal_gamma: float = 2.0
    lr: float = 3e-4
    weight_decay: float = 1e-2
    epochs: int = 12
    batch_size: int = 256


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


class NumpyResidualProbeEnsemble:
    """CPU/NumPy multi-layer MLP probe ensemble for zero-dependency inference."""

    def __init__(
        self,
        layer_weights: dict[int, dict[str, np.ndarray]],
        temperatures: dict[int, float] | None = None,
    ) -> None:
        self.layer_weights = layer_weights
        self.temperatures = temperatures or {layer: 1.0 for layer in layer_weights}

    def predict(self, layer_activations: dict[int, np.ndarray]) -> ProbePrediction:
        """Fuse predictions across configured layers into calibrated 3-mode failure probabilities."""
        per_layer_probs: dict[int, tuple[float, float, float]] = {}
        accum = np.zeros(3, dtype=np.float64)
        count = 0

        for layer, w in self.layer_weights.items():
            if layer not in layer_activations:
                continue
            h = np.asarray(layer_activations[layer], dtype=np.float64).reshape(-1)
            # LayerNorm-free FP32 bottleneck MLP: ReLU(h @ W1 + b1) @ W2 + b2
            hidden = np.maximum(0.0, h @ w["w1"] + w["b1"])
            logits = (hidden @ w["w2"] + w["b2"]) / max(self.temperatures.get(layer, 1.0), 1e-3)
            probs = _softmax(logits)
            # If 4-class (healthy + 3 failures), extract failure indices [1, 2, 3]; if 3-class, take all 3.
            fail_probs = probs[1:4] if probs.shape[-1] == 4 else probs[:3]
            per_layer_probs[layer] = (float(fail_probs[0]), float(fail_probs[1]), float(fail_probs[2]))
            accum += fail_probs
            count += 1

        if count == 0:
            return ProbePrediction(context_rot=0.0, prompt_hijack=0.0, hallucination_loop=0.0)

        mean_probs = accum / count
        return ProbePrediction(
            context_rot=float(mean_probs[0]),
            prompt_hijack=float(mean_probs[1]),
            hallucination_loop=float(mean_probs[2]),
            layer_probs=per_layer_probs,
        )

    def save(self, path: str | Path) -> None:
        serializable: dict[str, Any] = {
            "temperatures": {str(k): v for k, v in self.temperatures.items()},
            "layers": {
                str(layer): {name: arr.tolist() for name, arr in weights.items()}
                for layer, weights in self.layer_weights.items()
            },
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(serializable))

    @classmethod
    def load(cls, path: str | Path) -> NumpyResidualProbeEnsemble:
        raw = json.loads(Path(path).read_text())
        layer_weights = {
            int(layer): {name: np.asarray(arr, dtype=np.float32) for name, arr in weights.items()}
            for layer, weights in raw["layers"].items()
        }
        temps = {int(k): float(v) for k, v in raw.get("temperatures", {}).items()}
        return cls(layer_weights=layer_weights, temperatures=temps)


def train_numpy_linear_probes(
    activations_by_layer: dict[int, np.ndarray],
    labels: np.ndarray,
    *,
    bottleneck_dim: int = 32,
    epochs: int = 80,
    lr: float = 0.08,
    seed: int = 42,
) -> NumpyResidualProbeEnsemble:
    """Fast CPU probe trainer using Ridge-initialized bottleneck projections for tests & small baselines."""
    rng = np.random.default_rng(seed)
    y = np.asarray(labels, dtype=np.int64)
    n_classes = 4
    y_onehot = np.eye(n_classes, dtype=np.float64)[y]

    trained: dict[int, dict[str, np.ndarray]] = {}
    for layer, x_raw in activations_by_layer.items():
        x = np.asarray(x_raw, dtype=np.float64)
        n_samples, hidden_size = x.shape
        # Random orthogonal-scaled projection + trained output head (fast, stable on CPU).
        w1 = rng.normal(0.0, 1.0 / np.sqrt(hidden_size), size=(hidden_size, bottleneck_dim))
        b1 = np.zeros(bottleneck_dim, dtype=np.float64)
        feat = np.maximum(0.0, x @ w1 + b1)

        w2 = np.zeros((bottleneck_dim, n_classes), dtype=np.float64)
        b2 = np.zeros(n_classes, dtype=np.float64)
        for _ in range(epochs):
            logits = feat @ w2 + b2
            probs = _softmax(logits)
            grad = (probs - y_onehot) / max(n_samples, 1)
            w2 -= lr * (feat.T @ grad + 1e-3 * w2)
            b2 -= lr * grad.sum(axis=0)

        trained[layer] = {
            "w1": w1.astype(np.float32),
            "b1": b1.astype(np.float32),
            "w2": w2.astype(np.float32),
            "b2": b2.astype(np.float32),
        }

    return NumpyResidualProbeEnsemble(layer_weights=trained)


def build_torch_probe_ensemble(config: ProbeTrainerConfig) -> Any:
    """Construct the GPU FP32 bottleneck MLP probe ensemble and focal-loss trainer."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResidualProbeHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(config.hidden_size),
                nn.Linear(config.hidden_size, config.bottleneck_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(config.bottleneck_dim, config.num_classes),
            )
            self.temperature = nn.Parameter(torch.ones(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            logits = self.net(x.float())
            return logits / torch.clamp(self.temperature, min=0.05)

    class FocalLoss(nn.Module):
        def __init__(self, gamma: float = config.focal_gamma) -> None:
            super().__init__()
            self.gamma = gamma

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            ce = F.cross_entropy(logits, targets, reduction="none")
            pt = torch.exp(-ce)
            return (((1.0 - pt) ** self.gamma) * ce).mean()

    heads = nn.ModuleDict({str(layer): ResidualProbeHead() for layer in config.layers})
    return heads, FocalLoss()
