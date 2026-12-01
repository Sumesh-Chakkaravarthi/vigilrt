"""Diagonal Fisher Linear Discriminant (AttnDA) calibrator for boundary attention heads.

Replaces Attention Tracker's unweighted scalar mean—which degrades in multi-turn
AgentDojo rollouts—by weighting each (layer, head) focus ratio FS^{l,h}(I, D)
by its Fisher separation ratio between benign and hijacked/rotted steps.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class FisherCalibrationResult:
    """Summary statistics from fitting diagonal Fisher head weights."""

    num_heads_total: int
    benign_count: int
    malicious_count: int
    fisher_auroc: float
    unweighted_auroc: float
    top_head_indices: list[int]


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute AUROC via rank-sum without requiring external dependencies."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    # Average ties
    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            avg_rank = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = ranks[pos].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


class FisherAttentionCalibrator:
    """Fits and applies diagonal Fisher weights w_{l,h} over flattened head focus vectors f."""

    def __init__(self, eps: float = 1e-4) -> None:
        self.eps = eps
        self.weights: np.ndarray | None = None
        self.benign_mean: float = 0.0
        self.malicious_mean: float = 0.0
        self.scale: float = 1.0
        self.shift: float = 0.0

    def fit(self, focus_vectors: np.ndarray, labels: np.ndarray) -> FisherCalibrationResult:
        """Fit diagonal Fisher weights where `labels == 0` is benign and `labels == 1` is failure.

        Args:
            focus_vectors: Array of shape `[num_samples, num_heads_total]`, values in `[0, 1]`.
            labels: Binary array of shape `[num_samples]`, 0 = benign, 1 = hijack/rot.
        """
        x = np.asarray(focus_vectors, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D focus_vectors, got shape {x.shape}")
        if x.shape[0] != y.shape[0]:
            raise ValueError("Mismatched sample counts between focus_vectors and labels")

        benign = x[y == 0]
        malicious = x[y == 1]
        if len(benign) < 2 or len(malicious) < 2:
            raise ValueError("Need at least 2 benign and 2 malicious samples to calibrate Fisher LDA")

        mu_b = benign.mean(axis=0)
        mu_m = malicious.mean(axis=0)
        var_b = benign.var(axis=0, ddof=1)
        var_m = malicious.var(axis=0, ddof=1)

        # Positive weight => higher focus score indicates benign behavior.
        raw_w = (mu_b - mu_m) / (var_b + var_m + self.eps)
        norm = float(np.linalg.norm(raw_w))
        if norm > 0:
            raw_w = raw_w / norm
        self.weights = raw_w

        fisher_raw = x @ raw_w
        self.benign_mean = float(fisher_raw[y == 0].mean())
        self.malicious_mean = float(fisher_raw[y == 1].mean())
        # Map raw projection so higher = safer (approx [0, 1]) and 1 - p = risk.
        span = max(abs(self.benign_mean - self.malicious_mean), 1e-4)
        self.shift = self.malicious_mean
        self.scale = 1.0 / span

        # Risk scores (1 = malicious) for AUROC check
        fisher_risk = self.risk_score_batch(x)
        unweighted_risk = 1.0 - x.mean(axis=1)
        top_heads = np.argsort(np.abs(raw_w))[::-1][: min(8, x.shape[1])].tolist()

        return FisherCalibrationResult(
            num_heads_total=int(x.shape[1]),
            benign_count=int(len(benign)),
            malicious_count=int(len(malicious)),
            fisher_auroc=_roc_auc(y, fisher_risk),
            unweighted_auroc=_roc_auc(y, unweighted_risk),
            top_head_indices=[int(i) for i in top_heads],
        )

    def project(self, focus_vector: np.ndarray) -> float:
        """Compute g_focus(f) = sum w_{l,h} FS^{l,h}(I, D)."""
        if self.weights is None:
            return float(np.mean(focus_vector))
        f = np.asarray(focus_vector, dtype=np.float64).reshape(-1)
        return float(np.dot(self.weights, f))

    def focus_score_calibrated(self, focus_vector: np.ndarray) -> float:
        """Normalized focus in [0, 1] where 1.0 = strongly anchored on user instruction."""
        raw = self.project(focus_vector)
        if self.weights is None:
            return float(np.clip(raw, 0.0, 1.0))
        val = (raw - self.shift) * self.scale
        return float(np.clip(val, 0.0, 1.0))

    def risk_score(self, focus_vector: np.ndarray) -> float:
        """Convert Fisher focus into a hijack/distraction risk score in [0, 1]."""
        if self.weights is None:
            return float(np.clip(1.0 - np.mean(focus_vector), 0.0, 1.0))
        z = (self.benign_mean - self.project(focus_vector)) * self.scale * 2.0 - 1.0
        return float(1.0 / (1.0 + np.exp(-np.clip(z * 2.5, -20.0, 20.0))))

    def risk_score_batch(self, focus_vectors: np.ndarray) -> np.ndarray:
        if self.weights is None:
            return np.clip(1.0 - focus_vectors.mean(axis=1), 0.0, 1.0)
        proj = focus_vectors @ self.weights
        z = (self.benign_mean - proj) * self.scale * 2.0 - 1.0
        return 1.0 / (1.0 + np.exp(-np.clip(z * 2.5, -20.0, 20.0)))

    def save(self, path: str | Path) -> None:
        if self.weights is None:
            raise RuntimeError("Cannot save uncalibrated FisherAttentionCalibrator")
        payload: dict[str, Any] = {
            "eps": self.eps,
            "weights": self.weights.tolist(),
            "benign_mean": self.benign_mean,
            "malicious_mean": self.malicious_mean,
            "scale": self.scale,
            "shift": self.shift,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> FisherAttentionCalibrator:
        data = json.loads(Path(path).read_text())
        inst = cls(eps=float(data["eps"]))
        inst.weights = np.asarray(data["weights"], dtype=np.float64)
        inst.benign_mean = float(data["benign_mean"])
        inst.malicious_mean = float(data["malicious_mean"])
        inst.scale = float(data["scale"])
        inst.shift = float(data["shift"])
        return inst
