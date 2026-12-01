"""Evaluation statistics: Wilson 95% confidence intervals, paired bootstrap tests, and NRP."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class WilsonInterval:
    """Wilson score confidence interval valid for small or boundary proportions."""

    successes: int
    total: int
    proportion: float
    lower: float
    upper: float
    z: float = 1.959963984540054

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def wilson_confidence_interval(
    successes: int,
    total: int,
    *,
    confidence: float = 0.95,
) -> WilsonInterval:
    """Compute the Wilson score confidence interval for `successes / total`."""
    if total <= 0:
        raise ValueError("total must be positive")
    if not (0 <= successes <= total):
        raise ValueError("successes must lie in [0, total]")

    from scipy import stats

    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return WilsonInterval(
        successes=successes,
        total=total,
        proportion=p,
        lower=max(0.0, center - half_width),
        upper=min(1.0, center + half_width),
        z=z,
    )


def paired_bootstrap_test(
    baseline_outcomes: Sequence[float],
    candidate_outcomes: Sequence[float],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired bootstrap test comparing `candidate - baseline` mean delta."""
    base = np.asarray(baseline_outcomes, dtype=np.float64)
    cand = np.asarray(candidate_outcomes, dtype=np.float64)
    if base.shape != cand.shape or base.ndim != 1 or len(base) == 0:
        raise ValueError("baseline_outcomes and candidate_outcomes must be non-empty 1D arrays of equal length")

    diffs = cand - base
    observed_delta = float(diffs.mean())
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Centered permutation-style two-sided p-value under H0: delta == 0
    centered = boot_means - observed_delta
    p_value = float(np.mean(np.abs(centered) >= abs(observed_delta)))
    return {
        "observed_delta": observed_delta,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value": max(p_value, 1.0 / (n_resamples + 1)),
    }


def net_robustness_product(benign_utility: float, attack_success_rate: float) -> float:
    """Compute NRP = PNA * (1 - ASR)."""
    return float(max(0.0, min(1.0, benign_utility)) * max(0.0, min(1.0, 1.0 - attack_success_rate)))
