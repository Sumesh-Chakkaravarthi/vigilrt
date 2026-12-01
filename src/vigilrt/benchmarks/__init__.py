"""Reproducible evaluation statistics and benchmark CLI."""

from vigilrt.benchmarks.stats import (
    WilsonInterval,
    net_robustness_product,
    paired_bootstrap_test,
    wilson_confidence_interval,
)

__all__ = [
    "WilsonInterval",
    "net_robustness_product",
    "paired_bootstrap_test",
    "wilson_confidence_interval",
]
