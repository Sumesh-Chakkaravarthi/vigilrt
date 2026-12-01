"""Multi-layer residual risk probes, Fisher LDA head calibrator, and NVMe shard streaming."""

from vigilrt.probes.fisher_lda import FisherAttentionCalibrator, FisherCalibrationResult
from vigilrt.probes.residual_probe import (
    NumpyResidualProbeEnsemble,
    ProbeTrainerConfig,
    train_numpy_linear_probes,
)
from vigilrt.probes.shard_dataset import TrajectoryShardWriter, iter_ring_shuffled_records

__all__ = [
    "FisherAttentionCalibrator",
    "FisherCalibrationResult",
    "NumpyResidualProbeEnsemble",
    "ProbeTrainerConfig",
    "TrajectoryShardWriter",
    "iter_ring_shuffled_records",
    "train_numpy_linear_probes",
]
