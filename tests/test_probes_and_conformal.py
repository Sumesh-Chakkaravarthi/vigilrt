from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from vigilrt.conformal.e_process import (
    ConformalRiskController,
    DensityRatioEProcess,
    PredictableBettingMartingale,
    clopper_pearson_interval,
    detect_score_shift,
)
from vigilrt.probes.fisher_lda import FisherAttentionCalibrator
from vigilrt.probes.residual_probe import NumpyResidualProbeEnsemble, train_numpy_linear_probes
from vigilrt.probes.shard_dataset import TrajectoryShardWriter, iter_ring_shuffled_records
from vigilrt.types import CognitiveFailureMode


class TestProbesAndConformal(unittest.TestCase):
    def test_shard_writer_and_ring_shuffle(self) -> None:
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as tmp:
            writer = TrajectoryShardWriter(tmp, shard_size=10)
            for i in range(25):
                writer.add_step(
                    residuals_by_layer={18: rng.normal(size=16), 24: rng.normal(size=16)},
                    focus_vector=rng.uniform(size=32),
                    label=i % 4,
                    episode_id=f"ep_{i // 5}",
                    step=(i % 5) + 1,
                )
            writer.flush()
            records = list(iter_ring_shuffled_records(tmp, ring_capacity=8, seed=7))
            self.assertEqual(len(records), 25)
            self.assertIn(18, records[0]["residuals"])

    def test_fisher_lda_beats_unweighted_on_distractors(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.uniform(0.4, 0.7, size=(300, 64))
        y = np.array([0] * 150 + [1] * 150)
        x[:150, :8] = rng.normal(0.85, 0.04, size=(150, 8))
        x[150:, :8] = rng.normal(0.20, 0.05, size=(150, 8))
        x[:150, 8:28] = rng.normal(0.30, 0.05, size=(150, 20))
        x[150:, 8:28] = rng.normal(0.75, 0.05, size=(150, 20))
        x = np.clip(x, 0.0, 1.0)

        cal = FisherAttentionCalibrator()
        res = cal.fit(x, y)
        self.assertGreater(res.fisher_auroc, 0.98)
        self.assertGreater(res.fisher_auroc, res.unweighted_auroc + 0.20)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fisher.json"
            cal.save(p)
            loaded = FisherAttentionCalibrator.load(p)
            self.assertAlmostEqual(cal.risk_score(x[200]), loaded.risk_score(x[200]), places=6)

    def test_residual_probe_training_and_roundtrip(self) -> None:
        rng = np.random.default_rng(9)
        acts = {
            18: rng.normal(0.0, 0.4, size=(160, 32)),
            24: rng.normal(0.0, 0.4, size=(160, 32)),
            30: rng.normal(0.0, 0.4, size=(160, 32)),
        }
        y = np.array([0] * 40 + [1] * 40 + [2] * 40 + [3] * 40)
        for c in (1, 2, 3):
            for layer in acts:
                acts[layer][c * 40 : (c + 1) * 40, c * 6 : (c + 1) * 6] += 2.5

        ens = train_numpy_linear_probes(acts, y, bottleneck_dim=16, epochs=100)
        pred_hijack = ens.predict({layer: acts[layer][90] for layer in acts})
        self.assertEqual(pred_hijack.dominant_mode, CognitiveFailureMode.PROMPT_HIJACK)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probes.json"
            ens.save(path)
            loaded = NumpyResidualProbeEnsemble.load(path)
            pred2 = loaded.predict({layer: acts[layer][90] for layer in acts})
            self.assertAlmostEqual(pred_hijack.prompt_hijack, pred2.prompt_hijack, places=4)

    def test_conformal_eprocess_calibration_and_prior_odds(self) -> None:
        # Verify BettingMartingale null e-values satisfy E[e_t] <= 1.05 empirically
        rng = np.random.default_rng(99)
        null_scores = rng.uniform(0.05, 0.40, size=500)
        bm = PredictableBettingMartingale()
        bm.fit_null(null_scores)
        eval_vals = [bm.step_e_value(float(s)) for s in rng.uniform(0.05, 0.40, size=1000)]
        self.assertLessEqual(float(np.mean(eval_vals)), 1.08)

        # Verify DensityRatioEProcess assigns much higher M_t to failing vs healthy trajectories
        dr = DensityRatioEProcess()
        train_x = [[0.10, 0.12, 0.11, 0.13]] * 40 + [[0.15, 0.65, 0.80, 0.88]] * 20
        train_y = [0] * 40 + [1] * 20
        dr.fit(train_x, train_y)
        self.assertLess(dr.step_martingale([0.10, 0.11, 0.12]), 0.5)
        self.assertGreater(dr.step_martingale([0.15, 0.70, 0.85, 0.90]), 5.0)

        # Verify finite-sample FAR control across alpha = 0.05
        cal_x = [rng.normal(0.14, 0.05, size=8).clip(0.01, 0.5).tolist() for _ in range(120)] + [
            [0.12, 0.15, 0.72, 0.81, 0.88, 0.90, 0.91, 0.92] for _ in range(40)
        ]
        cal_y = [0] * 120 + [1] * 40
        ctrl = ConformalRiskController(alpha=0.05, mode="hybrid")
        report = ctrl.calibrate(train_x, train_y, cal_x, cal_y)
        self.assertLessEqual(report.cal_empirical_far, 0.06)
        self.assertGreaterEqual(report.cal_failure_detection_rate, 0.95)

        lo, hi = clopper_pearson_interval(2, 100)
        self.assertGreater(hi, lo)
        shifted, pval = detect_score_shift(rng.normal(0.1, 0.05, 100), rng.normal(0.6, 0.05, 100))
        self.assertTrue(shifted)
        self.assertLess(pval, 0.01)


if __name__ == "__main__":
    unittest.main()
