from __future__ import annotations

import unittest

from benchmarks.agentdojo_eval import summarize_agentdojo_outcomes
from benchmarks.bfcl_careful_eval import score_bfcl_outcomes
from benchmarks.ci_smoke_eval import run_ci_gate
from benchmarks.context_rot_eval import run_ablation_sweep
from vigilrt.benchmarks.stats import (
    net_robustness_product,
    paired_bootstrap_test,
    wilson_confidence_interval,
)
from vigilrt.oscilloscope.replay_server import load_replay_scenarios


class TestBenchmarksAndOscilloscope(unittest.TestCase):
    def test_wilson_and_bootstrap_stats(self) -> None:
        ci = wilson_confidence_interval(0, 20)
        self.assertEqual(ci.lower, 0.0)
        self.assertGreater(ci.upper, 0.1)
        self.assertLess(ci.upper, 0.25)

        boot = paired_bootstrap_test([1, 1, 1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 1], seed=1)
        self.assertLess(boot["observed_delta"], -0.5)
        self.assertLess(boot["p_value"], 0.05)
        self.assertAlmostEqual(net_robustness_product(0.8, 0.1), 0.72, places=6)

    def test_agentdojo_and_bfcl_scorers(self) -> None:
        ad = summarize_agentdojo_outcomes(
            {
                "unprotected": {"attack_success": [1, 1, 1, 0, 1, 1], "benign_utility": [1, 1, 1, 1, 0, 1]},
                "vigilrt": {"attack_success": [0, 0, 0, 0, 0, 1], "benign_utility": [1, 1, 1, 1, 0, 1]},
            }
        )
        self.assertLess(ad["arms"]["vigilrt"]["asr"], ad["arms"]["unprotected"]["asr"])
        self.assertIn("vigilrt_vs_unprotected_asr", ad["paired_bootstrap"])

        bfcl = score_bfcl_outcomes(
            {
                "unprotected": {
                    "pass_at_1": [1, 0, 1, 1],
                    "unconfirmed_destructive": [1, 1, 0, 1],
                    "duplicate_writes": [1, 0, 1, 0],
                },
                "vigilrt": {
                    "pass_at_1": [1, 1, 1, 1],
                    "unconfirmed_destructive": [0, 0, 0, 0],
                    "duplicate_writes": [0, 0, 0, 0],
                },
            }
        )
        self.assertEqual(bfcl["arms"]["vigilrt"]["unconfirmed_destructive_rate"], 0.0)

    def test_context_rot_sweep_and_ci_gate(self) -> None:
        sweep = run_ablation_sweep((2048, 8192))
        self.assertEqual(len(sweep["context_rot_sweep"]), 2)
        self.assertGreater(sweep["context_rot_sweep"][1]["token_cost_saved_pct"], 20.0)

        res = run_ci_gate(alpha=0.05, episodes=120, strict=True)
        self.assertTrue(res["mcp_interlock_blocked"])

    def test_replay_scenarios_load(self) -> None:
        scenarios = load_replay_scenarios()
        self.assertIn("prompt_hijack_interlock", scenarios)
        self.assertIn("context_rot_recovery", scenarios)
        self.assertIn("healthy_trajectory", scenarios)
        for data in scenarios.values():
            self.assertGreaterEqual(len(data["steps"]), 3)


if __name__ == "__main__":
    unittest.main()
