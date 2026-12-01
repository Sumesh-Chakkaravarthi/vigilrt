from __future__ import annotations

import json
import os
import unittest

import numpy as np

from vigilrt.config import ModelArchitectureSpec, VigilRTConfig
from vigilrt.vllm_plugin import plugin as plugin_mod
from vigilrt.vllm_plugin.boundary_attention import compute_boundary_focus_numpy
from vigilrt.vllm_plugin.compat import run_compatibility_check
from vigilrt.vllm_plugin.endpoints import TelemetryStateStore
from vigilrt.vllm_plugin.span_tracker import SpanRegistry, SpanRole, parse_qwen3_spans


class TestConfigAndPlugin(unittest.TestCase):
    def test_qwen3_8b_hardware_math(self) -> None:
        spec = ModelArchitectureSpec()
        self.assertEqual(spec.gqa_group_size, 4)
        self.assertEqual(spec.kv_bytes_per_token(2), 144 * 1024)
        naive_gb = spec.naive_attention_bytes(16384, 2) / (1024**3)
        boundary_mb = spec.boundary_attention_bytes(16384, 2) / (1024**2)
        self.assertAlmostEqual(naive_gb, 64.0, places=4)
        self.assertAlmostEqual(boundary_mb, 4.0, places=4)

    def test_config_validation(self) -> None:
        cfg = VigilRTConfig()
        cfg.validate()
        bad = VigilRTConfig(alpha=1.5)
        with self.assertRaises(ValueError):
            bad.validate()

    def test_compat_report(self) -> None:
        report = run_compatibility_check(target_vram_gb=24.0)
        self.assertEqual(report.cudagraph_mode, "FULL_DECODE_ONLY")
        self.assertTrue(report.fp8_recommended)
        self.assertAlmostEqual(report.boundary_attn_16k_mb, 4.0, places=2)
        self.assertLess(report.estimated_32k_total_gb, 15.0)
        # Ensure JSON serializable
        json.dumps(report.to_dict())

    def test_plugin_kill_switch_and_idempotency(self) -> None:
        orig_reg = plugin_mod._REGISTERED
        orig_mgr = plugin_mod._ACTIVE_HOOK_MANAGER
        orig_env = os.environ.get("VIGILRT_ENABLED")
        try:
            plugin_mod._REGISTERED = False
            os.environ["VIGILRT_ENABLED"] = "0"
            self.assertFalse(plugin_mod.register_general_plugin())

            os.environ["VIGILRT_ENABLED"] = "1"
            self.assertTrue(plugin_mod.register_general_plugin())
            first_mgr = plugin_mod.get_active_hook_manager()
            self.assertIsNotNone(first_mgr)
            # Second call is idempotent
            self.assertTrue(plugin_mod.register_general_plugin())
            self.assertIs(plugin_mod.get_active_hook_manager(), first_mgr)
        finally:
            plugin_mod._REGISTERED = orig_reg
            plugin_mod._ACTIVE_HOOK_MANAGER = orig_mgr
            if orig_env is None:
                os.environ.pop("VIGILRT_ENABLED", None)
            else:
                os.environ["VIGILRT_ENABLED"] = orig_env

    def test_span_parser_and_boundary_attention_gqa(self) -> None:
        # <im_start> user ... <im_end> <im_start> tool ... <im_end>
        tokens = [151644, 872, 10, 11, 12, 151645, 151644, 14880, 20, 21, 22, 23, 151645]
        spans = parse_qwen3_spans(tokens)
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0].role, SpanRole.USER_INSTRUCTION)
        self.assertEqual(spans[1].role, SpanRole.TOOL_OUTPUT)

        reg = SpanRegistry()
        reg.register("req_1", spans)
        self.assertEqual(len(reg.get("req_1")), 2)

        # Make query strongly aligned with instruction keys (positions 2..4) and orthogonal to tool keys
        q = np.zeros((32, 128), dtype=np.float32)
        k = np.zeros((len(tokens), 8, 128), dtype=np.float32)
        q[:, 0] = 6.0
        k[2:5, :, 0] = 6.0
        k[8:12, :, 1] = 1.0

        focus, utilities = compute_boundary_focus_numpy(q, k, spans)
        self.assertEqual(focus.shape, (32,))
        # Exact analytical value: 3*exp(36/sqrt(128)) / (3*exp(36/sqrt(128)) + 4) ~= 0.94756
        self.assertAlmostEqual(float(focus.mean()), 0.94756, places=4)
        self.assertIn(spans[1].span_id, utilities)

    def test_telemetry_store(self) -> None:
        store = TelemetryStateStore()
        store.record({"request_id": "r1", "step": 1, "verdict": {"martingale_value": 1.2}})
        self.assertEqual(store.latest_for("r1")["step"], 1)
        self.assertEqual(len(store.history_for("r1")), 1)


if __name__ == "__main__":
    unittest.main()
