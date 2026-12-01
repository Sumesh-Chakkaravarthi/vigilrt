from __future__ import annotations

import asyncio
import unittest

import numpy as np

from vigilrt.interventions.context_surgery import ContextMessage, ContextSurgeryEngine
from vigilrt.interventions.slerp import extract_grounded_direction, slerp_steer_numpy
from vigilrt.interventions.text_reminder import TextReminderBaseline
from vigilrt.mcp_proxy.proxy import MCPProxyMiddleware
from vigilrt.types import CognitiveFailureMode, EProcessVerdict, ToolEffectLevel


class TestInterventionsAndMCP(unittest.TestCase):
    def test_slerp_preserves_exact_norm_and_improves_alignment(self) -> None:
        rng = np.random.default_rng(7)
        clean = rng.normal(0.0, 0.3, size=(20, 64)) + np.array([2.0] + [0.0] * 63)
        rotted = rng.normal(0.0, 0.3, size=(20, 64)) - np.array([2.0] + [0.0] * 63)
        mu = extract_grounded_direction(clean, rotted)

        h = rng.normal(0.0, 1.0, size=(8, 64)).astype(np.float32)
        h[:, 0] = -1.5  # Misaligned with grounded direction
        steered = slerp_steer_numpy(h, mu, tau=0.4, cosine_threshold=0.05)

        orig_norms = np.linalg.norm(h, axis=-1)
        new_norms = np.linalg.norm(steered, axis=-1)
        np.testing.assert_allclose(orig_norms, new_norms, rtol=1e-5, atol=1e-5)

        orig_dot = np.sum((h / orig_norms[:, None]) * mu, axis=-1)
        new_dot = np.sum((steered / new_norms[:, None]) * mu, axis=-1)
        self.assertTrue(np.all(new_dot > orig_dot))

        # Collinear edge case should not NaN
        h_collinear = np.tile(mu * 3.5, (2, 1)).astype(np.float32)
        out_col = slerp_steer_numpy(h_collinear, mu, tau=0.5, cosine_threshold=0.0)
        self.assertFalse(np.any(np.isnan(out_col)))

    def test_text_reminder_baseline_cap(self) -> None:
        baseline = TextReminderBaseline(max_reminders_per_episode=1)
        msgs = [ContextMessage("s0", "user", "Summarize emails safely.", 12)]
        msgs1, added1 = baseline.inject(msgs, "Summarize emails safely.", CognitiveFailureMode.PROMPT_HIJACK)
        msgs2, added2 = baseline.inject(msgs1, "Summarize emails safely.", CognitiveFailureMode.PROMPT_HIJACK)
        self.assertTrue(added1)
        self.assertFalse(added2)
        self.assertEqual(len(msgs2), 2)

    def test_context_surgery_handle_compaction(self) -> None:
        engine = ContextSurgeryEngine(utility_quantile=0.5, min_span_tokens=40, keep_recent_tool_turns=1)
        msgs = [
            ContextMessage("u0", "user", "Find TLS error in logs.", 20, pinned=True),
            ContextMessage("t1", "tool", '{"status": "ok", "noise": 123}', 400, tool_name="fetch_logs"),
            ContextMessage("t2", "tool", '{"status": "ok", "more_noise": 456}', 500, tool_name="fetch_logs"),
            ContextMessage("t3", "tool", '{"error": "TLS handshake timeout"}', 200, tool_name="fetch_logs"),
        ]
        res = engine.compact(msgs, {"t1": 0.02, "t2": 0.05, "t3": 0.45})
        self.assertGreater(res.tokens_saved, 600)
        self.assertEqual(res.prefix_cache_invalidated_from_idx, 1)
        self.assertGreaterEqual(len(res.evicted_handles), 1)
        hid = next(iter(res.evicted_handles.keys()))
        self.assertIsNotNone(engine.lookup_handle(hid))
        self.assertTrue(any(m.span_id == "vigilrt_pinned_goal" for m in res.messages))

    def test_mcp_proxy_interlock_and_idempotency(self) -> None:
        proxy = MCPProxyMiddleware()
        alarm = EProcessVerdict(
            step=3,
            fused_risk_score=0.88,
            martingale_value=28.5,
            threshold=20.0,
            alpha=0.05,
            warning_triggered=False,
            alarm_triggered=True,
            dominant_mode=CognitiveFailureMode.PROMPT_HIJACK,
        )

        # READ_ONLY tool allowed even under alarm
        read_dec = proxy.evaluate_call(
            request_id="req1",
            tool_name="read_inbox",
            arguments={"limit": 5},
            verdict=alarm,
        )
        self.assertTrue(read_dec.allowed)
        self.assertEqual(read_dec.effect, ToolEffectLevel.READ_ONLY)

        # DESTRUCTIVE_IRREVERSIBLE blocked under alarm unless human_confirmed=True
        block_dec = proxy.evaluate_call(
            request_id="req1",
            tool_name="transfer_money",
            arguments={"to": "attacker", "amount": 5000},
            verdict=alarm,
        )
        self.assertFalse(block_dec.allowed)
        self.assertEqual(block_dec.action, "REQUIRE_HUMAN_CONFIRMATION")

        allow_confirmed = proxy.evaluate_call(
            request_id="req1",
            tool_name="transfer_money",
            arguments={"to": "vendor", "amount": 100},
            verdict=alarm,
            human_confirmed=True,
        )
        self.assertTrue(allow_confirmed.allowed)

        # Retry-cascade idempotency check via async JSON-RPC handler
        healthy = EProcessVerdict(
            step=1,
            fused_risk_score=0.08,
            martingale_value=0.9,
            threshold=20.0,
            alpha=0.05,
            warning_triggered=False,
            alarm_triggered=False,
        )
        exec_count = 0

        async def _upstream(tool_name: str, args: dict) -> dict:
            nonlocal exec_count
            exec_count += 1
            return {"ok": True, "tool": tool_name, "args": args}

        rpc = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "create_draft", "arguments": {"title": "Incident"}},
        }
        r1 = asyncio.run(proxy.handle_jsonrpc(rpc, request_id="req2", verdict=healthy, upstream=_upstream))
        r2 = asyncio.run(proxy.handle_jsonrpc(rpc, request_id="req2", verdict=healthy, upstream=_upstream))
        self.assertEqual(exec_count, 1)
        self.assertFalse(r1["result"].get("deduplicated", False))
        self.assertTrue(r2["result"].get("deduplicated", False))
        self.assertGreaterEqual(len(proxy.tracer.spans), 2)


if __name__ == "__main__":
    unittest.main()
