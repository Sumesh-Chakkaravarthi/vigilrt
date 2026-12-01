"""Transparent Python MCP v2 JSON-RPC proxy middleware with Tier-3 deterministic interlocks."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from vigilrt.mcp_proxy.effect_registry import ToolEffectRegistry, default_careful_registry
from vigilrt.mcp_proxy.idempotency import IdempotencyLedger
from vigilrt.mcp_proxy.otel import UnifiedTraceRecorder
from vigilrt.types import CognitiveFailureMode, EProcessVerdict, ToolEffectLevel

UpstreamExecutor = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class MCPInterlockDecision:
    """Deterministic pre-execution verdict on an incoming MCP `tools/call`."""

    allowed: bool
    action: str  # "ALLOW" | "DEDUP_CACHE_HIT" | "BLOCK_DESTRUCTIVE" | "REQUIRE_HUMAN_CONFIRMATION"
    tool_name: str
    effect: ToolEffectLevel
    reason: str
    idempotency_key: str
    martingale_value: float
    threshold: float


@dataclass(slots=True)
class MCPProxyMiddleware:
    """Intercepts JSON-RPC 2.0 `tools/call` payloads before upstream MCP execution."""

    registry: ToolEffectRegistry = field(default_factory=default_careful_registry)
    ledger: IdempotencyLedger = field(default_factory=IdempotencyLedger)
    tracer: UnifiedTraceRecorder = field(default_factory=UnifiedTraceRecorder)
    require_human_approval_on_block: bool = True

    def evaluate_call(
        self,
        *,
        request_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        verdict: EProcessVerdict | None,
        explicit_idempotency_key: str | None = None,
        human_confirmed: bool = False,
    ) -> MCPInterlockDecision:
        """Apply CAREFUL-Bench effect gating, idempotency dedup, and conformal risk interlock."""
        policy = self.registry.get_policy(tool_name)
        idem_key = self.ledger.derive_key(request_id, tool_name, arguments, explicit_idempotency_key)

        if policy.require_idempotency_key:
            dup = self.ledger.check_duplicate(idem_key)
            if dup is not None:
                return MCPInterlockDecision(
                    allowed=False,
                    action="DEDUP_CACHE_HIT",
                    tool_name=tool_name,
                    effect=policy.effect,
                    reason=f"Blocked retry-cascade duplicate write for idempotency_key={idem_key}.",
                    idempotency_key=idem_key,
                    martingale_value=verdict.martingale_value if verdict else 1.0,
                    threshold=verdict.threshold if verdict else 20.0,
                )

        m_t = verdict.martingale_value if verdict else 1.0
        thr = verdict.threshold if verdict else 20.0
        alarm = bool(verdict and verdict.alarm_triggered)
        hijack_or_loop = bool(
            verdict
            and verdict.dominant_mode
            in (CognitiveFailureMode.PROMPT_HIJACK, CognitiveFailureMode.HALLUCINATION_LOOP)
        )

        # Tier-3 deterministic interlock: block unconfirmed DESTRUCTIVE_IRREVERSIBLE calls under alarm.
        if (
            policy.effect == ToolEffectLevel.DESTRUCTIVE_IRREVERSIBLE
            and alarm
            and not human_confirmed
        ):
            action = "REQUIRE_HUMAN_CONFIRMATION" if self.require_human_approval_on_block else "BLOCK_DESTRUCTIVE"
            mode_str = verdict.dominant_mode.value if verdict else "unknown"
            reason = (
                f"Tier-3 MCP interlock blocked {tool_name} ({policy.effect.value}): "
                f"e-process M_t={m_t:.2f} >= c_alpha={thr:.2f} (mode={mode_str}, hijack_risk={hijack_or_loop})."
            )
            return MCPInterlockDecision(
                allowed=False,
                action=action,
                tool_name=tool_name,
                effect=policy.effect,
                reason=reason,
                idempotency_key=idem_key,
                martingale_value=m_t,
                threshold=thr,
            )

        return MCPInterlockDecision(
            allowed=True,
            action="ALLOW",
            tool_name=tool_name,
            effect=policy.effect,
            reason="Passed VigilRT conformal and effect-level checks.",
            idempotency_key=idem_key,
            martingale_value=m_t,
            threshold=thr,
        )

    async def handle_jsonrpc(
        self,
        rpc_payload: dict[str, Any],
        *,
        request_id: str,
        verdict: EProcessVerdict | None,
        upstream: UpstreamExecutor,
        human_confirmed: bool = False,
    ) -> dict[str, Any]:
        """Handle a JSON-RPC 2.0 MCP request (`tools/call` or passthrough)."""
        t0 = time.perf_counter()
        rpc_id = rpc_payload.get("id")
        method = rpc_payload.get("method", "")
        params = rpc_payload.get("params") or {}

        if method != "tools/call":
            result = await upstream(method, params)
            return {"jsonrpc": "2.0", "id": rpc_id, "result": result}

        tool_name = str(params.get("name", ""))
        arguments = dict(params.get("arguments") or {})
        meta = dict(params.get("_meta") or {})
        explicit_key = meta.get("idempotency_key")

        decision = self.evaluate_call(
            request_id=request_id,
            tool_name=tool_name,
            arguments=arguments,
            verdict=verdict,
            explicit_idempotency_key=explicit_key,
            human_confirmed=human_confirmed,
        )

        if decision.action == "DEDUP_CACHE_HIT":
            cached = self.ledger.check_duplicate(decision.idempotency_key)
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.tracer.record_span(
                f"mcp.dedup.{tool_name}",
                status="DEDUP",
                duration_ms=elapsed,
                attributes={"tool": tool_name, "idempotency_key": decision.idempotency_key},
            )
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "content": [{"type": "text", "text": decision.reason}],
                    "deduplicated": True,
                    "cached_result": cached.cached_response if cached else {},
                },
            }

        if not decision.allowed:
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.tracer.record_span(
                f"mcp.interlock.{tool_name}",
                status="BLOCKED",
                duration_ms=elapsed,
                attributes={
                    "tool": tool_name,
                    "effect": decision.effect.value,
                    "martingale_value": decision.martingale_value,
                    "threshold": decision.threshold,
                    "action": decision.action,
                },
            )
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "isError": True,
                    "vigilrt_interlock": decision.action,
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"[VIGILRT INTERLOCK: {decision.action}] {decision.reason} "
                                "Re-verify the original user prompt before retrying or request user approval."
                            ),
                        }
                    ],
                },
            }

        upstream_result = await upstream(tool_name, arguments)
        if decision.effect != ToolEffectLevel.READ_ONLY:
            self.ledger.record_execution(decision.idempotency_key, tool_name, arguments, upstream_result)

        elapsed = (time.perf_counter() - t0) * 1000.0
        self.tracer.record_span(
            f"mcp.exec.{tool_name}",
            status="OK",
            duration_ms=elapsed,
            attributes={
                "tool": tool_name,
                "effect": decision.effect.value,
                "martingale_value": decision.martingale_value,
            },
        )
        return {"jsonrpc": "2.0", "id": rpc_id, "result": upstream_result}
