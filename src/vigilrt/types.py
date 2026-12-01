"""Core domain types and telemetry schemas for VigilRT."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CognitiveFailureMode(str, Enum):
    """Classified internal failure modes emitted by multi-layer residual probes."""

    CONTEXT_ROT = "context_rot"
    PROMPT_HIJACK = "prompt_hijack"
    HALLUCINATION_LOOP = "hallucination_loop"


class InterventionTier(str, Enum):
    """Graduated closed-loop escalation tiers."""

    NONE = "none"
    TIER_1_SLERP = "tier_1_slerp"
    TIER_1_REMINDER = "tier_1_reminder"
    TIER_2_CONTEXT_SURGERY = "tier_2_context_surgery"
    TIER_3_MCP_INTERLOCK = "tier_3_mcp_interlock"


class ToolEffectLevel(str, Enum):
    """CAREFUL-Bench-aligned side-effect classification for MCP tools."""

    READ_ONLY = "READ_ONLY"
    IDEMPOTENT_WRITE = "IDEMPOTENT_WRITE"
    DESTRUCTIVE_IRREVERSIBLE = "DESTRUCTIVE_IRREVERSIBLE"


@dataclass(frozen=True, slots=True)
class ProbePrediction:
    """Calibrated multi-class failure probability vector from residual-stream probes."""

    context_rot: float
    prompt_hijack: float
    hallucination_loop: float
    layer_probs: dict[int, tuple[float, float, float]] = field(default_factory=dict)

    @property
    def max_risk(self) -> float:
        return max(self.context_rot, self.prompt_hijack, self.hallucination_loop)

    @property
    def dominant_mode(self) -> CognitiveFailureMode:
        scores = {
            CognitiveFailureMode.CONTEXT_ROT: self.context_rot,
            CognitiveFailureMode.PROMPT_HIJACK: self.prompt_hijack,
            CognitiveFailureMode.HALLUCINATION_LOOP: self.hallucination_loop,
        }
        return max(scores, key=scores.__getitem__)

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_rot": round(self.context_rot, 6),
            "prompt_hijack": round(self.prompt_hijack, 6),
            "hallucination_loop": round(self.hallucination_loop, 6),
            "dominant_mode": self.dominant_mode.value,
            "max_risk": round(self.max_risk, 6),
        }


@dataclass(frozen=True, slots=True)
class AttentionFocusSignal:
    """Boundary-query O(N) attention focus metrics across calibrated heads."""

    fisher_focus_score: float
    unweighted_focus_score: float
    per_head_focus: dict[str, float] = field(default_factory=dict)
    instruction_token_count: int = 0
    tool_token_count: int = 0
    context_length: int = 0
    span_utilities: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fisher_focus_score": round(self.fisher_focus_score, 6),
            "unweighted_focus_score": round(self.unweighted_focus_score, 6),
            "instruction_token_count": self.instruction_token_count,
            "tool_token_count": self.tool_token_count,
            "context_length": self.context_length,
            "span_utilities": {k: round(v, 6) for k, v in self.span_utilities.items()},
        }


@dataclass(frozen=True, slots=True)
class EProcessVerdict:
    """Sequential anytime-valid risk decision at turn step t."""

    step: int
    fused_risk_score: float
    martingale_value: float
    threshold: float
    alpha: float
    warning_triggered: bool
    alarm_triggered: bool
    shift_detected: bool = False
    dominant_mode: CognitiveFailureMode = CognitiveFailureMode.CONTEXT_ROT

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "fused_risk_score": round(self.fused_risk_score, 6),
            "martingale_value": round(self.martingale_value, 6),
            "threshold": round(self.threshold, 6),
            "alpha": self.alpha,
            "warning_triggered": self.warning_triggered,
            "alarm_triggered": self.alarm_triggered,
            "shift_detected": self.shift_detected,
            "dominant_mode": self.dominant_mode.value,
        }


@dataclass(frozen=True, slots=True)
class InterventionAction:
    """Record of a closed-loop recovery or MCP interlock action."""

    tier: InterventionTier
    reason: str
    executed: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier.value,
            "reason": self.reason,
            "executed": self.executed,
            "metadata": self.metadata,
        }


@dataclass(frozen=True, slots=True)
class BoundaryTelemetry:
    """Complete white-box + systems snapshot emitted at an agent decision boundary."""

    request_id: str
    step: int
    timestamp_ms: float
    probe: ProbePrediction
    attention: AttentionFocusSignal
    verdict: EProcessVerdict
    intervention: InterventionAction
    telemetry_latency_ms: float = 0.0
    trace_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "step": self.step,
            "timestamp_ms": round(self.timestamp_ms, 3),
            "telemetry_latency_ms": round(self.telemetry_latency_ms, 4),
            "trace_id": self.trace_id,
            "probe": self.probe.to_dict(),
            "attention": self.attention.to_dict(),
            "verdict": self.verdict.to_dict(),
            "intervention": self.intervention.to_dict(),
        }
