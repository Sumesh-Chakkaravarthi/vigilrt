"""Zero-fork vLLM plugin integration, O(N) K-cache reader, and compatibility tools."""

from vigilrt.vllm_plugin.boundary_attention import (
    BoundaryAttentionReader,
    compute_boundary_focus_numpy,
)
from vigilrt.vllm_plugin.endpoints import TelemetryStateStore, register_endpoint_plugin
from vigilrt.vllm_plugin.plugin import register_general_plugin
from vigilrt.vllm_plugin.span_tracker import ChatSpan, SpanRegistry, SpanRole, parse_qwen3_spans

__all__ = [
    "BoundaryAttentionReader",
    "ChatSpan",
    "SpanRegistry",
    "SpanRole",
    "TelemetryStateStore",
    "compute_boundary_focus_numpy",
    "parse_qwen3_spans",
    "register_endpoint_plugin",
    "register_general_plugin",
]
