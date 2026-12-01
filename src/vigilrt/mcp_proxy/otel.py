"""Unified OpenTelemetry span exporter fusing white-box neural telemetry with MCP calls."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class SpanRecord:
    """Portable span record emitted to OTel SDK (when installed) and oscilloscope UI."""

    trace_id: str
    span_id: str
    name: str
    start_ms: float
    end_ms: float
    status: str
    attributes: dict[str, Any]


@dataclass(slots=True)
class UnifiedTraceRecorder:
    """Records white-box + MCP spans into memory and optional `opentelemetry` tracer."""

    service_name: str = "vigilrt-mcp-proxy"
    spans: list[SpanRecord] = field(default_factory=list)
    _tracer: Any = field(default=None, init=False)

    def __post_init__(self) -> None:
        try:
            from opentelemetry import trace

            self._tracer = trace.get_tracer(self.service_name)
        except ImportError:
            self._tracer = None

    def record_span(
        self,
        name: str,
        *,
        trace_id: str | None = None,
        status: str = "OK",
        duration_ms: float = 0.0,
        attributes: dict[str, Any] | None = None,
    ) -> SpanRecord:
        now_ms = time.time() * 1000.0
        attrs = dict(attributes or {})
        tid = trace_id or uuid.uuid4().hex
        sid = uuid.uuid4().hex[:16]

        if self._tracer is not None:
            with self._tracer.start_as_current_span(name) as span:
                for k, v in attrs.items():
                    if isinstance(v, (str, bool, int, float)):
                        span.set_attribute(k, v)

        rec = SpanRecord(
            trace_id=tid,
            span_id=sid,
            name=name,
            start_ms=now_ms - duration_ms,
            end_ms=now_ms,
            status=status,
            attributes=attrs,
        )
        self.spans.append(rec)
        if len(self.spans) > 1000:
            self.spans = self.spans[-1000:]
        return rec
