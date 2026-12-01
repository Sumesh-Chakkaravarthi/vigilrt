"""Official `vllm.endpoint_plugins` HTTP telemetry routes and state store."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from vigilrt.types import BoundaryTelemetry


@dataclass(slots=True)
class TelemetryStateStore:
    """Thread-safe ring buffer holding the latest white-box verdicts per request_id."""

    max_per_request: int = 256
    _records: dict[str, deque[dict[str, Any]]] = field(default_factory=dict)
    _global_recent: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=512))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, telemetry: BoundaryTelemetry | dict[str, Any]) -> dict[str, Any]:
        payload = telemetry.to_dict() if isinstance(telemetry, BoundaryTelemetry) else dict(telemetry)
        req_id = str(payload.get("request_id", "default"))
        with self._lock:
            if req_id not in self._records:
                self._records[req_id] = deque(maxlen=self.max_per_request)
            self._records[req_id].append(payload)
            self._global_recent.append(payload)
        return payload

    def latest_for(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            buf = self._records.get(request_id)
            if not buf:
                return self._global_recent[-1] if self._global_recent else None
            return buf[-1]

    def history_for(self, request_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._records.get(request_id, ()))

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._global_recent)
            return items[-limit:]


_GLOBAL_STATE_STORE = TelemetryStateStore()


def get_telemetry_store() -> TelemetryStateStore:
    return _GLOBAL_STATE_STORE


def register_endpoint_plugin(app: Any) -> None:
    """Attach `/v1/vigilrt/*` endpoints to vLLM's FastAPI OpenAI server."""
    from fastapi import APIRouter

    router = APIRouter(prefix="/v1/vigilrt", tags=["vigilrt"])
    store = get_telemetry_store()

    @router.get("/health")
    async def vigilrt_health() -> dict[str, Any]:
        return {"status": "ok", "plugin": "vigilrt", "recent_events": len(store.recent(500))}

    @router.get("/telemetry")
    async def get_telemetry(request_id: str | None = None, limit: int = 50) -> dict[str, Any]:
        if request_id:
            return {
                "request_id": request_id,
                "latest": store.latest_for(request_id),
                "history": store.history_for(request_id),
            }
        recent = store.recent(limit=limit)
        return {"latest": recent[-1] if recent else None, "recent": recent}

    @router.post("/telemetry")
    async def ingest_telemetry(payload: dict[str, Any]) -> dict[str, Any]:
        stored = store.record(payload)
        return {"status": "recorded", "step": stored.get("step"), "request_id": stored.get("request_id")}

    app.include_router(router)
