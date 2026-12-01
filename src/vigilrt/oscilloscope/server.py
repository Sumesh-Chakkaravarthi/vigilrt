"""FastAPI + WebSocket Neural Oscilloscope server for live GPU telemetry & replay."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from vigilrt.oscilloscope.replay_server import load_replay_scenarios

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_oscilloscope_app(replay_dir: str | Path | None = None) -> Any:
    """Create FastAPI app with WebSocket telemetry stream and replay endpoints."""
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="VigilRT Neural Oscilloscope", version="0.1.0")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    scenarios = load_replay_scenarios(replay_dir)
    clients: set[WebSocket] = set()
    live_events: list[dict[str, Any]] = []

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/scenarios")
    async def list_scenarios() -> dict[str, Any]:
        return {
            "scenarios": [
                {
                    "id": sid,
                    "title": data["title"],
                    "description": data["description"],
                    "steps": len(data["steps"]),
                }
                for sid, data in scenarios.items()
            ]
        }

    @app.get("/api/scenarios/{scenario_id}")
    async def get_scenario(scenario_id: str) -> dict[str, Any]:
        return scenarios.get(scenario_id, {"error": "not_found"})

    @app.post("/api/events/telemetry")
    async def ingest_telemetry(payload: dict[str, Any]) -> dict[str, Any]:
        live_events.append(payload)
        if len(live_events) > 500:
            del live_events[:-500]
        dead: list[WebSocket] = []
        msg = json.dumps({"type": "telemetry", "payload": payload})
        for ws in clients:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)
        return {"status": "ok"}

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        clients.add(websocket)
        try:
            for ev in live_events[-25:]:
                await websocket.send_text(json.dumps({"type": "telemetry", "payload": ev}))
            while True:
                await asyncio.sleep(10.0)
        except WebSocketDisconnect:
            clients.discard(websocket)

    return app
