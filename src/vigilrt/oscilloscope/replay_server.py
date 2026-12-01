"""Zero-dependency stdlib HTTP + SSE server for zero-GPU oscilloscope trace replay."""

from __future__ import annotations

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _default_replay_dir() -> Path:
    pkg_root = Path(__file__).resolve().parents[3]
    candidate = pkg_root / "data" / "replays"
    if candidate.exists():
        return candidate
    return Path.cwd() / "data" / "replays"


def load_replay_scenarios(replay_dir: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load recorded multi-turn trace JSON fixtures from `data/replays/`."""
    root = Path(replay_dir) if replay_dir else _default_replay_dir()
    scenarios: dict[str, dict[str, Any]] = {}
    if not root.exists():
        return scenarios
    for path in sorted(root.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            sid = str(data.get("id", path.stem))
            scenarios[sid] = data
        except Exception:
            continue
    return scenarios


def serve_replay_http(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    replay_dir: str | Path | None = None,
) -> None:
    """Serve the Neural Oscilloscope frontend and replay JSON APIs using Python stdlib."""
    scenarios = load_replay_scenarios(replay_dir)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/":
                html = (STATIC_DIR / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                target = (STATIC_DIR / rel).resolve()
                if STATIC_DIR.resolve() not in target.parents or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                data = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/scenarios":
                self._send_json(
                    {
                        "mode": "replay",
                        "scenarios": [
                            {
                                "id": sid,
                                "title": data["title"],
                                "description": data["description"],
                                "steps": len(data.get("steps", [])),
                            }
                            for sid, data in scenarios.items()
                        ],
                    }
                )
                return

            if path.startswith("/api/scenarios/"):
                sid = path[len("/api/scenarios/") :]
                if sid not in scenarios:
                    self._send_json({"error": "Scenario not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json(scenarios[sid])
                return

            if path == "/health":
                self._send_json({"status": "ok", "mode": "replay", "scenarios": len(scenarios)})
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"VigilRT Neural Oscilloscope (replay mode) listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
