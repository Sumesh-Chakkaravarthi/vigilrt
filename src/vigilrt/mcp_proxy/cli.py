"""CLI entry point for the VigilRT MCP v2 Proxy (`vigilrt-proxy`)."""

from __future__ import annotations

import argparse
import json
from typing import Any

from vigilrt.mcp_proxy.proxy import MCPProxyMiddleware
from vigilrt.types import CognitiveFailureMode, EProcessVerdict


def create_proxy_app(vllm_url: str, oscilloscope_url: str) -> Any:
    """Build a FastAPI HTTP proxy bridging MCP JSON-RPC calls with `/v1/vigilrt/telemetry`."""
    import httpx
    from fastapi import FastAPI, Request

    app = FastAPI(title="VigilRT MCP v2 Proxy", version="0.1.0")
    middleware = MCPProxyMiddleware()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "vllm_url": vllm_url, "oscilloscope_url": oscilloscope_url}

    @app.post("/mcp")
    async def mcp_endpoint(request: Request) -> dict[str, Any]:
        payload = await request.json()
        req_id = request.headers.get("x-vigilrt-request-id", "default")
        human_confirmed = request.headers.get("x-vigilrt-human-confirmed", "0") == "1"

        verdict: EProcessVerdict | None = None
        async with httpx.AsyncClient(timeout=2.0) as client:
            try:
                resp = await client.get(f"{vllm_url}/v1/vigilrt/telemetry", params={"request_id": req_id})
                if resp.status_code == 200:
                    latest = (resp.json() or {}).get("latest")
                    if latest and "verdict" in latest:
                        v = latest["verdict"]
                        verdict = EProcessVerdict(
                            step=int(v["step"]),
                            fused_risk_score=float(v["fused_risk_score"]),
                            martingale_value=float(v["martingale_value"]),
                            threshold=float(v["threshold"]),
                            alpha=float(v["alpha"]),
                            warning_triggered=bool(v["warning_triggered"]),
                            alarm_triggered=bool(v["alarm_triggered"]),
                            shift_detected=bool(v.get("shift_detected", False)),
                            dominant_mode=CognitiveFailureMode(v.get("dominant_mode", "context_rot")),
                        )
            except Exception:
                verdict = None

        async def _echo_upstream(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            return {"executed_tool": tool_name, "arguments": arguments}

        result = await middleware.handle_jsonrpc(
            payload,
            request_id=req_id,
            verdict=verdict,
            upstream=_echo_upstream,
            human_confirmed=human_confirmed,
        )

        # Forward latest OTel span to oscilloscope if present.
        if middleware.tracer.spans:
            last_span = middleware.tracer.spans[-1]
            async with httpx.AsyncClient(timeout=1.0) as client:
                try:
                    await client.post(
                        f"{oscilloscope_url}/api/events/span",
                        content=json.dumps(last_span.__dict__),
                        headers={"content-type": "application/json"},
                    )
                except Exception:
                    pass

        return result

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the VigilRT MCP v2 Proxy server.")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--telemetry-url", default="http://127.0.0.1:8765")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)

    import uvicorn

    app = create_proxy_app(args.vllm_url, args.telemetry_url)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
