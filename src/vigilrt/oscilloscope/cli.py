"""CLI launcher for the VigilRT Neural Oscilloscope (`vigilrt-oscilloscope`)."""

from __future__ import annotations

import argparse

from vigilrt.oscilloscope.replay_server import serve_replay_http


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch the VigilRT Live Neural Oscilloscope.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--replay", action="store_true", help="Run zero-GPU recorded trace replay mode.")
    parser.add_argument("--replay-dir", default=None, help="Directory of recorded replay JSON traces.")
    args = parser.parse_args(argv)

    if args.replay:
        try:
            import uvicorn

            from vigilrt.oscilloscope.server import create_oscilloscope_app

            app = create_oscilloscope_app(replay_dir=args.replay_dir)
            uvicorn.run(app, host=args.host, port=args.port)
        except ImportError:
            serve_replay_http(host=args.host, port=args.port, replay_dir=args.replay_dir)
        return 0

    import uvicorn

    from vigilrt.oscilloscope.server import create_oscilloscope_app

    app = create_oscilloscope_app(replay_dir=args.replay_dir)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
