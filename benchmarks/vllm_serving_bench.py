"""vLLM online serving throughput & TTFT A/B benchmark harness.

Compares:
  (a) Stock vLLM (`VIGILRT_ENABLED=0`) with FULL_DECODE_ONLY CUDA graphs
  (b) VigilRT compiled plugin (`VIGILRT_ENABLED=1`) with FULL_DECODE_ONLY CUDA graphs
  (c) Naive eager baseline (`--enforce-eager`)
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def build_vllm_bench_command(
    *,
    model: str,
    host: str,
    port: int,
    num_prompts: int,
    input_len: int,
    output_len: int,
    request_rate: float,
) -> list[str]:
    return [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "openai-chat",
        "--model",
        model,
        "--host",
        host,
        "--port",
        str(port),
        "--dataset-name",
        "random",
        "--random-input-len",
        str(input_len),
        "--random-output-len",
        str(output_len),
        "--num-prompts",
        str(num_prompts),
        "--request-rate",
        str(request_rate),
        "--save-result",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run `vllm bench serve` A/B overhead sweep.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--num-prompts", type=int, default=100)
    parser.add_argument("--input-len", type=int, default=2048)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--request-rate", type=float, default=4.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", default="artifacts/serving_bench_cmd.json")
    args = parser.parse_args()

    cmd = build_vllm_bench_command(
        model=args.model,
        host=args.host,
        port=args.port,
        num_prompts=args.num_prompts,
        input_len=args.input_len,
        output_len=args.output_len,
        request_rate=args.request_rate,
    )
    if args.dry_run:
        payload = {"command": " ".join(cmd)}
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2))
        return 0

    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
