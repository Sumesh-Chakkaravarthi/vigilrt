#!/usr/bin/env bash
set -euo pipefail

# Bootstrap VigilRT on a RunPod RTX 4090 / L4 (24 GB) or Thunder Compute A100 (80 GB) pod.
python3 -m pip install --upgrade pip
pip install -e ".[gpu,proxy,eval,dev]"

echo "==> Running VigilRT hardware & vLLM compatibility check..."
vigilrt-compat --model Qwen/Qwen3-8B

echo "==> Running unit tests and CPU CI gate..."
pytest -v
python3 benchmarks/ci_smoke_eval.py --alpha 0.05 --episodes 200 --strict

echo "==> Environment ready. Launch vLLM with:"
echo "VIGILRT_ENABLED=1 VIGILRT_ALPHA=0.05 vllm serve Qwen/Qwen3-8B --quantization fp8 --max-model-len 32768 --compilation-config '{\"cudagraph_mode\": \"FULL_DECODE_ONLY\"}'"
