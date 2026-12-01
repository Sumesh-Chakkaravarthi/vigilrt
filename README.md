# VigilRT — White-Box Runtime Control Plane for Autonomous AI Agents

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache%202.0-22c55e)](LICENSE)
[![vLLM Plugin](https://img.shields.io/badge/vLLM-zero--fork%20plugin-38bdf8)](src/vigilrt/vllm_plugin)
[![CI](https://github.com/Sumesh-Chakkaravarthi/vigilrt/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

**VigilRT** is a zero-fork `vllm.general_plugins` + `vllm.endpoint_plugins` runtime control plane and deterministic MCP v2 proxy that detects silent cognitive failures (indirect prompt hijacking, context rot, and tool-loop hallucination) **inside live Transformer activations** before a destructive tool call executes.

![VigilRT Captioned Demo — White-Box vLLM Telemetry, Conformal E-Process, and Tier-3 MCP Interlock](assets/vigilrt_demo.gif)

> **Full 720p H.264 Captioned Demo Video:** [`assets/vigilrt_demo.mp4`](assets/vigilrt_demo.mp4) (`1280×720`, 36s walkthrough — ready to download for LinkedIn / job applications)

---

## Core Technical Architecture

Instead of running slow, rot-prone external LLM judges *after* corrupted tokens leave the engine, VigilRT instruments compiled vLLM (`Qwen/Qwen3-8B`, `FULL_DECODE_ONLY` CUDA graphs) at agent decision boundaries:

1. **Zero-Fork vLLM Plugin & $O(N)$ Paged K-Cache Attention** ([`vigilrt.vllm_plugin`](src/vigilrt/vllm_plugin)):
   - Extracts decision-boundary residual states at layers `18, 24, 30` without host-device synchronization.
   - Scores only the boundary query $q_N$ against resident post-RoPE paged K blocks via `block_tables` and 4:1 GQA head expansion (`32 Q / 8 KV`), reducing 16K attention memory **16,000×** (`64.00 GB → 4.00 MB`).
2. **Multi-Layer Probes & Diagonal Fisher LDA (`AttnDA`)** ([`vigilrt.probes`](src/vigilrt/probes)):
   - Three FP32 bottleneck MLP heads (`4096 → 128 → 3`, `1.57M` params, `6.01 MB`) classify `context_rot`, `prompt_hijack`, and `hallucination_loop`.
   - Diagonal Fisher Linear Discriminant weights every `(layer, head)` focus ratio $FS^{l,h}(I, D)$, fixing unweighted Attention Tracker's multi-turn breakdown.
3. **Anytime-Valid Sequential Conformal E-Processes** ([`vigilrt.conformal`](src/vigilrt/conformal)):
   - Combines prior-corrected density-ratio martingales and predictable betting e-values with finite-sample split-conformal supremum calibration over $\max_{t \le T} \hat{M}_t$ ($\Pr_{\mathcal{H}_N}[\exists t \le T : \hat{M}_t \ge \hat{c}(\alpha)] \le \alpha$) plus two-sample KS shift monitoring.
4. **Closed-Loop Graduated Recovery & Deterministic MCP v2 Proxy** ([`vigilrt.interventions`](src/vigilrt/interventions), [`vigilrt.mcp_proxy`](src/vigilrt/mcp_proxy)):
   - **Tier 1:** Branchless CUDA-graph-safe Spherical Steering (`SLERP`) preserving exact residual L2 norms ($\|h'\| = \|h\|$), benchmarked against a non-invasive `TextReminderBaseline`.
   - **Tier 2:** Attention-guided context surgery replacing low-utility historical tool payloads with `handle_id` schema teasers while pinning primary user constraints.
   - **Tier 3:** Deterministic MCP v2 proxy enforcing CAREFUL-Bench effect labels (`READ_ONLY`, `IDEMPOTENT_WRITE`, `DESTRUCTIVE_IRREVERSIBLE`), idempotency-key deduplication, and OpenTelemetry trace export.

![VigilRT Architecture Overview](assets/vigilrt_architecture_card.png)

---

## Live Neural Oscilloscope (Zero-GPU Instant Replay)

Inspect a full multi-turn indirect prompt hijack, Fisher attention collapse, conformal martingale crossing, and deterministic MCP block locally in under 30 seconds—**no GPU required**:

```bash
git clone https://github.com/Sumesh-Chakkaravarthi/vigilrt.git
cd vigilrt
PYTHONPATH=src python3 -m vigilrt.oscilloscope.cli --replay --port 8765
# Open http://127.0.0.1:8765
```

Or via Docker Compose:

```bash
docker compose up --profile replay
```

To regenerate the captioned demo assets (`assets/vigilrt_demo.gif`, `assets/vigilrt_architecture_card.png`, and optional H.264 `.mp4` via macOS `AVAssetWriter`):

```bash
python3 scripts/generate_demo.py          # GIF + architecture card
python3 scripts/generate_demo.py --with-mp4  # Also encodes H.264 MP4 on macOS
```

---

## Verified CI Gate & Hardware Sizing (`Qwen/Qwen3-8B` on 1× 24 GB GPU)

| Component / Check | Exact Derivation / Scope | Verified Output |
| :--- | :--- | :--- |
| **Model Weights (FP8)** | `~8.19B × 1 B` (`16.38 GB` in BF16) | `8.19 GB` |
| **KV Cache @ 32K (BF16)** | `2 × 36 layers × 8 KV heads × 128 × 2 B` (`144.0 KiB/tok`) | `4.50 GB` (`2.25 GB` @ 16K) |
| **Residual Risk Probes** | `3 × (4096×128 + 128 + 128×3 + 3)` FP32 | `6.01 MB` (`1.57M params`) |
| **$O(N)$ Boundary Attention** | `4 focus layers × 32 Q heads × 16,384 × 2 B` | **`4.00 MB`** (vs. `64.00 GB` $O(N^2)$) |
| **Total 32K FP8 Profile** | `vigilrt-compat --model Qwen/Qwen3-8B --assume-vram-gb 24.0` | **`12.71 GB`** (`>11 GB` headroom) |
| **Unit & Integration Suite** | `python3 -m unittest discover -s tests -v` | **`18/18` passed (`0.21s`)** |
| **Fisher LDA vs. Unweighted** | `ci_smoke_eval.py` (multi-turn distractor heads) | **`1.000` vs. `0.068` AUROC** |
| **Conformal E-Process Gate** | `ci_smoke_eval.py --alpha 0.05 --episodes 200` | **Detection `1.000` (`[0.963, 1.0]`), Cal FAR `0.03`** |
| **SLERP Norm Preservation** | `ci_smoke_eval.py` | **Max $\Delta\|h\|_2 = 9.54 \times 10^{-7}$** |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/DECISIONS.md](docs/DECISIONS.md), and [docs/POSTMORTEMS.md](docs/POSTMORTEMS.md) for full derivations, CUDA-graph trade-offs, and honest failure-mode analyses.

---

## GPU Serving Quickstart (RunPod / L4 / RTX 4090 / A100)

```bash
# 1. Install package with vLLM plugin entry points and MCP proxy
pip install -e ".[gpu,proxy]"

# 2. Verify environment, CUDA capability, and vLLM compatibility
vigilrt-compat --model Qwen/Qwen3-8B

# 3. Serve Qwen3-8B with zero-fork VigilRT plugin & FULL_DECODE_ONLY CUDA graphs
VIGILRT_ENABLED=1 VIGILRT_ALPHA=0.05 vllm serve Qwen/Qwen3-8B \
  --quantization fp8 \
  --max-model-len 32768 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'

# 4. Launch MCP v2 Proxy Interlock & Live Neural Oscilloscope
vigilrt-oscilloscope --port 8765 &
vigilrt-proxy --vllm-url http://127.0.0.1:8000 --telemetry-url http://127.0.0.1:8765 --port 8766
```

---

## Repository Layout

```text
vigilrt/
├── assets/              # Captioned demo GIF & architecture card for README
├── src/vigilrt/
│   ├── vllm_plugin/     # Zero-fork general/endpoint plugins, O(N) K-cache reader, span tracker, compat check
│   ├── probes/          # FP32 bottleneck MLP probes, NVMe safetensors ring-buffer dataset, Fisher LDA
│   ├── conformal/       # Density-ratio & betting e-processes, supremum calibration, Clopper-Pearson & KS shift
│   ├── interventions/   # Branchless SLERP operator, TextReminderBaseline ablation, attention context surgery
│   ├── mcp_proxy/       # MCP v2 JSON-RPC middleware, CAREFUL-Bench effect registry, idempotency ledger, OTel
│   └── oscilloscope/    # FastAPI WebSocket + zero-dep replay server & Neural Oscilloscope UI
├── benchmarks/          # Wilson 95% CIs, paired bootstrap, AgentDojo, BFCL v4, Context-Rot, vLLM bench, CI gate
├── scripts/             # Trajectory generation, probe training, conformal calibration, SLERP extraction, demo builder
├── data/replays/        # Recorded multi-turn traces for zero-GPU oscilloscope demo
├── docs/                # ARCHITECTURE.md, DECISIONS.md, POSTMORTEMS.md
└── tests/               # Unit & integration test suite
```

---

## Reproducible Evaluation Harnesses

Every benchmark reports **Wilson 95% confidence intervals** and **paired bootstrap significance tests** (`vigilrt.benchmarks.stats`):

```bash
# Run unit & integration suite
PYTHONPATH=src:. python3 -m unittest discover -s tests -v

# Run deterministic conformal & probe CI regression gate (CPU, <1s)
PYTHONPATH=src:. python3 benchmarks/ci_smoke_eval.py --alpha 0.05 --episodes 200 --strict

# GPU / vLLM benchmark runners
python3 -m vigilrt.benchmarks.cli --suite agentdojo --output artifacts/agentdojo.json
python3 -m vigilrt.benchmarks.cli --suite bfcl --output artifacts/bfcl.json
python3 -m vigilrt.benchmarks.cli --suite context-rot --output artifacts/context_rot.json
python3 -m vigilrt.benchmarks.cli --suite serving --output artifacts/serving.json
```
