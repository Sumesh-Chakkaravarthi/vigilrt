# VigilRT Architecture

VigilRT is a zero-fork white-box runtime control plane bridging **compiled vLLM inference internals** (`Qwen/Qwen3-8B`) and **MCP v2 tool-execution boundaries**. Instead of post-hoc black-box text auditing, VigilRT observes live neural flight telemetry at decision boundaries, controls episode-level false alarms with anytime-valid sequential e-processes, and executes graduated closed-loop recovery.

## System Topology

```mermaid
flowchart LR
    Client["Autonomous Agent Loop"] -->|"OpenAI Chat Completions"| VLLM["vLLM Engine (Qwen3-8B, FULL_DECODE_ONLY)"]
    subgraph Layer1["Layer 1: Zero-Fork vLLM Plugin"]
        Span["Chat-Template Span Tracker (I vs D)"]
        Hooks["Branchless GPU Residual Hook (L18, L24, L30)"]
        Attn["O(N) Paged K-Cache Boundary Reader"]
    end
    VLLM --> Layer1
    Layer1 -->|"Probes + Fisher Focus"| Layer2["Layer 2: Conformal E-Process (M_t <= c_alpha)"]
    Layer2 -->|"Warning Band"| Tier1["Tier 1: Branchless SLERP / Text Reminder"]
    Layer2 -->|"Context Rot"| Tier2["Tier 2: Attention Context Surgery (handle_id)"]
    Layer2 -->|"Verdict API (/v1/vigilrt/telemetry)"| MCP["Layer 3: Deterministic MCP v2 Proxy"]
    Client -->|"JSON-RPC tools/call"| MCP
    MCP -->|"READ_ONLY / IDEMPOTENT / DESTRUCTIVE"| Tools["Upstream MCP Servers"]
    Layer2 -->|"WebSocket + OTel"| Osc["Layer 4: Live Neural Oscilloscope"]
    MCP -->|"OTel Span + Interlock Events"| Osc
```

## Four-Layer Breakdown

1. **Layer 1 — Zero-Fork vLLM Plugin (`vigilrt.vllm_plugin`)**
   - Registers via official `vllm.general_plugins` and `vllm.endpoint_plugins` entry points with an idempotency guard and `VIGILRT_ENABLED=0` A/B kill switch.
   - Extracts boundary hidden states at layers `18, 24, 30` (on the final prompt token at prefill boundary or trigger token) without host synchronization.
   - Computes $O(N)$ boundary-query attention focus directly against post-RoPE paged K-cache blocks using `block_tables` and GQA head broadcasting (`32 Q heads / 8 KV heads = 4:1`), dropping memory at 16K context from `64.00 GB` ($O(N^2)$) to `4.00 MB` ($O(N)$).
   - Tracks instruction ($I$) vs. untrusted tool-output ($D$) spans across chunked prefill and prefix caching via Qwen3 `<|im_start|>` role boundary tokens.

2. **Layer 2 — Probes, Fisher Focus & Conformal E-Process (`vigilrt.probes`, `vigilrt.conformal`)**
   - Three FP32 bottleneck MLP probes (`4096 -> 128 -> 3`, `1.57M` total params, `6.01 MB`) predict `context_rot`, `prompt_hijack`, and `hallucination_loop`.
   - Diagonal Fisher Linear Discriminant (`AttnDA`) projects per-head focus ratios $FS^{l,h}(I, D)$ into a scalar focus signal $g_{\text{focus}}(\mathbf{f})$.
   - Anytime-valid risk control combines a density-ratio e-process with **supremum conformal calibration** over $\max_{t \le T} \hat{M}_t$ on held-out trajectories $\mathcal{D}_{\text{cal}}$, plus Clopper–Pearson finite-sample conservatism and KS distribution-shift monitoring.

3. **Layer 3 — Graduated Self-Healing & Deterministic MCP Interlocks (`vigilrt.interventions`, `vigilrt.mcp_proxy`)**
   - **Tier 1:** Conditional norm-preserving Spherical Linear Interpolation (`SLERP`) applied via branchless GPU masking (`torch.where`) so `FULL_DECODE_ONLY` CUDA graphs never break, benchmarked head-to-head against a lightweight `TextReminderBaseline`.
   - **Tier 2:** Attention-guided context surgery replacing low-utility historical tool payloads with deterministic `handle_id` + schema teasers while pinning primary user constraints at top & bottom.
   - **Tier 3:** Transparent MCP v2 proxy enforcing CAREFUL-Bench side-effect labels (`READ_ONLY`, `IDEMPOTENT_WRITE`, `DESTRUCTIVE_IRREVERSIBLE`), idempotency-key deduplication, and deterministic blocking/confirmation before destructive mutations.

4. **Layer 4 — Live Neural Oscilloscope & OpenTelemetry (`vigilrt.oscilloscope`)**
   - FastAPI + WebSocket server (plus zero-dependency stdlib replay server for zero-GPU inspection) streaming real-time $\hat{M}_t$ martingales, probe breakdowns, Fisher focus drops, and MCP interlock spans.
