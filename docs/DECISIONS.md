# Engineering Decisions Log (`DECISIONS.md`)

Every architectural trade-off in VigilRT is recorded below with concrete hardware, mathematical, and systems reasoning.

---

## ADR-001: Zero-Fork vLLM Plugin Entry Points vs. Custom Engine Fork
- **Context:** Instrumenting Transformer layers historically required maintaining brittle vLLM forks or disabling optimizations via `--enforce-eager`.
- **Decision:** Package VigilRT exclusively through `vllm.general_plugins` and `vllm.endpoint_plugins` with an idempotent registration guard and `VIGILRT_ENABLED=0` env kill switch.
- **Trade-off:** We depend on vLLM's internal worker/model-runner module layout across minor versions; mitigated by shipping `vigilrt-compat` to validate vLLM compatibility, CUDA capabilities, and target `Qwen3-8B` dimensions before launch.

## ADR-002: `FULL_DECODE_ONLY` CUDA Graphs + Branchless GPU Masking
- **Context:** Decision boundaries (final prompt token preceding a reasoning/tool step) occur at the end of prefill, while single-token decode uses CUDA graphs. Conditional Python branches (`if risk > thresh`) inside a decode forward hook break CUDA-graph capture or induce CPU-GPU synchronization stalls.
- **Decision:** Target `FULL_DECODE_ONLY` CUDA graphs; perform boundary telemetry extraction at the end-of-prefill boundary token, and express any decode-time SLERP gating via **branchless GPU tensor ops** (`torch.where` over a GPU-resident `tau` scalar tensor).
- **Trade-off:** Slightly higher kernel arithmetic during masked no-op decode steps (~0.01 ms), completely eliminating graph breaks and host syncs.

## ADR-003: $O(N)$ Paged K-Cache Boundary Attention vs. `output_attentions=True`
- **Context:** Materializing full $O(N^2)$ attention tensors across 4 focus layers at `N = 16,384` tokens (`32` Q heads, FP16) consumes `4 * 32 * 16384^2 * 2 B = 64.00 GB`, causing immediate OOM on 24 GB GPUs.
- **Decision:** Hook post-RoPE query vector $q_N^{(l)}$ at the boundary token and gather only the request's active post-RoPE K blocks via `block_tables`, broadcasting 8 KV heads to 32 Q heads (`gqa_group_size = 4`).
- **Result:** Memory drops `16,000x` (`64.00 GB -> 4.00 MB`), requiring `0.537 GFLOPs` (~`0.133 ms` memory bandwidth read on RTX 4090).

## ADR-004: Diagonal Fisher LDA (`AttnDA`) vs. Unweighted Attention Tracker
- **Context:** Unweighted head averaging fails in multi-turn agent benchmarks (e.g., AgentDojo) because benign-tracking heads and hijack-sensitive heads cancel or dilute each other.
- **Decision:** Weight every `(layer, head)` focus ratio $FS^{l,h}(I, D)$ by diagonal Fisher separation:
  $$w_{l,h} = \frac{\mu_{\text{benign}}^{l,h} - \mu_{\text{malicious}}^{l,h}}{(\sigma_{\text{benign}}^{l,h})^2 + (\sigma_{\text{malicious}}^{l,h})^2 + \epsilon}$$
- **Trade-off:** Requires labeled calibration rollouts per target model family; weights are small JSON/safetensors artifacts (`<10 KB`) easy to recalibrate.

## ADR-005: Prior-Odds Correction & Supremum Calibration in Conformal E-Processes
- **Context:** A naive posterior odds ratio $\frac{1 - \hat{f}_t}{\hat{f}_t} \cdot \frac{\hat{\pi}_1}{1 - \hat{\pi}_1}$ where $\hat{f}_t \approx \Pr(\mathcal{H}_N \mid \mathbf{S}_{1:t})$ and $\hat{\pi}_1 = \Pr(\mathcal{H}_1)$ **squares** the prior odds instead of canceling them. Furthermore, a raw prefix GRU classifier is not guaranteed to be a strict martingale under miscalibration.
- **Decision:**
  1. Fix Bayes prior cancellation: multiply $\frac{1 - \hat{f}_t}{\hat{f}_t}$ by $\frac{1 - \hat{\pi}_1}{\hat{\pi}_1}$ (the null-to-alternative prior ratio).
  2. Support both **Predictable Betting Martingales** ($M_t = \prod_{k=1}^t (1 + \lambda_k(e_k - 1))$ with $\mathbb{E}_{\mathcal{H}_N}[e_k] \le 1$) and **Supremum Conformal Calibration** over $\max_{t \le T} \hat{M}_t$ on $\mathcal{D}_{\text{cal}}$ with Clopper–Pearson finite-sample conservatism.
  3. Continuously monitor covariate shift via Kolmogorov–Smirnov distance on incoming risk scores.

## ADR-006: Norm-Preserving SLERP vs. Additive CAA + Text-Reminder Ablation
- **Context:** Additive Contrastive Activation Addition ($h' = h + \alpha v$) inflates hidden-state norms, destabilizing LayerNorm/RMSNorm dynamics at moderate $\alpha$. However, steering also adds complexity over simple prompt-level reminders.
- **Decision:** Implement exact norm-preserving Spherical Linear Interpolation (`SLERP`) gated by CAST cosine threshold, **and** include `TextReminderBaseline` as a first-class ablation mode so benchmarks verify whether activation steering beats prompt reminders on latency and utility.

## ADR-007: Tier-2 Context Surgery & Prefix-Cache Invalidation Boundary
- **Context:** Evicting low-attention tool outputs via `handle_id` teasers restores SNR under context rot, but mutating earlier prompt tokens invalidates vLLM's automatic prefix cache from the earliest modified span forward.
- **Decision:** Trigger context surgery strictly at explicit turn boundaries when $\hat{M}_t$ breaches the rot threshold (never mid-decode), keeping prefix caching intact across normal turns and amortizing the single re-prefill across subsequent turns.

## ADR-008: Qwen/Qwen3-8B Single-24GB Sizing
- **Hardware Math:**
  - FP8 weights: `~8.19 GB` (vs. `16.38 GB` BF16)
  - KV cache @ 32K BF16 (`2 * 36 * 8 * 128 * 2 B = 144.0 KiB/token`): `4.50 GB` (`2.25 GB` @ 16K)
  - Residual probes (`3 * (4096*128 + 128 + 128*3 + 3)` FP32): `1.57M params = 6.01 MB`
  - Boundary attention buffer @ 16K: `4.00 MB`
  - Spherical steering bank (`4 modes * 4 layers * 4096 * 2 B`): `128.0 KiB`
  - **Total @ 32K FP8:** `~12.70 GB`, leaving `>11 GB` headroom on an RTX 4090 / L4.
