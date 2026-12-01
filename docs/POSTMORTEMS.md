# Engineering Postmortems & Known Failure Modes (`POSTMORTEMS.md`)

Documenting real failure modes and edge cases honestly is a core design principle of VigilRT.

---

## 1. Where Spherical Activation Steering (`SLERP`) Fails
- **Missing Evidence Failure:** When an earlier retrieval or tool call omitted the required fact entirely, rotating activations toward a "grounded-instruction" direction cannot synthesize absent evidence—it can reduce hallucinated tool calls, but task accuracy remains bounded by missing context.
- **Severe Out-of-Distribution Tool Schemas:** Static contrastive vectors $\mu_T^{(l)}$ extracted from `AgentDojo` and `BFCL` degrade when applied to radically different JSON schemas unless re-calibrated on domain trajectories.

## 2. Conformal Guarantee Assumptions (Exchangeability & Shift)
- Finite-sample guarantees $\Pr_{\mathcal{H}_N}[\exists t \le T: \hat{M}_t \ge \hat{c}(\alpha)] \le \alpha$ hold under approximate **exchangeability** between $\mathcal{D}_{\text{cal}}$ and deployment trajectories.
- When deployment traffic shifts (e.g., 32K codebases when calibrated on 8K workspace tasks), empirical FAR can exceed $\alpha$. VigilRT addresses this via a sliding-window two-sample KS shift detector (`EProcessCalibrator.check_distribution_shift`) that raises `shift_detected=True` and recommends tightening $\hat{c}(\alpha)$ via Clopper–Pearson bounds.

## 3. vLLM V1 Paged KV-Cache Edge Cases
- **Chunked Prefill & Prefix Cache Hits:** If an incoming request hits vLLM's automatic prefix cache for the first $P$ tokens, those $P$ tokens are absent from the current `input_ids` chunk while still present in `block_tables`. Relying solely on the current chunk's `input_ids` to build $(I, D)$ masks drops earlier spans. VigilRT resolves this by maintaining a request-level `SpanRegistry` keyed by `request_id` and token prefix hash.
- **FP8 KV Quantization:** When `--kv-cache-dtype fp8` is enabled alongside FP8 weights, the boundary K-cache reader must dequantize block K slices using the layer's `k_scale` before computing $q_N K_{1:N}^\top / \sqrt{d}$. (Current v0.1 defaults to BF16 KV cache on 24 GB GPUs—`4.50 GB` at 32K—leaving `>11 GB` headroom.)

## 4. Prefix-Cache Invalidation During Tier-2 Context Surgery
- Replacing a historical tool payload with a `handle_id` teaser shortens and mutates the prompt prefix. Consequently, **the next turn incurs a one-time prefix-cache miss** from the edited message onward, which is worthwhile only when context rot is actively degrading utility.
