"""O(N) boundary-query attention focus reader over PagedAttention KV caches.

Instead of materializing O(N^2) attention matrices across focus layers (64 GB @ 16K),
extracts only the decision-boundary query vector q_N and scores it against resident
post-RoPE keys K_{1:N} with GQA head expansion (32 Q heads / 8 KV heads = 4:1).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from vigilrt.config import ModelArchitectureSpec
from vigilrt.vllm_plugin.span_tracker import ChatSpan, SpanRole, build_span_masks


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def compute_boundary_focus_numpy(
    query_boundary: np.ndarray,
    keys_seq: np.ndarray,
    spans: Sequence[ChatSpan],
    *,
    num_q_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    eps: float = 1e-8,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute per-head focus ratios FS^{l,h}(I, D) and per-span attention utility (NumPy reference).

    Args:
        query_boundary: Shape `[num_q_heads, head_dim]` post-RoPE query at boundary token N.
        keys_seq: Shape `[seq_len, num_kv_heads, head_dim]` post-RoPE keys K_{1:N}.
        spans: Annotated `ChatSpan` segments covering `[0, seq_len)`.

    Returns:
        Tuple of:
          - `focus_scores`: shape `[num_q_heads]`, per-head FS^{h}(I, D) in [0, 1].
          - `span_utilities`: mapping `span_id -> total mean attention mass across heads`.
    """
    seq_len = keys_seq.shape[0]
    if query_boundary.shape != (num_q_heads, head_dim):
        raise ValueError(f"Expected query shape {(num_q_heads, head_dim)}, got {query_boundary.shape}")
    if keys_seq.shape != (seq_len, num_kv_heads, head_dim):
        raise ValueError(f"Expected keys shape {(seq_len, num_kv_heads, head_dim)}, got {keys_seq.shape}")

    group_size = num_q_heads // num_kv_heads
    # Expand KV heads [N, H_kv, D] -> [N, H_q, D] without copying in GQA-grouped einsum.
    q_grouped = query_boundary.reshape(num_kv_heads, group_size, head_dim).astype(np.float32)
    k_f32 = keys_seq.astype(np.float32)  # [N, H_kv, D]

    # Logits shape: [H_kv, group_size, N] -> [H_q, N]
    logits = np.einsum("kgd,nkd->kgn", q_grouped, k_f32) / math.sqrt(head_dim)
    logits = logits.reshape(num_q_heads, seq_len)
    attn_weights = _softmax_1d(logits)  # [H_q, N]

    inst_mask, tool_mask = build_span_masks(spans, seq_len)
    attn_inst = attn_weights[:, inst_mask].sum(axis=1) if np.any(inst_mask) else np.zeros(num_q_heads)
    attn_tool = attn_weights[:, tool_mask].sum(axis=1) if np.any(tool_mask) else np.zeros(num_q_heads)

    denom = attn_inst + attn_tool + eps
    focus_scores = np.where((attn_inst + attn_tool) > eps, attn_inst / denom, 0.5).astype(np.float32)

    mean_attn = attn_weights.mean(axis=0)  # [N]
    span_utilities: dict[str, float] = {}
    for span in spans:
        lo = max(0, min(span.start, seq_len))
        hi = max(lo, min(span.end, seq_len))
        if hi > lo and span.role == SpanRole.TOOL_OUTPUT:
            span_utilities[span.span_id] = float(mean_attn[lo:hi].sum())

    return focus_scores, span_utilities


class BoundaryAttentionReader:
    """GPU-ready O(N) paged K-cache reader with fallback NumPy path for CPU tests."""

    def __init__(self, arch: ModelArchitectureSpec | None = None) -> None:
        self.arch = arch or ModelArchitectureSpec()

    def gather_paged_keys_torch(
        self,
        k_cache: Any,
        block_table: Any,
        seq_len: int,
        k_scale: float | None = None,
    ) -> Any:
        """Gather logical `[seq_len, num_kv_heads, head_dim]` from vLLM paged K-cache blocks.

        Supports standard vLLM paged cache layouts:
          - `[num_blocks, block_size, num_kv_heads, head_dim]`
          - `[num_blocks, num_kv_heads, head_dim // x, block_size, x]` (FlashAttn / V1 packed)
        """
        import torch

        if k_cache.ndim == 4:
            block_size = k_cache.shape[1]
            num_needed = math.ceil(seq_len / block_size)
            blocks = block_table[:num_needed]
            gathered = k_cache.index_select(0, blocks).reshape(-1, k_cache.shape[2], k_cache.shape[3])
            keys = gathered[:seq_len]
        elif k_cache.ndim == 5:
            # Layout: [num_blocks, num_kv_heads, head_dim // x, block_size, x]
            block_size = k_cache.shape[3]
            num_needed = math.ceil(seq_len / block_size)
            blocks = block_table[:num_needed]
            selected = k_cache.index_select(0, blocks)  # [B_req, H_kv, D//x, B_sz, x]
            b_req, h_kv, d_div_x, b_sz, x = selected.shape
            keys = (
                selected.permute(0, 3, 1, 2, 4)
                .reshape(b_req * b_sz, h_kv, d_div_x * x)[:seq_len]
            )
        else:
            raise ValueError(f"Unsupported k_cache ndim={k_cache.ndim}")

        if k_scale is not None and not torch.is_floating_point(keys):
            keys = keys.float() * float(k_scale)
        return keys

    def compute_focus_torch(
        self,
        query_boundary: Any,
        keys_seq: Any,
        inst_mask: Any,
        tool_mask: Any,
        eps: float = 1e-8,
    ) -> tuple[Any, Any]:
        """Compute O(N) per-head focus ratios and per-token mean attention on GPU without host sync."""
        import torch

        seq_len = keys_seq.shape[0]
        h_q = self.arch.num_attention_heads
        h_kv = self.arch.num_key_value_heads
        d = self.arch.head_dim
        g = self.arch.gqa_group_size

        q_grouped = query_boundary.view(h_kv, g, d).float()
        k_f32 = keys_seq.float()
        logits = torch.einsum("kgd,nkd->kgn", q_grouped, k_f32) / math.sqrt(d)
        attn = torch.softmax(logits.reshape(h_q, seq_len), dim=-1)

        inst_f = inst_mask.to(attn.dtype)
        tool_f = tool_mask.to(attn.dtype)
        attn_inst = (attn * inst_f.unsqueeze(0)).sum(dim=-1)
        attn_tool = (attn * tool_f.unsqueeze(0)).sum(dim=-1)
        total = attn_inst + attn_tool
        focus = torch.where(total > eps, attn_inst / (total + eps), torch.full_like(total, 0.5))
        return focus, attn.mean(dim=0)
