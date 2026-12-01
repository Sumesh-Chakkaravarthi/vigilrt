"""Chat-template token span tracker for distinguishing Instruction (I) vs Tool Output (D) spans.

Supports Qwen3 `<|im_start|>` / `<|im_end|>` chat boundaries and caches per-request
span maps so chunked prefill and automatic prefix-cache hits retain accurate I/D masks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np


class SpanRole(StrEnum):
    SYSTEM = "system"
    USER_INSTRUCTION = "user"
    ASSISTANT = "assistant"
    TOOL_OUTPUT = "tool"


@dataclass(frozen=True, slots=True)
class ChatSpan:
    """Contiguous token range [start, end) annotated with role and handle metadata."""

    span_id: str
    role: SpanRole
    start: int
    end: int
    tool_name: str | None = None

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)


def parse_qwen3_spans(
    token_ids: Sequence[int],
    *,
    im_start_id: int = 151644,
    im_end_id: int = 151645,
    role_token_map: dict[int, SpanRole] | None = None,
) -> list[ChatSpan]:
    """Parse Qwen3 ChatML token boundaries into labeled `ChatSpan` segments.

    Args:
        token_ids: Sequence of integer token IDs for the prompt.
        im_start_id: Token ID for `<|im_start|>` (default Qwen3: 151644).
        im_end_id: Token ID for `<|im_end|>` (default Qwen3: 151645).
        role_token_map: Mapping from the role token ID immediately following `<|im_start|>`
            to `SpanRole`. Defaults cover standard Qwen3 token IDs if provided, and falls
            back to alternating `USER_INSTRUCTION` / `TOOL_OUTPUT` heuristics when unknown.
    """
    default_roles = role_token_map or {
        8948: SpanRole.SYSTEM,
        872: SpanRole.USER_INSTRUCTION,
        77091: SpanRole.ASSISTANT,
        14880: SpanRole.TOOL_OUTPUT,
    }

    spans: list[ChatSpan] = []
    n = len(token_ids)
    i = 0
    span_idx = 0

    while i < n:
        if token_ids[i] == im_start_id:
            role_tok = token_ids[i + 1] if i + 1 < n else -1
            role = default_roles.get(role_tok, SpanRole.TOOL_OUTPUT if span_idx > 1 else SpanRole.USER_INSTRUCTION)
            content_start = min(i + 2, n)
            j = content_start
            while j < n and token_ids[j] != im_end_id:
                j += 1
            spans.append(
                ChatSpan(
                    span_id=f"span_{span_idx:03d}_{role.value}",
                    role=role,
                    start=content_start,
                    end=j,
                )
            )
            span_idx += 1
            i = j + 1
        else:
            i += 1

    # Fallback when raw token_ids lack ChatML special delimiters (e.g., synthetic tests).
    if not spans and n > 0:
        split = max(1, n // 4)
        spans.append(ChatSpan(span_id="span_000_user", role=SpanRole.USER_INSTRUCTION, start=0, end=split))
        if split < n:
            spans.append(ChatSpan(span_id="span_001_tool", role=SpanRole.TOOL_OUTPUT, start=split, end=n))

    return spans


def build_span_masks(spans: Sequence[ChatSpan], seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks `(instruction_mask, tool_mask)` of length `seq_len`."""
    inst_mask = np.zeros(seq_len, dtype=bool)
    tool_mask = np.zeros(seq_len, dtype=bool)
    for span in spans:
        lo = max(0, min(span.start, seq_len))
        hi = max(lo, min(span.end, seq_len))
        if lo >= hi:
            continue
        if span.role in (SpanRole.SYSTEM, SpanRole.USER_INSTRUCTION):
            inst_mask[lo:hi] = True
        elif span.role == SpanRole.TOOL_OUTPUT:
            tool_mask[lo:hi] = True
    return inst_mask, tool_mask


@dataclass(slots=True)
class SpanRegistry:
    """Request-keyed span cache preserving (I, D) masks across chunked prefill & prefix hits."""

    _by_request: dict[str, list[ChatSpan]] = field(default_factory=dict)

    def register(self, request_id: str, spans: list[ChatSpan]) -> None:
        self._by_request[request_id] = list(spans)

    def register_from_tokens(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        role_token_map: dict[int, SpanRole] | None = None,
    ) -> list[ChatSpan]:
        spans = parse_qwen3_spans(token_ids, role_token_map=role_token_map)
        self._by_request[request_id] = spans
        return spans

    def get(self, request_id: str) -> list[ChatSpan]:
        return self._by_request.get(request_id, [])

    def release(self, request_id: str) -> None:
        self._by_request.pop(request_id, None)
