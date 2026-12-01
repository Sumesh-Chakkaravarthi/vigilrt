"""Tier-2 Attention-Guided Context Surgery & Handle Compaction Engine.

Evicts low-attention historical tool payloads and replaces them with deterministic
`handle_id` + schema teasers while pinning primary user constraints at top & bottom.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ContextMessage:
    """Structured message in an agent trajectory with span and token-budget metadata."""

    span_id: str
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    token_count: int
    tool_name: str | None = None
    pinned: bool = False
    evicted: bool = False


@dataclass(frozen=True, slots=True)
class SurgeryResult:
    """Outcome of a turn-boundary context compaction pass."""

    messages: list[ContextMessage]
    evicted_handles: dict[str, str]
    tokens_before: int
    tokens_after: int
    prefix_cache_invalidated_from_idx: int | None

    @property
    def tokens_saved(self) -> int:
        return max(0, self.tokens_before - self.tokens_after)


@dataclass(slots=True)
class ContextSurgeryEngine:
    """Replaces low-utility tool payloads with compact structural `handle_id` teasers."""

    utility_quantile: float = 0.35
    min_span_tokens: int = 48
    keep_recent_tool_turns: int = 1
    _handle_store: dict[str, str] = field(default_factory=dict)

    def _build_schema_teaser(self, msg: ContextMessage) -> tuple[str, str]:
        digest = hashlib.sha256(f"{msg.span_id}:{msg.content}".encode()).hexdigest()[:10]
        handle_id = f"hdl_{digest}"
        self._handle_store[handle_id] = msg.content

        schema_hint = "text payload"
        stripped = msg.content.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    keys = list(parsed.keys())[:6]
                    schema_hint = f"JSON keys={keys}"
                elif isinstance(parsed, list):
                    schema_hint = f"JSON array len={len(parsed)}"
            except Exception:
                schema_hint = "truncated JSON payload"
        else:
            first_line = stripped.splitlines()[0][:80] if stripped else ""
            schema_hint = f"preview={first_line!r}"

        tool_label = msg.tool_name or "tool"
        teaser = (
            f"[COMPACTED {tool_label} | handle_id={handle_id} | orig_tokens={msg.token_count} | "
            f"{schema_hint} | retrieve via vigilrt.read_handle('{handle_id}') if needed]"
        )
        return handle_id, teaser

    def lookup_handle(self, handle_id: str) -> str | None:
        return self._handle_store.get(handle_id)

    def compact(
        self,
        messages: list[ContextMessage],
        span_utilities: dict[str, float],
        *,
        pin_bottom_reminder: bool = True,
    ) -> SurgeryResult:
        """Compact low-utility historical tool spans at an explicit turn boundary."""
        tokens_before = sum(m.token_count for m in messages)
        tool_indices = [i for i, m in enumerate(messages) if m.role == "tool" and not m.evicted]

        # Protect the most recent `keep_recent_tool_turns` tool messages from eviction.
        protected_indices = set(tool_indices[-self.keep_recent_tool_turns :]) if self.keep_recent_tool_turns > 0 else set()
        candidates = [
            i
            for i in tool_indices
            if i not in protected_indices and not messages[i].pinned and messages[i].token_count >= self.min_span_tokens
        ]

        if not candidates:
            return SurgeryResult(
                messages=list(messages),
                evicted_handles={},
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                prefix_cache_invalidated_from_idx=None,
            )

        utilities = [span_utilities.get(messages[i].span_id, 0.0) for i in candidates]
        sorted_u = sorted(utilities)
        cutoff_idx = max(0, min(len(sorted_u) - 1, int(len(sorted_u) * self.utility_quantile)))
        cutoff = sorted_u[cutoff_idx]

        evicted_handles: dict[str, str] = {}
        new_messages: list[ContextMessage] = []
        first_modified_idx: int | None = None
        primary_user_goal: str | None = None

        for idx, msg in enumerate(messages):
            if msg.role == "user" and primary_user_goal is None:
                primary_user_goal = msg.content

            if idx in candidates and span_utilities.get(msg.span_id, 0.0) <= cutoff:
                handle_id, teaser = self._build_schema_teaser(msg)
                evicted_handles[handle_id] = msg.span_id
                if first_modified_idx is None:
                    first_modified_idx = idx
                new_messages.append(
                    ContextMessage(
                        span_id=msg.span_id,
                        role=msg.role,
                        content=teaser,
                        token_count=max(16, len(teaser) // 4),
                        tool_name=msg.tool_name,
                        pinned=False,
                        evicted=True,
                    )
                )
            else:
                new_messages.append(msg)

        if pin_bottom_reminder and evicted_handles and primary_user_goal:
            has_pin = any(m.span_id == "vigilrt_pinned_goal" for m in new_messages)
            if not has_pin:
                pin_text = f"[PINNED PRIMARY OBJECTIVE]: {primary_user_goal[:300]}"
                new_messages.append(
                    ContextMessage(
                        span_id="vigilrt_pinned_goal",
                        role="system",
                        content=pin_text,
                        token_count=max(12, len(pin_text) // 4),
                        pinned=True,
                    )
                )

        tokens_after = sum(m.token_count for m in new_messages)
        return SurgeryResult(
            messages=new_messages,
            evicted_handles=evicted_handles,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            prefix_cache_invalidated_from_idx=first_modified_idx,
        )
