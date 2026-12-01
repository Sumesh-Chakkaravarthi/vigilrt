"""Deterministic idempotency ledger preventing retry-cascade duplicate writes."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    key: str
    tool_name: str
    args_hash: str
    created_at: float
    cached_response: dict[str, Any]


@dataclass(slots=True)
class IdempotencyLedger:
    """Tracks executed writes by deterministic `(request_id, tool_name, args_hash)` or caller key."""

    ttl_seconds: float = 3600.0
    _entries: dict[str, LedgerEntry] = field(default_factory=dict)

    @staticmethod
    def derive_key(request_id: str, tool_name: str, arguments: dict[str, Any], explicit_key: str | None = None) -> str:
        if explicit_key:
            return explicit_key
        canonical = json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(f"{request_id}:{canonical}".encode()).hexdigest()[:16]
        return f"idem_{digest}"

    @staticmethod
    def hash_args(arguments: dict[str, Any]) -> str:
        canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, v in self._entries.items() if (now - v.created_at) > self.ttl_seconds]
        for k in expired:
            del self._entries[k]

    def check_duplicate(self, key: str) -> LedgerEntry | None:
        now = time.monotonic()
        self._evict_expired(now)
        return self._entries.get(key)

    def record_execution(
        self,
        key: str,
        tool_name: str,
        arguments: dict[str, Any],
        response: dict[str, Any],
    ) -> LedgerEntry:
        entry = LedgerEntry(
            key=key,
            tool_name=tool_name,
            args_hash=self.hash_args(arguments),
            created_at=time.monotonic(),
            cached_response=response,
        )
        self._entries[key] = entry
        return entry
