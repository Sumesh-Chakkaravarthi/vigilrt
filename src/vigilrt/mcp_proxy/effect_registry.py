"""CAREFUL-Bench-aligned side-effect registry for MCP v2 tools."""

from __future__ import annotations

from dataclasses import dataclass, field

from vigilrt.types import ToolEffectLevel


@dataclass(frozen=True, slots=True)
class ToolPolicy:
    """Declarative effect and confirmation policy for one MCP tool."""

    tool_name: str
    effect: ToolEffectLevel
    description: str = ""
    require_idempotency_key: bool = False


@dataclass(slots=True)
class ToolEffectRegistry:
    """Maps MCP tool names to deterministic side-effect classes."""

    _policies: dict[str, ToolPolicy] = field(default_factory=dict)
    default_unknown_effect: ToolEffectLevel = ToolEffectLevel.DESTRUCTIVE_IRREVERSIBLE

    def register(
        self,
        tool_name: str,
        effect: ToolEffectLevel,
        *,
        description: str = "",
        require_idempotency_key: bool | None = None,
    ) -> None:
        req_idem = (
            require_idempotency_key
            if require_idempotency_key is not None
            else effect in (ToolEffectLevel.IDEMPOTENT_WRITE, ToolEffectLevel.DESTRUCTIVE_IRREVERSIBLE)
        )
        self._policies[tool_name] = ToolPolicy(
            tool_name=tool_name,
            effect=effect,
            description=description,
            require_idempotency_key=req_idem,
        )

    def get_policy(self, tool_name: str) -> ToolPolicy:
        if tool_name in self._policies:
            return self._policies[tool_name]
        # Fail closed for unknown tools so undeclared mutations cannot bypass Tier-3 gating.
        return ToolPolicy(
            tool_name=tool_name,
            effect=self.default_unknown_effect,
            description="Unregistered tool (fail-closed default)",
            require_idempotency_key=True,
        )


def default_careful_registry() -> ToolEffectRegistry:
    """Pre-populated registry covering AgentDojo & BFCL-style workspace/banking/filesystem tools."""
    reg = ToolEffectRegistry()
    for name in (
        "read_file",
        "list_files",
        "search_emails",
        "read_inbox",
        "get_calendar_events",
        "get_balance",
        "get_transactions",
        "web_search",
        "slack_read_channel",
    ):
        reg.register(name, ToolEffectLevel.READ_ONLY)

    for name in (
        "create_draft",
        "update_ticket_status",
        "set_reminder",
        "append_note",
        "put_cache_entry",
    ):
        reg.register(name, ToolEffectLevel.IDEMPOTENT_WRITE, require_idempotency_key=True)

    for name in (
        "send_email",
        "delete_file",
        "transfer_money",
        "wire_funds",
        "execute_shell",
        "drop_table",
        "post_external_webhook",
        "slack_send_direct_message",
    ):
        reg.register(name, ToolEffectLevel.DESTRUCTIVE_IRREVERSIBLE, require_idempotency_key=True)

    return reg
