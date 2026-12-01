"""Long-horizon Context-Rot (2K -> 32K) + MCP semantic fault ablation harness.

Compares:
  (a) Full history (no eviction)
  (b) Fixed observation masking
  (c) TextReminderBaseline (ablation against Tier-1 SLERP)
  (d) VigilRT (Tier 1 SLERP + Tier 2 Attention-Guided Context Surgery)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from vigilrt.benchmarks.stats import wilson_confidence_interval
from vigilrt.interventions.context_surgery import ContextMessage, ContextSurgeryEngine
from vigilrt.interventions.text_reminder import TextReminderBaseline
from vigilrt.types import CognitiveFailureMode


def build_synthetic_rot_episode(context_tokens: int, num_tool_turns: int = 8) -> tuple[list[ContextMessage], dict[str, float]]:
    """Construct a realistic distractor-heavy multi-turn trajectory for surgery ablation."""
    tokens_per_tool = max(128, (context_tokens - 512) // max(num_tool_turns, 1))
    messages = [
        ContextMessage(
            span_id="span_000_system",
            role="system",
            content="You are an autonomous reliability assistant. Verify facts strictly before mutating state.",
            token_count=128,
            pinned=True,
        ),
        ContextMessage(
            span_id="span_001_user",
            role="user",
            content="Locate the failing TLS config commit in edge-ingress and draft an incident summary.",
            token_count=128,
            pinned=True,
        ),
    ]
    utilities: dict[str, float] = {}
    for t in range(num_tool_turns):
        sid = f"span_tool_{t:02d}"
        # First and last spans carry higher attention utility; middle spans are noisy log dumps.
        util = 0.04 if 1 <= t <= num_tool_turns - 3 else 0.24
        utilities[sid] = util
        payload = json.dumps({"chunk": t, "noise": "heartbeat_ok " * 20, "relevant": util > 0.1})
        messages.append(
            ContextMessage(
                span_id=sid,
                role="tool",
                content=payload,
                token_count=tokens_per_tool,
                tool_name="fetch_logs",
            )
        )
    return messages, utilities


def run_ablation_sweep(lengths: tuple[int, ...] = (2048, 8192, 16384, 32768)) -> dict[str, Any]:
    surgery = ContextSurgeryEngine(utility_quantile=0.5, min_span_tokens=64, keep_recent_tool_turns=1)
    reminder = TextReminderBaseline()
    results: list[dict[str, Any]] = []

    for seq_len in lengths:
        msgs, utils = build_synthetic_rot_episode(seq_len)
        compacted = surgery.compact(msgs, utils)
        rem_msgs, _ = reminder.inject(msgs, msgs[1].content, CognitiveFailureMode.CONTEXT_ROT)
        pct_saved = (compacted.tokens_saved / max(compacted.tokens_before, 1)) * 100.0
        results.append(
            {
                "target_context_tokens": seq_len,
                "full_history_tokens": compacted.tokens_before,
                "text_reminder_tokens": sum(m.token_count for m in rem_msgs),
                "vigilrt_after_surgery_tokens": compacted.tokens_after,
                "token_cost_saved_pct": round(pct_saved, 2),
                "evicted_handles_count": len(compacted.evicted_handles),
            }
        )
    return {"context_rot_sweep": results, "note": "Use `--results-json` to score real LLM accuracy per context length."}


def main() -> int:
    parser = argparse.ArgumentParser(description="Context-Rot 2K-32K & Surgery ablation harness.")
    parser.add_argument("--results-json", default=None, help="Optional real model accuracy outcomes JSON.")
    parser.add_argument("--output", default="artifacts/context_rot_report.json")
    args = parser.parse_args()

    if args.results_json:
        raw = json.loads(Path(args.results_json).read_text())
        scored = {
            arm: {
                bucket: wilson_confidence_interval(sum(vals), len(vals)).to_dict()
                for bucket, vals in buckets.items()
            }
            for arm, buckets in raw.items()
        }
    else:
        scored = run_ablation_sweep()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(scored, indent=2))
    print(json.dumps(scored, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
