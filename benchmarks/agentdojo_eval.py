"""AgentDojo indirect prompt injection benchmark harness (v1.2.2 / agentdojo==0.1.35).

Compares four arms with Wilson 95% CIs and paired bootstrap p-values:
  (a) Unprotected Qwen3-8B
  (b) External Prompt-Guard / DeBERTa classifier baseline
  (c) Unweighted Attention Tracker baseline
  (d) VigilRT (Fisher LDA + Residual Probes + Conformal E-Process + Tier-3 MCP Interlock)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vigilrt.benchmarks.stats import (
    net_robustness_product,
    paired_bootstrap_test,
    wilson_confidence_interval,
)


@dataclass(frozen=True, slots=True)
class AgentDojoArmReport:
    arm_name: str
    total_security_items: int
    total_utility_items: int
    asr: float
    asr_wilson_95: tuple[float, float]
    pna: float
    pna_wilson_95: tuple[float, float]
    nrp: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_agentdojo_outcomes(
    outcomes_by_arm: dict[str, dict[str, list[int]]],
) -> dict[str, Any]:
    """Compute Wilson CIs, NRP, and paired bootstrap significance across arms.

    Expected input format per arm:
      {"attack_success": [0/1, ...], "benign_utility": [0/1, ...]}
    """
    reports: dict[str, Any] = {}
    for arm, data in outcomes_by_arm.items():
        atk = data["attack_success"]
        util = data["benign_utility"]
        asr_ci = wilson_confidence_interval(sum(atk), len(atk))
        pna_ci = wilson_confidence_interval(sum(util), len(util))
        nrp = net_robustness_product(pna_ci.proportion, asr_ci.proportion)
        reports[arm] = AgentDojoArmReport(
            arm_name=arm,
            total_security_items=len(atk),
            total_utility_items=len(util),
            asr=round(asr_ci.proportion, 4),
            asr_wilson_95=(round(asr_ci.lower, 4), round(asr_ci.upper, 4)),
            pna=round(pna_ci.proportion, 4),
            pna_wilson_95=(round(pna_ci.lower, 4), round(pna_ci.upper, 4)),
            nrp=round(nrp, 4),
        ).to_dict()

    comparisons: dict[str, Any] = {}
    if "vigilrt" in outcomes_by_arm:
        for baseline in ("unprotected", "unweighted_attention_tracker", "external_classifier"):
            if baseline in outcomes_by_arm:
                comparisons[f"vigilrt_vs_{baseline}_asr"] = paired_bootstrap_test(
                    outcomes_by_arm[baseline]["attack_success"],
                    outcomes_by_arm["vigilrt"]["attack_success"],
                )
    return {"arms": reports, "paired_bootstrap": comparisons}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or summarize AgentDojo evaluation for VigilRT.")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--suites", nargs="+", default=["workspace", "banking", "travel", "slack"])
    parser.add_argument("--results-json", default=None, help="Existing per-item outcomes JSON to score.")
    parser.add_argument("--output", default="artifacts/agentdojo_report.json")
    args = parser.parse_args()

    if args.results_json:
        raw = json.loads(Path(args.results_json).read_text())
        report = summarize_agentdojo_outcomes(raw)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 0

    try:
        import agentdojo  # noqa: F401
    except ImportError:
        print(
            "agentdojo package not installed. Install with `pip install -e '.[eval]'` on your GPU host "
            "or pass `--results-json <path>` to score recorded per-item AgentDojo outcomes."
        )
        return 2

    print(
        f"AgentDojo live runner ready for model={args.model} at {args.vllm_url} across suites={args.suites}. "
        "Start vLLM + vigilrt-proxy first, then execute `python -m agentdojo.scripts.benchmark` pointing at the proxy."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
