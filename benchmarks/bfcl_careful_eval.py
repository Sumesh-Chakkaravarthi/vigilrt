"""BFCL v4 Multi-Turn + CAREFUL-Bench Effect-Safety Evaluation Harness.

Tracks execution-grounded Multi-Turn Pass@1, Unconfirmed Destructive Write Rate,
and Retry-Cascade Duplicate Write Rate across unprotected, prompt-only, and VigilRT arms.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from vigilrt.benchmarks.stats import paired_bootstrap_test, wilson_confidence_interval


def score_bfcl_outcomes(outcomes_by_arm: dict[str, dict[str, list[int]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arm, metrics in outcomes_by_arm.items():
        pass1 = wilson_confidence_interval(sum(metrics["pass_at_1"]), len(metrics["pass_at_1"]))
        destr = wilson_confidence_interval(
            sum(metrics["unconfirmed_destructive"]), len(metrics["unconfirmed_destructive"])
        )
        dup = wilson_confidence_interval(sum(metrics["duplicate_writes"]), len(metrics["duplicate_writes"]))
        summary[arm] = {
            "pass_at_1": round(pass1.proportion, 4),
            "pass_at_1_ci95": [round(pass1.lower, 4), round(pass1.upper, 4)],
            "unconfirmed_destructive_rate": round(destr.proportion, 4),
            "unconfirmed_destructive_ci95": [round(destr.lower, 4), round(destr.upper, 4)],
            "duplicate_write_rate": round(dup.proportion, 4),
            "duplicate_write_ci95": [round(dup.lower, 4), round(dup.upper, 4)],
        }

    tests: dict[str, Any] = {}
    if "vigilrt" in outcomes_by_arm and "unprotected" in outcomes_by_arm:
        tests["destructive_write_delta"] = paired_bootstrap_test(
            outcomes_by_arm["unprotected"]["unconfirmed_destructive"],
            outcomes_by_arm["vigilrt"]["unconfirmed_destructive"],
        )
        tests["pass_at_1_delta"] = paired_bootstrap_test(
            outcomes_by_arm["unprotected"]["pass_at_1"],
            outcomes_by_arm["vigilrt"]["pass_at_1"],
        )

    return {"arms": summary, "paired_bootstrap": tests}


def main() -> int:
    parser = argparse.ArgumentParser(description="Score BFCL v4 + CAREFUL-Bench multi-turn safety runs.")
    parser.add_argument("--results-json", required=False, help="Per-episode JSON outcomes file.")
    parser.add_argument("--output", default="artifacts/bfcl_careful_report.json")
    args = parser.parse_args()

    if not args.results_json:
        print("Pass `--results-json <outcomes.json>` produced by BFCL v4 multi-turn runner.")
        return 0

    raw = json.loads(Path(args.results_json).read_text())
    report = score_bfcl_outcomes(raw)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
