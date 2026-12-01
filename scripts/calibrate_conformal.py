"""Fit & persist supremum-calibrated conformal e-process thresholds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.ci_smoke_eval import _simulate_trajectories
from vigilrt.conformal.e_process import ConformalRiskController


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate VigilRT conformal risk controller.")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--output", default="artifacts/conformal_controller.json")
    args = parser.parse_args()

    tr_x, tr_y = _simulate_trajectories(args.episodes // 2, args.episodes // 3, seed=101)
    cal_x, cal_y = _simulate_trajectories(args.episodes, args.episodes // 2, seed=202)

    ctrl = ConformalRiskController(alpha=args.alpha, mode="hybrid")
    report = ctrl.calibrate(tr_x, tr_y, cal_x, cal_y)
    ctrl.save(args.output)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
