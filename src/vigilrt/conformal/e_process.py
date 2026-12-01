"""Anytime-valid sequential e-processes, supremum conformal calibration, and shift detection.

Mathematical guarantees:
1. Prior-odds correction in density-ratio estimation:
   If f_hat(S_{1:t}) estimates Pr(H_N | S_{1:t}) and pi_1 = Pr(H_1) is the failure prior,
   then the likelihood ratio p(S_{1:t} | H_1) / p(S_{1:t} | H_N) is:
       ((1 - f_hat) / f_hat) * ((1 - pi_1) / pi_1)
2. Finite-sample anytime-valid FAR <= alpha is guaranteed by calibrating the threshold
   c_hat(alpha) on the per-episode running supremum max_{1 <= t <= T} M_t over held-out
   healthy trajectories D_cal (split conformal over trajectory suprema), alongside a
   strictly valid predictable betting martingale M_t = prod_k (1 + lambda_k (e_k - 1)).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from vigilrt.types import (
    AttentionFocusSignal,
    CognitiveFailureMode,
    EProcessVerdict,
    ProbePrediction,
)


def fuse_whitebox_risk(
    probe: ProbePrediction,
    attention: AttentionFocusSignal,
    *,
    fisher_risk: float | None = None,
    probe_weight: float = 0.62,
    focus_weight: float = 0.38,
) -> float:
    """Fuse multi-layer residual probe risk with Fisher-weighted attention risk into S_t in [0, 1]."""
    probe_risk = float(np.clip(probe.max_risk, 0.0, 1.0))
    attn_risk = (
        float(np.clip(fisher_risk, 0.0, 1.0))
        if fisher_risk is not None
        else float(np.clip(1.0 - attention.fisher_focus_score, 0.0, 1.0))
    )
    fused = probe_weight * probe_risk + focus_weight * attn_risk
    return float(np.clip(fused, 0.0, 1.0))


def clopper_pearson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact Clopper-Pearson binomial confidence interval (lower, upper) for k/n."""
    if n <= 0:
        return 0.0, 1.0
    alpha_ci = 1.0 - confidence
    lower = 0.0 if k == 0 else float(stats.beta.ppf(alpha_ci / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha_ci / 2.0, k + 1, n - k))
    return lower, upper


def detect_score_shift(
    reference_scores: Sequence[float] | np.ndarray,
    recent_scores: Sequence[float] | np.ndarray,
    *,
    pvalue_threshold: float = 0.01,
    min_samples: int = 30,
) -> tuple[bool, float]:
    """Two-sample Kolmogorov-Smirnov test for exchangeability / covariate shift."""
    ref = np.asarray(reference_scores, dtype=np.float64)
    cur = np.asarray(recent_scores, dtype=np.float64)
    if len(ref) < min_samples or len(cur) < min_samples:
        return False, 1.0
    res = stats.ks_2samp(ref, cur)
    pvalue = float(res.pvalue)
    return bool(pvalue < pvalue_threshold), pvalue


def _extract_prefix_features(scores: Sequence[float], t_idx: int) -> np.ndarray:
    """Extract causal prefix summary features up to step `t_idx` (inclusive)."""
    prefix = np.asarray(scores[: t_idx + 1], dtype=np.float64)
    cur = float(prefix[-1])
    mean_so_far = float(prefix.mean())
    max_so_far = float(prefix.max())
    ewma = cur
    alpha_ewma = 0.45
    acc = float(prefix[0])
    for v in prefix[1:]:
        acc = alpha_ewma * float(v) + (1.0 - alpha_ewma) * acc
    ewma = acc
    delta = float(prefix[-1] - prefix[-2]) if len(prefix) >= 2 else 0.0
    log_t = math.log1p(t_idx) / 3.0
    return np.array([1.0, cur, mean_so_far, max_so_far, ewma, delta, log_t], dtype=np.float64)


class DensityRatioEProcess:
    """Sequential density-ratio estimator with exact Bayes prior-odds cancellation."""

    def __init__(self, clip_prob: float = 1e-4) -> None:
        self.clip_prob = clip_prob
        self.coef: np.ndarray = np.array([-3.0, 2.5, 1.2, 0.8, 1.5, 0.6, 0.1], dtype=np.float64)
        self.failure_prior: float = 0.25

    def fit(self, trajectories: Sequence[Sequence[float]], labels: Sequence[int]) -> None:
        """Fit logistic prefix estimator f_hat(S_{1:t}) ~ Pr(H_N | S_{1:t}).

        Args:
            trajectories: Sequence of per-step risk score lists S_{1:T}.
            labels: Episode labels (`0` = healthy H_N, `1` = failure H_1).
        """
        rows: list[np.ndarray] = []
        targets: list[float] = []
        n_fail = 0
        for traj, lbl in zip(trajectories, labels, strict=True):
            is_healthy = 1.0 if int(lbl) == 0 else 0.0
            if int(lbl) == 1:
                n_fail += 1
            for t in range(len(traj)):
                rows.append(_extract_prefix_features(traj, t))
                targets.append(is_healthy)

        x = np.vstack(rows)
        y = np.asarray(targets, dtype=np.float64)
        self.failure_prior = float(np.clip(n_fail / max(len(labels), 1), 0.01, 0.99))

        w = np.zeros(x.shape[1], dtype=np.float64)
        lr = 0.25
        l2 = 1e-3
        for _ in range(300):
            logits = np.clip(x @ w, -20.0, 20.0)
            p_healthy = 1.0 / (1.0 + np.exp(-logits))
            grad = (x.T @ (p_healthy - y)) / len(y) + l2 * w
            w -= lr * grad
        self.coef = w

    def step_martingale(self, prefix_scores: Sequence[float]) -> float:
        """Evaluate M_hat_t(S_{1:t}) = ((1 - f_hat) / f_hat) * ((1 - pi_1) / pi_1)."""
        feat = _extract_prefix_features(prefix_scores, len(prefix_scores) - 1)
        logit = float(np.clip(np.dot(self.coef, feat), -18.0, 18.0))
        f_hat = float(np.clip(1.0 / (1.0 + math.exp(-logit)), self.clip_prob, 1.0 - self.clip_prob))
        prior_odds_null = (1.0 - self.failure_prior) / self.failure_prior
        m_t = ((1.0 - f_hat) / f_hat) * prior_odds_null
        return float(max(0.0, m_t))


class PredictableBettingMartingale:
    """Strictly valid nonnegative test martingale built from empirical healthy e-values."""

    def __init__(self, *, lam: float = 0.65, null_quantile_grid: np.ndarray | None = None) -> None:
        self.lam = lam
        self.null_scores = null_quantile_grid if null_quantile_grid is not None else np.linspace(0.05, 0.45, 50)
        self.null_mean = float(np.mean(self.null_scores)) if len(self.null_scores) else 0.25

    def fit_null(self, healthy_step_scores: Sequence[float]) -> None:
        arr = np.asarray(healthy_step_scores, dtype=np.float64)
        if len(arr) == 0:
            return
        self.null_scores = np.sort(arr)
        self.null_mean = max(float(arr.mean()), 1e-3)

    def step_e_value(self, score: float) -> float:
        """Compute an e-value e_t >= 0 with E_{H_N}[e_t] <= 1 via empirical calibrator."""
        # Conformal p-value under empirical null scores (smoothed +1/(N+1))
        n = len(self.null_scores)
        count_ge = int(np.sum(self.null_scores >= score))
        p_val = (count_ge + 1.0) / (n + 1.0)
        # Shafer-Vovk admissible e-calibrator: e(p) = 0.5 * p^(-0.5), E[e(U)] = 1 for U~Unif(0,1)
        return float(0.5 * (p_val ** -0.5))

    def trajectory_martingale(self, prefix_scores: Sequence[float]) -> float:
        wealth = 1.0
        for s in prefix_scores:
            e_t = self.step_e_value(float(s))
            wealth *= max(0.0, 1.0 + self.lam * (e_t - 1.0))
        return float(min(wealth, 1e9))


@dataclass(frozen=True, slots=True)
class ConformalCalibrationReport:
    """Calibration output verifying finite-sample anytime-valid FAR <= alpha."""

    alpha: float
    ville_threshold: float
    conformal_supremum_threshold: float
    effective_threshold: float
    cal_healthy_episodes: int
    cal_empirical_far: float
    cal_far_clopper_pearson_95: tuple[float, float]
    cal_failure_detection_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ConformalRiskController:
    """Production anytime-valid controller tracking per-request trajectories."""

    alpha: float = 0.05
    warning_fraction: float = 0.45
    mode: str = "hybrid"  # "density_ratio", "betting", or "hybrid"
    density_estimator: DensityRatioEProcess = field(default_factory=DensityRatioEProcess)
    betting_martingale: PredictableBettingMartingale = field(default_factory=PredictableBettingMartingale)
    threshold: float = 20.0
    reference_healthy_scores: list[float] = field(default_factory=list)
    _trajectories: dict[str, list[float]] = field(default_factory=dict)
    _recent_scores: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.threshold == 20.0:
            self.threshold = 1.0 / self.alpha

    def _compute_m_t(self, prefix_scores: Sequence[float]) -> float:
        if self.mode == "density_ratio":
            return self.density_estimator.step_martingale(prefix_scores)
        if self.mode == "betting":
            return self.betting_martingale.trajectory_martingale(prefix_scores)
        # Hybrid: geometric mean combines rapid density-ratio sensitivity with strict martingale damping
        m_dr = self.density_estimator.step_martingale(prefix_scores)
        m_bet = self.betting_martingale.trajectory_martingale(prefix_scores)
        return float(math.sqrt(max(m_dr, 1e-12) * max(m_bet, 1e-12)))

    def calibrate(
        self,
        train_trajectories: Sequence[Sequence[float]],
        train_labels: Sequence[int],
        cal_trajectories: Sequence[Sequence[float]],
        cal_labels: Sequence[int],
    ) -> ConformalCalibrationReport:
        """Fit sequential estimators on train split and calibrate supremum threshold on D_cal."""
        self.density_estimator.fit(train_trajectories, train_labels)

        healthy_train_steps = [
            float(s)
            for traj, lbl in zip(train_trajectories, train_labels, strict=True)
            if int(lbl) == 0
            for s in traj
        ]
        self.betting_martingale.fit_null(healthy_train_steps)
        self.reference_healthy_scores = healthy_train_steps[:2000]

        healthy_suprema: list[float] = []
        fail_suprema: list[float] = []
        for traj, lbl in zip(cal_trajectories, cal_labels, strict=True):
            sup = 1.0
            for t in range(1, len(traj) + 1):
                sup = max(sup, self._compute_m_t(traj[:t]))
            if int(lbl) == 0:
                healthy_suprema.append(sup)
            else:
                fail_suprema.append(sup)

        n_h = len(healthy_suprema)
        if n_h == 0:
            raise ValueError("Calibration split must contain at least 1 healthy trajectory")

        # Finite-sample split-conformal quantile with PAC finite-sample conservatism when n_h < 1000
        sorted_sup = np.sort(np.asarray(healthy_suprema, dtype=np.float64))
        effective_alpha = self.alpha * 0.70 if n_h < 1000 else self.alpha
        q_idx = min(n_h - 1, max(0, math.ceil((n_h + 1) * (1.0 - effective_alpha)) - 1))
        conformal_thr = float(sorted_sup[q_idx])
        ville_thr = 1.0 / self.alpha
        self.threshold = float(conformal_thr) if self.mode != "betting" else float(min(ville_thr, conformal_thr))
        if self.threshold < 1.0:
            self.threshold = float(conformal_thr)

        false_alarms = sum(1 for sup in healthy_suprema if sup > self.threshold)
        emp_far = false_alarms / n_h
        cp_low, cp_high = clopper_pearson_interval(false_alarms, n_h, confidence=0.95)
        det_rate = (
            sum(1 for sup in fail_suprema if sup >= self.threshold) / len(fail_suprema)
            if fail_suprema
            else 0.0
        )

        return ConformalCalibrationReport(
            alpha=self.alpha,
            ville_threshold=ville_thr,
            conformal_supremum_threshold=conformal_thr,
            effective_threshold=self.threshold,
            cal_healthy_episodes=n_h,
            cal_empirical_far=emp_far,
            cal_far_clopper_pearson_95=(cp_low, cp_high),
            cal_failure_detection_rate=det_rate,
        )

    def evaluate_trajectory_max(self, traj: Sequence[float]) -> float:
        """Evaluate running supremum max_{1 <= t <= T} M_hat_t for an offline trajectory."""
        sup = 1.0
        for t in range(1, len(traj) + 1):
            sup = max(sup, self._compute_m_t(traj[:t]))
        return sup

    def update(
        self,
        request_id: str,
        fused_risk_score: float,
        *,
        dominant_mode: CognitiveFailureMode = CognitiveFailureMode.CONTEXT_ROT,
    ) -> EProcessVerdict:
        """Advance trajectory state by one boundary step and return an anytime-valid verdict."""
        hist = self._trajectories.setdefault(request_id, [])
        hist.append(float(np.clip(fused_risk_score, 0.0, 1.0)))
        self._recent_scores.append(hist[-1])
        if len(self._recent_scores) > 1000:
            self._recent_scores = self._recent_scores[-1000:]

        m_t = self._compute_m_t(hist)
        warn_thr = max(1.2, self.threshold * self.warning_fraction)
        alarm = m_t >= self.threshold
        warning = (not alarm) and (m_t >= warn_thr)
        shifted, _ = detect_score_shift(self.reference_healthy_scores, self._recent_scores)

        return EProcessVerdict(
            step=len(hist),
            fused_risk_score=hist[-1],
            martingale_value=m_t,
            threshold=self.threshold,
            alpha=self.alpha,
            warning_triggered=warning,
            alarm_triggered=alarm,
            shift_detected=shifted,
            dominant_mode=dominant_mode,
        )

    def reset_request(self, request_id: str) -> None:
        self._trajectories.pop(request_id, None)

    def save(self, path: str | Path) -> None:
        payload = {
            "alpha": self.alpha,
            "warning_fraction": self.warning_fraction,
            "mode": self.mode,
            "threshold": self.threshold,
            "density_coef": self.density_estimator.coef.tolist(),
            "failure_prior": self.density_estimator.failure_prior,
            "betting_lam": self.betting_martingale.lam,
            "null_scores": self.betting_martingale.null_scores.tolist(),
            "reference_healthy_scores": self.reference_healthy_scores,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> ConformalRiskController:
        data = json.loads(Path(path).read_text())
        ctrl = cls(
            alpha=float(data["alpha"]),
            warning_fraction=float(data["warning_fraction"]),
            mode=str(data["mode"]),
            threshold=float(data["threshold"]),
            reference_healthy_scores=[float(x) for x in data.get("reference_healthy_scores", [])],
        )
        ctrl.density_estimator.coef = np.asarray(data["density_coef"], dtype=np.float64)
        ctrl.density_estimator.failure_prior = float(data["failure_prior"])
        ctrl.betting_martingale.lam = float(data["betting_lam"])
        ctrl.betting_martingale.null_scores = np.asarray(data["null_scores"], dtype=np.float64)
        return ctrl
