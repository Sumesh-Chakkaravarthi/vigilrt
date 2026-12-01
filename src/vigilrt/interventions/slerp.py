"""Tier-1 Conditional Norm-Preserving Spherical Steering (SLERP).

Preserves exact residual-stream L2 norm ||h'|| == ||h|| to avoid the norm explosion
of additive Contrastive Activation Addition (CAA), and implements branchless GPU
masking (`torch.where`) so FULL_DECODE_ONLY CUDA graphs stay intact.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def extract_grounded_direction(
    clean_activations: np.ndarray,
    rotted_activations: np.ndarray,
    *,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute unit contrastive direction mu_T pointing from rotted to grounded states."""
    clean_mean = np.asarray(clean_activations, dtype=np.float64).mean(axis=0)
    rot_mean = np.asarray(rotted_activations, dtype=np.float64).mean(axis=0)
    diff = clean_mean - rot_mean
    norm = float(np.linalg.norm(diff))
    if norm < eps:
        raise ValueError("Contrastive clean vs. rotted activation difference has near-zero norm")
    return (diff / norm).astype(np.float32)


def slerp_steer_numpy(
    hidden: np.ndarray,
    mu_unit: np.ndarray,
    *,
    tau: float = 0.28,
    cosine_threshold: float = 0.15,
    eps: float = 1e-7,
) -> np.ndarray:
    """Apply conditional norm-preserving SLERP on a residual vector or batch `[..., D]`.

    Only steers activations whose cosine alignment with `mu_unit` drops below
    `1.0 - cosine_threshold` (CAST-style conditional gating) and preserves ||h'|| == ||h||.
    """
    h = np.asarray(hidden, dtype=np.float64)
    mu = np.asarray(mu_unit, dtype=np.float64)
    mu = mu / max(float(np.linalg.norm(mu)), eps)

    tau_clamped = float(np.clip(tau, 0.0, 1.0))
    if tau_clamped <= 0.0:
        return hidden.copy()

    norm_h = np.linalg.norm(h, axis=-1, keepdims=True)
    safe_norm = np.maximum(norm_h, eps)
    h_hat = h / safe_norm

    dot = np.clip(np.sum(h_hat * mu, axis=-1, keepdims=True), -1.0 + 1e-6, 1.0 - 1e-6)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)

    # Fallback to normalized linear interpolation when sin(theta) is tiny (collinear vectors).
    near_collinear = sin_theta < 1e-4
    slerp_unit = np.where(
        near_collinear,
        (1.0 - tau_clamped) * h_hat + tau_clamped * mu,
        (np.sin((1.0 - tau_clamped) * theta) / np.maximum(sin_theta, 1e-6)) * h_hat
        + (np.sin(tau_clamped * theta) / np.maximum(sin_theta, 1e-6)) * mu,
    )
    slerp_unit = slerp_unit / np.maximum(np.linalg.norm(slerp_unit, axis=-1, keepdims=True), eps)
    steered = norm_h * slerp_unit

    # CAST gate: steer when cosine similarity with grounded direction is degraded.
    should_steer = dot < (1.0 - cosine_threshold)
    out = np.where(should_steer, steered, h)
    return out.astype(hidden.dtype, copy=False)


def slerp_steer_torch(
    hidden: Any,
    mu_unit: Any,
    *,
    tau: Any,
    cosine_threshold: float = 0.15,
    eps: float = 1e-6,
) -> Any:
    """Branchless CUDA-graph-safe PyTorch SLERP operator preserving ||h'|| == ||h||."""
    import torch

    orig_dtype = hidden.dtype
    h = hidden.float()
    mu = mu_unit.float().to(device=h.device)
    mu = mu / torch.clamp(mu.norm(dim=-1, keepdim=True), min=eps)

    norm_h = h.norm(dim=-1, keepdim=True)
    h_hat = h / torch.clamp(norm_h, min=eps)

    dot = torch.clamp((h_hat * mu).sum(dim=-1, keepdim=True), min=-1.0 + 1e-5, max=1.0 - 1e-5)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)

    tau_t = torch.clamp(tau.float().to(device=h.device), min=0.0, max=1.0)
    safe_sin = torch.clamp(sin_theta, min=1e-4)
    w_h = torch.sin((1.0 - tau_t) * theta) / safe_sin
    w_mu = torch.sin(tau_t * theta) / safe_sin
    slerp_unit = w_h * h_hat + w_mu * mu
    lerp_unit = (1.0 - tau_t) * h_hat + tau_t * mu
    unit_dir = torch.where(sin_theta < 1e-4, lerp_unit, slerp_unit)
    unit_dir = unit_dir / torch.clamp(unit_dir.norm(dim=-1, keepdim=True), min=eps)

    steered = norm_h * unit_dir
    active_mask = (tau_t > 0.0) & (dot < (1.0 - cosine_threshold))
    out = torch.where(active_mask, steered, h)
    return out.to(dtype=orig_dtype)
