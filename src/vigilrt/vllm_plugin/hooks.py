"""CUDA-graph-safe PyTorch forward hooks for residual extraction and branchless SLERP."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vigilrt.config import VigilRTConfig


@dataclass(slots=True)
class BoundaryBuffer:
    """GPU-resident capture buffer populated at decision boundaries without CPU sync."""

    residuals: dict[int, Any] = field(default_factory=dict)
    boundary_queries: dict[int, Any] = field(default_factory=dict)
    active_tau: Any | None = None
    active_mode_idx: int = 0

    def clear(self) -> None:
        self.residuals.clear()
        self.boundary_queries.clear()


class VigilRTHookManager:
    """Attaches forward hooks to Qwen3 transformer blocks cleanly without modifying vLLM source.

    Design invariants:
    - Never calls `.item()`, `.cpu()`, or `torch.cuda.synchronize()` inside a captured graph.
    - Tier-1 SLERP steering uses branchless GPU tensor interpolation (`torch.where` / `tau_tensor`)
      so `FULL_DECODE_ONLY` CUDA graphs retain static topology across active and inactive turns.
    """

    def __init__(self, config: VigilRTConfig) -> None:
        self.config = config
        self.buffer = BoundaryBuffer()
        self._handles: list[Any] = []
        self._steering_bank: dict[int, Any] = {}  # layer_idx -> [num_modes, hidden_size] unit vectors

    def set_steering_bank(self, bank: dict[int, Any]) -> None:
        """Install precomputed grounded-instruction unit directions per steered layer."""
        self._steering_bank = dict(bank)

    def attach(self, model: Any) -> int:
        """Attach residual extraction and branchless SLERP hooks to a Qwen3-style model."""
        self.detach()
        layers = self._resolve_layers(model)
        if layers is None:
            return 0

        import torch

        device = next(model.parameters()).device
        self.buffer.active_tau = torch.zeros(1, dtype=torch.float32, device=device)

        target_layers = set(self.config.arch.probe_layers) | set(self._steering_bank.keys())
        attached = 0
        for layer_idx in sorted(target_layers):
            if 0 <= layer_idx < len(layers):
                handle = layers[layer_idx].register_forward_hook(self._make_layer_hook(layer_idx))
                self._handles.append(handle)
                attached += 1
        return attached

    def detach(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()

    def set_steering_strength(self, tau: float, mode_idx: int = 0) -> None:
        """Update GPU-resident scalar tau in-place (safe outside graph replay)."""
        if self.buffer.active_tau is not None:
            self.buffer.active_tau.fill_(float(max(0.0, min(1.0, tau))))
        self.buffer.active_mode_idx = mode_idx

    def _make_layer_hook(self, layer_idx: int):
        probe_set = set(self.config.arch.probe_layers)

        def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
            # Qwen3/vLLM blocks may return `hidden_states` or `(hidden_states, residual)`
            if isinstance(output, tuple):
                hidden = output[0]
                rest = output[1:]
            else:
                hidden = output
                rest = None

            # Capture boundary token activation [batch, hidden_size] or [-1, hidden_size]
            if layer_idx in probe_set:
                if hidden.ndim == 3:
                    self.buffer.residuals[layer_idx] = hidden[:, -1, :].detach()
                elif hidden.ndim == 2:
                    self.buffer.residuals[layer_idx] = hidden[-1:, :].detach()

            # Branchless norm-preserving SLERP when steering direction is registered for this layer.
            if layer_idx in self._steering_bank and self.buffer.active_tau is not None:
                from vigilrt.interventions.slerp import slerp_steer_torch

                mu = self._steering_bank[layer_idx][self.buffer.active_mode_idx]
                hidden = slerp_steer_torch(
                    hidden,
                    mu,
                    tau=self.buffer.active_tau,
                    cosine_threshold=self.config.slerp_cosine_trigger,
                )
                if rest is not None:
                    return (hidden, *rest)
                return hidden

            return output

        return _hook

    @staticmethod
    def _resolve_layers(model: Any) -> Any | None:
        for attr_path in (("model", "layers"), ("transformer", "h"), ("layers",)):
            cur = model
            found = True
            for part in attr_path:
                cur = getattr(cur, part, None)
                if cur is None:
                    found = False
                    break
            if found and hasattr(cur, "__len__"):
                return cur
        return None
