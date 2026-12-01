"""Configuration models and verified Qwen/Qwen3-8B hardware sizing math."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ModelArchitectureSpec:
    """Architecture constants used for probe sizing and VRAM accounting."""

    model_id: str = "Qwen/Qwen3-8B"
    num_hidden_layers: int = 36
    hidden_size: int = 4096
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    parameter_count_billions: float = 8.19
    probe_layers: tuple[int, ...] = (18, 24, 30)
    focus_layers: tuple[int, ...] = (14, 18, 22, 26)

    @property
    def gqa_group_size(self) -> int:
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        return self.num_attention_heads // self.num_key_value_heads

    def kv_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        """Exact K+V cache footprint per token in bytes (default BF16 = 2 bytes)."""
        return 2 * self.num_hidden_layers * self.num_key_value_heads * self.head_dim * dtype_bytes

    def naive_attention_bytes(self, seq_len: int, dtype_bytes: int = 2) -> int:
        """Full O(N^2) attention matrix bytes across focus layers."""
        return len(self.focus_layers) * self.num_attention_heads * seq_len * seq_len * dtype_bytes

    def boundary_attention_bytes(self, seq_len: int, dtype_bytes: int = 2) -> int:
        """O(N) boundary-query score bytes across focus layers."""
        return len(self.focus_layers) * self.num_attention_heads * seq_len * dtype_bytes


@dataclass(slots=True)
class VigilRTConfig:
    """Runtime configuration for VigilRT control plane."""

    enabled: bool = field(
        default_factory=lambda: os.environ.get("VIGILRT_ENABLED", "1").strip() not in {"0", "false", "False"}
    )
    arch: ModelArchitectureSpec = field(default_factory=ModelArchitectureSpec)
    alpha: float = field(default_factory=lambda: float(os.environ.get("VIGILRT_ALPHA", "0.05")))
    warning_fraction: float = 0.45
    probe_bottleneck_dim: int = 128
    slerp_tau: float = 0.28
    slerp_cosine_trigger: float = 0.15
    surgery_utility_quantile: float = 0.35
    surgery_min_span_tokens: int = 48
    max_telemetry_history: int = 512
    telemetry_sink_url: str = field(
        default_factory=lambda: os.environ.get("VIGILRT_TELEMETRY_URL", "http://127.0.0.1:8765")
    )
    vllm_base_url: str = field(
        default_factory=lambda: os.environ.get("VIGILRT_VLLM_URL", "http://127.0.0.1:8000")
    )
    cudagraph_mode: str = "FULL_DECODE_ONLY"
    enforce_fp8_on_24gb: bool = True

    def validate(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {self.alpha}")
        if not (0.0 <= self.slerp_tau <= 1.0):
            raise ValueError(f"slerp_tau must lie in [0, 1], got {self.slerp_tau}")
        if not (0.0 < self.warning_fraction <= 1.0):
            raise ValueError(f"warning_fraction must lie in (0, 1], got {self.warning_fraction}")
        for layer in self.arch.probe_layers + self.arch.focus_layers:
            if not (0 <= layer < self.arch.num_hidden_layers):
                raise ValueError(f"Layer index {layer} out of range for {self.arch.num_hidden_layers} layers")
