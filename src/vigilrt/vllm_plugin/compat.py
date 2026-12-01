"""Environment & vLLM version compatibility checker (`vigilrt-compat`)."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import asdict, dataclass
from typing import Any

from vigilrt.config import ModelArchitectureSpec


@dataclass(frozen=True, slots=True)
class CompatibilityReport:
    """Structured hardware, vLLM, and Qwen3-8B VRAM feasibility check."""

    python_version: str
    torch_version: str | None
    vllm_version: str | None
    cuda_available: bool
    gpu_name: str | None
    gpu_vram_gb: float | None
    compute_capability: str | None
    cudagraph_mode: str
    fp8_recommended: bool
    kv_bytes_per_token: int
    estimated_32k_total_gb: float
    boundary_attn_16k_mb: float
    naive_attn_16k_gb: float
    compatible_for_serving: bool
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get_version(module_name: str) -> str | None:
    try:
        mod = importlib.import_module(module_name)
        return getattr(mod, "__version__", "unknown")
    except Exception:
        return None


def run_compatibility_check(
    model_id: str = "Qwen/Qwen3-8B",
    target_vram_gb: float | None = None,
) -> CompatibilityReport:
    """Inspect runtime stack and compute exact Qwen3-8B memory sizing."""
    spec = ModelArchitectureSpec(model_id=model_id)
    torch_ver = _get_version("torch")
    vllm_ver = _get_version("vllm")

    cuda_available = False
    gpu_name: str | None = None
    gpu_vram_gb: float | None = target_vram_gb
    cc: str | None = None
    warnings: list[str] = []

    if torch_ver is not None:
        torch = importlib.import_module("torch")
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = str(props.name)
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)
            cc = f"{props.major}.{props.minor}"
            if props.major < 8:
                warnings.append(
                    f"Compute capability {cc} < 8.0 (Ampere). FlashAttention & FP8 require >= 8.0/8.9."
                )
    else:
        warnings.append("PyTorch not installed; running in CPU/replay-only mode.")

    if vllm_ver is None:
        warnings.append("vLLM not installed; plugin entry points remain dormant until GPU install.")

    kv_bpt = spec.kv_bytes_per_token(dtype_bytes=2)
    kv_32k_gb = (kv_bpt * 32768) / (1024**3)
    fp8_recommended = gpu_vram_gb is None or gpu_vram_gb <= 26.0
    weights_gb = spec.parameter_count_billions * (1.0 if fp8_recommended else 2.0)
    estimated_total_gb = round(weights_gb + kv_32k_gb + 0.02, 2)

    boundary_16k_mb = round(spec.boundary_attention_bytes(16384, dtype_bytes=2) / (1024**2), 2)
    naive_16k_gb = round(spec.naive_attention_bytes(16384, dtype_bytes=2) / (1024**3), 2)

    if gpu_vram_gb is not None and estimated_total_gb > gpu_vram_gb:
        warnings.append(
            f"Estimated 32K footprint ({estimated_total_gb} GB) exceeds GPU VRAM ({gpu_vram_gb} GB)."
        )

    compatible = bool(torch_ver and vllm_ver and cuda_available and not any("exceeds" in w for w in warnings))
    return CompatibilityReport(
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        torch_version=torch_ver,
        vllm_version=vllm_ver,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        compute_capability=cc,
        cudagraph_mode="FULL_DECODE_ONLY",
        fp8_recommended=fp8_recommended,
        kv_bytes_per_token=kv_bpt,
        estimated_32k_total_gb=estimated_total_gb,
        boundary_attn_16k_mb=boundary_16k_mb,
        naive_attn_16k_gb=naive_16k_gb,
        compatible_for_serving=compatible,
        warnings=warnings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check VigilRT compatibility with vLLM and GPU VRAM.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Target model identifier.")
    parser.add_argument("--assume-vram-gb", type=float, default=None, help="Override GPU VRAM size for sizing.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    report = run_compatibility_check(model_id=args.model, target_vram_gb=args.assume_vram_gb)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"VigilRT Compatibility Report ({args.model})")
        print(f"  Python / PyTorch / vLLM : {report.python_version} / {report.torch_version} / {report.vllm_version}")
        print(f"  CUDA GPU                : {report.gpu_name} ({report.gpu_vram_gb} GB, cc={report.compute_capability})")
        print(f"  CUDA Graph Mode         : {report.cudagraph_mode}")
        print(f"  KV Footprint / Token    : {report.kv_bytes_per_token / 1024:.1f} KiB")
        print(f"  Est. 32K Total VRAM     : {report.estimated_32k_total_gb:.2f} GB (FP8={report.fp8_recommended})")
        print(f"  16K Attention Memory    : {report.boundary_attn_16k_mb:.2f} MB (vs {report.naive_attn_16k_gb:.2f} GB O(N^2))")
        print(f"  Serving Ready           : {report.compatible_for_serving}")
        for w in report.warnings:
            print(f"  [WARN] {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
