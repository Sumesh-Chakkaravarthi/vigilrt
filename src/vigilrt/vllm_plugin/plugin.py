"""Official `vllm.general_plugins` entry point with idempotent registration and kill switch."""

from __future__ import annotations

import logging
import os
from typing import Any

from vigilrt.config import VigilRTConfig
from vigilrt.vllm_plugin.hooks import VigilRTHookManager

logger = logging.getLogger("vigilrt.vllm_plugin")

_REGISTERED = False
_ACTIVE_HOOK_MANAGER: VigilRTHookManager | None = None


def is_plugin_enabled() -> bool:
    return os.environ.get("VIGILRT_ENABLED", "1").strip() not in {"0", "false", "False"}


def get_active_hook_manager() -> VigilRTHookManager | None:
    return _ACTIVE_HOOK_MANAGER


def register_general_plugin() -> bool:
    """Entry point invoked automatically by vLLM in worker/server processes.

    Guarded by:
      1. `VIGILRT_ENABLED=0` environment kill switch for clean A/B benchmarking.
      2. Module-level idempotency flag so repeated imports never double-hook layers.
    """
    global _REGISTERED, _ACTIVE_HOOK_MANAGER

    if not is_plugin_enabled():
        logger.info("VigilRT disabled via VIGILRT_ENABLED=0; running stock vLLM.")
        return False

    if _REGISTERED:
        return True

    config = VigilRTConfig()
    config.validate()
    _ACTIVE_HOOK_MANAGER = VigilRTHookManager(config)

    # Best-effort patch on vLLM model loader/runner when running inside a vLLM process.
    try:
        _install_vllm_runner_wrapper(_ACTIVE_HOOK_MANAGER)
    except ImportError:
        logger.debug("vLLM worker modules not present; general plugin initialized in standby mode.")

    _REGISTERED = True
    logger.info(
        "VigilRT general plugin registered (alpha=%.3f, cudagraph_mode=%s).",
        config.alpha,
        config.cudagraph_mode,
    )
    return True


def _install_vllm_runner_wrapper(hook_manager: VigilRTHookManager) -> None:
    """Wrap vLLM GPUModelRunner.load_model to attach VigilRT hooks after weight initialization."""
    import importlib

    runner_mod: Any = None
    for mod_name in (
        "vllm.v1.worker.gpu_model_runner",
        "vllm.worker.model_runner",
    ):
        try:
            runner_mod = importlib.import_module(mod_name)
            break
        except ImportError:
            continue

    if runner_mod is None or not hasattr(runner_mod, "GPUModelRunner"):
        raise ImportError("No compatible vLLM GPUModelRunner found")

    cls = runner_mod.GPUModelRunner
    if getattr(cls, "_vigilrt_patched", False):
        return

    orig_load_model = cls.load_model

    def wrapped_load_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = orig_load_model(self, *args, **kwargs)
        model = getattr(self, "model", None)
        if model is not None:
            count = hook_manager.attach(model)
            logger.info("VigilRT attached forward hooks to %d transformer layers.", count)
        return result

    cls.load_model = wrapped_load_model
    cls._vigilrt_patched = True
