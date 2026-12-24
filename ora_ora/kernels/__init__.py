"""Opt-in SM120 inference kernels. Prepare weights and warm up before graph capture."""

from typing import Any


def _require_sm120(x: Any) -> None:
    if not x.is_cuda:
        raise ValueError("Expected a CUDA tensor on SM120")
    import torch

    if torch.cuda.get_device_capability(x.device) != (12, 0):
        raise ValueError("Expected compute capability 12.0")


def _check(t: Any, device: Any, dtype: Any, size: int, alignment: int = 1) -> None:
    if (t.device != device or t.dtype != dtype or t.numel() != size
            or not t.is_contiguous() or t.data_ptr() % alignment):
        raise ValueError(f"Expected {size} contiguous {dtype} elements on {device}, alignment {alignment}")


def __getattr__(name: str) -> Any:
    from importlib import import_module

    if name not in __all__:
        raise AttributeError(name)
    if name in ("HybridFP8VisionSM120", "install_hybrid_fp8_vision"):
        module = "vit_fp8_sm120"
    elif name == "FusedNormQuantNVFP4SM120":
        module = "fused_norm_nvfp4_sm120"
    else:
        module = "fp8_fp16acc_sm120"
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "HybridFP8VisionSM120", "install_hybrid_fp8_vision", "FusedNormQuantNVFP4SM120",
    "DualPassFP8LinearSM120", "SingleGemmThreeTermNVFP4SM120", "try_fp8_linear",
]
