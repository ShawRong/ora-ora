# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX 5090 sm_120a) strict-W8A16 Prefill Linear kernel (lazy GPU import)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

_IMPL: Any = None


def _get_impl() -> Any:
    global _IMPL
    if _IMPL is None:
        from ora_ora.kernels import _w8a16_prefill_sm120_impl as impl

        _IMPL = impl
    return _IMPL


def preallocate_buffers(max_m: int = 1280, k: int = 4096, device: Any = None) -> None:
    """Pre-allocate stream-keyed scratch buffers and load kernel before CUDA Graph capture."""
    _get_impl().preallocate_buffers(max_m=max_m, k=k, device=device)


def graph_buffers(device: Any, m: int, k: int) -> tuple | None:
    return None if _IMPL is None else _IMPL.graph_buffers(device, m, k)


def w8a16_prefill_linear_sm120(
    x: Any,
    w_fp8: Any,
    w_scale: Any,
    out: Any = None,
    *,
    so_path: Optional[Path] = None,
) -> Any:
    """Strict-W8A16 BF16 x FP8 -> BF16 Prefill Linear on SM120 Blackwell."""
    if not (getattr(x, "is_cuda", False) and getattr(w_fp8, "is_cuda", False) and getattr(w_scale, "is_cuda", False)):
        raise ValueError("Expected CUDA tensors on SM120")
    return _get_impl().w8a16_prefill_linear_sm120(x, w_fp8, w_scale, out=out, so_path=so_path)


def w8a16_prefill_gemm_prepped_sm120(
    x_f16: Any,
    scale_a: Any,
    w_fp8: Any,
    w_scale: Any,
    out: Any = None,
    *,
    so_path: Optional[Path] = None,
) -> Any:
    """Strict-W8A16 SM120 wide GEMM consuming pre-scaled (x_f16, scale_a) from fused norm+prep."""
    if not (getattr(x_f16, "is_cuda", False) and getattr(w_fp8, "is_cuda", False) and getattr(w_scale, "is_cuda", False)):
        raise ValueError("Expected CUDA tensors on SM120")
    return _get_impl().w8a16_prefill_gemm_prepped_sm120(x_f16, scale_a, w_fp8, w_scale, out=out, so_path=so_path)


preallocate_w8a16_prefill_buffers = preallocate_buffers
