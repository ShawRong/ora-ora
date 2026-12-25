# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX 5090 sm_120a) strict W4A4 NVFP4 prefill GEMM (Two-Phase Tail-Balanced CuTe-DSL).

Preserves exact NVFP4 precision (E2M1 + UE4M3 block-16 128x4 scales + FP32 alpha -> BF16)
with bit-exact parity (max_abs=0.0, rel_l2=0.0, cos=1.0) against FlashInfer CUTLASS.
GPU dependencies (torch, cutlass, flashinfer) are imported lazily on first CUDA call.
"""

from __future__ import annotations

from typing import Any, Sequence

_IMPL: Any = None


def select_tail_mma_n(m: int) -> int:
    """Choose compile-time M-tail MMA count for two-phase tail-balanced scheduling."""
    rem = int(m) % 128
    if rem == 0:
        return 8
    if rem <= 32:
        return 2
    if rem <= 64:
        return 4
    if rem <= 96:
        return 6
    return 8


def _get_impl() -> Any:
    global _IMPL
    if _IMPL is None:
        from ora_ora.kernels import _w4a4_prefill_sm120_impl as impl

        _IMPL = impl
    return _IMPL


def prepare_w4a4_prefill_sm120(
    shapes: Sequence[tuple[int, int, int]] = (
        (928, 24576, 4096),
        (928, 4096, 12288),
        (917, 24576, 4096),
        (917, 4096, 12288),
    ),
    *,
    swizzle_m: int = 12,
    device: Any = None,
) -> int:
    """Eagerly compile CuTe-DSL SM120 kernels and pre-populate alpha cache before graph capture."""
    if isinstance(swizzle_m, bool) or not isinstance(swizzle_m, int) or swizzle_m <= 0:
        raise ValueError(f"swizzle_m must be a positive int, got {swizzle_m!r}")
    return int(_get_impl().prepare_w4a4_prefill_sm120(shapes=shapes, swizzle_m=swizzle_m, device=device))


def w4a4_prefill_sm120(
    a: Any,
    b: Any,
    a_sf: Any,
    b_sf: Any,
    alpha: Any = None,
    out_dtype: Any = None,
    out: Any = None,
    *,
    swizzle_m: int = 12,
    force_custom: bool = False,
) -> Any:
    """Drop-in strict W4A4 SM120 NVFP4 prefill GEMM (D = alpha * (A @ B))."""
    if isinstance(swizzle_m, bool) or not isinstance(swizzle_m, int) or swizzle_m <= 0:
        raise ValueError(f"swizzle_m must be a positive int, got {swizzle_m!r}")
    if not getattr(a, "is_cuda", False):
        raise ValueError("Expected a CUDA tensor on SM120")
    import torch

    dtype = torch.bfloat16 if out_dtype is None else out_dtype
    return _get_impl().w4a4_prefill_sm120(
        a, b, a_sf, b_sf, alpha=alpha, out_dtype=dtype, out=out,
        swizzle_m=swizzle_m, force_custom=force_custom,
    )
