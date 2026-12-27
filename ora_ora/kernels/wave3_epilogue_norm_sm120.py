# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX 5090 sm_120a) fused inter-layer elementwise and quantization kernels (lazy GPU import)."""
from __future__ import annotations

from typing import Any

_IMPL: Any = None


def _get_impl() -> Any:
    global _IMPL
    if _IMPL is None:
        from ora_ora.kernels import _wave3_epilogue_norm_sm120_impl as impl

        _IMPL = impl
    return _IMPL


def preallocate_wave3_epilogue_sm120() -> None:
    """Compile and warm up the SM120 epilogue/norm extension before CUDA Graph capture."""
    _get_impl().preallocate_wave3_epilogue_sm120()


def fused_silu_mul_nvfp4_quant_sm120(
    x: Any,
    global_sf: Any,
    *,
    pre_quant_scale: Any = None,
    out_fp4: Any = None,
    out_sf: Any = None,
    use_pdl: bool = True,
    use_cached_load: bool = False,
) -> tuple[Any, Any]:
    """Fused SiLU*Mul (+ optional AWQ scale) + NVFP4 Quant ([M, 2*N] BF16 -> [M, N/2] FP4 + SF)."""
    if not getattr(x, "is_cuda", False):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().fused_silu_mul_nvfp4_quant_sm120(
        x,
        global_sf,
        pre_quant_scale=pre_quant_scale,
        out_fp4=out_fp4,
        out_sf=out_sf,
        use_pdl=use_pdl,
        use_cached_load=use_cached_load,
    )


def fused_silu_mul_dual_fp4_sm120(
    x: Any,
    global_sf: Any,
    *,
    pre_quant_scale: Any = None,
    out_fp4: Any = None,
    out_sf: Any = None,
    use_pdl: bool = True,
    use_cached_load: bool = False,
) -> tuple[Any, Any]:
    """Fused SiLU*Mul + dual-row pair FP4 Quant ([M, 2*N] BF16 -> [2*M, N/2] FP4 + SF)."""
    if not getattr(x, "is_cuda", False):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().fused_silu_mul_dual_fp4_sm120(
        x,
        global_sf,
        pre_quant_scale=pre_quant_scale,
        out_fp4=out_fp4,
        out_sf=out_sf,
        use_pdl=use_pdl,
        use_cached_load=use_cached_load,
    )


def fused_add_rmsnorm_quant_sm120(
    hidden: Any,
    residual: Any,
    weight: Any,
    *,
    mode: str = "nvfp4",
    global_sf: Any = None,
    eps: float = 1e-6,
    add_one_weight: bool = True,
    out_main: Any = None,
    out_scale: Any = None,
    norm_bf16_out: Any = None,
    use_pdl: bool = True,
) -> tuple[Any, Any]:
    """Fused Add (in-place residual) + GemmaRMSNorm/RMSNorm + NVFP4/FP8/FP16 Quant/Prep."""
    if not getattr(hidden, "is_cuda", False):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().fused_add_rmsnorm_quant_sm120(
        hidden,
        residual,
        weight,
        mode=mode,
        global_sf=global_sf,
        eps=eps,
        add_one_weight=add_one_weight,
        out_main=out_main,
        out_scale=out_scale,
        norm_bf16_out=norm_bf16_out,
        use_pdl=use_pdl,
    )
