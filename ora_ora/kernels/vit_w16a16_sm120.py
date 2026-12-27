# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX 5090 sm_120a) strict W16A16 27-layer ViT kernel suite (lazy GPU import).

Strictly 16-bit weights and activations (zero FP8/FP4 quantization). GPU dependencies
(torch, sglang) are imported lazily on first CUDA call so CPU environments stay clean.
"""

from __future__ import annotations

from typing import Any

_IMPL: Any = None


def _get_impl() -> Any:
    global _IMPL
    if _IMPL is None:
        from ora_ora.kernels import _vit_w16a16_sm120_impl as impl

        _IMPL = impl
    return _IMPL


def vit_h16816_gemm(
    a: Any,
    b_nk: Any,
    bias: Any = None,
    *,
    epilogue: str = "bias",
    cfg_id: int = 2,
    split_k: int = 1,
    out: Any = None,
) -> Any:
    if not (getattr(a, "is_cuda", False) and getattr(b_nk, "is_cuda", False)):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().vit_h16816_gemm(
        a, b_nk, bias, epilogue=epilogue, cfg_id=cfg_id, split_k=split_k, out=out
    )


def vit_fa_d72_fp16(
    qkv: Any,
    cu_seqlens: Any,
    max_seqlen: int,
    softmax_scale: float,
    *,
    qk_fp16_acc: bool = True,
    out: Any = None,
) -> Any:
    if not (getattr(qkv, "is_cuda", False) and getattr(cu_seqlens, "is_cuda", False)):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().vit_fa_d72_fp16(
        qkv, cu_seqlens, max_seqlen, softmax_scale, qk_fp16_acc=qk_fp16_acc, out=out
    )


def vit_fused_qk_rope_inplace(qkv: Any, cos: Any, sin: Any) -> Any:
    if not (getattr(qkv, "is_cuda", False) and getattr(cos, "is_cuda", False) and getattr(sin, "is_cuda", False)):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().vit_fused_qk_rope_inplace(qkv, cos, sin)


def vit_fused_add_ln_d1152(
    x: Any,
    delta: Any,
    bias: Any,
    w_f32: Any,
    b_f32: Any,
    eps: float = 1e-6,
    *,
    split_k: int = 1,
    update_x_inplace: bool = True,
    out: Any = None,
) -> Any:
    if delta is not None and int(split_k) not in (1, 2, 3):
        raise ValueError(f"split_k must be 1, 2, or 3, got {split_k}")
    if not getattr(x, "is_cuda", False):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().vit_fused_add_ln_d1152(
        x, delta, bias, w_f32, b_f32, eps=eps, split_k=split_k,
        update_x_inplace=update_x_inplace, out=out,
    )


def VitW16A16SM120Engine(model: Any, grid: Any, mode: str = "w16a16_v4", *, qk_fp16_acc: bool = True) -> Any:
    if mode not in ("w16a16_v4", "w16a16_v3", "w16a16_v2", "bf16_v1"):
        raise ValueError(f"Unsupported mode: {mode}")
    return _get_impl().VitW16A16SM120Engine(model, grid, mode=mode, qk_fp16_acc=qk_fp16_acc)


VitSm120Engine = VitW16A16SM120Engine
