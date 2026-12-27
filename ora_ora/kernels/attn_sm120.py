# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX 5090 sm_120a) strict-lossless 8-layer Full-Attention fusion (lazy GPU import)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

_IMPL: Any = None


def _get_impl() -> Any:
    global _IMPL
    if _IMPL is None:
        from ora_ora.kernels import _attn_sm120_impl as impl

        _IMPL = impl
    return _IMPL


def preallocate_attn_sm120(device: Any = None, *, max_m: int = 1024, max_kv: int = 4096) -> None:
    """Compile library and pre-allocate stream-keyed scratch before CUDA Graph capture."""
    _get_impl().preallocate_attn_sm120(device=device, max_m=max_m, max_kv=max_kv)


def fused_qknorm_mrope_kvappend_sm120(
    qkv: Any,
    q_weight: Any,
    k_weight: Any,
    cos_sin_cache: Any,
    positions: Any,
    out_loc: Any,
    k_cache: Any,
    v_cache: Any,
    *,
    eps: float = 1e-6,
    has_gate: bool = True,
    mrope_axis_map: Any = None,
    q_out: Any = None,
    reserved_skip_index: int = -1,
) -> Any:
    """Fused QK GemmaRMSNorm + Interleaved Partial NeoX MRoPE + Direct Paged KV Append."""
    if not getattr(qkv, "is_cuda", False):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().fused_qknorm_mrope_kvappend_sm120(
        qkv, q_weight, k_weight, cos_sin_cache, positions, out_loc, k_cache, v_cache,
        eps=eps, has_gate=has_gate, mrope_axis_map=mrope_axis_map, q_out=q_out,
        reserved_skip_index=reserved_skip_index,
    )


def attn_decode_sm120(
    q: Any,
    qkv: Any,
    k_cache: Any,
    v_cache: Any,
    kv_indices: Any,
    kv_indptr: Any,
    *,
    has_gate: bool = True,
    causal: bool = True,
    scale: float | None = None,
    num_splits: int | None = None,
    kv_len_hint: int | None = None,
    kv_len_dev: torch.Tensor | None = None,
    out: Any = None,
) -> Any:
    """SM120 Split-KV FlashDecoding (M = 1..8) + 1-Warp Merge + Fused Output Gate."""
    if not getattr(q, "is_cuda", False):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().attn_decode_sm120(
        q, qkv, k_cache, v_cache, kv_indices, kv_indptr,
        has_gate=has_gate, causal=causal, scale=scale, num_splits=num_splits,
        kv_len_hint=kv_len_hint, kv_len_dev=kv_len_dev, out=out,
    )


def attn_prefill_sm120(
    q: Any,
    qkv: Any,
    k_cache: Any,
    v_cache: Any,
    kv_indices: Any,
    kv_indptr: Any,
    *,
    has_gate: bool = True,
    causal: bool = True,
    scale: float | None = None,
    max_kv_len: int | None = None,
    kv_len_dev: torch.Tensor | None = None,
    out: Any = None,
) -> Any:
    """SM120 8-Warp BN=64 Reverse-Causal Split-2 Prefill (M > 8) + Fused Output Gate."""
    if not getattr(q, "is_cuda", False):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().attn_prefill_sm120(
        q, qkv, k_cache, v_cache, kv_indices, kv_indptr,
        has_gate=has_gate, causal=causal, scale=scale, max_kv_len=max_kv_len, kv_len_dev=kv_len_dev, out=out,
    )


def attn_sm120_forward(
    qkv: Any,
    q_weight: Any,
    k_weight: Any,
    cos_sin_cache: Any,
    positions: Any,
    out_loc: Any,
    k_cache: Any,
    v_cache: Any,
    kv_indices: Any,
    kv_indptr: Any,
    *,
    eps: float = 1e-6,
    has_gate: bool = True,
    causal: bool = True,
    scale: float | None = None,
    mrope_axis_map: Any = None,
    num_splits: int | None = None,
    max_kv_len: int | None = None,
    kv_len_dev: torch.Tensor | None = None,
    out: Any = None,
    reserved_skip_index: int = -1,
) -> Any:
    """Unified 1-layer SM120 Full-Attention forward (Pre-Attn + Decode/Prefill + Fused Gate)."""
    if not getattr(qkv, "is_cuda", False):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().attn_sm120_forward(
        qkv, q_weight, k_weight, cos_sin_cache, positions, out_loc, k_cache, v_cache, kv_indices, kv_indptr,
        eps=eps, has_gate=has_gate, causal=causal, scale=scale, mrope_axis_map=mrope_axis_map,
        num_splits=num_splits, max_kv_len=max_kv_len, kv_len_dev=kv_len_dev, out=out,
        reserved_skip_index=reserved_skip_index,
    )
