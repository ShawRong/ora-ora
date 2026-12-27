# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX 5090 sm_120a) strict-lossless 24-layer Gated DeltaNet kernels (lazy GPU import)."""
from __future__ import annotations

from typing import Any

_IMPL: Any = None


def _get_impl() -> Any:
    global _IMPL
    if _IMPL is None:
        from ora_ora.kernels import _gdn_sm120_impl as impl

        _IMPL = impl
    return _IMPL


def preallocate_gdn_sm120(device: Any = None, *, prefill_m: int = 928, max_decode_batch: int = 1) -> None:
    """Compile extension and pre-allocate stream-keyed scratch before CUDA Graph capture."""
    _get_impl().preallocate_gdn_sm120(device=device, prefill_m=prefill_m, max_decode_batch=max_decode_batch)


def gdn_decode_sm120(
    qkvz: Any,
    ba: Any,
    conv_state: Any,
    conv_w: Any,
    A_log: Any,
    dt_bias: Any,
    ssm_state: Any,
    norm_w: Any,
    cache_indices: Any,
    *,
    conv_bias: Any = None,
    out: Any = None,
    disable_state_update: bool = False,
    ring_k: Any = None,
    ring_v: Any = None,
    ring_g: Any = None,
    ring_beta: Any = None,
    use_pdl: bool = True,
) -> Any:
    """Strict-lossless single-kernel SM120 GDN decode & speculative verify (M=1..8)."""
    if not getattr(qkvz, "is_cuda", False):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().gdn_decode_sm120(
        qkvz, ba, conv_state, conv_w, A_log, dt_bias, ssm_state, norm_w, cache_indices,
        conv_bias=conv_bias, out=out, disable_state_update=disable_state_update,
        ring_k=ring_k, ring_v=ring_v, ring_g=ring_g, ring_beta=ring_beta, use_pdl=use_pdl,
    )


def gdn_prefill_sm120(
    qkvz: Any,
    ba: Any,
    conv_state: Any,
    conv_w: Any,
    A_log: Any,
    dt_bias: Any,
    ssm_state: Any,
    norm_w: Any,
    cache_indices: Any,
    has_initial_state: Any,
    *,
    conv_bias: Any = None,
    out: Any = None,
    disable_state_update: bool = False,
    scratch: Any = None,
) -> Any:
    """Strict-lossless 4-kernel SM120 GDN prefill (M >= 1, e.g. M = 917)."""
    if not getattr(qkvz, "is_cuda", False):
        raise ValueError("Expected a CUDA tensor on SM120")
    return _get_impl().gdn_prefill_sm120(
        qkvz, ba, conv_state, conv_w, A_log, dt_bias, ssm_state, norm_w, cache_indices,
        has_initial_state, conv_bias=conv_bias, out=out, disable_state_update=disable_state_update,
        scratch=scratch,
    )
