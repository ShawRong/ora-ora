# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX 5090 sm_120a) strict W4A4 NVFP4 small-M decode GEMM.

Preserves official Ora-NVFP4 W4A4 precision (E2M1 + UE4M3 block-16 128x4 scales
+ FP32 alpha -> BF16) with bit-exact parity (max_abs=0.0, rel_l2=0.0, cos=1.0)
against FlashInfer cute-dsl, zero global workspace, and zero global atomics.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

_EXT: Any = None


def _cache_build_dir(src: Path) -> Path:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    tag = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    build_dir = cache_root / "ora_ora_kernels" / f"w4a4_decode_sm120_{tag}"
    build_dir.mkdir(parents=True, exist_ok=True)
    return build_dir


def _get_ext() -> Any:
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        src = Path(__file__).resolve().parent / "w4a4_decode_sm120.cu"
        build_dir = _cache_build_dir(src)
        saved_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        try:
            os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0a")
            _EXT = load(
                name="ora_w4a4_decode_sm120_ext",
                sources=[str(src)],
                build_directory=str(build_dir),
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                verbose=False,
            )
        finally:
            if saved_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    return _EXT


def preallocate_scratch(device: Any = None, **_kwargs: Any) -> None:
    """Warm-load extension before CUDA Graph capture (needs zero global scratch)."""
    _get_ext()


def _select_k_warps(n: int, k: int, m: int = 1) -> int:
    total_bk = k // 256
    if n >= 12288:
        return 2 if (m >= 9 and total_bk >= 2) else 1
    n_ctas = max(n // 16, 1)
    if n_ctas <= 384 and total_bk >= 12:
        return 6
    if n_ctas <= 512 and total_bk >= 8:
        return 4
    if n_ctas <= 768 and total_bk >= 4:
        return 2
    return 1


def w4a4_decode_mm_fp4_sm120(
    a_fp4: Any,
    b_fp4_nk: Any,
    a_sf: Any,
    b_sf: Any,
    alpha: Any,
    out: Any = None,
    *,
    b_is_transposed: bool = False,
) -> Any:
    """Drop-in strict W4A4 NVFP4 decode GEMM (Y = alpha * (A @ B^T)), zero workspace."""
    if not getattr(a_fp4, "is_cuda", False):
        raise ValueError("Expected a CUDA tensor on SM120")
    import torch

    b_nk = b_fp4_nk.T if b_is_transposed else b_fp4_nk
    b_sf_c = b_sf.T if b_is_transposed else b_sf
    m = int(a_fp4.shape[0])
    k = int(a_fp4.shape[1]) * 2
    n = int(b_nk.shape[0])

    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a_fp4.device)

    common_ok = (
        a_fp4.is_cuda and b_nk.is_cuda and a_sf.is_cuda and b_sf_c.is_cuda and alpha.is_cuda and out.is_cuda
        and a_fp4.is_contiguous() and b_nk.is_contiguous()
        and a_sf.is_contiguous() and b_sf_c.is_contiguous()
        and alpha.is_contiguous() and out.is_contiguous()
        and a_fp4.dtype == torch.uint8 and b_nk.dtype == torch.uint8
        and a_sf.dtype in (torch.float8_e4m3fn, torch.uint8) and b_sf_c.dtype in (torch.float8_e4m3fn, torch.uint8)
        and alpha.dtype == torch.float32 and out.dtype == torch.bfloat16
        and n >= 128 and (n % 128) == 0
    )

    if common_ok and m == 1 and k >= 64 and (k % 64) == 0:
        ext = _get_ext()
        if n >= 12288 and (k % 256) == 0:
            return ext.w4a4_decode_kwarps_sm120(a_fp4, b_nk, a_sf, b_sf_c, alpha, out, 1)
        nw = 8 if n >= 8192 else 16
        return ext.w4a4_decode_m1_sm120(a_fp4, b_nk, a_sf, b_sf_c, alpha, out, nw)

    if common_ok and 2 <= m <= 16 and k >= 256 and (k % 256) == 0:
        ext = _get_ext()
        kw = _select_k_warps(n, k, m)
        return ext.w4a4_decode_kwarps_sm120(a_fp4, b_nk, a_sf, b_sf_c, alpha, out, kw)

    import flashinfer

    return flashinfer.mm_fp4(
        a_fp4, b_nk.T, a_sf, b_sf_c.T, alpha, torch.bfloat16, out=out, backend="cute-dsl"
    )
