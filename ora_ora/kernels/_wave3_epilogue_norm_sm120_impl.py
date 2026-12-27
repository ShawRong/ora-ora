# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Internal CUDA implementation for SM120 fused inter-layer elementwise and quantization kernels."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
from typing import Any

import torch
from torch.utils.cpp_extension import load

MODE_NVFP4 = 0
MODE_DUAL_FP4 = 1
MODE_W8A8_FP8 = 2
MODE_W8A16_FP16 = 3

_EXT: Any = None


def _tensors_overlap(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None or a.numel() == 0 or b.numel() == 0:
        return False
    a0 = a.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b0 = b.data_ptr()
    b1 = b0 + b.numel() * b.element_size()
    return a0 < b1 and b0 < a1


def _round_up(x: int, mult: int) -> int:
    return ((x + mult - 1) // mult) * mult


def _resolve_cuda_home() -> str | None:
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home and os.path.isfile(os.path.join(cuda_home, "bin", "nvcc")):
        return cuda_home
    nvcc = shutil.which("nvcc")
    if nvcc:
        return str(Path(nvcc).resolve().parent.parent)
    for cand in ("/usr/local/cuda-13.0", "/usr/local/cuda"):
        if os.path.isfile(os.path.join(cand, "bin", "nvcc")):
            return cand
    return None


def get_ext() -> Any:
    """Lazy-compile and cache the SM120a CUDA extension under ~/.cache/ora_ora_kernels/."""
    global _EXT
    if _EXT is not None:
        return _EXT
    cu_src = Path(__file__).resolve().parent / "wave3_epilogue_norm_sm120.cu"
    src_hash = hashlib.sha256(cu_src.read_bytes()).hexdigest()[:12]
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")))
    build_dir = cache_root / "ora_ora_kernels" / f"wave3_epilogue_sm120_{src_hash}"
    build_dir.mkdir(parents=True, exist_ok=True)

    old_ch = os.environ.get("CUDA_HOME")
    old_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    resolved_ch = _resolve_cuda_home()
    if resolved_ch:
        os.environ["CUDA_HOME"] = resolved_ch
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    try:
        _EXT = load(
            name=f"ora_wave3_epilogue_sm120_{src_hash}",
            sources=[str(cu_src)],
            build_directory=str(build_dir),
            extra_cuda_cflags=[
                "-O3",
                "-std=c++20",
                "-gencode=arch=compute_120a,code=sm_120a",
            ],
            verbose=False,
        )
    finally:
        if old_ch is None:
            os.environ.pop("CUDA_HOME", None)
        else:
            os.environ["CUDA_HOME"] = old_ch
        if old_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = old_arch
    return _EXT


def preallocate_wave3_epilogue_sm120() -> None:
    """Compile and load the SM120 epilogue/norm extension before CUDA Graph capture."""
    get_ext()


def _validate_global_sf(global_sf: torch.Tensor, dev: torch.device, is_dual_row: bool) -> torch.Tensor:
    if not global_sf.is_cuda or global_sf.device != dev or global_sf.dtype != torch.float32:
        raise ValueError(f"global_sf must be FP32 on {dev}, got {global_sf.dtype} on {global_sf.device}")
    if global_sf.numel() not in ((1, 2) if is_dual_row else (1,)):
        raise ValueError(f"global_sf numel invalid: {global_sf.numel()}")
    return global_sf.contiguous()


def _silu_mul_fp4_impl(
    x: torch.Tensor,
    global_sf: torch.Tensor,
    *,
    pre_quant_scale: torch.Tensor | None = None,
    is_dual_row: bool,
    out_fp4: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
    use_pdl: bool = True,
    use_cached_load: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2:
        raise ValueError(f"x must be 2D CUDA BF16 [M, 2*N], got {tuple(x.shape)} {x.dtype}")
    m_tok, two_n = int(x.shape[0]), int(x.shape[1])
    if two_n % 128 != 0 or two_n == 0:
        raise ValueError(f"x.shape[1] must be a positive multiple of 128 (N % 64 == 0), got {two_n}")
    n_dim = two_n // 2
    dev = x.device
    x = x.contiguous()
    global_sf = _validate_global_sf(global_sf, dev, is_dual_row)

    if pre_quant_scale is not None:
        if (
            not pre_quant_scale.is_cuda
            or pre_quant_scale.device != dev
            or pre_quant_scale.dtype != torch.bfloat16
            or tuple(pre_quant_scale.shape) != (n_dim,)
        ):
            raise ValueError(
                f"pre_quant_scale must be CUDA BF16 ({n_dim},) on {dev}, "
                f"got {tuple(pre_quant_scale.shape)} {pre_quant_scale.dtype} on {pre_quant_scale.device}"
            )
        pre_quant_scale = pre_quant_scale.contiguous()

    m_out = (2 * m_tok) if is_dual_row else m_tok
    sf_rows = _round_up(m_out, 128) if m_out > 0 else 0
    sf_cols = _round_up(n_dim // 16, 4)

    if out_fp4 is not None:
        if (
            out_fp4.device != dev
            or out_fp4.dtype != torch.uint8
            or not out_fp4.is_contiguous()
            or tuple(out_fp4.shape) != (m_out, n_dim // 2)
        ):
            raise ValueError(f"out_fp4 must be contiguous uint8 ({m_out}, {n_dim // 2}) on {dev}")
    else:
        out_fp4 = torch.empty((m_out, n_dim // 2), device=dev, dtype=torch.uint8)

    if out_sf is not None:
        if (
            out_sf.device != dev
            or out_sf.dtype != torch.uint8
            or not out_sf.is_contiguous()
            or out_sf.numel() != sf_rows * sf_cols
        ):
            raise ValueError(f"out_sf must be contiguous uint8 with {sf_rows * sf_cols} elems on {dev}")
    else:
        sf_shape = (sf_rows * sf_cols,) if is_dual_row else (sf_rows, sf_cols)
        out_sf = torch.empty(sf_shape, device=dev, dtype=torch.uint8)

    if (
        _tensors_overlap(out_fp4, x)
        or _tensors_overlap(out_sf, x)
        or _tensors_overlap(out_fp4, out_sf)
        or _tensors_overlap(out_fp4, pre_quant_scale)
        or _tensors_overlap(out_sf, pre_quant_scale)
    ):
        raise ValueError("out_fp4/out_sf must not alias inputs or each other")
    if m_tok > 0:
        get_ext().silu_mul_fp4_launch(
            x,
            pre_quant_scale,
            global_sf,
            out_fp4,
            out_sf,
            bool(is_dual_row),
            bool(use_pdl),
            bool(use_cached_load),
        )
    return out_fp4, out_sf


def fused_silu_mul_nvfp4_quant_sm120(
    x: torch.Tensor,
    global_sf: torch.Tensor,
    *,
    pre_quant_scale: torch.Tensor | None = None,
    out_fp4: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
    use_pdl: bool = True,
    use_cached_load: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SiLU*Mul (+ optional AWQ pre_quant_scale) + NVFP4 Quant ([M, 2*N] BF16 -> [M, N/2] FP4 + SF)."""
    return _silu_mul_fp4_impl(
        x,
        global_sf,
        pre_quant_scale=pre_quant_scale,
        is_dual_row=False,
        out_fp4=out_fp4,
        out_sf=out_sf,
        use_pdl=use_pdl,
        use_cached_load=use_cached_load,
    )


def fused_silu_mul_dual_fp4_sm120(
    x: torch.Tensor,
    global_sf: torch.Tensor,
    *,
    pre_quant_scale: torch.Tensor | None = None,
    out_fp4: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
    use_pdl: bool = True,
    use_cached_load: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SiLU*Mul + dual-row pair FP4 Quant ([M, 2*N] BF16 -> [2*M, N/2] FP4 + SF)."""
    return _silu_mul_fp4_impl(
        x,
        global_sf,
        pre_quant_scale=pre_quant_scale,
        is_dual_row=True,
        out_fp4=out_fp4,
        out_sf=out_sf,
        use_pdl=use_pdl,
        use_cached_load=use_cached_load,
    )


def fused_add_rmsnorm_quant_sm120(
    hidden: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    *,
    mode: str = "nvfp4",
    global_sf: torch.Tensor | None = None,
    eps: float = 1e-6,
    add_one_weight: bool = True,
    out_main: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    norm_bf16_out: torch.Tensor | None = None,
    use_pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Add (in-place residual) + GemmaRMSNorm/RMSNorm + Quant/Prep."""
    mode_map = {
        "nvfp4": MODE_NVFP4,
        "dual_fp4": MODE_DUAL_FP4,
        "w8a8_fp8": MODE_W8A8_FP8,
        "w8a16_fp16": MODE_W8A16_FP16,
    }
    if mode not in mode_map:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {tuple(mode_map)}")
    m_id = mode_map[mode]

    if not hidden.is_cuda or hidden.dtype != torch.bfloat16 or hidden.ndim != 2:
        raise ValueError(f"hidden must be 2D CUDA BF16 [M, K], got {tuple(hidden.shape)} {hidden.dtype}")
    m_tok, k_dim = int(hidden.shape[0]), int(hidden.shape[1])
    if k_dim % 64 != 0 or k_dim == 0:
        raise ValueError(f"K must be a positive multiple of 64, got {k_dim}")
    dev = hidden.device
    hidden = hidden.contiguous()

    if residual is not None:
        if (
            residual.device != dev
            or residual.dtype != torch.bfloat16
            or not residual.is_contiguous()
            or tuple(residual.shape) != (m_tok, k_dim)
        ):
            raise ValueError(f"residual must be contiguous BF16 ({m_tok}, {k_dim}) on {dev}")
    if (
        weight.device != dev
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or tuple(weight.shape) != (k_dim,)
    ):
        raise ValueError(f"weight must be contiguous BF16 ({k_dim},) on {dev}")
    if norm_bf16_out is not None:
        if (
            norm_bf16_out.device != dev
            or norm_bf16_out.dtype != torch.bfloat16
            or not norm_bf16_out.is_contiguous()
            or tuple(norm_bf16_out.shape) != (m_tok, k_dim)
        ):
            raise ValueError(f"norm_bf16_out must be contiguous BF16 ({m_tok}, {k_dim}) on {dev}")

    if m_id in (MODE_NVFP4, MODE_DUAL_FP4):
        if global_sf is None:
            raise ValueError(f"mode={mode!r} requires global_sf tensor")
        global_sf = _validate_global_sf(global_sf, dev, is_dual_row=(m_id == MODE_DUAL_FP4))
        m_out = (2 * m_tok) if (m_id == MODE_DUAL_FP4) else m_tok
        sf_rows = _round_up(m_out, 128) if m_out > 0 else 0
        sf_cols = _round_up(k_dim // 16, 4)
        if out_main is not None:
            if (
                out_main.device != dev
                or out_main.dtype != torch.uint8
                or not out_main.is_contiguous()
                or tuple(out_main.shape) != (m_out, k_dim // 2)
            ):
                raise ValueError(f"out_main must be contiguous uint8 ({m_out}, {k_dim // 2}) on {dev}")
        else:
            out_main = torch.empty((m_out, k_dim // 2), device=dev, dtype=torch.uint8)
        if out_scale is not None:
            if (
                out_scale.device != dev
                or out_scale.dtype != torch.uint8
                or not out_scale.is_contiguous()
                or out_scale.numel() != sf_rows * sf_cols
            ):
                raise ValueError(f"out_scale must be contiguous uint8 with {sf_rows * sf_cols} elems on {dev}")
        else:
            sf_shape = (sf_rows * sf_cols,) if (m_id == MODE_DUAL_FP4) else (sf_rows, sf_cols)
            out_scale = torch.empty(sf_shape, device=dev, dtype=torch.uint8)
    elif m_id == MODE_W8A8_FP8:
        if out_main is not None:
            if (
                out_main.device != dev
                or out_main.dtype != torch.float8_e4m3fn
                or not out_main.is_contiguous()
                or tuple(out_main.shape) != (m_tok, k_dim)
            ):
                raise ValueError(f"out_main must be contiguous float8_e4m3fn ({m_tok}, {k_dim}) on {dev}")
        else:
            out_main = torch.empty((m_tok, k_dim), device=dev, dtype=torch.float8_e4m3fn)
        if out_scale is not None:
            if (
                out_scale.device != dev
                or out_scale.dtype != torch.float32
                or not out_scale.is_contiguous()
                or tuple(out_scale.shape) != (m_tok,)
            ):
                raise ValueError(f"out_scale must be contiguous FP32 ({m_tok},) on {dev}")
        else:
            out_scale = torch.empty((m_tok,), device=dev, dtype=torch.float32)
    else:  # MODE_W8A16_FP16
        if out_main is not None:
            if (
                out_main.device != dev
                or out_main.dtype != torch.float16
                or not out_main.is_contiguous()
                or tuple(out_main.shape) != (m_tok, k_dim)
            ):
                raise ValueError(f"out_main must be contiguous FP16 ({m_tok}, {k_dim}) on {dev}")
        else:
            out_main = torch.empty((m_tok, k_dim), device=dev, dtype=torch.float16)
        if out_scale is not None:
            if (
                out_scale.device != dev
                or out_scale.dtype != torch.float32
                or not out_scale.is_contiguous()
                or tuple(out_scale.shape) != (m_tok,)
            ):
                raise ValueError(f"out_scale must be contiguous FP32 ({m_tok},) on {dev}")
        else:
            out_scale = torch.empty((m_tok,), device=dev, dtype=torch.float32)

    for an, at, bn, bt in [
        ("out_main", out_main, "hidden", hidden),
        ("out_main", out_main, "residual", residual),
        ("out_main", out_main, "weight", weight),
        ("out_main", out_main, "out_scale", out_scale),
        ("out_scale", out_scale, "hidden", hidden),
        ("out_scale", out_scale, "residual", residual),
        ("residual", residual, "weight", weight),
        ("norm_bf16_out", norm_bf16_out, "out_main", out_main),
        ("norm_bf16_out", norm_bf16_out, "out_scale", out_scale),
        ("norm_bf16_out", norm_bf16_out, "residual", residual),
    ]:
        if _tensors_overlap(at, bt):
            raise ValueError(f"{an} must not alias {bn}")
    if m_tok > 0:
        get_ext().add_rmsnorm_quant_launch(
            hidden,
            residual,
            weight,
            global_sf,
            out_main,
            out_scale,
            norm_bf16_out,
            m_id,
            bool(add_one_weight),
            float(eps),
            bool(use_pdl),
        )
    return out_main, out_scale
