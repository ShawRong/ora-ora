# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX 5090 sm_120a) single-pass strict W8A8 FP8-FP16-acc prefill GEMM.

Uses periodic K-tile FP32 promotion, warp-specialized TMA, cross-K prefetch,
coalesced SMEM epilogue, and Split-K for narrow-N / small-M shapes.

Strict W8A8 precision specification:
  - Per-token float8_e4m3fn activation x per-channel float8_e4m3fn weight -> bfloat16.
  - Power-of-2 overflow-safe per-token quantization guarantees zero FP16 accumulator
    overflow while matching CUTLASS W8A8 FP32-acc (rel_l2 <= 0.0013, cos >= 0.999999).
  - Pre-allocated per-(device, stream) scratch is CUDA Graph and multi-stream safe.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

_DIR = Path(__file__).resolve().parent
_CU_PATH = _DIR / "w8a8_prefill_fp16acc_sm120.cu"

_LIB: ctypes.CDLL | None = None
_WORKSPACES: dict[tuple[int, int], Any] = {}
_QUANT_SCRATCH: dict[tuple[int, int, int, int], tuple[Any, Any]] = {}
_NUM_SMS: dict[int, int] = {}

_WS_FLOATS = 16_777_216  # 64 MiB FP32 Split-K scratch per (device, stream)


def _find_nvcc() -> str:
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        cand = Path(cuda_home) / "bin" / "nvcc"
        if cand.is_file():
            return str(cand)
    default_13 = Path("/usr/local/cuda-13.0/bin/nvcc")
    if default_13.is_file():
        return str(default_13)
    found = shutil.which("nvcc")
    if found:
        return found
    raise FileNotFoundError("nvcc not found; set CUDA_HOME or add nvcc to PATH")


def _so_cache_path() -> Path:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    out_dir = cache_root / "ora_ora_kernels" / "w8a8_prefill_fp16acc_sm120"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / "libw8a8_prefill_fp16acc_sm120.so"


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    so_path = _so_cache_path()
    if (not so_path.exists()) or (_CU_PATH.exists() and _CU_PATH.stat().st_mtime > so_path.stat().st_mtime):
        tmp_so = so_path.with_suffix(f".tmp.{os.getpid()}.so")
        cmd = [
            _find_nvcc(),
            "-arch=sm_120a",
            "-std=c++17",
            "-O3",
            "-shared",
            "-Xcompiler=-fPIC",
            str(_CU_PATH),
            "-lcuda",
            "-o",
            str(tmp_so),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.w8a8_init_attrs.argtypes = []
    lib.w8a8_launch_quant_safe.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.w8a8_launch_gemm_fp16acc_sm120.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.w8a8_launch_sm_clock_probe.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.w8a8_init_attrs()
    _LIB = lib
    return lib


def _get_workspace(device: Any) -> Any:
    import torch

    idx = device.index if device.index is not None else torch.cuda.current_device()
    s_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    key = (idx, s_ptr)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = torch.empty((_WS_FLOATS,), device=device, dtype=torch.float32)
        _WORKSPACES[key] = ws
    return ws


def _get_num_sms(device: Any) -> int:
    import torch

    idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _NUM_SMS.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _NUM_SMS[idx] = n
    return n


def preallocate_buffers(max_m: int = 2048, k: int = 4096, device: Any = None) -> None:
    """Pre-allocate per-(device, stream) Split-K workspace and quant scratch before capture."""
    import torch

    dev = device or torch.device("cuda")
    _load_lib()
    _get_workspace(dev)
    _get_num_sms(dev)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    s_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    key = (idx, s_ptr, max_m, k)
    if key not in _QUANT_SCRATCH:
        _QUANT_SCRATCH[key] = (
            torch.empty((max_m, k), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((max_m, 1), device=dev, dtype=torch.float32),
        )


def per_token_quant_fp8_fp16safe(
    x_bf16: Any,
    out_q: Any = None,
    out_scale: Any = None,
) -> tuple[Any, Any]:
    """Overflow-safe power-of-2 per-token BF16 -> float8_e4m3fn quantization."""
    if not getattr(x_bf16, "is_cuda", False):
        raise ValueError("x_bf16 must be on CUDA")
    import torch

    if not isinstance(x_bf16, torch.Tensor):
        raise TypeError("x_bf16 must be a torch.Tensor")
    if x_bf16.dtype != torch.bfloat16:
        raise TypeError(f"x_bf16 must be bfloat16, got {x_bf16.dtype}")
    if x_bf16.ndim != 2 or not x_bf16.is_contiguous():
        raise ValueError("x_bf16 must be 2D contiguous [M, K]")
    m, k = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    if m <= 0 or k <= 0 or (k % 128) != 0:
        raise ValueError(f"Invalid shape ({m}, {k}); require M > 0 and K % 128 == 0")

    if out_q is None:
        out_q = torch.empty((m, k), device=x_bf16.device, dtype=torch.float8_e4m3fn)
    else:
        if (
            out_q.device != x_bf16.device
            or out_q.shape != (m, k)
            or out_q.dtype != torch.float8_e4m3fn
            or not out_q.is_contiguous()
        ):
            raise ValueError("out_q shape/dtype/device/contiguity mismatch")
    if out_scale is None:
        out_scale = torch.empty((m, 1), device=x_bf16.device, dtype=torch.float32)
    else:
        if (
            out_scale.device != x_bf16.device
            or out_scale.numel() < m
            or out_scale.dtype != torch.float32
            or not out_scale.is_contiguous()
        ):
            raise ValueError("out_scale shape/dtype/device/contiguity mismatch")

    lib = _load_lib()
    stream = torch.cuda.current_stream(x_bf16.device).cuda_stream
    lib.w8a8_launch_quant_safe(x_bf16.data_ptr(), out_q.data_ptr(), out_scale.data_ptr(), m, k, stream)
    return out_q, out_scale


def w8a8_gemm_fp16acc_sm120(
    q_fp8: Any,
    w_fp8_nk: Any,
    scale_a: Any,
    scale_b: Any,
    out: Any = None,
) -> Any:
    """Single-pass SM120 W8A8 FP8-FP16-acc + K-tile FP32 promotion GEMM."""
    if not getattr(q_fp8, "is_cuda", False):
        raise ValueError("All tensors must be on CUDA")
    import torch

    if not all(isinstance(t, torch.Tensor) for t in (q_fp8, w_fp8_nk, scale_a, scale_b)):
        raise TypeError("All inputs must be torch.Tensors")
    if not (q_fp8.is_cuda and w_fp8_nk.is_cuda and scale_a.is_cuda and scale_b.is_cuda):
        raise ValueError("All tensors must be on CUDA")
    dev = q_fp8.device
    if w_fp8_nk.device != dev or scale_a.device != dev or scale_b.device != dev:
        raise ValueError("All input tensors must reside on the same CUDA device")
    if q_fp8.dtype != torch.float8_e4m3fn or w_fp8_nk.dtype != torch.float8_e4m3fn:
        raise TypeError("q_fp8 and w_fp8_nk must be float8_e4m3fn")
    if scale_a.dtype != torch.float32 or scale_b.dtype != torch.float32:
        raise TypeError("scale_a and scale_b must be float32")
    if q_fp8.ndim != 2 or w_fp8_nk.ndim != 2:
        raise ValueError("q_fp8 and w_fp8_nk must be 2D")
    if not (q_fp8.is_contiguous() and w_fp8_nk.is_contiguous() and scale_a.is_contiguous() and scale_b.is_contiguous()):
        raise ValueError("All inputs must be contiguous")

    m, k = int(q_fp8.shape[0]), int(q_fp8.shape[1])
    n, kw = int(w_fp8_nk.shape[0]), int(w_fp8_nk.shape[1])
    if k != kw:
        raise ValueError(f"K mismatch: {k} vs {kw}")
    if m <= 0 or n <= 0 or k <= 0 or (k % 128) != 0 or (n % 16) != 0:
        raise ValueError(f"Invalid dimensions M={m}, N={n}, K={k} (require K%128==0, N%16==0)")
    if scale_a.numel() != m or scale_b.numel() != n:
        raise ValueError(f"Scale size mismatch: scale_a={scale_a.numel()} vs M={m}, scale_b={scale_b.numel()} vs N={n}")

    if out is None:
        out = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
    else:
        if out.shape != (m, n) or out.dtype != torch.bfloat16 or not out.is_contiguous() or out.device != dev:
            raise ValueError("out shape/dtype/device/contiguity mismatch")

    lib = _load_lib()
    ws = _get_workspace(dev)
    num_sms = _get_num_sms(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    lib.w8a8_launch_gemm_fp16acc_sm120(
        q_fp8.data_ptr(),
        w_fp8_nk.data_ptr(),
        scale_a.data_ptr(),
        scale_b.data_ptr(),
        out.data_ptr(),
        ws.data_ptr(),
        m,
        n,
        k,
        num_sms,
        stream,
    )
    return out


def w8a8_prefill_linear_fp16acc(
    x_bf16: Any,
    w_fp8_nk: Any,
    w_scale: Any,
    out: Any = None,
    q_buf: Any = None,
    s_buf: Any = None,
) -> Any:
    """Drop-in W8A8 prefill linear (quantize BF16 -> SM120 FP16-acc W8A8 GEMM -> BF16)."""
    if not getattr(x_bf16, "is_cuda", False):
        raise ValueError("x_bf16 must be on CUDA")
    import torch

    orig_shape = tuple(x_bf16.shape)
    x2d = x_bf16 if x_bf16.ndim == 2 else x_bf16.reshape(-1, orig_shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    m, k = int(x2d.shape[0]), int(x2d.shape[1])
    n = int(w_fp8_nk.shape[0])

    out2d = out
    if out is not None and len(orig_shape) != 2:
        expected_shape = (*orig_shape[:-1], n)
        if tuple(out.shape) != expected_shape or not out.is_contiguous() or out.device != x2d.device or out.dtype != torch.bfloat16:
            raise ValueError(f"out shape/dtype/device/contiguity mismatch (expected {expected_shape})")
        out2d = out.reshape(m, n)

    if q_buf is None or s_buf is None:
        idx = x2d.device.index if x2d.device.index is not None else torch.cuda.current_device()
        s_ptr = int(torch.cuda.current_stream(x2d.device).cuda_stream)
        for (d_idx, st_ptr, cap_m, cap_k), (qb, sb) in _QUANT_SCRATCH.items():
            if d_idx == idx and st_ptr == s_ptr and cap_k == k and cap_m >= m:
                q_buf = qb[:m]
                s_buf = sb[:m]
                break
    q, s = per_token_quant_fp8_fp16safe(x2d, out_q=q_buf, out_scale=s_buf)
    y = w8a8_gemm_fp16acc_sm120(q, w_fp8_nk, s, w_scale, out=out2d)
    if out is not None:
        return out
    return y if len(orig_shape) == 2 else y.reshape(*orig_shape[:-1], n)


def probe_sm_clock_ghz(device: Any = None, iters: int = 200_000) -> float:
    """In-kernel SM clock probe using delta_clock64 / delta_globaltimer."""
    import torch

    dev = device or torch.device("cuda")
    lib = _load_lib()
    buf = torch.empty((2,), device=dev, dtype=torch.float64)
    stream = torch.cuda.current_stream(dev).cuda_stream
    lib.w8a8_launch_sm_clock_probe(buf.data_ptr(), iters, stream)
    torch.cuda.synchronize(dev)
    return float(buf[0].item())
