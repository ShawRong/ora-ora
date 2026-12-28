# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Internal CUDA implementation for SM120 Blackwell strict-W8A16 Prefill Linear kernel."""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Dict, Optional, Tuple

import torch

_DIR = Path(__file__).resolve().parent
_CU_PATH = _DIR / "w8a16_prefill_sm120.cu"

_MAX_SPLITK_PARTIAL_ELEMS = 8 * 1024 * 128  # 1,048,576 floats = 4 MiB cap per stream
_LIB_CACHE: Dict[str, ctypes.CDLL] = {}
_LIB_LOCK = threading.Lock()
_SCRATCH: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = {}


def _find_nvcc() -> str:
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        cand = os.path.join(cuda_home, "bin", "nvcc")
        if os.path.isfile(cand):
            return cand
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in ("/usr/local/cuda-13.0/bin/nvcc", "/usr/local/cuda/bin/nvcc"):
        if os.path.isfile(cand):
            return cand
    raise RuntimeError("SM120a requires nvcc. Set CUDA_HOME or add nvcc to PATH")


def _default_so_path() -> Path:
    src_hash = hashlib.sha256(_CU_PATH.read_bytes()).hexdigest()[:12]
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")))
    return cache_root / "ora_ora_kernels" / f"libw8a16_prefill_sm120_{src_hash}.so"


def _compile_so(nvcc_bin: Optional[str] = None, so_path: Optional[Path] = None) -> Path:
    target = Path(so_path) if so_path is not None else _default_so_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_so = target.with_suffix(f".so.tmp.{os.getpid()}")
    nvcc = nvcc_bin or _find_nvcc()
    cmd = [
        nvcc, "-O3", "-arch=sm_120a",
        "--shared", "-Xcompiler", "-fPIC",
        str(_CU_PATH), "-lcuda", "-o", str(tmp_so),
    ]
    subprocess.run(cmd, check=True)
    os.replace(tmp_so, target)
    return target


def _load_lib(so_path: Optional[Path] = None) -> ctypes.CDLL:
    p = Path(so_path) if so_path is not None else _default_so_path()
    key = str(p.resolve())
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    with _LIB_LOCK:
        if key in _LIB_CACHE:
            return _LIB_CACHE[key]
        if not p.is_file():
            _compile_so(so_path=p)
        lib = ctypes.CDLL(key)
        lib.w8a16_prefill_gemm_sm120.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.w8a16_prefill_gemm_sm120.restype = ctypes.c_int
        lib.probe_sm_clock_ghz_sm120.argtypes = [ctypes.c_void_p]
        lib.probe_sm_clock_ghz_sm120.restype = ctypes.c_float
        _LIB_CACHE[key] = lib
        return lib


def _get_scratch(device: torch.device, stream_ptr: int, m: int, k: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, stream_ptr)
    entry = _SCRATCH.get(key)
    if entry is None or entry[3] < m or entry[4] < k:
        new_m = max(m, entry[3] if entry else 1280)
        new_k = max(k, entry[4] if entry else 4096)
        x_f16 = torch.empty((new_m, new_k), device=device, dtype=torch.float16)
        scale_a = torch.empty((new_m,), device=device, dtype=torch.float32)
        partial = entry[2] if entry is not None else torch.empty((_MAX_SPLITK_PARTIAL_ELEMS,), device=device, dtype=torch.float32)
        entry = (x_f16, scale_a, partial, new_m, new_k)
        _SCRATCH[key] = entry
    return entry[0], entry[1], entry[2]


def preallocate_buffers(max_m: int = 1280, k: int = 4096, device: Optional[torch.device] = None) -> None:
    """Pre-allocate stream-keyed scratch buffers and load library before CUDA Graph capture."""
    dev = torch.device(device) if device is not None else torch.device("cuda")
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    _get_scratch(dev, stream_ptr, max_m, k)
    _load_lib()


# Look up the current stream's scratch without allocating during capture.
def graph_buffers(device: torch.device, m: int, k: int) -> tuple | None:
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    entry = _SCRATCH.get((device.index, stream))
    if entry is None or entry[3] < m or entry[4] < k:
        return None
    return entry


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    a0, a1 = a.data_ptr(), a.data_ptr() + a.nbytes
    b0, b1 = b.data_ptr(), b.data_ptr() + b.nbytes
    return a0 < b1 and b0 < a1


def w8a16_prefill_linear_sm120(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    so_path: Optional[Path] = None,
) -> torch.Tensor:
    """Strict-W8A16 BF16 x FP8 -> BF16 Prefill Linear on SM120 Blackwell."""
    if x.dim() not in (2, 3):
        raise ValueError(f"Expected 2D or 3D x, got shape {tuple(x.shape)}")
    if not x.is_cuda or not w_fp8.is_cuda or not w_scale.is_cuda:
        raise ValueError("All inputs must be CUDA tensors")
    if x.device != w_fp8.device or x.device != w_scale.device:
        raise ValueError(f"Device mismatch: x={x.device}, w={w_fp8.device}, scale={w_scale.device}")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"Expected x.dtype == torch.bfloat16, got {x.dtype}")
    if w_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Expected w_fp8.dtype == torch.float8_e4m3fn, got {w_fp8.dtype}")
    if w_scale.dtype != torch.float32:
        raise ValueError(f"Expected w_scale.dtype == torch.float32, got {w_scale.dtype}")
    if w_fp8.dim() != 2 or w_scale.dim() != 1:
        raise ValueError(f"Expected w_fp8 [N, K] and w_scale [N], got {tuple(w_fp8.shape)}, {tuple(w_scale.shape)}")

    orig_shape = x.shape
    k = orig_shape[-1]
    n, wk = w_fp8.shape
    if wk != k:
        raise ValueError(f"K mismatch: x has K={k}, w_fp8 has K={wk}")
    if w_scale.shape[0] != n:
        raise ValueError(f"N mismatch: w_fp8 has N={n}, w_scale has {w_scale.shape[0]}")
    if k == 0 or (k & 63) != 0:
        raise ValueError(f"K must be a positive multiple of 64, got K={k}")
    if n == 0:
        raise ValueError("N must be positive")
    if not x.is_contiguous() or not w_fp8.is_contiguous() or not w_scale.is_contiguous():
        raise ValueError("x, w_fp8, and w_scale must be contiguous")

    x2d = x.reshape(-1, k)
    m = x2d.shape[0]
    expected_out_shape = (*orig_shape[:-1], n)

    if out is None:
        out_tensor = torch.empty(expected_out_shape, device=x.device, dtype=torch.bfloat16)
    else:
        if not out.is_cuda or out.device != x.device:
            raise ValueError(f"out device mismatch: {out.device} vs {x.device}")
        if out.dtype != torch.bfloat16:
            raise ValueError(f"Expected out.dtype == torch.bfloat16, got {out.dtype}")
        if tuple(out.shape) != tuple(expected_out_shape):
            raise ValueError(f"Expected out shape {expected_out_shape}, got {tuple(out.shape)}")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        if _overlaps(out, w_fp8) or _overlaps(out, w_scale):
            raise ValueError("out must not alias w_fp8 or w_scale")
        out_tensor = out

    if m == 0:
        return out_tensor

    stream_ptr = int(torch.cuda.current_stream(x.device).cuda_stream)
    x_f16, scale_a, partial = _get_scratch(x.device, stream_ptr, m, k)
    lib = _load_lib(so_path)
    rc = lib.w8a16_prefill_gemm_sm120(
        x2d.data_ptr(),
        w_fp8.data_ptr(),
        w_scale.data_ptr(),
        out_tensor.data_ptr(),
        x_f16.data_ptr(),
        scale_a.data_ptr(),
        partial.data_ptr(),
        _MAX_SPLITK_PARTIAL_ELEMS,
        m, n, k,
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"w8a16_prefill_gemm_sm120 failed with rc={rc}")
    return out_tensor


def w8a16_prefill_gemm_prepped_sm120(
    x_f16: torch.Tensor,
    scale_a: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    so_path: Optional[Path] = None,
) -> torch.Tensor:
    """Strict-W8A16 SM120 wide GEMM consuming pre-scaled (x_f16, scale_a) from fused norm+prep."""
    if not (x_f16.is_cuda and scale_a.is_cuda and w_fp8.is_cuda and w_scale.is_cuda):
        raise ValueError("All inputs must be CUDA tensors")
    dev = x_f16.device
    if scale_a.device != dev or w_fp8.device != dev or w_scale.device != dev:
        raise ValueError("All inputs must reside on the same CUDA device")
    if x_f16.dtype != torch.float16 or scale_a.dtype != torch.float32:
        raise ValueError(f"Expected x_f16 float16 and scale_a float32, got {x_f16.dtype}, {scale_a.dtype}")
    if w_fp8.dtype != torch.float8_e4m3fn or w_scale.dtype != torch.float32:
        raise ValueError("Expected w_fp8 float8_e4m3fn and w_scale float32")
    if x_f16.dim() != 2 or w_fp8.dim() != 2 or w_scale.dim() != 1:
        raise ValueError("Expected 2D x_f16/w_fp8 and 1D w_scale")
    m, k = int(x_f16.shape[0]), int(x_f16.shape[1])
    n, wk = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    if n <= 0:
        raise ValueError("N must be positive")
    if wk != k or w_scale.shape[0] != n or scale_a.numel() < m or (k & 63) != 0:
        raise ValueError(f"Shape mismatch: M={m}, N={n}, K={k}")
    if not (x_f16.is_contiguous() and scale_a.is_contiguous() and w_fp8.is_contiguous() and w_scale.is_contiguous()):
        raise ValueError("All inputs must be contiguous")
    out_tensor = torch.empty((m, n), device=dev, dtype=torch.bfloat16) if out is None else out
    if m == 0:
        return out_tensor
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    _, _, partial = _get_scratch(dev, stream_ptr, m, k)
    lib = _load_lib(so_path)
    rc = lib.w8a16_prefill_gemm_sm120(
        0,
        w_fp8.data_ptr(),
        w_scale.data_ptr(),
        out_tensor.data_ptr(),
        x_f16.data_ptr(),
        scale_a.data_ptr(),
        partial.data_ptr(),
        _MAX_SPLITK_PARTIAL_ELEMS,
        m, n, k,
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"w8a16_prefill_gemm_sm120(prepped) failed with rc={rc}")
    return out_tensor
