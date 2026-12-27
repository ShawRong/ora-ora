# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Internal CUDA implementation for SM120 strict-lossless 8-layer Full-Attention fusion."""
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
_CU_PATH = _DIR / "attn_sm120.cu"

HQ = 16
HKV = 4
GQA = 4
HEAD_DIM = 256
ROTARY_DIM = 64
HALF_ROTARY = ROTARY_DIM // 2
MAX_DECODE_M = 8
MAX_DECODE_SPLITS = 64

_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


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
    return cache_root / "ora_ora_kernels" / f"libattn_sm120_{src_hash}.so"


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        so_path = _default_so_path()
        if not so_path.is_file():
            so_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_so = so_path.with_suffix(f".so.tmp.{os.getpid()}")
            nvcc = _find_nvcc()
            subprocess.run(
                [nvcc, "-O3", "-arch=sm_120a", "--shared", "-Xcompiler", "-fPIC", str(_CU_PATH), "-o", str(tmp_so)],
                check=True,
            )
            os.replace(tmp_so, so_path)

        lib = ctypes.CDLL(str(so_path))
        lib.launch_fused_qknorm_mrope_kvappend_sm120.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_qknorm_mrope_kvappend_sm120.restype = ctypes.c_int

        lib.launch_attn_decode_sm120.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_attn_decode_sm120.restype = ctypes.c_int

        lib.launch_attn_prefill_sm120.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_attn_prefill_sm120.restype = ctypes.c_int

        _LIB = lib
        return lib


class _StreamScratch:
    """Per-(device, stream) scratch buffers safe under CUDA Graphs & multi-stream concurrency."""

    def __init__(self, device: torch.device, max_m: int = 1024, max_kv: int = 4096) -> None:
        self.device = device
        self.max_m = 0
        self.max_kv = 0
        self.dec_po = torch.empty((HKV, 32, MAX_DECODE_SPLITS, HEAD_DIM), dtype=torch.float16, device=device)
        self.dec_pm = torch.empty((HKV, 32, MAX_DECODE_SPLITS), dtype=torch.float32, device=device)
        self.dec_pl = torch.empty((HKV, 32, MAX_DECODE_SPLITS), dtype=torch.float32, device=device)
        self.q_buf: Optional[torch.Tensor] = None
        self.pref_po: Optional[torch.Tensor] = None
        self.pref_pm: Optional[torch.Tensor] = None
        self.pref_pl: Optional[torch.Tensor] = None
        self.k_f16: Optional[torch.Tensor] = None
        self.v_f16: Optional[torch.Tensor] = None
        self.ensure(max_m, max_kv)

    def ensure(self, need_m: int, need_kv: int) -> None:
        if need_m > self.max_m:
            new_m = max(1024, 1 << (need_m - 1).bit_length()) if need_m > 0 else 1024
            self.q_buf = torch.empty((new_m, HQ, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
            self.pref_po = torch.empty((2, new_m, HQ, HEAD_DIM), dtype=torch.float16, device=self.device)
            self.pref_pm = torch.empty((2, new_m, HQ), dtype=torch.float32, device=self.device)
            self.pref_pl = torch.empty((2, new_m, HQ), dtype=torch.float32, device=self.device)
            self.max_m = new_m
        if need_kv > self.max_kv:
            new_kv = max(4096, 1 << (need_kv - 1).bit_length()) if need_kv > 0 else 4096
            self.k_f16 = torch.empty((new_kv, HKV, HEAD_DIM), dtype=torch.float16, device=self.device)
            self.v_f16 = torch.empty((new_kv, HKV, HEAD_DIM), dtype=torch.float16, device=self.device)
            self.max_kv = new_kv


_SCRATCH_CACHE: Dict[Tuple[int, int], _StreamScratch] = {}


def get_scratch(device: torch.device, need_m: int = 1024, need_kv: int = 4096) -> _StreamScratch:
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    key = (device.index if device.index is not None else torch.cuda.current_device(), stream_ptr)
    ws = _SCRATCH_CACHE.get(key)
    if ws is None:
        ws = _StreamScratch(device, max(1024, need_m), max(4096, need_kv))
        _SCRATCH_CACHE[key] = ws
    else:
        ws.ensure(need_m, need_kv)
    return ws


def preallocate_attn_sm120(device: Optional[torch.device] = None, *, max_m: int = 1024, max_kv: int = 4096) -> None:
    """Compile library and pre-allocate stream-keyed scratch before CUDA Graph capture."""
    dev = torch.device(device) if device is not None else torch.device("cuda")
    _load_lib()
    get_scratch(dev, need_m=max_m, need_kv=max_kv)


def _tensors_overlap(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> bool:
    if a is None or b is None or a.numel() == 0 or b.numel() == 0:
        return False
    a0 = a.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b0 = b.data_ptr()
    b1 = b0 + b.numel() * b.element_size()
    return a0 < b1 and b0 < a1


def _check_same_device(dev: torch.device, **tensors: Optional[torch.Tensor]) -> None:
    for name, t in tensors.items():
        if t is not None and t.device != dev:
            raise ValueError(f"{name} must reside on {dev}, got {t.device}")


def _check_cuda_bf16(t: torch.Tensor, name: str) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if t.dtype != torch.bfloat16:
        raise ValueError(f"{name} must have dtype bfloat16, got {t.dtype}")


def _check_2d_row_contig(t: torch.Tensor, expected_last: int, name: str) -> torch.Tensor:
    if t.ndim != 2 or t.shape[1] != expected_last:
        raise ValueError(f"{name} must have shape [M, {expected_last}], got {tuple(t.shape)}")
    if t.stride(1) != 1 or (t.stride(0) % 8 != 0):
        return t.contiguous()
    return t


def _check_kv_cache(t: torch.Tensor, name: str) -> int:
    _check_cuda_bf16(t, name)
    if t.ndim != 3 or t.shape[1] != HKV or t.shape[2] != HEAD_DIM:
        raise ValueError(f"{name} must have shape [pool, {HKV}, {HEAD_DIM}], got {tuple(t.shape)}")
    if t.stride(2) != 1 or t.stride(1) != HEAD_DIM or (t.stride(0) % 8 != 0):
        raise ValueError(
            f"{name} inner (HKV, D) must be contiguous and token stride 8-aligned, got strides {t.stride()}"
        )
    return int(t.stride(0))


def _auto_num_splits(kv_len_hint: int, M: int) -> int:
    if kv_len_hint <= 32:
        return 1
    if kv_len_hint <= 1344:
        return max(1, min(42, (kv_len_hint + 31) // 32))
    return max(28, min(42, (kv_len_hint + 63) // 64))


# A replayable launch uses the entire index table as capacity. Never read the live length on the host.
def _kv_capacity(kv_indices: torch.Tensor, kv_len_dev: torch.Tensor | None, hint: int | None) -> int:
    if kv_len_dev is None:
        return int(hint) if hint is not None else kv_indices.numel()
    if (not isinstance(kv_len_dev, torch.Tensor) or not kv_len_dev.is_cuda
            or kv_len_dev.device != kv_indices.device or kv_len_dev.dtype != torch.int32
            or kv_len_dev.shape != (1,) or not kv_len_dev.is_contiguous()):
        raise ValueError("kv_len_dev must be a one-element CUDA int32 vector on the KV device")
    capacity = kv_indices.numel()
    if not 0 < capacity <= (1 << 31) - 64:
        raise ValueError("KV capacity must fit int32 tile arithmetic")
    return capacity


def fused_qknorm_mrope_kvappend_sm120(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    eps: float = 1e-6,
    has_gate: bool = True,
    mrope_axis_map: Optional[torch.Tensor] = None,
    q_out: Optional[torch.Tensor] = None,
    reserved_skip_index: int = -1,
) -> torch.Tensor:
    """Fused QK GemmaRMSNorm (w+1) + Interleaved Partial NeoX MRoPE (rot=64) + Direct Paged KV Append."""
    _check_cuda_bf16(qkv, "qkv")
    _check_cuda_bf16(q_weight, "q_weight")
    _check_cuda_bf16(k_weight, "k_weight")
    dev = qkv.device
    _check_same_device(
        dev,
        q_weight=q_weight,
        k_weight=k_weight,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
        out_loc=out_loc,
        k_cache=k_cache,
        v_cache=v_cache,
        mrope_axis_map=mrope_axis_map,
        q_out=q_out,
    )
    expected_qkv_dim = 10240 if has_gate else 6144
    qkv = _check_2d_row_contig(qkv, expected_qkv_dim, "qkv")
    M = int(qkv.shape[0])

    if q_weight.shape != (HEAD_DIM,) or not q_weight.is_contiguous():
        raise ValueError(f"q_weight must be contiguous ({HEAD_DIM},), got {tuple(q_weight.shape)}")
    if k_weight.shape != (HEAD_DIM,) or not k_weight.is_contiguous():
        raise ValueError(f"k_weight must be contiguous ({HEAD_DIM},), got {tuple(k_weight.shape)}")
    if (
        not cos_sin_cache.is_cuda
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != ROTARY_DIM
    ):
        raise ValueError(f"cos_sin_cache must be CUDA float32 [max_pos, {ROTARY_DIM}]")
    if not cos_sin_cache.is_contiguous():
        cos_sin_cache = cos_sin_cache.contiguous()

    k_stride = _check_kv_cache(k_cache, "k_cache")
    v_stride = _check_kv_cache(v_cache, "v_cache")
    if k_stride != v_stride:
        raise ValueError(f"k_cache and v_cache token strides must match: {k_stride} vs {v_stride}")

    if not positions.is_cuda or positions.dtype != torch.int64:
        raise ValueError("positions must be CUDA int64 tensor of shape [M] or [3, M]")
    if positions.ndim == 1:
        if positions.shape[0] != M:
            raise ValueError(f"1D positions length {positions.shape[0]} != M={M}")
        if not positions.is_contiguous():
            positions = positions.contiguous()
        is_2d_pos = 0
        pos_stride_axis = 0
    elif positions.ndim == 2:
        if positions.shape != (3, M):
            raise ValueError(f"2D positions must have shape (3, {M}), got {tuple(positions.shape)}")
        if positions.stride(1) != 1:
            positions = positions.contiguous()
        is_2d_pos = 1
        pos_stride_axis = int(positions.stride(0))
    else:
        raise ValueError(f"positions must be 1D or 2D, got ndim={positions.ndim}")

    if not out_loc.is_cuda or out_loc.ndim != 1 or out_loc.shape[0] != M:
        raise ValueError(f"out_loc must be CUDA 1D tensor of length {M}")
    if out_loc.dtype == torch.int64:
        loc_is_int64 = 1
    elif out_loc.dtype == torch.int32:
        loc_is_int64 = 0
    else:
        raise ValueError(f"out_loc must be int32 or int64, got {out_loc.dtype}")
    if not out_loc.is_contiguous():
        out_loc = out_loc.contiguous()

    axis_ptr = 0
    if mrope_axis_map is not None:
        if not mrope_axis_map.is_cuda or mrope_axis_map.dtype != torch.int32 or mrope_axis_map.shape != (HALF_ROTARY,):
            raise ValueError(f"mrope_axis_map must be CUDA int32 ({HALF_ROTARY},)")
        if not mrope_axis_map.is_contiguous():
            mrope_axis_map = mrope_axis_map.contiguous()
        axis_ptr = mrope_axis_map.data_ptr()

    if q_out is None:
        q_out = torch.empty((M, HQ, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    else:
        _check_cuda_bf16(q_out, "q_out")
        if q_out.shape != (M, HQ, HEAD_DIM) or not q_out.is_contiguous():
            raise ValueError(f"q_out must be contiguous ({M}, {HQ}, {HEAD_DIM}), got {tuple(q_out.shape)}")

    if M == 0:
        return q_out

    lib = _load_lib()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.launch_fused_qknorm_mrope_kvappend_sm120(
        qkv.data_ptr(), q_weight.data_ptr(), k_weight.data_ptr(), cos_sin_cache.data_ptr(),
        positions.data_ptr(), axis_ptr, out_loc.data_ptr(),
        q_out.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
        M, int(qkv.stride(0)), pos_stride_axis, k_stride, int(reserved_skip_index),
        float(eps), int(has_gate), is_2d_pos, loc_is_int64, stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_fused_qknorm_mrope_kvappend_sm120 failed with CUDA error {rc}")
    return q_out


def attn_decode_sm120(
    q: torch.Tensor,
    qkv: Optional[torch.Tensor],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    *,
    has_gate: bool = True,
    causal: bool = True,
    scale: Optional[float] = None,
    num_splits: Optional[int] = None,
    kv_len_hint: Optional[int] = None,
    kv_len_dev: torch.Tensor | None = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Decode/Verify (M = 1..8): SM120 Split-KV FlashDecoding + 1-Warp Merge + Fused Output Gate."""
    _check_cuda_bf16(q, "q")
    dev = q.device
    _check_same_device(
        dev, qkv=qkv, k_cache=k_cache, v_cache=v_cache, kv_indices=kv_indices, kv_indptr=kv_indptr, out=out
    )
    if q.ndim != 3 or q.shape[1] != HQ or q.shape[2] != HEAD_DIM or not q.is_contiguous():
        raise ValueError(f"q must be contiguous [M, {HQ}, {HEAD_DIM}], got {tuple(q.shape)}")
    M = int(q.shape[0])
    if M > MAX_DECODE_M:
        raise ValueError(f"attn_decode_sm120 supports M <= {MAX_DECODE_M}, got {M}")

    k_stride = _check_kv_cache(k_cache, "k_cache")
    v_stride = _check_kv_cache(v_cache, "v_cache")
    if k_stride != v_stride:
        raise ValueError("k_cache and v_cache token strides must match")

    if not kv_indices.is_cuda or kv_indices.dtype != torch.int32 or kv_indices.ndim != 1 or not kv_indices.is_contiguous():
        raise ValueError("kv_indices must be contiguous CUDA int32 1D tensor")
    if not kv_indptr.is_cuda or kv_indptr.dtype != torch.int32 or kv_indptr.ndim != 1 or kv_indptr.shape[0] < 2 or not kv_indptr.is_contiguous():
        raise ValueError("kv_indptr must be contiguous CUDA int32 1D tensor of len >= 2")

    qkv_ptr = 0
    qkv_stride = 0
    if has_gate:
        if qkv is None:
            raise ValueError("qkv must be provided when has_gate=True")
        _check_cuda_bf16(qkv, "qkv")
        qkv = _check_2d_row_contig(qkv, 10240, "qkv")
        if qkv.shape[0] != M:
            raise ValueError(f"qkv.shape[0]={qkv.shape[0]} != M={M}")
        qkv_ptr = qkv.data_ptr()
        qkv_stride = int(qkv.stride(0))

    if out is None:
        out = torch.empty((M, HQ, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    else:
        _check_cuda_bf16(out, "out")
        if out.shape != (M, HQ, HEAD_DIM) or not out.is_contiguous():
            raise ValueError(f"out must be contiguous ({M}, {HQ}, {HEAD_DIM}), got {tuple(out.shape)}")
        if has_gate and _tensors_overlap(out, qkv):
            raise ValueError("out must not overlap qkv when has_gate=True")

    hint = _kv_capacity(kv_indices, kv_len_dev, kv_len_hint)
    if M == 0:
        return out

    S = int(num_splits) if num_splits is not None else _auto_num_splits(hint, M)
    if S < 1 or S > MAX_DECODE_SPLITS:
        raise ValueError(f"num_splits must be in [1, {MAX_DECODE_SPLITS}], got {S}")
    sc = float(scale) if scale is not None else (HEAD_DIM ** -0.5)

    # Decode reads paged KV directly and only needs the fixed-size split buffers.
    ws = get_scratch(dev, need_m=max(M, 8), need_kv=64 if kv_len_dev is not None else max(hint, 64))
    lib = _load_lib()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.launch_attn_decode_sm120(
        q.data_ptr(), qkv_ptr, k_cache.data_ptr(), v_cache.data_ptr(),
        kv_indices.data_ptr(), kv_indptr.data_ptr(), kv_len_dev.data_ptr() if kv_len_dev is not None else 0,
        out.data_ptr(),
        ws.dec_po.data_ptr(), ws.dec_pm.data_ptr(), ws.dec_pl.data_ptr(),
        M, kv_indices.numel(), qkv_stride, k_stride, S, sc, int(has_gate), int(causal), stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_attn_decode_sm120 failed with CUDA error {rc}")
    return out


def attn_prefill_sm120(
    q: torch.Tensor,
    qkv: Optional[torch.Tensor],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    *,
    has_gate: bool = True,
    causal: bool = True,
    scale: Optional[float] = None,
    max_kv_len: Optional[int] = None,
    kv_len_dev: torch.Tensor | None = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Prefill (M > 8): SM120 8-Warp BN=64 Reverse-Causal Split-2 Prefill + Fused Gate."""
    _check_cuda_bf16(q, "q")
    dev = q.device
    _check_same_device(
        dev, qkv=qkv, k_cache=k_cache, v_cache=v_cache, kv_indices=kv_indices, kv_indptr=kv_indptr, out=out
    )
    if q.ndim != 3 or q.shape[1] != HQ or q.shape[2] != HEAD_DIM or not q.is_contiguous():
        raise ValueError(f"q must be contiguous [M, {HQ}, {HEAD_DIM}], got {tuple(q.shape)}")
    M = int(q.shape[0])

    k_stride = _check_kv_cache(k_cache, "k_cache")
    v_stride = _check_kv_cache(v_cache, "v_cache")
    if k_stride != v_stride:
        raise ValueError("k_cache and v_cache token strides must match")

    if not kv_indices.is_cuda or kv_indices.dtype != torch.int32 or kv_indices.ndim != 1 or not kv_indices.is_contiguous():
        raise ValueError("kv_indices must be contiguous CUDA int32 1D tensor")
    if not kv_indptr.is_cuda or kv_indptr.dtype != torch.int32 or kv_indptr.ndim != 1 or kv_indptr.shape[0] < 2 or not kv_indptr.is_contiguous():
        raise ValueError("kv_indptr must be contiguous CUDA int32 1D tensor of len >= 2")

    qkv_ptr = 0
    qkv_stride = 0
    if has_gate:
        if qkv is None:
            raise ValueError("qkv must be provided when has_gate=True")
        _check_cuda_bf16(qkv, "qkv")
        qkv = _check_2d_row_contig(qkv, 10240, "qkv")
        if qkv.shape[0] != M:
            raise ValueError(f"qkv.shape[0]={qkv.shape[0]} != M={M}")
        qkv_ptr = qkv.data_ptr()
        qkv_stride = int(qkv.stride(0))

    if out is None:
        out = torch.empty((M, HQ, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    else:
        _check_cuda_bf16(out, "out")
        if out.shape != (M, HQ, HEAD_DIM) or not out.is_contiguous():
            raise ValueError(f"out must be contiguous ({M}, {HQ}, {HEAD_DIM}), got {tuple(out.shape)}")
        if has_gate and _tensors_overlap(out, qkv):
            raise ValueError("out must not overlap qkv when has_gate=True")

    kv_max = _kv_capacity(kv_indices, kv_len_dev, max_kv_len)
    if M == 0:
        return out

    sc = float(scale) if scale is not None else (HEAD_DIM ** -0.5)
    ws = get_scratch(dev, need_m=M, need_kv=max(kv_max, 1))
    lib = _load_lib()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.launch_attn_prefill_sm120(
        q.data_ptr(), qkv_ptr, k_cache.data_ptr(), v_cache.data_ptr(),
        kv_indices.data_ptr(), kv_indptr.data_ptr(), kv_len_dev.data_ptr() if kv_len_dev is not None else 0,
        out.data_ptr(),
        ws.k_f16.data_ptr(), ws.v_f16.data_ptr(),
        ws.pref_po.data_ptr(), ws.pref_pm.data_ptr(), ws.pref_pl.data_ptr(),
        M, kv_max, qkv_stride, k_stride, sc, int(has_gate), int(causal), stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_attn_prefill_sm120 failed with CUDA error {rc}")
    return out


def attn_sm120_forward(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    *,
    eps: float = 1e-6,
    has_gate: bool = True,
    causal: bool = True,
    scale: Optional[float] = None,
    mrope_axis_map: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
    max_kv_len: Optional[int] = None,
    kv_len_dev: torch.Tensor | None = None,
    out: Optional[torch.Tensor] = None,
    reserved_skip_index: int = -1,
) -> torch.Tensor:
    """Unified 1-layer SM120 Full-Attention forward (Pre-Attn + Decode/Prefill + Fused Gate)."""
    _check_cuda_bf16(qkv, "qkv")
    dev = qkv.device
    _check_same_device(
        dev,
        q_weight=q_weight,
        k_weight=k_weight,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
        out_loc=out_loc,
        k_cache=k_cache,
        v_cache=v_cache,
        kv_indices=kv_indices,
        kv_indptr=kv_indptr,
        mrope_axis_map=mrope_axis_map,
        out=out,
    )
    expected_qkv_dim = 10240 if has_gate else 6144
    qkv = _check_2d_row_contig(qkv, expected_qkv_dim, "qkv")
    M = int(qkv.shape[0])
    if out is None:
        out = torch.empty((M, HQ, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    else:
        _check_cuda_bf16(out, "out")
        if out.shape != (M, HQ, HEAD_DIM) or not out.is_contiguous():
            raise ValueError(f"out must be contiguous ({M}, {HQ}, {HEAD_DIM}), got {tuple(out.shape)}")
        if has_gate and _tensors_overlap(out, qkv):
            raise ValueError("out must not overlap qkv when has_gate=True")
    kv_hint = _kv_capacity(kv_indices, kv_len_dev, max_kv_len)
    if M == 0:
        return out

    need_kv = 64 if kv_len_dev is not None and M <= MAX_DECODE_M else max(kv_hint, 1)
    ws = get_scratch(dev, need_m=M, need_kv=need_kv)
    q_view = ws.q_buf[:M]

    fused_qknorm_mrope_kvappend_sm120(
        qkv, q_weight, k_weight, cos_sin_cache, positions, out_loc, k_cache, v_cache,
        eps=eps, has_gate=has_gate, mrope_axis_map=mrope_axis_map, q_out=q_view, reserved_skip_index=reserved_skip_index,
    )

    if M <= MAX_DECODE_M:
        return attn_decode_sm120(
            q_view, qkv if has_gate else None, k_cache, v_cache, kv_indices, kv_indptr,
            has_gate=has_gate, causal=causal, scale=scale, num_splits=num_splits,
            kv_len_hint=kv_hint, kv_len_dev=kv_len_dev, out=out,
        )
    return attn_prefill_sm120(
        q_view, qkv if has_gate else None, k_cache, v_cache, kv_indices, kv_indptr,
        has_gate=has_gate, causal=causal, scale=scale, max_kv_len=kv_hint, kv_len_dev=kv_len_dev, out=out,
    )
