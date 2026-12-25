# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Transfer GDN snapshots through a host-pinned shared-memory ring."""

from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import mmap
import os
from pathlib import Path
import queue
import struct
import threading
import time
from typing import Any

import torch

from ora_ora.connectors import select_transport

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only / no triton environment
    triton = None
    tl = None
    _HAS_TRITON = False


# Constants, Spec, and Binary Layout

GDN_RING_MAGIC = 0x334E4447  # "GDN3" little-endian
GDN_RING_VERSION = 3
DEFAULT_RING_SLOTS = 4
DEFAULT_NUM_CHUNKS = 4
HEADER_BYTES = 4096
GLOBAL_HEADER_OFFSET = 0
SLOT_DESC_BASE_OFFSET = 128
SLOT_DESC_STRIDE = 128  # 2 cachelines per slot -> zero false sharing
SLOT_TIMING_BASE_OFFSET = 2176  # 16 slots x 8 B = 128 B (<2I: writer_copy_us, writer_hash_us)
SLOT_TIMING_STRIDE = 8
CHUNK_HASH_BASE_OFFSET = 2304  # 1,792 B = 224 x uint64 per-chunk SHA-256 digests inside HEADER_BYTES

# Global header: 12 x uint32 = 48 bytes
_GLOBAL_HDR_STRUCT = struct.Struct("<12I")
# Slot descriptor (128 bytes exact, every uint64 8-byte aligned):
#   0..72   : 9 x uint64 (seq, source_seq, generation, episode_hash64,
#                         session_hash64, export_start_ns, export_done_ns,
#                         import_start_ns, import_done_ns)
#   72..104 : 8 x uint32 (writer_state, reader_state, chunks_ready,
#                         chunks_h2d_done, chunk_idx, gdn_mode, epoch, flags)
#   104..112: 2 x float32 (conv_norm, temp_norm)
#   112..128: 2 x uint32 (writer_pid [writer-owned], reader_epoch [reader-owned]) + 1 x uint64 (payload_hash64)
_SLOT_DESC_STRUCT = struct.Struct("<9Q8I2f2IQ")
assert _SLOT_DESC_STRUCT.size == SLOT_DESC_STRIDE

# Field byte offsets inside a 128-byte slot descriptor (for atomic single-word access)
_OFF_SEQ = 0
_OFF_SOURCE_SEQ = 8
_OFF_GENERATION = 16
_OFF_EPISODE_HASH = 24
_OFF_SESSION_HASH = 32
_OFF_EXPORT_START_NS = 40
_OFF_EXPORT_DONE_NS = 48
_OFF_IMPORT_START_NS = 56
_OFF_IMPORT_DONE_NS = 64
_OFF_WRITER_STATE = 72
_OFF_READER_STATE = 76
_OFF_CHUNKS_READY = 80
_OFF_CHUNKS_H2D_DONE = 84
_OFF_CHUNK_IDX = 88
_OFF_GDN_MODE = 92
_OFF_EPOCH = 96
_OFF_FLAGS = 100
_OFF_CONV_NORM = 104
_OFF_TEMP_NORM = 108
_OFF_WRITER_PID = 112
_OFF_READER_EPOCH = 116
_OFF_PAYLOAD_HASH64 = 120
_FLAG_HAS_CHECKSUM = 1
_FLAG_HAS_CHUNK_CHECKSUMS = 2

GDN_MODE_TO_INT = {"off": 0, "correct": 1}
INT_TO_GDN_MODE = {v: k for k, v in GDN_MODE_TO_INT.items()}

DTYPE_NAME_TO_TORCH = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int8": torch.int8,
    "uint8": torch.uint8,
}
TORCH_TO_DTYPE_NAME = {v: k for k, v in DTYPE_NAME_TO_TORCH.items()}


class SlotState(IntEnum):
    """Canonical finite-state lifecycle for each ring buffer slot."""

    FREE = 0
    SNAPSHOTTING = 1
    COPYING_D2H = 2
    HOST_READY = 3
    COPYING_H2D = 4
    IMPORTED = 5


# Valid FSM transitions (canonical lifecycle + pipelined overlap path)
VALID_SLOT_TRANSITIONS: dict[SlotState, set[SlotState]] = {
    SlotState.FREE: {SlotState.SNAPSHOTTING},
    SlotState.SNAPSHOTTING: {SlotState.COPYING_D2H, SlotState.FREE},
    SlotState.COPYING_D2H: {SlotState.HOST_READY, SlotState.COPYING_H2D, SlotState.FREE},
    SlotState.HOST_READY: {SlotState.COPYING_H2D, SlotState.SNAPSHOTTING, SlotState.FREE},
    SlotState.COPYING_H2D: {SlotState.IMPORTED, SlotState.FREE},
    SlotState.IMPORTED: {SlotState.FREE, SlotState.SNAPSHOTTING},
}


def align_up(n: int, alignment: int) -> int:
    return ((int(n) + alignment - 1) // alignment) * alignment


def hash64(text: str) -> int:
    """Deterministic 64-bit SHA-256 fingerprint for session/episode IDs."""
    digest = hashlib.sha256(str(text).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _dtype_nbytes(dtype: torch.dtype) -> int:
    return int(torch.empty((), dtype=dtype).element_size())


@dataclass(frozen=True)
class GdnTensorSpec:
    """Exact per-session GDN tensor geometry & layer-interleaved slot layout."""

    num_layers: int = 24
    conv_layer_shape: tuple[int, ...] = (8192, 3)
    conv_dtype: torch.dtype = torch.bfloat16
    temp_layer_shape: tuple[int, ...] = (32, 128, 128)
    temp_dtype: torch.dtype = torch.float32
    num_chunks: int = DEFAULT_NUM_CHUNKS
    ring_slots: int = DEFAULT_RING_SLOTS

    def __post_init__(self) -> None:
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {self.num_layers}")
        if self.num_chunks <= 0 or self.num_chunks > self.num_layers:
            raise ValueError(
                f"num_chunks must be in [1, {self.num_layers}], got {self.num_chunks}"
            )
        if self.ring_slots < 2 or self.ring_slots > 16:
            raise ValueError(f"ring_slots must be in [2, 16], got {self.ring_slots}")

    @property
    def conv_layer_numel(self) -> int:
        n = 1
        for d in self.conv_layer_shape:
            n *= int(d)
        return n

    @property
    def temp_layer_numel(self) -> int:
        n = 1
        for d in self.temp_layer_shape:
            n *= int(d)
        return n

    @property
    def conv_layer_nbytes(self) -> int:
        return self.conv_layer_numel * _dtype_nbytes(self.conv_dtype)

    @property
    def temp_layer_nbytes(self) -> int:
        return self.temp_layer_numel * _dtype_nbytes(self.temp_dtype)

    @property
    def conv_padded_nbytes(self) -> int:
        # 256-byte alignment for coalesced DMA & Triton uint32 access.
        return align_up(self.conv_layer_nbytes, 256)

    @property
    def layer_stride_bytes(self) -> int:
        return align_up(self.conv_padded_nbytes + self.temp_layer_nbytes, 256)

    @property
    def payload_nbytes(self) -> int:
        return self.num_layers * self.layer_stride_bytes

    @property
    def raw_tensor_nbytes(self) -> int:
        return self.num_layers * (self.conv_layer_nbytes + self.temp_layer_nbytes)

    @property
    def slot_stride_bytes(self) -> int:
        # 4 KiB page-aligned per slot -> 51,515,392 B for Ora default
        return align_up(self.payload_nbytes, 4096)

    @property
    def total_shm_bytes(self) -> int:
        return HEADER_BYTES + self.ring_slots * self.slot_stride_bytes

    @property
    def conv_full_shape(self) -> tuple[int, ...]:
        return (self.num_layers,) + tuple(self.conv_layer_shape)

    @property
    def temp_full_shape(self) -> tuple[int, ...]:
        return (self.num_layers,) + tuple(self.temp_layer_shape)

    def chunk_layer_ranges(self) -> list[tuple[int, int]]:
        """Partition `num_layers` evenly across `num_chunks` contiguous ranges."""
        base = self.num_layers // self.num_chunks
        rem = self.num_layers % self.num_chunks
        out: list[tuple[int, int]] = []
        cur = 0
        for k in range(self.num_chunks):
            cnt = base + (1 if k < rem else 0)
            out.append((cur, cur + cnt))
            cur += cnt
        return out

    def chunk_byte_range(self, chunk_idx: int) -> tuple[int, int]:
        l0, l1 = self.chunk_layer_ranges()[chunk_idx]
        off = l0 * self.layer_stride_bytes
        nbytes = (l1 - l0) * self.layer_stride_bytes
        return off, nbytes

    @classmethod
    def from_mamba_pool(
        cls,
        mp: Any,
        idx: int = 0,
        *,
        num_chunks: int = DEFAULT_NUM_CHUNKS,
        ring_slots: int = DEFAULT_RING_SLOTS,
    ) -> "GdnTensorSpec":
        """Infer exact GDN spec from a live SGLang `MambaPool` object."""
        conv_list = mp.mamba_cache.conv
        if len(conv_list) != 1:
            raise ValueError(
                f"PinnedShmGdnRing expects single conv cache tensor, got {len(conv_list)}"
            )
        conv_slice = conv_list[0][:, idx]
        temp_slice = mp.mamba_cache.temporal[:, idx]
        num_layers = int(temp_slice.shape[0])
        if int(conv_slice.shape[0]) != num_layers:
            raise ValueError(
                f"Layer count mismatch: conv={tuple(conv_slice.shape)} vs temp={tuple(temp_slice.shape)}"
            )
        eff_chunks = min(int(num_chunks), num_layers)
        return cls(
            num_layers=num_layers,
            conv_layer_shape=tuple(int(d) for d in conv_slice.shape[1:]),
            conv_dtype=conv_slice.dtype,
            temp_layer_shape=tuple(int(d) for d in temp_slice.shape[1:]),
            temp_dtype=temp_slice.dtype,
            num_chunks=eff_chunks,
            ring_slots=ring_slots,
        )


ORA_GDN_SPEC_DEFAULT = GdnTensorSpec()


def get_configured_transport(env: dict[str, str] | None = None) -> str:
    src = env if env is not None else os.environ
    return select_transport(src.get("ORA_GDN_TRANSPORT", "ogdn1_file")).requested


def select_transport_mode(requested: str | None = None) -> dict[str, str]:
    return vars(select_transport(get_configured_transport() if requested is None else requested))


# Direct libcudart Bindings (cudaHostRegister + cudaMemcpyAsync)

CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2
CUDA_MEMCPY_DEVICE_TO_DEVICE = 3

CUDA_HOST_REGISTER_DEFAULT = 0x00
CUDA_HOST_REGISTER_PORTABLE = 0x01
CUDA_HOST_REGISTER_MAPPED = 0x02


class CudaRuntime:
    """Thin ctypes wrapper around `libcudart.so` for true pinned async DMA."""

    def __init__(self) -> None:
        self._lib = self._load_cudart()
        if self._lib is not None:
            self._bind()

    @staticmethod
    def _load_cudart():
        candidates = [
            "libcudart.so",
            "libcudart.so.13",
            "libcudart.so.12",
            "/usr/local/cuda/lib64/libcudart.so",
            "/usr/local/cuda-13.0/targets/x86_64-linux/lib/libcudart.so",
        ]
        torch_root = Path(torch.__file__).resolve().parent
        for rel in (
            "../nvidia/cuda_runtime/lib/libcudart.so.13",
            "../nvidia/cuda_runtime/lib/libcudart.so.12",
            "../nvidia/cuda_runtime/lib/libcudart.so",
        ):
            p = (torch_root / rel).resolve()
            if p.exists():
                candidates.insert(0, str(p))
        for name in candidates:
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
        return None

    def _bind(self) -> None:
        lib = self._lib
        lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        lib.cudaGetErrorString.restype = ctypes.c_char_p

        lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        lib.cudaHostRegister.restype = ctypes.c_int

        lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
        lib.cudaHostUnregister.restype = ctypes.c_int

        lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.cudaMemcpyAsync.restype = ctypes.c_int

        lib.cudaSetDevice.argtypes = [ctypes.c_int]
        lib.cudaSetDevice.restype = ctypes.c_int

    @property
    def available(self) -> bool:
        return self._lib is not None

    def error_string(self, code: int) -> str:
        if self._lib is None:
            return f"cuda_err_{code}"
        raw = self._lib.cudaGetErrorString(int(code))
        return raw.decode("utf-8", errors="replace") if raw else f"cuda_err_{code}"

    def _check(self, code: int, op: str) -> None:
        if int(code) != 0:
            raise RuntimeError(f"{op} failed: {self.error_string(code)} (code={code})")

    def host_register(self, ptr: int, size: int, flags: int) -> int:
        if self._lib is None:
            return -1
        return int(self._lib.cudaHostRegister(ctypes.c_void_p(ptr), ctypes.c_size_t(size), ctypes.c_uint(flags)))

    def host_unregister(self, ptr: int) -> int:
        if self._lib is None:
            return 0
        return int(self._lib.cudaHostUnregister(ctypes.c_void_p(ptr)))

    def memcpy_async(self, dst_ptr: int, src_ptr: int, nbytes: int, kind: int, stream_ptr: int) -> None:
        assert self._lib is not None
        code = self._lib.cudaMemcpyAsync(
            ctypes.c_void_p(dst_ptr),
            ctypes.c_void_p(src_ptr),
            ctypes.c_size_t(nbytes),
            ctypes.c_int(kind),
            ctypes.c_void_p(stream_ptr),
        )
        self._check(code, f"cudaMemcpyAsync(kind={kind}, nbytes={nbytes})")


_CUDART_SINGLETON: CudaRuntime | None = None


def get_cudart() -> CudaRuntime:
    global _CUDART_SINGLETON
    if _CUDART_SINGLETON is None:
        _CUDART_SINGLETON = CudaRuntime()
    return _CUDART_SINGLETON


# Fused Bit-Exact Triton Pack / Unpack Kernels (with CPU/PyTorch Fallback)

if _HAS_TRITON:

    @triton.jit
    def _pack_mamba_slot_u32_kernel(
        conv_ptr,
        temp_ptr,
        stage_ptr,
        conv_layer_stride_u32,
        temp_layer_stride_u32,
        stage_layer_stride_u32,
        stage_temp_off_u32,
        conv_u32,
        temp_u32,
        layer_start,
        BLOCK: tl.constexpr,
    ):
        rel_l = tl.program_id(0)
        blk = tl.program_id(1)
        layer_id = layer_start + rel_l
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        total_u32 = conv_u32 + temp_u32

        is_conv = offs < conv_u32
        is_temp = (offs >= conv_u32) & (offs < total_u32)

        c_src = conv_ptr + layer_id * conv_layer_stride_u32 + offs
        c_dst = stage_ptr + layer_id * stage_layer_stride_u32 + offs
        val_c = tl.load(c_src, mask=is_conv, other=0)
        tl.store(c_dst, val_c, mask=is_conv)

        t_offs = offs - conv_u32
        t_src = temp_ptr + layer_id * temp_layer_stride_u32 + t_offs
        t_dst = stage_ptr + layer_id * stage_layer_stride_u32 + stage_temp_off_u32 + t_offs
        val_t = tl.load(t_src, mask=is_temp, other=0)
        tl.store(t_dst, val_t, mask=is_temp)

    @triton.jit
    def _unpack_mamba_slot_u32_kernel(
        stage_ptr,
        conv_ptr,
        temp_ptr,
        conv_layer_stride_u32,
        temp_layer_stride_u32,
        stage_layer_stride_u32,
        stage_temp_off_u32,
        conv_u32,
        temp_u32,
        layer_start,
        BLOCK: tl.constexpr,
    ):
        rel_l = tl.program_id(0)
        blk = tl.program_id(1)
        layer_id = layer_start + rel_l
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        total_u32 = conv_u32 + temp_u32

        is_conv = offs < conv_u32
        is_temp = (offs >= conv_u32) & (offs < total_u32)

        c_src = stage_ptr + layer_id * stage_layer_stride_u32 + offs
        c_dst = conv_ptr + layer_id * conv_layer_stride_u32 + offs
        val_c = tl.load(c_src, mask=is_conv, other=0)
        tl.store(c_dst, val_c, mask=is_conv)

        t_offs = offs - conv_u32
        t_src = stage_ptr + layer_id * stage_layer_stride_u32 + stage_temp_off_u32 + t_offs
        t_dst = temp_ptr + layer_id * temp_layer_stride_u32 + t_offs
        val_t = tl.load(t_src, mask=is_temp, other=0)
        tl.store(t_dst, val_t, mask=is_temp)


def _can_use_triton_pack(conv_pool: torch.Tensor, temp_pool: torch.Tensor, spec: GdnTensorSpec) -> bool:
    if not (_HAS_TRITON and conv_pool.is_cuda and temp_pool.is_cuda):
        return False
    if spec.conv_layer_nbytes % 4 != 0 or spec.temp_layer_nbytes % 4 != 0:
        return False
    if spec.layer_stride_bytes % 4 != 0 or spec.conv_padded_nbytes % 4 != 0:
        return False
    if not (conv_pool.is_contiguous() and temp_pool.is_contiguous()):
        return False
    return True


def pack_mamba_slot_to_stage(
    conv_pool: torch.Tensor,
    temp_pool: torch.Tensor,
    idx: int,
    stage_u8: torch.Tensor,
    spec: GdnTensorSpec,
    *,
    layer_start: int = 0,
    layer_count: int | None = None,
) -> None:
    """Bit-exact gather of strided `conv_pool[:, idx]` + `temp_pool[:, idx]` into `stage_u8`."""
    l_cnt = spec.num_layers - layer_start if layer_count is None else int(layer_count)
    if l_cnt <= 0:
        return

    if _can_use_triton_pack(conv_pool, temp_pool, spec):
        conv_elem_b = conv_pool.element_size()
        temp_elem_b = temp_pool.element_size()
        conv_layer_stride_u32 = (int(conv_pool.stride(0)) * conv_elem_b) // 4
        temp_layer_stride_u32 = (int(temp_pool.stride(0)) * temp_elem_b) // 4
        conv_idx_off_b = int(conv_pool.stride(1)) * int(idx) * conv_elem_b
        temp_idx_off_b = int(temp_pool.stride(1)) * int(idx) * temp_elem_b
        conv_u32 = spec.conv_layer_nbytes // 4
        temp_u32 = spec.temp_layer_nbytes // 4
        stage_layer_stride_u32 = spec.layer_stride_bytes // 4
        stage_temp_off_u32 = spec.conv_padded_nbytes // 4

        conv_flat_u32 = conv_pool.view(torch.uint8).reshape(-1)[conv_idx_off_b:].view(torch.uint32)
        temp_flat_u32 = temp_pool.view(torch.uint8).reshape(-1)[temp_idx_off_b:].view(torch.uint32)
        stage_u32 = stage_u8.view(torch.uint32)

        BLOCK = 4096
        grid = (l_cnt, (conv_u32 + temp_u32 + BLOCK - 1) // BLOCK)
        _pack_mamba_slot_u32_kernel[grid](
            conv_flat_u32,
            temp_flat_u32,
            stage_u32,
            conv_layer_stride_u32,
            temp_layer_stride_u32,
            stage_layer_stride_u32,
            stage_temp_off_u32,
            conv_u32,
            temp_u32,
            layer_start,
            BLOCK=BLOCK,
            num_warps=8,
        )
        if spec.conv_padded_nbytes > spec.conv_layer_nbytes:
            for l in range(layer_start, layer_start + l_cnt):
                base = l * spec.layer_stride_bytes
                stage_u8[base + spec.conv_layer_nbytes : base + spec.conv_padded_nbytes].zero_()
        return

    for l in range(layer_start, layer_start + l_cnt):
        base = l * spec.layer_stride_bytes
        c_bytes = conv_pool[l, idx].contiguous().view(torch.uint8).reshape(-1)
        t_bytes = temp_pool[l, idx].contiguous().view(torch.uint8).reshape(-1)
        stage_u8[base : base + spec.conv_layer_nbytes].copy_(c_bytes)
        t_off = base + spec.conv_padded_nbytes
        stage_u8[t_off : t_off + spec.temp_layer_nbytes].copy_(t_bytes)


def unpack_stage_to_mamba_slot(
    stage_u8: torch.Tensor,
    conv_pool: torch.Tensor,
    temp_pool: torch.Tensor,
    idx: int,
    spec: GdnTensorSpec,
    *,
    layer_start: int = 0,
    layer_count: int | None = None,
) -> None:
    """Bit-exact scatter from contiguous `stage_u8` into strided `conv_pool[:, idx]` + `temp_pool[:, idx]`."""
    l_cnt = spec.num_layers - layer_start if layer_count is None else int(layer_count)
    if l_cnt <= 0:
        return

    if _can_use_triton_pack(conv_pool, temp_pool, spec):
        conv_elem_b = conv_pool.element_size()
        temp_elem_b = temp_pool.element_size()
        conv_layer_stride_u32 = (int(conv_pool.stride(0)) * conv_elem_b) // 4
        temp_layer_stride_u32 = (int(temp_pool.stride(0)) * temp_elem_b) // 4
        conv_idx_off_b = int(conv_pool.stride(1)) * int(idx) * conv_elem_b
        temp_idx_off_b = int(temp_pool.stride(1)) * int(idx) * temp_elem_b
        conv_u32 = spec.conv_layer_nbytes // 4
        temp_u32 = spec.temp_layer_nbytes // 4
        stage_layer_stride_u32 = spec.layer_stride_bytes // 4
        stage_temp_off_u32 = spec.conv_padded_nbytes // 4

        conv_flat_u32 = conv_pool.view(torch.uint8).reshape(-1)[conv_idx_off_b:].view(torch.uint32)
        temp_flat_u32 = temp_pool.view(torch.uint8).reshape(-1)[temp_idx_off_b:].view(torch.uint32)
        stage_u32 = stage_u8.view(torch.uint32)

        BLOCK = 4096
        grid = (l_cnt, (conv_u32 + temp_u32 + BLOCK - 1) // BLOCK)
        _unpack_mamba_slot_u32_kernel[grid](
            stage_u32,
            conv_flat_u32,
            temp_flat_u32,
            conv_layer_stride_u32,
            temp_layer_stride_u32,
            stage_layer_stride_u32,
            stage_temp_off_u32,
            conv_u32,
            temp_u32,
            layer_start,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return

    for l in range(layer_start, layer_start + l_cnt):
        base = l * spec.layer_stride_bytes
        c_view = stage_u8[base : base + spec.conv_layer_nbytes].view(spec.conv_dtype).view(spec.conv_layer_shape)
        t_off = base + spec.conv_padded_nbytes
        t_view = stage_u8[t_off : t_off + spec.temp_layer_nbytes].view(spec.temp_dtype).view(spec.temp_layer_shape)
        conv_pool[l, idx].copy_(c_view)
        temp_pool[l, idx].copy_(t_view)


# Background DMA Worker for Non-Blocking Actor Export

class _BackgroundDmaWorker:
    """Dedicated thread executing async D2H chunks off the Actor critical path."""

    def __init__(self, ring: "PinnedShmGdnRing") -> None:
        self._ring = ring
        self._q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._buf_done_events: list[threading.Event] = [threading.Event(), threading.Event()]
        for ev in self._buf_done_events:
            ev.set()
        self._slot_done_events: dict[int, threading.Event] = {}
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._in_flight = 0
        self._lock = threading.Lock()
        self._last_error: BaseException | None = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name=f"ora-gdn-dma-{os.getpid()}",
            daemon=True,
        )
        self._thread.start()

    def wait_slot(self, slot_id: int) -> None:
        ev = self._slot_done_events.get(int(slot_id))
        if ev is not None:
            ev.wait()
        if self._last_error is not None:
            err = self._last_error
            self._last_error = None
            raise err

    def wait_buf(self, buf_idx: int) -> None:
        self._buf_done_events[buf_idx].wait()
        if self._last_error is not None:
            err = self._last_error
            self._last_error = None
            raise err

    def submit(self, job: dict[str, Any]) -> None:
        buf_idx = int(job["buf_idx"])
        slot_id = int(job["slot_id"])
        self._buf_done_events[buf_idx].clear()
        s_ev = self._slot_done_events.get(slot_id)
        if s_ev is None:
            s_ev = threading.Event()
            self._slot_done_events[slot_id] = s_ev
        s_ev.clear()
        with self._lock:
            self._in_flight += 1
            self._idle_event.clear()
        self._q.put(job)

    def flush(self, timeout_s: float = 10.0) -> None:
        ok = self._idle_event.wait(timeout=timeout_s)
        if not ok:
            raise TimeoutError(f"Background DMA worker did not flush within {timeout_s}s")
        if self._last_error is not None:
            err = self._last_error
            self._last_error = None
            raise err

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._q.put(None)
        self._thread.join(timeout=5.0)

    def _run(self) -> None:
        ring = self._ring
        if ring.is_cuda:
            torch.cuda.set_device(ring.device)
        while True:
            job = self._q.get()
            if job is None:
                break
            buf_idx = int(job["buf_idx"])
            try:
                ring._execute_d2h_job(job)
            except BaseException as exc:  # pragma: no cover
                self._last_error = exc
            finally:
                self._buf_done_events[buf_idx].set()
                s_ev = self._slot_done_events.get(int(job["slot_id"]))
                if s_ev is not None:
                    s_ev.set()
                with self._lock:
                    self._in_flight -= 1
                    if self._in_flight == 0:
                        self._idle_event.set()


# Primary Transport: Pre-Allocated 4-Slot Pinned POSIX /dev/shm Ring

class PinnedShmGdnRing:
    """Host-pinned ring supporting synchronous, background and pipelined transfers."""

    def __init__(
        self,
        shm_path: str | Path,
        *,
        spec: GdnTensorSpec = ORA_GDN_SPEC_DEFAULT,
        role: str = "actor",
        device: torch.device | str | int | None = None,
        create: bool = True,
        unlink_on_close: bool = False,
        register_cuda_host: bool = True,
    ) -> None:
        if role not in ("actor", "thinker", "both"):
            raise ValueError(f"role must be actor|thinker|both, got {role!r}")

        self.shm_path = Path(shm_path)
        self.spec = spec
        self.role = role
        self.unlink_on_close = bool(unlink_on_close)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.is_cuda = self.device.type == "cuda"
        self.closed = False
        self._lock = threading.RLock()

        # Open / create backing POSIX shared-memory file
        self.shm_path.parent.mkdir(parents=True, exist_ok=True)
        total_bytes = spec.total_shm_bytes
        flags = os.O_RDWR | (os.O_CREAT if create else 0)
        self._fd = os.open(str(self.shm_path), flags, 0o600)
        try:
            st = os.fstat(self._fd)
            need_init = create and (st.st_size < total_bytes)
            if st.st_size < total_bytes:
                os.ftruncate(self._fd, total_bytes)
            self._mm = mmap.mmap(self._fd, total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        except Exception:
            os.close(self._fd)
            raise

        # First-touch fault-in so pages are backed on the local NUMA node BEFORE cudaHostRegister
        if need_init:
            self._first_touch_fault_in(total_bytes)
            self._write_global_header()
        else:
            magic = struct.unpack_from("<I", self._mm, GLOBAL_HEADER_OFFSET)[0]
            if magic == 0 and create:
                self._first_touch_fault_in(total_bytes)
                self._write_global_header()
            else:
                self._validate_global_header()

        # Raw virtual address of mmap region (avoid holding persistent ctypes view on self._mm)
        self._base_ptr = self._compute_mmap_base_ptr(self._mm)

        # Pin /dev/shm mapping with cudaHostRegister for true zero-copy PCIe DMA
        self.is_pinned_registered = False
        self.pin_mode = "cpu_unpinned"
        self._bounce_host_u8: torch.Tensor | None = None
        self._cudart = get_cudart() if self.is_cuda else None

        if self.is_cuda:
            with torch.cuda.device(self.device):
                if register_cuda_host and self._cudart is not None and self._cudart.available:
                    rc = self._cudart.host_register(self._base_ptr, total_bytes, CUDA_HOST_REGISTER_PORTABLE)
                    if rc == 0:
                        self.is_pinned_registered = True
                        self.pin_mode = "cudaHostRegister_portable"
                    else:
                        rc2 = self._cudart.host_register(self._base_ptr, total_bytes, CUDA_HOST_REGISTER_DEFAULT)
                        if rc2 == 0:
                            self.is_pinned_registered = True
                            self.pin_mode = "cudaHostRegister_default"
                        else:
                            self.pin_mode = f"pinned_bounce_fallback(rc={rc},{rc2})"
                            self._bounce_host_u8 = torch.empty(
                                (spec.payload_nbytes,), dtype=torch.uint8, pin_memory=True
                            )
                else:
                    self.pin_mode = "pinned_bounce_no_register"
                    self._bounce_host_u8 = torch.empty(
                        (spec.payload_nbytes,), dtype=torch.uint8, pin_memory=True
                    )

                # Allocate staging buffers only for the transfers this role performs.
                self._stage_gpu_export: list[torch.Tensor] | None = (
                    [
                        torch.zeros((spec.payload_nbytes,), dtype=torch.uint8, device=self.device),
                        torch.zeros((spec.payload_nbytes,), dtype=torch.uint8, device=self.device),
                    ]
                    if role in ("actor", "both")
                    else None
                )
                self._stage_gpu_import: torch.Tensor | None = (
                    torch.zeros((spec.payload_nbytes,), dtype=torch.uint8, device=self.device)
                    if role in ("thinker", "both")
                    else None
                )
                self.copy_stream_export = (
                    torch.cuda.Stream(device=self.device, priority=-1) if role in ("actor", "both") else None
                )
                self.copy_stream_import = (
                    torch.cuda.Stream(device=self.device, priority=-1) if role in ("thinker", "both") else None
                )
                self._ev_compute_done = torch.cuda.Event(enable_timing=False)
                self._ev_pack_done = [
                    torch.cuda.Event(enable_timing=False),
                    torch.cuda.Event(enable_timing=False),
                ]
                self._ev_chunk_d2h = [
                    torch.cuda.Event(enable_timing=False) for _ in range(spec.num_chunks)
                ]
                self._ev_h2d_done = torch.cuda.Event(enable_timing=False)
                self._ev_slot_h2d_done = [
                    torch.cuda.Event(enable_timing=False) for _ in range(spec.ring_slots)
                ]
        else:
            self._stage_cpu_export: list[torch.Tensor] | None = (
                [
                    torch.zeros((spec.payload_nbytes,), dtype=torch.uint8),
                    torch.zeros((spec.payload_nbytes,), dtype=torch.uint8),
                ]
                if role in ("actor", "both")
                else None
            )
            self._stage_cpu_import: torch.Tensor | None = (
                torch.zeros((spec.payload_nbytes,), dtype=torch.uint8)
                if role in ("thinker", "both")
                else None
            )
            self.copy_stream_export = None
            self.copy_stream_import = None
            self._ev_slot_h2d_done = [None for _ in range(spec.ring_slots)]

        self._slot_async_lease: dict[int, bool] = {}

        self._chunk_ranges = spec.chunk_layer_ranges()
        self._chunk_byte_ranges = [spec.chunk_byte_range(k) for k in range(spec.num_chunks)]
        self._all_chunks_mask = (1 << spec.num_chunks) - 1
        self._chunk_hash_per_slot = (HEADER_BYTES - CHUNK_HASH_BASE_OFFSET) // (spec.ring_slots * 8)
        self._supports_chunk_checksums = spec.num_chunks <= self._chunk_hash_per_slot

        self.lifecycle_history: list[tuple[int, SlotState, SlotState]] = []
        self._record_history = False
        self._bg_worker: _BackgroundDmaWorker | None = None

        atexit.register(self._atexit_close)

    # Memory & Header Helpers

    @property
    def allocated_stage_bytes(self) -> int:
        total = 0
        if self.is_cuda:
            if self._stage_gpu_export is not None:
                total += sum(t.numel() * t.element_size() for t in self._stage_gpu_export)
            if self._stage_gpu_import is not None:
                total += self._stage_gpu_import.numel() * self._stage_gpu_import.element_size()
        else:
            if self._stage_cpu_export is not None:
                total += sum(t.numel() * t.element_size() for t in self._stage_cpu_export)
            if self._stage_cpu_import is not None:
                total += self._stage_cpu_import.numel() * self._stage_cpu_import.element_size()
        return total

    def _ensure_export_stage(self) -> list[torch.Tensor]:
        if self.is_cuda:
            if self._stage_gpu_export is None:
                with torch.cuda.device(self.device):
                    self._stage_gpu_export = [
                        torch.zeros((self.spec.payload_nbytes,), dtype=torch.uint8, device=self.device),
                        torch.zeros((self.spec.payload_nbytes,), dtype=torch.uint8, device=self.device),
                    ]
                    if self.copy_stream_export is None:
                        self.copy_stream_export = torch.cuda.Stream(device=self.device, priority=-1)
            return self._stage_gpu_export
        if self._stage_cpu_export is None:
            self._stage_cpu_export = [
                torch.zeros((self.spec.payload_nbytes,), dtype=torch.uint8),
                torch.zeros((self.spec.payload_nbytes,), dtype=torch.uint8),
            ]
        return self._stage_cpu_export

    def _ensure_import_stage(self) -> torch.Tensor:
        if self.is_cuda:
            if self._stage_gpu_import is None:
                with torch.cuda.device(self.device):
                    self._stage_gpu_import = torch.empty(
                        (self.spec.payload_nbytes,), dtype=torch.uint8, device=self.device
                    )
                    if self.copy_stream_import is None:
                        self.copy_stream_import = torch.cuda.Stream(device=self.device, priority=-1)
            return self._stage_gpu_import
        if self._stage_cpu_import is None:
            self._stage_cpu_import = torch.zeros((self.spec.payload_nbytes,), dtype=torch.uint8)
        return self._stage_cpu_import

    def _compute_slot_payload_hash64(self, slot_id: int) -> int:
        return self._compute_shm_range_hash64(slot_id, 0, self.spec.payload_nbytes)

    def _compute_shm_range_hash64(self, slot_id: int, byte_off: int, nbytes: int) -> int:
        off = self._slot_payload_offset(slot_id) + int(byte_off)
        end = off + int(nbytes)
        mv = memoryview(self._mm)[off:end]
        try:
            digest = hashlib.sha256(mv).digest()
        finally:
            mv.release()
        return int.from_bytes(digest[:8], "little", signed=False)

    @staticmethod
    def _compute_stage_range_hash64(stage_buf: torch.Tensor, byte_off: int, nbytes: int) -> int:
        """Hash a private CPU staging slice directly (zero TOCTOU, hot cache lines)."""
        mv = memoryview(stage_buf.numpy())[int(byte_off) : int(byte_off) + int(nbytes)]
        try:
            digest = hashlib.sha256(mv).digest()
        finally:
            mv.release()
        return int.from_bytes(digest[:8], "little", signed=False)

    @staticmethod
    def _combine_chunk_hashes64(chunk_hashes: list[int]) -> int:
        packed = struct.pack(f"<{len(chunk_hashes)}Q", *chunk_hashes)
        digest = hashlib.sha256(packed).digest()
        return int.from_bytes(digest[:8], "little", signed=False)

    def _chunk_hash_offset(self, slot_id: int, chunk_idx: int) -> int:
        return CHUNK_HASH_BASE_OFFSET + (int(slot_id) * self.spec.num_chunks + int(chunk_idx)) * 8

    def _write_chunk_hash64(self, slot_id: int, chunk_idx: int, val: int) -> None:
        struct.pack_into("<Q", self._mm, self._chunk_hash_offset(slot_id, chunk_idx), int(val) & 0xFFFFFFFFFFFFFFFF)

    def _read_chunk_hash64(self, slot_id: int, chunk_idx: int) -> int:
        return int(struct.unpack_from("<Q", self._mm, self._chunk_hash_offset(slot_id, chunk_idx))[0])

    def _write_writer_timings_us(self, slot_id: int, copy_us: int, hash_us: int) -> None:
        off = SLOT_TIMING_BASE_OFFSET + int(slot_id) * SLOT_TIMING_STRIDE
        struct.pack_into("<2I", self._mm, off, int(copy_us) & 0xFFFFFFFF, int(hash_us) & 0xFFFFFFFF)

    def _read_writer_timings_ms(self, slot_id: int) -> tuple[float, float]:
        off = SLOT_TIMING_BASE_OFFSET + int(slot_id) * SLOT_TIMING_STRIDE
        copy_us, hash_us = struct.unpack_from("<2I", self._mm, off)
        return copy_us * 1e-3, hash_us * 1e-3

    @staticmethod
    def _compute_mmap_base_ptr(mm: mmap.mmap) -> int:
        c_view = ctypes.c_char.from_buffer(mm, 0)
        ptr = ctypes.addressof(c_view)
        del c_view
        return int(ptr)

    def _first_touch_fault_in(self, total_bytes: int) -> None:
        page = 4096
        zero_page = b"\x00" * min(page, HEADER_BYTES)
        self._mm[0:len(zero_page)] = zero_page
        mv = memoryview(self._mm)
        try:
            mv[0:total_bytes:page] = bytes((total_bytes + page - 1) // page)
        finally:
            mv.release()

    def _write_global_header(self) -> None:
        s = self.spec
        _GLOBAL_HDR_STRUCT.pack_into(
            self._mm,
            GLOBAL_HEADER_OFFSET,
            GDN_RING_MAGIC,
            GDN_RING_VERSION,
            s.ring_slots,
            s.slot_stride_bytes,
            s.payload_nbytes,
            s.num_layers,
            s.num_chunks,
            s.conv_layer_nbytes,
            s.temp_layer_nbytes,
            s.layer_stride_bytes,
            s.conv_padded_nbytes,
            1,  # transport_mode = 1 (pinned_shm)
        )

    def _validate_global_header(self) -> None:
        vals = _GLOBAL_HDR_STRUCT.unpack_from(self._mm, GLOBAL_HEADER_OFFSET)
        magic, ver, rslots, sstride, pbytes, nlayers, nchunks = vals[:7]
        if magic != GDN_RING_MAGIC or ver != GDN_RING_VERSION:
            raise ValueError(
                f"Corrupt GDN ring header at {self.shm_path}: magic={magic:#x} ver={ver}"
            )
        s = self.spec
        if (
            rslots != s.ring_slots
            or sstride != s.slot_stride_bytes
            or pbytes != s.payload_nbytes
            or nlayers != s.num_layers
            or nchunks != s.num_chunks
        ):
            raise ValueError(
                f"GDN ring spec mismatch at {self.shm_path}: "
                f"shm=({rslots},{sstride},{pbytes},{nlayers},{nchunks}) vs "
                f"local=({s.ring_slots},{s.slot_stride_bytes},{s.payload_nbytes},{s.num_layers},{s.num_chunks})"
            )

    def _slot_desc_offset(self, slot_id: int) -> int:
        return SLOT_DESC_BASE_OFFSET + int(slot_id) * SLOT_DESC_STRIDE

    def _slot_payload_offset(self, slot_id: int) -> int:
        return HEADER_BYTES + int(slot_id) * self.spec.slot_stride_bytes

    def _slot_payload_ptr(self, slot_id: int) -> int:
        return self._base_ptr + self._slot_payload_offset(slot_id)

    def _read_u32(self, slot_id: int, field_off: int) -> int:
        return int(struct.unpack_from("<I", self._mm, self._slot_desc_offset(slot_id) + field_off)[0])

    def _write_u32(self, slot_id: int, field_off: int, val: int) -> None:
        struct.pack_into("<I", self._mm, self._slot_desc_offset(slot_id) + field_off, int(val) & 0xFFFFFFFF)

    def _read_u64(self, slot_id: int, field_off: int) -> int:
        return int(struct.unpack_from("<Q", self._mm, self._slot_desc_offset(slot_id) + field_off)[0])

    def _write_u64(self, slot_id: int, field_off: int, val: int) -> None:
        struct.pack_into("<Q", self._mm, self._slot_desc_offset(slot_id) + field_off, int(val) & 0xFFFFFFFFFFFFFFFF)

    def read_slot_descriptor(self, slot_id: int) -> dict[str, Any]:
        vals = _SLOT_DESC_STRUCT.unpack_from(self._mm, self._slot_desc_offset(slot_id))
        w_state = SlotState(vals[9])
        r_state = vals[10]
        return {
            "slot_id": int(slot_id),
            "seq": int(vals[0]),
            "source_seq": int(vals[1]),
            "generation": int(vals[2]),
            "episode_hash64": int(vals[3]),
            "session_hash64": int(vals[4]),
            "export_start_ns": int(vals[5]),
            "export_done_ns": int(vals[6]),
            "import_start_ns": int(vals[7]),
            "import_done_ns": int(vals[8]),
            "writer_state": w_state,
            "reader_state": int(r_state),
            "lifecycle_state": self.get_slot_state(slot_id),
            "chunks_ready": int(vals[11]),
            "chunks_h2d_done": int(vals[12]),
            "chunk_idx": int(vals[13]),
            "gdn_mode": INT_TO_GDN_MODE.get(int(vals[14]), "unknown"),
            "epoch": int(vals[15]),
            "flags": int(vals[16]),
            "conv_norm": float(vals[17]),
            "temp_norm": float(vals[18]),
            "writer_pid": int(vals[19]),
            "reader_epoch": int(vals[20]),
            "payload_hash64": int(vals[21]),
        }

    _READER_RELEASED = 6  # Reader-owned sentinel -> unified state is FREE without writer-word race

    def get_slot_state(self, slot_id: int) -> SlotState:
        """Derive unified FSM state from strictly disjoint writer/reader state words (zero write-write races)."""
        r_state = self._read_u32(slot_id, _OFF_READER_STATE)
        r_epoch = self._read_u32(slot_id, _OFF_READER_EPOCH)
        w_state = self._read_u32(slot_id, _OFF_WRITER_STATE)
        w_epoch = self._read_u32(slot_id, _OFF_EPOCH)
        if r_state == int(SlotState.COPYING_H2D):
            return SlotState.COPYING_H2D
        if w_state in (int(SlotState.SNAPSHOTTING), int(SlotState.COPYING_D2H)):
            return SlotState(w_state)
        if w_epoch > 0 and r_epoch == w_epoch:
            if r_state == int(SlotState.IMPORTED):
                return SlotState.IMPORTED
            if r_state == self._READER_RELEASED and w_state in (int(SlotState.HOST_READY), int(SlotState.FREE)):
                return SlotState.FREE
        return SlotState(w_state)

    def _record_transition(self, slot_id: int, prev: SlotState, nxt: SlotState) -> None:
        if nxt not in VALID_SLOT_TRANSITIONS.get(prev, set()) and prev != nxt:
            raise RuntimeError(
                f"Illegal GDN ring slot {slot_id} FSM transition: {prev.name} -> {nxt.name}"
            )
        if self._record_history:
            self.lifecycle_history.append((int(slot_id), prev, nxt))

    # Low-Level DMA Primitives (Direct Pinned DMA or Bounce Fallback)

    def _d2h_range(self, slot_id: int, stage_buf: torch.Tensor, byte_off: int, nbytes: int) -> None:
        if self.is_cuda:
            stream_ptr = int(self.copy_stream_export.cuda_stream)
            src_ptr = int(stage_buf.data_ptr()) + byte_off
            if self.is_pinned_registered and self._cudart is not None:
                dst_ptr = self._slot_payload_ptr(slot_id) + byte_off
                self._cudart.memcpy_async(dst_ptr, src_ptr, nbytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream_ptr)
            else:
                assert self._bounce_host_u8 is not None and self._cudart is not None
                bounce_ptr = int(self._bounce_host_u8.data_ptr()) + byte_off
                self._cudart.memcpy_async(bounce_ptr, src_ptr, nbytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream_ptr)
                self.copy_stream_export.synchronize()
                ctypes.memmove(self._slot_payload_ptr(slot_id) + byte_off, bounce_ptr, nbytes)
        else:
            shm_off = self._slot_payload_offset(slot_id) + byte_off
            ctypes.memmove(
                self._base_ptr + shm_off,
                int(stage_buf.data_ptr()) + byte_off,
                nbytes,
            )

    def _h2d_range(self, slot_id: int, stage_buf: torch.Tensor, byte_off: int, nbytes: int) -> None:
        if self.is_cuda:
            stream_ptr = int(self.copy_stream_import.cuda_stream)
            dst_ptr = int(stage_buf.data_ptr()) + byte_off
            if self.is_pinned_registered and self._cudart is not None:
                src_ptr = self._slot_payload_ptr(slot_id) + byte_off
                self._cudart.memcpy_async(dst_ptr, src_ptr, nbytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream_ptr)
            else:
                assert self._bounce_host_u8 is not None and self._cudart is not None
                bounce_ptr = int(self._bounce_host_u8.data_ptr()) + byte_off
                ctypes.memmove(bounce_ptr, self._slot_payload_ptr(slot_id) + byte_off, nbytes)
                self._cudart.memcpy_async(dst_ptr, bounce_ptr, nbytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream_ptr)
        else:
            shm_off = self._slot_payload_offset(slot_id) + byte_off
            ctypes.memmove(
                int(stage_buf.data_ptr()) + byte_off,
                self._base_ptr + shm_off,
                nbytes,
            )

    # Background Worker Execution

    def _ensure_bg_worker(self) -> _BackgroundDmaWorker:
        if self._bg_worker is None:
            self._bg_worker = _BackgroundDmaWorker(self)
        return self._bg_worker

    def flush_nonblocking(self, timeout_s: float = 10.0) -> None:
        if self._bg_worker is not None:
            self._bg_worker.flush(timeout_s=timeout_s)

    def _execute_d2h_job(self, job: dict[str, Any]) -> None:
        slot_id = int(job["slot_id"])
        buf_idx = int(job["buf_idx"])
        pipelined = bool(job["pipelined"])
        verify_checksum = bool(job.get("verify_checksum", False))
        use_chunk_checksums = bool(verify_checksum and pipelined and self._supports_chunk_checksums)
        stage_buf = self._ensure_export_stage()[buf_idx]

        writer_copy_ns = 0
        writer_hash_ns = 0
        chunk_hashes: list[int] = []

        if self.is_cuda:
            with torch.cuda.device(self.device):
                ev_pack = job["ev_pack"]
                self.copy_stream_export.wait_event(ev_pack)
                if pipelined:
                    t_c0 = time.monotonic_ns()
                    for k, (off, nbytes) in enumerate(self._chunk_byte_ranges):
                        self._d2h_range(slot_id, stage_buf, off, nbytes)
                        self._ev_chunk_d2h[k].record(self.copy_stream_export)
                    writer_copy_ns += time.monotonic_ns() - t_c0
                    mask = 0
                    for k, (off, nbytes) in enumerate(self._chunk_byte_ranges):
                        t_w0 = time.monotonic_ns()
                        self._ev_chunk_d2h[k].synchronize()
                        writer_copy_ns += time.monotonic_ns() - t_w0
                        if use_chunk_checksums:
                            t_h0 = time.monotonic_ns()
                            h_k = self._compute_shm_range_hash64(slot_id, off, nbytes)
                            writer_hash_ns += time.monotonic_ns() - t_h0
                            self._write_chunk_hash64(slot_id, k, h_k)
                            chunk_hashes.append(h_k)
                        mask |= 1 << k
                        self._write_u32(slot_id, _OFF_CHUNKS_READY, mask)
                else:
                    t_c0 = time.monotonic_ns()
                    self._d2h_range(slot_id, stage_buf, 0, self.spec.payload_nbytes)
                    self.copy_stream_export.synchronize()
                    writer_copy_ns += time.monotonic_ns() - t_c0
                    self._write_u32(slot_id, _OFF_CHUNKS_READY, self._all_chunks_mask)
        else:
            if pipelined:
                mask = 0
                for k, (off, nbytes) in enumerate(self._chunk_byte_ranges):
                    t_c0 = time.monotonic_ns()
                    self._d2h_range(slot_id, stage_buf, off, nbytes)
                    writer_copy_ns += time.monotonic_ns() - t_c0
                    if use_chunk_checksums:
                        t_h0 = time.monotonic_ns()
                        h_k = self._compute_shm_range_hash64(slot_id, off, nbytes)
                        writer_hash_ns += time.monotonic_ns() - t_h0
                        self._write_chunk_hash64(slot_id, k, h_k)
                        chunk_hashes.append(h_k)
                    mask |= 1 << k
                    self._write_u32(slot_id, _OFF_CHUNKS_READY, mask)
            else:
                t_c0 = time.monotonic_ns()
                self._d2h_range(slot_id, stage_buf, 0, self.spec.payload_nbytes)
                writer_copy_ns += time.monotonic_ns() - t_c0
                self._write_u32(slot_id, _OFF_CHUNKS_READY, self._all_chunks_mask)

        if use_chunk_checksums:
            t_h0 = time.monotonic_ns()
            root_hash = self._combine_chunk_hashes64(chunk_hashes)
            writer_hash_ns += time.monotonic_ns() - t_h0
            self._write_u64(slot_id, _OFF_PAYLOAD_HASH64, root_hash)
            self._write_u32(slot_id, _OFF_FLAGS, _FLAG_HAS_CHECKSUM | _FLAG_HAS_CHUNK_CHECKSUMS)
        elif verify_checksum:
            t_h0 = time.monotonic_ns()
            full_hash = self._compute_slot_payload_hash64(slot_id)
            writer_hash_ns += time.monotonic_ns() - t_h0
            self._write_u64(slot_id, _OFF_PAYLOAD_HASH64, full_hash)
            self._write_u32(slot_id, _OFF_FLAGS, _FLAG_HAS_CHECKSUM)
        self._write_writer_timings_us(slot_id, writer_copy_ns // 1000, writer_hash_ns // 1000)
        done_ns = time.monotonic_ns()
        self._write_u64(slot_id, _OFF_EXPORT_DONE_NS, done_ns)
        prev = self.get_slot_state(slot_id)
        self._write_u32(slot_id, _OFF_WRITER_STATE, int(SlotState.HOST_READY))
        if prev == SlotState.COPYING_D2H:
            self._record_transition(slot_id, prev, SlotState.HOST_READY)

    # Actor Export API (sync, background and pipelined)

    def _prepare_slot_for_write(
        self,
        slot_id: int,
        *,
        seq: int,
        source_seq: int,
        generation: int,
        episode_id: str,
        session_id: str,
        chunk_idx: int,
        gdn_mode: str,
        start_ns: int,
        conv_norm: float,
        temp_norm: float,
        chunk_checksums: bool = False,
        wait_free_timeout_ms: float = 500.0,
    ) -> None:
        deadline = time.perf_counter() + wait_free_timeout_ms * 1e-3
        while self._read_u32(slot_id, _OFF_READER_STATE) == int(SlotState.COPYING_H2D):
            if time.perf_counter() > deadline:
                raise TimeoutError(
                    f"Slot {slot_id} remained in COPYING_H2D for > {wait_free_timeout_ms}ms"
                )
            time.sleep(0.00005)

        prev_state = self.get_slot_state(slot_id)
        if prev_state == SlotState.IMPORTED:
            # Writer NEVER touches reader-owned _OFF_READER_STATE; advancing seq invalidates stale reader state.
            self._record_transition(slot_id, SlotState.IMPORTED, SlotState.FREE)
            prev_state = SlotState.FREE

        self._write_u32(slot_id, _OFF_WRITER_STATE, int(SlotState.SNAPSHOTTING))
        _next_ep = (self._read_u32(slot_id, _OFF_EPOCH) + 1) & 0xFFFFFFFF
        self._write_u32(slot_id, _OFF_EPOCH, 1 if _next_ep == 0 else _next_ep)
        self._record_transition(slot_id, prev_state, SlotState.SNAPSHOTTING)

        # Clear chunk flags and per-chunk digests before publishing the sequence to prevent stale reads.
        self._write_u32(slot_id, _OFF_CHUNKS_READY, 0)
        self._write_u32(slot_id, _OFF_CHUNKS_H2D_DONE, 0)
        self._write_u64(slot_id, _OFF_SOURCE_SEQ, int(source_seq))
        self._write_u64(slot_id, _OFF_GENERATION, int(generation))
        self._write_u64(slot_id, _OFF_EPISODE_HASH, hash64(episode_id))
        self._write_u64(slot_id, _OFF_SESSION_HASH, hash64(session_id))
        self._write_u64(slot_id, _OFF_EXPORT_START_NS, int(start_ns))
        self._write_u64(slot_id, _OFF_EXPORT_DONE_NS, 0)
        self._write_u32(slot_id, _OFF_CHUNK_IDX, int(chunk_idx))
        self._write_u32(slot_id, _OFF_GDN_MODE, GDN_MODE_TO_INT.get(str(gdn_mode), 1))
        self._write_u32(slot_id, _OFF_FLAGS, _FLAG_HAS_CHUNK_CHECKSUMS if chunk_checksums else 0)
        self._write_u64(slot_id, _OFF_PAYLOAD_HASH64, 0)
        self._write_writer_timings_us(slot_id, 0, 0)
        if self._supports_chunk_checksums:
            for k in range(self.spec.num_chunks):
                self._write_chunk_hash64(slot_id, k, 0)
        struct.pack_into(
            "<2f",
            self._mm,
            self._slot_desc_offset(slot_id) + _OFF_CONV_NORM,
            float(conv_norm),
            float(temp_norm),
        )
        self._write_u32(slot_id, _OFF_WRITER_PID, os.getpid() & 0xFFFFFFFF)
        self._write_u64(slot_id, _OFF_SEQ, int(seq))

    # Export a MambaPool slot and return Actor stall and transfer timings.
    def export_slot(
        self,
        mp: Any,
        idx: int,
        *,
        sid: str,
        seq: int,
        episode_id: str = "",
        generation: int = 0,
        chunk_idx: int = 0,
        source_seq: int | None = None,
        gdn_mode: str = "correct",
        pipelined: bool = True,
        nonblocking: bool = False,
        compute_norms: bool = False,
        verify_checksum: bool = False,
    ) -> dict[str, Any]:
        if self.closed:
            raise RuntimeError("PinnedShmGdnRing is closed")

        t0 = time.perf_counter()
        start_ns = time.monotonic_ns()
        slot_id = int(seq) % self.spec.ring_slots
        src_seq = int(seq if source_seq is None else source_seq)

        conv_pool = mp.mamba_cache.conv[0]
        temp_pool = mp.mamba_cache.temporal

        c_norm, t_norm = 0.0, 0.0
        if compute_norms:
            c_norm = float(torch.linalg.norm(conv_pool[:, idx].detach().float()).item())
            t_norm = float(torch.linalg.norm(temp_pool[:, idx].detach().float()).item())

        use_chunk_checksums = bool(verify_checksum and pipelined and self._supports_chunk_checksums)

        if nonblocking:
            worker = self._ensure_bg_worker()
            buf_idx = int(seq) & 1
            worker.wait_buf(buf_idx)
            worker.wait_slot(slot_id)

            self._prepare_slot_for_write(
                slot_id,
                seq=seq,
                source_seq=src_seq,
                generation=generation,
                episode_id=episode_id,
                session_id=sid,
                chunk_idx=chunk_idx,
                gdn_mode=gdn_mode,
                start_ns=start_ns,
                conv_norm=c_norm,
                temp_norm=t_norm,
                chunk_checksums=use_chunk_checksums,
            )

            # Pack on the Actor stream before the next turn can overwrite the state.
            t_p0 = time.monotonic_ns()
            if self.is_cuda:
                with torch.cuda.device(self.device):
                    stage_buf = self._ensure_export_stage()[buf_idx]
                    pack_mamba_slot_to_stage(conv_pool, temp_pool, idx, stage_buf, self.spec)
                    ev_pack = self._ev_pack_done[buf_idx]
                    ev_pack.record(torch.cuda.current_stream(self.device))
            else:
                stage_buf = self._ensure_export_stage()[buf_idx]
                pack_mamba_slot_to_stage(conv_pool, temp_pool, idx, stage_buf, self.spec)
                ev_pack = None
            writer_pack_ns = time.monotonic_ns() - t_p0

            self._write_u32(slot_id, _OFF_WRITER_STATE, int(SlotState.COPYING_D2H))
            self._record_transition(slot_id, SlotState.SNAPSHOTTING, SlotState.COPYING_D2H)

            worker.submit(
                {
                    "slot_id": slot_id,
                    "buf_idx": buf_idx,
                    "ev_pack": ev_pack,
                    "pipelined": pipelined,
                    "verify_checksum": bool(verify_checksum),
                }
            )
            actor_stall_ms = (time.perf_counter() - t0) * 1e3
            return {
                "type": "gdn_exported",
                "ok": True,
                "sid": str(sid),
                "episode_id": str(episode_id),
                "generation": int(generation),
                "seq": int(seq),
                "source_seq": src_seq,
                "gdn_mode": str(gdn_mode),
                "slot_id": slot_id,
                "export_ms": round(actor_stall_ms, 4),
                "actor_stall_ms": round(actor_stall_ms, 4),
                "writer_pack_ms": round(writer_pack_ns * 1e-6, 4),
                "writer_copy_ms": 0.0,
                "writer_hash_ms": 0.0,
                "chunk_checksums": use_chunk_checksums,
                "export_start_ns": start_ns,
                "nonblocking": True,
                "pipelined": bool(pipelined),
                "transport": "pinned_shm",
                "pin_mode": self.pin_mode,
                "temp_norm": t_norm,
                "conv_norm": c_norm,
                "path": str(self.shm_path),
                "error": None,
            }

        # Synchronous export (whole-buffer or chunk-hashed pipelined)
        self._prepare_slot_for_write(
            slot_id,
            seq=seq,
            source_seq=src_seq,
            generation=generation,
            episode_id=episode_id,
            session_id=sid,
            chunk_idx=chunk_idx,
            gdn_mode=gdn_mode,
            start_ns=start_ns,
            conv_norm=c_norm,
            temp_norm=t_norm,
            chunk_checksums=use_chunk_checksums,
        )

        writer_pack_ns = 0
        writer_copy_ns = 0
        writer_hash_ns = 0
        chunk_hashes: list[int] = []

        if self.is_cuda:
            with torch.cuda.device(self.device):
                stage_buf = self._ensure_export_stage()[0]
                cur_stream = torch.cuda.current_stream(self.device)
                self._ev_compute_done.record(cur_stream)
                self.copy_stream_export.wait_event(self._ev_compute_done)

                self._write_u32(slot_id, _OFF_WRITER_STATE, int(SlotState.COPYING_D2H))
                self._record_transition(slot_id, SlotState.SNAPSHOTTING, SlotState.COPYING_D2H)

                with torch.cuda.stream(self.copy_stream_export):
                    if pipelined:
                        for k, (l0, l1) in enumerate(self._chunk_ranges):
                            t_p0 = time.monotonic_ns()
                            pack_mamba_slot_to_stage(
                                conv_pool, temp_pool, idx, stage_buf, self.spec,
                                layer_start=l0, layer_count=l1 - l0,
                            )
                            writer_pack_ns += time.monotonic_ns() - t_p0
                            off, nbytes = self._chunk_byte_ranges[k]
                            t_c0 = time.monotonic_ns()
                            self._d2h_range(slot_id, stage_buf, off, nbytes)
                            self._ev_chunk_d2h[k].record(self.copy_stream_export)
                            writer_copy_ns += time.monotonic_ns() - t_c0
                    else:
                        t_p0 = time.monotonic_ns()
                        pack_mamba_slot_to_stage(conv_pool, temp_pool, idx, stage_buf, self.spec)
                        writer_pack_ns += time.monotonic_ns() - t_p0
                        t_c0 = time.monotonic_ns()
                        self._d2h_range(slot_id, stage_buf, 0, self.spec.payload_nbytes)
                        writer_copy_ns += time.monotonic_ns() - t_c0

                if pipelined:
                    mask = 0
                    for k, (off, nbytes) in enumerate(self._chunk_byte_ranges):
                        t_w0 = time.monotonic_ns()
                        self._ev_chunk_d2h[k].synchronize()
                        writer_copy_ns += time.monotonic_ns() - t_w0
                        if use_chunk_checksums:
                            t_h0 = time.monotonic_ns()
                            h_k = self._compute_shm_range_hash64(slot_id, off, nbytes)
                            writer_hash_ns += time.monotonic_ns() - t_h0
                            self._write_chunk_hash64(slot_id, k, h_k)
                            chunk_hashes.append(h_k)
                        mask |= 1 << k
                        self._write_u32(slot_id, _OFF_CHUNKS_READY, mask)
                else:
                    t_w0 = time.monotonic_ns()
                    self.copy_stream_export.synchronize()
                    writer_copy_ns += time.monotonic_ns() - t_w0
                    self._write_u32(slot_id, _OFF_CHUNKS_READY, self._all_chunks_mask)
        else:
            stage_buf = self._ensure_export_stage()[0]
            self._write_u32(slot_id, _OFF_WRITER_STATE, int(SlotState.COPYING_D2H))
            self._record_transition(slot_id, SlotState.SNAPSHOTTING, SlotState.COPYING_D2H)
            if pipelined:
                mask = 0
                for k, (l0, l1) in enumerate(self._chunk_ranges):
                    t_p0 = time.monotonic_ns()
                    pack_mamba_slot_to_stage(
                        conv_pool, temp_pool, idx, stage_buf, self.spec,
                        layer_start=l0, layer_count=l1 - l0,
                    )
                    writer_pack_ns += time.monotonic_ns() - t_p0
                    off, nbytes = self._chunk_byte_ranges[k]
                    t_c0 = time.monotonic_ns()
                    self._d2h_range(slot_id, stage_buf, off, nbytes)
                    writer_copy_ns += time.monotonic_ns() - t_c0
                    if use_chunk_checksums:
                        t_h0 = time.monotonic_ns()
                        h_k = self._compute_shm_range_hash64(slot_id, off, nbytes)
                        writer_hash_ns += time.monotonic_ns() - t_h0
                        self._write_chunk_hash64(slot_id, k, h_k)
                        chunk_hashes.append(h_k)
                    mask |= 1 << k
                    self._write_u32(slot_id, _OFF_CHUNKS_READY, mask)
            else:
                t_p0 = time.monotonic_ns()
                pack_mamba_slot_to_stage(conv_pool, temp_pool, idx, stage_buf, self.spec)
                writer_pack_ns += time.monotonic_ns() - t_p0
                t_c0 = time.monotonic_ns()
                self._d2h_range(slot_id, stage_buf, 0, self.spec.payload_nbytes)
                writer_copy_ns += time.monotonic_ns() - t_c0
                self._write_u32(slot_id, _OFF_CHUNKS_READY, self._all_chunks_mask)

        if use_chunk_checksums:
            t_h0 = time.monotonic_ns()
            root_hash = self._combine_chunk_hashes64(chunk_hashes)
            writer_hash_ns += time.monotonic_ns() - t_h0
            self._write_u64(slot_id, _OFF_PAYLOAD_HASH64, root_hash)
            self._write_u32(slot_id, _OFF_FLAGS, _FLAG_HAS_CHECKSUM | _FLAG_HAS_CHUNK_CHECKSUMS)
        elif verify_checksum:
            t_h0 = time.monotonic_ns()
            full_hash = self._compute_slot_payload_hash64(slot_id)
            writer_hash_ns += time.monotonic_ns() - t_h0
            self._write_u64(slot_id, _OFF_PAYLOAD_HASH64, full_hash)
            self._write_u32(slot_id, _OFF_FLAGS, _FLAG_HAS_CHECKSUM)
        self._write_writer_timings_us(slot_id, writer_copy_ns // 1000, writer_hash_ns // 1000)
        done_ns = time.monotonic_ns()
        self._write_u64(slot_id, _OFF_EXPORT_DONE_NS, done_ns)
        self._write_u32(slot_id, _OFF_WRITER_STATE, int(SlotState.HOST_READY))
        self._record_transition(slot_id, SlotState.COPYING_D2H, SlotState.HOST_READY)

        export_ms = (time.perf_counter() - t0) * 1e3
        return {
            "type": "gdn_exported",
            "ok": True,
            "sid": str(sid),
            "episode_id": str(episode_id),
            "generation": int(generation),
            "seq": int(seq),
            "source_seq": src_seq,
            "gdn_mode": str(gdn_mode),
            "slot_id": slot_id,
            "export_ms": round(export_ms, 4),
            "actor_stall_ms": round(export_ms, 4),
            "writer_pack_ms": round(writer_pack_ns * 1e-6, 4),
            "writer_copy_ms": round(writer_copy_ns * 1e-6, 4),
            "writer_hash_ms": round(writer_hash_ns * 1e-6, 4),
            "chunk_checksums": use_chunk_checksums,
            "export_start_ns": start_ns,
            "export_done_ns": done_ns,
            "nonblocking": False,
            "pipelined": bool(pipelined),
            "transport": "pinned_shm",
            "pin_mode": self.pin_mode,
            "temp_norm": t_norm,
            "conv_norm": c_norm,
            "path": str(self.shm_path),
            "error": None,
        }

    # Thinker Import API (sync, background and pipelined)

    def _find_latest_slot_for_session(self, sid_h: int) -> int | None:
        best_slot = None
        best_seq = -1
        for s in range(self.spec.ring_slots):
            w_st = self._read_u32(s, _OFF_WRITER_STATE)
            if w_st not in (int(SlotState.COPYING_D2H), int(SlotState.HOST_READY)):
                continue
            if self._read_u64(s, _OFF_SESSION_HASH) != sid_h:
                continue
            ep = self._read_u32(s, _OFF_EPOCH)
            sq = self._read_u64(s, _OFF_SEQ)
            if (ep > 0 or w_st == int(SlotState.COPYING_D2H)) and sq > best_seq:
                best_seq = sq
                best_slot = s
        return best_slot

    # Check episode, session, generation and sequence before importing the snapshot.
    def import_slot(
        self,
        mp: Any,
        idx: int,
        *,
        sid: str,
        expected_seq: int | None = None,
        expected_episode_id: str | None = None,
        expected_generation: int | None = None,
        allow_stale_seq: bool = False,
        pipelined: bool = True,
        wait_timeout_ms: float = 200.0,
        sync_host: bool = True,
        auto_free: bool = True,
        verify_checksum: bool = False,
    ) -> dict[str, Any]:
        if self.closed:
            raise RuntimeError("PinnedShmGdnRing is closed")

        t0 = time.perf_counter()
        import_start_ns = time.monotonic_ns()
        sid_h = hash64(sid)
        ep_h = hash64(expected_episode_id) if expected_episode_id is not None else None

        deadline = time.perf_counter() + max(0.0, float(wait_timeout_ms)) * 1e-3

        if expected_seq is not None:
            slot_id = int(expected_seq) % self.spec.ring_slots
        else:
            slot_id = self._find_latest_slot_for_session(sid_h)
            while slot_id is None and time.perf_counter() < deadline:
                slot_id = self._find_latest_slot_for_session(sid_h)
            if slot_id is None:
                return {
                    "ok": False,
                    "status": "skipped_missing",
                    "sid": str(sid),
                    "expected_seq": expected_seq,
                    "imported_seq": None,
                    "source_seq": None,
                    "import_ms": round((time.perf_counter() - t0) * 1e3, 4),
                    "transport": "pinned_shm",
                    "pin_mode": self.pin_mode,
                }

        target_states = (
            (int(SlotState.COPYING_D2H), int(SlotState.HOST_READY))
            if pipelined
            else (int(SlotState.HOST_READY),)
        )

        while True:
            w_state = self._read_u32(slot_id, _OFF_WRITER_STATE)
            cur_seq = self._read_u64(slot_id, _OFF_SEQ)
            cur_sid_h = self._read_u64(slot_id, _OFF_SESSION_HASH)
            cur_ep_h = self._read_u64(slot_id, _OFF_EPISODE_HASH)
            cur_gen = self._read_u64(slot_id, _OFF_GENERATION)
            cur_epoch = self._read_u32(slot_id, _OFF_EPOCH)

            has_data = (w_state in target_states) and (
                cur_epoch > 0 or w_state == int(SlotState.COPYING_D2H)
            )
            seq_ok = (expected_seq is None) or allow_stale_seq or (cur_seq == int(expected_seq))
            sid_ok = cur_sid_h == sid_h
            ep_ok = (ep_h is None) or (cur_ep_h == ep_h)
            gen_ok = (expected_generation is None) or (cur_gen == int(expected_generation))

            if has_data and seq_ok and sid_ok and ep_ok and gen_ok:
                break

            if time.perf_counter() >= deadline:
                if w_state == int(SlotState.FREE) and cur_epoch == 0:
                    status = "skipped_missing"
                elif expected_seq is not None and (not allow_stale_seq) and cur_seq != int(expected_seq):
                    status = "skipped_seq_mismatch"
                else:
                    status = "skipped_meta_mismatch"
                return {
                    "ok": False,
                    "status": status,
                    "sid": str(sid),
                    "expected_seq": expected_seq,
                    "imported_seq": cur_seq if (cur_epoch > 0 or w_state != int(SlotState.FREE)) else None,
                    "source_seq": self._read_u64(slot_id, _OFF_SOURCE_SEQ) if cur_epoch > 0 else None,
                    "slot_id": slot_id,
                    "generation": cur_gen,
                    "expected_generation": expected_generation,
                    "session_match": sid_ok,
                    "episode_match": ep_ok,
                    "generation_match": gen_ok,
                    "import_ms": round((time.perf_counter() - t0) * 1e3, 4),
                    "transport": "pinned_shm",
                    "pin_mode": self.pin_mode,
                }

        import_active_start_ns = time.monotonic_ns()
        prev_state = self.get_slot_state(slot_id)
        if prev_state in (SlotState.FREE, SlotState.IMPORTED):
            return {
                "ok": False,
                "status": "skipped_already_consumed",
                "sid": str(sid),
                "expected_seq": expected_seq,
                "imported_seq": int(cur_seq),
                "slot_id": slot_id,
                "import_ms": round((time.perf_counter() - t0) * 1e3, 4),
                "transport": "pinned_shm",
                "pin_mode": self.pin_mode,
            }
        prev_r_state = self._read_u32(slot_id, _OFF_READER_STATE)
        prev_r_epoch = self._read_u32(slot_id, _OFF_READER_EPOCH)
        self._write_u64(slot_id, _OFF_IMPORT_START_NS, import_active_start_ns)
        self._write_u32(slot_id, _OFF_READER_EPOCH, int(cur_epoch))
        self._write_u32(slot_id, _OFF_READER_STATE, int(SlotState.COPYING_H2D))

        # Recheck metadata after claiming the slot to detect a concurrent writer.
        re_w_state = self._read_u32(slot_id, _OFF_WRITER_STATE)
        re_epoch = self._read_u32(slot_id, _OFF_EPOCH)
        re_seq = self._read_u64(slot_id, _OFF_SEQ)
        re_sid = self._read_u64(slot_id, _OFF_SESSION_HASH)
        re_ep = self._read_u64(slot_id, _OFF_EPISODE_HASH)
        re_gen = self._read_u64(slot_id, _OFF_GENERATION)
        if (
            re_w_state == int(SlotState.SNAPSHOTTING)
            or re_epoch != cur_epoch
            or re_seq != cur_seq
            or re_sid != cur_sid_h
            or re_ep != cur_ep_h
            or re_gen != cur_gen
        ):
            self._write_u32(slot_id, _OFF_READER_STATE, int(SlotState.FREE))
            return {
                "ok": False,
                "status": "skipped_slot_race_recheck",
                "sid": str(sid),
                "expected_seq": expected_seq,
                "imported_seq": re_seq,
                "slot_id": slot_id,
                "import_ms": round((time.perf_counter() - t0) * 1e3, 4),
                "transport": "pinned_shm",
                "pin_mode": self.pin_mode,
            }

        try:
            self._record_transition(slot_id, prev_state, SlotState.COPYING_H2D)
        except Exception:
            self._write_u32(slot_id, _OFF_READER_EPOCH, prev_r_epoch)
            self._write_u32(slot_id, _OFF_READER_STATE, prev_r_state)
            raise

        # Independent micro-timers (ns) for queue wait, reader hash, private staging copy, and live commit
        queue_wait_ns = import_active_start_ns - import_start_ns
        reader_hash_ns = 0
        copy_ns = 0
        commit_ns = 0
        chunk_checksum_verified = False

        conv_pool = mp.mamba_cache.conv[0]
        temp_pool = mp.mamba_cache.temporal
        stage_buf = self._ensure_import_stage()

        def _abort_checksum(
            *,
            expected_hash64: int,
            actual_hash64: int,
            has_checksum_flag: bool,
            failed_chunk: int | None = None,
        ) -> dict[str, Any]:
            if self.is_cuda and self.copy_stream_import is not None:
                self.copy_stream_import.synchronize()
            self._write_u32(slot_id, _OFF_READER_STATE, int(SlotState.FREE))
            w_copy_ms, w_hash_ms = self._read_writer_timings_ms(slot_id)
            out_err: dict[str, Any] = {
                "ok": False,
                "status": "failed_checksum_mismatch",
                "sid": str(sid),
                "expected_seq": expected_seq,
                "imported_seq": int(cur_seq),
                "slot_id": slot_id,
                "expected_hash64": expected_hash64,
                "actual_hash64": actual_hash64,
                "has_checksum_flag": has_checksum_flag,
                "import_ms": round((time.perf_counter() - t0) * 1e3, 4),
                "writer_copy_ms": round(w_copy_ms, 4),
                "writer_hash_ms": round(w_hash_ms, 4),
                "reader_hash_ms": round(reader_hash_ns * 1e-6, 4),
                "queue_wait_ms": round(queue_wait_ns * 1e-6, 4),
                "copy_ms": round(copy_ns * 1e-6, 4),
                "commit_ms": 0.0,
                "transport": "pinned_shm",
                "pin_mode": self.pin_mode,
            }
            if failed_chunk is not None:
                out_err["failed_chunk"] = int(failed_chunk)
            return out_err

        initial_flags = self._read_u32(slot_id, _OFF_FLAGS)
        use_chunk_verify = bool(
            verify_checksum
            and pipelined
            and self._supports_chunk_checksums
            and (initial_flags & _FLAG_HAS_CHUNK_CHECKSUMS) != 0
        )

        if use_chunk_verify:
            # Pipelined incremental chunk verification + private staging H2D!
            # Live Thinker state (conv_pool/temp_pool) is NOT touched until ALL chunks + Merkle root pass.
            got_chunk_hashes: list[int] = []
            done_mask = 0
            for k, (off, nbytes) in enumerate(self._chunk_byte_ranges):
                bit = 1 << k
                t_w0 = time.monotonic_ns()
                while (self._read_u32(slot_id, _OFF_CHUNKS_READY) & bit) == 0:
                    if time.perf_counter() > deadline + 1.0:
                        if self.is_cuda and self.copy_stream_import is not None:
                            self.copy_stream_import.synchronize()
                        self._write_u32(slot_id, _OFF_READER_STATE, int(SlotState.FREE))
                        raise TimeoutError(
                            f"Timed out waiting for chunk {k} of slot {slot_id} (seq={cur_seq})"
                        )
                queue_wait_ns += time.monotonic_ns() - t_w0

                exp_k = self._read_chunk_hash64(slot_id, k)
                if self.is_cuda:
                    # Verify chunk k in SHM then enqueue private H2D staging (overlaps with writer chunk k+1)
                    t_h0 = time.monotonic_ns()
                    got_k = self._compute_shm_range_hash64(slot_id, off, nbytes)
                    reader_hash_ns += time.monotonic_ns() - t_h0
                    if got_k != exp_k:
                        return _abort_checksum(
                            expected_hash64=exp_k,
                            actual_hash64=got_k,
                            has_checksum_flag=True,
                            failed_chunk=k,
                        )
                    t_c0 = time.monotonic_ns()
                    with torch.cuda.device(self.device):
                        self._h2d_range(slot_id, stage_buf, off, nbytes)
                    copy_ns += time.monotonic_ns() - t_c0
                else:
                    # Copy chunk k into private CPU staging first, then hash private copy (zero TOCTOU!)
                    t_c0 = time.monotonic_ns()
                    self._h2d_range(slot_id, stage_buf, off, nbytes)
                    copy_ns += time.monotonic_ns() - t_c0
                    t_h0 = time.monotonic_ns()
                    got_k = self._compute_stage_range_hash64(stage_buf, off, nbytes)
                    reader_hash_ns += time.monotonic_ns() - t_h0
                    if got_k != exp_k:
                        return _abort_checksum(
                            expected_hash64=exp_k,
                            actual_hash64=got_k,
                            has_checksum_flag=True,
                            failed_chunk=k,
                        )
                got_chunk_hashes.append(got_k)
                done_mask |= bit
                self._write_u32(slot_id, _OFF_CHUNKS_H2D_DONE, done_mask)

            # Final complete integrity verification: wait for HOST_READY + Merkle root match before commit
            t_w0 = time.monotonic_ns()
            while self._read_u32(slot_id, _OFF_WRITER_STATE) != int(SlotState.HOST_READY):
                if time.perf_counter() > deadline + 1.0:
                    if self.is_cuda and self.copy_stream_import is not None:
                        self.copy_stream_import.synchronize()
                    self._write_u32(slot_id, _OFF_READER_STATE, int(SlotState.FREE))
                    raise TimeoutError(f"Timed out waiting for HOST_READY for checksum on slot {slot_id}")
            queue_wait_ns += time.monotonic_ns() - t_w0

            flags_val = self._read_u32(slot_id, _OFF_FLAGS)
            exp_root = self._read_u64(slot_id, _OFF_PAYLOAD_HASH64)
            t_h0 = time.monotonic_ns()
            got_root = self._combine_chunk_hashes64(got_chunk_hashes)
            reader_hash_ns += time.monotonic_ns() - t_h0
            if (flags_val & _FLAG_HAS_CHECKSUM) == 0 or exp_root != got_root:
                return _abort_checksum(
                    expected_hash64=exp_root,
                    actual_hash64=got_root,
                    has_checksum_flag=bool(flags_val & _FLAG_HAS_CHECKSUM),
                )
            chunk_checksum_verified = True

            # Atomic commit: scatter verified private staging buffer into live Thinker MambaPool!
            t_cm0 = time.monotonic_ns()
            if self.is_cuda:
                with torch.cuda.device(self.device):
                    with torch.cuda.stream(self.copy_stream_import):
                        unpack_stage_to_mamba_slot(stage_buf, conv_pool, temp_pool, idx, self.spec)
                    slot_ev = self._ev_slot_h2d_done[slot_id]
                    slot_ev.record(self.copy_stream_import)
                    self._ev_h2d_done.record(self.copy_stream_import)
                    torch.cuda.current_stream(self.device).wait_event(slot_ev)
                    if sync_host:
                        slot_ev.synchronize()
            else:
                unpack_stage_to_mamba_slot(stage_buf, conv_pool, temp_pool, idx, self.spec)
            commit_ns += time.monotonic_ns() - t_cm0

        elif verify_checksum:
            # Non-pipelined or legacy writer whole-slot checksum path (still commits ONLY after verify!)
            t_w0 = time.monotonic_ns()
            while self._read_u32(slot_id, _OFF_WRITER_STATE) != int(SlotState.HOST_READY):
                if time.perf_counter() > deadline + 1.0:
                    self._write_u32(slot_id, _OFF_READER_STATE, int(SlotState.FREE))
                    raise TimeoutError(f"Timed out waiting for HOST_READY for checksum on slot {slot_id}")
            queue_wait_ns += time.monotonic_ns() - t_w0

            flags_val = self._read_u32(slot_id, _OFF_FLAGS)
            exp_hash = self._read_u64(slot_id, _OFF_PAYLOAD_HASH64)
            if (flags_val & _FLAG_HAS_CHECKSUM) == 0:
                return _abort_checksum(
                    expected_hash64=exp_hash,
                    actual_hash64=0,
                    has_checksum_flag=False,
                )

            if not self.is_cuda:
                t_c0 = time.monotonic_ns()
                self._h2d_range(slot_id, stage_buf, 0, self.spec.payload_nbytes)
                copy_ns += time.monotonic_ns() - t_c0
                if (flags_val & _FLAG_HAS_CHUNK_CHECKSUMS) != 0 and self._supports_chunk_checksums:
                    got_chunks: list[int] = []
                    for k, (off, nbytes) in enumerate(self._chunk_byte_ranges):
                        t_h0 = time.monotonic_ns()
                        h_k = self._compute_stage_range_hash64(stage_buf, off, nbytes)
                        reader_hash_ns += time.monotonic_ns() - t_h0
                        exp_k = self._read_chunk_hash64(slot_id, k)
                        if h_k != exp_k:
                            return _abort_checksum(
                                expected_hash64=exp_k, actual_hash64=h_k, has_checksum_flag=True, failed_chunk=k
                            )
                        got_chunks.append(h_k)
                    t_h0 = time.monotonic_ns()
                    got_hash = self._combine_chunk_hashes64(got_chunks)
                    reader_hash_ns += time.monotonic_ns() - t_h0
                    chunk_checksum_verified = True
                else:
                    t_h0 = time.monotonic_ns()
                    got_hash = self._compute_stage_range_hash64(stage_buf, 0, self.spec.payload_nbytes)
                    reader_hash_ns += time.monotonic_ns() - t_h0
                if exp_hash != got_hash:
                    return _abort_checksum(
                        expected_hash64=exp_hash, actual_hash64=got_hash, has_checksum_flag=True
                    )
                self._write_u32(slot_id, _OFF_CHUNKS_H2D_DONE, self._all_chunks_mask)
                t_cm0 = time.monotonic_ns()
                unpack_stage_to_mamba_slot(stage_buf, conv_pool, temp_pool, idx, self.spec)
                commit_ns += time.monotonic_ns() - t_cm0
            else:
                if (flags_val & _FLAG_HAS_CHUNK_CHECKSUMS) != 0 and self._supports_chunk_checksums:
                    got_chunks = []
                    for k, (off, nbytes) in enumerate(self._chunk_byte_ranges):
                        t_h0 = time.monotonic_ns()
                        h_k = self._compute_shm_range_hash64(slot_id, off, nbytes)
                        reader_hash_ns += time.monotonic_ns() - t_h0
                        exp_k = self._read_chunk_hash64(slot_id, k)
                        if h_k != exp_k:
                            return _abort_checksum(
                                expected_hash64=exp_k, actual_hash64=h_k, has_checksum_flag=True, failed_chunk=k
                            )
                        got_chunks.append(h_k)
                    t_h0 = time.monotonic_ns()
                    got_hash = self._combine_chunk_hashes64(got_chunks)
                    reader_hash_ns += time.monotonic_ns() - t_h0
                    chunk_checksum_verified = True
                else:
                    t_h0 = time.monotonic_ns()
                    got_hash = self._compute_slot_payload_hash64(slot_id)
                    reader_hash_ns += time.monotonic_ns() - t_h0
                if exp_hash != got_hash:
                    return _abort_checksum(
                        expected_hash64=exp_hash, actual_hash64=got_hash, has_checksum_flag=True
                    )
                with torch.cuda.device(self.device):
                    t_c0 = time.monotonic_ns()
                    self._h2d_range(slot_id, stage_buf, 0, self.spec.payload_nbytes)
                    copy_ns += time.monotonic_ns() - t_c0
                    t_cm0 = time.monotonic_ns()
                    with torch.cuda.stream(self.copy_stream_import):
                        unpack_stage_to_mamba_slot(stage_buf, conv_pool, temp_pool, idx, self.spec)
                    self._write_u32(slot_id, _OFF_CHUNKS_H2D_DONE, self._all_chunks_mask)
                    slot_ev = self._ev_slot_h2d_done[slot_id]
                    slot_ev.record(self.copy_stream_import)
                    self._ev_h2d_done.record(self.copy_stream_import)
                    torch.cuda.current_stream(self.device).wait_event(slot_ev)
                    if sync_host:
                        slot_ev.synchronize()
                    commit_ns += time.monotonic_ns() - t_cm0

        elif self.is_cuda:
            with torch.cuda.device(self.device):
                if pipelined:
                    done_mask = 0
                    for k, (l0, l1) in enumerate(self._chunk_ranges):
                        bit = 1 << k
                        t_w0 = time.monotonic_ns()
                        while (self._read_u32(slot_id, _OFF_CHUNKS_READY) & bit) == 0:
                            if time.perf_counter() > deadline + 1.0:
                                # Drain queued H2D copies before the writer can reuse the slot.
                                if self.copy_stream_import is not None:
                                    self.copy_stream_import.synchronize()
                                self._write_u32(slot_id, _OFF_READER_STATE, int(SlotState.FREE))
                                raise TimeoutError(
                                    f"Timed out waiting for chunk {k} of slot {slot_id} (seq={cur_seq})"
                                )
                        queue_wait_ns += time.monotonic_ns() - t_w0
                        off, nbytes = self._chunk_byte_ranges[k]
                        t_c0 = time.monotonic_ns()
                        self._h2d_range(slot_id, stage_buf, off, nbytes)
                        copy_ns += time.monotonic_ns() - t_c0
                        t_cm0 = time.monotonic_ns()
                        with torch.cuda.stream(self.copy_stream_import):
                            unpack_stage_to_mamba_slot(
                                stage_buf, conv_pool, temp_pool, idx, self.spec,
                                layer_start=l0, layer_count=l1 - l0,
                            )
                        commit_ns += time.monotonic_ns() - t_cm0
                        done_mask |= bit
                        self._write_u32(slot_id, _OFF_CHUNKS_H2D_DONE, done_mask)
                else:
                    t_c0 = time.monotonic_ns()
                    self._h2d_range(slot_id, stage_buf, 0, self.spec.payload_nbytes)
                    copy_ns += time.monotonic_ns() - t_c0
                    t_cm0 = time.monotonic_ns()
                    with torch.cuda.stream(self.copy_stream_import):
                        unpack_stage_to_mamba_slot(stage_buf, conv_pool, temp_pool, idx, self.spec)
                    commit_ns += time.monotonic_ns() - t_cm0
                    self._write_u32(slot_id, _OFF_CHUNKS_H2D_DONE, self._all_chunks_mask)

                t_cm0 = time.monotonic_ns()
                slot_ev = self._ev_slot_h2d_done[slot_id]
                slot_ev.record(self.copy_stream_import)
                self._ev_h2d_done.record(self.copy_stream_import)
                torch.cuda.current_stream(self.device).wait_event(slot_ev)
                if sync_host:
                    slot_ev.synchronize()
                commit_ns += time.monotonic_ns() - t_cm0
        else:
            if pipelined:
                done_mask = 0
                for k, (l0, l1) in enumerate(self._chunk_ranges):
                    bit = 1 << k
                    t_w0 = time.monotonic_ns()
                    while (self._read_u32(slot_id, _OFF_CHUNKS_READY) & bit) == 0:
                        if time.perf_counter() > deadline + 1.0:
                            self._write_u32(slot_id, _OFF_READER_STATE, int(SlotState.FREE))
                            raise TimeoutError(f"Timed out waiting for CPU chunk {k}")
                    queue_wait_ns += time.monotonic_ns() - t_w0
                    off, nbytes = self._chunk_byte_ranges[k]
                    t_c0 = time.monotonic_ns()
                    self._h2d_range(slot_id, stage_buf, off, nbytes)
                    copy_ns += time.monotonic_ns() - t_c0
                    t_cm0 = time.monotonic_ns()
                    unpack_stage_to_mamba_slot(
                        stage_buf, conv_pool, temp_pool, idx, self.spec,
                        layer_start=l0, layer_count=l1 - l0,
                    )
                    commit_ns += time.monotonic_ns() - t_cm0
                    done_mask |= bit
                    self._write_u32(slot_id, _OFF_CHUNKS_H2D_DONE, done_mask)
            else:
                t_c0 = time.monotonic_ns()
                self._h2d_range(slot_id, stage_buf, 0, self.spec.payload_nbytes)
                copy_ns += time.monotonic_ns() - t_c0
                t_cm0 = time.monotonic_ns()
                unpack_stage_to_mamba_slot(stage_buf, conv_pool, temp_pool, idx, self.spec)
                commit_ns += time.monotonic_ns() - t_cm0
                self._write_u32(slot_id, _OFF_CHUNKS_H2D_DONE, self._all_chunks_mask)

        import_done_ns = time.monotonic_ns()
        export_start_ns = self._read_u64(slot_id, _OFF_EXPORT_START_NS)
        export_done_ns = self._read_u64(slot_id, _OFF_EXPORT_DONE_NS)
        source_seq = self._read_u64(slot_id, _OFF_SOURCE_SEQ)
        gdn_mode_int = self._read_u32(slot_id, _OFF_GDN_MODE)
        _, temp_norm = struct.unpack_from("<2f", self._mm, self._slot_desc_offset(slot_id) + _OFF_CONV_NORM)
        writer_copy_ms, writer_hash_ms = self._read_writer_timings_ms(slot_id)

        effective_sync = bool(sync_host or auto_free or (not self.is_cuda))
        if effective_sync:
            if self.is_cuda and not sync_host:
                self._ev_slot_h2d_done[slot_id].synchronize()
            self._write_u64(slot_id, _OFF_IMPORT_DONE_NS, import_done_ns)
            self._write_u32(slot_id, _OFF_READER_EPOCH, int(cur_epoch))
            self._write_u32(slot_id, _OFF_READER_STATE, int(SlotState.IMPORTED))
            self._record_transition(slot_id, SlotState.COPYING_H2D, SlotState.IMPORTED)
            self._slot_async_lease[slot_id] = False
            if auto_free:
                self.release_slot(slot_id)
        else:
            # Keep the COPYING_H2D lease until release_slot() waits for H2D and unpack completion.
            self._slot_async_lease[slot_id] = True

        import_ms = (import_done_ns - import_active_start_ns) * 1e-6
        import_total_with_wait_ms = (time.perf_counter() - t0) * 1e3
        trigger_to_consumable_ms = (
            (import_done_ns - export_start_ns) * 1e-6 if export_start_ns > 0 else import_ms
        )

        return {
            "ok": True,
            "status": "ok",
            "sid": str(sid),
            "imported_seq": int(cur_seq),
            "source_seq": int(source_seq),
            "expected_seq": expected_seq,
            "generation": int(cur_gen),
            "gdn_mode": INT_TO_GDN_MODE.get(gdn_mode_int, "correct"),
            "slot_id": slot_id,
            "import_ms": round(import_ms, 4),
            "import_total_with_wait_ms": round(import_total_with_wait_ms, 4),
            "trigger_to_consumable_ms": round(trigger_to_consumable_ms, 4),
            "writer_copy_ms": round(writer_copy_ms, 4),
            "writer_hash_ms": round(writer_hash_ms, 4),
            "reader_hash_ms": round(reader_hash_ns * 1e-6, 4),
            "queue_wait_ms": round(queue_wait_ns * 1e-6, 4),
            "copy_ms": round(copy_ns * 1e-6, 4),
            "commit_ms": round(commit_ns * 1e-6, 4),
            "chunk_checksum_verified": chunk_checksum_verified,
            "export_start_ns": export_start_ns,
            "export_done_ns": export_done_ns,
            "import_start_ns": import_start_ns,
            "import_done_ns": import_done_ns,
            "temp_norm": float(temp_norm),
            "pipelined": bool(pipelined),
            "transport": "pinned_shm",
            "pin_mode": self.pin_mode,
        }

    def release_slot(self, slot_id: int) -> None:
        """Synchronize any pending per-slot H2D event and transition back to `FREE`."""
        cur = self.get_slot_state(slot_id)
        had_async_lease = self._slot_async_lease.pop(slot_id, False)
        if self.is_cuda and (had_async_lease or cur in (SlotState.COPYING_H2D, SlotState.IMPORTED)):
            slot_ev = self._ev_slot_h2d_done[slot_id]
            if slot_ev is not None:
                slot_ev.synchronize()
        if had_async_lease:
            self._write_u64(slot_id, _OFF_IMPORT_DONE_NS, time.monotonic_ns())
            self._write_u32(slot_id, _OFF_READER_STATE, int(SlotState.IMPORTED))
            self._record_transition(slot_id, SlotState.COPYING_H2D, SlotState.IMPORTED)
            cur = SlotState.IMPORTED
        self._write_u32(slot_id, _OFF_READER_EPOCH, self._read_u32(slot_id, _OFF_EPOCH))
        self._write_u32(slot_id, _OFF_READER_STATE, self._READER_RELEASED)
        if cur == SlotState.IMPORTED:
            self._record_transition(slot_id, SlotState.IMPORTED, SlotState.FREE)


    # Layer streaming is unsupported. Use export_slot after the forward pass.
    def push_layer_async(
        self,
        layer_idx: int,
        conv_l: torch.Tensor,
        temporal_l: torch.Tensor,
    ) -> None:
        raise NotImplementedError(
            "Layer streaming can double-count observations and disrupt CUDA Graph capture. "
            "Use export_slot(..., pipelined=True, nonblocking=True) after the forward pass."
        )

    # Teardown & Leak-Free Cleanup

    def _atexit_close(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._bg_worker is not None:
            try:
                self._bg_worker.flush(timeout_s=5.0)
            except Exception:
                pass
            self._bg_worker.close()
            self._bg_worker = None
        if self.is_pinned_registered and self._cudart is not None:
            try:
                self._cudart.host_unregister(self._base_ptr)
            except Exception:
                pass
            self.is_pinned_registered = False
        try:
            self._mm.close()
        except Exception:
            pass
        try:
            os.close(self._fd)
        except Exception:
            pass
        if self.unlink_on_close:
            try:
                self.shm_path.unlink(missing_ok=True)
            except Exception:
                pass


# Process-Local Bridge Registry (Used by Opt-In sitecustomize.py Hook)

_BRIDGE_REGISTRY_LOCK = threading.Lock()
_BRIDGE_REGISTRY: dict[tuple[str, str, int, tuple[int, ...], tuple[int, ...]], PinnedShmGdnRing] = {}


def resolve_ring_shm_path(shm_dir: str | Path | None = None, pair_id: str | None = None) -> Path:
    explicit = os.environ.get("ORA_GDN_RING_PATH", "").strip()
    if explicit:
        return Path(explicit)
    base_dir = Path(
        shm_dir
        if shm_dir is not None
        else os.environ.get("ORA_GDN_V2_SHM_DIR", "/dev/shm/ora_gdn_v2")
    )
    pid_tag = pair_id or os.environ.get("ORA_GDN_PAIR_ID", "default")
    return base_dir / f"ora_gdn_ring_v3_{pid_tag}.bin"


def get_or_create_ring_bridge(
    mp: Any,
    idx: int,
    *,
    role: str,
    shm_dir: str | Path | None = None,
    pair_id: str | None = None,
) -> PinnedShmGdnRing:
    """Lazily obtain or initialize the process-local PinnedShmGdnRing for `mp`."""
    ring_path = resolve_ring_shm_path(shm_dir=shm_dir, pair_id=pair_id)
    spec = GdnTensorSpec.from_mamba_pool(mp, idx)
    dev = mp.mamba_cache.temporal.device
    key = (str(ring_path), str(dev), spec.num_layers, spec.conv_layer_shape, spec.temp_layer_shape)
    with _BRIDGE_REGISTRY_LOCK:
        ring = _BRIDGE_REGISTRY.get(key)
        if ring is None or ring.closed:
            ring = PinnedShmGdnRing(
                ring_path,
                spec=spec,
                role=role,
                device=dev,
                create=True,
                unlink_on_close=False,
            )
            _BRIDGE_REGISTRY[key] = ring
        return ring


def close_all_ring_bridges() -> None:
    with _BRIDGE_REGISTRY_LOCK:
        for ring in list(_BRIDGE_REGISTRY.values()):
            ring.close()
        _BRIDGE_REGISTRY.clear()
