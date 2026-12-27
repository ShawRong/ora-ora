# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Triple-buffered POSIX shared-memory RGB observation transport for same-host Actor clients."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import inspect
from multiprocessing import resource_tracker, shared_memory
import os
import struct
import sys
import threading
import time
from typing import Any, Callable, Sequence
import uuid
import zlib

# Binary layout constants (page-aligned payloads, cacheline-isolated descriptors)
SHM_OBS_MAGIC = 0x314F4853  # "SHO1" little-endian
SHM_OBS_VERSION = 1
DEFAULT_NUM_SLOTS = 3
MIN_NUM_SLOTS = 2
MAX_NUM_SLOTS = 16
MAX_CAMERAS = 8
MAX_CAMERA_KEY_BYTES = 32
MAX_EPISODE_ID_BYTES = 32
DEFAULT_CAMERA_KEYS = ("top", "left_wrist", "right_wrist")
DEFAULT_CAMERA_SHAPES = ((450, 600, 3), (450, 600, 3), (450, 600, 3))
DEFAULT_STATE_DIM = 20

HEADER_BYTES = 4096
GLOBAL_HEADER_OFFSET = 0
CAMERA_SHAPES_OFFSET = 64
CAMERA_KEYS_OFFSET = 160
SLOT_DESC_BASE_OFFSET = 512
SLOT_DESC_STRIDE = 128
SLOT_PAYLOAD_ALIGN = 4096
STATE_PAYLOAD_ALIGN = 64

# Global header (40 bytes at offset 0):
#   magic, version, num_slots, num_cameras, state_dim, flags,
#   slot_payload_stride, header_bytes, camera_order_hash64
_GLOBAL_HDR_STRUCT = struct.Struct("<8IQ")
assert _GLOBAL_HDR_STRUCT.size <= CAMERA_SHAPES_OFFSET

# Per-camera shape entry: (height, width, channels)
_CAM_SHAPE_STRUCT = struct.Struct("<3I")
assert CAMERA_SHAPES_OFFSET + MAX_CAMERAS * _CAM_SHAPE_STRUCT.size <= CAMERA_KEYS_OFFSET
assert CAMERA_KEYS_OFFSET + MAX_CAMERAS * MAX_CAMERA_KEY_BYTES <= SLOT_DESC_BASE_OFFSET
assert SLOT_DESC_BASE_OFFSET + MAX_NUM_SLOTS * SLOT_DESC_STRIDE <= HEADER_BYTES

# Slot descriptor (128 bytes exact, every uint64 8-byte aligned):
#   0..48  : 6 x uint64 (seq, generation, capture_ts_ns, publish_ts_ns,
#                        camera_order_hash64, episode_hash64)
#   48..72 : 6 x uint32 (state_code, flags, payload_crc32, writer_pid,
#                        reader_pid, episode_id_len)
#   72..104: 32s        (episode_id UTF-8 prefix)
#   104..128: 24x       (reserved cacheline padding)
_SLOT_DESC_STRUCT = struct.Struct("<6Q6I32s24x")
assert _SLOT_DESC_STRUCT.size == SLOT_DESC_STRIDE

_OFF_STATE_CODE = 48
_OFF_READER_PID = 64

_FLAG_PROPRIOCEPTION = 1 << 0
_FLAG_HAS_CHECKSUM = 1 << 1
_FLAG_HAS_STATE = 1 << 2

_U32_STRUCT = struct.Struct("<I")
_SHM_SUPPORTS_TRACK = "track" in inspect.signature(shared_memory.SharedMemory.__init__).parameters


class ShmSlotState(IntEnum):
    """Finite-state lifecycle for each triple-buffered RGB observation slot."""

    FREE = 0
    WRITING = 1
    READY = 2
    IN_USE = 3


class ShmTransportError(RuntimeError):
    """Base error for POSIX shared-memory observation transport failures."""


class ShmSlotBusyError(ShmTransportError):
    """Raised when a ring slot cannot be claimed because it is still owned."""


class StaleShmFrameError(ShmTransportError):
    """Raised when a frame is missing, stale, out-of-order, or from another episode."""


class CorruptShmFrameError(ShmTransportError):
    """Raised when header, camera layout, RGB geometry, or payload checksum is invalid."""


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def _hash64(text: str) -> int:
    digest = hashlib.sha256(str(text).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def compute_camera_order_hash(
    camera_keys: Sequence[str],
    camera_shapes: Sequence[tuple[int, int, int]],
) -> int:
    """Compute a deterministic 64-bit layout fingerprint over camera keys and RGB shapes."""
    parts = [f"{k}:{h}x{w}x{c}" for k, (h, w, c) in zip(camera_keys, camera_shapes, strict=True)]
    return _hash64("|".join(parts))


def make_shm_name(prefix: str = "ora_obs") -> str:
    """Generate a POSIX-portable shared-memory name safe on both macOS and Linux."""
    clean = "".join(ch for ch in str(prefix) if ch.isalnum() or ch in ("_", "-"))[:16] or "ora_obs"
    return f"{clean}_{uuid.uuid4().hex[:8]}"


def _normalize_shm_name(name: str) -> str:
    cleaned = str(name).lstrip("/")
    if not cleaned or "/" in cleaned:
        raise ValueError(f"Invalid POSIX shared-memory name: {name!r}")
    if sys.platform == "darwin" and len(cleaned) > 28:
        raise ValueError(
            f"macOS POSIX shared-memory name must be <= 28 characters, got {len(cleaned)}: {cleaned!r}"
        )
    return cleaned


def _try_import_numpy() -> Any | None:
    try:
        import numpy as np  # type: ignore[import-not-found]
        return np
    except Exception:
        return None


def _open_shared_memory(*, name: str, create: bool, size: int = 0) -> shared_memory.SharedMemory:
    kwargs: dict[str, Any] = {"name": name, "create": create}
    if create:
        kwargs["size"] = size
    if _SHM_SUPPORTS_TRACK and not create:
        kwargs["track"] = False
    shm = shared_memory.SharedMemory(**kwargs)
    if not create and not _SHM_SUPPORTS_TRACK:
        # Attached non-owner processes must not unregister/unlink a creator-owned segment on exit.
        try:
            resource_tracker.unregister(getattr(shm, "_name", f"/{name}"), "shared_memory")
        except Exception:
            pass
    return shm


def _synchronize_completion_event(event: Any) -> None:
    """Block until a GPU/host completion event finishes before releasing a SHM slot."""
    if event is None:
        return
    sync = getattr(event, "synchronize", None)
    if callable(sync):
        sync()
        return
    wait = getattr(event, "wait", None)
    if callable(wait):
        wait()
        return
    if callable(event):
        event()
        return
    raise TypeError(f"Unsupported completion event object: {type(event).__name__}")


def _try_cuda_host_register(buf: memoryview) -> tuple[bool, int]:
    """Optionally pin the shared-memory mmap for faster H2D DMA when CUDA is present."""
    try:
        import ctypes
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            return False, 0
        cudart = torch.cuda.cudart()
        raw = (ctypes.c_char * len(buf)).from_buffer(buf)
        addr = ctypes.addressof(raw)
        # cudaHostRegisterPortable (1) | cudaHostRegisterMapped (2)
        rc = int(cudart.cudaHostRegister(ctypes.c_void_p(addr), ctypes.c_size_t(len(buf)), 3))
        if rc == 0:
            return True, addr
    except Exception:
        pass
    return False, 0


def _try_cuda_host_unregister(addr: int) -> None:
    if not addr:
        return
    try:
        import ctypes
        import torch  # type: ignore[import-not-found]

        cudart = torch.cuda.cudart()
        cudart.cudaHostUnregister(ctypes.c_void_p(addr))
    except Exception:
        pass


class _ShmArrayView:
    """Zero-copy stdlib buffer view used when NumPy is unavailable on CPU-only hosts."""

    __slots__ = ("_view", "shape", "dtype", "nbytes")

    def __init__(self, view: memoryview, shape: tuple[int, ...], dtype: str) -> None:
        self._view = view
        self.shape = tuple(int(d) for d in shape)
        self.dtype = str(dtype)
        self.nbytes = int(view.nbytes)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    @property
    def view(self) -> memoryview:
        if self._view is None:
            raise ValueError("SHM array view has been released")
        return self._view

    def tobytes(self) -> bytes:
        return self.view.tobytes()

    def tolist(self) -> list[Any]:
        if self.dtype == "float32":
            arr = array("f")
            arr.frombytes(self.view)
            return arr.tolist()
        if self.dtype == "uint8":
            return list(self.view)
        raise TypeError(f"Unsupported dtype {self.dtype!r}")

    def release(self) -> None:
        if self._view is not None:
            try:
                self._view.release()
            finally:
                self._view = None

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __buffer__(self, flags: int) -> memoryview:
        return self.view

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _ShmArrayView):
            return (
                self.shape == other.shape
                and self.dtype == other.dtype
                and self.view.tobytes() == other.view.tobytes()
            )
        return NotImplemented


@dataclass(frozen=True)
class ShmObsSpec:
    """Declarative geometry of a triple-buffered POSIX SHM RGB observation ring."""

    shm_name: str
    num_slots: int = DEFAULT_NUM_SLOTS
    camera_keys: tuple[str, ...] = DEFAULT_CAMERA_KEYS
    camera_shapes: tuple[tuple[int, int, int], ...] = DEFAULT_CAMERA_SHAPES
    state_dim: int = DEFAULT_STATE_DIM

    def __post_init__(self) -> None:
        name = _normalize_shm_name(self.shm_name)
        object.__setattr__(self, "shm_name", name)
        if not MIN_NUM_SLOTS <= int(self.num_slots) <= MAX_NUM_SLOTS:
            raise ValueError(f"num_slots must be in [{MIN_NUM_SLOTS}, {MAX_NUM_SLOTS}], got {self.num_slots}")
        keys = tuple(str(k) for k in self.camera_keys)
        shapes = tuple(tuple(int(d) for d in sh) for sh in self.camera_shapes)
        if not keys or len(keys) > MAX_CAMERAS:
            raise ValueError(f"camera_keys count must be in [1, {MAX_CAMERAS}], got {len(keys)}")
        if len(set(keys)) != len(keys):
            raise ValueError(f"camera_keys must be unique, got {keys!r}")
        for key in keys:
            raw = key.encode("utf-8")
            if not raw or len(raw) > MAX_CAMERA_KEY_BYTES:
                raise ValueError(f"Invalid camera key length for {key!r}")
        if len(shapes) != len(keys):
            raise ValueError(f"camera_shapes length ({len(shapes)}) must match camera_keys ({len(keys)})")
        for shape in shapes:
            if len(shape) != 3 or shape[0] <= 0 or shape[1] <= 0 or shape[2] != 3:
                raise ValueError(f"Each camera shape must be positive RGB (H, W, 3), got {shape!r}")
        if int(self.state_dim) < 0:
            raise ValueError(f"state_dim must be >= 0, got {self.state_dim}")
        object.__setattr__(self, "num_slots", int(self.num_slots))
        object.__setattr__(self, "camera_keys", keys)
        object.__setattr__(self, "camera_shapes", shapes)
        object.__setattr__(self, "state_dim", int(self.state_dim))

    @property
    def num_cameras(self) -> int:
        return len(self.camera_keys)

    @property
    def camera_order_hash64(self) -> int:
        return compute_camera_order_hash(self.camera_keys, self.camera_shapes)

    @property
    def camera_nbytes(self) -> tuple[int, ...]:
        return tuple(h * w * c for h, w, c in self.camera_shapes)

    @property
    def camera_offsets(self) -> tuple[int, ...]:
        offsets: list[int] = []
        cursor = 0
        for size in self.camera_nbytes:
            offsets.append(cursor)
            cursor += size
        return tuple(offsets)

    @property
    def rgb_total_bytes(self) -> int:
        return sum(self.camera_nbytes)

    @property
    def state_offset(self) -> int:
        return _align_up(self.rgb_total_bytes, STATE_PAYLOAD_ALIGN)

    @property
    def state_nbytes(self) -> int:
        return self.state_dim * 4

    @property
    def payload_used_bytes(self) -> int:
        return self.state_offset + self.state_nbytes

    @property
    def slot_payload_stride(self) -> int:
        return _align_up(max(self.payload_used_bytes, SLOT_PAYLOAD_ALIGN), SLOT_PAYLOAD_ALIGN)

    @property
    def total_shm_bytes(self) -> int:
        return HEADER_BYTES + self.num_slots * self.slot_payload_stride

    def slot_desc_offset(self, slot_idx: int) -> int:
        if not 0 <= int(slot_idx) < self.num_slots:
            raise IndexError(f"slot_idx {slot_idx} out of range [0, {self.num_slots})")
        return SLOT_DESC_BASE_OFFSET + int(slot_idx) * SLOT_DESC_STRIDE

    def slot_payload_offset(self, slot_idx: int) -> int:
        if not 0 <= int(slot_idx) < self.num_slots:
            raise IndexError(f"slot_idx {slot_idx} out of range [0, {self.num_slots})")
        return HEADER_BYTES + int(slot_idx) * self.slot_payload_stride

    def to_handshake_dict(self) -> dict[str, Any]:
        return {
            "shm_name": self.shm_name,
            "num_slots": self.num_slots,
            "camera_keys": list(self.camera_keys),
            "camera_shapes": [list(sh) for sh in self.camera_shapes],
            "state_dim": self.state_dim,
            "camera_order_hash64": self.camera_order_hash64,
        }


@dataclass(frozen=True)
class SlotDescriptor:
    """Decoded snapshot of a per-slot shared-memory metadata descriptor."""

    slot_idx: int
    seq: int
    generation: int
    capture_ts_ns: int
    publish_ts_ns: int
    camera_order_hash64: int
    episode_hash64: int
    state_code: ShmSlotState
    flags: int
    payload_crc32: int
    writer_pid: int
    reader_pid: int
    episode_id: str

    @property
    def proprioception_enabled(self) -> bool:
        return bool(self.flags & _FLAG_PROPRIOCEPTION)

    @property
    def has_checksum(self) -> bool:
        return bool(self.flags & _FLAG_HAS_CHECKSUM)

    @property
    def has_state(self) -> bool:
        return bool(self.flags & _FLAG_HAS_STATE)


@dataclass(frozen=True)
class ShmFrameRef:
    """Lightweight control-plane reference sent over WebSocket after writing a SHM slot."""

    shm_name: str
    slot_idx: int
    seq: int
    generation: int
    episode_id: str
    capture_ts_ns: int
    camera_order_hash64: int
    proprioception_enabled: bool = True

    def to_ws_message(
        self,
        *,
        session_id: str,
        deadline_budget_ms: float = 5000.0,
        temperature: float | None = None,
        action_temperature: float | None = None,
        protocol_version: int = 6,
    ) -> dict[str, Any]:
        msg: dict[str, Any] = {
            "protocol_version": int(protocol_version),
            "type": "observation",
            "session_id": str(session_id),
            "observation_seq": int(self.seq),
            "capture_time_ns": int(self.capture_ts_ns),
            "deadline_budget_ms": float(deadline_budget_ms),
            "image_encoding": "shm",
            "shm_name": self.shm_name,
            "shm_slot_idx": int(self.slot_idx),
            "shm_generation": int(self.generation),
            "episode_id": self.episode_id,
            "camera_order_hash64": int(self.camera_order_hash64),
            "proprioception_enabled": bool(self.proprioception_enabled),
        }
        if temperature is not None:
            msg["temperature"] = temperature
        if action_temperature is not None:
            msg["action_temperature"] = action_temperature
        return msg


class DirectShmRing:
    """Low-level POSIX shared-memory ring buffer backing client and receiver endpoints."""

    def __init__(
        self,
        spec: ShmObsSpec,
        *,
        create: bool,
        unlink_on_close: bool | None = None,
        register_cuda_host: bool = False,
    ) -> None:
        self.spec = spec
        self._create = bool(create)
        self._unlink_on_close = self._create if unlink_on_close is None else bool(unlink_on_close)
        self._closed = False
        self._cuda_host_addr = 0
        self._shm = _open_shared_memory(
            name=spec.shm_name,
            create=self._create,
            size=spec.total_shm_bytes if self._create else 0,
        )
        try:
            if self._create:
                self._write_global_header()
                self._reset_all_slot_descriptors()
            else:
                discovered = self._read_and_validate_global_header(expected=spec)
                self.spec = discovered
            if register_cuda_host:
                _, self._cuda_host_addr = _try_cuda_host_register(self._shm.buf)
        except BaseException:
            self.close()
            raise

    @classmethod
    def attach(
        cls,
        shm_name: str,
        *,
        expected_camera_keys: Sequence[str] | None = None,
        expected_camera_shapes: Sequence[tuple[int, int, int]] | None = None,
        expected_state_dim: int | None = None,
        register_cuda_host: bool = False,
    ) -> DirectShmRing:
        """Attach to an existing POSIX shared-memory ring and validate its header layout."""
        name = _normalize_shm_name(shm_name)
        shm = _open_shared_memory(name=name, create=False)
        try:
            spec = cls._parse_global_header(shm.buf, shm_name=name)
        except BaseException:
            shm.close()
            raise
        if expected_camera_keys is not None and tuple(expected_camera_keys) != spec.camera_keys:
            shm.close()
            raise CorruptShmFrameError(
                f"SHM camera_keys mismatch: expected {tuple(expected_camera_keys)!r}, got {spec.camera_keys!r}"
            )
        if expected_camera_shapes is not None:
            norm_shapes = tuple(tuple(int(d) for d in sh) for sh in expected_camera_shapes)
            if norm_shapes != spec.camera_shapes:
                shm.close()
                raise CorruptShmFrameError(
                    f"SHM camera_shapes mismatch: expected {norm_shapes!r}, got {spec.camera_shapes!r}"
                )
        if expected_state_dim is not None and int(expected_state_dim) != spec.state_dim:
            shm.close()
            raise CorruptShmFrameError(
                f"SHM state_dim mismatch: expected {expected_state_dim}, got {spec.state_dim}"
            )
        ring = cls.__new__(cls)
        ring.spec = spec
        ring._create = False
        ring._unlink_on_close = False
        ring._closed = False
        ring._cuda_host_addr = 0
        ring._shm = shm
        if register_cuda_host:
            _, ring._cuda_host_addr = _try_cuda_host_register(ring._shm.buf)
        return ring

    @property
    def buf(self) -> memoryview:
        if self._closed:
            raise ShmTransportError("DirectShmRing is closed")
        return self._shm.buf

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def cuda_host_registered(self) -> bool:
        return bool(self._cuda_host_addr)

    def _write_global_header(self) -> None:
        buf = self._shm.buf
        buf[:HEADER_BYTES] = bytes(HEADER_BYTES)
        _GLOBAL_HDR_STRUCT.pack_into(
            buf,
            GLOBAL_HEADER_OFFSET,
            SHM_OBS_MAGIC,
            SHM_OBS_VERSION,
            self.spec.num_slots,
            self.spec.num_cameras,
            self.spec.state_dim,
            0,
            self.spec.slot_payload_stride,
            HEADER_BYTES,
            self.spec.camera_order_hash64,
        )
        for i, (h, w, c) in enumerate(self.spec.camera_shapes):
            _CAM_SHAPE_STRUCT.pack_into(buf, CAMERA_SHAPES_OFFSET + i * _CAM_SHAPE_STRUCT.size, h, w, c)
        for i, key in enumerate(self.spec.camera_keys):
            raw = key.encode("utf-8")
            start = CAMERA_KEYS_OFFSET + i * MAX_CAMERA_KEY_BYTES
            buf[start : start + len(raw)] = raw

    def _reset_all_slot_descriptors(self) -> None:
        zero_desc = bytes(SLOT_DESC_STRIDE)
        for slot_idx in range(self.spec.num_slots):
            off = self.spec.slot_desc_offset(slot_idx)
            self._shm.buf[off : off + SLOT_DESC_STRIDE] = zero_desc

    @classmethod
    def _parse_global_header(cls, buf: memoryview, *, shm_name: str) -> ShmObsSpec:
        if len(buf) < HEADER_BYTES:
            raise CorruptShmFrameError(f"SHM segment too small ({len(buf)} < {HEADER_BYTES})")
        (
            magic,
            version,
            num_slots,
            num_cameras,
            state_dim,
            _flags,
            slot_stride,
            header_bytes,
            order_hash,
        ) = _GLOBAL_HDR_STRUCT.unpack_from(buf, GLOBAL_HEADER_OFFSET)
        if magic != SHM_OBS_MAGIC:
            raise CorruptShmFrameError(f"Invalid SHM magic 0x{magic:08x} != 0x{SHM_OBS_MAGIC:08x}")
        if version != SHM_OBS_VERSION:
            raise CorruptShmFrameError(f"Unsupported SHM version {version} != {SHM_OBS_VERSION}")
        if header_bytes != HEADER_BYTES:
            raise CorruptShmFrameError(f"Unexpected SHM header size {header_bytes} != {HEADER_BYTES}")
        if not 1 <= num_cameras <= MAX_CAMERAS:
            raise CorruptShmFrameError(f"Invalid camera count {num_cameras}")
        shapes: list[tuple[int, int, int]] = []
        keys: list[str] = []
        for i in range(num_cameras):
            h, w, c = _CAM_SHAPE_STRUCT.unpack_from(buf, CAMERA_SHAPES_OFFSET + i * _CAM_SHAPE_STRUCT.size)
            shapes.append((int(h), int(w), int(c)))
            start = CAMERA_KEYS_OFFSET + i * MAX_CAMERA_KEY_BYTES
            raw_key = bytes(buf[start : start + MAX_CAMERA_KEY_BYTES]).split(b"\x00", 1)[0]
            keys.append(raw_key.decode("utf-8"))
        try:
            spec = ShmObsSpec(
                shm_name=shm_name,
                num_slots=num_slots,
                camera_keys=tuple(keys),
                camera_shapes=tuple(shapes),
                state_dim=state_dim,
            )
        except ValueError as exc:
            raise CorruptShmFrameError(f"Invalid SHM spec in header: {exc}") from exc
        if spec.camera_order_hash64 != order_hash:
            raise CorruptShmFrameError("SHM header camera_order_hash64 mismatch")
        if spec.slot_payload_stride != slot_stride:
            raise CorruptShmFrameError(
                f"SHM slot_payload_stride mismatch ({slot_stride} != {spec.slot_payload_stride})"
            )
        if len(buf) < spec.total_shm_bytes:
            raise CorruptShmFrameError(
                f"SHM segment truncated ({len(buf)} < {spec.total_shm_bytes})"
            )
        return spec

    def _read_and_validate_global_header(self, *, expected: ShmObsSpec) -> ShmObsSpec:
        discovered = self._parse_global_header(self._shm.buf, shm_name=expected.shm_name)
        if discovered != expected:
            raise CorruptShmFrameError(f"SHM header mismatch: expected {expected!r}, got {discovered!r}")
        return discovered

    def read_slot_state(self, slot_idx: int) -> ShmSlotState:
        off = self.spec.slot_desc_offset(slot_idx) + _OFF_STATE_CODE
        code = _U32_STRUCT.unpack_from(self.buf, off)[0]
        try:
            return ShmSlotState(code)
        except ValueError as exc:
            raise CorruptShmFrameError(f"Corrupt slot state code {code} in slot {slot_idx}") from exc

    def write_slot_state(self, slot_idx: int, state: ShmSlotState) -> None:
        off = self.spec.slot_desc_offset(slot_idx) + _OFF_STATE_CODE
        _U32_STRUCT.pack_into(self.buf, off, int(state))

    def read_descriptor(self, slot_idx: int) -> SlotDescriptor:
        off = self.spec.slot_desc_offset(slot_idx)
        (
            seq,
            generation,
            capture_ts_ns,
            publish_ts_ns,
            camera_order_hash64,
            episode_hash64,
            state_code,
            flags,
            payload_crc32,
            writer_pid,
            reader_pid,
            ep_len,
            ep_raw,
        ) = _SLOT_DESC_STRUCT.unpack_from(self.buf, off)
        try:
            parsed_state = ShmSlotState(state_code)
        except ValueError as exc:
            raise CorruptShmFrameError(f"Corrupt slot state code {state_code} in slot {slot_idx}") from exc
        if ep_len > MAX_EPISODE_ID_BYTES:
            raise CorruptShmFrameError(f"Corrupt episode_id_len {ep_len} in slot {slot_idx}")
        episode_id = ep_raw[:ep_len].decode("utf-8", errors="replace")
        return SlotDescriptor(
            slot_idx=slot_idx,
            seq=int(seq),
            generation=int(generation),
            capture_ts_ns=int(capture_ts_ns),
            publish_ts_ns=int(publish_ts_ns),
            camera_order_hash64=int(camera_order_hash64),
            episode_hash64=int(episode_hash64),
            state_code=parsed_state,
            flags=int(flags),
            payload_crc32=int(payload_crc32),
            writer_pid=int(writer_pid),
            reader_pid=int(reader_pid),
            episode_id=episode_id,
        )

    def write_descriptor(self, desc: SlotDescriptor) -> None:
        off = self.spec.slot_desc_offset(desc.slot_idx)
        ep_bytes = desc.episode_id.encode("utf-8")[:MAX_EPISODE_ID_BYTES]
        ep_padded = ep_bytes.ljust(MAX_EPISODE_ID_BYTES, b"\x00")
        _SLOT_DESC_STRUCT.pack_into(
            self.buf,
            off,
            int(desc.seq),
            int(desc.generation),
            int(desc.capture_ts_ns),
            int(desc.publish_ts_ns),
            int(desc.camera_order_hash64),
            int(desc.episode_hash64),
            int(desc.state_code),
            int(desc.flags),
            int(desc.payload_crc32),
            int(desc.writer_pid),
            int(desc.reader_pid),
            len(ep_bytes),
            ep_padded,
        )

    def write_reader_pid(self, slot_idx: int, pid: int) -> None:
        off = self.spec.slot_desc_offset(slot_idx) + _OFF_READER_PID
        _U32_STRUCT.pack_into(self.buf, off, int(pid) & 0xFFFFFFFF)

    def compute_slot_crc32(self, slot_idx: int, *, has_state: bool) -> int:
        base = self.spec.slot_payload_offset(slot_idx)
        buf = self.buf
        crc = 0
        # Hash contiguous RGB cameras + FP32 state bytes without allocating copies
        rgb_end = base + self.spec.rgb_total_bytes
        mv_rgb = buf[base:rgb_end]
        try:
            crc = zlib.crc32(mv_rgb, crc)
        finally:
            mv_rgb.release()
        if has_state and self.spec.state_nbytes > 0:
            s_start = base + self.spec.state_offset
            s_end = s_start + self.spec.state_nbytes
            mv_state = buf[s_start:s_end]
            try:
                crc = zlib.crc32(mv_state, crc)
            finally:
                mv_state.release()
        return crc & 0xFFFFFFFF

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._cuda_host_addr:
            _try_cuda_host_unregister(self._cuda_host_addr)
            self._cuda_host_addr = 0
        try:
            self._shm.close()
        finally:
            if self._unlink_on_close:
                # Before track=False, an attached receiver can unregister the owner
                # from their shared tracker. Restore its set entry before unlink.
                legacy_tracker = os.name == "posix" and not _SHM_SUPPORTS_TRACK
                if legacy_tracker:
                    resource_tracker.register(self._shm._name, "shared_memory")
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    if legacy_tracker:
                        resource_tracker.unregister(self._shm._name, "shared_memory")

    def __enter__(self) -> DirectShmRing:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class ShmObservationHandle:
    """Zero-copy read handle owning one IN_USE slot until released after GPU consume."""

    def __init__(
        self,
        receiver: DirectShmReceiver,
        descriptor: SlotDescriptor,
        *,
        images: tuple[Any, ...],
        state: Any | None,
        views: list[memoryview],
        camera_keys: tuple[str, ...],
        camera_shapes: tuple[tuple[int, int, int], ...],
        deadline_budget_ms: float = 5000.0,
        temperature: float | None = None,
        action_temperature: float | None = None,
    ) -> None:
        self._receiver = receiver
        self.descriptor = descriptor
        self._images: tuple[Any, ...] | None = images
        self._state: Any | None = state
        self._views = views
        self._completion_events: list[Any] = []
        self._released = False
        self.camera_keys = camera_keys
        self.camera_shapes = camera_shapes
        self.deadline_budget_ms = float(deadline_budget_ms)
        self.temperature = temperature
        self.action_temperature = action_temperature

    @property
    def slot_idx(self) -> int:
        return self.descriptor.slot_idx

    @property
    def seq(self) -> int:
        return self.descriptor.seq

    @property
    def observation_seq(self) -> int:
        return self.descriptor.seq

    @property
    def generation(self) -> int:
        return self.descriptor.generation

    @property
    def episode_id(self) -> str:
        return self.descriptor.episode_id

    @property
    def capture_ts_ns(self) -> int:
        return self.descriptor.capture_ts_ns

    @property
    def capture_time_ns(self) -> int:
        return self.descriptor.capture_ts_ns

    @property
    def proprioception_enabled(self) -> bool:
        return self.descriptor.proprioception_enabled

    @property
    def released(self) -> bool:
        return self._released

    @property
    def images(self) -> tuple[Any, ...]:
        if self._released or self._images is None:
            raise ShmTransportError("Cannot read images from a released ShmObservationHandle")
        return self._images

    @property
    def state(self) -> Any | None:
        if self._released:
            raise ShmTransportError("Cannot read state from a released ShmObservationHandle")
        return self._state

    def register_completion_event(self, event: Any) -> None:
        """Register a CUDA/host event that must finish before this SHM slot becomes FREE."""
        if event is None:
            return
        if self._released:
            raise ShmTransportError("Cannot register completion event on a released handle")
        self._completion_events.append(event)

    def _drop_views(self) -> None:
        images = self._images
        state = self._state
        self._images = None
        self._state = None
        if images is not None:
            for item in images:
                if isinstance(item, _ShmArrayView):
                    item.release()
        if isinstance(state, _ShmArrayView):
            state.release()
        for view in self._views:
            try:
                view.release()
            except Exception:
                pass
        self._views.clear()

    def release(self, completion_event: Any = None) -> bool:
        """Wait on completion events, drop zero-copy views, then mark the SHM slot FREE."""
        if self._released:
            return False
        events = list(self._completion_events)
        self._completion_events.clear()
        if completion_event is not None:
            events.append(completion_event)
        try:
            for event in events:
                _synchronize_completion_event(event)
        finally:
            self._drop_views()
            self._released = True
            freed = self._receiver.release_slot(
                self.slot_idx,
                generation=self.generation,
                completion_event=None,
            )
        return freed

    def as_streaming_observation(self, observation_cls: Any = None) -> Any:
        """Wrap this zero-copy SHM handle in Ora's `StreamingObservation` without copying RGB."""
        if observation_cls is None:
            from ora.inference.streaming.backend import StreamingObservation

            observation_cls = StreamingObservation
        kwargs: dict[str, Any] = {
            "observation_seq": self.observation_seq,
            "capture_time_ns": self.capture_time_ns,
            "deadline_budget_ms": self.deadline_budget_ms,
            "images": self.images,
            "state": self.state,
        }
        try:
            sig = inspect.signature(observation_cls)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if has_var_kw or "proprioception_enabled" in params:
                kwargs["proprioception_enabled"] = self.proprioception_enabled
            if (has_var_kw or "temperature" in params) and self.temperature is not None:
                kwargs["temperature"] = self.temperature
            if (has_var_kw or "action_temperature" in params) and self.action_temperature is not None:
                kwargs["action_temperature"] = self.action_temperature
        except Exception:
            pass
        return observation_cls(**kwargs)

    def __enter__(self) -> ShmObservationHandle:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


def _extract_rgb_bytes(image: Any, expected_shape: tuple[int, int, int], cam_key: str) -> bytes | memoryview:
    expected_nbytes = expected_shape[0] * expected_shape[1] * expected_shape[2]
    if hasattr(image, "shape"):
        shape = tuple(int(d) for d in image.shape)
        if shape != expected_shape:
            raise CorruptShmFrameError(
                f"Camera {cam_key!r} RGB shape mismatch: expected {expected_shape}, got {shape}"
            )
    if hasattr(image, "dtype"):
        dtype_str = str(image.dtype)
        if dtype_str != "uint8":
            raise CorruptShmFrameError(
                f"Camera {cam_key!r} dtype mismatch: expected 'uint8', got {dtype_str!r}"
            )
    if isinstance(image, _ShmArrayView):
        mv = image.view
        if mv.nbytes != expected_nbytes:
            raise CorruptShmFrameError(
                f"Camera {cam_key!r} byte size mismatch: expected {expected_nbytes}, got {mv.nbytes}"
            )
        return mv
    if isinstance(image, (bytes, bytearray, memoryview)):
        mv = memoryview(image)
        if mv.ndim > 1:
            mv = mv.cast("B")
        if mv.nbytes != expected_nbytes:
            raise CorruptShmFrameError(
                f"Camera {cam_key!r} byte size mismatch: expected {expected_nbytes}, got {mv.nbytes}"
            )
        return mv
    np = _try_import_numpy()
    if np is not None and isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            raise CorruptShmFrameError(
                f"Camera {cam_key!r} dtype mismatch: expected uint8, got {image.dtype}"
            )
        if tuple(image.shape) != expected_shape:
            raise CorruptShmFrameError(
                f"Camera {cam_key!r} RGB shape mismatch: expected {expected_shape}, got {tuple(image.shape)}"
            )
        contig = np.ascontiguousarray(image, dtype=np.uint8)
        return memoryview(contig).cast("B")
    raise TypeError(f"Unsupported image payload type for camera {cam_key!r}: {type(image).__name__}")


def _extract_state_bytes(state: Any, state_dim: int) -> bytes | memoryview:
    expected_nbytes = state_dim * 4
    if state_dim == 0:
        return b""
    if isinstance(state, _ShmArrayView):
        if state.dtype != "float32" or state.shape != (state_dim,):
            raise CorruptShmFrameError(
                f"State view mismatch: expected float32 ({state_dim},), got {state.dtype} {state.shape}"
            )
        return state.view
    if isinstance(state, (bytes, bytearray, memoryview)):
        mv = memoryview(state)
        if mv.ndim > 1:
            mv = mv.cast("B")
        if mv.nbytes != expected_nbytes:
            raise CorruptShmFrameError(
                f"State byte size mismatch: expected {expected_nbytes}, got {mv.nbytes}"
            )
        return mv
    np = _try_import_numpy()
    if np is not None and isinstance(state, np.ndarray):
        if state.ndim != 1 or int(state.shape[0]) != state_dim:
            raise CorruptShmFrameError(
                f"State shape mismatch: expected ({state_dim},), got {tuple(state.shape)}"
            )
        if state.dtype == np.bool_ or not np.issubdtype(state.dtype, np.number):
            raise CorruptShmFrameError(f"State dtype must be numeric, got {state.dtype}")
        contig = np.ascontiguousarray(state, dtype=np.float32)
        return memoryview(contig).cast("B")
    if isinstance(state, array):
        if state.typecode != "f" or len(state) != state_dim:
            raise CorruptShmFrameError(
                f"State array mismatch: expected float32 len {state_dim}, got {state.typecode!r} len {len(state)}"
            )
        return memoryview(state).cast("B")
    if isinstance(state, Sequence):
        if len(state) != state_dim:
            raise CorruptShmFrameError(f"State length mismatch: expected {state_dim}, got {len(state)}")
        return struct.pack(f"<{state_dim}f", *(float(v) for v in state))
    raise TypeError(f"Unsupported state payload type: {type(state).__name__}")


class DirectShmClient:
    """Same-host producer writing triple-buffered RGB observations into POSIX SHM."""

    def __init__(
        self,
        spec: ShmObsSpec,
        *,
        create: bool = True,
        unlink_on_close: bool | None = None,
        enable_checksum: bool = False,
        default_timeout_s: float = 5.0,
        poll_interval_s: float = 0.0001,
        register_cuda_host: bool = False,
    ) -> None:
        self.ring = DirectShmRing(
            spec,
            create=create,
            unlink_on_close=unlink_on_close,
            register_cuda_host=register_cuda_host,
        )
        self.spec = self.ring.spec
        self.enable_checksum = bool(enable_checksum)
        self.default_timeout_s = float(default_timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self._generation = 0
        self._write_cursor = 0
        self._lock = threading.Lock()

    @classmethod
    def create_default(
        cls,
        *,
        shm_name: str | None = None,
        num_slots: int = DEFAULT_NUM_SLOTS,
        camera_keys: Sequence[str] = DEFAULT_CAMERA_KEYS,
        camera_shapes: Sequence[tuple[int, int, int]] = DEFAULT_CAMERA_SHAPES,
        state_dim: int = DEFAULT_STATE_DIM,
        enable_checksum: bool = False,
        register_cuda_host: bool = False,
    ) -> DirectShmClient:
        spec = ShmObsSpec(
            shm_name=shm_name or make_shm_name(),
            num_slots=num_slots,
            camera_keys=tuple(camera_keys),
            camera_shapes=tuple(camera_shapes),
            state_dim=state_dim,
        )
        return cls(
            spec,
            create=True,
            unlink_on_close=True,
            enable_checksum=enable_checksum,
            register_cuda_host=register_cuda_host,
        )

    def slot_state(self, slot_idx: int) -> ShmSlotState:
        return self.ring.read_slot_state(slot_idx)

    def is_slot_free(self, slot_idx: int) -> bool:
        return self.slot_state(slot_idx) == ShmSlotState.FREE

    def descriptor_dict(self) -> dict[str, Any]:
        return self.spec.to_handshake_dict()

    def _wait_slot_free(self, slot_idx: int, timeout_s: float) -> None:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            state = self.ring.read_slot_state(slot_idx)
            if state == ShmSlotState.FREE:
                return
            if time.monotonic() >= deadline:
                raise ShmSlotBusyError(
                    f"SHM slot {slot_idx} is still {state.name} after {timeout_s:.4f}s; refusing premature overwrite"
                )
            time.sleep(self.poll_interval_s)

    def write_frame(
        self,
        images: Sequence[Any],
        state: Any | None,
        *,
        seq: int,
        episode_id: str,
        capture_ts_ns: int | None = None,
        proprioception_enabled: bool = True,
        camera_keys: Sequence[str] | None = None,
        slot_idx: int | None = None,
        timeout_s: float | None = None,
        include_checksum: bool | None = None,
    ) -> ShmFrameRef:
        """Validate and write one RGB+state observation into a FREE triple-buffer slot."""
        if camera_keys is not None and tuple(camera_keys) != self.spec.camera_keys:
            raise CorruptShmFrameError(
                f"Camera key order mismatch: expected {self.spec.camera_keys!r}, got {tuple(camera_keys)!r}"
            )
        if len(images) != self.spec.num_cameras:
            raise CorruptShmFrameError(
                f"Expected {self.spec.num_cameras} camera images, got {len(images)}"
            )
        if int(seq) < 0:
            raise ValueError(f"seq must be >= 0, got {seq}")
        ep_str = str(episode_id)
        if not ep_str:
            raise ValueError("episode_id must be non-empty")

        rgb_views = [
            _extract_rgb_bytes(img, shape, key)
            for img, shape, key in zip(images, self.spec.camera_shapes, self.spec.camera_keys, strict=True)
        ]
        has_state = state is not None and self.spec.state_dim > 0
        state_bytes = _extract_state_bytes(state, self.spec.state_dim) if has_state else b""

        cap_ns = time.time_ns() if capture_ts_ns is None else int(capture_ts_ns)
        use_crc = self.enable_checksum if include_checksum is None else bool(include_checksum)
        wait_timeout = self.default_timeout_s if timeout_s is None else float(timeout_s)

        with self._lock:
            target_slot = (self._write_cursor % self.spec.num_slots) if slot_idx is None else int(slot_idx)
            if not 0 <= target_slot < self.spec.num_slots:
                raise IndexError(f"slot_idx {target_slot} out of range [0, {self.spec.num_slots})")
            self._wait_slot_free(target_slot, wait_timeout)

            self.ring.write_slot_state(target_slot, ShmSlotState.WRITING)
            try:
                base = self.spec.slot_payload_offset(target_slot)
                buf = self.ring.buf
                for cam_off, cam_nbytes, src in zip(
                    self.spec.camera_offsets, self.spec.camera_nbytes, rgb_views, strict=True
                ):
                    dst_start = base + cam_off
                    buf[dst_start : dst_start + cam_nbytes] = src
                if has_state and self.spec.state_nbytes > 0:
                    s_start = base + self.spec.state_offset
                    buf[s_start : s_start + self.spec.state_nbytes] = state_bytes

                crc = self.ring.compute_slot_crc32(target_slot, has_state=has_state) if use_crc else 0
                self._generation += 1
                flags = 0
                if proprioception_enabled:
                    flags |= _FLAG_PROPRIOCEPTION
                if use_crc:
                    flags |= _FLAG_HAS_CHECKSUM
                if has_state:
                    flags |= _FLAG_HAS_STATE

                desc = SlotDescriptor(
                    slot_idx=target_slot,
                    seq=int(seq),
                    generation=self._generation,
                    capture_ts_ns=cap_ns,
                    publish_ts_ns=time.time_ns(),
                    camera_order_hash64=self.spec.camera_order_hash64,
                    episode_hash64=_hash64(ep_str),
                    state_code=ShmSlotState.WRITING,
                    flags=flags,
                    payload_crc32=crc,
                    writer_pid=os.getpid(),
                    reader_pid=0,
                    episode_id=ep_str[:MAX_EPISODE_ID_BYTES],
                )
                self.ring.write_descriptor(desc)
                # Publish READY as the final write after payload + descriptor are in place.
                self.ring.write_slot_state(target_slot, ShmSlotState.READY)
                self._write_cursor = target_slot + 1
            except BaseException:
                self.ring.write_slot_state(target_slot, ShmSlotState.FREE)
                raise

        return ShmFrameRef(
            shm_name=self.spec.shm_name,
            slot_idx=target_slot,
            seq=int(seq),
            generation=self._generation,
            episode_id=ep_str,
            capture_ts_ns=cap_ns,
            camera_order_hash64=self.spec.camera_order_hash64,
            proprioception_enabled=bool(proprioception_enabled),
        )

    def close(self) -> None:
        self.ring.close()

    def __enter__(self) -> DirectShmClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class DirectShmReceiver:
    """Server-side zero-copy reader enforcing monotonic sequence and GPU-consume release safety."""

    def __init__(
        self,
        ring: DirectShmRing,
        *,
        verify_checksum: bool = False,
        poll_interval_s: float = 0.0001,
    ) -> None:
        self.ring = ring
        self.spec = ring.spec
        self.verify_checksum = bool(verify_checksum)
        self.poll_interval_s = float(poll_interval_s)
        self._lock = threading.Lock()
        self._active_generations: dict[int, int] = {}
        self._active_handles: dict[int, ShmObservationHandle] = {}
        self._last_episode_hash: int | None = None
        self._last_seq: int | None = None
        self._last_generation: int = 0

    @classmethod
    def attach(
        cls,
        shm_name: str,
        *,
        expected_camera_keys: Sequence[str] | None = None,
        expected_camera_shapes: Sequence[tuple[int, int, int]] | None = None,
        expected_state_dim: int | None = None,
        verify_checksum: bool = False,
        register_cuda_host: bool = False,
        poll_interval_s: float = 0.0001,
    ) -> DirectShmReceiver:
        ring = DirectShmRing.attach(
            shm_name,
            expected_camera_keys=expected_camera_keys,
            expected_camera_shapes=expected_camera_shapes,
            expected_state_dim=expected_state_dim,
            register_cuda_host=register_cuda_host,
        )
        return cls(ring, verify_checksum=verify_checksum, poll_interval_s=poll_interval_s)

    def reset_sequence_tracking(self) -> None:
        with self._lock:
            self._last_episode_hash = None
            self._last_seq = None

    def slot_state(self, slot_idx: int) -> ShmSlotState:
        return self.ring.read_slot_state(slot_idx)

    def _build_zero_copy_views(
        self, slot_idx: int, *, has_state: bool
    ) -> tuple[tuple[Any, ...], Any | None, list[memoryview]]:
        np = _try_import_numpy()
        base = self.spec.slot_payload_offset(slot_idx)
        buf = self.ring.buf
        views: list[memoryview] = []
        images: list[Any] = []
        try:
            for cam_off, cam_nbytes, shape in zip(
                self.spec.camera_offsets, self.spec.camera_nbytes, self.spec.camera_shapes, strict=True
            ):
                start = base + cam_off
                mv = buf[start : start + cam_nbytes]
                views.append(mv)
                if np is not None:
                    arr = np.frombuffer(mv, dtype=np.uint8).reshape(shape)
                    arr.flags.writeable = False
                    images.append(arr)
                else:
                    images.append(_ShmArrayView(mv, shape, "uint8"))

            state_obj: Any | None = None
            if has_state and self.spec.state_nbytes > 0:
                s_start = base + self.spec.state_offset
                s_mv = buf[s_start : s_start + self.spec.state_nbytes]
                views.append(s_mv)
                if np is not None:
                    arr_s = np.frombuffer(s_mv, dtype=np.float32).reshape((self.spec.state_dim,))
                    arr_s.flags.writeable = False
                    state_obj = arr_s
                else:
                    state_obj = _ShmArrayView(s_mv, (self.spec.state_dim,), "float32")
            return tuple(images), state_obj, views
        except BaseException:
            for mv in views:
                try:
                    mv.release()
                except Exception:
                    pass
            raise

    def _validate_descriptor(
        self,
        desc: SlotDescriptor,
        *,
        expected_seq: int | None,
        expected_generation: int | None,
        expected_episode_id: str | None,
        expected_camera_keys: Sequence[str] | None,
        require_monotonic: bool,
    ) -> None:
        if expected_camera_keys is not None and tuple(expected_camera_keys) != self.spec.camera_keys:
            raise CorruptShmFrameError(
                f"Camera key order mismatch: expected {tuple(expected_camera_keys)!r}, got {self.spec.camera_keys!r}"
            )
        if desc.camera_order_hash64 != self.spec.camera_order_hash64:
            raise CorruptShmFrameError(
                f"Slot {desc.slot_idx} camera_order_hash64 mismatch "
                f"(0x{desc.camera_order_hash64:016x} != 0x{self.spec.camera_order_hash64:016x})"
            )
        if expected_generation is not None and desc.generation != int(expected_generation):
            raise StaleShmFrameError(
                f"Slot {desc.slot_idx} generation mismatch: expected {expected_generation}, got {desc.generation}"
            )
        if expected_seq is not None and desc.seq != int(expected_seq):
            raise StaleShmFrameError(
                f"Slot {desc.slot_idx} seq mismatch: expected {expected_seq}, got {desc.seq}"
            )
        if expected_episode_id is not None:
            ep_str = str(expected_episode_id)
            if desc.episode_hash64 != _hash64(ep_str) or desc.episode_id != ep_str[:MAX_EPISODE_ID_BYTES]:
                raise StaleShmFrameError(
                    f"Slot {desc.slot_idx} episode mismatch: expected {ep_str!r}, got {desc.episode_id!r}"
                )
        if require_monotonic and self._last_episode_hash is not None:
            if desc.episode_hash64 == self._last_episode_hash and self._last_seq is not None:
                if desc.seq <= self._last_seq:
                    raise StaleShmFrameError(
                        f"Non-monotonic seq {desc.seq} <= last {self._last_seq} for episode {desc.episode_id!r}"
                    )
        if desc.has_checksum or self.verify_checksum:
            if not desc.has_checksum:
                raise CorruptShmFrameError(f"Slot {desc.slot_idx} missing required CRC32 checksum")
            actual_crc = self.ring.compute_slot_crc32(desc.slot_idx, has_state=desc.has_state)
            if actual_crc != desc.payload_crc32:
                raise CorruptShmFrameError(
                    f"Slot {desc.slot_idx} CRC32 mismatch: expected 0x{desc.payload_crc32:08x}, "
                    f"computed 0x{actual_crc:08x}"
                )

    def acquire_slot(
        self,
        slot_idx: int,
        *,
        expected_seq: int | None = None,
        expected_generation: int | None = None,
        expected_episode_id: str | None = None,
        expected_camera_keys: Sequence[str] | None = None,
        require_monotonic: bool = True,
        timeout_s: float = 0.0,
        deadline_budget_ms: float = 5000.0,
        temperature: float | None = None,
        action_temperature: float | None = None,
    ) -> ShmObservationHandle:
        """Acquire a READY slot as IN_USE and return zero-copy read-only views."""
        slot_idx = int(slot_idx)
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            state = self.ring.read_slot_state(slot_idx)
            if state == ShmSlotState.READY:
                break
            if time.monotonic() >= deadline:
                if state == ShmSlotState.IN_USE:
                    raise ShmSlotBusyError(f"SHM slot {slot_idx} is already IN_USE")
                raise StaleShmFrameError(f"SHM slot {slot_idx} is not READY (state={state.name})")
            time.sleep(self.poll_interval_s)

        with self._lock:
            state = self.ring.read_slot_state(slot_idx)
            if state != ShmSlotState.READY:
                if state == ShmSlotState.IN_USE:
                    raise ShmSlotBusyError(f"SHM slot {slot_idx} is already IN_USE")
                raise StaleShmFrameError(f"SHM slot {slot_idx} transitioned away from READY (state={state.name})")

            desc = self.ring.read_descriptor(slot_idx)
            self._validate_descriptor(
                desc,
                expected_seq=expected_seq,
                expected_generation=expected_generation,
                expected_episode_id=expected_episode_id,
                expected_camera_keys=expected_camera_keys,
                require_monotonic=require_monotonic,
            )

            self.ring.write_reader_pid(slot_idx, os.getpid())
            self.ring.write_slot_state(slot_idx, ShmSlotState.IN_USE)
            images, state_obj, views = self._build_zero_copy_views(slot_idx, has_state=desc.has_state)
            handle = ShmObservationHandle(
                self,
                desc,
                images=images,
                state=state_obj,
                views=views,
                camera_keys=self.spec.camera_keys,
                camera_shapes=self.spec.camera_shapes,
                deadline_budget_ms=deadline_budget_ms,
                temperature=temperature,
                action_temperature=action_temperature,
            )
            self._active_generations[slot_idx] = desc.generation
            self._active_handles[slot_idx] = handle
            self._last_episode_hash = desc.episode_hash64
            self._last_seq = desc.seq
            self._last_generation = max(self._last_generation, desc.generation)
            return handle

    def acquire_next(
        self,
        *,
        expected_episode_id: str | None = None,
        expected_camera_keys: Sequence[str] | None = None,
        require_monotonic: bool = True,
        timeout_s: float = 5.0,
    ) -> ShmObservationHandle:
        """Poll for the oldest READY slot in generation order and acquire it."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            best_slot: int | None = None
            best_gen: int | None = None
            for idx in range(self.spec.num_slots):
                if self.ring.read_slot_state(idx) == ShmSlotState.READY:
                    desc = self.ring.read_descriptor(idx)
                    if best_gen is None or desc.generation < best_gen:
                        best_gen = desc.generation
                        best_slot = idx
            if best_slot is not None:
                return self.acquire_slot(
                    best_slot,
                    expected_generation=best_gen,
                    expected_episode_id=expected_episode_id,
                    expected_camera_keys=expected_camera_keys,
                    require_monotonic=require_monotonic,
                    timeout_s=0.0,
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"No READY SHM observation arrived within {timeout_s:.3f}s")
            time.sleep(self.poll_interval_s)

    def release_slot(
        self,
        slot_idx: int,
        *,
        generation: int | None = None,
        completion_event: Any = None,
    ) -> bool:
        """Synchronize any GPU/host completion event, then transition IN_USE -> FREE."""
        if completion_event is not None:
            _synchronize_completion_event(completion_event)

        slot_idx = int(slot_idx)
        with self._lock:
            active_gen = self._active_generations.get(slot_idx)
            if generation is not None and active_gen is not None and active_gen != int(generation):
                return False
            handle = self._active_handles.pop(slot_idx, None)
            if handle is not None and not handle._released:
                handle._drop_views()
                handle._released = True
            self._active_generations.pop(slot_idx, None)
            if self.ring.closed:
                return False
            if self.ring.read_slot_state(slot_idx) != ShmSlotState.IN_USE:
                return False
            if generation is not None:
                desc = self.ring.read_descriptor(slot_idx)
                if desc.generation != int(generation):
                    return False
            self.ring.write_slot_state(slot_idx, ShmSlotState.FREE)
            return True

    def release_all_active(self) -> int:
        """Release all currently active IN_USE handles owned by this receiver."""
        with self._lock:
            active = list(self._active_handles.values())
        count = 0
        for handle in active:
            if handle.release():
                count += 1
        return count

    def close(self) -> None:
        self.release_all_active()
        self.ring.close()

    def __enter__(self) -> DirectShmReceiver:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
