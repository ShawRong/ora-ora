# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Two-process same-frame 2+1 camera-parallel VisionPeer over pinned SHM + AF_UNIX wakeups.

Splits a 3-camera observation across Actor GPU (2 cameras: cam0, cam1) and an idle
Thinker peer GPU (1 camera: cam2) using:
  - A ``cudaHostRegister``-pinned POSIX shared-memory slot for raw RGB input and
    BF16 vision embeddings (2.078 MiB for canonical 266x4096 single-camera output).
  - Blocking ``AF_UNIX`` ``SOCK_DGRAM`` + ``select`` wakeups so the Thinker peer
    listener sleeps inside the kernel at 0% CPU and zero Python GIL contention while
    the Thinker is actively reasoning.
  - Sub-microsecond ``thinker_busy`` admission control with instant local 3-camera
    fallback, late-busy race rejection, and monotonic sequence + 64-bit frame hash
    verification to guarantee zero cross-frame mixing.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import hashlib
import math
import mmap
import os
from pathlib import Path
import select
import socket
import struct
import tempfile
import threading
import time
from typing import Any, Callable

MAGIC = 0x56495450  # "VITP"
VERSION = 1
HEADER_BYTES = 4096

# Cacheline-isolated header offsets (64-byte stride avoids false sharing).
_OFF_MAGIC = 0           # <I
_OFF_VERSION = 4         # <I
_OFF_GENERATION = 8      # <Q
_OFF_CAM_H = 16          # <I
_OFF_CAM_W = 20          # <I
_OFF_CAM_C = 24          # <I
_OFF_EMB_TOKENS = 28     # <I
_OFF_EMB_DIM = 32        # <I
_OFF_THINKER_BUSY = 64   # <I  (0=IDLE, 1=BUSY_REASONING)
_OFF_SHUTDOWN = 128      # <I  (0=RUN, 1=STOP)
_OFF_REQ_SEQ = 192       # <Q
_OFF_REQ_HASH = 200      # <Q
_OFF_REQ_BACKEND = 208   # <I  (0=stock_bf16, 1=vit_w16a16_v4)
_OFF_RESP_SEQ = 256      # <Q
_OFF_RESP_HASH = 264     # <Q
_OFF_RESP_STATUS = 272   # <I  (0=NONE, 1=OK, 2=REJECTED_BUSY, 3=ERROR)
_OFF_RESP_GPU_US = 276   # <I
_OFF_SERVER_READY = 320  # <I  (1=READY)

STATUS_NONE = 0
STATUS_OK = 1
STATUS_REJECTED_BUSY = 2
STATUS_ERROR = 3

BACKEND_STOCK_BF16 = 0
BACKEND_W16A16_V4 = 1

_DOORBELL_STRUCT = struct.Struct("<QQ")  # (seq, frame_hash)
_ALIGN = 4096

DEFAULT_CAM_SHAPE = (450, 600, 3)
DEFAULT_EMB_1CAM_SHAPE = (266, 4096)
DEFAULT_VISION_PEER_DEADLINE_MS = 12.0


def validate_peer_deadline(value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError("vision_peer_deadline_ms must be finite and positive")


@dataclass(frozen=True)
class VisionPeerSpec:
    """Layout geometry for a single offloaded camera frame and its BF16 embedding."""

    cam_shape: tuple[int, int, int] = DEFAULT_CAM_SHAPE
    emb_shape: tuple[int, int] = DEFAULT_EMB_1CAM_SHAPE
    emb_elem_bytes: int = 2  # bfloat16 / float16

    def __post_init__(self) -> None:
        if len(self.cam_shape) != 3 or any(int(x) <= 0 for x in self.cam_shape):
            raise ValueError(f"cam_shape must be 3 positive ints, got {self.cam_shape!r}")
        if len(self.emb_shape) != 2 or any(int(x) <= 0 for x in self.emb_shape):
            raise ValueError(f"emb_shape must be 2 positive ints, got {self.emb_shape!r}")
        if int(self.emb_elem_bytes) <= 0:
            raise ValueError(f"emb_elem_bytes must be positive, got {self.emb_elem_bytes!r}")

    @property
    def input_nbytes(self) -> int:
        h, w, c = self.cam_shape
        return int(h) * int(w) * int(c)

    @property
    def output_nbytes(self) -> int:
        tokens, dim = self.emb_shape
        return int(tokens) * int(dim) * int(self.emb_elem_bytes)

    @property
    def input_offset(self) -> int:
        return HEADER_BYTES

    @property
    def output_offset(self) -> int:
        return ((self.input_offset + self.input_nbytes + _ALIGN - 1) // _ALIGN) * _ALIGN

    @property
    def total_shm_bytes(self) -> int:
        return ((self.output_offset + self.output_nbytes + _ALIGN - 1) // _ALIGN) * _ALIGN


@dataclass(frozen=True)
class VisionPeerPaths:
    """Short filesystem paths for SHM backing file and AF_UNIX wakeup sockets."""

    shm_path: Path
    req_sock_path: Path
    resp_sock_path: Path

    @classmethod
    def from_socket(cls, socket_path: str | Path) -> VisionPeerPaths:
        request = Path(socket_path).expanduser().absolute()
        return cls(Path(f"{request}.shm"), request, Path(f"{request}.reply"))

    @classmethod
    def for_pair(cls, pair_id: str, *, shm_dir: str | Path | None = None, sock_dir: str | Path | None = None) -> VisionPeerPaths:
        safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(pair_id))[:24] or "default"
        if shm_dir is None:
            shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
        else:
            shm_base = Path(shm_dir)
        sock_base = Path(sock_dir) if sock_dir is not None else Path(tempfile.gettempdir())
        return cls(
            shm_path=shm_base / f"ora_vp_{safe_id}.bin",
            req_sock_path=sock_base / f"ora_vp_{safe_id}_q.sock",
            resp_sock_path=sock_base / f"ora_vp_{safe_id}_r.sock",
        )


@dataclass
class VisionPeerResult:
    """Outcome of a single 3-camera encode call through VisionPeerClient."""

    embedding: Any
    wall_ms: float
    path: str  # offload_2plus1 | local_fallback_busy | local_fallback_rejected_busy | local_fallback_timeout | local_fallback_hash_mismatch
    peer_gpu_us: int = 0
    seq: int = 0


@dataclass
class VisionPeerStats:
    """Running counters for observability and admission-control diagnostics."""

    offload_hits: int = 0
    fallback_busy: int = 0
    fallback_rejected_busy: int = 0
    fallback_timeout: int = 0
    fallback_hash_mismatch: int = 0
    last_peer_gpu_us: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "offload_hits": self.offload_hits,
            "fallback_busy": self.fallback_busy,
            "fallback_rejected_busy": self.fallback_rejected_busy,
            "fallback_timeout": self.fallback_timeout,
            "fallback_hash_mismatch": self.fallback_hash_mismatch,
            "last_peer_gpu_us": self.last_peer_gpu_us,
        }


def compute_frame_hash64(seq: int, raw_bytes: bytes | memoryview | Any) -> int:
    """Fast 64-bit integrity tag tying a peer reply strictly to one frame and seq."""
    if isinstance(raw_bytes, (bytes, bytearray, memoryview)):
        mv = memoryview(raw_bytes)
        n = len(mv)
        sample = bytes(mv[:64]) + bytes(mv[n // 2 : n // 2 + 64]) + bytes(mv[max(0, n - 64) :]) if n >= 192 else bytes(mv)
    else:
        mv = memoryview(raw_bytes).cast("B")
        n = len(mv)
        sample = bytes(mv[:64]) + bytes(mv[n // 2 : n // 2 + 64]) + bytes(mv[max(0, n - 64) :]) if n >= 192 else bytes(mv)
    h = hashlib.blake2b(struct.pack("<QQ", int(seq) & 0xFFFFFFFFFFFFFFFF, n) + sample, digest_size=8)
    return int.from_bytes(h.digest(), "little", signed=False)


def _cuda_host_register(ptr: int, nbytes: int) -> bool:
    try:
        cudart = ctypes.CDLL("libcudart.so")
        cudart.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        cudart.cudaHostRegister.restype = ctypes.c_int
        # cudaHostRegisterPortable = 1
        rc = cudart.cudaHostRegister(ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes), ctypes.c_uint(1))
        return rc == 0
    except Exception:
        return False


def _cuda_host_unregister(ptr: int) -> None:
    try:
        cudart = ctypes.CDLL("libcudart.so")
        cudart.cudaHostUnregister.argtypes = [ctypes.c_void_p]
        cudart.cudaHostUnregister.restype = ctypes.c_int
        cudart.cudaHostUnregister(ctypes.c_void_p(ptr))
    except Exception:
        pass


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _bind_datagram(path: Path) -> socket.socket:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_socket():
        _unlink_quiet(path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sock.setblocking(False)
        sock.bind(str(path))
    except BaseException:
        sock.close()
        raise
    return sock


class VisionPeerShm:
    """Zero-copy POSIX shared-memory region with optional CUDA portable host pinning."""

    def __init__(
        self,
        shm_path: str | Path,
        *,
        spec: VisionPeerSpec | None = None,
        create: bool,
        exclusive: bool = False,
        generation: int = 1,
        register_cuda_host: bool = True,
        unlink_on_close: bool = False,
    ) -> None:
        self.path = Path(shm_path)
        self.spec = spec or VisionPeerSpec()
        self.create = bool(create)
        self.unlink_on_close = bool(unlink_on_close)
        self.closed = False
        self._pinned = False
        self._base_ptr = 0
        self._input_np: Any = None
        self._input_t: Any = None
        self._output_u16_np: Any = None
        self._output_t: Any = None

        total_bytes = self.spec.total_shm_bytes
        if self.create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_CREAT | os.O_RDWR | (os.O_EXCL if exclusive else os.O_TRUNC)
            self._fd = os.open(str(self.path), flags, 0o600)
        else:
            self._fd = os.open(str(self.path), os.O_RDWR)

        try:
            if self.create:
                os.ftruncate(self._fd, total_bytes)
            self._mm = mmap.mmap(self._fd, total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        except BaseException:
            os.close(self._fd)
            if self.create and exclusive:
                _unlink_quiet(self.path)
            raise
        self._c_buf = (ctypes.c_ubyte * total_bytes).from_buffer(self._mm)
        self._base_ptr = ctypes.addressof(self._c_buf)

        if self.create:
            h, w, c = self.spec.cam_shape
            toks, dim = self.spec.emb_shape
            struct.pack_into("<IIQIIIII", self._mm, _OFF_MAGIC, MAGIC, VERSION, int(generation), h, w, c, toks, dim)
            self.write_u32(_OFF_THINKER_BUSY, 0)
            self.write_u32(_OFF_SHUTDOWN, 0)
            self.write_u64(_OFF_REQ_SEQ, 0)
            self.write_u64(_OFF_REQ_HASH, 0)
            self.write_u32(_OFF_REQ_BACKEND, 0)
            self.write_u64(_OFF_RESP_SEQ, 0)
            self.write_u64(_OFF_RESP_HASH, 0)
            self.write_u32(_OFF_RESP_STATUS, STATUS_NONE)
            self.write_u32(_OFF_RESP_GPU_US, 0)
            self.write_u32(_OFF_SERVER_READY, 0)
        else:
            magic, ver, _gen, h, w, c, toks, dim = struct.unpack_from("<IIQIIIII", self._mm, _OFF_MAGIC)
            if magic != MAGIC or ver != VERSION:
                self.close()
                raise RuntimeError(f"Invalid VisionPeerShm header: magic={hex(magic)} version={ver}")
            if (h, w, c) != self.spec.cam_shape or (toks, dim) != self.spec.emb_shape:
                self.close()
                raise ValueError(
                    f"VisionPeerShm spec mismatch: file cam={(h, w, c)} emb={(toks, dim)} vs expected {self.spec}"
                )

        if register_cuda_host:
            try:
                import torch

                if torch.cuda.is_available():
                    _ = torch.empty(1, device="cuda")
                    self._pinned = _cuda_host_register(self._base_ptr, total_bytes)
            except Exception:
                self._pinned = False

    @property
    def pin_mode(self) -> str:
        return "cudaHostRegister_portable" if self._pinned else "pageable_mmap"

    @property
    def generation(self) -> int:
        return self.read_u64(_OFF_GENERATION)

    def input_view(self) -> memoryview:
        return memoryview(self._mm)[self.spec.input_offset : self.spec.input_offset + self.spec.input_nbytes]

    def output_view(self) -> memoryview:
        return memoryview(self._mm)[self.spec.output_offset : self.spec.output_offset + self.spec.output_nbytes]

    @property
    def input_np(self) -> Any:
        if self._input_np is None:
            import numpy as np

            self._input_np = np.frombuffer(
                self._mm, dtype=np.uint8, count=self.spec.input_nbytes, offset=self.spec.input_offset
            ).reshape(self.spec.cam_shape)
        return self._input_np

    @property
    def input_t(self) -> Any:
        if self._input_t is None:
            import torch

            self._input_t = torch.from_numpy(self.input_np)
        return self._input_t

    @property
    def output_u16_np(self) -> Any:
        if self._output_u16_np is None:
            import numpy as np

            self._output_u16_np = np.frombuffer(
                self._mm, dtype=np.uint16, count=self.spec.output_nbytes // 2, offset=self.spec.output_offset
            ).reshape(self.spec.emb_shape)
        return self._output_u16_np

    @property
    def output_t(self) -> Any:
        if self._output_t is None:
            import torch

            self._output_t = torch.from_numpy(self.output_u16_np).view(torch.bfloat16)
        return self._output_t

    def read_u32(self, off: int) -> int:
        return int(struct.unpack_from("<I", self._mm, off)[0])

    def write_u32(self, off: int, val: int) -> None:
        struct.pack_into("<I", self._mm, off, int(val) & 0xFFFFFFFF)

    def read_u64(self, off: int) -> int:
        return int(struct.unpack_from("<Q", self._mm, off)[0])

    def write_u64(self, off: int, val: int) -> None:
        struct.pack_into("<Q", self._mm, off, int(val) & 0xFFFFFFFFFFFFFFFF)

    def set_thinker_busy(self, busy: bool) -> None:
        self.write_u32(_OFF_THINKER_BUSY, 1 if busy else 0)

    def is_thinker_busy(self) -> bool:
        return self.read_u32(_OFF_THINKER_BUSY) != 0

    def set_server_ready(self, ready: bool) -> None:
        self.write_u32(_OFF_SERVER_READY, 1 if ready else 0)

    def is_server_ready(self) -> bool:
        return self.read_u32(_OFF_SERVER_READY) != 0

    def request_shutdown(self) -> None:
        self.write_u32(_OFF_SHUTDOWN, 1)

    def is_shutdown_requested(self) -> bool:
        return self.read_u32(_OFF_SHUTDOWN) != 0

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._input_t = None
        self._input_np = None
        self._output_t = None
        self._output_u16_np = None
        if self._pinned and self._base_ptr:
            _cuda_host_unregister(self._base_ptr)
            self._pinned = False
        try:
            del self._c_buf
        except Exception:
            pass
        try:
            self._mm.close()
        finally:
            os.close(self._fd)
            if self.unlink_on_close:
                _unlink_quiet(self.path)

    def __enter__(self) -> VisionPeerShm:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class VisionPeerServer:
    """Thinker-side blocking AF_UNIX SOCK_DGRAM listener with zero idle GIL contention.

    While Thinker is reasoning inside ``with server.thinker_busy():``, the server thread
    blocks in kernel ``select()`` with zero wakeups and zero Python GIL acquisitions.
    """

    def __init__(
        self,
        paths: VisionPeerPaths,
        encode_1cam_fn: Callable[[VisionPeerShm, int], int | None],
        *,
        spec: VisionPeerSpec | None = None,
        create_shm: bool = False,
        exclusive_shm: bool = False,
        generation: int = 1,
        register_cuda_host: bool = True,
        unlink_shm_on_close: bool = False,
    ) -> None:
        self.paths = paths
        self.encode_1cam_fn = encode_1cam_fn
        self.shm = VisionPeerShm(
            paths.shm_path,
            spec=spec,
            create=create_shm,
            exclusive=exclusive_shm,
            generation=generation,
            register_cuda_host=register_cuda_host,
            unlink_on_close=unlink_shm_on_close,
        )
        self._req_sock: socket.socket | None = None
        self._reply_sock: socket.socket | None = None
        self._stop_r, self._stop_w = os.pipe()
        os.set_blocking(self._stop_r, False)
        os.set_blocking(self._stop_w, False)
        self._thread: threading.Thread | None = None
        self._closed = False
        self._busy_lock = threading.Lock()
        self._busy_depth = 0
        self.handled_offloads = 0
        self.rejected_busy = 0
        self.errors = 0
        try:
            self._setup_sockets()
        except BaseException:
            self.close()
            raise

    def _setup_sockets(self) -> None:
        self._req_sock = _bind_datagram(self.paths.req_sock_path)
        self._reply_sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._reply_sock.setblocking(False)

    @contextmanager
    def thinker_busy(self):
        """Mark Thinker GPU busy for active reasoning; Actor skips offload instantaneously."""
        with self._busy_lock:
            self._busy_depth += 1
            self.shm.set_thinker_busy(True)
        try:
            yield
        finally:
            with self._busy_lock:
                self._busy_depth = max(0, self._busy_depth - 1)
                if self._busy_depth == 0:
                    self.shm.set_thinker_busy(False)

    def _notify_reply(self, seq: int, frame_hash: int) -> None:
        if self._reply_sock is None:
            return
        try:
            self._reply_sock.sendto(
                _DOORBELL_STRUCT.pack(int(seq) & 0xFFFFFFFFFFFFFFFF, int(frame_hash) & 0xFFFFFFFFFFFFFFFF),
                str(self.paths.resp_sock_path),
            )
        except OSError:
            pass

    def _handle_one_request(self, req_seq: int, req_hash: int) -> None:
        shm = self.shm
        if shm.is_thinker_busy():
            self.rejected_busy += 1
            shm.write_u64(_OFF_RESP_HASH, req_hash)
            shm.write_u32(_OFF_RESP_GPU_US, 0)
            shm.write_u32(_OFF_RESP_STATUS, STATUS_REJECTED_BUSY)
            shm.write_u64(_OFF_RESP_SEQ, req_seq)
            self._notify_reply(req_seq, req_hash)
            return

        backend = shm.read_u32(_OFF_REQ_BACKEND)
        t0 = time.perf_counter()
        try:
            gpu_us = self.encode_1cam_fn(shm, backend)
            if gpu_us is None:
                gpu_us = int((time.perf_counter() - t0) * 1e6)
            self.handled_offloads += 1
            shm.write_u64(_OFF_RESP_HASH, req_hash)
            shm.write_u32(_OFF_RESP_GPU_US, int(gpu_us))
            shm.write_u32(_OFF_RESP_STATUS, STATUS_OK)
            shm.write_u64(_OFF_RESP_SEQ, req_seq)
        except Exception:
            self.errors += 1
            shm.write_u64(_OFF_RESP_HASH, req_hash)
            shm.write_u32(_OFF_RESP_GPU_US, 0)
            shm.write_u32(_OFF_RESP_STATUS, STATUS_ERROR)
            shm.write_u64(_OFF_RESP_SEQ, req_seq)
        self._notify_reply(req_seq, req_hash)

    def serve_forever(self) -> None:
        """Block in kernel select() waiting for AF_UNIX doorbells until stop() or shutdown."""
        assert self._req_sock is not None
        last_seq = 0
        self.shm.set_server_ready(True)
        req_fd = self._req_sock.fileno()
        while not self._closed and not self.shm.is_shutdown_requested():
            readable, _, _ = select.select([req_fd, self._stop_r], [], [], 0.25)
            if not readable:
                continue
            if self._stop_r in readable:
                try:
                    os.read(self._stop_r, 64)
                except OSError:
                    pass
                break
            if req_fd in readable:
                # Drain queued datagrams and process the latest request sequence.
                got_dgram = False
                while True:
                    try:
                        data = self._req_sock.recv(64)
                    except BlockingIOError:
                        break
                    except OSError:
                        break
                    if len(data) >= _DOORBELL_STRUCT.size:
                        got_dgram = True
                if not got_dgram or self.shm.is_shutdown_requested():
                    continue
                req_seq = self.shm.read_u64(_OFF_REQ_SEQ)
                if req_seq == 0 or req_seq == last_seq:
                    continue
                last_seq = req_seq
                req_hash = self.shm.read_u64(_OFF_REQ_HASH)
                self._handle_one_request(req_seq, req_hash)

    def start_background(self) -> threading.Thread:
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        self._thread = threading.Thread(target=self.serve_forever, name="ora-vision-peer", daemon=True)
        self._thread.start()
        return self._thread

    def stop(self, timeout_s: float = 5.0) -> None:
        if not self._closed:
            self.shm.set_server_ready(False)
            self.shm.request_shutdown()
            try:
                os.write(self._stop_w, b"x")
            except OSError:
                pass
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=timeout_s)

    def close(self) -> None:
        if self._closed:
            return
        self.stop()
        self._closed = True
        for s in (self._req_sock, self._reply_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        if self._req_sock is not None:
            _unlink_quiet(self.paths.req_sock_path)
        self._req_sock = None
        self._reply_sock = None
        for fd in (self._stop_r, self._stop_w):
            try:
                os.close(fd)
            except OSError:
                pass
        self.shm.close()

    def __enter__(self) -> VisionPeerServer:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class VisionPeerClient:
    """Actor-side 2+1 coordinator with blocking AF_UNIX reply wait and instant local fallback."""

    def __init__(
        self,
        paths: VisionPeerPaths,
        *,
        spec: VisionPeerSpec | None = None,
        create_shm: bool = False,
        generation: int = 1,
        register_cuda_host: bool = True,
        unlink_shm_on_close: bool = False,
    ) -> None:
        self.paths = paths
        self.shm = VisionPeerShm(
            paths.shm_path,
            spec=spec,
            create=create_shm,
            generation=generation,
            register_cuda_host=register_cuda_host,
            unlink_on_close=unlink_shm_on_close,
        )
        self.stats = VisionPeerStats()
        # A recaptured actor can reconnect to the same live single-slot server.
        self._seq = self.shm.read_u64(_OFF_REQ_SEQ)
        self._closed = False
        self._resp_sock: socket.socket | None = None
        self._send_sock: socket.socket | None = None
        try:
            self._setup_sockets()
        except BaseException:
            self.close()
            raise

    def _setup_sockets(self) -> None:
        self._resp_sock = _bind_datagram(self.paths.resp_sock_path)
        self._send_sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._send_sock.setblocking(False)

    def wait_server_ready(self, timeout_s: float = 30.0) -> bool:
        deadline = time.perf_counter() + float(timeout_s)
        while time.perf_counter() < deadline:
            if self.shm.is_server_ready() and self.paths.req_sock_path.exists():
                return True
            time.sleep(0.01)
        return False

    def _drain_stale_replies(self) -> None:
        if self._resp_sock is None:
            return
        while True:
            try:
                self._resp_sock.recv(64)
            except BlockingIOError:
                return
            except OSError:
                return

    def _wait_reply(self, expected_seq: int, timeout_ms: float) -> bool:
        assert self._resp_sock is not None
        deadline = time.perf_counter() + max(0.0, float(timeout_ms)) * 1e-3
        # Fast path: reply already landed while Actor ran its 2-camera ViT!
        if self.shm.read_u64(_OFF_RESP_SEQ) == expected_seq:
            self._drain_stale_replies()
            return True
        resp_fd = self._resp_sock.fileno()
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                return self.shm.read_u64(_OFF_RESP_SEQ) == expected_seq
            readable, _, _ = select.select([resp_fd], [], [], rem)
            if readable:
                while True:
                    try:
                        data = self._resp_sock.recv(64)
                    except BlockingIOError:
                        break
                    except OSError:
                        break
                    if len(data) >= _DOORBELL_STRUCT.size:
                        r_seq, _ = _DOORBELL_STRUCT.unpack_from(data, 0)
                        if r_seq == expected_seq and self.shm.read_u64(_OFF_RESP_SEQ) == expected_seq:
                            return True
            if self.shm.read_u64(_OFF_RESP_SEQ) == expected_seq:
                return True

    def encode_3cam(
        self,
        cam01_input: Any,
        cam2_raw: Any,
        *,
        local_2cam_launch_fn: Callable[[Any], Any],
        local_3cam_fn: Callable[[], Any],
        join_fn: Callable[[Any, VisionPeerShm], Any],
        sync_2cam_on_fallback_fn: Callable[[], None] | None = None,
        backend: int = BACKEND_W16A16_V4,
        timeout_ms: float = 25.0,
        bypass_busy_check: bool = False,
        deadline_ms: float | None = None,
    ) -> VisionPeerResult:
        """Run same-frame 2+1 camera-parallel encode with automatic busy/error fallback."""
        t0 = time.perf_counter()
        if deadline_ms is not None:
            validate_peer_deadline(deadline_ms)
        # A timed-out reader still owns this slot, even across an Actor recapture.
        pending = deadline_ms is not None and self.shm.read_u64(_OFF_RESP_SEQ) != self._seq
        if pending or (not bypass_busy_check and (self.shm.is_thinker_busy() or not self.shm.is_server_ready())):
            self.stats.fallback_busy += 1
            out3 = local_3cam_fn()
            return VisionPeerResult(out3, (time.perf_counter() - t0) * 1000.0, "local_fallback_busy", 0, self._seq)

        self._seq += 1
        seq = self._seq
        # Write camera 2 raw RGB into pinned SHM input buffer.
        if isinstance(cam2_raw, (bytes, bytearray, memoryview)):
            mv = self.shm.input_view()
            mv[:] = cam2_raw
            fhash = compute_frame_hash64(seq, cam2_raw)
        else:
            self.shm.input_np[:] = cam2_raw
            fhash = compute_frame_hash64(seq, self.shm.input_np)

        self._drain_stale_replies()
        self.shm.write_u64(_OFF_REQ_HASH, fhash)
        self.shm.write_u32(_OFF_REQ_BACKEND, int(backend))
        self.shm.write_u64(_OFF_REQ_SEQ, seq)

        # Wake Thinker listener via 16-byte AF_UNIX datagram doorbell.
        assert self._send_sock is not None
        try:
            self._send_sock.sendto(_DOORBELL_STRUCT.pack(seq, fhash), str(self.paths.req_sock_path))
        except OSError:
            if deadline_ms is not None:
                # No reader was woken. Leave the slot available for the next attempt.
                self._seq -= 1
                self.shm.write_u64(_OFF_REQ_SEQ, self._seq)
            self.stats.fallback_busy += 1
            out3 = local_3cam_fn()
            return VisionPeerResult(out3, (time.perf_counter() - t0) * 1000.0, "local_fallback_busy", 0, seq)

        # Immediately overlap Actor's 2-camera ViT with Thinker's 1-camera ViT!
        handle_2cam = local_2cam_launch_fn(cam01_input)

        # The optional end-to-end budget includes staging, notification and local launch.
        if deadline_ms is not None:
            timeout_ms = max(0.0, deadline_ms - (time.perf_counter() - t0) * 1000.0)
        if not self._wait_reply(seq, timeout_ms):
            if sync_2cam_on_fallback_fn is not None:
                sync_2cam_on_fallback_fn()
            self.stats.fallback_timeout += 1
            out3 = local_3cam_fn()
            return VisionPeerResult(out3, (time.perf_counter() - t0) * 1000.0, "local_fallback_timeout", 0, seq)

        status = self.shm.read_u32(_OFF_RESP_STATUS)
        resp_hash = self.shm.read_u64(_OFF_RESP_HASH)
        peer_gpu_us = self.shm.read_u32(_OFF_RESP_GPU_US)
        if status != STATUS_OK or resp_hash != fhash:
            if sync_2cam_on_fallback_fn is not None:
                sync_2cam_on_fallback_fn()
            if status == STATUS_REJECTED_BUSY:
                self.stats.fallback_rejected_busy += 1
                path = "local_fallback_rejected_busy"
            else:
                self.stats.fallback_hash_mismatch += 1
                path = "local_fallback_hash_mismatch"
            out3 = local_3cam_fn()
            return VisionPeerResult(out3, (time.perf_counter() - t0) * 1000.0, path, 0, seq)

        joined = join_fn(handle_2cam, self.shm)
        self.stats.offload_hits += 1
        self.stats.last_peer_gpu_us = peer_gpu_us
        return VisionPeerResult(joined, (time.perf_counter() - t0) * 1000.0, "offload_2plus1", peer_gpu_us, seq)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for s in (self._resp_sock, self._send_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        if self._resp_sock is not None:
            _unlink_quiet(self.paths.resp_sock_path)
        self._resp_sock = None
        self._send_sock = None
        self.shm.close()

    def __enter__(self) -> VisionPeerClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
