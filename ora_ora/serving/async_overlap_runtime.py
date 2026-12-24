# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Overlap observation decoding, GPU transfers and plan delivery with Actor execution."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import os
import queue
import threading
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

try:
    from torchvision.io import decode_jpeg as _tv_decode_jpeg  # type: ignore
except Exception:
    _tv_decode_jpeg = None

try:
    import cv2 as _cv2  # type: ignore
except Exception:
    _cv2 = None


class CausalArrivalViolationError(RuntimeError):
    """Raised when a caller attempts to pre-decode a future frame before its arrival timestamp."""


DEFAULT_CAMERA_SHAPES: tuple[tuple[int, int, int], ...] = (
    (450, 600, 3),
    (450, 600, 3),
    (450, 600, 3),
)
VALID_OVERLAP_MODES: tuple[str, ...] = ("bounded_wait", "async_zero_stall")
VALID_DECODER_BACKENDS: tuple[str, ...] = ("auto", "torchvision", "pil", "cv2")


def _pct_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def resolve_decoder_backend(backend: str = "auto") -> str:
    b = str(backend).strip().lower()
    if b not in VALID_DECODER_BACKENDS:
        raise ValueError(f"Unsupported decoder backend: {backend!r} (expected {VALID_DECODER_BACKENDS})")
    if b == "auto":
        return "torchvision" if _tv_decode_jpeg is not None else "pil"
    if b == "torchvision" and _tv_decode_jpeg is None:
        return "pil"
    if b == "cv2" and _cv2 is None:
        return "pil"
    return b


# Decode HWC uint8 RGB into an optional output buffer using PIL bicubic resizing.
def decode_jpeg_exact(
    raw_jpeg: bytes | bytearray | memoryview,
    expected_shape: tuple[int, int, int] = (450, 600, 3),
    *,
    backend: str = "auto",
    out_buf: np.ndarray | None = None,
) -> np.ndarray:
    exp_h, exp_w, exp_c = int(expected_shape[0]), int(expected_shape[1]), int(expected_shape[2])
    if exp_c != 3:
        raise ValueError(f"Only 3-channel RGB expected_shape supported, got {expected_shape}")
    eff_backend = resolve_decoder_backend(backend)

    arr: np.ndarray
    if eff_backend == "torchvision" and _tv_decode_jpeg is not None:
        raw_bytes = raw_jpeg if isinstance(raw_jpeg, (bytes, bytearray)) else bytes(raw_jpeg)
        buf_u8 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
        chw = _tv_decode_jpeg(buf_u8)  # [3, H, W] uint8 RGB
        if chw.ndim == 3 and chw.shape[0] == 3 and chw.shape[1] == exp_h and chw.shape[2] == exp_w:
            if out_buf is not None:
                # Copy directly into pre-allocated HWC buffer via transposed torch view (zero extra numpy copy)
                out_t = torch.from_numpy(out_buf)
                out_t.copy_(chw.permute(1, 2, 0))
                return out_buf
            return chw.permute(1, 2, 0).contiguous().numpy()
        # Shape mismatch -> exact PIL bicubic resize to match Ora preprocessing
        hwc = chw.permute(1, 2, 0).contiguous().numpy()
        with Image.fromarray(hwc, mode="RGB") as im:
            im_rs = im.resize((exp_w, exp_h), resample=Image.Resampling.BICUBIC)
            arr = np.asarray(im_rs, dtype=np.uint8)
    elif eff_backend == "cv2" and _cv2 is not None:
        raw_np = np.frombuffer(raw_jpeg, dtype=np.uint8)
        bgr = _cv2.imdecode(raw_np, _cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("cv2.imdecode failed on JPEG payload")
        rgb = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)
        if rgb.shape != (exp_h, exp_w, 3):
            with Image.fromarray(rgb, mode="RGB") as im:
                im_rs = im.resize((exp_w, exp_h), resample=Image.Resampling.BICUBIC)
                arr = np.asarray(im_rs, dtype=np.uint8)
        else:
            arr = rgb
    else:
        with Image.open(io.BytesIO(raw_jpeg), formats=("JPEG",)) as im:
            rgb_im = im if im.mode == "RGB" else im.convert("RGB")
            if (rgb_im.height, rgb_im.width) != (exp_h, exp_w):
                rgb_im = rgb_im.resize((exp_w, exp_h), resample=Image.Resampling.BICUBIC)
            arr = np.asarray(rgb_im, dtype=np.uint8)

    if out_buf is not None:
        np.copyto(out_buf, arr)
        return out_buf
    return np.ascontiguousarray(arr, dtype=np.uint8)


# 1. Double-Buffered Async Observation Pre-decode & Pinned H2D Prefetch
@dataclass
class PredecodedFrame:
    """One pre-decoded 3-camera observation residing in a double-buffer slot."""

    slot_idx: int
    frame_seq: int
    images_host: torch.Tensor  # [num_cams, H, W, 3] uint8 (pinned when CUDA active)
    images_device: torch.Tensor | None  # [num_cams, H, W, 3] uint8 on GPU when H2D enabled
    h2d_event: Any | None  # torch.cuda.Event recorded on dedicated H2D stream
    state_f32: np.ndarray | None
    frame_sha256: str | None
    decode_ms: float
    h2d_launch_ms: float
    exposed_wait_ms: float
    backend: str

    def wait_h2d_on_current_stream(self) -> None:
        """Synchronize current CUDA compute stream with async H2D copy without host stall."""
        if self.h2d_event is not None and torch.cuda.is_available():
            torch.cuda.current_stream(self.images_device.device).wait_event(self.h2d_event)

    def images_numpy(self) -> np.ndarray:
        """Zero-copy numpy view of decoded `[num_cams, H, W, 3]` uint8 host tensor."""
        return self.images_host.numpy()


@dataclass
class _PrefetchJob:
    slot_idx: int
    frame_seq: int
    jpegs: tuple[bytes, ...]
    state_f32: np.ndarray | None
    frame_sha256: str | None


class DoubleBufferedObsPrefetcher:
    """Decode into alternating buffers. Release each slot after the Actor consumes it."""

    def __init__(
        self,
        *,
        camera_shapes: tuple[tuple[int, int, int], ...] = DEFAULT_CAMERA_SHAPES,
        num_slots: int = 2,
        decoder_backend: str = "auto",
        cam_workers: int = 3,
        pin_memory: bool = True,
        enable_cuda_h2d: bool = True,
        enforce_causal_arrival: bool = True,
        device: str | torch.device | None = None,
    ) -> None:
        if num_slots < 2:
            raise ValueError(f"Double buffering requires num_slots >= 2, got {num_slots}")
        shapes = tuple((int(s[0]), int(s[1]), int(s[2])) for s in camera_shapes)
        if not shapes:
            raise ValueError("camera_shapes must be non-empty")
        first_shape = shapes[0]
        if any(s != first_shape for s in shapes):
            raise ValueError(f"Uniform camera shapes required for contiguous buffer, got {shapes}")

        self.camera_shapes = shapes
        self.num_cams = len(shapes)
        self.cam_h, self.cam_w, self.cam_c = first_shape
        self.num_slots = int(num_slots)
        self.decoder_backend = resolve_decoder_backend(decoder_backend)
        self.cam_workers = max(1, min(int(cam_workers), self.num_cams))
        self.enforce_causal_arrival = bool(enforce_causal_arrival)

        cuda_ok = (
            os.environ.get("CUDA_VISIBLE_DEVICES", None) != ""
            and torch.cuda.is_available()
        )
        self.use_cuda_h2d = bool(enable_cuda_h2d and cuda_ok)
        self.use_pinned = bool(pin_memory and cuda_ok)
        self.device = torch.device(device or ("cuda:0" if self.use_cuda_h2d else "cpu"))

        # Pre-allocate contiguous double-buffered host memory (pinned when CUDA active)
        self._host_buf = torch.empty(
            (self.num_slots, self.num_cams, self.cam_h, self.cam_w, self.cam_c),
            dtype=torch.uint8,
            pin_memory=self.use_pinned,
        )
        self._host_np = self._host_buf.numpy()

        # Pre-allocate GPU double buffer + dedicated H2D copy stream when CUDA is active
        self._device_buf: torch.Tensor | None = None
        self._h2d_stream: Any | None = None
        self._h2d_events: list[Any | None] = [None] * self.num_slots
        if self.use_cuda_h2d:
            self._device_buf = torch.empty(
                (self.num_slots, self.num_cams, self.cam_h, self.cam_w, self.cam_c),
                dtype=torch.uint8,
                device=self.device,
            )
            self._h2d_stream = torch.cuda.Stream(device=self.device)
            self._h2d_events = [torch.cuda.Event(enable_timing=False) for _ in range(self.num_slots)]

        # Per-slot synchronization primitives (prevents producer overwriting active consumer slot)
        self._lock = threading.Lock()
        self._slot_free: list[threading.Event] = [threading.Event() for _ in range(self.num_slots)]
        for ev in self._slot_free:
            ev.set()
        self._ready_cond = threading.Condition(self._lock)
        self._ready_frames: dict[int, PredecodedFrame] = {}
        self._errors: dict[int, BaseException] = {}
        self._active_slot_owner: dict[int, int] = {}

        self._job_q: queue.Queue[_PrefetchJob | None] = queue.Queue()
        self._cam_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=self.cam_workers, thread_name_prefix="ora-jpeg-cam")
            if self.cam_workers > 1
            else None
        )
        self._closed = False
        self._worker = threading.Thread(target=self._worker_loop, name="ora-obs-prefetch", daemon=True)
        self._worker.start()

        self._decode_ms_samples: list[float] = []
        self._h2d_launch_ms_samples: list[float] = []
        self._exposed_wait_ms_samples: list[float] = []
        self._prefetch_ready_hits: int = 0
        self._total_acquired: int = 0

    def __enter__(self) -> "DoubleBufferedObsPrefetcher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _decode_one_cam(self, args: tuple[int, bytes, np.ndarray]) -> None:
        cam_idx, raw_jpeg, dst_view = args
        decode_jpeg_exact(
            raw_jpeg,
            expected_shape=self.camera_shapes[cam_idx],
            backend=self.decoder_backend,
            out_buf=dst_view,
        )

    def _worker_loop(self) -> None:
        while True:
            job = self._job_q.get()
            if job is None:
                return
            slot_idx = job.slot_idx
            try:
                # Wait until consumer has released this double-buffer slot
                self._slot_free[slot_idx].wait()
                self._slot_free[slot_idx].clear()

                t_dec0 = time.perf_counter()
                slot_np = self._host_np[slot_idx]
                if len(job.jpegs) != self.num_cams:
                    raise ValueError(f"Expected {self.num_cams} camera JPEGs, got {len(job.jpegs)}")

                if self._cam_pool is not None:
                    tasks = [(i, job.jpegs[i], slot_np[i]) for i in range(self.num_cams)]
                    list(self._cam_pool.map(self._decode_one_cam, tasks))
                else:
                    for i in range(self.num_cams):
                        decode_jpeg_exact(
                            job.jpegs[i],
                            expected_shape=self.camera_shapes[i],
                            backend=self.decoder_backend,
                            out_buf=slot_np[i],
                        )
                decode_ms = (time.perf_counter() - t_dec0) * 1e3

                h2d_launch_ms = 0.0
                dev_view = None
                h2d_ev = None
                if self.use_cuda_h2d and self._device_buf is not None and self._h2d_stream is not None:
                    t_h0 = time.perf_counter()
                    dev_view = self._device_buf[slot_idx]
                    h2d_ev = self._h2d_events[slot_idx]
                    with torch.cuda.stream(self._h2d_stream):
                        dev_view.copy_(self._host_buf[slot_idx], non_blocking=True)
                        h2d_ev.record(self._h2d_stream)
                    h2d_launch_ms = (time.perf_counter() - t_h0) * 1e3

                frame = PredecodedFrame(
                    slot_idx=slot_idx,
                    frame_seq=job.frame_seq,
                    images_host=self._host_buf[slot_idx],
                    images_device=dev_view,
                    h2d_event=h2d_ev,
                    state_f32=job.state_f32,
                    frame_sha256=job.frame_sha256,
                    decode_ms=round(decode_ms, 4),
                    h2d_launch_ms=round(h2d_launch_ms, 4),
                    exposed_wait_ms=0.0,
                    backend=self.decoder_backend,
                )
                with self._ready_cond:
                    self._ready_frames[job.frame_seq] = frame
                    self._active_slot_owner[slot_idx] = job.frame_seq
                    self._ready_cond.notify_all()
            except BaseException as exc:
                self._slot_free[slot_idx].set()
                with self._ready_cond:
                    self._errors[job.frame_seq] = exc
                    self._ready_cond.notify_all()

    # Queue a frame for prefetch after checking its arrival time.
    def submit_async(
        self,
        frame_seq: int,
        jpegs: list[bytes] | tuple[bytes, ...],
        *,
        state_f32: np.ndarray | None = None,
        frame_sha256: str | None = None,
        arrival_t_rel_ms: float | None = None,
        clock_elapsed_ms: float | None = None,
    ) -> int:
        if self._closed:
            raise RuntimeError("DoubleBufferedObsPrefetcher is closed")
        if (
            self.enforce_causal_arrival
            and arrival_t_rel_ms is not None
            and clock_elapsed_ms is not None
            and float(arrival_t_rel_ms) > float(clock_elapsed_ms) + 1e-3
        ):
            raise CausalArrivalViolationError(
                f"Anti-cheat violation: frame_seq={frame_seq} arrival_t_rel_ms={arrival_t_rel_ms:.3f} "
                f"> clock_elapsed_ms={clock_elapsed_ms:.3f} (frame has not arrived)"
            )
        slot_idx = int(frame_seq) % self.num_slots
        job = _PrefetchJob(
            slot_idx=slot_idx,
            frame_seq=int(frame_seq),
            jpegs=tuple(bytes(x) for x in jpegs),
            state_f32=None if state_f32 is None else np.asarray(state_f32, dtype=np.float32),
            frame_sha256=frame_sha256,
        )
        self._job_q.put(job)
        return slot_idx

    def acquire(self, frame_seq: int, timeout_s: float = 10.0) -> PredecodedFrame:
        """Acquire pre-decoded frame `frame_seq`, measuring exact exposed critical-path wait ms."""
        seq = int(frame_seq)
        t_wait0 = time.perf_counter()
        already_ready = False
        with self._ready_cond:
            already_ready = seq in self._ready_frames
            deadline = t_wait0 + float(timeout_s)
            while seq not in self._ready_frames and seq not in self._errors:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    raise TimeoutError(f"Timed out waiting for prefetched frame_seq={seq}")
                self._ready_cond.wait(timeout=rem)
            if seq in self._errors:
                raise self._errors.pop(seq)
            frame = self._ready_frames.pop(seq)

        exposed_ms = (time.perf_counter() - t_wait0) * 1e3
        frame.exposed_wait_ms = round(exposed_ms, 4)
        self._decode_ms_samples.append(frame.decode_ms)
        self._h2d_launch_ms_samples.append(frame.h2d_launch_ms)
        self._exposed_wait_ms_samples.append(exposed_ms)
        self._total_acquired += 1
        if already_ready:
            self._prefetch_ready_hits += 1
        return frame

    def release(self, slot_idx: int) -> None:
        """Mark double-buffer slot `slot_idx` free so the producer can decode the next frame into it."""
        self._slot_free[int(slot_idx)].set()

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.decoder_backend,
            "cam_workers": self.cam_workers,
            "num_slots": self.num_slots,
            "use_pinned": self.use_pinned,
            "use_cuda_h2d": self.use_cuda_h2d,
            "total_acquired": self._total_acquired,
            "prefetch_ready_hits": self._prefetch_ready_hits,
            "prefetch_hit_rate": round(self._prefetch_ready_hits / max(1, self._total_acquired), 4),
            "decode_ms": _pct_summary(self._decode_ms_samples),
            "h2d_launch_ms": _pct_summary(self._h2d_launch_ms_samples),
            "exposed_wait_ms": _pct_summary(self._exposed_wait_ms_samples),
            # Excluding frame 0 cold start (t >= 1 steady-state overlap)
            "steady_state_exposed_wait_ms": _pct_summary(self._exposed_wait_ms_samples[1:]),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for ev in self._slot_free:
            ev.set()
        self._job_q.put(None)
        self._worker.join(timeout=5.0)
        if self._cam_pool is not None:
            self._cam_pool.shutdown(wait=True)
            self._cam_pool = None


# 2. True Async Thinker-Actor Execution Overlap (`async_zero_stall`)
@dataclass
class StalenessPhaseGateConfig:
    enabled: bool = True
    max_stale_chunks: int = 8
    joint_delta_thresh: float = 0.85
    motion_defer_thresh: float = 0.35
    max_phase_defers: int = 3


@dataclass
class PlanArtifact:
    """Atomic plan produced by background Thinker awaiting injection at next chunk boundary."""

    event_idx: int
    trigger_chunk: int
    trigger_turn: Any
    trigger_state: np.ndarray | None
    body: str
    dispatched_at_s: float
    completed_at_s: float
    think_ms: float
    ev_rec: dict[str, Any]
    defer_cnt: int = 0


class AsyncPlanMailbox:
    """Keep only the latest unconsumed plan for the next action boundary."""

    def __init__(self) -> None:
        self._slot: PlanArtifact | None = None
        self.published_count: int = 0
        self.superseded_count: int = 0
        self.requeued_count: int = 0

    def publish(self, plan: PlanArtifact) -> PlanArtifact | None:
        """Atomically publish a freshly completed Thinker plan; returns superseded plan if any."""
        old = self._slot
        if old is not None and not old.ev_rec.get("injected"):
            old.ev_rec["skip_reason"] = "superseded"
            self.superseded_count += 1
        self._slot = plan
        self.published_count += 1
        return old

    def take_ready(self) -> PlanArtifact | None:
        """Atomically pop the ready plan at the current chunk boundary (non-blocking)."""
        plan = self._slot
        self._slot = None
        return plan

    def peek(self) -> PlanArtifact | None:
        return self._slot

    def requeue_deferred(self, plan: PlanArtifact) -> bool:
        """Re-queue a phase-deferred plan only if no newer plan arrived while evaluating."""
        if self._slot is not None:
            if not plan.ev_rec.get("injected"):
                plan.ev_rec["skip_reason"] = "superseded"
                self.superseded_count += 1
            return False
        plan.defer_cnt += 1
        self._slot = plan
        self.requeued_count += 1
        return True


# Return an inject, defer or drop decision and the measured lag and motion.
def evaluate_staleness_phase_gate(
    plan: PlanArtifact,
    *,
    curr_chunk: int,
    curr_state: np.ndarray | None,
    last_motion_norm: float,
    is_opening: bool,
    cfg: StalenessPhaseGateConfig,
) -> tuple[str, dict[str, Any]]:
    lag_chunks = int(curr_chunk) - int(plan.trigger_chunk)
    staleness_ms = max(0.0, (time.perf_counter() - plan.dispatched_at_s) * 1e3)
    meta: dict[str, Any] = {
        "lag_chunks": lag_chunks,
        "staleness_ms": round(staleness_ms, 3),
        "joint_delta": None,
        "motion_norm": round(float(last_motion_norm), 4),
    }

    if not plan.body:
        return "drop_empty", meta

    if is_opening or not cfg.enabled:
        return "inject", meta

    if lag_chunks > int(cfg.max_stale_chunks):
        return "drop_stale_lag", meta

    if (
        plan.trigger_state is not None
        and curr_state is not None
        and curr_state.size == plan.trigger_state.size
        and curr_state.size > 0
    ):
        jdelta = float(np.max(np.abs(curr_state - plan.trigger_state)))
        meta["joint_delta"] = round(jdelta, 4)
        if jdelta > float(cfg.joint_delta_thresh):
            return "drop_joint_delta", meta

    if float(last_motion_norm) > float(cfg.motion_defer_thresh) and int(plan.defer_cnt) < int(cfg.max_phase_defers):
        return "defer", meta

    return "inject", meta
