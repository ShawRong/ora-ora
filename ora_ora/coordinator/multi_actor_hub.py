"""One serialized Thinker serving independent robot episodes on one asyncio loop."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

from ora_ora.connectors import (
    CANONICAL_ORA_GDN_SPEC,
    ConnectorConfig,
    GdnStatePayload,
    GdnStateSpec,
    PinnedShmConnector,
    StateConnectorError,
    TransferReceipt,
)
from ora_ora.coordinator.bounded_wait import PrefillInjection, sanitize_thought
from ora_ora.coordinator.phase_gate import PendingThought, PhaseGateConfig, StalenessPhaseGate


@dataclass(frozen=True)
class RobotPolicy:
    w_wait_ms: float = 0.0
    phase_gate: PhaseGateConfig = field(default_factory=PhaseGateConfig)

    def __post_init__(self) -> None:
        if not math.isfinite(self.w_wait_ms) or self.w_wait_ms < 0:
            raise ValueError("w_wait_ms must be finite and nonnegative")


@dataclass(frozen=True)
class ThinkRequest:
    robot_id: str
    seq: int
    chunk: int
    state: tuple[float, ...]
    shm_dir: Path
    observation: Any = None
    snapshot: GdnStatePayload | None = None
    queue_wait_ms: float = 0.0

    @property
    def is_opening(self) -> bool:
        return self.chunk == 0


@dataclass(frozen=True)
class ThinkResult:
    text: str
    imported: TransferReceipt | None = None


@dataclass
class _Job:
    request: ThinkRequest
    deadline: float
    done: asyncio.Future[ThinkResult]
    exported: TransferReceipt | None = None
    queued_at: float = 0.0
    bypasses: int = 0


@dataclass
class _Robot:
    policy: RobotPolicy
    gate: StalenessPhaseGate
    ring: PinnedShmConnector | None = None
    job: _Job | None = None
    pending: PendingThought | None = None
    seq: int = 0
    actions: int = 0
    replans: int = 0
    dispatched: int = 0
    stale_drops: int = 0
    sync_ms: float = 0.0
    queue_ms: float = 0.0
    stall_ms: float = 0.0
    start: float = 0.0
    end: float = 0.0


class MultiActorHub:
    """Create one hub per fleet episode. Poll each robot before requesting another plan.

    With a device exporter, the Thinker must return the matching import receipt.
    Otherwise the hub transfers a supplied CPU snapshot through its own SHM ring.
    """

    def __init__(
        self,
        num_robots: int,
        think: Callable[[ThinkRequest], Awaitable[ThinkResult]],
        *,
        policies: Mapping[str, RobotPolicy] | None = None,
        export: Callable[[ThinkRequest], Awaitable[TransferReceipt]] | None = None,
        shm_root: Path | None = None,
        ring_slots: int = 4,
        spec: GdnStateSpec = CANONICAL_ORA_GDN_SPEC,
    ) -> None:
        if num_robots < 2:
            raise ValueError("a fleet needs at least two robots")
        if not 2 <= ring_slots <= 32:
            raise ValueError("ring_slots must be in [2, 32]")
        self.robot_ids = tuple(f"robot_{i}" for i in range(num_robots))
        policies = policies or {}
        if set(policies).difference(self.robot_ids):
            raise ValueError("unknown robot in policies")
        self._robots: dict[str, _Robot] = {}
        for rid in self.robot_ids:
            policy = policies.get(rid, RobotPolicy())
            self._robots[rid] = _Robot(policy, StalenessPhaseGate(policy.phase_gate))
        self._think = think
        self._export = export
        self._root = Path(shm_root) if shm_root else ConnectorConfig().resolved_shm_dir()
        self._ring_config = ConnectorConfig(
            transport="pinned_shm", pair_id=uuid4().hex, ring_slots=ring_slots, spec=spec
        )
        self._queue: list[_Job] = []
        self._copies: set[asyncio.Task] = set()
        self._worker: asyncio.Task[None] | None = None
        self._closed = False

    def busy(self, robot_id: str) -> bool:
        robot = self._robots[robot_id]
        return robot.job is not None or robot.pending is not None

    def next_seq(self, robot_id: str) -> int:
        return self._robots[robot_id].seq + 1

    # Use the event loop's absolute monotonic clock for deadlines. Equal keys stay FIFO.
    def _take(self) -> _Job:
        oldest = self._queue[0]
        index = 0
        if oldest.bypasses < len(self._robots) - 1:
            index = min(range(len(self._queue)), key=lambda i: self._queue[i].deadline)
        for skipped in self._queue[:index]:
            skipped.bypasses += 1
        return self._queue.pop(index)

    def _check(self, req: ThinkRequest, receipt: TransferReceipt) -> None:
        if not (
            receipt.ok and receipt.transport == "pinned_shm"
            and receipt.session_id == req.robot_id
            and receipt.expected_seq == receipt.imported_seq == req.seq
            and receipt.bytes_transferred == self._ring_config.spec.total_bytes
            and len(receipt.sha256) == 64
            and all(c in "0123456789abcdef" for c in receipt.sha256)
        ):
            raise StateConnectorError(f"invalid transfer for {req.robot_id} seq={req.seq}")

    async def _serve(self, job: _Job) -> ThinkResult:
        req = replace(job.request, queue_wait_ms=(time.perf_counter() - job.queued_at) * 1000)
        robot = self._robots[req.robot_id]
        if req.is_opening:
            return await self._think(req)
        robot.queue_ms += req.queue_wait_ms
        robot.dispatched += 1
        assert job.exported is not None
        if self._export is None:
            assert robot.ring is not None
            snapshot, imported = await self._ring_io(robot.ring.import_state, req.robot_id, req.seq)
            self._check(req, imported)
            if snapshot is None or snapshot.sha256 != job.exported.sha256:
                raise StateConnectorError("snapshot checksum mismatch")
            result = await self._think(replace(req, snapshot=snapshot))
        else:
            result = await self._think(req)
            imported = result.imported
            if imported is None:
                raise StateConnectorError("missing device import receipt")
            self._check(req, imported)
            if imported.sha256 != job.exported.sha256:
                raise StateConnectorError("device checksum mismatch")
        robot.sync_ms += job.exported.export_ms + imported.import_ms
        robot.replans += 1
        return result

    async def _drain(self) -> None:
        while self._queue and not self._closed:
            job = self._take()
            try:
                result = await self._serve(job)
            except asyncio.CancelledError:
                job.done.cancel()
                if self._closed or asyncio.current_task().cancelling():
                    raise
            except Exception as exc:
                job.done.set_exception(exc)
            else:
                job.done.set_result(result)

    # Keep large copies and hashing off the event loop. Finish any copy before unmapping.
    async def _ring_io(self, operation: Callable, *args: Any) -> Any:
        task = asyncio.create_task(asyncio.to_thread(operation, *args))
        self._copies.add(task)
        task.add_done_callback(self._copies.discard)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise

    # Snapshot the current Actor state before allowing another action to mutate it.
    async def _publish(self, robot: _Robot, req: ThinkRequest, payload: GdnStatePayload | None) -> TransferReceipt:
        if self._export is not None:
            if payload is not None:
                raise ValueError("device export cannot also accept a CPU snapshot")
            receipt = await self._export(req)
        else:
            if (payload is None or payload.session_id != req.robot_id or payload.seq != req.seq
                    or payload.source_seq != req.seq or payload.spec != self._ring_config.spec
                    or payload.gdn_mode != "correct"):
                raise ValueError("expected this robot's current GDN snapshot")
            if robot.ring is None:
                robot.ring = PinnedShmConnector(replace(self._ring_config, shm_dir=req.shm_dir))
            receipt = await self._ring_io(robot.ring.export_state, payload)
            if self._closed:
                raise RuntimeError("hub closed during export")
            robot.ring.publish_expectation(req.robot_id, req.seq)
        self._check(req, receipt)
        return receipt

    async def dispatch(
        self,
        robot_id: str,
        *,
        chunk: int,
        state: Sequence[float],
        snapshot: GdnStatePayload | None = None,
        observation: Any = None,
        deadline: float | None = None,
    ) -> PrefillInjection | None:
        if self._closed or self.busy(robot_id):
            raise RuntimeError("hub closed or robot already has a plan in progress")
        robot = self._robots[robot_id]
        if chunk < 0 or (chunk == 0 and (robot.seq or snapshot is not None)):
            raise ValueError("opening must be first and has no GDN snapshot")
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("deadline must be finite")
        req = ThinkRequest(robot_id, robot.seq + 1, chunk, tuple(map(float, state)),
                           self._root / robot_id, observation)
        loop = asyncio.get_running_loop()
        job = _Job(req, math.inf if deadline is None else deadline, loop.create_future())
        robot.job = job
        try:
            if not req.is_opening:
                job.exported = await self._publish(robot, req, snapshot)
            if self._closed:
                raise RuntimeError("hub closed during export")
        except BaseException:
            robot.job = None
            raise
        robot.seq = req.seq
        job.queued_at = time.perf_counter()
        self._queue.append(job)
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._drain())
        if req.is_opening:
            await asyncio.wait([job.done])
        else:
            budget = robot.policy.w_wait_ms / 1000
            if not budget:
                return None
            ready, _ = await asyncio.wait([job.done], timeout=budget)
            robot.stall_ms += (time.perf_counter() - job.queued_at) * 1000
            if not ready:
                return None
        return self.poll(robot_id, chunk=chunk, state=req.state)

    def poll(
        self, robot_id: str, *, chunk: int, state: Sequence[float], prev_state: Sequence[float] | None = None
    ) -> PrefillInjection | None:
        robot = self._robots[robot_id]
        job = robot.job
        if job is not None and job.done.done():
            robot.job = None
            req = job.request
            text = sanitize_thought(job.done.result().text)
            if text:
                robot.pending = PendingThought(text, req.chunk, req.state, req.is_opening, seq=req.seq)
        pending = robot.pending
        if pending is None:
            return None
        decision = robot.gate.evaluate(
            pending, curr_chunk=chunk, curr_state=tuple(state),
            prev_state=None if prev_state is None else tuple(prev_state),
        )
        if decision.action == "defer":
            return None
        robot.pending = None
        if decision.action == "drop":
            robot.stale_drops += 1
            return None
        author = "slow_thinker:fresh_obs" if pending.is_opening else "slow_thinker:text_only"
        return PrefillInjection(pending.text, author, pending.trigger_chunk, pending.seq, decision)

    # Pass the perf_counter timestamp immediately before the action request.
    def record_action(self, robot_id: str, started_at: float) -> None:
        robot = self._robots[robot_id]
        now = time.perf_counter()
        if not math.isfinite(started_at) or started_at > now:
            raise ValueError("invalid action start")
        if not robot.actions:
            robot.start = started_at
        robot.end = now
        robot.actions += 1

    def report(self) -> dict[str, Any]:
        robots = {}
        active = [r for r in self._robots.values() if r.actions]
        for rid, r in self._robots.items():
            elapsed = r.end - r.start if r.actions else 0.0
            robots[rid] = {
                "actions": r.actions,
                "replans": r.replans,
                "gdn_sync_ms": r.sync_ms / r.replans if r.replans else 0.0,
                "thinker_queue_wait_ms": r.queue_ms / r.dispatched if r.dispatched else 0.0,
                "mid_episode_stall_ms": r.stall_ms,
                "stale_drops": r.stale_drops,
                "effective_hz": r.actions / elapsed if elapsed else 0.0,
            }
        span = max(r.end for r in active) - min(r.start for r in active) if active else 0.0
        return {"robots": robots, "effective_hz": sum(r.actions for r in active) / span if span else 0.0}

    async def aclose(self) -> None:
        self._closed = True
        if self._worker is not None:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)
        await asyncio.gather(*self._copies, return_exceptions=True)
        self._queue.clear()
        for rid, robot in self._robots.items():
            if robot.job is not None:
                future = robot.job.done
                future.cancel()
                if not future.cancelled():
                    future.exception()
                robot.job = None
            robot.pending = None
            if robot.ring is not None:
                robot.ring.close()
                pair = self._ring_config.pair_id
                for name in (f"ring_{pair}.bin", f"expect_{pair}_{rid}.json"):
                    (self._root / rid / name).unlink(missing_ok=True)
                robot.ring = None

    async def __aenter__(self) -> MultiActorHub:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()
