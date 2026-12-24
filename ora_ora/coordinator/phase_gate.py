"""Check late plans against elapsed chunks and robot motion."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class PhaseGateConfig:
    """Thresholds guarding late asynchronous downward thought injection."""

    enabled: bool = True
    max_stale_chunks: int = 8
    joint_delta_thresh: float = 0.85
    motion_defer_thresh: float = 0.35
    max_phase_defers: int = 3


@dataclass
class PendingThought:
    """Completed Thinker reasoning waiting for downward injection into Fast-Actor."""

    text: str
    trigger_chunk: int
    trigger_state: tuple[float, ...]
    is_opening: bool = False
    defers_used: int = 0
    seq: int = 0


@dataclass(frozen=True)
class PhaseGateDecision:
    """Action produced by `StalenessPhaseGate.evaluate`."""

    action: str  # "inject" | "defer" | "drop"
    reason: str
    chunk_lag: int
    joint_delta: float
    motion_l2: float


def _max_abs_diff(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    return max((abs(float(a[i]) - float(b[i])) for i in range(n)), default=0.0)


def _l2_diff(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(n)))


class StalenessPhaseGate:
    """Accept the opening plan and check later plans for lag, joint displacement and motion."""

    def __init__(self, config: PhaseGateConfig | None = None) -> None:
        self.config = config or PhaseGateConfig()

    def evaluate(
        self,
        pending: PendingThought,
        *,
        curr_chunk: int,
        curr_state: Sequence[float],
        prev_state: Sequence[float] | None = None,
    ) -> PhaseGateDecision:
        chunk_lag = max(0, int(curr_chunk) - int(pending.trigger_chunk))
        joint_delta = _max_abs_diff(curr_state, pending.trigger_state)
        motion_l2 = _l2_diff(curr_state, prev_state) if prev_state is not None else 0.0

        if pending.is_opening:
            return PhaseGateDecision(
                action="inject",
                reason="opening_sync0_exempt",
                chunk_lag=chunk_lag,
                joint_delta=joint_delta,
                motion_l2=motion_l2,
            )

        if not self.config.enabled:
            return PhaseGateDecision(
                action="inject",
                reason="gate_disabled",
                chunk_lag=chunk_lag,
                joint_delta=joint_delta,
                motion_l2=motion_l2,
            )

        if chunk_lag > self.config.max_stale_chunks:
            return PhaseGateDecision(
                action="drop",
                reason="stale_lag",
                chunk_lag=chunk_lag,
                joint_delta=joint_delta,
                motion_l2=motion_l2,
            )

        if joint_delta > self.config.joint_delta_thresh:
            return PhaseGateDecision(
                action="drop",
                reason="joint_delta",
                chunk_lag=chunk_lag,
                joint_delta=joint_delta,
                motion_l2=motion_l2,
            )

        if motion_l2 > self.config.motion_defer_thresh and pending.defers_used < self.config.max_phase_defers:
            pending.defers_used += 1
            return PhaseGateDecision(
                action="defer",
                reason="phase_defer",
                chunk_lag=chunk_lag,
                joint_delta=joint_delta,
                motion_l2=motion_l2,
            )

        return PhaseGateDecision(
            action="inject",
            reason="ok",
            chunk_lag=chunk_lag,
            joint_delta=joint_delta,
            motion_l2=motion_l2,
        )
