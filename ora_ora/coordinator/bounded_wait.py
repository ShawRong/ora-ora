"""Coordinate the opening plan and bound the wait for subsequent plans."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import math
import re
import time
from typing import Any, Awaitable, Callable, Sequence

from ora_ora.connectors.base import (
    CANONICAL_ORA_GDN_SPEC,
    GdnStatePayload,
    StateConnector,
    TransferReceipt,
)
from ora_ora.coordinator.phase_gate import (
    PendingThought,
    PhaseGateConfig,
    PhaseGateDecision,
    StalenessPhaseGate,
)

VALID_PRECISIONS = ("nvfp4", "fp8", "bf16")
VALID_BRIDGES = ("hybrid_open_fresh", "fresh_obs", "text_only")
_SPECIAL_TAG_RE = re.compile(
    r"(?:</?think>|<\|im_start\|>|<\|im_end\|>|<\|robot_task_done\|>)",
    re.IGNORECASE,
)


def sanitize_thought(text: str, max_chars: int = 2400) -> str:
    """Strip control markers and clip reasoning body cleanly at word boundaries."""
    cleaned = _SPECIAL_TAG_RE.sub("", str(text or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars]
    lb = max(cut.rfind("\n"), cut.rfind(" "))
    if lb > int(max_chars * 0.75):
        cut = cut[:lb]
    return cut.rstrip()


# Check precision names and GDN wire compatibility between roles.
def validate_asymmetric_precision_pair(actor_precision: str, thinker_precision: str) -> dict[str, Any]:
    ap = str(actor_precision).strip().lower()
    tp = str(thinker_precision).strip().lower()
    if ap not in VALID_PRECISIONS:
        raise ValueError(f"Unsupported actor_precision={actor_precision!r}; expected {VALID_PRECISIONS}")
    if tp not in VALID_PRECISIONS:
        raise ValueError(f"Unsupported thinker_precision={thinker_precision!r}; expected {VALID_PRECISIONS}")
    return {
        "actor_precision": ap,
        "thinker_precision": tp,
        "asymmetric": ap != tp,
        "gdn_wire_compatible": True,
        "gdn_bridge_compatible": True,
        "task_parity_verified": False,
        "gdn_wire_spec": CANONICAL_ORA_GDN_SPEC.to_dict(),
        "rationale": (
            "GDN recurrent state uses a fixed wire layout (24-layer BF16 conv + "
            "FP32 temporal = 51,511,296 B) across weight quantization modes."
        ),
    }


@dataclass
class CoordinatorConfig:
    """Configuration for 1+1 Thinker+Actor cooperation (zero intentional mid-episode wait by default)."""

    w_wait_ms: float = 0.0
    sync_opening_think: bool = True
    bridge_policy: str = "hybrid_open_fresh"
    gdn_mode: str = "correct"
    actor_precision: str = "nvfp4"
    thinker_precision: str = "nvfp4"
    max_thought_chars: int = 2400
    phase_gate: PhaseGateConfig = field(default_factory=PhaseGateConfig)
    max_idle_chunks: int = 0
    guard_fire_replan_thresh: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.w_wait_ms) or self.w_wait_ms < 0:
            raise ValueError(f"w_wait_ms must be finite and >= 0, got {self.w_wait_ms}")
        if self.bridge_policy not in VALID_BRIDGES:
            raise ValueError(f"bridge_policy must be one of {VALID_BRIDGES}, got {self.bridge_policy!r}")
        for name in ("max_idle_chunks", "guard_fire_replan_thresh"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        validate_asymmetric_precision_pair(self.actor_precision, self.thinker_precision)

    def recovery_due(self, *, chunks_since_last_replan: int, guard_fires: int = 0) -> bool:
        return (0 < self.max_idle_chunks <= chunks_since_last_replan
                or 0 < self.guard_fire_replan_thresh <= guard_fires)


@dataclass
class TriggerOutcome:
    """Structured record of one opening or mid-episode Thinker dispatch."""

    seq: int
    trigger_chunk: int
    is_opening: bool
    wait_mode: str  # "opening_sync0" | "bounded_wait_sync" | "bounded_wait_async_fallback" | "pure_async"
    gdn_mode: str
    gdn_receipt: TransferReceipt | None
    stall_ms: float
    injected_immediately: bool
    downward_author: str | None = None
    thought_text: str | None = None


@dataclass
class PrefillInjection:
    """Downward thought ready to attach to the next Fast-Actor observation."""

    text: str
    author: str
    trigger_chunk: int
    seq: int
    decision: PhaseGateDecision


class BoundedWaitCoordinator:
    """Coordinates Fast-Actor (GPU 0) and Slow-Thinker (GPU 1) with O(1) GDN sync."""

    def __init__(
        self,
        config: CoordinatorConfig | None = None,
        connector: StateConnector | None = None,
    ) -> None:
        self.config = config or CoordinatorConfig()
        self.connector = connector
        self.phase_gate = StalenessPhaseGate(self.config.phase_gate)
        self._precision_info = validate_asymmetric_precision_pair(
            self.config.actor_precision, self.config.thinker_precision
        )
        self._seq: int = 0
        self._num_injections: int = 0
        self._inflight_task: asyncio.Task[str] | None = None
        self._inflight_meta: dict[str, Any] | None = None
        self._pending_thought: PendingThought | None = None
        self._guard_fires = 0
        self._mark_replan(0)
        self.history: list[TriggerOutcome] = []
        self.dropped_thoughts: list[tuple[PendingThought, PhaseGateDecision]] = []

    @property
    def precision_info(self) -> dict[str, Any]:
        return dict(self._precision_info)

    def _mark_replan(self, chunk: int) -> None:
        self._last_replan_chunk = chunk
        self._guard_baseline = self._guard_fires

    # Poll pending work first. The guard counter is cumulative within the episode,
    # so repeated observations and gaps in debug reporting cannot double-count fires.
    def should_replan(
        self, *, curr_chunk: int, want_think: bool = False, guard_fires: int | None = None
    ) -> bool:
        if guard_fires is not None:
            self._guard_fires = max(self._guard_fires, guard_fires)
        if self._inflight_task is not None or self._pending_thought is not None:
            return False
        return want_think or self.config.recovery_due(
            chunks_since_last_replan=curr_chunk - self._last_replan_chunk,
            guard_fires=self._guard_fires - self._guard_baseline,
        )

    def select_downward_author(self, *, is_opening: bool) -> str:
        """Select downward `assistant_prefill` author according to `bridge_policy`."""
        policy = self.config.bridge_policy
        if policy == "fresh_obs":
            return "slow_thinker:fresh_obs"
        if policy == "text_only":
            return "slow_thinker:text_only"
        # Default canonical `hybrid_open_fresh`
        if is_opening or self._num_injections == 0:
            return "slow_thinker:fresh_obs"
        return "slow_thinker:text_only"

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    async def dispatch_opening_sync0(
        self,
        *,
        session_id: str,
        trigger_state: Sequence[float],
        think_fn: Callable[[dict[str, Any]], Awaitable[str]],
    ) -> tuple[TriggerOutcome, PrefillInjection | None]:
        """Run Opening Sync-0 (`chunk_idx == 0`, `gdn_mode="off"`, `fresh_obs`)."""
        self._guard_fires = 0
        self._mark_replan(0)
        seq = self._next_seq()
        t0 = time.perf_counter()
        raw_thought = await think_fn(
            {
                "session_id": session_id,
                "seq": seq,
                "chunk_idx": 0,
                "gdn_mode": "off",
                "is_opening": True,
                "thinker_precision": self.config.thinker_precision,
            }
        )
        stall_ms = (time.perf_counter() - t0) * 1000.0
        cleaned = sanitize_thought(raw_thought, self.config.max_thought_chars)
        author = self.select_downward_author(is_opening=True)

        injection: PrefillInjection | None = None
        if cleaned:
            self._num_injections += 1
            decision = PhaseGateDecision("inject", "opening_sync0_exempt", 0, 0.0, 0.0)
            injection = PrefillInjection(
                text=cleaned,
                author=author,
                trigger_chunk=0,
                seq=seq,
                decision=decision,
            )

        outcome = TriggerOutcome(
            seq=seq,
            trigger_chunk=0,
            is_opening=True,
            wait_mode="opening_sync0",
            gdn_mode="off",
            gdn_receipt=None,
            stall_ms=stall_ms,
            injected_immediately=injection is not None,
            downward_author=author if injection else None,
            thought_text=cleaned or None,
        )
        self.history.append(outcome)
        return outcome, injection

    async def dispatch_mid_episode(
        self,
        *,
        session_id: str,
        trigger_chunk: int,
        trigger_state: Sequence[float],
        gdn_payload: GdnStatePayload | None,
        think_fn: Callable[[dict[str, Any]], Awaitable[str]],
    ) -> tuple[TriggerOutcome, PrefillInjection | None]:
        """Export O(1) GDN state, dispatch Thinker, and enforce Bounded-Wait `W_wait`."""
        seq = self._next_seq()
        gdn_receipt: TransferReceipt | None = None
        t_start = time.perf_counter()

        if self.connector is not None and gdn_payload is not None and self.config.gdn_mode != "off":
            if gdn_payload.seq != seq:
                gdn_payload = GdnStatePayload(
                    session_id=gdn_payload.session_id,
                    seq=seq,
                    conv_bytes=gdn_payload.conv_bytes,
                    temporal_bytes=gdn_payload.temporal_bytes,
                    spec=gdn_payload.spec,
                    gdn_mode=self.config.gdn_mode,
                    source_seq=gdn_payload.source_seq,
                )
            gdn_receipt = self.connector.export_state(gdn_payload)
            self.connector.publish_expectation(
                session_id,
                seq,
                allow_stale_seq=False,
                gdn_mode=self.config.gdn_mode,
            )

        req_ctx = {
            "session_id": session_id,
            "seq": seq,
            "chunk_idx": trigger_chunk,
            "gdn_mode": self.config.gdn_mode,
            "is_opening": False,
            "thinker_precision": self.config.thinker_precision,
        }
        task = asyncio.create_task(think_fn(req_ctx))
        self._mark_replan(trigger_chunk)
        self._inflight_task = task
        self._inflight_meta = {
            "seq": seq,
            "trigger_chunk": trigger_chunk,
            "trigger_state": tuple(float(x) for x in trigger_state),
        }

        if self.config.w_wait_ms <= 0.0:
            stall_ms = (time.perf_counter() - t_start) * 1000.0
            outcome = TriggerOutcome(
                seq=seq,
                trigger_chunk=trigger_chunk,
                is_opening=False,
                wait_mode="pure_async",
                gdn_mode=self.config.gdn_mode,
                gdn_receipt=gdn_receipt,
                stall_ms=stall_ms,
                injected_immediately=False,
            )
            self.history.append(outcome)
            return outcome, None

        try:
            raw_thought = await asyncio.wait_for(
                asyncio.shield(task), timeout=self.config.w_wait_ms / 1000.0
            )
            stall_ms = (time.perf_counter() - t_start) * 1000.0
            self._inflight_task = None
            self._inflight_meta = None
            cleaned = sanitize_thought(raw_thought, self.config.max_thought_chars)
            author = self.select_downward_author(is_opening=False)

            injection: PrefillInjection | None = None
            if cleaned:
                self._num_injections += 1
                decision = PhaseGateDecision("inject", "bounded_wait_sync", 0, 0.0, 0.0)
                injection = PrefillInjection(
                    text=cleaned,
                    author=author,
                    trigger_chunk=trigger_chunk,
                    seq=seq,
                    decision=decision,
                )

            outcome = TriggerOutcome(
                seq=seq,
                trigger_chunk=trigger_chunk,
                is_opening=False,
                wait_mode="bounded_wait_sync",
                gdn_mode=self.config.gdn_mode,
                gdn_receipt=gdn_receipt,
                stall_ms=stall_ms,
                injected_immediately=injection is not None,
                downward_author=author if injection else None,
                thought_text=cleaned or None,
            )
            self.history.append(outcome)
            return outcome, injection
        except asyncio.TimeoutError:
            stall_ms = (time.perf_counter() - t_start) * 1000.0
            outcome = TriggerOutcome(
                seq=seq,
                trigger_chunk=trigger_chunk,
                is_opening=False,
                wait_mode="bounded_wait_async_fallback",
                gdn_mode=self.config.gdn_mode,
                gdn_receipt=gdn_receipt,
                stall_ms=stall_ms,
                injected_immediately=False,
            )
            self.history.append(outcome)
            return outcome, None

    def poll_pending_prefill(
        self,
        *,
        curr_chunk: int,
        curr_state: Sequence[float],
        prev_state: Sequence[float] | None = None,
    ) -> PrefillInjection | None:
        """Harvest any completed async Thinker response and apply `StalenessPhaseGate`."""
        if self._inflight_task is not None and self._inflight_task.done():
            meta = self._inflight_meta or {}
            self._inflight_meta = None
            task = self._inflight_task
            self._inflight_task = None
            if not task.cancelled() and task.exception() is None:
                cleaned = sanitize_thought(task.result(), self.config.max_thought_chars)
                if cleaned:
                    self._pending_thought = PendingThought(
                        text=cleaned,
                        trigger_chunk=int(meta.get("trigger_chunk", curr_chunk)),
                        trigger_state=tuple(meta.get("trigger_state", ())),
                        is_opening=False,
                        seq=int(meta.get("seq", 0)),
                    )

        if self._pending_thought is None:
            return None

        pending = self._pending_thought
        decision = self.phase_gate.evaluate(
            pending,
            curr_chunk=curr_chunk,
            curr_state=curr_state,
            prev_state=prev_state,
        )
        if decision.action == "inject":
            self._pending_thought = None
            self._mark_replan(curr_chunk)
            author = self.select_downward_author(is_opening=pending.is_opening)
            self._num_injections += 1
            return PrefillInjection(
                text=pending.text,
                author=author,
                trigger_chunk=pending.trigger_chunk,
                seq=pending.seq,
                decision=decision,
            )
        if decision.action == "drop":
            self._pending_thought = None
            self.dropped_thoughts.append((pending, decision))
            return None
        # decision.action == "defer"
        return None
