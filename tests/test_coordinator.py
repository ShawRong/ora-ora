"""CPU-only unit tests for the 1+1 Bounded-Wait Coordinator and Phase Gate."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest

from ora_ora.connectors import (
    ConnectorConfig,
    GdnStatePayload,
    GdnStateSpec,
    PinnedShmConnector,
)
from ora_ora.coordinator import (
    BoundedWaitCoordinator,
    CoordinatorConfig,
    PendingThought,
    PhaseGateConfig,
    StalenessPhaseGate,
    validate_asymmetric_precision_pair,
)

COMPACT_SPEC = GdnStateSpec(conv_shape=(2, 8, 3), temporal_shape=(2, 2, 4, 4))


def _make_gdn(sid: str, seq: int) -> GdnStatePayload:
    return GdnStatePayload(
        session_id=sid,
        seq=seq,
        conv_bytes=bytes([seq % 251]) * COMPACT_SPEC.conv_bytes,
        temporal_bytes=bytes([(seq * 7) % 251]) * COMPACT_SPEC.temporal_bytes,
        spec=COMPACT_SPEC,
    )


class TestBoundedWaitCoordinator(unittest.TestCase):
    def test_01_asymmetric_precision_invariance(self) -> None:
        info = validate_asymmetric_precision_pair("nvfp4", "fp8")
        self.assertTrue(info["asymmetric"])
        self.assertTrue(info["gdn_bridge_compatible"])
        self.assertEqual(info["gdn_wire_spec"]["total_bytes"], 51_511_296)

        with self.assertRaises(ValueError):
            validate_asymmetric_precision_pair("int2", "fp8")

    def test_02_opening_sync0_and_mid_episode_sync_fast_path(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                conn_cfg = ConnectorConfig(
                    transport="pinned_shm",
                    shm_dir=Path(td),
                    pair_id="coord_sync",
                    spec=COMPACT_SPEC,
                    enable_cuda_pin=False,
                )
                with PinnedShmConnector(conn_cfg) as conn:
                    coord = BoundedWaitCoordinator(
                        CoordinatorConfig(
                            w_wait_ms=200.0,
                            bridge_policy="hybrid_open_fresh",
                            actor_precision="nvfp4",
                            thinker_precision="fp8",
                        ),
                        connector=conn,
                    )

                    async def fast_think(ctx: dict) -> str:
                        await asyncio.sleep(0.005)
                        if not ctx["is_opening"]:
                            p, rc = conn.import_state(ctx["session_id"], ctx["seq"])
                            self.assertTrue(rc.ok)
                            self.assertIsNotNone(p)
                        return f"<think>Plan for chunk {ctx['chunk_idx']}</think>"

                    # t = 0: Opening Sync-0 -> fresh_obs, gdn_mode=off
                    out0, inj0 = await coord.dispatch_opening_sync0(
                        session_id="ep_1",
                        trigger_state=[0.0] * 20,
                        think_fn=fast_think,
                    )
                    self.assertEqual(out0.wait_mode, "opening_sync0")
                    self.assertEqual(out0.gdn_mode, "off")
                    self.assertIsNotNone(inj0)
                    assert inj0 is not None
                    self.assertEqual(inj0.author, "slow_thinker:fresh_obs")
                    self.assertEqual(inj0.text, "Plan for chunk 0")

                    # Mid-episode: completes inside W_wait -> bounded_wait_sync + text_only
                    out1, inj1 = await coord.dispatch_mid_episode(
                        session_id="ep_1",
                        trigger_chunk=12,
                        trigger_state=[0.1] * 20,
                        gdn_payload=_make_gdn("ep_1", 2),
                        think_fn=fast_think,
                    )
                    self.assertEqual(out1.wait_mode, "bounded_wait_sync")
                    self.assertTrue(out1.injected_immediately)
                    self.assertIsNotNone(out1.gdn_receipt)
                    assert out1.gdn_receipt is not None
                    self.assertTrue(out1.gdn_receipt.ok)
                    self.assertIsNotNone(inj1)
                    assert inj1 is not None
                    self.assertEqual(inj1.author, "slow_thinker:text_only")

        asyncio.run(_run())

    def test_03_bounded_wait_timeout_async_fallback_and_phase_gate(self) -> None:
        async def _run() -> None:
            coord = BoundedWaitCoordinator(
                CoordinatorConfig(
                    w_wait_ms=20.0,
                    bridge_policy="hybrid_open_fresh",
                    phase_gate=PhaseGateConfig(
                        enabled=True,
                        max_stale_chunks=8,
                        joint_delta_thresh=0.85,
                        motion_defer_thresh=0.35,
                        max_phase_defers=2,
                    ),
                )
            )
            # Mark opening done
            coord._num_injections = 1

            async def slow_think(ctx: dict) -> str:
                await asyncio.sleep(0.05)
                return "Pick tile B next."

            out, inj = await coord.dispatch_mid_episode(
                session_id="ep_slow",
                trigger_chunk=10,
                trigger_state=[0.0] * 6,
                gdn_payload=None,
                think_fn=slow_think,
            )
            self.assertEqual(out.wait_mode, "bounded_wait_async_fallback")
            self.assertIsNone(inj)

            # Wait for background Thinker completion
            await asyncio.sleep(0.07)

            # High-motion chunk -> deferred
            inj_defer = coord.poll_pending_prefill(
                curr_chunk=12,
                curr_state=[0.3, 0.3, 0.0, 0.0, 0.0, 0.0],
                prev_state=[0.0] * 6,
            )
            self.assertIsNone(inj_defer)

            # Settled chunk within lag & joint delta -> injected with text_only
            inj_ok = coord.poll_pending_prefill(
                curr_chunk=13,
                curr_state=[0.31, 0.31, 0.0, 0.0, 0.0, 0.0],
                prev_state=[0.30, 0.30, 0.0, 0.0, 0.0, 0.0],
            )
            self.assertIsNotNone(inj_ok)
            assert inj_ok is not None
            self.assertEqual(inj_ok.author, "slow_thinker:text_only")
            self.assertEqual(inj_ok.text, "Pick tile B next.")

        asyncio.run(_run())

    def test_04_pure_async_and_staleness_drops(self) -> None:
        gate = StalenessPhaseGate(PhaseGateConfig(max_stale_chunks=8, joint_delta_thresh=0.85))

        # Stale chunk lag drop
        p_lag = PendingThought(text="late", trigger_chunk=10, trigger_state=(0.0, 0.0))
        d_lag = gate.evaluate(p_lag, curr_chunk=20, curr_state=(0.0, 0.0))
        self.assertEqual(d_lag.action, "drop")
        self.assertEqual(d_lag.reason, "stale_lag")

        # Joint delta drop
        p_jd = PendingThought(text="moved", trigger_chunk=10, trigger_state=(0.0, 0.0))
        d_jd = gate.evaluate(p_jd, curr_chunk=12, curr_state=(1.2, 0.0))
        self.assertEqual(d_jd.action, "drop")
        self.assertEqual(d_jd.reason, "joint_delta")

        # Opening plan is NEVER dropped even with huge lag/delta
        p_open = PendingThought(text="opening", trigger_chunk=0, trigger_state=(0.0, 0.0), is_opening=True)
        d_open = gate.evaluate(p_open, curr_chunk=50, curr_state=(5.0, 5.0))
        self.assertEqual(d_open.action, "inject")
        self.assertEqual(d_open.reason, "opening_sync0_exempt")

        # Pure async W_wait = 0
        async def _run_pure_async() -> None:
            coord = BoundedWaitCoordinator(CoordinatorConfig(w_wait_ms=0.0))
            out, inj = await coord.dispatch_mid_episode(
                session_id="ep_async",
                trigger_chunk=5,
                trigger_state=[0.0],
                gdn_payload=None,
                think_fn=lambda ctx: asyncio.sleep(0.01, result="async thought"),
            )
            self.assertEqual(out.wait_mode, "pure_async")
            self.assertIsNone(inj)
            if coord._inflight_task is not None:
                await coord._inflight_task

        asyncio.run(_run_pure_async())


class TestRecovery(unittest.IsolatedAsyncioTestCase):
    def test_native_and_independent_inclusive_thresholds(self) -> None:
        default = BoundedWaitCoordinator()
        self.assertFalse(default.should_replan(curr_chunk=284, guard_fires=200))
        self.assertTrue(default.should_replan(curr_chunk=1, want_think=True))
        idle = BoundedWaitCoordinator(CoordinatorConfig(max_idle_chunks=10))
        self.assertFalse(idle.should_replan(curr_chunk=9, guard_fires=300))
        self.assertTrue(idle.should_replan(curr_chunk=10))
        self.assertTrue(idle.should_replan(curr_chunk=11))
        guard = BoundedWaitCoordinator(CoordinatorConfig(guard_fire_replan_thresh=3))
        for chunk, total in enumerate((0, 2, 2, None, 2)):
            self.assertFalse(guard.should_replan(curr_chunk=chunk, guard_fires=total))
        self.assertTrue(guard.should_replan(curr_chunk=5, guard_fires=3))

    async def test_dispatch_rearms_and_pending_plan_cannot_be_overwritten(self) -> None:
        coord = BoundedWaitCoordinator(CoordinatorConfig(max_idle_chunks=4, guard_fire_replan_thresh=2))
        state = [0.0, 0.0]
        kwargs = {"session_id": "ep", "trigger_state": state, "think_fn": lambda _: asyncio.sleep(0, result="plan")}
        await coord.dispatch_opening_sync0(**kwargs)
        self.assertTrue(coord.should_replan(curr_chunk=2, guard_fires=2))
        outcome, injection = await coord.dispatch_mid_episode(trigger_chunk=2, gdn_payload=None, **kwargs)
        self.assertEqual(outcome.wait_mode, "pure_async")
        self.assertIsNone(injection)
        self.assertFalse(coord.should_replan(curr_chunk=3, want_think=True))
        await coord._inflight_task
        self.assertFalse(coord.should_replan(curr_chunk=6, guard_fires=4))
        self.assertIsNone(coord.poll_pending_prefill(curr_chunk=6, curr_state=[0.5, 0.0], prev_state=state))
        self.assertFalse(coord.should_replan(curr_chunk=7, guard_fires=5))
        self.assertEqual(coord.poll_pending_prefill(curr_chunk=7, curr_state=state).text, "plan")
        self.assertFalse(coord.should_replan(curr_chunk=10, guard_fires=6))
        self.assertTrue(coord.should_replan(curr_chunk=11, guard_fires=6))
        self.assertTrue(coord.should_replan(curr_chunk=11, guard_fires=7))

    async def test_native_dispatch_resets_both_counters_and_new_episode_starts_cold(self) -> None:
        coord = BoundedWaitCoordinator(CoordinatorConfig(w_wait_ms=100, max_idle_chunks=5, guard_fire_replan_thresh=2))
        kwargs = {"session_id": "ep", "trigger_state": [0.0], "think_fn": lambda _: asyncio.sleep(0, result="plan")}
        self.assertTrue(coord.should_replan(curr_chunk=3, guard_fires=1, want_think=True))
        _, injection = await coord.dispatch_mid_episode(trigger_chunk=3, gdn_payload=None, **kwargs)
        self.assertIsNotNone(injection)
        self.assertFalse(coord.should_replan(curr_chunk=7, guard_fires=2))
        self.assertTrue(coord.should_replan(curr_chunk=7, guard_fires=3))
        await coord.dispatch_opening_sync0(**kwargs)
        self.assertFalse(coord.should_replan(curr_chunk=1, guard_fires=1))
        self.assertTrue(coord.should_replan(curr_chunk=2, guard_fires=2))


if __name__ == "__main__":
    unittest.main()
