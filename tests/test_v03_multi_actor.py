"""CPU-only fleet scheduling, ring integrity and phase gate tests."""

import asyncio
from dataclasses import replace
from pathlib import Path
import tempfile
import time
import unittest

from ora_ora.connectors import GdnStatePayload, GdnStateSpec, StateConnectorError, TransferReceipt
from ora_ora.coordinator.multi_actor_hub import MultiActorHub, RobotPolicy, ThinkResult
from ora_ora.coordinator.phase_gate import PhaseGateConfig

SPEC = GdnStateSpec(conv_shape=(2, 8, 3), temporal_shape=(2, 2, 4, 4))
A, B, C, D = (f"robot_{i}" for i in range(4))


def snapshot(rid, seq):
    marker = int(rid.split("_")[1]) * 32 + seq
    return GdnStatePayload(rid, seq, bytes([marker]) * SPEC.conv_bytes,
                           bytes([255 - marker]) * SPEC.temporal_bytes, spec=SPEC)


def receipt(req):
    return TransferReceipt(
        True, "exported", "pinned_shm", req.robot_id, req.seq, req.seq, SPEC.total_bytes,
        export_ms=2.5, sha256=snapshot(req.robot_id, req.seq).sha256,
    )


async def export(req):
    return receipt(req)


async def think(req):
    imported = None if req.is_opening else replace(receipt(req), status="imported", import_ms=1.5)
    return ThinkResult(f"<think>{req.robot_id}/{req.seq}</think>", imported)


class TestMultiActorHub(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def hub(self, count=2, callback=think, **kwargs):
        hub = MultiActorHub(count, callback, spec=SPEC, shm_root=self.root, **kwargs)
        self.addAsyncCleanup(hub.aclose)
        return hub

    async def harvest(self, hub, rid, chunk, state=(0.0,), prev_state=None):
        async with asyncio.timeout(2):
            while hub.busy(rid):
                result = hub.poll(rid, chunk=chunk, state=state, prev_state=prev_state)
                if result:
                    return result
                await asyncio.sleep(0)

    async def test_namespaces_wraparound_checksums_and_cleanup(self):
        observed = {A: [], B: []}

        async def check(req):
            self.assertEqual(req.shm_dir, self.root / req.robot_id)
            self.assertEqual(req.snapshot, snapshot(req.robot_id, req.seq))
            observed[req.robot_id].append(req.snapshot.sha256)
            return ThinkResult(req.robot_id)

        async with self.hub(callback=check, ring_slots=2) as hub:
            for seq in range(1, 6):
                await asyncio.gather(*(
                    hub.dispatch(rid, chunk=seq, state=[0], snapshot=snapshot(rid, seq))
                    for rid in hub.robot_ids
                ))
                for rid in hub.robot_ids:
                    plan = await self.harvest(hub, rid, seq)
                    self.assertEqual((plan.text, plan.seq), (rid, seq))
                    self.assertEqual(len(list((self.root / rid).glob("ring_*.bin"))), 1)
            self.assertTrue(set(observed[A]).isdisjoint(observed[B]))
            self.assertEqual([len(observed[r]) for r in hub.robot_ids], [5, 5])
        self.assertFalse(any(p.is_file() for p in self.root.rglob("*")))

    async def test_reject_foreign_stale_and_corrupt_snapshots(self):
        calls = []

        async def check(req):
            calls.append(req)
            return ThinkResult("unexpected")

        hub = self.hub(callback=check)
        for bad in (snapshot(B, 1), snapshot(A, 2), replace(snapshot(A, 1), source_seq=0)):
            with self.assertRaises(ValueError):
                await hub.dispatch(A, chunk=1, state=[0], snapshot=bad)
        self.assertEqual(hub.next_seq(A), 1)
        with self.assertRaises(KeyError):
            await hub.dispatch("../robot_0", chunk=0, state=[0])
        await hub.dispatch(A, chunk=1, state=[0], snapshot=replace(snapshot(A, 1), sha256="0" * 64))
        with self.assertRaises(StateConnectorError):
            await self.harvest(hub, A, 1)
        self.assertFalse(calls)
        self.assertEqual(hub.next_seq(B), 1)

    async def test_deadline_then_fifo_and_serial_execution(self):
        order = []
        release = asyncio.Event()
        active = False

        async def shared(req):
            nonlocal active
            self.assertFalse(active)
            active = True
            order.append(req.robot_id)
            await release.wait()
            await asyncio.sleep(0)
            active = False
            return await think(req)

        hub = self.hub(4, shared, export=export)
        await hub.dispatch(A, chunk=1, state=[0])
        await asyncio.sleep(0)
        for rid, due in [(B, 30), (C, 10), (D, 10)]:
            await hub.dispatch(rid, chunk=1, state=[0], deadline=due)
        with self.assertRaises(RuntimeError):
            await hub.dispatch(C, chunk=2, state=[0])
        release.set()
        plans = await asyncio.gather(*(self.harvest(hub, r, 1) for r in hub.robot_ids))
        self.assertEqual(order, [A, C, D, B])
        self.assertEqual([p.text for p in plans], [f"{r}/1" for r in hub.robot_ids])

    async def test_deadline_flood_cannot_starve_oldest(self):
        order = []
        turns = asyncio.Queue()
        tickets = asyncio.Queue()

        async def shared(req):
            order.append(req.robot_id)
            turns.put_nowait(req.robot_id)
            await tickets.get()
            return await think(req)

        hub = self.hub(3, shared, export=export)
        async with asyncio.timeout(2):
            await hub.dispatch(A, chunk=1, state=[0])
            for rid in (B, C):
                await hub.dispatch(rid, chunk=1, state=[0], deadline=0)
            for first, second in ((B, C), (C, A)):
                self.assertEqual(await turns.get(), first)
                tickets.put_nowait(True)
                await self.harvest(hub, first, 1)
                await hub.dispatch(first, chunk=2, state=[0], deadline=0)
                self.assertEqual(order[-1], second)
            self.assertEqual(order, [B, C, A])

    async def test_independent_wait_budgets_and_late_completion(self):
        release = asyncio.Event()

        async def delayed(req):
            await release.wait()
            return await think(req)

        hub = self.hub(callback=delayed, export=export, policies={B: RobotPolicy(10)})
        async with asyncio.timeout(1):
            self.assertIsNone(await hub.dispatch(A, chunk=1, state=[0]))
            self.assertIsNone(await hub.dispatch(B, chunk=1, state=[0]))
        stats = hub.report()["robots"]
        self.assertEqual(stats[A]["mid_episode_stall_ms"], 0)
        self.assertGreaterEqual(stats[B]["mid_episode_stall_ms"], 5)
        release.set()
        for rid in (A, B):
            self.assertEqual((await self.harvest(hub, rid, 2)).text, f"{rid}/1")
        self.assertGreater(hub.report()["robots"][B]["thinker_queue_wait_ms"], 0)

    async def test_opening_and_fast_replan(self):
        hub = self.hub(export=export, policies={A: RobotPolicy(500)})
        opening = await hub.dispatch(A, chunk=0, state=[0])
        self.assertEqual((opening.seq, opening.author), (1, "slow_thinker:fresh_obs"))
        self.assertEqual(hub.next_seq(B), 1)
        plan = await hub.dispatch(A, chunk=1, state=[0])
        self.assertEqual((plan.seq, plan.author), (2, "slow_thinker:text_only"))
        self.assertIsNone(hub.poll(A, chunk=1, state=[0]))
        start = time.perf_counter()
        await asyncio.sleep(0.001)
        hub.record_action(A, start)
        hub.record_action(B, start)
        report = hub.report()
        stats = report["robots"][A]
        self.assertEqual((stats["actions"], stats["replans"], stats["gdn_sync_ms"]), (1, 1, 4))
        self.assertAlmostEqual(report["effective_hz"], 2 * report["robots"][B]["effective_hz"])

    async def test_stale_lag_joint_delta_and_defers_are_robot_local(self):
        policy = RobotPolicy(phase_gate=PhaseGateConfig(max_stale_chunks=1))
        hub = self.hub(export=export, policies={A: policy})
        for rid in hub.robot_ids:
            await hub.dispatch(rid, chunk=1, state=[0])
        self.assertIsNone(await self.harvest(hub, A, 3))
        self.assertEqual((await self.harvest(hub, B, 3)).seq, 1)
        await hub.dispatch(A, chunk=4, state=[0])
        self.assertIsNone(await self.harvest(hub, A, 4, [1.0]))
        await hub.dispatch(B, chunk=4, state=[0])
        await asyncio.sleep(0)
        self.assertIsNone(hub.poll(B, chunk=4, state=[0.5], prev_state=[0]))
        self.assertTrue(hub.busy(B))
        self.assertEqual(hub.poll(B, chunk=5, state=[0.5], prev_state=[0.5]).seq, 2)
        stats = hub.report()["robots"]
        self.assertEqual((stats[A]["stale_drops"], stats[B]["stale_drops"]), (2, 0))

    async def test_device_import_failure_isolated_and_recoverable(self):
        async def broken(req):
            result = await think(req)
            if req.robot_id == A and req.seq == 1:
                return replace(result, imported=replace(result.imported, session_id=B))
            if req.robot_id == A and req.seq == 2:
                return replace(result, imported=replace(result.imported, sha256="a" * 64))
            return result

        hub = self.hub(callback=broken, export=export)
        for seq in (1, 2):
            for rid in hub.robot_ids:
                await hub.dispatch(rid, chunk=seq, state=[0])
            with self.assertRaises(StateConnectorError):
                await self.harvest(hub, A, seq)
            self.assertEqual((await self.harvest(hub, B, seq)).seq, seq)
        await hub.dispatch(A, chunk=3, state=[0])
        self.assertEqual((await self.harvest(hub, A, 3)).seq, 3)

    async def test_shutdown_cancels_running_and_queued_work(self):
        stopped = asyncio.Event()

        async def delayed(req):
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        hub = self.hub(callback=delayed, export=export)
        for rid in hub.robot_ids:
            await hub.dispatch(rid, chunk=1, state=[0])
        await asyncio.sleep(0)
        await hub.aclose()
        self.assertTrue(stopped.is_set())
        self.assertFalse(any(hub.busy(rid) for rid in hub.robot_ids))
        with self.assertRaises(RuntimeError):
            await hub.dispatch(A, chunk=2, state=[0])

    async def test_validation(self):
        with self.assertRaises(ValueError):
            self.hub(1)
        with self.assertRaises(ValueError):
            self.hub(policies={C: RobotPolicy()})
        for wait in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                RobotPolicy(wait)


if __name__ == "__main__":
    unittest.main()
