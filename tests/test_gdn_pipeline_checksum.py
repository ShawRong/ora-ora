"""CPU & multi-process tests for pipelined chunk-hashed GDN ring and zero mid-episode wait."""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp_mod
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover - CPU-only hosts without PyTorch
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

from ora_ora.config import DeploymentConfig, load_deployment_config
from ora_ora.coordinator import BoundedWaitCoordinator, CoordinatorConfig, PhaseGateConfig
from ora_ora.serving import overlay_hooks

if _HAS_TORCH:
    from ora_ora.serving.gdn_transport_ring import (
        GdnTensorSpec,
        ORA_GDN_SPEC_DEFAULT,
        PinnedShmGdnRing,
        _OFF_PAYLOAD_HASH64,
    )

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


class _FakeMambaCache:
    def __init__(self, spec: "GdnTensorSpec", num_slots: int = 2) -> None:
        self.conv = [torch.zeros((spec.num_layers, num_slots) + spec.conv_layer_shape, dtype=spec.conv_dtype)]
        self.temporal = torch.zeros((spec.num_layers, num_slots) + spec.temp_layer_shape, dtype=spec.temp_dtype)


class _FakeMambaPool:
    def __init__(self, spec: "GdnTensorSpec", num_slots: int = 2) -> None:
        self.mamba_cache = _FakeMambaCache(spec, num_slots=num_slots)


def _fill_pattern(pool: _FakeMambaPool, idx: int, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    c = pool.mamba_cache.conv[0]
    t = pool.mamba_cache.temporal
    c[:, idx].copy_(torch.randn(c[:, idx].shape, generator=gen, dtype=torch.float32).to(c.dtype))
    t[:, idx].copy_(torch.randn(t[:, idx].shape, generator=gen, dtype=torch.float32).to(t.dtype))


def _mp_writer_worker(
    shm_path: str,
    spec_dict: dict,
    seqs: list[int],
    pipelined: bool,
    verify_checksum: bool,
    ready_q: mp_mod.Queue,
    trigger_q: mp_mod.Queue,
    done_q: mp_mod.Queue,
) -> None:
    spec = GdnTensorSpec(**spec_dict)
    pool = _FakeMambaPool(spec, num_slots=2)
    ring = PinnedShmGdnRing(shm_path, spec=spec, role="actor", device="cpu", create=False, register_cuda_host=False)
    try:
        patterns: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for seq in seqs:
            _fill_pattern(pool, 0, seed=10_000 + seq)
            patterns[seq] = (pool.mamba_cache.conv[0][:, 0].clone(), pool.mamba_cache.temporal[:, 0].clone())
        ready_q.put("ready")
        recs = []
        for seq in seqs:
            got_seq = trigger_q.get(timeout=15.0)
            assert got_seq == seq
            pool.mamba_cache.conv[0][:, 0].copy_(patterns[seq][0])
            pool.mamba_cache.temporal[:, 0].copy_(patterns[seq][1])
            rec = ring.export_slot(
                pool,
                0,
                sid="mp_ep",
                seq=seq,
                episode_id="ep_mp",
                generation=1,
                chunk_idx=seq,
                pipelined=pipelined,
                nonblocking=False,
                verify_checksum=verify_checksum,
            )
            recs.append(rec)
        done_q.put(recs)
    finally:
        ring.close()


class TestGdnPipelineChecksum(unittest.TestCase):
    @unittest.skipUnless(_HAS_TORCH, "requires PyTorch for tensor ring payload")
    def test_01_byte_identical_pipelined_chunk_hash_roundtrip(self) -> None:
        spec = GdnTensorSpec(
            num_layers=8,
            conv_layer_shape=(256, 3),
            temp_layer_shape=(4, 32, 32),
            num_chunks=4,
            ring_slots=4,
        )
        with tempfile.TemporaryDirectory() as td:
            shm_path = Path(td) / "gdn_ring.bin"
            actor = PinnedShmGdnRing(shm_path, spec=spec, role="actor", device="cpu", create=True, register_cuda_host=False)
            thinker = PinnedShmGdnRing(shm_path, spec=spec, role="thinker", device="cpu", create=False, register_cuda_host=False)
            try:
                actor_pool = _FakeMambaPool(spec)
                thinker_pool = _FakeMambaPool(spec)

                for seq, nonblocking in ((1, False), (2, True), (3, False), (4, True), (5, True)):
                    _fill_pattern(actor_pool, 0, seed=700 + seq)
                    exp_rec = actor.export_slot(
                        actor_pool,
                        0,
                        sid="sess_a",
                        seq=seq,
                        episode_id="ep_a",
                        generation=2,
                        chunk_idx=seq,
                        pipelined=True,
                        nonblocking=nonblocking,
                        verify_checksum=True,
                    )
                    self.assertTrue(exp_rec["ok"])
                    self.assertTrue(exp_rec["chunk_checksums"])
                    if nonblocking:
                        actor.flush_nonblocking()

                    imp_rec = thinker.import_slot(
                        thinker_pool,
                        1,
                        sid="sess_a",
                        expected_seq=seq,
                        expected_episode_id="ep_a",
                        expected_generation=2,
                        pipelined=True,
                        verify_checksum=True,
                        wait_timeout_ms=500.0,
                    )
                    self.assertTrue(imp_rec["ok"], imp_rec)
                    self.assertEqual(imp_rec["status"], "ok")
                    self.assertTrue(imp_rec["chunk_checksum_verified"])
                    for key in (
                        "writer_hash_ms",
                        "writer_copy_ms",
                        "reader_hash_ms",
                        "queue_wait_ms",
                        "copy_ms",
                        "commit_ms",
                        "trigger_to_consumable_ms",
                    ):
                        self.assertIn(key, imp_rec)
                        self.assertGreaterEqual(imp_rec[key], 0.0)
                    self.assertGreater(imp_rec["writer_hash_ms"], 0.0)
                    self.assertGreater(imp_rec["reader_hash_ms"], 0.0)
                    self.assertTrue(torch.equal(actor_pool.mamba_cache.conv[0][:, 0], thinker_pool.mamba_cache.conv[0][:, 1]))
                    self.assertTrue(torch.equal(actor_pool.mamba_cache.temporal[:, 0], thinker_pool.mamba_cache.temporal[:, 1]))
            finally:
                thinker.close()
                actor.close()

    @unittest.skipUnless(_HAS_TORCH, "requires PyTorch for tensor ring payload")
    def test_02_tamper_corruption_rejection_preserves_live_state(self) -> None:
        spec = GdnTensorSpec(
            num_layers=8,
            conv_layer_shape=(256, 3),
            temp_layer_shape=(4, 32, 32),
            num_chunks=4,
            ring_slots=4,
        )
        with tempfile.TemporaryDirectory() as td:
            shm_path = Path(td) / "gdn_tamper.bin"
            actor = PinnedShmGdnRing(shm_path, spec=spec, role="actor", device="cpu", create=True, register_cuda_host=False)
            thinker = PinnedShmGdnRing(shm_path, spec=spec, role="thinker", device="cpu", create=False, register_cuda_host=False)
            try:
                actor_pool = _FakeMambaPool(spec)
                thinker_pool = _FakeMambaPool(spec)
                _fill_pattern(thinker_pool, 1, seed=99999)
                sentinel_conv = thinker_pool.mamba_cache.conv[0][:, 1].clone()
                sentinel_temp = thinker_pool.mamba_cache.temporal[:, 1].clone()

                # Case A: corrupt chunk 0 payload -> rejected immediately, live state untouched
                _fill_pattern(actor_pool, 0, seed=101)
                actor.export_slot(actor_pool, 0, sid="s1", seq=1, pipelined=True, verify_checksum=True)
                slot_off = actor._slot_payload_offset(1 % spec.ring_slots)
                c0_off, _ = spec.chunk_byte_range(0)
                actor._mm[slot_off + c0_off + 17] ^= 0xFF
                res_a = thinker.import_slot(thinker_pool, 1, sid="s1", expected_seq=1, pipelined=True, verify_checksum=True)
                self.assertFalse(res_a["ok"])
                self.assertEqual(res_a["status"], "failed_checksum_mismatch")
                self.assertEqual(res_a.get("failed_chunk"), 0)
                self.assertTrue(torch.equal(thinker_pool.mamba_cache.conv[0][:, 1], sentinel_conv))
                self.assertTrue(torch.equal(thinker_pool.mamba_cache.temporal[:, 1], sentinel_temp))

                # Case B: corrupt LAST chunk (chunk 3) -> private staging only, live state untouched!
                _fill_pattern(actor_pool, 0, seed=102)
                actor.export_slot(actor_pool, 0, sid="s1", seq=2, pipelined=True, verify_checksum=True)
                slot_off2 = actor._slot_payload_offset(2 % spec.ring_slots)
                c3_off, _ = spec.chunk_byte_range(3)
                actor._mm[slot_off2 + c3_off + 31] ^= 0x80
                res_b = thinker.import_slot(thinker_pool, 1, sid="s1", expected_seq=2, pipelined=True, verify_checksum=True)
                self.assertFalse(res_b["ok"])
                self.assertEqual(res_b["status"], "failed_checksum_mismatch")
                self.assertEqual(res_b.get("failed_chunk"), 3)
                self.assertTrue(torch.equal(thinker_pool.mamba_cache.conv[0][:, 1], sentinel_conv))
                self.assertTrue(torch.equal(thinker_pool.mamba_cache.temporal[:, 1], sentinel_temp))

                # Case C: corrupt Merkle root in header -> rejected, live state untouched!
                _fill_pattern(actor_pool, 0, seed=103)
                actor.export_slot(actor_pool, 0, sid="s1", seq=3, pipelined=True, verify_checksum=True)
                slot_id3 = 3 % spec.ring_slots
                bad_root = actor._read_u64(slot_id3, _OFF_PAYLOAD_HASH64) ^ 0x1
                actor._write_u64(slot_id3, _OFF_PAYLOAD_HASH64, bad_root)
                res_c = thinker.import_slot(thinker_pool, 1, sid="s1", expected_seq=3, pipelined=True, verify_checksum=True)
                self.assertFalse(res_c["ok"])
                self.assertEqual(res_c["status"], "failed_checksum_mismatch")
                self.assertTrue(torch.equal(thinker_pool.mamba_cache.conv[0][:, 1], sentinel_conv))
                self.assertTrue(torch.equal(thinker_pool.mamba_cache.temporal[:, 1], sentinel_temp))

                # Case D: missing checksum flag when reader demands checksum -> fail-closed!
                _fill_pattern(actor_pool, 0, seed=104)
                actor.export_slot(actor_pool, 0, sid="s1", seq=4, pipelined=True, verify_checksum=False)
                res_d = thinker.import_slot(thinker_pool, 1, sid="s1", expected_seq=4, pipelined=True, verify_checksum=True)
                self.assertFalse(res_d["ok"])
                self.assertEqual(res_d["status"], "failed_checksum_mismatch")
                self.assertFalse(res_d["has_checksum_flag"])
                self.assertTrue(torch.equal(thinker_pool.mamba_cache.conv[0][:, 1], sentinel_conv))
                self.assertTrue(torch.equal(thinker_pool.mamba_cache.temporal[:, 1], sentinel_temp))

                # Case E: mixed mode (writer pipelined=True chunk-hashed, reader pipelined=False verify=True) -> PASS!
                _fill_pattern(actor_pool, 0, seed=105)
                actor.export_slot(actor_pool, 0, sid="s1", seq=5, pipelined=True, verify_checksum=True)
                res_e = thinker.import_slot(thinker_pool, 1, sid="s1", expected_seq=5, pipelined=False, verify_checksum=True)
                self.assertTrue(res_e["ok"], res_e)
                self.assertTrue(res_e["chunk_checksum_verified"])
                self.assertTrue(torch.equal(actor_pool.mamba_cache.conv[0][:, 0], thinker_pool.mamba_cache.conv[0][:, 1]))
                self.assertTrue(torch.equal(actor_pool.mamba_cache.temporal[:, 0], thinker_pool.mamba_cache.temporal[:, 1]))
            finally:
                thinker.close()
                actor.close()

    @unittest.skipUnless(_HAS_TORCH, "requires PyTorch for 51.51 MB multi-process ring test")
    def test_03_multiprocess_51mb_overlap_and_latency(self) -> None:
        """Multi-process 51.51 MB canonical Ora snapshot: byte-exactness + chunk overlap."""
        spec = ORA_GDN_SPEC_DEFAULT
        self.assertEqual(spec.raw_tensor_nbytes, 51_511_296)
        spec_dict = {
            "num_layers": spec.num_layers,
            "conv_layer_shape": spec.conv_layer_shape,
            "conv_dtype": spec.conv_dtype,
            "temp_layer_shape": spec.temp_layer_shape,
            "temp_dtype": spec.temp_dtype,
            "num_chunks": spec.num_chunks,
            "ring_slots": spec.ring_slots,
        }
        ctx = mp_mod.get_context("spawn")
        seqs = [1, 2, 3, 4, 5]  # wraps 4-slot ring

        def _run_mode(pipelined: bool) -> list[dict]:
            with tempfile.TemporaryDirectory() as td:
                shm_path = Path(td) / f"ora_mp_{int(pipelined)}.bin"
                thinker = PinnedShmGdnRing(shm_path, spec=spec, role="thinker", device="cpu", create=True, register_cuda_host=False)
                thinker_pool = _FakeMambaPool(spec, num_slots=1)
                ref_pool = _FakeMambaPool(spec, num_slots=1)
                ready_q: mp_mod.Queue = ctx.Queue()
                done_q: mp_mod.Queue = ctx.Queue()
                trigger_q: mp_mod.Queue = ctx.Queue()
                proc = ctx.Process(
                    target=_mp_writer_worker,
                    args=(str(shm_path), spec_dict, seqs, pipelined, True, ready_q, trigger_q, done_q),
                )
                proc.start()
                try:
                    self.assertEqual(ready_q.get(timeout=20.0), "ready")
                    imp_recs = []
                    for seq in seqs:
                        trigger_q.put(seq)
                        rec = thinker.import_slot(
                            thinker_pool,
                            0,
                            sid="mp_ep",
                            expected_seq=seq,
                            expected_episode_id="ep_mp",
                            expected_generation=1,
                            pipelined=pipelined,
                            verify_checksum=True,
                            wait_timeout_ms=5000.0,
                        )
                        self.assertTrue(rec["ok"], f"seq={seq} failed: {rec}")
                        if seq in (seqs[0], seqs[-1]):
                            _fill_pattern(ref_pool, 0, seed=10_000 + seq)
                            self.assertTrue(torch.equal(thinker_pool.mamba_cache.conv[0][:, 0], ref_pool.mamba_cache.conv[0][:, 0]))
                            self.assertTrue(torch.equal(thinker_pool.mamba_cache.temporal[:, 0], ref_pool.mamba_cache.temporal[:, 0]))
                        imp_recs.append(rec)
                    _ = done_q.get(timeout=20.0)
                    proc.join(timeout=10.0)
                    self.assertEqual(proc.exitcode, 0)
                    return imp_recs
                finally:
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(timeout=5.0)
                    thinker.close()

        pipe_recs = _run_mode(pipelined=True)
        serial_recs = _run_mode(pipelined=False)

        self.assertTrue(all(r["chunk_checksum_verified"] for r in pipe_recs))
        overlaps = sum(1 for r in pipe_recs if r["export_done_ns"] > 0 and r["import_start_ns"] < r["export_done_ns"])
        self.assertGreaterEqual(overlaps, 1, f"Expected cross-process chunk overlap; got recs={pipe_recs}")

        pipe_med = sorted(r["trigger_to_consumable_ms"] for r in pipe_recs[1:])[len(pipe_recs[1:]) // 2]
        serial_med = sorted(r["trigger_to_consumable_ms"] for r in serial_recs[1:])[len(serial_recs[1:]) // 2]
        self.assertLess(pipe_med, serial_med)

    def test_04_zero_intentional_mid_episode_wait_defaults_and_stale_rejection(self) -> None:
        self.assertEqual(CoordinatorConfig().w_wait_ms, 0.0)
        self.assertTrue(CoordinatorConfig().sync_opening_think)
        self.assertEqual(DeploymentConfig().w_wait_ms, 0.0)
        self.assertTrue(DeploymentConfig().sync_opening_think)

        pair_configs = [
            "pair_2gpu_oh_my_gah_nvfp4.yaml",
            "pair_2gpu_nvfp4.yaml",
            "pair_2gpu_mixed_nvfp4_fp8.yaml",
            "pair_2gpu_fp8.yaml",
            "pair_1gpu_colocated_nvfp4.yaml",
        ]
        for fname in pair_configs:
            cfg = load_deployment_config(CONFIGS_DIR / fname)
            self.assertEqual(cfg.w_wait_ms, 0.0, f"{fname} should default w_wait_ms to 0.0")
            self.assertTrue(cfg.sync_opening_think, f"{fname} must keep sync_opening_think=True")

        async def _run() -> None:
            coord = BoundedWaitCoordinator(
                CoordinatorConfig(
                    phase_gate=PhaseGateConfig(
                        enabled=True,
                        max_stale_chunks=6,
                        joint_delta_thresh=0.85,
                        motion_defer_thresh=0.35,
                        max_phase_defers=2,
                    )
                )
            )

            async def slow_think(ctx: dict) -> str:
                await asyncio.sleep(0.06 if not ctx["is_opening"] else 0.005)
                return f"Plan chunk={ctx['chunk_idx']}"

            out0, inj0 = await coord.dispatch_opening_sync0(
                session_id="ep_zero_wait",
                trigger_state=[0.0, 0.0],
                think_fn=slow_think,
            )
            self.assertEqual(out0.wait_mode, "opening_sync0")
            self.assertTrue(out0.injected_immediately)
            self.assertIsNotNone(inj0)
            assert inj0 is not None
            self.assertEqual(inj0.author, "slow_thinker:fresh_obs")

            out1, inj1 = await coord.dispatch_mid_episode(
                session_id="ep_zero_wait",
                trigger_chunk=10,
                trigger_state=[0.0, 0.0],
                gdn_payload=None,
                think_fn=slow_think,
            )
            self.assertEqual(out1.wait_mode, "pure_async")
            self.assertFalse(out1.injected_immediately)
            self.assertIsNone(inj1)
            self.assertLess(out1.stall_ms, 25.0)

            await asyncio.sleep(0.08)
            inj_stale = coord.poll_pending_prefill(
                curr_chunk=25,
                curr_state=[0.0, 0.0],
            )
            self.assertIsNone(inj_stale)
            self.assertEqual(len(coord.dropped_thoughts), 1)
            self.assertEqual(coord.dropped_thoughts[0][1].reason, "stale_lag")

            out2, inj2 = await coord.dispatch_mid_episode(
                session_id="ep_zero_wait",
                trigger_chunk=30,
                trigger_state=[0.1, 0.1],
                gdn_payload=None,
                think_fn=slow_think,
            )
            self.assertEqual(out2.wait_mode, "pure_async")
            self.assertIsNone(inj2)
            await asyncio.sleep(0.08)
            inj_fresh = coord.poll_pending_prefill(
                curr_chunk=31,
                curr_state=[0.11, 0.11],
                prev_state=[0.10, 0.10],
            )
            self.assertIsNotNone(inj_fresh)
            assert inj_fresh is not None
            self.assertEqual(inj_fresh.author, "slow_thinker:text_only")
            self.assertEqual(inj_fresh.text, "Plan chunk=30")

        asyncio.run(_run())

    def test_05_overlay_hooks_propagates_gdn_microtimers(self) -> None:
        """Verify overlay_hooks._emit includes independent GDN micro-timers without needing PyTorch."""
        class _FakeKv:
            holds_mamba = True
            mamba_pool_idx = 0
            mamba_needs_clear = True

        class _FakeSlot:
            kv = _FakeKv()

        class _FakeRing:
            def import_slot(self, *args, **kwargs):
                return {
                    "ok": True,
                    "status": "ok",
                    "imported_seq": 7,
                    "source_seq": 7,
                    "gdn_mode": "correct",
                    "temp_norm": 1.25,
                    "transport": "pinned_shm",
                    "pin_mode": "cpu_unpinned",
                    "slot_id": 3,
                    "trigger_to_consumable_ms": 11.4,
                    "writer_hash_ms": 4.2,
                    "reader_hash_ms": 4.1,
                    "queue_wait_ms": 0.9,
                    "copy_ms": 1.8,
                    "commit_ms": 0.4,
                    "chunk_checksum_verified": True,
                }

        class _FakeGtrModule:
            @staticmethod
            def get_or_create_ring_bridge(*args, **kwargs):
                return _FakeRing()

        import ora_ora.serving as _serving_pkg

        with tempfile.TemporaryDirectory() as td:
            overlay_hooks.expect_json_path("sid_micro", td).write_text(
                json.dumps({"expected_seq": 7, "gdn_mode": "correct"}), encoding="utf-8"
            )
            fake_mod = _FakeGtrModule()
            mod_patches = {"ora_ora.serving.gdn_transport_ring": fake_mod}
            if not _HAS_TORCH:
                mod_patches["torch"] = object()
            with patch.dict(
                os.environ,
                {"ORA_PROFILE": "oh-my-gah", "ORA_GDN_TRANSPORT": "pinned_shm", "ORA_GDN_VERIFY_CHECKSUM": "1"},
            ), patch.dict("sys.modules", mod_patches), patch.object(
                _serving_pkg, "gdn_transport_ring", fake_mod, create=True
            ):
                rec = overlay_hooks.import_gdn_into_slot(
                    slot=_FakeSlot(),
                    mp=object(),
                    req=None,
                    sid="sid_micro",
                    shm_dir=Path(td),
                    slot_was_new=False,
                )
            self.assertTrue(rec["ok"])
            self.assertEqual(rec["writer_hash_ms"], 4.2)
            self.assertEqual(rec["reader_hash_ms"], 4.1)
            self.assertEqual(rec["queue_wait_ms"], 0.9)
            self.assertEqual(rec["copy_ms"], 1.8)
            self.assertEqual(rec["commit_ms"], 0.4)
            self.assertTrue(rec["chunk_checksum_verified"])
            self.assertTrue(rec["checksum_verified"])
            saved = json.loads(overlay_hooks.import_status_json_path("sid_micro", td).read_text())
            self.assertEqual(saved["writer_hash_ms"], 4.2)
            self.assertEqual(saved["reader_hash_ms"], 4.1)


if __name__ == "__main__":
    unittest.main()
