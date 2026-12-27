# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU unit, multi-process round-trip, and latency tests for DirectShmTransport."""

from __future__ import annotations

from array import array
import asyncio
from contextlib import ExitStack, nullcontext
import multiprocessing as mp
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
import zlib

from ora_ora.serving import direct_actor_runtime as runtime
from ora_ora.serving import direct_actor_server
from ora_ora.serving.direct_shm_transport import (
    CorruptShmFrameError,
    DEFAULT_CAMERA_KEYS,
    DEFAULT_CAMERA_SHAPES,
    DEFAULT_STATE_DIM,
    DirectShmClient,
    DirectShmReceiver,
    DirectShmRing,
    GLOBAL_HEADER_OFFSET,
    ShmObsSpec,
    ShmSlotBusyError,
    ShmSlotState,
    StaleShmFrameError,
    make_shm_name,
)


def _make_rgb_frame(
    shapes: tuple[tuple[int, int, int], ...],
    seed: int,
) -> tuple[bytes, ...]:
    frames = []
    for cam_idx, (h, w, c) in enumerate(shapes):
        n = h * w * c
        # Fast deterministic non-trivial byte pattern unique to (seed, cam_idx)
        pat = bytes(((seed * 31 + cam_idx * 17 + i) & 0xFF) for i in range(256))
        reps, rem = divmod(n, len(pat))
        frames.append(pat * reps + pat[:rem])
    return tuple(frames)


def _make_state(state_dim: int, seed: int) -> array:
    return array("f", (float(seed) + 0.05 * i for i in range(state_dim)))


def _mp_consumer_worker(
    shm_name: str,
    num_frames: int,
    expected_episode_id: str,
    verify_checksum: bool,
    ctrl_conn: Any,
) -> None:
    """Spawned child consumer verifying pixel/state parity and timing over POSIX SHM."""
    receiver = DirectShmReceiver.attach(
        shm_name,
        expected_camera_keys=DEFAULT_CAMERA_KEYS,
        verify_checksum=verify_checksum,
    )
    try:
        ctrl_conn.send({"ready": True, "shapes": receiver.spec.camera_shapes})
        latencies_ms: list[float] = []
        verified_hashes: list[tuple[int, int, int, float]] = []
        for _ in range(num_frames):
            msg = ctrl_conn.recv()
            t0 = time.perf_counter()
            with receiver.acquire_slot(
                msg["slot_idx"],
                expected_seq=msg["seq"],
                expected_generation=msg["generation"],
                expected_episode_id=expected_episode_id,
                expected_camera_keys=DEFAULT_CAMERA_KEYS,
                timeout_s=5.0,
            ) as handle:
                # Zero-copy read of first/last bytes + state check before releasing slot
                cam_digests = tuple(
                    (img.tobytes()[0], img.tobytes()[-1], img.nbytes)
                    for img in handle.images
                )
                first_state = float(handle.state.tolist()[0])
                seq = handle.seq
                slot = handle.slot_idx
                gen = handle.generation
            dt_ms = (time.perf_counter() - t0) * 1e3
            latencies_ms.append(dt_ms)
            verified_hashes.append((seq, slot, gen, first_state))
            ctrl_conn.send({"ack_seq": seq, "cam_digests": cam_digests, "first_state": first_state})
        ctrl_conn.send({"done": True, "latencies_ms": latencies_ms, "verified": verified_hashes})
    finally:
        receiver.close()
        ctrl_conn.close()


def _mp_shm_bench_consumer(shm_name: str, num_frames: int, ctrl_conn: Any) -> None:
    receiver = DirectShmReceiver.attach(shm_name, verify_checksum=False)
    try:
        ctrl_conn.send("ready")
        for _ in range(num_frames):
            slot_idx, seq, gen = ctrl_conn.recv()
            with receiver.acquire_slot(
                slot_idx,
                expected_seq=seq,
                expected_generation=gen,
                timeout_s=5.0,
            ) as handle:
                # Touch one byte per camera + state to prove mapped pages are live
                _ = sum(int(memoryview(img).cast("B")[0]) for img in handle.images)
                _ = handle.state.nbytes
            ctrl_conn.send(seq)
    finally:
        receiver.close()
        ctrl_conn.close()


def _mp_compressed_pipe_consumer(num_frames: int, data_conn: Any) -> None:
    try:
        from PIL import Image  # type: ignore[import-not-found]
        import io
        use_jpeg = True
    except Exception:
        Image = None
        io = None
        use_jpeg = False

    data_conn.send(("ready", "jpeg" if use_jpeg else "zlib"))
    for _ in range(num_frames):
        seq, payloads, state_bytes = data_conn.recv()
        if use_jpeg:
            decoded = []
            for blob in payloads:
                with Image.open(io.BytesIO(blob)) as im:
                    decoded.append(im.convert("RGB").tobytes())
            _ = sum(b[0] for b in decoded) + len(state_bytes)
        else:
            decoded = [zlib.decompress(blob) for blob in payloads]
            _ = sum(b[0] for b in decoded) + len(state_bytes)
        data_conn.send(seq)
    data_conn.close()


class TestDirectShmImportAndSpec(unittest.TestCase):
    def test_related_receiver_does_not_double_unregister_owner(self) -> None:
        code = """
from ora_ora.serving.direct_shm_transport import DirectShmRing, ShmObsSpec, make_shm_name
spec = ShmObsSpec(shm_name=make_shm_name("ora_track"), camera_keys=("top",), camera_shapes=((2, 2, 3),))
with DirectShmRing(spec, create=True):
    with DirectShmRing.attach(spec.shm_name) as receiver:
        assert receiver.spec == spec
"""
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-c", code],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True,
        )
        self.assertNotIn("resource_tracker", result.stderr)

    def test_stdlib_only_import_without_site_packages(self) -> None:
        code = """
import os, sys
before = dict(os.environ)
import ora_ora.serving.direct_shm_transport
import ora_ora.serving.direct_actor_server
assert not {'torch', 'sglang', 'torchvision', 'numpy', 'cuda'}.intersection(sys.modules)
assert before == dict(os.environ)
"""
        subprocess.run(
            [sys.executable, "-B", "-S", "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

    def test_spec_validation_and_portable_name(self) -> None:
        name = make_shm_name("ora_obs")
        self.assertLessEqual(len(name), 28)
        spec = ShmObsSpec(shm_name=name)
        self.assertEqual(spec.num_slots, 3)
        self.assertEqual(spec.rgb_total_bytes, 3 * 450 * 600 * 3)
        self.assertEqual(spec.state_nbytes, 20 * 4)
        self.assertEqual(spec.slot_payload_stride % 4096, 0)

        for kwargs in (
            dict(num_slots=1),
            dict(num_slots=17),
            dict(camera_keys=("a", "a"), camera_shapes=((8, 8, 3), (8, 8, 3))),
            dict(camera_keys=("a",), camera_shapes=((8, 8, 4),)),
            dict(camera_keys=("a",), camera_shapes=((8, 8, 1),)),
            dict(camera_keys=("a", "b"), camera_shapes=((8, 8, 3),)),
            dict(state_dim=-1),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ShmObsSpec(shm_name=make_shm_name(), **kwargs)


class TestDirectShmRingLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self.shapes = ((16, 20, 3), (16, 20, 3), (16, 20, 3))
        self.state_dim = 8
        self.client = DirectShmClient.create_default(
            shm_name=make_shm_name("ora_t"),
            num_slots=3,
            camera_keys=DEFAULT_CAMERA_KEYS,
            camera_shapes=self.shapes,
            state_dim=self.state_dim,
            enable_checksum=True,
        )
        self.addCleanup(self.client.close)
        self.receiver = DirectShmReceiver.attach(
            self.client.spec.shm_name,
            expected_camera_keys=DEFAULT_CAMERA_KEYS,
            expected_camera_shapes=self.shapes,
            expected_state_dim=self.state_dim,
            verify_checksum=True,
        )
        self.addCleanup(self.receiver.close)

    def test_triple_buffer_wrap_around_and_exact_parity(self) -> None:
        seen_slots: list[int] = []
        for seq in range(15):
            imgs = _make_rgb_frame(self.shapes, seed=seq + 10)
            state = _make_state(self.state_dim, seed=seq)
            ts = 1_700_000_000_000 + seq * 10_000_000
            ref = self.client.write_frame(
                imgs,
                state,
                seq=seq,
                episode_id="ep_wrap",
                capture_ts_ns=ts,
            )
            seen_slots.append(ref.slot_idx)
            self.assertEqual(self.client.slot_state(ref.slot_idx), ShmSlotState.READY)

            with self.receiver.acquire_slot(
                ref.slot_idx,
                expected_seq=seq,
                expected_generation=ref.generation,
                expected_episode_id="ep_wrap",
                expected_camera_keys=DEFAULT_CAMERA_KEYS,
            ) as handle:
                self.assertEqual(self.client.slot_state(ref.slot_idx), ShmSlotState.IN_USE)
                self.assertEqual(handle.seq, seq)
                self.assertEqual(handle.episode_id, "ep_wrap")
                self.assertEqual(handle.capture_ts_ns, ts)
                for cam_idx, expected_bytes in enumerate(imgs):
                    self.assertEqual(handle.images[cam_idx].shape, self.shapes[cam_idx])
                    self.assertEqual(handle.images[cam_idx].dtype, "uint8")
                    self.assertEqual(handle.images[cam_idx].tobytes(), expected_bytes)
                self.assertEqual(handle.state.shape, (self.state_dim,))
                self.assertEqual(handle.state.dtype, "float32")
                self.assertEqual(handle.state.tobytes(), state.tobytes())

            self.assertEqual(self.client.slot_state(ref.slot_idx), ShmSlotState.FREE)

        self.assertEqual(seen_slots, [0, 1, 2] * 5)

    def test_slot_release_waits_for_gpu_completion_event_and_prevents_overwrite(self) -> None:
        refs = []
        for seq in range(3):
            refs.append(
                self.client.write_frame(
                    _make_rgb_frame(self.shapes, seed=seq),
                    _make_state(self.state_dim, seed=seq),
                    seq=seq,
                    episode_id="ep_safe",
                )
            )

        # Acquire slot 0 (IN_USE); slots 1 & 2 remain READY -> ring is completely full.
        handle0 = self.receiver.acquire_slot(refs[0].slot_idx, expected_seq=0)
        self.assertEqual(self.client.slot_state(0), ShmSlotState.IN_USE)
        slot0_before = handle0.images[0].tobytes()

        with self.assertRaises(ShmSlotBusyError):
            self.client.write_frame(
                _make_rgb_frame(self.shapes, seed=99),
                _make_state(self.state_dim, seed=99),
                seq=3,
                episode_id="ep_safe",
                timeout_s=0.02,
            )
        # Slot 0 payload was NEVER overwritten while IN_USE.
        self.assertEqual(handle0.images[0].tobytes(), slot0_before)

        # Register a completion event and assert slot remains IN_USE during synchronize().
        sync_states: list[ShmSlotState] = []

        class _FakeCudaEvent:
            def synchronize(self_ev) -> None:
                sync_states.append(self.client.slot_state(0))

        self.assertTrue(handle0.release(completion_event=_FakeCudaEvent()))
        self.assertEqual(sync_states, [ShmSlotState.IN_USE])
        self.assertEqual(self.client.slot_state(0), ShmSlotState.FREE)
        # Double-release is an idempotent no-op.
        self.assertFalse(handle0.release())

        # Now slot 0 is FREE, so seq=3 writes cleanly into slot 0.
        ref3 = self.client.write_frame(
            _make_rgb_frame(self.shapes, seed=3),
            _make_state(self.state_dim, seed=3),
            seq=3,
            episode_id="ep_safe",
            timeout_s=0.5,
        )
        self.assertEqual(ref3.slot_idx, 0)

        # Acquire remaining frames in generation order via acquire_next().
        acquired_seqs = []
        for _ in range(3):
            with self.receiver.acquire_next(expected_episode_id="ep_safe", timeout_s=0.5) as h:
                acquired_seqs.append(h.seq)
        self.assertEqual(acquired_seqs, [1, 2, 3])

    def test_stale_corrupt_camera_order_and_checksum_rejection(self) -> None:
        imgs = _make_rgb_frame(self.shapes, seed=1)
        state = _make_state(self.state_dim, seed=1)

        # Bad camera key order on attach or write
        swapped = ("left_wrist", "top", "right_wrist")
        with self.assertRaises(CorruptShmFrameError):
            DirectShmReceiver.attach(self.client.spec.shm_name, expected_camera_keys=swapped)
        with self.assertRaises(CorruptShmFrameError):
            self.client.write_frame(imgs, state, seq=0, episode_id="ep1", camera_keys=swapped)

        # Bad RGB channel/shape/dtype on write
        bad_rgba = SimpleNamespace(shape=(16, 20, 4), dtype="uint8")
        with self.assertRaises(CorruptShmFrameError):
            self.client.write_frame((bad_rgba, imgs[1], imgs[2]), state, seq=0, episode_id="ep1")
        bad_dtype = SimpleNamespace(shape=(16, 20, 3), dtype="float32")
        with self.assertRaises(CorruptShmFrameError):
            self.client.write_frame((bad_dtype, imgs[1], imgs[2]), state, seq=0, episode_id="ep1")
        with self.assertRaises(CorruptShmFrameError):
            self.client.write_frame(imgs, _make_state(self.state_dim + 1, 0), seq=0, episode_id="ep1")

        # Write seq=5, consume it, then reject non-monotonic seq=5 and wrong episode/generation
        ref5 = self.client.write_frame(imgs, state, seq=5, episode_id="ep1")
        with self.assertRaises(StaleShmFrameError):
            self.receiver.acquire_slot(ref5.slot_idx, expected_seq=6)
        with self.assertRaises(StaleShmFrameError):
            self.receiver.acquire_slot(ref5.slot_idx, expected_episode_id="ep_other")
        with self.assertRaises(CorruptShmFrameError):
            self.receiver.acquire_slot(ref5.slot_idx, expected_camera_keys=swapped)
        with self.receiver.acquire_slot(ref5.slot_idx, expected_seq=5, expected_episode_id="ep1"):
            pass

        ref_dup = self.client.write_frame(imgs, state, seq=5, episode_id="ep1")
        with self.assertRaises(StaleShmFrameError):
            self.receiver.acquire_slot(ref_dup.slot_idx, expected_seq=5, expected_episode_id="ep1")

        # New episode resets monotonic sequence tracking cleanly.
        ref_ep2 = self.client.write_frame(imgs, state, seq=0, episode_id="ep2")
        with self.receiver.acquire_slot(ref_ep2.slot_idx, expected_seq=0, expected_episode_id="ep2") as h:
            self.assertEqual(h.episode_id, "ep2")

        # Corrupt 1 byte in SHM payload -> CRC32 rejection
        ref_corrupt = self.client.write_frame(imgs, state, seq=1, episode_id="ep2")
        payload_off = self.client.spec.slot_payload_offset(ref_corrupt.slot_idx)
        self.client.ring.buf[payload_off] ^= 0xFF
        with self.assertRaises(CorruptShmFrameError):
            self.receiver.acquire_slot(ref_corrupt.slot_idx, expected_seq=1, expected_episode_id="ep2")

        # Corrupt global header magic -> attach rejects
        bad_client = DirectShmClient.create_default(
            shm_name=make_shm_name("ora_bad"),
            camera_shapes=self.shapes,
            state_dim=self.state_dim,
        )
        self.addCleanup(bad_client.close)
        struct.pack_into("<I", bad_client.ring.buf, GLOBAL_HEADER_OFFSET, 0xDEADBEEF)
        with self.assertRaises(CorruptShmFrameError):
            DirectShmRing.attach(bad_client.spec.shm_name)


class TestServerAndCameraIntegration(unittest.TestCase):
    def test_serve_actor_activates_fast_host_jpeg_hook_and_shm_hook(self) -> None:
        runner = Mock()
        runner.policy.norm_stats.state = {"mean": [0] * 20}
        processor = runner.policy.adapter.processor.image_processor
        processor.merge_size = 2
        processor.get_number_of_image_patches.return_value = 1200

        class _FakeStreamingServer:
            def _observation_from_message(self, message, camera_shapes=None):
                return ("orig", message)

        serve_mod = SimpleNamespace(
            DEFAULT_CAMERAS=["top=16x20", "left_wrist=16x20", "right_wrist=16x20"],
            CAMERAS=DEFAULT_CAMERA_KEYS,
            EMBODIMENT="robot",
        )
        srv_mod = SimpleNamespace(
            StreamingInferenceServer=_FakeStreamingServer,
            StreamingServerCfg=SimpleNamespace,
            ProtocolError=RuntimeError,
        )
        factory = Mock()
        factory.return_value.run = AsyncMock()
        args = direct_actor_server.parse_args(["--checkpoint", "policy", "--profile", "oh-my-gah"])

        observed_env: list[str | None] = []

        def _fake_jpeg_hook(cls, mod):
            observed_env.append(os.environ.get("ORA_FAST_HOST_PIPE"))
            self.assertIs(cls, _FakeStreamingServer)
            self.assertIs(mod, srv_mod)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ORA_FAST_HOST_PIPE", None)
            with patch.dict(sys.modules, {"serve": serve_mod, "ora.inference.streaming.server": srv_mod}), \
                    patch.object(direct_actor_server, "install_fast_host_jpeg_hook", side_effect=_fake_jpeg_hook) as jpeg_hook, \
                    patch.object(direct_actor_server, "wrap_streaming_server_cls", return_value=factory):
                asyncio.run(direct_actor_server.serve_actor(runner, args))
            self.assertNotIn("ORA_FAST_HOST_PIPE", os.environ)

        with patch.dict(os.environ, {"ORA_FAST_HOST_PIPE": "0"}, clear=False):
            with patch.dict(sys.modules, {"serve": serve_mod, "ora.inference.streaming.server": srv_mod}), \
                    patch.object(direct_actor_server, "install_fast_host_jpeg_hook", side_effect=_fake_jpeg_hook), \
                    patch.object(direct_actor_server, "wrap_streaming_server_cls", return_value=factory):
                asyncio.run(direct_actor_server.serve_actor(runner, args))
            self.assertEqual(os.environ.get("ORA_FAST_HOST_PIPE"), "0")

        self.assertEqual(jpeg_hook.call_count, 1)
        self.assertEqual(observed_env, ["1", "0"])
        self.assertTrue(getattr(_FakeStreamingServer, "_ora_ora_shm_obs_patched", False))

        # Verify JPEG fallback passes straight through while image_encoding="shm" acquires a zero-copy handle.
        shapes = ((16, 20, 3), (16, 20, 3), (16, 20, 3))
        client = DirectShmClient.create_default(
            shm_name=make_shm_name("ora_srv"),
            camera_shapes=shapes,
            state_dim=20,
        )
        self.addCleanup(client.close)
        backend = direct_actor_server.DirectBackend(
            runner,
            expected_camera_keys=DEFAULT_CAMERA_KEYS,
            expected_camera_shapes=shapes,
            expected_state_dim=20,
        )
        self.addCleanup(backend.detach_shm_receiver)

        srv_inst = _FakeStreamingServer()
        srv_inst._backend = backend
        srv_inst.config = SimpleNamespace(camera_keys=DEFAULT_CAMERA_KEYS)
        self.assertEqual(
            srv_inst._observation_from_message({"image_encoding": "jpeg", "images": [b"x"]})[0],
            "orig",
        )
        ref = client.write_frame(_make_rgb_frame(shapes, 7), _make_state(20, 7), seq=0, episode_id="ep_ws")
        ws_msg = ref.to_ws_message(session_id="sid1")
        self.assertEqual(ws_msg["protocol_version"], 6)
        handle = srv_inst._observation_from_message(ws_msg, camera_shapes=shapes)
        self.assertEqual(handle.seq, 0)
        self.assertEqual(client.slot_state(ref.slot_idx), ShmSlotState.IN_USE)
        handle.release()
        self.assertEqual(client.slot_state(ref.slot_idx), ShmSlotState.FREE)

        # Verify dynamic camera_shapes mismatch is rejected cleanly.
        ref_bad_shape = client.write_frame(_make_rgb_frame(shapes, 8), _make_state(20, 8), seq=1, episode_id="ep_ws")
        with self.assertRaises(RuntimeError):
            srv_inst._observation_from_message(
                ref_bad_shape.to_ws_message(session_id="sid1"),
                camera_shapes=((32, 32, 3), (32, 32, 3), (32, 32, 3)),
            )
        # Re-acquire with matching shapes and release so slot is clean.
        h_ok = srv_inst._observation_from_message(ref_bad_shape.to_ws_message(session_id="sid1"), camera_shapes=shapes)
        h_ok.release()
        self.assertEqual(client.slot_state(ref_bad_shape.slot_idx), ShmSlotState.FREE)

    def test_camera_fill_pointer_stability_and_step_action_shm_release_order(self) -> None:
        shapes = ((8, 8, 3), (8, 8, 3), (8, 8, 3))
        client = DirectShmClient.create_default(
            shm_name=make_shm_name("ora_cam"),
            camera_shapes=shapes,
            state_dim=4,
        )
        self.addCleanup(client.close)
        receiver = DirectShmReceiver.attach(client.spec.shm_name)
        self.addCleanup(receiver.close)

        # Verify _Camera.fill checks camera_keys order and preserves host buffer container identity.
        camera = runtime._Camera.__new__(runtime._Camera)
        camera.shape = (8, 8, 3)
        camera.camera_keys = DEFAULT_CAMERA_KEYS
        camera.encoder = Mock()
        camera.encoder._adapter.processor.tokenizer.encode.return_value = [11, 12]
        camera.state = [0, 0]
        host_slots = [None, None, None]
        camera.images = host_slots

        ref = client.write_frame(_make_rgb_frame(shapes, 3), _make_state(4, 3), seq=0, episode_id="ep_cam")
        with receiver.acquire_slot(ref.slot_idx, expected_seq=0) as handle:
            self.assertTrue(camera.fill(handle))
            self.assertIs(camera.images, host_slots)
            self.assertEqual(camera.state, [11, 12])
            # Swapped camera keys must be rejected.
            camera.camera_keys = ("left_wrist", "top", "right_wrist")
            self.assertFalse(camera.fill(handle))
            host_slots.clear()  # The list stub holds views, unlike the real copying buffer.

        # Verify DirectActorRunner.step_action_shm synchronizes CUDA event BEFORE releasing SHM slot.
        runner = runtime.DirectActorRunner.__new__(runtime.DirectActorRunner)
        runner._closed = False
        runner._resources = ExitStack()
        runner._blocks = {}
        runner.suffix = runtime.LazySuffixCache()
        runner.verifier = runtime.TemporalRepeatVerifier()
        runner.resident_tokens = 100
        runner.physical_tokens = 100
        runner.next_position = 20
        runner.turn = 0
        runner._can_capture = True
        runner.fsq_decoder = SimpleNamespace(_gpu_denorm_scale=1.0)

        events_log: list[tuple[str, ShmSlotState]] = []

        class _FakeCudaEvent:
            def record(self_ev, stream) -> None:
                events_log.append(("record", client.slot_state(ref2.slot_idx)))

            def synchronize(self_ev) -> None:
                events_log.append(("sync", client.slot_state(ref2.slot_idx)))

        runner._torch = SimpleNamespace(
            inference_mode=nullcontext,
            cuda=SimpleNamespace(
                is_available=lambda: True,
                current_stream=lambda: 7,
                Event=_FakeCudaEvent,
            ),
        )
        fake_fixed = Mock(prefix=(100, 20), stream=7)
        fake_fixed.camera.fill = lambda _obs: True  # Avoid retaining SHM arrays in Mock.call_args.
        fake_result = runtime.DirectStepResult([1, 2, 3, 4, 5], [0.0] * 20, 4.2, True, 0, 5)
        fake_fixed.run.return_value = fake_result
        runner._fixed = fake_fixed
        runner._jpeg = Mock()

        class _FakeStreamingObs:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        backend_mod = SimpleNamespace(
            StreamingObservation=_FakeStreamingObs,
            BackendActionResult=lambda **kw: ("action", kw),
            BackendDebugEvent=lambda **kw: ("debug", kw),
            BackendRouteEvent=lambda **kw: ("route", kw),
            Route=SimpleNamespace(ACTION="ACTION"),
        )

        ref2 = client.write_frame(_make_rgb_frame(shapes, 4), _make_state(4, 4), seq=1, episode_id="ep_cam")
        handle2 = receiver.acquire_slot(ref2.slot_idx, expected_seq=1)
        with patch.dict(sys.modules, {"ora.inference.streaming.backend": backend_mod}):
            out = runner.step_action_shm(handle2)
        self.assertIs(out, fake_result)
        runner._jpeg.map.assert_not_called()
        self.assertEqual(events_log, [("record", ShmSlotState.IN_USE), ("sync", ShmSlotState.IN_USE)])
        self.assertEqual(client.slot_state(ref2.slot_idx), ShmSlotState.FREE)
        self.assertTrue(handle2.released)

        # Verify DirectBackend.infer_shm releases slot even when non-greedy temperature is rejected.
        backend = direct_actor_server.DirectBackend(runner, shm_receiver=receiver)
        backend.context = SimpleNamespace(debug_fields=False)
        ref3 = client.write_frame(_make_rgb_frame(shapes, 5), _make_state(4, 5), seq=2, episode_id="ep_cam")

        async def _consume_bad_temp():
            with patch.dict(sys.modules, {"ora.inference.streaming.backend": backend_mod}):
                async for _ in backend.infer_shm(slot_idx=ref3.slot_idx, seq=2, action_temperature=0.5):
                    pass

        with self.assertRaisesRegex(ValueError, "greedy"):
            asyncio.run(_consume_bad_temp())
        self.assertEqual(client.slot_state(ref3.slot_idx), ShmSlotState.FREE)

        # Verify DirectBackend.infer_shm happy-path streams route/action events and releases slot.
        backend.context = SimpleNamespace(debug_fields=False)
        backend.prompt = None
        ref4 = client.write_frame(_make_rgb_frame(shapes, 6), _make_state(4, 6), seq=3, episode_id="ep_cam")

        async def _consume_ok():
            out_events = []
            with patch.dict(sys.modules, {"ora.inference.streaming.backend": backend_mod}):
                async for ev in backend.infer_shm(slot_idx=ref4.slot_idx, seq=3, episode_id="ep_cam"):
                    out_events.append(ev)
            return out_events

        streamed = asyncio.run(_consume_ok())
        self.assertEqual([ev[0] for ev in streamed], ["route", "action"])
        self.assertEqual(streamed[1][1]["token_ids"], (1, 2, 3, 4, 5))
        self.assertEqual(client.slot_state(ref4.slot_idx), ShmSlotState.FREE)

        # Verify step_action_shm releases slot cleanly even if execution raises midway.
        fake_fixed.run.side_effect = RuntimeError("gpu_boom")
        ref5 = client.write_frame(_make_rgb_frame(shapes, 7), _make_state(4, 7), seq=4, episode_id="ep_cam")
        handle5 = receiver.acquire_slot(ref5.slot_idx, expected_seq=4)
        with patch.dict(sys.modules, {"ora.inference.streaming.backend": backend_mod}):
            with self.assertRaisesRegex(RuntimeError, "gpu_boom"):
                runner.step_action_shm(handle5)
        self.assertEqual(client.slot_state(ref5.slot_idx), ShmSlotState.FREE)
        self.assertTrue(handle5.released)


class TestDirectShmMultiProcessAndBenchmark(unittest.TestCase):
    def test_multiprocess_spawn_roundtrip_and_latency_benchmark(self) -> None:
        ctx = mp.get_context("spawn")
        num_frames = 12
        client = DirectShmClient.create_default(
            shm_name=make_shm_name("ora_mp"),
            num_slots=3,
            camera_keys=DEFAULT_CAMERA_KEYS,
            camera_shapes=DEFAULT_CAMERA_SHAPES,
            state_dim=DEFAULT_STATE_DIM,
            enable_checksum=True,
        )
        self.addCleanup(client.close)

        parent_conn, child_conn = ctx.Pipe()
        proc = ctx.Process(
            target=_mp_consumer_worker,
            args=(client.spec.shm_name, num_frames, "ep_mp", True, child_conn),
        )
        proc.start()
        try:
            ready = parent_conn.recv()
            self.assertTrue(ready["ready"])
            self.assertEqual(tuple(ready["shapes"]), DEFAULT_CAMERA_SHAPES)

            for seq in range(num_frames):
                imgs = _make_rgb_frame(DEFAULT_CAMERA_SHAPES, seed=seq + 1)
                state = _make_state(DEFAULT_STATE_DIM, seed=seq)
                ref = client.write_frame(imgs, state, seq=seq, episode_id="ep_mp")
                parent_conn.send(
                    {"slot_idx": ref.slot_idx, "seq": ref.seq, "generation": ref.generation}
                )
                ack = parent_conn.recv()
                self.assertEqual(ack["ack_seq"], seq)
                expected_digests = tuple((b[0], b[-1], len(b)) for b in imgs)
                self.assertEqual(ack["cam_digests"], expected_digests)
                self.assertAlmostEqual(ack["first_state"], float(seq), places=5)

            summary = parent_conn.recv()
            self.assertTrue(summary["done"])
            self.assertEqual(len(summary["verified"]), num_frames)
        finally:
            parent_conn.close()
            proc.join(timeout=10.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        self.assertEqual(proc.exitcode, 0)

        # Multi-process zero-copy SHM vs compressed pipe round-trip latency on full 3x450x600x3 RGB (2.43 MB)
        bench_frames = 24
        frame_rgb = _make_rgb_frame(DEFAULT_CAMERA_SHAPES, seed=42)
        state_vec = _make_state(DEFAULT_STATE_DIM, seed=42)
        state_bytes = state_vec.tobytes()

        # 1) DirectShmClient -> DirectShmReceiver (spawned process, checksum off for peak path)
        shm_client = DirectShmClient.create_default(
            shm_name=make_shm_name("ora_bm"),
            num_slots=3,
            camera_keys=DEFAULT_CAMERA_KEYS,
            camera_shapes=DEFAULT_CAMERA_SHAPES,
            state_dim=DEFAULT_STATE_DIM,
            enable_checksum=False,
        )
        self.addCleanup(shm_client.close)
        p_shm, c_shm = ctx.Pipe()
        p_proc = ctx.Process(target=_mp_shm_bench_consumer, args=(shm_client.spec.shm_name, bench_frames, c_shm))
        p_proc.start()
        shm_rtts_ms: list[float] = []
        try:
            self.assertEqual(p_shm.recv(), "ready")
            for seq in range(bench_frames):
                t0 = time.perf_counter()
                ref = shm_client.write_frame(frame_rgb, state_vec, seq=seq, episode_id="ep_bench")
                p_shm.send((ref.slot_idx, ref.seq, ref.generation))
                self.assertEqual(p_shm.recv(), seq)
                shm_rtts_ms.append((time.perf_counter() - t0) * 1e3)
        finally:
            p_shm.close()
            p_proc.join(timeout=10.0)
        self.assertEqual(p_proc.exitcode, 0)

        # 2) Compressed IPC baseline (PIL JPEG Q=90 if installed, else zlib level=1 over Pipe)
        p_cmp, c_cmp = ctx.Pipe()
        c_proc = ctx.Process(target=_mp_compressed_pipe_consumer, args=(bench_frames, c_cmp))
        c_proc.start()
        cmp_rtts_ms: list[float] = []
        try:
            ready_tag, baseline_kind = p_cmp.recv()
            self.assertEqual(ready_tag, "ready")
            if baseline_kind == "jpeg":
                from PIL import Image  # type: ignore[import-not-found]
                import io
            for seq in range(bench_frames):
                t0 = time.perf_counter()
                if baseline_kind == "jpeg":
                    blobs = []
                    for raw, (h, w, _) in zip(frame_rgb, DEFAULT_CAMERA_SHAPES):
                        buf = io.BytesIO()
                        Image.frombytes("RGB", (w, h), raw).save(buf, format="JPEG", quality=90)
                        blobs.append(buf.getvalue())
                else:
                    blobs = [zlib.compress(raw, level=1) for raw in frame_rgb]
                p_cmp.send((seq, blobs, state_bytes))
                self.assertEqual(p_cmp.recv(), seq)
                cmp_rtts_ms.append((time.perf_counter() - t0) * 1e3)
        finally:
            p_cmp.close()
            c_proc.join(timeout=10.0)
        self.assertEqual(c_proc.exitcode, 0)

        shm_sorted = sorted(shm_rtts_ms)
        cmp_sorted = sorted(cmp_rtts_ms)
        shm_p50 = shm_sorted[len(shm_sorted) // 2]
        cmp_p50 = cmp_sorted[len(cmp_sorted) // 2]
        self.assertLess(
            shm_p50,
            cmp_p50,
            msg=f"Expected SHM P50 ({shm_p50:.3f} ms) < {baseline_kind} baseline P50 ({cmp_p50:.3f} ms)",
        )


if __name__ == "__main__":
    unittest.main()
