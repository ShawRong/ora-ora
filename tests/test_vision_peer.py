# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU and multi-process tests for zero-GIL VisionPeer (2+1 camera-parallel ViT)."""

from __future__ import annotations

from contextlib import nullcontext
import json
import multiprocessing as mp
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from ora_ora.serving import direct_actor_runtime as actor, overlay_hooks, vision_peer as peer
from ora_ora.serving.vision_peer import (
    BACKEND_STOCK_BF16,
    BACKEND_W16A16_V4,
    STATUS_OK,
    VisionPeerClient,
    VisionPeerPaths,
    VisionPeerServer,
    VisionPeerShm,
    VisionPeerSpec,
    _OFF_RESP_HASH,
    compute_frame_hash64,
)

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


def _deterministic_encode_bytes(raw: bytes | memoryview, out_nbytes: int) -> bytes:
    """Pure-stdlib deterministic camera encoder for CPU unit tests (no torch/numpy needed)."""
    mv = memoryview(raw)
    seed = (mv[0] + mv[len(mv) // 2] * 3 + mv[-1] * 7) & 0xFF
    return bytes((seed ^ (i & 0xFF)) for i in range(out_nbytes))


def _mp_peer_server_worker(
    shm_path: str,
    req_sock: str,
    resp_sock: str,
    cam_shape: tuple[int, int, int],
    emb_shape: tuple[int, int],
    ready_q: mp.Queue,
    stop_ev: mp.Event,
) -> None:
    paths = VisionPeerPaths(Path(shm_path), Path(req_sock), Path(resp_sock))
    spec = VisionPeerSpec(cam_shape=cam_shape, emb_shape=emb_shape)

    def _encode(shm: VisionPeerShm, _backend: int) -> int:
        out_bytes = _deterministic_encode_bytes(shm.input_view(), spec.output_nbytes)
        shm.output_view()[:] = out_bytes
        return 42

    with VisionPeerServer(paths, _encode, spec=spec, create_shm=False, register_cuda_host=False) as srv:
        srv.start_background()
        ready_q.put("ready")
        stop_ev.wait(timeout=15.0)
        srv.stop()


class TestVisionPeer(unittest.TestCase):
    def _small_spec(self) -> VisionPeerSpec:
        return VisionPeerSpec(cam_shape=(16, 20, 3), emb_shape=(8, 16))

    def test_01_offload_roundtrip_and_zero_cross_frame_mixing(self) -> None:
        spec = self._small_spec()
        with tempfile.TemporaryDirectory(prefix="vp_") as td:
            paths = VisionPeerPaths.for_pair("t01", shm_dir=td, sock_dir=td)

            def _encode_1cam(shm: VisionPeerShm, _backend: int) -> int:
                shm.output_view()[:] = _deterministic_encode_bytes(shm.input_view(), spec.output_nbytes)
                return 123

            with VisionPeerServer(
                paths, _encode_1cam, spec=spec, create_shm=True, register_cuda_host=False, unlink_shm_on_close=True
            ) as srv:
                srv.start_background()
                with VisionPeerClient(paths, spec=spec, register_cuda_host=False) as cli:
                    self.assertTrue(cli.wait_server_ready(timeout_s=5.0))
                    for step in range(10):
                        cam01 = bytes([(step * 11 + i) & 0xFF for i in range(spec.input_nbytes * 2)])
                        cam2 = bytes([(step * 29 + i * 3) & 0xFF for i in range(spec.input_nbytes)])
                        expected_cam01 = _deterministic_encode_bytes(cam01, spec.output_nbytes * 2)
                        expected_cam2 = _deterministic_encode_bytes(cam2, spec.output_nbytes)
                        expected_full = expected_cam01 + expected_cam2

                        res = cli.encode_3cam(
                            cam01,
                            cam2,
                            local_2cam_launch_fn=lambda x: _deterministic_encode_bytes(x, spec.output_nbytes * 2),
                            local_3cam_fn=lambda: expected_full,
                            join_fn=lambda out2, shm: out2 + bytes(shm.output_view()),
                            backend=BACKEND_W16A16_V4,
                        )
                        self.assertEqual(res.path, "offload_2plus1")
                        self.assertEqual(res.peer_gpu_us, 123)
                        self.assertEqual(res.embedding, expected_full)
                    self.assertEqual(cli.stats.offload_hits, 10)
                    self.assertEqual(srv.handled_offloads, 10)
            # Clean SHM and socket removal on exit.
            self.assertFalse(paths.shm_path.exists())
            self.assertFalse(paths.req_sock_path.exists())
            self.assertFalse(paths.resp_sock_path.exists())

    def test_02_thinker_busy_instant_fallback_and_late_race_rejection(self) -> None:
        spec = self._small_spec()
        with tempfile.TemporaryDirectory(prefix="vp_") as td:
            paths = VisionPeerPaths.for_pair("t02", shm_dir=td, sock_dir=td)
            encode_calls = [0]

            def _encode_1cam(shm: VisionPeerShm, _backend: int) -> int:
                encode_calls[0] += 1
                shm.output_view()[:] = _deterministic_encode_bytes(shm.input_view(), spec.output_nbytes)
                return 55

            with VisionPeerServer(
                paths, _encode_1cam, spec=spec, create_shm=True, register_cuda_host=False, unlink_shm_on_close=True
            ) as srv:
                srv.start_background()
                with VisionPeerClient(paths, spec=spec, register_cuda_host=False) as cli:
                    self.assertTrue(cli.wait_server_ready(timeout_s=5.0))
                    cam01 = bytes(spec.input_nbytes * 2)
                    cam2 = bytes([7] * spec.input_nbytes)
                    local_full = b"LOCAL3CAM"

                    # Normal busy admission: zero socket wakeups, zero peer encode calls!
                    with srv.thinker_busy():
                        for _ in range(5):
                            res = cli.encode_3cam(
                                cam01,
                                cam2,
                                local_2cam_launch_fn=lambda _x: b"",
                                local_3cam_fn=lambda: local_full,
                                join_fn=lambda _o, _s: b"BAD",
                            )
                            self.assertEqual(res.path, "local_fallback_busy")
                            self.assertEqual(res.embedding, local_full)
                        self.assertEqual(encode_calls[0], 0)

                        # Late-busy race: bypass client busy check -> server rejects without encoding!
                        synced = [False]
                        res_race = cli.encode_3cam(
                            cam01,
                            cam2,
                            local_2cam_launch_fn=lambda _x: b"",
                            local_3cam_fn=lambda: local_full,
                            join_fn=lambda _o, _s: b"BAD",
                            sync_2cam_on_fallback_fn=lambda: synced.__setitem__(0, True),
                            bypass_busy_check=True,
                        )
                        self.assertEqual(res_race.path, "local_fallback_rejected_busy")
                        self.assertEqual(res_race.embedding, local_full)
                        self.assertTrue(synced[0])
                        self.assertEqual(encode_calls[0], 0)
                        self.assertEqual(srv.rejected_busy, 1)

                    # Instant recovery once Thinker leaves busy context!
                    res_rec = cli.encode_3cam(
                        cam01,
                        cam2,
                        local_2cam_launch_fn=lambda _x: b"2C",
                        local_3cam_fn=lambda: local_full,
                        join_fn=lambda o2, shm: o2 + bytes(shm.output_view()),
                    )
                    self.assertEqual(res_rec.path, "offload_2plus1")
                    self.assertEqual(encode_calls[0], 1)

    def test_03_hash_mismatch_and_timeout_fail_closed_to_local_fallback(self) -> None:
        spec = self._small_spec()
        with tempfile.TemporaryDirectory(prefix="vp_") as td:
            paths = VisionPeerPaths.for_pair("t03", shm_dir=td, sock_dir=td)

            # Corrupt hash in server reply -> client must reject & fall back to local 3-cam!
            def _bad_hash_encode(shm: VisionPeerShm, _backend: int) -> int:
                shm.output_view()[:] = bytes(spec.output_nbytes)
                return 10

            with VisionPeerServer(
                paths, _bad_hash_encode, spec=spec, create_shm=True, register_cuda_host=False, unlink_shm_on_close=True
            ) as srv:
                orig_notify = srv._notify_reply

                def _tamper_notify(seq: int, fhash: int) -> None:
                    srv.shm.write_u64(_OFF_RESP_HASH, fhash ^ 0x1)
                    orig_notify(seq, fhash ^ 0x1)

                srv._notify_reply = _tamper_notify  # type: ignore[method-assign]
                srv.start_background()
                with VisionPeerClient(paths, spec=spec, register_cuda_host=False) as cli:
                    self.assertTrue(cli.wait_server_ready(timeout_s=5.0))
                    res = cli.encode_3cam(
                        b"01",
                        bytes([3] * spec.input_nbytes),
                        local_2cam_launch_fn=lambda _x: b"2C",
                        local_3cam_fn=lambda: b"SAFE_LOCAL",
                        join_fn=lambda _o, _s: b"UNSAFE_JOIN",
                    )
                    self.assertEqual(res.path, "local_fallback_hash_mismatch")
                    self.assertEqual(res.embedding, b"SAFE_LOCAL")
                    self.assertEqual(cli.stats.fallback_hash_mismatch, 1)

            # Timeout test: slow server exceeding timeout_ms -> clean local fallback!
            paths2 = VisionPeerPaths.for_pair("t03b", shm_dir=td, sock_dir=td)

            def _slow_encode(shm: VisionPeerShm, _backend: int) -> int:
                time.sleep(0.06)
                shm.output_view()[:] = bytes(spec.output_nbytes)
                return 60000

            with VisionPeerServer(
                paths2, _slow_encode, spec=spec, create_shm=True, register_cuda_host=False, unlink_shm_on_close=True
            ) as srv2:
                srv2.start_background()
                with VisionPeerClient(paths2, spec=spec, register_cuda_host=False) as cli2:
                    self.assertTrue(cli2.wait_server_ready(timeout_s=5.0))
                    res2 = cli2.encode_3cam(
                        b"01",
                        bytes([5] * spec.input_nbytes),
                        local_2cam_launch_fn=lambda _x: b"2C",
                        local_3cam_fn=lambda: b"SAFE_TIMEOUT_LOCAL",
                        join_fn=lambda _o, _s: b"UNSAFE",
                        timeout_ms=5.0,
                    )
                    self.assertEqual(res2.path, "local_fallback_timeout")
                    self.assertEqual(res2.embedding, b"SAFE_TIMEOUT_LOCAL")
                    self.assertEqual(cli2.stats.fallback_timeout, 1)

    def test_04_multiprocess_repeated_restarts_zero_leaks(self) -> None:
        spec = self._small_spec()
        ctx = mp.get_context("spawn")
        with tempfile.TemporaryDirectory(prefix="vp_") as td:
            paths = VisionPeerPaths.for_pair("t04", shm_dir=td, sock_dir=td)
            for restart_idx in range(3):
                with VisionPeerShm(
                    paths.shm_path,
                    spec=spec,
                    create=True,
                    generation=restart_idx + 1,
                    register_cuda_host=False,
                    unlink_on_close=True,
                ):
                    ready_q: mp.Queue = ctx.Queue()
                    stop_ev = ctx.Event()
                    proc = ctx.Process(
                        target=_mp_peer_server_worker,
                        args=(
                            str(paths.shm_path),
                            str(paths.req_sock_path),
                            str(paths.resp_sock_path),
                            spec.cam_shape,
                            spec.emb_shape,
                            ready_q,
                            stop_ev,
                        ),
                    )
                    proc.start()
                    try:
                        self.assertEqual(ready_q.get(timeout=10.0), "ready")
                        with VisionPeerClient(paths, spec=spec, register_cuda_host=False) as cli:
                            self.assertTrue(cli.wait_server_ready(timeout_s=5.0))
                            self.assertEqual(cli.shm.generation, restart_idx + 1)
                            cam2 = bytes([(restart_idx * 17 + i) & 0xFF for i in range(spec.input_nbytes)])
                            exp = b"L2" + _deterministic_encode_bytes(cam2, spec.output_nbytes)
                            res = cli.encode_3cam(
                                b"01",
                                cam2,
                                local_2cam_launch_fn=lambda _x: b"L2",
                                local_3cam_fn=lambda: b"FAIL",
                                join_fn=lambda o2, shm: o2 + bytes(shm.output_view()),
                            )
                            self.assertEqual(res.path, "offload_2plus1")
                            self.assertEqual(res.embedding, exp)
                    finally:
                        stop_ev.set()
                        proc.join(timeout=10.0)
                        self.assertEqual(proc.exitcode, 0)
                self.assertFalse(paths.shm_path.exists())
                self.assertFalse(paths.req_sock_path.exists())
                self.assertFalse(paths.resp_sock_path.exists())

    def test_05_frame_hash_sensitivity(self) -> None:
        a = bytearray(256)
        b = bytearray(256)
        b[128] = 1
        self.assertNotEqual(compute_frame_hash64(1, a), compute_frame_hash64(1, b))
        self.assertNotEqual(compute_frame_hash64(1, a), compute_frame_hash64(2, a))


class TestPeerLifecycle(unittest.TestCase):
    def setUp(self):
        td = self.enterContext(tempfile.TemporaryDirectory())
        self.paths = VisionPeerPaths.from_socket(Path(td) / "v")
        self.spec = VisionPeerSpec((2, 4, 3), (2, 4096))

    def test_deadline_includes_staging_and_launch(self):
        with (VisionPeerServer(self.paths, Mock(), create_shm=True, spec=self.spec,
                               register_cuda_host=False, unlink_shm_on_close=True) as server,
              VisionPeerClient(self.paths, spec=self.spec, register_cuda_host=False) as client):
            server.shm.set_server_ready(True)
            local, join = Mock(return_value="local"), Mock()
            with (patch.object(client, "_wait_reply", return_value=False) as wait,
                  patch.object(peer.time, "perf_counter", side_effect=[0, 0.007, 0.012])):
                result = client.encode_3cam(None, bytes(self.spec.input_nbytes), local_2cam_launch_fn=Mock(),
                                            local_3cam_fn=local, join_fn=join, deadline_ms=12)
            self.assertAlmostEqual(wait.call_args.args[1], 5)
            self.assertEqual(result.path, "local_fallback_timeout")
            self.assertEqual(result.embedding, "local")
            join.assert_not_called()

    def test_socket_conflict_preserves_files_and_releases_mappings(self):
        options = dict(spec=self.spec, register_cuda_host=False)
        request, reply = self.paths.req_sock_path, self.paths.resp_sock_path
        request.write_text("in use")
        with self.assertRaises(OSError):
            VisionPeerServer(self.paths, Mock(), create_shm=True, unlink_shm_on_close=True, **options)
        self.assertEqual(request.read_text(), "in use")
        self.assertFalse(self.paths.shm_path.exists())
        request.unlink()
        self.paths.shm_path.write_text("in use")
        with self.assertRaises(FileExistsError):
            VisionPeerServer(self.paths, Mock(), create_shm=True, exclusive_shm=True, **options)
        self.assertEqual(self.paths.shm_path.read_text(), "in use")
        self.paths.shm_path.unlink()
        with VisionPeerServer(self.paths, Mock(), create_shm=True, unlink_shm_on_close=True, **options):
            reply.write_text("in use")
            with self.assertRaises(OSError):
                VisionPeerClient(self.paths, **options)
            self.assertEqual(reply.read_text(), "in use")
            self.assertTrue(request.is_socket())
        self.assertFalse(self.paths.shm_path.exists())

    def test_mixed_server_defaults_prime_fixed_camera_layout_once(self):
        shapes = ((540, 960, 3), (360, 640, 3), (360, 640, 3))
        encoder = NS(_cuda_image_shapes={shape: "processor" for shape in shapes})
        policy = NS(hidden_size=4096, encoder=encoder, adapter=NS(_image_stats=([0.5] * 3, [0.25] * 3)))
        grid = [[1, 28, 38]]

        def prime(image):
            self.assertEqual(image.shape, peer.DEFAULT_CAM_SHAPE)
            encoder._cuda_image_shapes[image.shape] = (NS(tolist=lambda: grid), 16, 2, 2)

        encoder._process_image_cuda = Mock(side_effect=prime)
        numpy_mod = NS(zeros=lambda shape, dtype: NS(shape=shape), uint8=object())
        with patch.dict(sys.modules, {"numpy": numpy_mod}), patch.dict(os.environ, {}, clear=True):
            for _ in range(2):
                overlay_hooks.configure_vision_peer(policy, shapes)
                layout = json.loads(os.environ["ORA_VISION_PEER_LAYOUT"])
                self.assertEqual(tuple(layout["shape"]), peer.DEFAULT_CAM_SHAPE)
                self.assertEqual(layout["grid"], grid)
            encoder._process_image_cuda.assert_called_once()
            del encoder._cuda_image_shapes[peer.DEFAULT_CAM_SHAPE]
            encoder._process_image_cuda.side_effect = RuntimeError("unavailable")
            with self.assertLogs(overlay_hooks.logger):
                overlay_hooks.configure_vision_peer(policy, shapes)
            self.assertNotIn("ORA_VISION_PEER_LAYOUT", os.environ)

    def test_scheduler_guard_covers_the_whole_replan_and_unwinds_on_error(self):
        env = {"ORA_VISION_PEER_SOCKET": str(self.paths.req_sock_path)}
        self.enterContext(patch.dict(os.environ, env, clear=True))
        shape = self.spec.cam_shape
        route = (NS(tolist=lambda: [[1, 2, 4]]), 1, 2, 2)
        policy = NS(hidden_size=4096, encoder=NS(_cuda_image_shapes={shape: route}),
                    adapter=NS(_image_stats=([0.5] * 3, [0.5] * 3)))
        overlay_hooks.configure_vision_peer(policy, [shape] * 3)
        with (patch.object(overlay_hooks, "_install_gdn_sync_hooks"), patch.object(overlay_hooks, "_install_opt_kernel_hooks"),
              patch.object(overlay_hooks, "register_post_import_patch") as register):
            overlay_hooks.install_all_hooks()
            register.assert_called_once_with("sglang.srt.managers.scheduler", overlay_hooks._patch_vision_peer_scheduler)

        events = []
        server = VisionPeerServer(self.paths, Mock(), spec=self.spec, create_shm=True,
                                  register_cuda_host=False, unlink_shm_on_close=True)
        self.addCleanup(server.close)

        class Scheduler:
            tp_worker = NS(model_runner=NS(model=NS(visual=object())))
            idle = False

            def is_fully_idle(self):
                return self.idle

            def run_batch(self, fail=False):
                events.append(server.shm.is_thinker_busy())
                if fail:
                    raise RuntimeError("replan failed")

            def on_idle(self):
                events.append(server.shm.is_thinker_busy())

            def run_event_loop(self):
                self.run_batch()
                self.on_idle()
                self.run_batch()
                self.idle = True
                self.on_idle()
                self.run_batch(fail=True)

        scheduler = Scheduler()
        overlay_hooks._patch_vision_peer_scheduler(NS(Scheduler=Scheduler))
        overlay_hooks._patch_vision_peer_scheduler(NS(Scheduler=Scheduler))
        with (patch.object(overlay_hooks, "_PeerEncoder", return_value=NS(spec=self.spec)) as encoder,
              patch.object(peer, "VisionPeerServer", return_value=server) as factory,
              self.assertRaisesRegex(RuntimeError, "replan failed")):
            scheduler.run_event_loop()
        factory.assert_called_once_with(self.paths, encoder.return_value, spec=self.spec,
                                        create_shm=True, exclusive_shm=True, unlink_shm_on_close=True)
        self.assertEqual(events, [True, True, True, False, True])
        self.assertEqual(server._busy_depth, 0)
        self.assertTrue(server.shm.closed)


def _record_cpu(fn, *, keep_graph=True):
    return NS(replay=Mock(wraps=fn), raw_cuda_graph=lambda: id(fn), keep_graph=keep_graph)


@unittest.skipIf(torch is None, "needs CPU PyTorch and NumPy")
class TestSplitVision(unittest.TestCase):
    def setUp(self):
        td = self.enterContext(tempfile.TemporaryDirectory())
        with (patch.object(actor.DirectActorRunner, "_start"), patch.object(actor.DirectActorRunner, "reset_episode")):
            runner = self.runner = actor.DirectActorRunner(
                actor.DirectActorConfig("policy", vision_peer_socket=Path(td) / "v", vision_peer_deadline_ms=100)
            )
        runner.turn = 1
        runner.resident_tokens, runner.next_position, runner.physical_tokens = 100, 20, 100
        runner.fsq_decoder = Mock()
        runner._torch, runner.device = torch, torch.device("cpu")
        self.camera = camera = actor._Camera.__new__(actor._Camera)
        camera.shape = (2, 4, 3)
        camera.host = torch.arange(72, dtype=torch.uint8).reshape(3, *camera.shape)
        camera.images = camera.host.numpy()
        self.grid = [[1, 2, 4]] * 3
        camera.transform = actor._CameraPixels(self.grid, 1, 2, 2, [[0.5] * 3, [0.25] * 3], "cpu")
        self.enterContext(patch.object(actor, "_resize", lambda x, h, w: x))
        self.enterContext(patch.object(actor, "_record", side_effect=_record_cpu))
        self.enterContext(patch.object(actor, "VisionPeerClient", side_effect=lambda paths, **kw:
                                      peer.VisionPeerClient(paths, register_cuda_host=False, **kw)))
        make = Mock(return_value=(self.encode, BACKEND_W16A16_V4))
        self.split = actor._SplitVision(runner, camera, self.grid, 6, make)
        self.addCleanup(self.split.close)

    @staticmethod
    def encode(pixels):
        return pixels.reshape(-1, 4 * 6).mean(1, keepdim=True).expand(-1, 4096)

    def start_peer(self, encode):
        server = self.enterContext(VisionPeerServer(
            self.split.paths, encode, spec=self.split.spec, register_cuda_host=False,
            create_shm=True, unlink_shm_on_close=True,
        ))
        server.start_background()
        self.split.client = VisionPeerClient(self.split.paths, spec=self.split.spec)
        self.assertTrue(self.split.client.wait_server_ready(timeout_s=2))
        return server

    def test_real_2plus1_shared_address_busy_and_reconnect(self):
        received = []

        def encode_one(shm, backend):
            received.append((backend, shm.input_np.copy()))
            shm.output_t.copy_(self.encode(self.camera.transform(shm.input_t[None])))

        split, runner = self.split, self.runner
        address = split.embeddings.data_ptr()
        split.run(runner)
        self.assertTrue(torch.equal(split.embeddings, self.encode(self.camera.pixels())))
        server = self.start_peer(encode_one)
        for n in range(3):
            self.camera.host.add_(17)
            split.run(runner)
            self.assertEqual(received[-1][0], BACKEND_W16A16_V4)
            np.testing.assert_array_equal(received[-1][1], self.camera.images[2])
            self.assertEqual(split.embeddings.data_ptr(), address)
            if n == 0:
                split.close()
        with server.thinker_busy():
            self.camera.host.add_(29)
            split.run(runner)
        diag = runner.diagnostics()
        self.assertEqual((diag["vision_peer_offloads"], diag["vision_peer_fallbacks"], diag["vision_peer_busy_skips"]), (3, 2, 1))

    def test_blocked_peer_timeout_no_stale_overwrite(self):
        release = threading.Event()

        def blocked(shm, backend):
            release.wait(2)
            shm.output_t.fill_(123)

        server = self.start_peer(blocked)
        self.addCleanup(release.set)
        split, runner = self.split, self.runner
        split.deadline_ms = 3.0
        split.run(runner)
        self.assertEqual(split.client.stats.fallback_timeout, 1)
        first = self.camera.images[2].copy()
        self.camera.host.add_(31)
        split.close()
        with patch.object(VisionPeerClient, "_wait_reply", side_effect=AssertionError("waited twice")):
            split.run(runner)
        np.testing.assert_array_equal(server.shm.input_np, first)
        self.assertTrue(torch.equal(split.embeddings, self.encode(self.camera.pixels())))
        release.set()
        self.assertTrue(split.client._wait_reply(1, 1000))
        split.deadline_ms = 100
        for _ in range(2):
            split.run(runner)
            self.assertTrue(split.tail.eq(123).all())
        self.assertEqual(runner.diagnostics()["vision_peer_offloads"], 2)


if __name__ == "__main__":
    unittest.main()
