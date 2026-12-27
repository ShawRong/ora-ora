# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU and multi-process tests for zero-GIL VisionPeer (2+1 camera-parallel ViT)."""

from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
import struct
import tempfile
import time
import unittest

from ora_ora.serving.vision_peer import (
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


if __name__ == "__main__":
    unittest.main()
