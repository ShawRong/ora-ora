# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the opt-in DirectActor paths and Thinker admission control."""

from __future__ import annotations

from contextlib import nullcontext
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from ora_ora.cli import _merge_role_env
from ora_ora.config import load_deployment_config
from ora_ora.serving import direct_actor_runtime as actor
from ora_ora.serving import direct_actor_server, overlay_hooks, vision_peer as peer

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


PAIR = Path(__file__).resolve().parents[1] / "configs" / "pair_2gpu_oh_my_gah_nvfp4.yaml"
TIMINGS = ("camera_fill_us", "prep_us", "graph_submit_us", "sync_us", "post_us")


def _runner(**options):
    with (patch.object(actor.DirectActorRunner, "_start"), patch.object(actor.DirectActorRunner, "reset_episode")):
        runner = actor.DirectActorRunner(actor.DirectActorConfig("policy", **options))
    runner.turn = 1
    runner.resident_tokens, runner.next_position, runner.physical_tokens = 100, 20, 100
    runner.fsq_decoder = Mock()
    return runner


class TestConfigurationAndTiming(unittest.TestCase):
    def test_defaults_and_env(self):
        cfg = actor.DirectActorConfig("policy")
        self.assertIsNone(cfg.vision_peer_socket)
        self.assertEqual(cfg.vision_peer_deadline_ms, 12.0)
        self.assertFalse(cfg.target_rooted_verify)
        keys = {"ORA_VISION_PEER_SOCKET", "ORA_VISION_PEER_DEADLINE_MS",
                "ORA_TARGET_ROOTED_VERIFY", "ORA_HOST_TIMING_BREAKDOWN"}
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(keys.isdisjoint(cfg.environment()))
            plan = load_deployment_config(PAIR).build_launch_plan(runtime_profile="oh-my-gah")
            for role in ("actor", "thinker"):
                self.assertTrue(keys.isdisjoint(plan[role]["env"]))
            self.assertFalse(_runner()._host_timing)
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "deadline"):
                actor.DirectActorConfig("policy", vision_peer_deadline_ms=invalid)
        with self.assertRaisesRegex(ValueError, "boolean"):
            actor.DirectActorConfig("policy", target_rooted_verify="0")

        env = {"ORA_VISION_PEER_SOCKET": "vp.sock", "ORA_VISION_PEER_DEADLINE_MS": "2.75",
               "ORA_TARGET_ROOTED_VERIFY": "1", "ORA_HOST_TIMING_BREAKDOWN": "1"}
        args = NS(checkpoint="policy", profile="oh-my-gah", max_context_tokens=8192, mem_fraction=0.72)
        with (patch.dict(os.environ, env, clear=True), patch.object(direct_actor_server, "parse_args", return_value=args),
              patch.object(direct_actor_server, "serve_actor"), patch.object(actor, "DirectActorRunner") as runner):
            direct_actor_server.main(runner, actor.DirectActorConfig)
            opts = runner.call_args.args[0]
            self.assertEqual(opts.vision_peer_socket, "vp.sock")
            self.assertEqual(opts.vision_peer_deadline_ms, 2.75)
            self.assertTrue(opts.target_rooted_verify)
            self.assertTrue(opts.prevent_repeats)
            self.assertEqual(opts.base_action_temperature, 0.05)
            for key in keys - {"ORA_HOST_TIMING_BREAKDOWN"}:
                self.assertEqual(opts.environment()[key], env[key])
            plan = load_deployment_config(PAIR).build_launch_plan(runtime_profile="oh-my-gah")
            for key, value in env.items():
                self.assertEqual(plan["actor"]["env"][key], value)
            self.assertEqual(plan["thinker"]["env"]["ORA_VISION_PEER_SERVER"], "1")
            self.assertEqual(plan["thinker"]["env"]["ORA_VISION_PEER_SOCKET"], opts.vision_peer_socket)
            self.assertNotIn("ORA_VISION_PEER_SERVER", plan["actor"]["env"])
            self.assertNotIn("ORA_TARGET_ROOTED_VERIFY", plan["thinker"]["env"])
            self.assertTrue(keys.isdisjoint(_merge_role_env({})))
            self.assertNotIn("ORA_HOST_TIMING_BREAKDOWN", _merge_role_env(plan["thinker"]["env"]))

    def test_yaml_and_m5(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {}, clear=True):
            path = Path(td) / "pair.yaml"
            path.write_text(PAIR.read_text().replace(
                "actor:\n", "actor:\n  vision_peer_socket: pair.sock\n  vision_peer_deadline_ms: 8.5\n"
                "  target_rooted_verify: true\n", 1
            ))
            cfg = load_deployment_config(path)
            plan = cfg.build_launch_plan(runtime_profile="oh-my-gah")
            self.assertEqual(plan["actor"]["env"]["ORA_VISION_PEER_DEADLINE_MS"], "8.5")
            self.assertEqual(plan["thinker"]["env"]["ORA_VISION_PEER_SOCKET"], "pair.sock")
            self.assertEqual(plan["actor"]["env"]["ORA_TARGET_ROOTED_VERIFY"], "1")
        self.assertFalse(_runner(verify_width=5, target_rooted_verify=True)._rooted_verify)

    def test_stage_times_and_no_extra_clock_reads_when_disabled(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), patch.dict(os.environ, {"ORA_HOST_TIMING_BREAKDOWN": str(int(enabled))}):
                runner = _runner()
                runner._can_capture = True
                runner._observation = lambda *_: NS(proprioception_enabled=True)
                fixed = runner._fixed = actor._FixedAction.__new__(actor._FixedAction)
                fixed.prefix, fixed.stream = (100, 20), Mock(cuda_stream=1)
                runner._torch = NS(inference_mode=nullcontext, cuda=NS(current_stream=Mock(return_value=fixed.stream)))
                fixed.camera = NS(tokens=range(917), fill=lambda _: True)
                fixed.block, fixed.verify_width = NS(key=(1017, 42)), 4
                fixed.lib, fixed.handle = NS(run=lambda *_: 0), 1
                fixed.draft, fixed.host, fixed.count = Mock(), NS(tolist=lambda: [1] * 5), NS(item=lambda: 0)
                times = [0, 1, 3, 6, 9, 15, 16] if enabled else [0, 16]
                with patch.object(actor.time, "perf_counter", side_effect=[t * 1e-6 for t in times]) as clock:
                    result = runner.step_action_jpegs([], None)
                self.assertEqual(clock.call_count, len(times))
                fixed.stream.synchronize.assert_called_once()
                diag = runner.diagnostics()
                if enabled:
                    for key, value in zip(TIMINGS, (2, 4, 3, 6, 1), strict=True):
                        self.assertAlmostEqual(diag[key], value)
                    self.assertAlmostEqual(sum(diag[k] for k in TIMINGS), 1000 * result.total_ms)
                else:
                    self.assertTrue(set(TIMINGS).isdisjoint(diag))
                self.assertEqual(diag["verify_accept_hist"], [1, 0, 0, 0, 0])
                diag["verify_accept_hist"][0] = 99
                self.assertEqual(runner.diagnostics()["verify_accept_hist"][0], 1)


class TestPeerLifecycle(unittest.TestCase):
    def setUp(self):
        td = self.enterContext(tempfile.TemporaryDirectory())
        self.paths = peer.VisionPeerPaths.from_socket(Path(td) / "v")
        self.spec = peer.VisionPeerSpec((2, 4, 3), (2, 4096))

    def test_deadline_includes_staging_and_launch(self):
        with (peer.VisionPeerServer(self.paths, Mock(), create_shm=True, spec=self.spec,
                                    register_cuda_host=False, unlink_shm_on_close=True) as server,
              peer.VisionPeerClient(self.paths, spec=self.spec, register_cuda_host=False) as client):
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
            peer.VisionPeerServer(self.paths, Mock(), create_shm=True, unlink_shm_on_close=True, **options)
        self.assertEqual(request.read_text(), "in use")
        self.assertFalse(self.paths.shm_path.exists())
        request.unlink()
        self.paths.shm_path.write_text("in use")
        with self.assertRaises(FileExistsError):
            peer.VisionPeerServer(self.paths, Mock(), create_shm=True, exclusive_shm=True, **options)
        self.assertEqual(self.paths.shm_path.read_text(), "in use")
        self.paths.shm_path.unlink()
        with peer.VisionPeerServer(self.paths, Mock(), create_shm=True, unlink_shm_on_close=True, **options):
            reply.write_text("in use")
            with self.assertRaises(OSError):
                peer.VisionPeerClient(self.paths, **options)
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
        numpy = NS(zeros=lambda shape, dtype: NS(shape=shape), uint8=object())
        with patch.dict(sys.modules, {"numpy": numpy}), patch.dict(os.environ, {}, clear=True):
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
        self.assertEqual(json.loads(os.environ["ORA_VISION_PEER_LAYOUT"])["grid"], [[1, 2, 4]])
        with (patch.object(overlay_hooks, "_install_gdn_sync_hooks"), patch.object(overlay_hooks, "_install_opt_kernel_hooks"),
              patch.object(overlay_hooks, "register_post_import_patch") as register):
            overlay_hooks.install_all_hooks()
            register.assert_called_once_with("sglang.srt.managers.scheduler", overlay_hooks._patch_vision_peer_scheduler)

        events = []
        server = peer.VisionPeerServer(self.paths, Mock(), spec=self.spec, create_shm=True,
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
        self.assertFalse(server._thread.is_alive())
        self.assertFalse(self.paths.req_sock_path.exists())
        self.assertFalse(self.paths.shm_path.exists())
        self.assertIs(scheduler.run_batch.__func__, Scheduler.run_batch)

    def test_no_hooks_without_layout_and_startup_failure_stays_local(self):
        with (patch.dict(os.environ, {}, clear=True), patch.object(overlay_hooks, "_install_gdn_sync_hooks"),
              patch.object(overlay_hooks, "_install_opt_kernel_hooks"),
              patch.object(overlay_hooks, "register_post_import_patch") as register):
            overlay_hooks.install_all_hooks()
            register.assert_not_called()
        scheduler = type("Scheduler", (), {"run_event_loop": lambda self: 42})
        overlay_hooks._patch_vision_peer_scheduler(NS(Scheduler=scheduler))
        with patch.object(overlay_hooks, "_start_vision_peer", side_effect=OSError), self.assertLogs(overlay_hooks.logger):
            self.assertEqual(scheduler().run_event_loop(), 42)


# Capture Python callables as replayable CPU graphs, retaining their original storage.
def _record_cpu(fn, *, keep_graph=True):
    return NS(replay=Mock(wraps=fn), raw_cuda_graph=lambda: id(fn), keep_graph=keep_graph)


@unittest.skipIf(torch is None, "needs CPU PyTorch and NumPy")
class TestSplitVision(unittest.TestCase):
    def setUp(self):
        td = self.enterContext(tempfile.TemporaryDirectory())
        self.runner = runner = _runner(vision_peer_socket=Path(td) / "v", vision_peer_deadline_ms=100)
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
        make = Mock(return_value=(self.encode, peer.BACKEND_W16A16_V4))
        self.split = actor._SplitVision(runner, camera, self.grid, 6, make)
        self.addCleanup(self.split.close)
        self.assertEqual([call.args[0] for call in make.call_args_list], [self.grid, self.grid[:2]])

    @staticmethod
    def encode(pixels):
        return pixels.reshape(-1, 4 * 6).mean(1, keepdim=True).expand(-1, 4096)

    def start_peer(self, encode):
        server = self.enterContext(peer.VisionPeerServer(
            self.split.paths, encode, spec=self.split.spec, register_cuda_host=False,
            create_shm=True, unlink_shm_on_close=True,
        ))
        server.start_background()
        self.split.client = actor.VisionPeerClient(self.split.paths, spec=self.split.spec)
        self.assertTrue(self.split.client.wait_server_ready(timeout_s=2))
        return server

    def test_worker_camera_pipeline_downloads_only_matching_backend(self):
        stream = Mock()
        cuda = NS(device=nullcontext, stream=nullcontext, Stream=Mock(return_value=stream),
                  current_stream=Mock(return_value=object()))
        zeros = torch.zeros
        with (patch.object(torch, "cuda", cuda),
              patch.object(torch, "zeros", lambda *a, pin_memory, **kw: zeros(*a, **kw)),
              patch.object(actor, "_vision_forward", return_value=(self.encode, peer.BACKEND_W16A16_V4))):
            encode = overlay_hooks._PeerEncoder(NS(device="cpu"), self.camera.shape, self.grid[:1],
                                                1, 2, 2, [[0.5] * 3, [0.25] * 3])
            self.assertEqual(encode.spec, self.split.spec)
            shm = NS(input_t=self.camera.host[2], output_t=torch.empty(encode.spec.emb_shape, dtype=torch.bfloat16))
            with self.assertRaisesRegex(ValueError, "backend"):
                encode(shm, peer.BACKEND_STOCK_BF16)
            stream.synchronize.assert_not_called()
            encode(shm, peer.BACKEND_W16A16_V4)
            stream.synchronize.assert_called_once()
            self.assertTrue(torch.equal(shm.output_t, self.encode(self.camera.pixels())[-2:]))

    def test_real_2plus1_shared_address_busy_and_reconnect(self):
        received = []

        def encode_one(shm, backend):
            received.append((backend, shm.input_np.copy()))
            shm.output_t.copy_(self.encode(self.camera.transform(shm.input_t[None])))

        split, runner = self.split, self.runner
        self.assertEqual(split.embeddings.dtype, torch.bfloat16)
        self.assertEqual(tuple(split.embeddings.shape), (6, 4096))
        address = split.embeddings.data_ptr()
        self.assertEqual(address, split.prefix.data_ptr())
        self.assertEqual(address + 4 * 4096 * 2, split.tail.data_ptr())
        self.assertFalse(split.fast_graph.keep_graph or split.local_graph.keep_graph)
        split.run(runner)  # Thinker hasn't started.
        self.assertTrue(torch.equal(split.embeddings, self.encode(self.camera.pixels())))
        server = self.start_peer(encode_one)
        for n in range(3):
            self.camera.host.add_(17)
            split.run(runner)
            self.assertEqual(received[-1][0], peer.BACKEND_W16A16_V4)
            np.testing.assert_array_equal(received[-1][1], self.camera.images[2])
            self.assertEqual(split.embeddings.data_ptr(), address)
            self.assertTrue(torch.equal(split.embeddings, self.encode(self.camera.pixels())))
            if n == 0:
                split.close()
                self.assertFalse(split.paths.resp_sock_path.exists())
        with server.thinker_busy():
            self.camera.host.add_(29)
            split.run(runner)
            self.assertTrue(torch.equal(split.embeddings, self.encode(self.camera.pixels())))
        self.assertEqual(len(received), 3)
        self.assertEqual(split.fast_graph.replay.call_count, 3)
        self.assertEqual(split.local_graph.replay.call_count, 2)
        diag = runner.diagnostics()
        self.assertEqual(diag["vision_peer_offloads"], 3)
        self.assertEqual(diag["vision_peer_fallbacks"], 2)
        self.assertEqual(diag["vision_peer_busy_skips"], 1)
        split.close()
        split.close()

    def test_unsupported_two_camera_backend_keeps_local_graph(self):
        local = (self.encode, peer.BACKEND_W16A16_V4)
        for fast in ((self.encode, peer.BACKEND_STOCK_BF16), ValueError("unsupported grid")):
            make = Mock(side_effect=[local, fast])
            split = actor._SplitVision(self.runner, self.camera, self.grid, 6, make)
            split.run(self.runner)
            self.assertIsNone(split.fast_graph)
            self.assertIsNone(split.client)
            self.assertTrue(torch.equal(split.embeddings, self.encode(self.camera.pixels())))
        self.assertEqual(self.runner.diagnostics()["vision_peer_fallbacks"], 2)

    def test_blocked_peer_timeout_no_stale_overwrite_or_second_wait(self):
        release = threading.Event()

        def blocked(shm, backend):
            release.wait(2)
            shm.output_t.fill_(123)

        server = self.start_peer(blocked)
        self.addCleanup(release.set)
        split, runner = self.split, self.runner
        split.deadline_ms = 3.0
        before = time.perf_counter()
        split.run(runner)
        self.assertLess(time.perf_counter() - before, 0.5)
        self.assertEqual(split.client.stats.fallback_timeout, 1)
        first = self.camera.images[2].copy()
        self.camera.host.add_(31)
        split.close()  # A new graph may attach while the previous request is in flight.
        with patch.object(peer.VisionPeerClient, "_wait_reply", side_effect=AssertionError("waited twice")):
            split.run(runner)
        np.testing.assert_array_equal(server.shm.input_np, first)
        self.assertEqual(split.fast_graph.replay.call_count, 1)
        self.assertEqual(split.local_graph.replay.call_count, 2)
        self.assertTrue(torch.equal(split.embeddings, self.encode(self.camera.pixels())))
        release.set()
        self.assertTrue(split.client._wait_reply(1, 1000))
        self.assertEqual(runner.diagnostics()["vision_peer_fallbacks"], 2)
        self.assertEqual(runner.diagnostics()["vision_peer_offloads"], 0)
        split.deadline_ms = 100
        for _ in range(2):
            split.run(runner)
            self.assertTrue(split.tail.eq(123).all())
        self.assertEqual(runner.diagnostics()["vision_peer_offloads"], 2)

    def test_failed_notification_does_not_poison_the_next_turn(self):
        def encode(shm, _backend):
            shm.output_t.fill_(29)

        server = self.start_peer(encode)
        split = self.split
        with patch.object(split.client, "_send_sock", Mock(sendto=Mock(side_effect=OSError))):
            split.run(self.runner)
        self.assertEqual(server.handled_offloads, 0)
        self.assertTrue(torch.equal(split.embeddings, self.encode(self.camera.pixels())))
        split.run(self.runner)
        self.assertEqual(server.handled_offloads, 1)
        self.assertTrue(split.tail.eq(29).all())

    def test_failed_encode_overwrites_every_row_before_action(self):
        def failed(shm, _backend):
            shm.output_t.fill_(999)
            raise ValueError("invalid peer")

        self.start_peer(failed)
        split, runner = self.split, self.runner
        split.embeddings.fill_(-100)
        expected = self.encode(self.camera.pixels())
        fixed = actor._FixedAction.__new__(actor._FixedAction)
        fixed.stream, fixed.handle, fixed.draft = Mock(), 1, torch.zeros(5, dtype=torch.long)
        fixed.block, fixed.verify_width = NS(key=(1017, 42)), 4
        fixed.host, fixed.count = fixed.draft, torch.tensor(0)
        fixed.split_vision = split
        fixed.camera = NS(tokens=range(917))

        def submit(*_):
            self.assertTrue(torch.equal(split.embeddings, expected))
            return 0

        fixed.lib = NS(run=submit, drop=lambda _: 0)
        fixed.run(runner, time.perf_counter())
        fixed.stream.synchronize.assert_called_once()
        split.fast_graph.replay.assert_called_once()
        split.local_graph.replay.assert_called_once()
        self.assertEqual(runner.diagnostics()["vision_peer_fallbacks"], 1)
        fixed.close()
        self.assertIsNone(split.client)


def _cpu_runner(**options):
    runner = _runner(**options)
    runner._torch, runner.device = torch, torch.device("cpu")
    runner.allowed = [torch.arange(n) for n in (4, 5, 7, 6, 4)]
    runner.tokens = torch.zeros(5, dtype=torch.long)
    runner._init_anti_stall()
    return runner


@unittest.skipIf(torch is None, "needs CPU PyTorch and NumPy")
class TestGuardInputs(unittest.TestCase):
    def test_single_transfer_stable_addresses_and_seeded_legacy_noise(self):
        runner = _cpu_runner(prevent_repeats=True, base_action_temperature=0.25)
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        buffers = (runner._guard_host, runner._guard_meta, runner._guard_prev, runner._guard_fired,
                   runner._guard_temp, *runner._guard_gumbel[1:])
        addresses = [b.data_ptr() for b in buffers]
        for turn in range(3):
            runner._repeat_slot = 4 - turn
            runner._prev_action = [turn, 1, 2, 3, 0]
            runner._next_temp = 0.25 + turn / 8
            runner._guard_fired.fill_(1)
            torch.random.default_generator.manual_seed(100 + turn)
            reference = [torch.empty(len(a)).exponential_().clamp_min_(1e-9).log_().neg_()
                         for a in runner.allowed[1:]]
            expected_state = torch.random.get_rng_state()
            torch.random.default_generator.manual_seed(100 + turn)
            with (patch.object(torch, "tensor", side_effect=AssertionError("per-turn allocation")),
                  patch.object(runner._guard_meta, "copy_", wraps=runner._guard_meta.copy_) as transfer):
                runner._prepare_anti_stall()
                transfer.assert_called_once_with(runner._guard_host, non_blocking=True)
            self.assertEqual(addresses, [b.data_ptr() for b in buffers])
            self.assertEqual(runner._guard_prev.tolist(), runner._prev_action)
            self.assertEqual(runner._guard_slot.item(), runner._repeat_slot)
            self.assertEqual(runner._guard_fired.item(), 0)
            self.assertEqual(runner._guard_temp.item(), runner._next_temp)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_state))
            for sample, expected in zip(runner._guard_gumbel[1:], reference, strict=True):
                self.assertTrue(torch.equal(sample, expected))
        runner._next_temp, runner._prev_action = 0.0, None
        runner._prepare_anti_stall()
        self.assertEqual(runner._guard_slot.item(), -1)
        self.assertEqual(runner._guard_temp.item(), 0.0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_state))
        greedy = _cpu_runner()
        greedy._prepare_anti_stall()
        self.assertFalse(hasattr(greedy, "_guard_host"))


# Exercise the real prefill/verify/restore/decode closures with a causal CPU model.
class _CpuAction:
    def __init__(self, runner):
        self.runner = runner
        self.targets = [1] * 5
        self.state = torch.zeros(1, dtype=torch.long)
        self.inputs = []
        cache = NS(conv=[], temporal=self.state)
        runner.mamba_pool_idx = 0
        runner.req_pool = NS(mamba2_layer_cache=lambda _: cache)
        runner.policy = NS(image_token_id=9, protocol=NS(think_token_id=7))
        runner.fsq_decoder = NS(_slot_offsets=[0] * 5, _base_len=0, _forward_gpu=lambda x: x.float(),
                                _host_out=torch.empty((1, 5)))
        runner.model_runner = NS(
            model=NS(model=self, visual=NS(), lm_head=None,
                     logits_processor=NS(_compute_lm_head=lambda x, _: x)),
            prefill_cuda_graph_runner=NS(model_context=nullcontext, _prefill_forward_context=lambda *a, **kw: nullcontext()),
        )
        block = self.block = actor._ActionBlock.__new__(actor._ActionBlock)
        block.key, block.runner, block.verify = (1017, 42), runner, True
        block.ids = torch.zeros(4, dtype=torch.long)
        block.live, block.saves = [self.state], [torch.empty(3, 1, dtype=torch.long)]
        block.accepted = torch.tensor(0)
        block.rows = [NS(positions=torch.tensor([i]), seq_lens=torch.zeros(1), seq_lens_cpu=torch.zeros(1))
                      for i in range(4)]
        block.linear = NS(forward_decode=lambda *args: self.decode(*args).unsqueeze(0))
        block.batch, block.backend = NS(positions=torch.arange(4), mrope_positions=None), NS()
        block.full, block.metadata = NS(), [None] * 4
        block.graph = _record_cpu(block._run)
        graph = self.graph = actor._FixedAction.__new__(actor._FixedAction)
        graph.block, graph.verify_width, graph.handle = block, 4, ct.c_void_p()
        graph.lib = NS(build_m4=lambda *_: 0, run=self.launch)
        graph.stream = Mock(cuda_stream=1)
        graph.indptr, graph.saved_ptr = torch.zeros(1), torch.ones(1)
        graph.draft, graph.host = torch.zeros_like(runner.tokens), torch.zeros_like(runner.tokens)
        graph.route_gpu, graph.route_host = torch.zeros(3), torch.zeros(3)
        graph.count, graph.guard_fired_host = torch.tensor(0), torch.zeros(1, dtype=torch.long)
        graph.prepared = NS(image_grid_thw=torch.tensor([[1, 2, 2]] * 3))
        graph.camera = NS(tokens=torch.tensor([9, 0, 9, 0, 9, 0]), shape=(2, 2, 3),
                          images=np.zeros((3, 2, 2, 3), dtype=np.uint8),
                          pixels=lambda n=3: torch.zeros(n, 4096, dtype=torch.bfloat16))
        graph.batch = NS(input_ids=None, mrope_positions=None, input_embeds=torch.empty(6, 4096))
        graph.capture(runner)
        graph.stream.synchronize.reset_mock()
        self.tail = runner._blocks[3] = NS(key=(1021, 46), ids=torch.tensor([-1, 8, 9]), graph=Mock())

    def modules(self):
        return ()

    def embed_tokens(self, ids):
        return torch.zeros(len(ids), 4096, dtype=torch.bfloat16)

    def logits(self, slot, state):
        if self.targets is None:
            return torch.tensor([((state * (i + 1) + 3 * i + slot) % 7) / 10 for i in range(8)])
        scores = torch.full((8,), -20.0)
        scores[self.targets[slot]] = 20.0
        return scores

    def __call__(self, input_ids, positions, forward_batch, input_embeds=None):
        if input_embeds is not None:
            self.inputs.append(input_embeds[:, 0].tolist())
            self.state.zero_()
            return self.logits(0, self.seed).repeat(6, 1)
        if forward_batch is self.block.batch:
            self.last_draft = input_ids.tolist()
            return self.block._attention(layer=NS(layer_id=0), mixed_qkv=input_ids, a=input_ids, b=input_ids)[0]
        return self.decode(None, forward_batch, input_ids)

    def decode(self, layer, row, token, *args):
        self.state.mul_(10).add_(token)
        return self.logits(int(row.positions[0]) + 1, self.state.item()).unsqueeze(0)

    # CPU equivalent of the two conditional nodes in build_m4.
    def launch(self, *_):
        graphs = self.graph.graphs
        graphs[0].replay()
        self.block.accepted.zero_()
        if self.runner.tokens[0] == self.graph.draft[0]:
            graphs[1].replay()
        accepted = self.block.accepted.item()
        if 0 < accepted < 4:
            graphs[1 + accepted].replay()
        for i in range(accepted, 4):
            graphs[5 + i].replay()
        graphs[9].replay()
        return 0

    def turn(self, seed=0):
        self.seed = seed
        torch.random.default_generator.manual_seed(seed)
        result = self.graph.run(self.runner, time.perf_counter())
        assert self.runner.suffix.pending == (1021, 46, 3)
        before = self.runner.physical_tokens
        self.tail.graph.reset_mock()
        self.runner.flush_suffix()
        self.runner.flush_suffix()
        self.tail.graph.replay.assert_called_once_with()
        assert self.tail.ids.tolist() == [result.token_ids[-1], 8, 9]
        assert self.runner.physical_tokens == before + 3
        return result


@unittest.skipIf(torch is None, "needs CPU PyTorch and NumPy")
class TestRootedVerification(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        self.enterContext(patch.dict(os.environ, {"ORA_W8A16_PREFILL_SM120": "0"}))
        self.enterContext(patch.dict(sys.modules, {
            "flashinfer": NS(),
            "sglang.srt.model_executor.forward_context": NS(ForwardContext=NS, forward_context=lambda *a, **kw: nullcontext()),
        }))
        self.enterContext(patch.multiple(actor, _record=_record_cpu, _PackedPrefill=Mock(),
                                         _vision_forward=lambda *a, **kw: (lambda x: x, peer.BACKEND_STOCK_BF16),
                                         _LIVE_ROWS=6, _PREFILL_BUCKET=6))

    def test_changed_root_all_rollback_boundaries_and_suffix(self):
        for count in range(1, 5):
            with self.subTest(count=count):
                sim = _CpuAction(_cpu_runner(target_rooted_verify=True))
                self.assertEqual(sim.turn().verified_steps, 0)
                sim.targets = [2] + [1] * (count - 1) + [3] * (4 - count) + [0]
                result = sim.turn()
                self.assertEqual(sim.last_draft, [2, 1, 1, 1])
                self.assertEqual(result.token_ids, sim.targets)
                self.assertEqual(result.verified_steps, count)
                self.assertEqual(result.decode_graph_steps, 4 - count)
                self.assertEqual(sim.state.item(), int("".join(map(str, sim.targets[:4]))))
                self.assertEqual(sim.graph.stream.synchronize.call_count, 2)
                self.assertEqual(sim.runner.diagnostics()["rooted_verify_hits"], 1)
                self.assertEqual(sim.turn().verified_steps, 4)
                self.assertEqual(sim.runner.diagnostics()["rooted_verify_hits"], 1)
                sim.runner.verifier.reset()
                self.assertEqual(sim.turn().verified_steps, 0)
                expected = [2, 0, 0, 0, 1]
                expected[count] += 1
                self.assertEqual(sim.runner.diagnostics()["verify_accept_hist"], expected)

    def test_opt_out_still_rejects_different_root(self):
        sim = _CpuAction(_cpu_runner())
        self.assertIsNone(sim.graph.split_vision)
        sim.turn()
        sim.targets[0] = 2
        self.assertEqual(sim.turn().verified_steps, 0)
        sim.block.graph.replay.assert_not_called()
        self.assertEqual(sim.turn().verified_steps, 4)
        self.assertEqual(sim.runner.diagnostics()["rooted_verify_hits"], 0)

    def test_generic_verification_uses_the_same_corrected_prefix(self):
        sim = _CpuAction(_cpu_runner(target_rooted_verify=True))
        sim.turn()
        sim.targets = [2, 1, 3, 0, 1]
        sim.state.zero_()
        runner = sim.runner
        runner._block = lambda *_: sim.block
        runner._decode_one = lambda token, index, position: NS(
            can_run_graph=True, logits_output=NS(next_token_logits=sim.decode(None, sim.block.rows[index], token))
        )
        hits, verified = runner._decode_action(sim.logits(0, 0), 0, 0)
        self.assertEqual((hits, verified), (2, 2))
        self.assertEqual(sim.last_draft, [2, 1, 1, 1])
        self.assertEqual(runner.tokens.tolist(), sim.targets)
        self.assertEqual(sim.state.item(), 2130)
        self.assertEqual(runner.suffix.pending, (4, 4, 3))

    def test_repeat_guard_and_seeded_equivalence_to_serial_decode(self):
        options = dict(prevent_repeats=True, adaptive_action_temperature=True, base_action_temperature=0.35)
        rooted = _CpuAction(_cpu_runner(target_rooted_verify=True, **options))
        serial = _CpuAction(_cpu_runner(**options))
        hits = set()
        for seed in range(64):
            serial.runner.verifier.reset()  # Force four serial decodes while preserving guard history.
            if seed == 6:
                rooted.targets = serial.targets = None
            result, reference = rooted.turn(seed), serial.turn(seed)
            with self.subTest(seed=seed):
                self.assertEqual(result.token_ids, reference.token_ids)
                self.assertEqual(rooted.state.item(), serial.state.item())
                self.assertEqual(rooted.runner._repeat_slot, serial.runner._repeat_slot)
                self.assertEqual(rooted.runner._next_temp, serial.runner._next_temp)
                self.assertEqual(rooted.runner.diagnostics()["anti_stall_guard_fires"],
                                 serial.runner.diagnostics()["anti_stall_guard_fires"])
                for a, b in zip(rooted.runner._guard_gumbel[1:], serial.runner._guard_gumbel[1:], strict=True):
                    self.assertTrue(torch.equal(a, b))
                hits.add(result.verified_steps)
        self.assertTrue({0, 1, 4} <= hits)
        self.assertGreater(rooted.runner.diagnostics()["rooted_verify_hits"], 0)
        self.assertGreater(rooted.runner.diagnostics()["anti_stall_guard_fires"], 0)

    def test_guard_inside_verify_window_cannot_be_reenabled_by_rooting(self):
        for slot in range(4):
            sim = _CpuAction(_cpu_runner(target_rooted_verify=True, prevent_repeats=True))
            sim.turn()
            sim.runner._repeat_slot = slot
            result = sim.turn()
            self.assertEqual(result.verified_steps, 0)
            self.assertNotEqual(result.token_ids[slot], 1)
            self.assertEqual(sim.runner.diagnostics()["anti_stall_guard_fires"], 1)
            self.assertEqual(sim.runner.diagnostics()["rooted_verify_hits"], 0)

    def test_action_graph_reads_the_shared_embedding_buffer(self):
        with patch.object(actor, "VisionPeerClient", side_effect=AssertionError("connection during capture")):
            sim = _CpuAction(_cpu_runner(vision_peer_socket="test.sock"))
        split = sim.graph.split_vision
        ptr = split.embeddings.data_ptr()
        sim.graph.camera.pixels = Mock(side_effect=AssertionError("vision ran in action graph"))
        for value in (3, 9):
            split.run = lambda _, v=value: split.embeddings.fill_(v)
            sim.turn()
            self.assertEqual(sim.inputs[-1], [value, 0, value, 0, value, 0])
            self.assertEqual(split.embeddings.data_ptr(), ptr)


if __name__ == "__main__":
    unittest.main()
