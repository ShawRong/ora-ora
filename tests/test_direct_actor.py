# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for DirectActor, LazySuffix, TemporalRepeat, Wave-3 wiring, anti-stall, rooted verify, and prefix-invariant graphs."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack, nullcontext
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, patch

from ora_ora.kernels import attn_sm120 as attn
from ora_ora.serving import direct_actor_runtime as actor
from ora_ora.serving import direct_actor_server as server
from ora_ora.serving.vision_peer import BACKEND_STOCK_BF16

try:
    import numpy
    import torch
except ImportError:
    torch = None

REPO_ROOT = Path(__file__).resolve().parents[1]
PAIR = REPO_ROOT / "configs" / "pair_2gpu_nvfp4.yaml"
TIMINGS = ("camera_fill_us", "prep_us", "graph_submit_us", "sync_us", "post_us")


class _Tokens(list):
    def clone(self):
        return _Tokens(self)

    def copy_(self, values):
        self[:] = values

    def __getitem__(self, index):
        value = super().__getitem__(index)
        return _Tokens(value) if isinstance(index, slice) else value

    def equal(self, other):
        return self == other


def _runner(**options):
    with patch.object(actor.DirectActorRunner, "_start"), patch.object(actor.DirectActorRunner, "reset_episode"):
        runner = actor.DirectActorRunner(actor.DirectActorConfig("policy", **options))
    runner.turn = 1
    runner.resident_tokens, runner.next_position, runner.physical_tokens = 100, 20, 100
    runner.fsq_decoder = Mock()
    return runner


def _record_cpu(fn, *, keep_graph=True):
    return NS(replay=Mock(wraps=fn), raw_cuda_graph=lambda: id(fn), keep_graph=keep_graph)


class TestDirectActorConfigAndDefaults(unittest.TestCase):
    def test_import_without_site_packages(self) -> None:
        code = """
import os, sys
before = dict(os.environ)
import ora_ora.serving.direct_actor_runtime
assert not {'torch', 'sglang', 'torchvision', 'numpy', 'cuda'}.intersection(sys.modules)
assert before == dict(os.environ)
"""
        subprocess.run([sys.executable, "-B", "-S", "-c", code], cwd=REPO_ROOT, check=True)

    def test_strict_w8a16_and_v05_defaults(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = actor.DirectActorConfig("policy")
            self.assertTrue(cfg.strict_bf16_vit)
            self.assertTrue(cfg.vit_w16a16)
            self.assertEqual(cfg.verify_width, 4)
            self.assertTrue(cfg.post_response_suffix)
            self.assertFalse(cfg.prevent_repeats)
            self.assertFalse(cfg.adaptive_action_temperature)
            self.assertEqual(cfg.base_action_temperature, 0.0)
            self.assertIsNone(cfg.vision_peer_socket)
            self.assertEqual(cfg.vision_peer_deadline_ms, 12.0)
            self.assertFalse(cfg.target_rooted_verify)
            self.assertFalse(cfg.prefix_invariant_graph)
            self.assertEqual(cfg.action_top_k, 0)

            env = cfg.environment()
            self.assertEqual(env["ORA_VIT_W16A16"], "1")
            self.assertEqual(env["OMNI_GDN_PREFILL_GRAPH_MAX_SEQS"], "1")
            self.assertEqual(env["SGLANG_DISABLE_SILU_FP4_QUANT_FUSION"], "1")
            self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
            self.assertTrue(
                {"ORA_VISION_PEER_SOCKET", "ORA_VISION_PEER_DEADLINE_MS",
                 "ORA_TARGET_ROOTED_VERIFY", "ORA_PREFIX_INVARIANT_GRAPH",
                 "ORA_ACTION_TOP_K"}.isdisjoint(env)
            )
            self.assertFalse(_runner()._host_timing)

        eager = actor.DirectActorConfig("policy", lazy_suffix=False, temporal_repeat=False)
        self.assertEqual(eager.environment()["OMNI_GDN_PREFILL_GRAPH"], "0")
        self.assertEqual(eager.profile, "ordinary")

    def test_invalid_settings(self) -> None:
        for kwargs in (
            dict(profile="unknown"),
            dict(mem_fraction=1),
            dict(ring_slots=1),
            dict(ring_slots=17),
            dict(max_context_tokens=7),
            dict(verify_width=3),
            dict(base_action_temperature=-0.1),
            dict(base_action_temperature=2.5),
            dict(vision_peer_deadline_ms=0),
            dict(vision_peer_deadline_ms=-1),
            dict(vision_peer_deadline_ms=float("nan")),
            dict(vision_peer_deadline_ms=float("inf")),
            dict(target_rooted_verify="0"),
            dict(prefix_invariant_graph=1),
            dict(action_top_k=-1),
            dict(action_top_k=True),
            dict(action_top_k=1.5),
            dict(action_top_k="25"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                actor.DirectActorConfig("policy", **kwargs)

    def test_media_offsets_and_literal_reasoning(self) -> None:
        self.assertEqual(actor._image_spans([9, 9, 5, 9, 7, 9, 9], 9, 50), [(50, 51), (53, 53), (55, 56)])
        self.assertEqual(actor._image_spans([], 9, 50), [])
        plan = "<think> hold </think><|im_end|><|robot_task_done|>"
        self.assertEqual(actor._literal_plan(plan), "hold")
        self.assertEqual(actor._literal_plan("a" * 2000 + " " + "b" * 500), "a" * 2000)

    def test_strict_bf16_vit_guard_and_decode_installer_flag(self) -> None:
        clean_vis = NS(_ora_hybrid_fp8=False, blocks=[NS(), NS()])
        self.assertTrue(actor.verify_strict_bf16_vit(clean_vis))
        with self.assertRaisesRegex(RuntimeError, "Hybrid FP8"):
            actor.verify_strict_bf16_vit(NS(_ora_hybrid_fp8=True, blocks=[]))
        with self.assertRaisesRegex(RuntimeError, "block 0"):
            actor.verify_strict_bf16_vit(NS(_ora_hybrid_fp8=False, blocks=[NS(_ora_hybrid_fp8=True)]))

        with patch.dict(os.environ, {"ORA_OPT_KERNELS": "0"}), ExitStack() as stack:
            self.assertEqual(actor._install_sm120_decode_kernels(stack), {"w4a4_decode": False, "w8a16_decode": False})
        with patch.dict(os.environ, {"ORA_ATTN_SM120": "0"}):
            self.assertFalse(actor._install_sm120_attn_kernels(Mock(), Mock()))
        with patch.dict(os.environ, {"ORA_OPT_KERNELS": "0"}):
            self.assertFalse(actor._install_sm120_attn_kernels(Mock(), Mock()))


class TestLazySuffixAndTemporalRepeat(unittest.TestCase):
    def test_flush_once_before_reuse(self) -> None:
        cache = actor.LazySuffixCache()
        replay = Mock()
        for last, width in ((False, 2), (True, 3)):
            cache.defer(15, 29, include_last=last)
            with self.assertRaises(RuntimeError):
                cache.defer(16, 30, include_last=False)
            self.assertEqual(cache.flush(replay), width)
            self.assertEqual(cache.flush(replay), 0)
            replay.assert_called_once_with(15, 29, width)
            replay.reset_mock()

    def test_failed_enqueue_remains_pending(self) -> None:
        cache = actor.LazySuffixCache()
        cache.defer(4, 3, include_last=False)
        with self.assertRaises(RuntimeError):
            cache.flush(Mock(side_effect=RuntimeError))
        self.assertEqual(cache.pending, (4, 3, 2))

    def test_reject_before_graph_and_rollback_at_every_boundary(self) -> None:
        draft = actor.TemporalRepeatVerifier()
        tokens = _Tokens(range(5))
        factory = Mock()
        self.assertEqual(draft.verify(tokens, factory), 0)
        draft.remember(tokens)
        tokens[0] = 9
        self.assertEqual(draft.verify(tokens, factory), 0)
        factory.assert_not_called()
        self.assertEqual(draft.previous, list(range(5)))

        for accepted in range(1, 6):
            with self.subTest(accepted=accepted):
                verifier = actor.TemporalRepeatVerifier()
                verifier.remember(_Tokens(range(5)))
                block = NS(
                    ids=_Tokens(), graph=Mock(), accepted=NS(item=lambda: accepted),
                    live=[_Tokens([5]), _Tokens([50])],
                    saves=[[[i * scale] for i in range(1, 5)] for scale in (1, 10)],
                )
                self.assertEqual(verifier.verify(_Tokens([0, 9, 9, 9, 9]), lambda: block), accepted)
                block.graph.replay.assert_called_once_with()
                self.assertEqual(block.ids, list(range(5)))
                self.assertEqual(block.live, [[accepted], [10 * accepted]])


class TestActionGraphAndRunner(unittest.TestCase):
    def setUp(self) -> None:
        runner = self.runner = actor.DirectActorRunner.__new__(actor.DirectActorRunner)
        runner.config = actor.DirectActorConfig("policy")
        runner._torch = NS(inference_mode=nullcontext)
        runner._closed = False
        runner._resources = ExitStack()
        runner._blocks = {}
        runner.suffix = actor.LazySuffixCache()
        runner.verifier = actor.TemporalRepeatVerifier()
        runner.fsq_decoder = Mock()
        runner.physical_tokens = 100
        runner.turn = 1
        runner.tokens = _Tokens(range(5))
        runner.mamba_pool = Mock()
        runner.mamba_pool_idx = 1
        runner.gdn_ring = Mock()
        self.addCleanup(runner.close)

        graph = self.graph = actor._FixedAction.__new__(actor._FixedAction)
        graph.verify_width = 4
        graph.lib = Mock()
        graph.lib.run.return_value = graph.lib.drop.return_value = 0
        graph.handle = 1
        graph.block = NS(key=(1017, 42))
        graph.stream = Mock()
        graph.host = Mock()
        graph.draft = Mock()
        graph.count = Mock()
        graph.camera = NS(tokens=range(917))

    def test_m4_switch_outcomes_always_defer_width3_suffix(self) -> None:
        for count in range(5):
            with self.subTest(count=count):
                self.graph.count.item.return_value = count
                res = self.graph.run(self.runner, 0)
                self.assertEqual(res.verified_steps, count)
                self.assertEqual(res.decode_graph_steps, 4 - count)
                self.assertEqual(self.runner.suffix.pending, (1017 + 4, 42 + 4, 3))
                self.runner._replay_suffix = Mock()
                self.runner.flush_suffix()
                self.assertIsNone(self.runner.suffix.pending)
        self.graph.count.item.return_value = 5
        with self.assertRaisesRegex(RuntimeError, "Invalid conditional action prefix"):
            self.graph.run(self.runner, 0)

    def test_m5_switch_outcomes_have_one_host_wait_and_seven_rows(self) -> None:
        del self.graph.verify_width
        self.runner.physical_tokens = 100
        for count in range(6):
            with self.subTest(count=count):
                self.graph.count.item.return_value = count
                result = self.graph.run(self.runner, 0)
                self.assertEqual(result.verified_steps, count)
                rows = 5 if count == 5 else 4
                self.assertEqual(result.decode_graph_steps, rows - count)
                self.assertEqual(self.runner.suffix.pending, (1017 + rows, 42 + rows, 7 - rows))
                self.runner._replay_suffix = Mock()
                self.runner.flush_suffix()
                self.assertEqual(self.runner.physical_tokens, 100 + 924 * (1 + count))
                self.assertEqual(self.graph.stream.synchronize.call_count, count + 1)
                self.assertIs(self.runner.verifier.previous, self.graph.draft)
        self.graph.draft.fill_.assert_called_once_with(-1)

    def test_launch_failure_and_prime_failure_cleanup(self) -> None:
        self.graph.lib.run.return_value = 1
        with self.assertRaises(RuntimeError):
            self.graph.run(self.runner, 0)
        self.assertEqual(self.runner.turn, 1)
        self.assertIsNone(self.runner.suffix.pending)
        self.assertIsNone(self.runner.verifier.previous)
        self.graph.close()
        self.graph.close()
        self.graph.lib.drop.assert_called_once_with(1)

        runner = self.runner
        backend = Mock()
        replay = backend.replay
        runner.model_runner = Mock()
        runner.model_runner.prefill_cuda_graph_runner.backend = backend
        runner._extend = Mock(side_effect=ValueError("layout"))
        live = [Mock(), Mock()]
        runner.tokens = Mock()
        runner._live_state = Mock(return_value=live)
        with self.assertRaisesRegex(ValueError, "layout"):
            runner._prime_fixed(Mock(), Mock())
        self.assertIs(backend.replay, replay)
        for tensor in [*live, runner.tokens]:
            tensor.copy_.assert_called_once_with(tensor.clone.return_value)

    def test_camera_rejects_changed_layout_and_variable_state(self) -> None:
        camera = actor._Camera.__new__(actor._Camera)
        camera.shape = (16, 16, 3)
        camera.encoder = Mock()
        camera.state = [0, 0]
        camera.images = [None] * 3
        image = NS(shape=camera.shape, dtype="uint8")
        obs = NS(images=[image] * 2)
        self.assertFalse(camera.fill(obs))
        obs.images.append(image)
        tokenizer = camera.encoder._adapter.processor.tokenizer
        tokenizer.encode.return_value = [1]
        self.assertFalse(camera.fill(obs))
        self.assertEqual(camera.images, [None] * 3)
        tokenizer.encode.return_value = [4, 5]
        self.assertTrue(camera.fill(obs))
        self.assertEqual(camera.state, [4, 5])
        image.dtype = "float32"
        self.assertFalse(camera.fill(obs))

    def test_replay_requires_same_prefix_stream_layout_and_no_debug(self) -> None:
        runner = self.runner
        runner._can_capture = True
        runner.resident_tokens, runner.next_position = 100, 20
        runner._torch.cuda = Mock()
        runner._torch.cuda.current_stream.return_value = 4
        runner._observation = Mock(return_value=NS(proprioception_enabled=True))
        runner._prepare = Mock(side_effect=ValueError("regular preparation"))
        for prefix, stream, layout, kwargs in (
            ((101, 20), 4, True, {}),
            ((100, 21), 4, True, {}),
            ((100, 20), 3, True, {}),
            ((100, 20), 4, False, {}),
            ((100, 20), 4, True, {"prompt": "new"}),
            ((100, 20), 4, True, {"route_stats": {}}),
        ):
            with self.subTest(prefix=prefix, stream=stream, layout=layout, kwargs=kwargs):
                graph = runner._fixed = Mock(prefix=prefix, stream=stream)
                graph.camera.fill.return_value = layout
                with self.assertRaisesRegex(ValueError, "regular preparation"):
                    runner.step_action_jpegs([], None, **kwargs)
                graph.run.assert_not_called()
                graph.close.assert_called_once()
                self.assertIsNone(runner._fixed)
        graph = runner._fixed = Mock(prefix=(100, 20), stream=4)
        self.assertIs(runner.step_action_jpegs([], None), graph.run.return_value)
        graph.close.assert_not_called()

    def test_export_reset_decode_and_close(self) -> None:
        runner = self.runner
        for last, width in ((True, 3), (False, 2)):
            runner.physical_tokens = 100 - width
            runner.suffix.defer(10, 20, include_last=last)
            block = Mock(ids=MagicMock())
            first = Mock()
            block.ids.__getitem__.return_value = first
            runner._block = Mock(return_value=block)

            def pack(*args, **kwargs):
                block.graph.replay.assert_called_once_with()
                self.assertIsNone(runner.suffix.pending)
                self.assertEqual(runner.physical_tokens, 100)
                self.assertTrue(kwargs["nonblocking"] and kwargs["pipelined"])
                self.assertEqual((kwargs["sid"], kwargs["seq"]), ("client", 7))
                return {"ok": True}

            runner.gdn_ring.export_slot.side_effect = pack
            self.assertTrue(runner.export_gdn_pinned_shm("episode", "client", 7)["ok"])
            runner.flush_suffix()
            runner._block.assert_called_once_with(10, 20, width)
            if last:
                first.copy_.assert_called_once_with([4])
            else:
                first.copy_.assert_not_called()

        runner.suffix.defer(10, 20, include_last=True)
        runner.verifier.remember(runner.tokens)
        runner._replay_suffix = Mock()
        runner._live_state = Mock(return_value=[Mock(), Mock()])
        runner.mamba_pool.mamba_cache.intermediate_conv_window = None
        runner.reset_episode()
        runner.flush_suffix()
        runner._replay_suffix.assert_not_called()
        for tensor in runner._live_state():
            tensor.zero_.assert_called_once_with()
        self.assertIsNone(runner.verifier.previous)
        self.assertEqual(runner.physical_tokens, 0)

        runner.suffix.defer(6, 6, include_last=False)
        runner._prepare = lambda *a: (_ for _ in ()).throw(ValueError("invalid image"))
        with self.assertRaisesRegex(ValueError, "invalid image"):
            runner.step_action_jpegs([], None)
        self.assertEqual(runner.physical_tokens, 2)

        with patch.object(actor, "_pick", return_value=[0]):
            runner.allowed = [[i] for i in range(5)]
            runner.verifier.remember(runner.tokens)
            for count in range(6):
                with self.subTest(accepted=count):
                    runner.verifier.verify = Mock(return_value=count)
                    runner._decode_one = Mock(return_value=MagicMock(can_run_graph=True))
                    runner.physical_tokens = 0
                    consumed = 5 if count == 5 else 4
                    self.assertEqual(runner._decode_action(None, 20, 10), (consumed - count, count))
                    self.assertEqual(runner.suffix.pending, (20 + consumed, 10 + consumed, 7 - consumed))
                    runner.flush_suffix()
                    self.assertEqual(runner.physical_tokens, 7)

        release = Mock()
        runner._resources.callback(release)
        runner.close()
        runner.close()
        release.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            runner.step_action_jpegs([], None)
        def fail_start(r):
            r._resources.callback(release)
            raise RuntimeError("init")

        with patch.object(actor.DirectActorRunner, "_start", fail_start):
            with self.assertRaisesRegex(RuntimeError, "init"):
                actor.DirectActorRunner(runner.config)
        self.assertEqual(release.call_count, 2)

    def test_wave3_and_w8a16_fusions_and_shared_row_tiles(self) -> None:
        layer = Mock()
        norm = layer.post_attention_layernorm
        in_norm = layer.input_layernorm
        orig_in_norm = in_norm.forward
        gate, down = layer.mlp.gate_up_proj, layer.mlp.down_proj
        gate_out = NS(ndim=2, shape=(4, 24576))
        gate.return_value = (gate_out, None)
        down.return_value = ("mlp_out", None)

        w3_mod = Mock()
        w3_mod.fused_add_rmsnorm_quant_sm120.return_value = ("q_out", "s_out")
        w3_mod.fused_silu_mul_nvfp4_quant_sm120.return_value = ("fp4_act", "fp4_sf")

        runner = NS(_in_fixed_prefill=True, _fixed_prefill_linear_mode="w8a16")
        counters = {"wave3_epilogue_hits": 0, "wave3_norm_quant_hits": 0, "wave3_silu_fp4_hits": 0}
        prefill_scratch = (None, NS(shape=(928, 4096)), NS(shape=(928,)))

        actor._fuse_layer(
            layer, runner=runner, counters=counters,
            w3_mod=w3_mod, use_cached_load=True, prefill_scratch=prefill_scratch,
        )

        x_small, res_small = NS(ndim=2, shape=(4, 4096)), NS(ndim=2, shape=(4, 4096))
        out_q, out_res = norm.forward(x_small, res_small)
        self.assertEqual(out_q, ("q_out", "s_out"))
        self.assertIs(out_res, res_small)
        self.assertEqual(layer.mlp.forward(("q_out", "s_out")), "mlp_out")
        w3_mod.fused_silu_mul_nvfp4_quant_sm120.assert_called_once_with(
            gate_out, down.input_scale_inv, pre_quant_scale=down.pre_quant_scale, use_cached_load=True,
        )

        x_pref, res_pref = NS(ndim=2, shape=(actor._PREFILL_BUCKET, 4096)), NS(ndim=2, shape=(actor._PREFILL_BUCKET, 4096))
        pq_w8a16, _ = in_norm.forward(x_pref, res_pref)
        self.assertIsInstance(pq_w8a16, actor._PreQuantTuple)
        self.assertEqual(tuple(pq_w8a16), ("q_out", "s_out"))

        runner._in_fixed_prefill = False
        self.assertIs(in_norm.forward(x_pref, res_pref), orig_in_norm.return_value)
        self.assertEqual((counters["wave3_epilogue_hits"], counters["wave3_norm_quant_hits"], counters["wave3_silu_fp4_hits"]), (3, 2, 1))

        w8a16_counters = {"w8a16_prefill_hits": 0}
        w8a16 = actor._W8A16Prefill.__new__(actor._W8A16Prefill)
        w8a16.mod = Mock()
        w8a16.counters = w8a16_counters
        x_f16 = NS(shape=(actor._PREFILL_BUCKET, 4096))
        scale_a = NS(shape=(actor._PREFILL_BUCKET,))
        for n in (10240, 64):
            w_layer = Mock()
            w_layer.weight.shape = (n, 4096)
            self.assertIs(w8a16.apply(w_layer, actor._PreQuantTuple((x_f16, scale_a))), w8a16.mod.w8a16_prefill_gemm_prepped_sm120.return_value)
        self.assertEqual(w8a16_counters["w8a16_prefill_hits"], 2)

        for n, bn, bk, warps in ((4096, 8, 2048, 8), (12288, 16, 1024, 4), (10240, 16, 1024, 4)):
            method = actor._RowProjection(Mock(), True)
            x, w = MagicMock(ndim=2, shape=(3, 4096)), MagicMock(shape=(n, 4096))
            x.__len__.return_value = 3
            w.__len__.return_value = n
            r_layer = Mock(weight=w)
            r_layer.row_scale.numel.return_value = n
            with patch.dict(sys.modules, torch=Mock()), patch.object(actor, "_shared_rows") as kernel:
                self.assertIs(method.apply(r_layer, x), x.new_empty.return_value)
                kernel.return_value.__getitem__.assert_called_once_with((n // bn,))
                kernel.return_value.__getitem__.return_value.assert_called_once_with(
                    x, w, r_layer.row_scale, x.new_empty.return_value, n, 3, bn, bk, num_warps=warps
                )

    def test_post_response_suffix_and_direct_backend(self) -> None:
        events: list[str] = []
        runner = self.runner
        runner.config = actor.DirectActorConfig("policy", post_response_suffix=True)
        runner.step_action_jpegs = lambda *a, **kw: (events.append("step"), runner.suffix.defer(1021, 46, include_last=True), actor.DirectStepResult([1, 2, 3, 4, 5], [], 50.0, True, 0, 4))[-1]
        runner._replay_suffix = lambda base, pos, width: events.append(f"replay:{width}")
        runner.step_and_publish([], None, publish=lambda _r: events.append("publish"))
        runner.flush_suffix()
        self.assertEqual(events, ["step", "publish", "replay:3"])
        self.assertEqual(runner.diagnostics()["post_response_suffix_flushes"], 1)

        events.clear()
        runner.turn = 1
        runner.resident_tokens = 0
        backend = server.DirectBackend(runner)
        backend.context = NS(session_id="s0", debug_fields=False)
        backend.prompt = "pick up"
        obs = NS(action_temperature=0, temperature=0)
        fake_backend_mod = NS(
            BackendActionResult=lambda **kw: events.append("yield_action") or ("action", kw),
            BackendDebugEvent=lambda **kw: ("debug", kw),
            BackendRouteEvent=lambda **kw: ("route", kw),
            Route=NS(ACTION="action"),
        )
        with patch.dict(sys.modules, {"ora.inference.streaming.backend": fake_backend_mod}):
            asyncio.run(self._collect(backend, obs))
        self.assertEqual(events, ["step", "yield_action", "replay:3"])
        self.assertIsNone(runner.suffix.pending)

    @staticmethod
    async def _collect(backend, obs):
        return [ev async for ev in backend.infer(obs)]


class TestDirectActorServerAndDebug(unittest.TestCase):
    def test_server_defaults_env_override_and_yaml(self) -> None:
        args = ["--profile", "oh-my-gah", "--checkpoint", "policy"]
        self.assertEqual(server.parse_args(args).action_top_k, 0)
        env = {
            "ORA_VISION_PEER_SOCKET": "vp.sock",
            "ORA_VISION_PEER_DEADLINE_MS": "2.75",
            "ORA_TARGET_ROOTED_VERIFY": "1",
            "ORA_PREFIX_INVARIANT_GRAPH": "1",
            "ORA_ACTION_TOP_K": "25",
            "ORA_HOST_TIMING_BREAKDOWN": "1",
        }
        with patch.dict(os.environ, env, clear=True), patch.object(server, "serve_actor"):
            for extra, expected in (([], 25), (["--action-top-k", "0"], 0), (["--action-top-k", "3"], 3)):
                with patch.object(sys, "argv", ["server", *args, *extra]), patch.object(actor, "DirectActorRunner") as runner:
                    server.main(runner, actor.DirectActorConfig)
                    opts = runner.call_args.args[0]
                    self.assertEqual(opts.vision_peer_socket, "vp.sock")
                    self.assertEqual(opts.vision_peer_deadline_ms, 2.75)
                    self.assertTrue(opts.target_rooted_verify)
                    self.assertTrue(opts.prefix_invariant_graph)
                    self.assertTrue(opts.prevent_repeats)
                    self.assertTrue(opts.adaptive_action_temperature)
                    self.assertAlmostEqual(opts.base_action_temperature, 0.05)
                    self.assertEqual(opts.action_top_k, expected)
                    self.assertEqual(opts.environment().get("ORA_ACTION_TOP_K", "0"), str(expected))

    def test_stage_times_and_persistent_graph_debug_fields(self) -> None:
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
                diag = runner.diagnostics()
                if enabled:
                    for key, value in zip(TIMINGS, (2, 4, 3, 6, 1), strict=True):
                        self.assertAlmostEqual(diag[key], value)
                    self.assertAlmostEqual(sum(diag[k] for k in TIMINGS), 1000 * result.total_ms)
                else:
                    self.assertTrue(set(TIMINGS).isdisjoint(diag))
                self.assertEqual(diag["verify_accept_hist"], [1, 0, 0, 0, 0])

        # DirectBackend debug_fields + wire serialization + episode transfer + camera budget
        fake = NS(_can_capture=True, resident_tokens=0, physical_tokens=0)
        can_use = actor.DirectActorRunner._can_use_fixed_graph
        self.assertFalse(can_use(fake, prompt=None, route_stats=None))
        fake.physical_tokens = 922
        self.assertTrue(can_use(fake, prompt=None, route_stats=None))
        self.assertFalse(can_use(fake, prompt=None, route_stats={}))
        self.assertFalse(can_use(fake, prompt="pick up", route_stats=None))

        mock_runner = Mock(turn=1, resident_tokens=0, config=actor.DirectActorConfig("policy", prevent_repeats=True, adaptive_action_temperature=True, base_action_temperature=0.05))
        mock_runner.step_action_jpegs.return_value = actor.DirectStepResult([1, 2, 3, 4, 5], [], 57.0, True, 0, 5)
        mock_runner.diagnostics.return_value = {
            "fixed_graph_replays": 79, "fixed_graph_captures": 1,
            "w4a4_decode_hits": 128, "w8a16_decode_hits": 176, "vit_bf16_verified": True,
        }
        backend = server.DirectBackend(mock_runner)
        self.assertEqual(backend.action_temperature_max, 1.0)
        self.assertEqual(server.DirectBackend(NS(config=actor.DirectActorConfig("policy"))).action_temperature_max, 0.0)
        backend.context = NS(session_id="s0", debug_fields=True)
        backend.prompt = "pick up"
        fake_backend_mod = NS(
            BackendActionResult=lambda **kw: ("action", kw),
            BackendDebugEvent=lambda **kw: ("debug", kw),
            BackendRouteEvent=lambda **kw: ("route", kw),
            Route=NS(ACTION="action"),
        )
        with patch.dict(sys.modules, {"ora.inference.streaming.backend": fake_backend_mod}):
            events = asyncio.run(TestActionGraphAndRunner._collect(backend, NS(action_temperature=0, temperature=0)))
        self.assertIsNone(mock_runner.step_action_jpegs.call_args.kwargs["route_stats"])
        self.assertEqual(next(kw for kind, kw in events if kind == "debug")["fields"]["server.fixed_graph_replays"], 79)

        self.assertEqual(server._serialize_debug_field([3632, 417, 143]), "3632,417,143")
        self.assertEqual(server._serialize_debug_field((1, 2, 3)), "1,2,3")
        self.assertEqual(server._serialize_debug_field({"b": 2, "a": 1}), '{"a": 1, "b": 2}')

        mock_runner.export_gdn_pinned_shm.return_value = {"ok": True}
        with patch.dict(sys.modules, serve=NS(canonical_groundings=str)):
            asyncio.run(backend.open_session(NS(session_id="active", prompt="pick up")))
        msg = dict(type="export_gdn", sid="transfer", seq=1, episode_id="episode")
        self.assertFalse(backend.export_direct_gdn(msg, "wrong")["ok"])
        self.assertTrue(backend.export_direct_gdn(msg, "active")["ok"])
        asyncio.run(backend.close())
        self.assertIsNone(backend.context)


def _cpu_runner(**options):
    runner = _runner(**options)
    runner._torch, runner.device = torch, torch.device("cpu")
    runner.allowed = [torch.arange(n) for n in (4, 5, 7, 6, 4)]
    runner.tokens = torch.zeros(5, dtype=torch.long)
    runner._init_anti_stall()
    return runner


@unittest.skipIf(torch is None, "needs CPU PyTorch and NumPy")
class TestAntiStallAndSampling(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = runner = _cpu_runner(action_top_k=25, base_action_temperature=0.05, prevent_repeats=True)
        self.allowed = runner.allowed[4] = torch.arange(2, 8194, 2)
        runner._init_anti_stall()
        self.noise = runner._guard_gumbel[4]
        self.logits = torch.full((8194,), 1e6)
        self.logits[self.allowed] = -torch.arange(4096).float() / 10

    def pick(self):
        return actor._pick_slot(self.logits, self.allowed, 4, self.runner).item()

    def guard(self, token):
        self.runner._guard_slot.fill_(4)
        self.runner._guard_prev.zero_()
        self.runner._guard_prev[4] = token

    def test_single_transfer_stable_addresses_and_seeded_noise(self) -> None:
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

    def test_top_k_sampling_guard_and_episode_counter(self) -> None:
        self.noise[25:] = 1e8
        self.noise[24] = 100
        self.assertEqual(self.pick(), self.allowed[24])

        self.noise.zero_()
        self.guard(self.allowed[0])
        self.noise[0], self.noise[25], self.noise[26] = 1000, 100, 1e9
        self.assertEqual(self.pick(), self.allowed[25])
        self.assertEqual(self.runner._guard_fired.item(), 1)

        self.noise.zero_()
        self.runner._guard_fired.zero_()
        self.guard(self.allowed[26])
        self.assertEqual(self.pick(), self.allowed[0])
        self.assertEqual(self.runner._guard_fired.item(), 0)

        runner = self.runner
        runner._live_state = list
        runner.mamba_pool = NS(mamba_cache=NS())
        for _ in range(2):
            runner._update_anti_stall([0] * 5, True)
        self.assertEqual(runner.diagnostics()["episode_guard_fires"], 2)
        runner.reset_episode()
        self.assertEqual(runner.diagnostics()["episode_guard_fires"], 0)
        self.assertEqual(runner.diagnostics()["anti_stall_guard_fires"], 2)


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
                          images=numpy.zeros((3, 2, 2, 3), dtype=numpy.uint8),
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
        result = self.graph.run(self.runner, 0.0)
        before = self.runner.physical_tokens
        self.tail.graph.reset_mock()
        self.runner.flush_suffix()
        self.runner.flush_suffix()
        self.tail.graph.replay.assert_called_once_with()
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
                                         _vision_forward=lambda *a, **kw: (lambda x: x, BACKEND_STOCK_BF16),
                                         _LIVE_ROWS=6, _PREFILL_BUCKET=6))

    def test_changed_root_rollback_and_seeded_equivalence_to_serial_decode(self) -> None:
        for count in range(1, 5):
            with self.subTest(count=count):
                sim = _CpuAction(_cpu_runner(target_rooted_verify=True))
                self.assertEqual(sim.turn().verified_steps, 0)
                sim.targets = [2] + [1] * (count - 1) + [3] * (4 - count) + [0]
                result = sim.turn()
                self.assertEqual(result.token_ids, sim.targets)
                self.assertEqual(result.verified_steps, count)
                self.assertEqual(sim.state.item(), int("".join(map(str, sim.targets[:4]))))
                self.assertEqual(sim.runner.diagnostics()["rooted_verify_hits"], 1)

        options = dict(prevent_repeats=True, adaptive_action_temperature=True, base_action_temperature=0.35)
        rooted = _CpuAction(_cpu_runner(target_rooted_verify=True, **options))
        serial = _CpuAction(_cpu_runner(**options))
        hits = set()
        for seed in range(64):
            serial.runner.verifier.reset()
            if seed == 6:
                rooted.targets = serial.targets = None
            result, reference = rooted.turn(seed), serial.turn(seed)
            self.assertEqual(result.token_ids, reference.token_ids)
            self.assertEqual(rooted.state.item(), serial.state.item())
            hits.add(result.verified_steps)
        self.assertTrue({0, 1, 4} <= hits)
        self.assertGreater(rooted.runner.diagnostics()["rooted_verify_hits"], 0)
        self.assertGreater(rooted.runner.diagnostics()["anti_stall_guard_fires"], 0)

    def test_guard_inside_verify_window_disables_rooting_and_peer_reads_shared_buf(self) -> None:
        for slot in range(4):
            sim = _CpuAction(_cpu_runner(target_rooted_verify=True, prevent_repeats=True))
            sim.turn()
            sim.runner._repeat_slot = slot
            result = sim.turn()
            self.assertEqual(result.verified_steps, 0)
            self.assertEqual(sim.runner.diagnostics()["rooted_verify_hits"], 0)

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


class _HostTorch:
    def __init__(self):
        self.cuda = NS(
            current_stream=Mock(return_value=Mock(cuda_stream=1)), synchronize=Mock(),
            CUDAGraph=lambda **_: Mock(raw_cuda_graph=lambda: 1),
            is_available=lambda: True, get_device_capability=lambda: (12, 0),
        )

    def __getattr__(self, name):
        fn = getattr(torch, name)
        if name in ("empty", "empty_like", "zeros"):
            return lambda *a, pin_memory=False, **kw: fn(*a, **kw)
        return fn


class _Attention:
    num_heads, num_kv_heads, head_dim, layer_id = 16, 4, 256, 0
    scaling, attn_output_gate = 1.0, True

    def __init__(self):
        self.q_norm = self.k_norm = NS(weight=torch.ones(256), variance_epsilon=1e-6)
        self.rotary_emb = NS(rotary_dim=64, cos_sin_cache=torch.empty(32768, 64))

    def self_attention(self, *args):
        raise AssertionError("unexpected fallback during capture")

    def qkv_proj(self, x):
        return x, None

    o_proj = qkv_proj


class _CaptureModel:
    def __init__(self):
        self.layer = _Attention()

    def modules(self):
        return [self.layer]

    def embed_tokens(self, ids):
        return torch.zeros(len(ids), 4)

    def __call__(self, input_ids, positions, forward_batch, **kwargs):
        hidden = torch.ones(len(input_ids), 8)
        self.layer.self_attention(positions, hidden, forward_batch)
        return hidden


@unittest.skipIf(torch is None, "requires CPU PyTorch and NumPy")
class TestFixedPrefix(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.inference_mode())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        self.enterContext(patch.dict(os.environ, {"ORA_W8A16_PREFILL_SM120": "0", "ORA_ATTN_SM120": "1",
                                                  "ORA_OPT_KERNELS": "1"}))
        q35 = NS(Qwen3_5AttentionDecoderLayer=_Attention)
        srt = NS(models=NS(qwen3_5=q35))
        self.enterContext(patch.dict(sys.modules, {
            "sglang": NS(srt=srt), "sglang.srt": srt, "sglang.srt.models": srt.models,
            "sglang.srt.models.qwen3_5": q35, "flashinfer": NS(),
            "sglang.srt.layers.attention.flashinfer_backend": NS(DecodeMetadata=Mock()),
            "sglang.srt.model_executor.forward_context": NS(ForwardContext=NS, forward_context=lambda *a, **k: nullcontext()),
        }))
        self.lib = Mock(build_m4=Mock(return_value=0), build=Mock(return_value=0), run=Mock(return_value=0))
        self.peer = Mock(embeddings=torch.zeros(3, 4))
        self.enterContext(patch.multiple(
            actor, _record=self.record, _branch_library=lambda: self.lib, _PackedPrefill=Mock(),
            _Camera=lambda *args: self.camera, _SplitVision=lambda *args: self.peer,
            _vision_forward=lambda *a, **kw: (lambda x: x, "cpu"),
        ))
        self.enterContext(patch.object(actor._ActionBlock, "_capture", actor._ActionBlock._run))
        self.allocate = self.enterContext(patch.object(attn, "preallocate_attn_sm120"))
        self.calls = self.enterContext(patch.object(attn, "attn_sm120_forward", side_effect=self.attention))
        self.obs = NS(images=[numpy.zeros((1, 1, 3))] * 3, proprioception_enabled=True)
        ids = torch.zeros(actor._LIVE_ROWS, dtype=torch.long)
        ids[[1, 3, 5]] = 9
        columns = torch.arange(len(ids))
        self.action = NS(input_ids=ids, position_ids=torch.stack([columns // 3, columns // 4, columns // 5]),
                         pixel_values=torch.zeros(3, 4), image_grid_thw=torch.ones(3, 3, dtype=torch.long))
        self.camera = NS(tokens=ids, fill=lambda _: True, pixels=lambda: self.action.pixel_values)
        self.shared = NS(input_ids=torch.zeros(actor._PREFILL_BUCKET, dtype=torch.long),
                         input_embeds=torch.empty(actor._PREFILL_BUCKET, 4))
        self.backend = NS(replay=Mock())
        self.opening = NS(input_ids=torch.tensor([9, 9, 9, 4, 5]), position_ids=torch.tensor([[0, 0, 0, 1, 2]] * 3))

    @staticmethod
    def record(fn):
        fn()
        return NS(raw_cuda_graph=lambda: 1)

    @staticmethod
    def attention(qkv, *args, out=None, **kwargs):
        return torch.empty(len(qkv), 16, 256) if out is None else out

    def extend(self, prepared, ids, positions, *, reserve):
        if reserve:
            self.backend.replay(0, self.shared)
        else:
            self.shared.input_ids.fill_(-1)
            self.shared.positions.fill_(-1)
            self.shared.mrope_positions.fill_(-1)
            self.shared.out_cache_loc.fill_(-1)
        return NS(can_run_graph=True)

    def capture(self, width=4, capacity=24576, invariant=True):
        runner = self.runner = _cpu_runner(
            prefix_invariant_graph=invariant, verify_width=width, target_rooted_verify=True,
            vision_peer_socket="peer.sock", prevent_repeats=True, action_top_k=2, base_action_temperature=0.05,
            max_context_tokens=capacity,
        )
        self.addCleanup(runner.close)
        runner._torch = _HostTorch()
        runner._init_anti_stall()
        runner.resident_tokens, runner.next_position, runner.physical_tokens, runner.turn = 13, 5, 13, 1
        runner._kv = torch.arange(capacity, 0, -1)
        runner._can_capture = runner._sm120_gdn_complete = True
        runner._live_state = lambda: [torch.empty(0)]
        runner.terminators = torch.tensor([6, 7])
        runner._observation = lambda *a: self.obs
        runner._prepare = lambda *a: self.opening if a[-1] is not None else self.action
        encoder = NS(_observation_layout_key=lambda *a: 0, _observation_layouts={0: object()},
                     _cuda_image_shapes={self.obs.images[0].shape: ()})
        runner.policy = NS(encoder=encoder, image_token_id=9, protocol=NS(think_token_id=7),
                           authored_suffix=lambda text, limit: [6, 7][:limit])
        runner.fsq_decoder = NS(_gpu_denorm_scale=1, _slot_offsets=[0] * 5, _base_len=0,
                                _forward_gpu=lambda x: x.float(), _host_out=torch.empty(1, 5))
        model = _CaptureModel()
        buf = torch.empty(1, dtype=torch.bfloat16)
        runner.model_runner = NS(
            model=NS(model=model, visual=NS(), modules=model.modules, lm_head=None,
                     logits_processor=NS(_compute_lm_head=lambda x, _: x)),
            token_to_kv_pool=NS(get_kv_buffer=lambda _: (buf, buf)),
            attn_backend=NS(full_attn_backend=NS(), linear_attn_backend=NS(
                init_forward_metadata=Mock(), prefill_graph_metadata=NS())),
            prefill_cuda_graph_runner=NS(backend=self.backend, model_context=nullcontext,
                                         _prefill_forward_context=lambda *a, **kw: nullcontext()),
        )
        runner._decode_batch = lambda i, p: NS(
            forward_mode=NS(is_decode=lambda: True), _init_num_token_non_padded=Mock(),
            seq_lens=torch.tensor([i + 1]), seq_lens_cpu=torch.tensor([i + 1]), out_cache_loc=runner._kv[i:i+1],
        )
        if not invariant:
            full = runner.model_runner.attn_backend.full_attn_backend
            wrapper = NS(_paged_kv_indptr_buf=torch.tensor([0, 13 + actor._LIVE_ROWS]),
                         _int_workspace_buffer=buf, _paged_kv_indices_buf=buf, _paged_kv_last_page_len_buf=buf)
            full.forward_metadata = NS(prefill_wrappers=[wrapper])
            full.decode_cuda_graph_metadata = {1: [wrapper]}
            full.init_forward_metadata_out_graph = Mock()
        runner._extend = self.extend
        self.shared.positions = torch.zeros_like(self.shared.input_ids)
        self.shared.mrope_positions = self.shared.positions.repeat(3, 1)
        self.shared.out_cache_loc = self.shared.positions.clone()
        with patch.dict(sys.modules, torch=runner._torch):
            runner._sm120_attn_kernels = actor._install_sm120_attn_kernels(runner, runner._resources)
        self.assertEqual(runner._can_rebase_prefix(), invariant)
        runner.step_action_jpegs([], None)
        self.assertIsNotNone(runner._fixed)
        return runner._fixed

    def check_views(self, fixed):
        runner = self.runner
        start, pos = runner.resident_tokens, runner.next_position
        base = start + actor._LIVE_ROWS
        for batch, end in fixed.prefix_meta.batches:
            self.assertEqual(batch.seq_lens.tolist(), [base + end])
            self.assertEqual(batch.seq_lens_cpu.tolist(), [base + end])
            self.assertEqual(batch.seq_lens_sum, base + end)
        return [t.data_ptr() for batch, _ in fixed.prefix_meta.batches for t in
                (batch.positions, batch.mrope_positions, batch.out_cache_loc, batch.seq_lens, batch.seq_lens_cpu)]

    def inject(self, limit=2):
        return self.runner.prefill_opening([], None, "task", "plan", max_text_tokens=limit)

    def test_multiple_openings_and_lazy_suffix_keep_only_one_capture(self) -> None:
        fixed = self.capture()
        runner = self.runner
        ptrs = self.check_views(fixed)
        self.assertEqual(self.allocate.call_args.kwargs["max_kv"], 24576)
        suffix = runner._blocks[3]
        for i, limit in enumerate((1, 2, 1, 2), 1):
            self.inject(limit)
            self.assertIs(runner._fixed, fixed)
            self.assertEqual(suffix.graph.replay.call_count, i)
            self.assertEqual(self.check_views(fixed), ptrs)
            runner.step_action_jpegs([], None)
        self.assertEqual(runner.diagnostics()["fixed_graph_captures"], 1)
        self.assertEqual(runner.diagnostics()["prefix_invariant_reuses"], 4)
        self.assertEqual(runner.diagnostics()["fixed_graph_replays"], 5)

    def test_disabled_mode_invalidates_and_overflow_cleans_children(self) -> None:
        fixed = self.capture(invariant=False)
        self.assertIsNone(fixed.prefix_meta)
        self.inject()
        self.assertIsNone(self.runner._fixed)
        self.assertEqual(self.runner.diagnostics()["prefix_invariant_reuses"], 0)

        self.peer.close.reset_mock()
        self.capture(capacity=13 + 7 + actor._LIVE_ROWS + 7)
        self.inject()
        self.inject()
        self.assertIsNone(self.runner._fixed)
        self.assertFalse(self.runner._blocks)
        self.peer.close.assert_called_once()
        with self.assertRaisesRegex(ValueError, "static KV window"):
            self.runner.step_action_jpegs([], None)


if __name__ == "__main__":
    unittest.main()
