# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for persistent prefix changes, action sampling and recovery replans."""

from __future__ import annotations

import asyncio
import ctypes
import inspect
import os
import re
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from ora_ora.cli import _merge_role_env
from ora_ora.config import load_deployment_config
from ora_ora.coordinator import BoundedWaitCoordinator, CoordinatorConfig
from ora_ora.kernels import attn_sm120 as attn
from ora_ora.serving import direct_actor_runtime as actor
from ora_ora.serving import direct_actor_server as server

try:
    import numpy
    import torch
except ImportError:
    torch = None


ROOT = Path(__file__).resolve().parents[1]
PAIR = ROOT / "configs" / "pair_2gpu_oh_my_gah_nvfp4.yaml"
ARGS = ["--profile", "oh-my-gah", "--checkpoint", "policy"]


class TestOptions(unittest.TestCase):
    def test_defaults_and_invalid_values(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = actor.DirectActorConfig("policy")
            self.assertFalse(cfg.prefix_invariant_graph)
            self.assertEqual(cfg.action_top_k, 0)
            self.assertEqual(server.parse_args(ARGS).action_top_k, 0)
            plan = load_deployment_config(PAIR).build_launch_plan(runtime_profile="oh-my-gah")
            for env in (cfg.environment(), plan["actor"]["env"], plan["thinker"]["env"]):
                self.assertNotIn("ORA_PREFIX_INVARIANT_GRAPH", env)
                self.assertNotIn("ORA_ACTION_TOP_K", env)
            self.assertNotIn("--action-top-k", plan["actor"]["cmd"])
        for invalid in (-1, True, 1.5, "25"):
            with self.assertRaisesRegex(ValueError, "action_top_k"):
                actor.DirectActorConfig("policy", action_top_k=invalid)
            for name in ("max_idle_chunks", "guard_fire_replan_thresh"):
                with self.assertRaisesRegex(ValueError, name):
                    CoordinatorConfig(**{name: invalid})
        with self.assertRaisesRegex(ValueError, "boolean"):
            actor.DirectActorConfig("policy", prefix_invariant_graph=1)

    def test_server_env_and_explicit_cli_override(self):
        env = {"ORA_PREFIX_INVARIANT_GRAPH": "1", "ORA_ACTION_TOP_K": "25"}
        with patch.dict(os.environ, env, clear=True), patch.object(server, "serve_actor"):
            plan = load_deployment_config(PAIR).build_launch_plan(runtime_profile="oh-my-gah")
            for key, value in env.items():
                self.assertEqual(plan["actor"]["env"][key], value)
                self.assertNotIn(key, _merge_role_env(plan["thinker"]["env"]))
            for extra, expected in (([], 25), (["--action-top-k", "0"], 0), (["--action-top-k", "3"], 3)):
                with patch.object(sys, "argv", ["server", *ARGS, *extra]), patch.object(actor, "DirectActorRunner") as runner:
                    server.main(runner, actor.DirectActorConfig)
                    config = runner.call_args.args[0]
                    self.assertTrue(config.prefix_invariant_graph)
                    self.assertEqual(config.action_top_k, expected)
                    self.assertEqual(config.environment().get("ORA_ACTION_TOP_K", "0"), str(expected))

    def test_deployment_yaml_and_coordinator(self):
        text = PAIR.read_text().replace("actor:\n", "actor:\n  action_top_k: 25\n  prefix_invariant_graph: true\n", 1)
        text = text.replace("coordinator:\n", "coordinator:\n  max_idle_chunks: 12\n  guard_fire_replan_thresh: 3\n", 1)
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {}, clear=True):
            yaml = Path(td) / "pair.yaml"
            yaml.write_text(text)
            cfg = load_deployment_config(yaml)
            plan = cfg.build_launch_plan(runtime_profile="oh-my-gah")
            self.assertEqual(plan["actor"]["env"]["ORA_ACTION_TOP_K"], "25")
            self.assertEqual(plan["actor"]["env"]["ORA_PREFIX_INVARIANT_GRAPH"], "1")
            self.assertEqual(plan["coordinator"]["max_idle_chunks"], 12)
            self.assertEqual(plan["coordinator"]["guard_fire_replan_thresh"], 3)
            coord = BoundedWaitCoordinator(cfg.coordinator_config())
            self.assertTrue(coord.should_replan(curr_chunk=12))
            self.assertTrue(coord.should_replan(curr_chunk=1, guard_fires=3))
            cmd = cfg.build_launch_plan(runtime_profile="oh-my-gah", action_top_k=0)["actor"]["cmd"]
            self.assertEqual(server.parse_args(cmd[3:]).action_top_k, 0)
            for name in ("action_top_k", "prefix_invariant_graph", "max_idle_chunks", "guard_fire_replan_thresh"):
                yaml.write_text(re.sub(rf"{name}: .*", f"{name}: -1", text))
                with self.assertRaisesRegex(ValueError, name):
                    load_deployment_config(yaml)


class TestRecovery(unittest.IsolatedAsyncioTestCase):
    def test_native_and_independent_inclusive_thresholds(self):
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

    async def test_dispatch_rearms_and_pending_plan_cannot_be_overwritten(self):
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

    async def test_native_dispatch_resets_both_counters_and_new_episode_starts_cold(self):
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

    async def test_quiet_episode_keeps_rearming_without_native_requests(self):
        coord = BoundedWaitCoordinator(CoordinatorConfig(max_idle_chunks=40))
        for chunk in range(1, 285):
            if coord.should_replan(curr_chunk=chunk):
                await coord.dispatch_mid_episode(
                    session_id="ep", trigger_chunk=chunk, trigger_state=[0.0], gdn_payload=None,
                    think_fn=lambda _: asyncio.sleep(0, result="plan"),
                )
                await coord._inflight_task
                self.assertIsNotNone(coord.poll_pending_prefill(curr_chunk=chunk, curr_state=[0.0]))
        self.assertEqual([event.trigger_chunk for event in coord.history], list(range(40, 285, 40)))


def _cpu_runner(**config):
    with patch.object(actor.DirectActorRunner, "_start"), patch.object(actor.DirectActorRunner, "reset_episode"):
        runner = actor.DirectActorRunner(actor.DirectActorConfig("policy", **config))
    runner._torch, runner.device = torch, torch.device("cpu")
    runner.tokens = torch.zeros(5, dtype=torch.long)
    runner.allowed = [torch.arange(4)] * 5
    return runner


@unittest.skipIf(torch is None, "requires CPU PyTorch and NumPy")
class TestSampling(unittest.TestCase):
    def setUp(self):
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

    def test_extreme_noise_outside_allowed_top_25_and_seeded_reference(self):
        self.noise[25:] = 1e8
        self.noise[24] = 100
        self.assertEqual(self.pick(), self.allowed[24])
        rng = torch.Generator().manual_seed(9)
        for _ in range(32):
            self.noise.exponential_(generator=rng).log_().neg_()
            self.noise[25:] = 1e8
            keep = self.allowed[:25]
            expected = keep[(self.logits[keep] + 0.05 * self.noise[:25]).argmax()]
            self.assertEqual(self.pick(), expected)

    def test_guard_refills_kth_candidate_before_noise_and_reports_only_real_hits(self):
        self.guard(self.allowed[0])
        self.noise[0], self.noise[25], self.noise[26] = 1000, 100, 1e9
        self.assertEqual(self.pick(), self.allowed[25])
        self.assertEqual(self.runner._guard_fired.item(), 1)
        self.runner._guard_fired.zero_()
        self.guard(self.allowed[26])
        self.assertEqual(self.pick(), self.allowed[0])
        self.assertEqual(self.runner._guard_fired.item(), 0)
        self.guard(self.allowed[0])
        self.runner.tokens[2] = 7
        self.assertEqual(self.pick(), self.allowed[0])
        self.assertEqual(self.runner._guard_fired.item(), 0)

    def test_small_valid_set_and_singleton(self):
        self.guard(self.allowed[0])
        self.logits[self.allowed[2:]] = -torch.inf
        self.noise[2:] = torch.inf
        self.assertEqual(self.pick(), self.allowed[1])
        self.logits[self.allowed[1]] = -torch.inf
        self.runner._guard_fired.zero_()
        self.assertEqual(self.pick(), self.allowed[0])
        self.assertEqual(self.runner._guard_fired.item(), 0)
        self.assertEqual(actor._pick_slot(self.logits, self.allowed[:1], 0, self.runner).item(), self.allowed[0])

    def test_ties_use_exact_k_at_positive_temperature_and_original_order_at_zero(self):
        self.logits[self.allowed] = 1.0
        keep = self.logits[self.allowed].topk(25, sorted=False).indices
        self.noise.fill_(1e8)
        self.noise[keep] = 0
        self.noise[keep[0]] = 100
        self.assertEqual(self.pick(), self.allowed[keep[0]])
        self.runner._guard_temp.zero_()
        self.assertEqual(self.pick(), actor._pick(self.logits, self.allowed).item())
        self.guard(self.allowed[0])
        self.assertEqual(self.pick(), self.allowed[1])
        self.runner._guard_temp.fill_(0.05)
        self.assertNotEqual(self.pick(), self.allowed[0])

    def test_disabled_or_large_k_and_greedy_route(self):
        for k in (0, 4096, 4097):
            runner = _cpu_runner(action_top_k=k, base_action_temperature=0.05)
            runner.allowed[4] = self.allowed
            runner._init_anti_stall()
            runner._guard_gumbel[4][-1] = 1e8
            self.assertEqual(actor._pick_slot(self.logits, self.allowed, 4, runner).item(), self.allowed[-1])
        self.assertEqual(actor._pick_slot(self.logits, self.allowed, 0, self.runner).item(), self.allowed[0])

    def test_episode_guard_counter_does_not_reset_lifetime_diagnostics(self):
        runner = self.runner
        runner._live_state = list
        runner.mamba_pool = NS(mamba_cache=NS())
        for _ in range(2):
            runner._update_anti_stall([0] * 5, True)
        self.assertEqual(runner.diagnostics()["episode_guard_fires"], 2)
        runner.reset_episode()
        self.assertEqual(runner.diagnostics()["episode_guard_fires"], 0)
        self.assertEqual(runner.diagnostics()["anti_stall_guard_fires"], 2)


class TestAttentionContract(unittest.TestCase):
    def test_public_signatures_and_device_length_reaches_all_consumers(self):
        for fn in (attn.attn_decode_sm120, attn.attn_prefill_sm120, attn.attn_sm120_forward):
            arg = inspect.signature(fn).parameters["kv_len_dev"]
            self.assertEqual(arg.kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertIsNone(arg.default)
        cu = (ROOT / "ora_ora/kernels/attn_sm120.cu").read_text()
        self.assertIn("kv_len_ptr ? kv_len_ptr[0] : kv_len_scalar", cu)
        self.assertIn("kv_len > capacity - base", cu)
        self.assertEqual(cu.count("live_kv_len(kv_indptr, kv_len_ptr, kv_capacity)"), 3)
        self.assertEqual(cu.count("kv_indptr[1]"), 1)
        self.assertIn("if (pos >= kv_len) return;", cu)
        self.assertIn("if (kv_start < kv_end)", cu)
        self.assertIn("dim3 g1(num_splits, HKV, 1)", cu)
        self.assertIn("dim3 g_gath((max_kv_len + 7) >> 3, HKV, 1)", cu)
        self.assertIn("dim3 g(2, HKV, (M + 15) >> 4)", cu)
        # Check both causal specializations and both decode tile counts, plus the paged gather.
        for kernel, n in (("attn_decode_split_sm120_kernel", 4), ("attn_prefill_8w64_split2_sm120_kernel", 2),
                          ("gather_kv_bf16_to_f16_sm120_kernel", 1)):
            launches = re.findall(rf"{kernel}(?:<[^>]+>)?<<<.*?;(?=\s)", cu, flags=re.DOTALL)
            self.assertEqual(len(launches), n)
            for launch in launches:
                self.assertIn("kv_len_ptr", launch)
                self.assertEqual(launch.count("("), launch.count(")"))

    @unittest.skipIf(torch is None, "requires CPU PyTorch")
    def test_ctypes_abi_and_fixed_capacity_with_variable_device_length(self):
        from ora_ora.kernels import _attn_sm120_impl as impl

        class DeviceTensor(torch.Tensor):
            @property
            def is_cuda(self):
                return True

            def item(self):
                raise AssertionError("host read during capture")

        def device_tensor(*shape, dtype=torch.bfloat16):
            return torch.zeros(*shape, dtype=dtype).as_subclass(DeviceTensor)

        self.enterContext(patch.object(impl, "_LIB", None))
        with patch.object(impl, "_default_so_path", return_value=Path(__file__)), patch.object(ctypes, "CDLL"):
            lib = impl._load_lib()
        src = impl._CU_PATH.read_text()
        for name in ("launch_attn_decode_sm120", "launch_attn_prefill_sm120"):
            signature = re.search(rf"int {name}\(([^)]+)\)", src).group(1)
            types = {"int": ctypes.c_int, "float": ctypes.c_float, "int64_t": ctypes.c_int64}
            expected = [types.get(arg.strip().split(" ")[0], ctypes.c_void_p) for arg in signature.split(",")]
            self.assertEqual(getattr(lib, name).argtypes, expected)
            getattr(lib, name).return_value = 0
        fake = Mock(q_buf=device_tensor(12, 16, 256))
        scratch = self.enterContext(patch.object(impl, "get_scratch", return_value=fake))
        self.enterContext(patch.object(torch.cuda, "current_stream", return_value=NS(cuda_stream=3)))
        fused = self.enterContext(patch.object(impl, "fused_qknorm_mrope_kvappend_sm120"))
        indices = device_tensor(24576, dtype=torch.int32)
        indptr = device_tensor(2, dtype=torch.int32)
        length = device_tensor(1, dtype=torch.int32)
        cache = device_tensor(2, 4, 256)

        def run(m, live):
            qkv = device_tensor(m, 10240)
            return attn.attn_sm120_forward(
                qkv, None, None, None, None, None, cache, cache, indices, indptr,
                kv_len_dev=live, max_kv_len=32, out=device_tensor(m, 16, 256),
            )

        for m in (1, 3, 4, 5, 8, 9, 12):
            launcher = lib.launch_attn_decode_sm120 if m <= 8 else lib.launch_attn_prefill_sm120
            for n in (32, 1345, 24576):
                length.fill_(n)
                run(m, length)
                args = launcher.call_args.args
                self.assertEqual(len(args), len(launcher.argtypes))
                self.assertEqual(args[4:7], (indices.data_ptr(), indptr.data_ptr(), length.data_ptr()))
                self.assertEqual(args[11:13] if m <= 8 else args[13:15], (m, 24576))
                if m <= 8:
                    self.assertEqual(args[15], impl._auto_num_splits(24576, m))
                else:
                    self.assertEqual(scratch.call_args.kwargs["need_kv"], 24576)
            run(m, None)
            args = launcher.call_args.args
            self.assertEqual(args[6], 0)
            self.assertEqual(args[15] if m <= 8 else args[14], 1 if m <= 8 else 32)
        fused.reset_mock()
        for bad in (torch.zeros(1, dtype=torch.int32), device_tensor(1), device_tensor(2, dtype=torch.int32)):
            with self.assertRaisesRegex(ValueError, "kv_len_dev"):
                run(1, bad)
        fused.assert_not_called()


# Preserve the tensors originally bound by capture. No launch reruns Python to look up a fresh slice.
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
            # The extension may reuse and overwrite the very same SGLang bucket.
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
        mrope = self.action.position_ids + pos
        generated = int(mrope.max()) + 1
        self.assertEqual(fixed.prefix, (start, pos))
        self.assertEqual(fixed.block.key, (base, generated))
        self.assertTrue(torch.equal(fixed.positions, mrope))
        self.assertEqual(fixed.batch.extend_prefix_lens_cpu, [start])
        self.assertEqual(fixed.batch.extend_prefix_lens.tolist(), [start])
        self.assertTrue(torch.equal(fixed.batch.positions[:actor._LIVE_ROWS], torch.arange(start, base)))
        self.assertFalse(fixed.batch.out_cache_loc[actor._LIVE_ROWS:].any())
        self.assertFalse(fixed.batch.mrope_positions[:, actor._LIVE_ROWS:].any())
        for batch, end in fixed.prefix_meta.batches:
            self.assertEqual(batch.seq_lens.tolist(), [base + end])
            self.assertEqual(batch.seq_lens_cpu.tolist(), [base + end])
            self.assertEqual(batch.seq_lens_sum, base + end)
        for width, block in runner._blocks.items():
            offset = 0 if width >= 4 else 7 - width
            self.assertEqual(block.key, (base + offset, generated + offset))
        # Capture order is verify, optional two-row suffix, three-row suffix, prefill, four corrections.
        spans = [(0, fixed.verify_width)]
        if fixed.verify_width == 5:
            spans.append((5, 2))
        spans += [(4, 3), (-actor._LIVE_ROWS, actor._LIVE_ROWS), *((i, 1) for i in range(4))]
        self.assertEqual(len(self.calls.call_args_list), len(spans))
        for call, (offset, width) in zip(self.calls.call_args_list, spans, strict=True):
            args = call.args
            positions, out_loc, indices, indptr = args[4], args[5], args[8], args[9]
            live = call.kwargs["kv_len_dev"]
            end = base + offset + width
            self.assertEqual(call.kwargs["max_kv_len"], runner.config.max_context_tokens)
            self.assertEqual(live.dtype, torch.int32)
            self.assertEqual(live.tolist(), [end])
            self.assertEqual(indptr.tolist(), [0, end])
            self.assertTrue(torch.equal(indices, runner._kv.int()))
            self.assertEqual(indices.data_ptr(), fixed.prefix_meta.kv_indices.data_ptr())
            self.assertTrue(torch.equal(out_loc, runner._kv[base+offset:end]))
            expected = mrope if offset < 0 else torch.arange(generated + offset, generated + offset + width).expand(3, -1)
            self.assertTrue(torch.equal(positions, expected))
        return [t.data_ptr() for batch, _ in fixed.prefix_meta.batches for t in
                (batch.positions, batch.mrope_positions, batch.out_cache_loc, batch.seq_lens, batch.seq_lens_cpu)]

    def inject(self, limit=2):
        return self.runner.prefill_opening([], None, "task", "plan", max_text_tokens=limit)

    def test_multiple_openings_and_lazy_suffix_keep_only_one_capture(self):
        fixed = self.capture()
        runner = self.runner
        ptrs = self.check_views(fixed)
        self.assertEqual(self.allocate.call_args.kwargs["max_kv"], 24576)
        self.assertTrue(runner._rooted_verify)
        self.assertIs(fixed.split_vision, self.peer)
        suffix = runner._blocks[3]
        for i, limit in enumerate((1, 2, 1, 2), 1):
            old = runner.resident_tokens, runner.next_position
            prev = runner._prev_action
            self.inject(limit)
            self.assertIs(runner._fixed, fixed)
            self.assertIsNone(runner.verifier.previous)
            self.assertIs(runner._prev_action, prev)
            self.assertEqual(fixed.prefix, (old[0] + 5 + limit, old[1] + 3 + limit))
            self.assertEqual(suffix.graph.replay.call_count, i)
            self.assertEqual(self.check_views(fixed), ptrs)
            runner.step_action_jpegs([], None)
            self.assertEqual(runner.suffix.pending, (*suffix.key, 3))
        self.assertEqual(runner.diagnostics()["fixed_graph_captures"], 1)
        self.assertEqual(runner.diagnostics()["prefix_invariant_reuses"], 4)
        self.assertEqual(runner.diagnostics()["fixed_graph_replays"], 5)
        self.assertEqual(self.peer.run.call_count, 5)
        self.assertEqual(self.backend.replay.call_count, 1)
        self.lib.build_m4.assert_called_once()

    def test_disabled_mode_keeps_scalar_plans_and_invalidates_on_replan(self):
        fixed = self.capture(invariant=False)
        self.assertIsNone(fixed.prefix_meta)
        self.assertEqual(len(fixed.block.metadata), 4)
        self.assertEqual(fixed.saved_ptr.tolist(), [0, 13 + actor._LIVE_ROWS])
        for call in self.calls.call_args_list:
            self.assertIsNone(call.kwargs["kv_len_dev"])
            self.assertEqual(call.kwargs["max_kv_len"], call.args[9][1].item())
        self.inject()
        self.assertIsNone(self.runner._fixed)
        self.assertEqual(self.runner.diagnostics()["prefix_invariant_reuses"], 0)

    def test_m5_both_suffix_widths_and_shared_gdn_refresh(self):
        fixed = self.capture(width=5)
        self.runner._sm120_gdn_complete = False
        ptrs = self.check_views(fixed)
        self.inject()
        self.assertEqual(self.check_views(fixed), ptrs)
        self.assertEqual(self.backend.replay.call_count, 2)
        fixed.count.fill_(5)
        self.runner.step_action_jpegs([], None)
        self.assertEqual(self.runner.suffix.pending, (*self.runner._blocks[2].key, 2))
        self.inject()
        self.runner._blocks[2].graph.replay.assert_called_once()
        self.assertEqual(self.check_views(fixed), ptrs)
        self.lib.build.assert_called_once()

    def test_full_observations_cross_split_and_scratch_boundaries_then_reset(self):
        fixed = self.capture()
        self.opening = self.action
        ptrs = self.check_views(fixed)
        for _ in range(25):
            self.inject()
            self.assertEqual(self.check_views(fixed), ptrs)
            self.runner.step_action_jpegs([], None)
        self.assertGreater(self.runner.resident_tokens, 22000)
        self.runner.mamba_pool = NS(mamba_cache=NS())
        self.runner.reset_episode()
        self.inject()
        self.assertEqual(self.check_views(fixed), ptrs)
        self.assertIsNone(self.runner.verifier.previous)
        self.assertIsNone(self.runner._prev_action)
        self.assertEqual(self.runner.diagnostics()["fixed_graph_captures"], 1)
        self.assertEqual(self.runner.diagnostics()["prefix_invariant_reuses"], 26)

    def test_exact_capacity_then_overflow_invalidates_every_child(self):
        fixed = self.capture(capacity=13 + 7 + actor._LIVE_ROWS + 7)
        self.inject()
        self.check_views(fixed)
        self.inject()
        self.assertIsNone(self.runner._fixed)
        self.assertFalse(self.runner._blocks)
        self.peer.close.assert_called_once()
        with self.assertRaisesRegex(ValueError, "static KV window"):
            self.runner.step_action_jpegs([], None)

    def test_failed_shared_metadata_refresh_cannot_replay_partial_update(self):
        self.capture()
        self.runner._sm120_gdn_complete = False
        with (patch.object(self.runner, "_prime_fixed", side_effect=RuntimeError("refresh failed")),
              self.assertRaisesRegex(RuntimeError, "refresh failed")):
            self.inject()
        self.assertIsNone(self.runner._fixed)
        self.assertFalse(self.runner._blocks)
        self.assertEqual(self.runner.diagnostics()["prefix_invariant_reuses"], 0)
        self.runner.step_action_jpegs([], None)
        self.assertEqual(self.runner.diagnostics()["fixed_graph_captures"], 2)

    def test_changed_image_count_discards_then_recaptures(self):
        fixed = self.capture()
        self.opening.input_ids[1] = 0
        self.inject()
        self.assertIsNone(self.runner._fixed)
        self.assertEqual(self.runner.diagnostics()["prefix_invariant_reuses"], 0)
        self.runner.step_action_jpegs([], None)
        self.assertIsNot(self.runner._fixed, fixed)
        self.assertEqual(self.runner.diagnostics()["fixed_graph_captures"], 2)

    def test_partial_attention_or_unavailable_and_stream_change(self):
        for reason in ("partial", "unavailable", "stream", "rotary"):
            with self.subTest(reason=reason):
                self.capture()
                if reason == "partial":
                    self.runner._sm120_attn_complete = False
                elif reason == "unavailable":
                    self.runner._sm120_attn_kernels = False
                elif reason == "stream":
                    self.runner._torch.cuda.current_stream.return_value = object()
                else:
                    self.runner._rotary_capacity = 16
                self.inject()
                self.assertIsNone(self.runner._fixed)
                self.assertEqual(self.runner.diagnostics()["prefix_invariant_reuses"], 0)
                if reason == "rotary":
                    with self.assertRaisesRegex(ValueError, "rotary"):
                        self.runner.step_action_jpegs([], None)
                self.runner.close()


class TestDirectActorDebugFieldSerialization(unittest.TestCase):
    def test_serialize_debug_field_coerces_non_scalars_for_wire_protocol(self):
        from ora_ora.serving.direct_actor_server import _serialize_debug_field

        self.assertEqual(_serialize_debug_field([3632, 417, 143, 62, 144]), "3632,417,143,62,144")
        self.assertEqual(_serialize_debug_field((1, 2, 3)), "1,2,3")
        self.assertEqual(_serialize_debug_field({"b": 2, "a": 1}), '{"a": 1, "b": 2}')
        for scalar in (None, True, 42, 3.14, "ok"):
            self.assertEqual(_serialize_debug_field(scalar), scalar)


if __name__ == "__main__":
    unittest.main()
