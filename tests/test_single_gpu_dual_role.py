# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for single-GPU shared-weight DualRole allocation, D2D GDN transfer, and slack interleaving."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ora_ora.serving import single_gpu_dual_role as dual
from ora_ora.serving.direct_actor_runtime import DirectStepResult, LazySuffixCache

ROOT = Path(__file__).resolve().parents[1]


class _Scores(list):
    def __getitem__(self, key):
        result = super().__getitem__(key)
        return _Scores(result) if isinstance(key, slice) else result

    def argmax(self):
        return SimpleNamespace(item=lambda: self.index(max(self)))


class _FakeClock:
    def __init__(self, start_s: float = 100.0):
        self.now = float(start_s)

    def __call__(self) -> float:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += ms / 1000.0


def _make_runtime(
    *,
    clock: _FakeClock | None = None,
    stop_on_close_think: bool = False,
    think_tokens: int = 128,
    opening_think_tokens: int = 512,
    actor_context_tokens: int = 4096,
    deadline_margin_ms: float = 4.0,
    prefill_budget_ms: float = 25.0,
):
    tok = Mock()
    tok.encode.side_effect = lambda text, add_special_tokens=False: [5] if text == "</think>" else [1]
    tok.decode.side_effect = lambda ids, skip_special_tokens=True: " ".join(
        "</think>" if i == 5 else f"t{i}" for i in ids
    )
    policy = SimpleNamespace(
        protocol=SimpleNamespace(think_token_id=3, stop_token_id=2, text_vocabulary_size=6),
        terminal_b_id=4,
        newline_token_id=0,
        tokenizer=tok,
    )
    rt = object.__new__(dual.SingleGpuDualRole)
    rt.config = dual.DualRoleConfig(
        "policy",
        actor_context_tokens=actor_context_tokens,
        think_tokens=think_tokens,
        opening_think_tokens=opening_think_tokens,
        stop_on_close_think=stop_on_close_think,
        deadline_margin_ms=deadline_margin_ms,
        prefill_budget_ms=prefill_budget_ms,
    )
    rt._use = lambda stream: nullcontext()
    rt._actor_stream = object()
    rt._thinker_stream = object()
    rt.actor_state = Mock()
    rt.actor_state.resident_tokens = 1100
    rt.actor_state.physical_tokens = 1100
    rt.actor_state.step_action_jpegs.return_value = DirectStepResult(
        token_ids=[10, 11, 12, 13, 14],
        actions=[[0.0] * 20] * 5,
        total_ms=51.2,
        prefill_used_graph=True,
        decode_graph_steps=2,
        verified_steps=3,
    )
    rt.actor_state.prefill_opening.return_value = {
        "resident_tokens": 2150,
        "next_position": 2150,
        "token_ids": [3, 1, 5, 2, 0],
        "used_prefill_graph": False,
    }
    rt.actor_state.inject_reasoning_text.return_value = {
        "mode": "text_only",
        "resident_tokens": 1160,
        "next_position": 1160,
        "token_ids": [3, 1, 5, 2, 0],
        "injected_tokens": 60,
        "used_prefill_graph": False,
    }
    rt.thinker_state = Mock()
    rt.thinker_state.policy = policy
    rt.thinker_state.resident_tokens = 0
    rt.thinker_state._prepare.return_value.input_ids.numel.return_value = 917
    rt._torch = Mock()
    rt._generation = None
    rt._queued_replan = None
    rt.last_sync_ms = None
    rt._stats = dual._fresh_telemetry()
    rt._clock = clock if clock is not None else _FakeClock()
    return rt, policy


class ConfigTests(unittest.TestCase):
    def test_import_without_site_packages(self):
        code = """
import os, sys
before = dict(os.environ)
import ora_ora.serving.single_gpu_dual_role
assert not {'torch', 'sglang', 'torchvision', 'numpy', 'cuda'}.intersection(sys.modules)
assert before == dict(os.environ)
"""
        subprocess.run([sys.executable, "-B", "-S", "-c", code], cwd=ROOT, check=True)

    def test_shared_worker_and_strict_w8a16_defaults(self):
        path = ROOT / "configs/single_gpu_shared_1plus1_nvfp4.yaml"
        with patch.dict("os.environ", ORA_MODEL_DIR="weights"):
            config = dual.DualRoleConfig.from_yaml(path)
        self.assertEqual(config.action_top_k, 25)
        self.assertTrue(config.target_rooted_verify)
        self.assertFalse(config.persistent_action_graph)
        self.assertFalse(config.prefix_invariant_graph)
        self.assertEqual(config.think_tokens, 128)
        self.assertEqual(config.opening_think_tokens, 512)

        actor = config.actor_config()
        self.assertEqual(actor.checkpoint, "weights/policy-nvfp4")
        self.assertFalse(actor.enable_gdn_ring)
        self.assertFalse(actor.persistent_action_graph)
        self.assertEqual(actor.action_top_k, 25)
        self.assertTrue(actor.target_rooted_verify)
        self.assertEqual(actor.environment()["ORA_ACTION_HEAD_ALL_STEPS"], "0")
        self.assertEqual(actor.environment()["ORA_TARGET_ROOTED_VERIFY"], "1")
        self.assertEqual(actor.environment()["ORA_ACTION_TOP_K"], "25")

        runner = object.__new__(dual._Actor)
        runner.config = actor
        settings = dict(context_length=4200, max_total_tokens=4200, max_running_requests=1)
        with patch.object(dual.DirectActorRunner, "_settings", return_value=settings):
            opts = runner._settings(None, None)
        self.assertEqual(opts["max_running_requests"], 2)
        self.assertEqual(opts["context_length"], config.thinker_context_tokens + 104)
        self.assertEqual(opts["max_total_tokens"], config.thinker_context_tokens + 4200)

    def test_thinker_allocates_only_a_slot(self):
        actor = Mock(config=dual.DualRoleConfig("policy").actor_config())
        with (patch.object(dual.DirectActorRunner, "_start_worker") as start,
              patch.object(dual.DirectActorRunner, "_allocate") as allocate,
              patch.object(dual.DirectActorRunner, "reset_episode"),
              dual._Thinker(actor) as thinker):
            start.assert_not_called()
            allocate.assert_called_once_with()
            self.assertIs(thinker.model_runner, actor.model_runner)
            self.assertEqual(thinker.config.max_context_tokens, 24576)

    def test_invalid_config(self):
        for args in (
            dict(think_tokens=0),
            dict(opening_think_tokens=0),
            dict(opening_think_tokens=1.5),
            dict(tokens_per_yield=9),
            dict(tokens_per_yield=1.5),
            dict(actor_context_tokens=7),
            dict(thinker_context_tokens=4095),
            dict(think_tokens=24575),
            dict(mem_fraction_static=1),
            dict(stop_on_close_think=1),
            dict(deadline_margin_ms=-1.0),
            dict(prefill_budget_ms=float("inf")),
            dict(inject_text_budget_ms=True),
            dict(dflash_checkpoint="   "),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                dual.DualRoleConfig("policy", **args)


class TransferTests(unittest.TestCase):
    def test_byte_parity_includes_sign_bit(self):
        torch = Mock()
        torch.cuda.Event.return_value.elapsed_time.return_value = 0.08
        src, dst = Mock(), Mock()
        src.view.return_value = bytes([0, 128])
        dst.view.return_value = bytes([0, 0])
        torch.equal.side_effect = lambda a, b: a == b
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            dual._copy_gdn(torch, [src], [dst])
        dst.copy_.assert_called_once_with(src, non_blocking=True)
        dst.view.return_value = src.view.return_value
        self.assertEqual(dual._copy_gdn(torch, [src], [dst]), 0.08)
        src.view.assert_called_with(torch.uint8)

    def test_reject_aliased_slots(self):
        actor, thinker = Mock(), Mock()
        thinker.model_runner = actor.model_runner
        thinker.mamba_pool = actor.mamba_pool
        actor._req_cpu.item.return_value, thinker._req_cpu.item.return_value = 1, 2
        actor.mamba_pool_idx = thinker.mamba_pool_idx = 1
        with self.assertRaisesRegex(ValueError, "GDN"):
            dual._validate_slots(actor, thinker)
        thinker.mamba_pool_idx = 2
        kv = actor._torch.cat.return_value
        kv.unique.return_value.numel.return_value = 4
        kv.numel.return_value = 5
        with self.assertRaisesRegex(ValueError, "KV"):
            dual._validate_slots(actor, thinker)


class ScheduleAndSlackTests(unittest.TestCase):
    def setUp(self):
        self.policy = SimpleNamespace(
            protocol=SimpleNamespace(think_token_id=3, stop_token_id=2, text_vocabulary_size=5),
            terminal_b_id=4, newline_token_id=0, tokenizer=Mock(),
        )
        self.policy.tokenizer.decode.return_value = "plan"
        self.rt = object.__new__(dual.SingleGpuDualRole)
        self.rt._use = lambda stream: nullcontext()
        self.rt._actor_stream, self.rt._thinker_stream = object(), object()
        self.rt.actor_state, self.rt.thinker_state = Mock(), Mock()
        self.rt.thinker_state.policy = self.policy
        self.rt.thinker_state.resident_tokens = 0
        self.rt.thinker_state._prepare.return_value.input_ids.numel.return_value = 917
        self.rt._torch = Mock()
        self.rt.config = dual.DualRoleConfig("policy")
        self.rt._generation = None

    def test_action_delivered_before_each_bounded_slice(self):
        events = []
        self.rt._generation = dual._Generation(self.policy, 32, fixed_length=True)

        def consume(token):
            events.append(token)
            return _Scores([0, 1, 2, 0, 3, 10])

        self.rt.thinker_state.consume = consume
        for i in range(9):
            start = len(events)
            plan = self.rt.tick([], None, lambda action: events.append("published"))
            self.assertEqual(events[start], "published")
            self.assertLessEqual(len(events) - start, 5)
            self.assertEqual(plan is None, i < 8)
        self.assertEqual(plan.token_ids, (1,) * 32)
        self.assertFalse(self.rt.thinking)
        self.assertEqual([e for e in events if e != "published"], [3] + [1] * 32 + [2, 0])
        self.assertIsNone(self.rt.advance_thinker())

    def test_natural_stop_across_yields(self):
        gen = dual._Generation(self.policy, 32, fixed_length=False)
        consume = Mock(return_value=_Scores([0, 1, 2, 0, 3]))
        self.assertIsNone(gen.advance(consume, 2))
        self.assertEqual(gen.advance(consume, 1).token_ids, ())
        self.assertEqual([c.args[0] for c in consume.call_args_list], [3, 2, 0])

    def test_vision_reuses_actor_stream_and_decode_waits(self):
        rt = self.rt
        del rt._use
        rt._owner = dual.get_ident()
        rt._closed = False
        rt._actor_stream, rt._thinker_stream = Mock(), Mock()
        rt._last = rt._actor_stream
        rt._torch.inference_mode.side_effect = nullcontext
        rt._torch.cuda.stream.side_effect = nullcontext
        rt.thinker_state.consume.return_value = _Scores([0, 1, 0, 0, 0])
        with patch.object(dual, "_copy_gdn"):
            rt.start_replan([], None)
        rt._torch.cuda.stream.assert_called_once_with(rt._actor_stream)
        rt.advance_thinker()
        rt._thinker_stream.wait_stream.assert_called_once_with(rt._actor_stream)
        rt._torch.cuda.stream.assert_called_with(rt._thinker_stream)
        rt.step_action_jpegs([], None)
        rt._actor_stream.wait_stream.assert_called_once_with(rt._thinker_stream)
        rt._torch.cuda.stream.assert_called_with(rt._actor_stream)

    def test_replan_flushes_before_copy_and_keeps_thinker_kv(self):
        actor, thinker = self.rt.actor_state, self.rt.thinker_state
        events = []
        actor.flush_suffix.side_effect = lambda: events.append("flush")
        thinker.resident_tokens = 123
        thinker.observe.side_effect = lambda *args: events.append("observe")
        with patch.object(dual, "_copy_gdn", side_effect=lambda *args: events.append("copy")):
            self.rt.start_replan([], None)
            with self.assertRaises(RuntimeError):
                self.rt.start_replan([], None)
        self.assertEqual(events, ["flush", "copy", "observe"])
        self.assertEqual(thinker.resident_tokens, 123)
        self.rt.reset_episode()
        self.assertFalse(self.rt.thinking)
        actor.reset_episode.assert_called_once()
        thinker.reset_episode.assert_called_once()

    def test_overflow_before_copy(self):
        self.rt.thinker_state.resident_tokens = self.rt.config.thinker_context_tokens - 917 - 34
        with patch.object(dual, "_copy_gdn") as copy, self.assertRaises(ValueError):
            self.rt.start_replan([], None)
        copy.assert_not_called()
        self.assertFalse(self.rt.thinking)

    def test_deadline_aware_slicing_stops_before_deadline(self):
        clock = _FakeClock(10.0)
        rt, policy = _make_runtime(clock=clock, think_tokens=10, deadline_margin_ms=5.0)
        rt._generation = dual._Generation(policy, 10, fixed_length=True)

        consumed = []

        def consume(tok_id):
            consumed.append(tok_id)
            clock.advance_ms(4.0)
            return _Scores([0, 9, 1, 0, 10, 0])

        rt.thinker_state.consume = consume

        deadline = clock() + 0.024
        plan = rt.advance_thinker(deadline_s=deadline)
        self.assertIsNone(plan)
        self.assertLess(clock(), deadline)
        self.assertEqual(len(consumed), 5)
        t = rt.telemetry()
        self.assertEqual(t["slack_slices"], 1)
        self.assertEqual(t["deadline_yields"], 1)
        self.assertEqual(t["mid_episode_stall_ms"], 0.0)

        plan2 = rt.advance_thinker(deadline_s=clock() + 0.100)
        self.assertIsNotNone(plan2)
        self.assertEqual(plan2.token_ids, (1,) * 10)
        self.assertFalse(rt.thinking)
        t2 = rt.telemetry()
        self.assertEqual(t2["plans_completed"], 1)
        self.assertEqual(t2["think_tokens_generated"], 10)
        self.assertEqual(t2["slack_slices"], 2)

    def test_deferred_slack_prefill_adds_zero_ms_to_actor(self):
        clock = _FakeClock(20.0)
        rt, _ = _make_runtime(clock=clock, think_tokens=4, deadline_margin_ms=4.0, prefill_budget_ms=25.0)
        events = []

        def observe(prepared, reserve):
            events.append("observe")
            clock.advance_ms(20.0)

        def consume(tok_id):
            events.append(f"tok:{tok_id}")
            clock.advance_ms(4.0)
            return _Scores([0, 1, 5, 0, 9, 0])

        rt.thinker_state.observe.side_effect = observe
        rt.thinker_state.consume.side_effect = consume

        rt.queue_replan(["jpg"], [0.0], prompt=None, max_tokens=4)
        self.assertTrue(rt.replan_queued)
        self.assertFalse(rt.thinking)
        self.assertEqual(events, [])

        with self.assertRaises(RuntimeError):
            rt.queue_replan(["jpg"], [0.0])

        with patch.object(dual, "_copy_gdn", return_value=0.05) as copy_gdn:
            plan = rt.advance_thinker(deadline_s=clock() + 0.015)
            self.assertIsNone(plan)
            self.assertTrue(rt.replan_queued)
            copy_gdn.assert_not_called()
            self.assertEqual(rt.telemetry()["deadline_yields"], 1)

        with patch.object(dual, "_copy_gdn", return_value=0.042):
            plan = rt.tick(
                ["jpg"],
                [0.0],
                publish=lambda res: events.append("published"),
                deadline_s=clock() + 0.080,
            )
        self.assertIsNotNone(plan)
        self.assertEqual(events[0], "published")
        self.assertEqual(events[1], "observe")
        self.assertFalse(rt.replan_queued)
        self.assertFalse(rt.thinking)
        t = rt.telemetry()
        self.assertEqual(t["gdn_copy_ms"], [0.042])
        self.assertEqual(t["plans_completed"], 1)
        self.assertEqual(len(t["actor_step_ms"]), 1)
        self.assertAlmostEqual(t["actor_step_ms_last"], 51.2)
        self.assertEqual(t["mid_episode_stall_ms"], 0.0)

    def test_close_think_early_stop_and_tag_stripping(self):
        clock = _FakeClock(30.0)
        _, policy = _make_runtime(clock=clock, stop_on_close_think=True, think_tokens=32)
        gen = dual._Generation(policy, 32, fixed_length=False, stop_on_close_think=True)
        seq = iter([_Scores([0, 9, 0, 0, 0, 0]), _Scores([0, 0, 0, 0, 0, 9])])
        consumed = []

        def consume(tok_id):
            consumed.append(tok_id)
            return next(seq, _Scores([0] * 6))

        plan = gen.advance(consume, 10)
        self.assertIsNotNone(plan)
        self.assertEqual(consumed, [3, 1, 5, 2, 0])
        self.assertEqual(plan.token_ids, (1, 5))
        self.assertEqual(plan.text, "t1")

    def test_inject_plan_text_only_fresh_obs_fallback_and_deadline_defer(self):
        clock = _FakeClock(40.0)
        rt, _ = _make_runtime(clock=clock, actor_context_tokens=4096)

        self.assertEqual(rt.inject_plan(dual.Plan((), "<think></think>")), {"injected": False, "reason": "empty_plan"})
        self.assertIsNone(rt.inject_plan(dual.Plan((1,), "Pick block A"), deadline_s=clock() + 0.010))
        self.assertEqual(rt.telemetry()["deadline_yields"], 1)

        res_txt = rt.inject_plan(dual.Plan((1,), "Pick block A"), deadline_s=clock() + 0.050)
        self.assertTrue(res_txt["injected"])
        self.assertEqual(res_txt["mode"], "text_only")
        rt.actor_state.inject_reasoning_text.assert_called_once()

        rt.actor_state.resident_tokens = 1100
        res_fresh = rt.inject_plan(dual.Plan((1,), "Place block B"), jpegs=["j"], state=[0.0], deadline_s=clock() + 0.080)
        self.assertTrue(res_fresh["injected"])
        self.assertEqual(res_fresh["mode"], "fresh_obs")
        rt.actor_state.prefill_opening.assert_called_once()

        rt.actor_state.resident_tokens = 3200
        res_fb = rt.inject_plan(dual.Plan((1,), "Place block C"), jpegs=["j"], state=[0.0], deadline_s=clock() + 0.080)
        self.assertTrue(res_fb["injected"])
        self.assertEqual(res_fb["mode"], "text_only")
        self.assertEqual(rt.telemetry()["plans_injected"], 3)

    def test_run_opening_think_and_reset_telemetry(self):
        clock = _FakeClock(50.0)
        rt, _ = _make_runtime(clock=clock, opening_think_tokens=64)
        logits_seq = iter([
            _Scores([0, 9, 0, 0, 0, 0]),
            _Scores([0, 9, 0, 0, 0, 0]),
            _Scores([0, 9, 0, 0, 0, 0]),
            _Scores([0, 0, 9, 0, 0, 0]),
        ])
        rt.thinker_state.consume.side_effect = lambda tok: next(logits_seq, _Scores([0] * 6))
        with patch.object(dual, "_copy_gdn", return_value=0.04):
            plan, prefill_info = rt.run_opening_think(["j"], [0.0], "Spell ABC")
        self.assertEqual(plan.token_ids, (1, 1, 1))
        self.assertIsNotNone(prefill_info)
        self.assertEqual(rt.telemetry()["plans_completed"], 1)
        self.assertEqual(rt.telemetry()["plans_injected"], 1)

        rt.reset_episode()
        t = rt.telemetry()
        self.assertEqual((t["plans_completed"], t["plans_injected"]), (0, 0))
        self.assertEqual((t["gdn_copy_ms"], t["actor_step_ms"]), ([], []))

    def test_thinker_role_guard_restores_flag_on_exception(self):
        actor = Mock(_thinker_active=False)
        thinker = object.__new__(dual._Thinker)
        thinker._actor = actor
        thinker._input = Mock()
        thinker.resident_tokens = thinker.next_position = thinker.physical_tokens = 10
        thinker._decode_batch = Mock(return_value="batch")
        seen_flag = []

        def boom(batch):
            seen_flag.append(actor._thinker_active)
            raise RuntimeError("boom")

        thinker.model_runner = Mock()
        thinker.model_runner.forward.side_effect = boom
        with self.assertRaisesRegex(RuntimeError, "boom"):
            thinker.consume(3)
        self.assertEqual(seen_flag, [True])
        self.assertFalse(actor._thinker_active)

    def test_tick_flushes_real_lazy_suffix_after_publish(self):
        clock = _FakeClock(60.0)
        rt, _ = _make_runtime(clock=clock)
        suffix = LazySuffixCache()
        suffix.defer(100, 100, include_last=True)
        rt.actor_state.suffix = suffix
        order = []
        rt.actor_state.flush_suffix.side_effect = lambda: (order.append("flush"), suffix.reset())
        rt.tick(["j"], [0.0], publish=lambda res: order.append("publish"))
        self.assertEqual(order, ["publish", "flush"])

    def test_deadline_overrun_accumulates_real_mid_episode_stall_ms(self):
        clock = _FakeClock(70.0)
        rt, policy = _make_runtime(clock=clock, think_tokens=4, deadline_margin_ms=1.0)
        rt._generation = dual._Generation(policy, 4, fixed_length=True)

        def slow_consume(tok_id):
            clock.advance_ms(12.0)
            return _Scores([0, 9, 1, 0, 10, 0])

        rt.thinker_state.consume = slow_consume
        rt.advance_thinker(deadline_s=clock() + 0.010)
        self.assertAlmostEqual(rt.telemetry()["mid_episode_stall_ms"], 2.0, places=3)

    def test_inject_plan_handles_actor_kv_full_and_opening_excludes_slack_slices(self):
        clock = _FakeClock(80.0)
        rt, _ = _make_runtime(clock=clock, opening_think_tokens=8)
        rt.thinker_state.consume.side_effect = lambda tok: _Scores([0, 0, 9, 0, 0, 0])
        with patch.object(dual, "_copy_gdn", return_value=0.03):
            rt.run_opening_think(["j"], [0.0], "Spell ABC")
        self.assertEqual(rt.telemetry()["slack_slices"], 0)

        rt.actor_state.inject_reasoning_text.side_effect = ValueError("Reasoning injection exceeds Actor KV window")
        res = rt.inject_plan(dual.Plan((1,), "Pick C"), deadline_s=clock() + 0.080)
        self.assertEqual(res, {"injected": False, "reason": "actor_kv_full"})

    def test_dflash_slack_slicing_deadline_yield_and_completion(self):
        clock = _FakeClock(90.0)
        rt, _ = _make_runtime(clock=clock, think_tokens=16, deadline_margin_ms=4.0)
        rt.config = dual.DualRoleConfig(
            "policy", dflash_checkpoint="dflash2", think_tokens=16, dflash_step_budget_ms=14.0
        )
        rt.thinker_state.has_dflash = True
        rt.thinker_state.observe.return_value = 1
        blocks = iter([[1, 1, 1, 1], [1, 1, 2]])

        def step_dflash():
            clock.advance_ms(12.0)
            return next(blocks)

        rt.thinker_state.step_dflash = step_dflash
        with patch.object(dual, "_copy_gdn", return_value=0.05):
            rt.start_replan(["j"], [0.0], prompt="Solve", max_tokens=16)
        deadline1 = clock() + 0.025
        p1 = rt.advance_thinker(deadline_s=deadline1)
        self.assertIsNone(p1)
        self.assertLess(clock(), deadline1)
        self.assertEqual(rt.telemetry()["dflash_steps"], 1)
        self.assertEqual(rt.telemetry()["deadline_yields"], 1)

        p2 = rt.advance_thinker(deadline_s=clock() + 0.050)
        self.assertIsNotNone(p2)
        self.assertEqual(p2.token_ids, (1, 1, 1, 1, 1, 1, 1))
        self.assertEqual(rt.telemetry()["dflash_steps"], 2)
        self.assertEqual(rt.telemetry()["plans_completed"], 1)
        self.assertEqual(rt.telemetry()["mid_episode_stall_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
