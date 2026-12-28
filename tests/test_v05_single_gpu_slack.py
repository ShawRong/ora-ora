# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for v0.5 Single-GPU Slack-Interleaved 1+1 runtime."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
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
    # Token map: 0=\n, 1=word, 2=<|im_end|>, 3=<think>, 4=terminal_b, 5=</think>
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


class ConfigDefaultsTests(unittest.TestCase):
    def test_v05_strict_w8a16_defaults_and_yaml(self):
        cfg = dual.DualRoleConfig("policy")
        self.assertFalse(cfg.fast_w8a8_prefill)
        self.assertEqual(cfg.action_top_k, 25)
        self.assertTrue(cfg.target_rooted_verify)
        self.assertFalse(cfg.persistent_action_graph)
        self.assertFalse(cfg.prefix_invariant_graph)
        self.assertEqual(cfg.think_tokens, 128)
        self.assertEqual(cfg.opening_think_tokens, 512)

        actor = cfg.actor_config()
        self.assertFalse(actor.w8a8)
        self.assertEqual(actor.action_top_k, 25)
        self.assertTrue(actor.target_rooted_verify)
        self.assertEqual(actor.environment()["ORA_MIXED_PREFILL_W8A8"], "0")
        self.assertEqual(actor.environment()["ORA_ACTION_HEAD_ALL_STEPS"], "0")
        self.assertEqual(actor.environment()["ORA_TARGET_ROOTED_VERIFY"], "1")
        self.assertEqual(actor.environment()["ORA_ACTION_TOP_K"], "25")

        yaml_path = ROOT / "configs/single_gpu_shared_1plus1_nvfp4.yaml"
        with patch.dict("os.environ", ORA_MODEL_DIR="weights"):
            from_yaml = dual.DualRoleConfig.from_yaml(yaml_path)
        self.assertFalse(from_yaml.fast_w8a8_prefill)
        self.assertEqual(from_yaml.action_top_k, 25)
        self.assertTrue(from_yaml.target_rooted_verify)
        self.assertEqual(from_yaml.think_tokens, 128)
        self.assertEqual(from_yaml.opening_think_tokens, 512)

    def test_invalid_new_config_values(self):
        for bad in (
            dict(opening_think_tokens=0),
            dict(opening_think_tokens=1.5),
            dict(fast_w8a8_prefill="yes"),
            dict(stop_on_close_think=1),
            dict(deadline_margin_ms=-1.0),
            dict(prefill_budget_ms=float("inf")),
            dict(inject_text_budget_ms=True),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                dual.DualRoleConfig("policy", **bad)


class DeadlineSlackTests(unittest.TestCase):
    def test_deadline_aware_slicing_stops_before_deadline(self):
        clock = _FakeClock(10.0)
        rt, policy = _make_runtime(clock=clock, think_tokens=10, deadline_margin_ms=5.0)
        rt._generation = dual._Generation(policy, 10, fixed_length=True)

        consumed = []

        def consume(tok_id):
            consumed.append(tok_id)
            clock.advance_ms(4.0)  # 4 ms per decode token
            return _Scores([0, 9, 1, 0, 10, 0])  # picks token 1 (4 is terminal_b masked)

        rt.thinker_state.consume = consume

        # 24 ms slack minus 5 ms margin -> stops at 20 ms (5 tokens), strictly BEFORE deadline!
        deadline = clock() + 0.024
        plan = rt.advance_thinker(deadline_s=deadline)
        self.assertIsNone(plan)
        self.assertLess(clock(), deadline)
        self.assertEqual(len(consumed), 5)
        t = rt.telemetry()
        self.assertEqual(t["slack_slices"], 1)
        self.assertEqual(t["deadline_yields"], 1)
        self.assertEqual(t["mid_episode_stall_ms"], 0.0)

        # Give a generous 100 ms slack window -> finishes remaining tokens + terminators
        deadline2 = clock() + 0.100
        plan2 = rt.advance_thinker(deadline_s=deadline2)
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
            return _Scores([0, 1, 5, 0, 9, 0])  # immediately picks stop_token_id=2

        rt.thinker_state.observe.side_effect = observe
        rt.thinker_state.consume.side_effect = consume

        # Queue replan: must NOT touch GPU yet
        rt.queue_replan(["jpg"], [0.0], prompt=None, max_tokens=4)
        self.assertTrue(rt.replan_queued)
        self.assertFalse(rt.thinking)
        self.assertEqual(events, [])

        # Duplicate queue must fail
        with self.assertRaises(RuntimeError):
            rt.queue_replan(["jpg"], [0.0])

        # Tight slack (15 ms < 25 ms prefill_budget_ms): must defer without starting prefill
        with patch.object(dual, "_copy_gdn", return_value=0.05) as copy_gdn:
            plan = rt.advance_thinker(deadline_s=clock() + 0.015)
            self.assertIsNone(plan)
            self.assertTrue(rt.replan_queued)
            copy_gdn.assert_not_called()
            self.assertEqual(rt.telemetry()["deadline_yields"], 1)

        # Next tick with 80 ms slack: publishes action first, then prefills + decodes in slack!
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
        rt, policy = _make_runtime(clock=clock, stop_on_close_think=True, think_tokens=32)
        gen = dual._Generation(policy, 32, fixed_length=False, stop_on_close_think=True)
        # Emit token 1, then </think>=5 -> should append stop_token_id=2, newline=0 and finish cleanly
        seq = iter([
            _Scores([0, 9, 0, 0, 0, 0]),  # picks 1
            _Scores([0, 0, 0, 0, 0, 9]),  # picks 5 (</think>)
        ])
        consumed = []

        def consume(tok_id):
            consumed.append(tok_id)
            try:
                return next(seq)
            except StopIteration:
                return _Scores([0, 0, 0, 0, 0, 0])

        plan = gen.advance(consume, 10)
        self.assertIsNotNone(plan)
        self.assertEqual(consumed, [3, 1, 5, 2, 0])
        self.assertEqual(plan.token_ids, (1, 5))
        self.assertEqual(plan.text, "t1")

    def test_inject_plan_text_only_fresh_obs_fallback_and_deadline_defer(self):
        clock = _FakeClock(40.0)
        rt, _ = _make_runtime(clock=clock, actor_context_tokens=4096)

        # Empty plan skipped cleanly
        empty_res = rt.inject_plan(dual.Plan((), "<think></think>"))
        self.assertEqual(empty_res, {"injected": False, "reason": "empty_plan"})

        # Deadline too close for text_only (< 18 ms) -> defers cleanly
        deferred = rt.inject_plan(dual.Plan((1,), "Pick block A"), deadline_s=clock() + 0.010)
        self.assertIsNone(deferred)
        self.assertEqual(rt.telemetry()["deadline_yields"], 1)

        # Text-only injection succeeds when jpegs=None
        res_txt = rt.inject_plan(dual.Plan((1,), "Pick block A"), deadline_s=clock() + 0.050)
        self.assertTrue(res_txt["injected"])
        self.assertEqual(res_txt["mode"], "text_only")
        rt.actor_state.inject_reasoning_text.assert_called_once()

        # Fresh-obs injection when actor has ample KV headroom
        rt.actor_state.resident_tokens = 1100
        res_fresh = rt.inject_plan(
            dual.Plan((1,), "Place block B"),
            jpegs=["j"],
            state=[0.0],
            deadline_s=clock() + 0.080,
        )
        self.assertTrue(res_fresh["injected"])
        self.assertEqual(res_fresh["mode"], "fresh_obs")
        rt.actor_state.prefill_opening.assert_called_once()

        # Near actor_context_tokens -> automatically falls back to text_only instead of overflowing!
        rt.actor_state.resident_tokens = 3200
        res_fb = rt.inject_plan(
            dual.Plan((1,), "Place block C"),
            jpegs=["j"],
            state=[0.0],
            deadline_s=clock() + 0.080,
        )
        self.assertTrue(res_fb["injected"])
        self.assertEqual(res_fb["mode"], "text_only")
        self.assertEqual(rt.telemetry()["plans_injected"], 3)

    def test_run_opening_think_and_reset_telemetry(self):
        clock = _FakeClock(50.0)
        rt, _ = _make_runtime(clock=clock, opening_think_tokens=64)
        # Produce 3 tokens then stop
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
        self.assertEqual(t["plans_completed"], 0)
        self.assertEqual(t["plans_injected"], 0)
        self.assertEqual(t["gdn_copy_ms"], [])
        self.assertEqual(t["actor_step_ms"], [])

    def test_thinker_role_guard_restores_flag_on_exception(self):
        actor = Mock(_thinker_active=False)
        thinker = object.__new__(dual._Thinker)
        thinker._actor = actor
        thinker._input = Mock()
        thinker.resident_tokens = 10
        thinker.next_position = 10
        thinker.physical_tokens = 10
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
            clock.advance_ms(12.0)  # exceeds 10 ms deadline by 2 ms
            return _Scores([0, 9, 1, 0, 10, 0])

        rt.thinker_state.consume = slow_consume
        deadline = clock() + 0.010
        rt.advance_thinker(deadline_s=deadline)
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
        rt, policy = _make_runtime(clock=clock, think_tokens=16, deadline_margin_ms=4.0)
        rt.config = dual.DualRoleConfig(
            "policy", dflash_checkpoint="dflash2", think_tokens=16, dflash_step_budget_ms=14.0
        )
        rt.thinker_state.has_dflash = True
        rt.thinker_state.observe.return_value = 1
        blocks = iter([[1, 1, 1, 1], [1, 1, 2]])  # 4 tokens then 2 tokens + stop=2

        def step_dflash():
            clock.advance_ms(12.0)
            return next(blocks)

        rt.thinker_state.step_dflash = step_dflash
        with patch.object(dual, "_copy_gdn", return_value=0.05):
            rt.start_replan(["j"], [0.0], prompt="Solve", max_tokens=16)
        # 25 ms slack minus 14 ms dflash_step_budget -> executes 1 block (12 ms), then yields!
        deadline1 = clock() + 0.025
        p1 = rt.advance_thinker(deadline_s=deadline1)
        self.assertIsNone(p1)
        self.assertLess(clock(), deadline1)
        self.assertEqual(rt.telemetry()["dflash_steps"], 1)
        self.assertEqual(rt.telemetry()["deadline_yields"], 1)

        # Next slack slice finishes on stop_token_id=2
        p2 = rt.advance_thinker(deadline_s=clock() + 0.050)
        self.assertIsNotNone(p2)
        self.assertEqual(p2.token_ids, (1, 1, 1, 1, 1, 1, 1))
        self.assertEqual(rt.telemetry()["dflash_steps"], 2)
        self.assertEqual(rt.telemetry()["plans_completed"], 1)
        self.assertEqual(rt.telemetry()["mid_episode_stall_ms"], 0.0)

        with self.assertRaises(ValueError):
            dual.DualRoleConfig("policy", dflash_checkpoint="   ")


if __name__ == "__main__":
    unittest.main()
