# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for single-worker allocation, GDN transfer and cooperative decode."""

from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ora_ora.serving import single_gpu_dual_role as dual

ROOT = Path(__file__).resolve().parents[1]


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

    def test_shared_worker(self):
        path = ROOT / "configs/single_gpu_shared_1plus1_nvfp4.yaml"
        with patch.dict("os.environ", ORA_MODEL_DIR="weights"):
            config = dual.DualRoleConfig.from_yaml(path)
        actor = config.actor_config()
        self.assertEqual(actor.checkpoint, "weights/policy-nvfp4")
        self.assertFalse(actor.enable_gdn_ring)
        self.assertFalse(actor.persistent_action_graph)
        self.assertEqual(actor.environment()["ORA_ACTION_HEAD_ALL_STEPS"], "0")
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
        for args in (dict(think_tokens=0), dict(tokens_per_yield=9), dict(tokens_per_yield=1.5),
                     dict(actor_context_tokens=7), dict(thinker_context_tokens=4095),
                     dict(think_tokens=24575), dict(mem_fraction_static=1)):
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


class Scores(list):
    def __getitem__(self, key):
        result = super().__getitem__(key)
        return Scores(result) if isinstance(key, slice) else result

    def argmax(self):
        return SimpleNamespace(item=lambda: self.index(max(self)))


class ScheduleTests(unittest.TestCase):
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
            return Scores([0, 1, 2, 0, 3, 10])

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
        consume = Mock(return_value=Scores([0, 1, 2, 0, 3]))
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
        rt.thinker_state.consume.return_value = Scores([0, 1, 0, 0, 0])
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


if __name__ == "__main__":
    unittest.main()
