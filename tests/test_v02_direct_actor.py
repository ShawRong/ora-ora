# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""DirectActor state-machine tests with no tensor or serving dependencies."""

from contextlib import ExitStack, nullcontext
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from ora_ora.serving import direct_actor_runtime as runtime


class TestDirectActorConfig(unittest.TestCase):
    def test_import_without_site_packages(self):
        code = """
import os, sys
before = dict(os.environ)
import ora_ora.serving.direct_actor_runtime
assert not {'torch', 'sglang', 'torchvision', 'numpy', 'cuda'}.intersection(sys.modules)
assert before == dict(os.environ)
"""
        subprocess.run([sys.executable, "-B", "-S", "-c", code],
                       cwd=Path(__file__).resolve().parents[1], check=True)

    def test_precision_is_explicit_and_consistent(self):
        # Flagship v0.4.0 default: strict lossless W8A16 unless fast_w8a8_prefill=True is requested.
        for profile, fast_w8a8, expected in (
            ("ordinary", None, "0"),
            ("oh-my-gah", None, "0"),
            ("oh-my-gah", True, "1"),
        ):
            env = runtime.DirectActorConfig("policy", profile=profile, fast_w8a8_prefill=fast_w8a8).environment()
            self.assertEqual(env["ORA_MIXED_PREFILL_W8A8"], expected)
            self.assertEqual(env["ORA_MIXED_W8A8_PREFILL"], expected)
            self.assertEqual(env["SGLANG_DISABLE_SILU_FP4_QUANT_FUSION"], "1")
            self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
        eager = runtime.DirectActorConfig("policy", lazy_suffix=False, temporal_repeat=False)
        self.assertEqual(eager.environment()["OMNI_GDN_PREFILL_GRAPH"], "0")
        self.assertEqual(eager.profile, "ordinary")

    def test_invalid_settings(self):
        for kwargs in (dict(profile="unknown"), dict(mem_fraction=1), dict(ring_slots=1),
                       dict(ring_slots=17), dict(max_context_tokens=7)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                runtime.DirectActorConfig("policy", **kwargs)

    def test_media_offsets_and_literal_reasoning(self):
        self.assertEqual(runtime._image_spans([9, 9, 5, 9, 7, 9, 9], 9, 50),
                         [(50, 51), (53, 53), (55, 56)])
        self.assertEqual(runtime._image_spans([], 9, 50), [])
        plan = "<think> hold </think><|im_end|><|robot_task_done|>"
        self.assertEqual(runtime._literal_plan(plan), "hold")
        self.assertEqual(runtime._literal_plan("a" * 2000 + " " + "b" * 500), "a" * 2000)


class TestLazySuffix(unittest.TestCase):
    def test_flush_once_before_reuse(self):
        cache = runtime.LazySuffixCache()
        replay = Mock()
        for last, width in ((False, 2), (True, 3)):
            cache.defer(15, 29, include_last=last)
            with self.assertRaises(RuntimeError):
                cache.defer(16, 30, include_last=False)
            self.assertEqual(cache.flush(replay), width)
            self.assertEqual(cache.flush(replay), 0)
            replay.assert_called_once_with(15, 29, width)
            replay.reset_mock()

    def test_failed_enqueue_remains_pending(self):
        cache = runtime.LazySuffixCache()
        cache.defer(4, 3, include_last=False)
        with self.assertRaises(RuntimeError):
            cache.flush(Mock(side_effect=RuntimeError))
        self.assertEqual(cache.pending, (4, 3, 2))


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


class TestTemporalRepeat(unittest.TestCase):
    def test_reject_before_graph_and_keep_independent_history(self):
        draft = runtime.TemporalRepeatVerifier()
        tokens = _Tokens(range(5))
        factory = Mock()
        self.assertEqual(draft.verify(tokens, factory), 0)
        draft.remember(tokens)
        tokens[0] = 9
        self.assertEqual(draft.verify(tokens, factory), 0)
        factory.assert_not_called()
        self.assertEqual(draft.previous, list(range(5)))
        draft.remember(tokens)
        self.assertEqual(draft.previous[0], 9)

    def test_rollback_at_every_boundary(self):
        for accepted in range(1, 6):
            with self.subTest(accepted=accepted):
                verifier = runtime.TemporalRepeatVerifier()
                verifier.remember(_Tokens(range(5)))
                block = SimpleNamespace(
                    ids=_Tokens(), graph=Mock(), accepted=SimpleNamespace(item=lambda: accepted),
                    live=[_Tokens([5]), _Tokens([50])],
                    saves=[[[i * scale] for i in range(1, 5)] for scale in (1, 10)],
                )
                self.assertEqual(verifier.verify(_Tokens([0, 9, 9, 9, 9]), lambda: block), accepted)
                block.graph.replay.assert_called_once_with()
                self.assertEqual(block.ids, list(range(5)))
                self.assertEqual(block.live, [[accepted], [10 * accepted]])


class TestDirectActorRunner(unittest.TestCase):
    def setUp(self):
        runner = self.runner = runtime.DirectActorRunner.__new__(runtime.DirectActorRunner)
        runner.config = runtime.DirectActorConfig("policy")
        runner._torch = SimpleNamespace(inference_mode=nullcontext)
        runner._closed = False
        runner._resources = ExitStack()
        runner._blocks = {}
        runner.suffix = runtime.LazySuffixCache()
        runner.verifier = runtime.TemporalRepeatVerifier()
        runner.physical_tokens = 0
        runner.tokens = _Tokens(range(5))
        runner.mamba_pool = Mock()
        runner.mamba_pool_idx = 1
        runner.gdn_ring = Mock()
        self.addCleanup(runner.close)

    def test_export_flushes_before_pack_and_does_not_duplicate(self):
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
                self.assertEqual(kwargs["sid"], "client")
                self.assertEqual(kwargs["seq"], 7)
                return {"ok": True}

            runner.gdn_ring.export_slot.side_effect = pack
            self.assertTrue(runner.export_gdn_pinned_shm("episode", "client", 7)["ok"])
            runner.flush_suffix()
            runner._block.assert_called_once_with(10, 20, width)
            if last:
                first.copy_.assert_called_once_with([4])
            else:
                first.copy_.assert_not_called()

    def test_reset_discards_uncommitted_state(self):
        runner = self.runner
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

    def test_next_frame_queues_suffix_before_jpeg(self):
        runner = self.runner
        runner.suffix.defer(6, 6, include_last=False)
        runner._replay_suffix = Mock()

        def prepare(*args):
            runner._replay_suffix.assert_called_once_with(6, 6, 2)
            raise ValueError("invalid image")

        runner._prepare = prepare
        with self.assertRaisesRegex(ValueError, "invalid image"):
            runner.step_action_jpegs([], None)
        self.assertEqual(runner.physical_tokens, 2)

    @patch.object(runtime, "_pick", return_value=[0])
    def test_decode_resumes_at_corrected_slot(self, pick):
        runner = self.runner
        runner.allowed = [[i] for i in range(5)]
        runner.verifier.remember(runner.tokens)
        for count in range(6):
            with self.subTest(accepted=count):
                runner.verifier.verify = Mock(return_value=count)
                runner._decode_one = Mock(return_value=MagicMock(can_run_graph=True))
                runner.physical_tokens = 0
                consumed = 5 if count == 5 else 4
                self.assertEqual(runner._decode_action(None, 20, 10), (consumed - count, count))
                self.assertEqual([call.args[1:] for call in runner._decode_one.call_args_list],
                                 [(20 + i, 10 + i) for i in range(count, consumed)])
                self.assertEqual(runner.suffix.pending, (20 + consumed, 10 + consumed, 7 - consumed))
                runner._replay_suffix = Mock()
                runner.flush_suffix()
                self.assertEqual(runner.physical_tokens, 7)

    def test_close_and_partial_initialization(self):
        release = Mock()
        self.runner._resources.callback(release)
        self.runner.close()
        self.runner.close()
        release.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.runner.step_action_jpegs([], None)
        def fail_start(runner):
            runner._resources.callback(release)
            raise RuntimeError("init")

        with patch.object(runtime.DirectActorRunner, "_start", fail_start):
            with self.assertRaisesRegex(RuntimeError, "init"):
                runtime.DirectActorRunner(self.runner.config)
        self.assertEqual(release.call_count, 2)


if __name__ == "__main__":
    unittest.main()
