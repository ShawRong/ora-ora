# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""DirectActor graph lifecycle and host bookkeeping without CUDA dependencies."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from ora_ora.serving import direct_actor_runtime as runtime


class TestActionGraph(unittest.TestCase):
    def test_precision_modes(self):
        config = runtime.DirectActorConfig("policy")
        self.assertFalse(config.fp8_fp16acc_prefill)
        self.assertEqual(config.environment()["OMNI_GDN_PREFILL_GRAPH_MAX_SEQS"], "1")
        for kwargs in (dict(fast_w8a8_prefill=True),
                       dict(profile="oh-my-gah", fast_w8a8_prefill=True),
                       dict(persistent_action_graph=False), dict(temporal_repeat=False),
                       dict(lazy_suffix=False)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                runtime.DirectActorConfig("policy", fp8_fp16acc_prefill=True, **kwargs)
        approximate = runtime.DirectActorConfig("policy", fp8_fp16acc_prefill=True)
        self.assertFalse(approximate.w8a8)

    def setUp(self):
        self.runner = runtime.DirectActorRunner.__new__(runtime.DirectActorRunner)
        self.runner._closed = False
        self.runner._torch = SimpleNamespace(inference_mode=nullcontext)
        self.runner.verifier = runtime.TemporalRepeatVerifier()
        self.runner.suffix = runtime.LazySuffixCache()
        self.runner.fsq_decoder = Mock()
        self.runner.physical_tokens = 100
        self.runner.turn = 1
        graph = self.graph = runtime._FixedAction.__new__(runtime._FixedAction)
        graph.lib = Mock()
        graph.lib.run.return_value = graph.lib.drop.return_value = 0
        graph.handle = 1
        graph.block = SimpleNamespace(key=(1017, 42))
        graph.stream = Mock()
        graph.host = Mock()
        graph.draft = Mock()
        graph.count = Mock()
        graph.camera = SimpleNamespace(tokens=range(917))

    def test_all_switch_outcomes_have_one_host_wait_and_seven_rows(self):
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

    def test_launch_failure_does_not_advance_turn(self):
        self.graph.lib.run.return_value = 1
        with self.assertRaises(RuntimeError):
            self.graph.run(self.runner, 0)
        self.assertEqual(self.runner.turn, 1)
        self.assertIsNone(self.runner.suffix.pending)
        self.assertIsNone(self.runner.verifier.previous)
        self.graph.close()
        self.graph.close()
        self.graph.lib.drop.assert_called_once_with(1)

    def test_prime_failure_restores_metadata_and_live_state(self):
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

    def test_camera_rejects_changed_layout_and_variable_state(self):
        camera = runtime._Camera.__new__(runtime._Camera)
        camera.shape = (16, 16, 3)
        camera.encoder = Mock()
        camera.state = [0, 0]
        camera.images = [None] * 3
        image = SimpleNamespace(shape=camera.shape, dtype="uint8")
        obs = SimpleNamespace(images=[image] * 2)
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

    def test_replay_requires_same_prefix_stream_layout_and_no_debug(self):
        runner = self.runner
        runner._can_capture = True
        runner.resident_tokens, runner.next_position = 100, 20
        runner._torch.cuda = Mock()
        runner._torch.cuda.current_stream.return_value = 4
        runner._observation = Mock(return_value=SimpleNamespace(proprioception_enabled=True))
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

    def test_fused_awq_scale_and_small_norm_fallback(self):
        layer = Mock()
        norm = layer.post_attention_layernorm
        original = norm.forward
        gate, down = layer.mlp.gate_up_proj, layer.mlp.down_proj
        gate.return_value = ("activation", None)
        down.return_value = ("output", None)
        with patch("ora_ora.kernels.FusedNormQuantNVFP4SM120") as fused:
            fused.gemma.return_value = ("q", "scales", "residual")
            runtime._fuse_layer(layer)
            self.assertIs(norm.forward([1], [2]), original.return_value)
            fused.gemma.assert_not_called()
            x = [1] * 928
            self.assertEqual(norm.forward(x, [2]), (("q", "scales"), "residual"))
            fused.gemma.assert_called_once_with(x, [2], norm.weight, gate.input_scale_inv,
                                                 norm.variance_epsilon)
            self.assertEqual(layer.mlp.forward(x), "output")
            fused.silu_awq.assert_called_once_with("activation", down.pre_quant_scale, down.input_scale_inv)
            down.assert_called_once_with(fused.silu_awq.return_value)

    def test_shared_rows_retain_single_row_reduction_tiles(self):
        import sys

        for n, bn, bk, warps in ((4096, 8, 2048, 8), (12288, 16, 1024, 4), (10240, 16, 1024, 4)):
            method = runtime._RowProjection(Mock(), True)
            x, w = MagicMock(ndim=2, shape=(3, 4096)), MagicMock(shape=(n, 4096))
            x.__len__.return_value = 3
            w.__len__.return_value = n
            layer = Mock(weight=w)
            layer.row_scale.numel.return_value = n
            with patch.dict(sys.modules, torch=Mock()), patch.object(runtime, "_shared_rows") as kernel:
                self.assertIs(method.apply(layer, x), x.new_empty.return_value)
                kernel.return_value.__getitem__.assert_called_once_with((n // bn,))
                kernel.return_value.__getitem__.return_value.assert_called_once_with(
                    x, w, layer.row_scale, x.new_empty.return_value, n, 3, bn, bk, num_warps=warps)
                method.method.apply.assert_not_called()


if __name__ == "__main__":
    unittest.main()
