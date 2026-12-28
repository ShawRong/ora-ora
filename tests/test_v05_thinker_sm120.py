# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU-only SGLang Thinker dispatch and launch-plan contracts."""

from __future__ import annotations

from copy import copy
from importlib import import_module
from math import prod
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import NamedTuple
import unittest
from unittest.mock import Mock, patch

from ora_ora.cli import _merge_role_env
from ora_ora.config import ThinkerConfig, load_deployment_config
from ora_ora.serving import overlay_hooks, sm120_static_dispatch as dispatch
from ora_ora.serving.thinker_sm120 import get_thinker_sm120_stats

FLAG = "ORA_THINKER_SM120_KERNELS"
DUAL = "ORA_THINKER_DUAL_ROW_FP4"
MIXED = "ora_sglang_mixed.models"
NVFP4 = "ora_sglang_mixed.nvfp4"
MODEL_OPT = "sglang.srt.layers.quantization.modelopt_quant"
VISION = "sglang.srt.models.qwen3_vl"


class Device(NamedTuple):
    index: int
    type: str = "cuda"


# Metadata only. No storage, CUDA runtime, compiler, or model is needed.
class Tensor:
    def __init__(self, *shape, dtype="bf16", device=0, contiguous=True):
        self.shape, self.dtype, self._contiguous = shape, dtype, contiguous
        self.device = Device(device) if device is not None else None
        self.is_cuda = device is not None
        self.address = 256
        self._version = 0

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        return prod(self.shape)

    @property
    def nbytes(self):
        return self.numel() * (2 if self.dtype == "bf16" else 4)

    def is_contiguous(self):
        return self._contiguous

    def is_inference(self):
        return False

    def data_ptr(self):
        return self.address

    def view(self, *shape):
        out = copy(self)
        known = prod(v for v in shape if v != -1)
        out.shape = tuple(self.numel() // known if v == -1 else v for v in shape)
        return out

    reshape = view

    def t(self):
        out = copy(self)
        out.shape, out._contiguous = self.shape[::-1], not self._contiguous
        return out

    T = property(t)

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, _ = key.indices(self.shape[0])
            out = copy(self)
            out.shape = (max(0, stop - start), *self.shape[1:])
            return out
        return copy(self)

    def clone(self):
        return copy(self)

    def copy_(self, other):
        self.source = other
        return self

    def contiguous(self):
        out = copy(self)
        out._contiguous = True
        return out


def _row_layer(n=12288, k=4096):
    return NS(weight=Tensor(n, k, dtype="fp8"), row_scale=Tensor(n, 1, dtype="fp32"))


def _packed(m, n=24576, k=4096):
    return (Tensor(m, k // 2, dtype="u8"), Tensor(n, k // 2, dtype="u8").T,
            Tensor((m + 127) // 128 * 128, k // 16, dtype="u8"), Tensor(n, k // 16, dtype="fp8").T,
            Tensor(dtype="fp32"), "bf16", n)


class TestThinkerSM120(unittest.TestCase):
    def setUp(self):
        self.cuda = NS(current_device=lambda: 0, get_device_capability=Mock(return_value=(12, 0)),
                       is_current_stream_capturing=Mock(return_value=False),
                       current_stream=Mock(return_value=NS(cuda_stream=7)))
        torch = NS(bfloat16="bf16", float32="fp32", float8_e4m3fn="fp8", uint8="u8", cuda=self.cuda,
                   cat=lambda seq, dim=0: Tensor(sum(t.shape[0] for t in seq), *seq[0].shape[1:]),
                   compiler=NS(is_compiling=Mock(return_value=False)), is_autocast_enabled=lambda: False)
        self.orig_row = Mock(return_value=object())
        self.orig_vision = Mock(return_value=object())
        self.orig_gemm = Mock(return_value=object())
        self.orig_draft_fwd = Mock(return_value=object())
        self.fp4_quantize = Mock(side_effect=lambda rows, scale, **kw: (
            Tensor(rows.shape[0], rows.shape[1] // 2, dtype="u8"),
            Tensor(((rows.shape[0] + 127) // 128) * 128, rows.shape[1] // 16, dtype="u8"),
        ))
        self.mixed = NS(TargetRowMethod=type("TargetRowMethod", (), {"apply": self.orig_row}))
        self.nvfp4 = NS(
            PackedLinear=type("PackedLinear", (), {"forward": self.orig_draft_fwd}),
            fp4_quantize=self.fp4_quantize,
        )
        self.vision = NS(Qwen3VLMoeVisionModel=type("Qwen3VLMoeVisionModel", (), {"forward": self.orig_vision}))
        self.backend = Mock(return_value="cutlass")
        self.moq = NS(fp4_gemm=self.orig_gemm,
                      get_fp4_gemm_runner_backend=lambda: NS(get_flashinfer_backend=self.backend))
        self.modules = {MIXED: self.mixed, NVFP4: self.nvfp4, MODEL_OPT: self.moq, VISION: self.vision}
        self.enterContext(patch.dict(vars(import_module("ora_ora.kernels"))))
        self.enterContext(patch.dict(sys.modules, {"torch": torch, **self.modules}))
        self.enterContext(patch.dict(os.environ, {FLAG: "1"}, clear=True))
        self.w8decode = self.kernel("w8a16_decode_sm120", "w8a16_decode_sm120")
        self.w8prefill = self.kernel("w8a16_prefill_sm120", "w8a16_prefill_linear_sm120")
        self.w4decode = self.kernel("w4a4_decode_sm120", "w4a4_decode_mm_fp4_sm120")
        self.w4prefill = self.kernel("w4a4_prefill_sm120", "w4a4_prefill_sm120")
        self.vit = self.kernel("vit_w16a16_sm120", "VitW16A16SM120Engine")

    def kernel(self, name, fn):
        mod = import_module("ora_ora.kernels." + name)
        return self.enterContext(patch.object(mod, fn, return_value=object()))

    def install(self, **flags):
        os.environ.update(flags)

        def register(name, hook):
            if name in self.modules:
                hook(self.modules[name])

        with patch.object(overlay_hooks, "register_post_import_patch", side_effect=register):
            overlay_hooks._install_opt_kernel_hooks()
        self.row = self.mixed.TargetRowMethod()

    def test_default_off_and_explicit_zero_leave_methods_untouched(self):
        os.environ.pop(FLAG)
        for flags in ({}, {FLAG: "0"}):
            self.install(**flags)
            self.assertIs(self.row.apply, self.orig_row)
            self.assertIs(self.moq.fp4_gemm, self.orig_gemm)
            self.assertIs(self.vision.Qwen3VLMoeVisionModel.forward, self.orig_vision)
            self.assertFalse(any(get_thinker_sm120_stats().values()))

    def test_w8a16_all_decode_verify_and_prefill_shapes(self):
        self.install(ORA_OPT_KERNELS="1", ORA_FP8_DUAL_PASS="1")
        self.install()
        before = get_thinker_sm120_stats(self.mixed)
        for n in (64, 4096, 10240, 12288):
            layer = _row_layer(n)
            layer.row_scale = layer.row_scale.view(-1)
            for m in (*range(1, 9), 16, 64, 256, 917, 1281):
                with self.subTest(m=m, n=n):
                    x = Tensor(m, 4096)
                    if m <= 8:
                        self.assertIs(self.row.apply(layer, x), self.w8decode.return_value)
                        args = self.w8decode.call_args.args
                        self.assertEqual(args[:2], (x, layer.weight))
                        self.assertEqual(args[2].shape, (n,))
                        self.assertEqual(args[2].data_ptr(), layer.row_scale.data_ptr())
                    elif m >= 512 and n >= 8192:
                        self.assertIs(self.row.apply(layer, x), self.w8prefill.return_value)
                        args = self.w8prefill.call_args.args
                        self.assertEqual(args[:2], (x, layer.weight))
                    elif 9 <= m <= 16 and n <= 256:
                        # Small-N M=16 splits into two M=8 w8a16_decode calls via torch.cat.
                        continue
                    else:
                        self.assertIs(self.row.apply(layer, x), self.orig_row.return_value)
        self.assertFalse(any(before.values()))
        stats = get_thinker_sm120_stats()
        self.assertEqual((stats["w8a16_decode_hits"], stats["w8a16_prefill_hits"]), (32, 4))
        self.assertEqual(stats["errors"], 0)

    def test_w8a16_preserves_leading_dimensions(self):
        self.install()
        layer = _row_layer(n=12288)
        for shape, kernel in (((2, 4, 4096), self.w8decode), ((2, 256, 4096), self.w8prefill)):
            x = Tensor(*shape)
            self.assertIs(self.row.apply(layer, x), kernel.return_value)
            self.assertIs(kernel.call_args.args[0], x)

    def test_w8a16_small_n_m16_split_decode(self):
        self.install()
        self.w8decode.side_effect = lambda x, w, s: Tensor(x.shape[0], w.shape[0])
        layer = _row_layer(n=64, k=4096)
        out = self.row.apply(layer, Tensor(16, 4096))
        self.assertEqual(out.shape, (16, 64))
        self.assertEqual(self.w8decode.call_count, 2)
        self.assertEqual([c.args[0].shape for c in self.w8decode.call_args_list], [(8, 4096), (8, 4096)])
        self.assertEqual(get_thinker_sm120_stats(self.mixed)["w8a16_decode_hits"], 1)

    def test_draft_packed_linear_w4a4_m16_dispatch(self):
        self.install()
        self.w4decode.side_effect = lambda a, b, *rest, **kw: Tensor(a.shape[0], b.shape[0])
        draft = self.nvfp4.PackedLinear()
        draft.packed = Tensor(12288, 2048, dtype="u8")
        draft.weight_scales = Tensor(12288, 256, dtype="u8")
        draft.alpha = Tensor(dtype="fp32")
        draft.input_quant = Tensor(dtype="fp32")

        # Cold capture falls back cleanly
        self.cuda.is_current_stream_capturing.return_value = True
        self.assertIs(draft.forward(Tensor(16, 4096)), self.orig_draft_fwd.return_value)
        self.cuda.is_current_stream_capturing.return_value = False

        # Eager M=16 hits w4a4_decode with b_is_transposed=False and warms capture
        out = draft.forward(Tensor(1, 16, 4096))
        self.assertEqual(out.shape, (1, 16, 12288))
        self.assertEqual(self.w4decode.call_args.kwargs, {"b_is_transposed": False})

        # Warm capture hits w4a4_decode directly
        self.cuda.is_current_stream_capturing.return_value = True
        out_cap = draft.forward(Tensor(16, 4096))
        self.assertEqual(out_cap.shape, (16, 12288))
        self.cuda.is_current_stream_capturing.return_value = False

        # M=17 falls back to original PackedLinear.forward
        self.assertIs(draft.forward(Tensor(17, 4096)), self.orig_draft_fwd.return_value)
        stats = get_thinker_sm120_stats(self.nvfp4)
        self.assertEqual((stats["w4a4_decode_hits"], stats["fallbacks"], stats["errors"]), (2, 2, 0))

    def test_w8a16_falls_back_to_original_without_approximate_dispatch(self):
        self.install(ORA_OPT_KERNELS="1", ORA_FP8_DUAL_PASS="1")
        layer, x = _row_layer(n=12288), Tensor(917, 4096)
        for bad in (Tensor(0, 4096), Tensor(9, 4096), Tensor(16, 4096), Tensor(64, 4096),
                    Tensor(917, 4096, dtype="fp16"), Tensor(917, 4096, contiguous=False),
                    Tensor(8, 4096, device=None), Tensor(4, 2048)):
            self.assertIs(self.row.apply(layer, bad), self.orig_row.return_value)
        for bad in (_row_layer(n=12288, k=4095), NS(weight=layer.weight, row_scale=Tensor(1, dtype="fp32")),
                    NS(weight=Tensor(12288, 4096), row_scale=layer.row_scale),
                    NS(weight=layer.weight, row_scale=Tensor(12288))):
            self.assertIs(self.row.apply(bad, x), self.orig_row.return_value)
        self.assertIs(self.row.apply(_row_layer(n=12288, k=4095), Tensor(917, 4095)), self.orig_row.return_value)
        bias = object()
        self.assertIs(self.row.apply(layer, x, bias=bias), self.orig_row.return_value)
        self.orig_row.assert_called_with(self.row, layer, x, bias=bias)
        self.cuda.get_device_capability.return_value = (9, 0)
        self.assertIs(self.row.apply(layer, x), self.orig_row.return_value)
        self.w8decode.assert_not_called()
        self.w8prefill.assert_not_called()
        self.assertEqual(get_thinker_sm120_stats()["fallbacks"], self.orig_row.call_count)

    def test_w8a16_failure_does_not_count_a_hit_or_swallow_original_error(self):
        self.install()
        self.w8decode.side_effect = RuntimeError("extension unavailable")
        self.orig_row.side_effect = ValueError("original")
        with self.assertRaisesRegex(ValueError, "original"):
            self.row.apply(_row_layer(), Tensor(1, 4096))
        self.orig_row.assert_called_once()
        stats = get_thinker_sm120_stats()
        self.assertEqual((stats["w8a16_decode_hits"], stats["fallbacks"], stats["errors"]), (0, 1, 1))

    def test_w8a8_profile_keeps_existing_prefill_and_decode_policy(self):
        quant = Mock(return_value=(object(), object()))
        gemm = Mock(return_value=Tensor(917, 12288))
        self.install(ORA_OPT_KERNELS="1", ORA_MIXED_PREFILL_W8A8="1")
        with patch.dict(sys.modules, {
            "sglang.kernels.ops.gemm": NS(fp8_scaled_mm=gemm),
            "sglang.kernels.ops.quantization.fp8_kernel": NS(sglang_per_token_quant_fp8=quant),
        }):
            self.assertEqual(self.row.apply(_row_layer(), Tensor(917, 4096)).shape, (917, 12288))
            self.assertIs(self.row.apply(_row_layer(), Tensor(1, 4096)), self.orig_row.return_value)
        quant.assert_called_once()
        gemm.assert_called_once()
        self.w8decode.assert_not_called()
        self.w8prefill.assert_not_called()

    def test_w4a4_preserves_transposed_weights_and_swizzled_scales(self):
        self.install(ORA_OPT_KERNELS="1")
        for n, k in ((24576, 4096), (4096, 12288)):
            for m in (*range(1, 9), 9, 12, 16, 64, 917):
                args = _packed(m, n, k)
                with self.subTest(m=m, n=n, k=k):
                    if m <= 16:
                        self.assertIs(self.moq.fp4_gemm(*args), self.w4decode.return_value)
                        self.w4decode.assert_called_with(*args[:5], b_is_transposed=True)
                    else:
                        self.assertIs(self.moq.fp4_gemm(*args, "w4a4"), self.w4prefill.return_value)
                        self.w4prefill.assert_called_with(*args[:5], out_dtype="bf16")
        stats = get_thinker_sm120_stats(self.moq)
        self.assertEqual((stats["w4a4_decode_hits"], stats["w4a4_prefill_hits"]), (22, 4))
        self.orig_gemm.assert_not_called()

    def test_w4a4_shape_boundaries_quant_mode_and_backend(self):
        self.install()
        for args in (_packed(0), _packed(17), _packed(32), _packed(63), _packed(1, n=64),
                     _packed(2, k=128), _packed(917, n=128), _packed(917, k=192),
                     (*_packed(1), "w4a16"), (*_packed(1)[:5], "fp16", 24576)):
            self.assertIs(self.moq.fp4_gemm(*args), self.orig_gemm.return_value)
            self.orig_gemm.assert_called_with(*args)
        self.backend.return_value = "trtllm"
        self.assertIs(self.moq.fp4_gemm(*_packed(1)), self.orig_gemm.return_value)
        self.w4decode.assert_not_called()
        self.w4prefill.assert_not_called()
        self.backend.return_value = "cutlass"
        self.assertIs(self.moq.fp4_gemm(*_packed(1, n=128, k=64)), self.w4decode.return_value)
        self.assertIs(self.moq.fp4_gemm(*_packed(2, n=128, k=256)), self.w4decode.return_value)

    def test_w4a4_wrong_layout_device_alignment_and_scale_format(self):
        self.install()
        for m in (1, 917):
            args = _packed(m)
            for pos, bad in ((0, Tensor(m, 2048)), (1, args[1].T), (1, Tensor(2048, 24576, dtype="u8")),
                             (2, None), (2, Tensor(m, 256, dtype="fp8")), (3, args[3].T),
                             (3, Tensor(24576, 256, dtype="fp32").T), (4, Tensor(2, dtype="fp32")),
                             (4, Tensor(1, dtype="fp32", device=1)), (4, Tensor(1))):
                changed = list(args)
                changed[pos] = bad
                self.assertIs(self.moq.fp4_gemm(*changed), self.orig_gemm.return_value)
            args[2].address += 1
            self.assertIs(self.moq.fp4_gemm(*args), self.orig_gemm.return_value)
        self.w4decode.assert_not_called()
        self.w4prefill.assert_not_called()

    def test_w4a4_keyword_calls_and_exception_fallback_once(self):
        self.install()
        names = ("input", "weight", "input_sf", "weight_sf", "alpha", "out_dtype", "out_features")
        for m, kernel in ((5, self.w4decode), (917, self.w4prefill)):
            kwargs = dict(zip(names, _packed(m)))
            kernel.side_effect = [RuntimeError("unsupported"), None, kernel.return_value]
            for _ in range(2):
                self.assertIs(self.moq.fp4_gemm(**kwargs), self.orig_gemm.return_value)
                self.orig_gemm.assert_called_with(**kwargs)
            self.assertIs(self.moq.fp4_gemm(**kwargs), kernel.return_value)
        self.assertEqual(self.orig_gemm.call_count, 4)
        stats = get_thinker_sm120_stats()
        self.assertEqual((stats["fallbacks"], stats["errors"]), (4, 2))
        self.assertEqual((stats["w4a4_decode_hits"], stats["w4a4_prefill_hits"]), (1, 1))

    def test_compilation_and_noncurrent_device_use_original_methods(self):
        self.install()
        model, x, grid = self.visual()
        for compiling, device in ((True, 0), (False, 1)):
            sys.modules["torch"].compiler.is_compiling.return_value = compiling
            with patch.object(self.cuda, "current_device", return_value=device):
                self.assertIs(self.row.apply(_row_layer(), Tensor(16, 4096)), self.orig_row.return_value)
                self.assertIs(self.moq.fp4_gemm(*_packed(1)), self.orig_gemm.return_value)
                self.assertIs(model.forward(x, grid), self.orig_vision.return_value)
        self.w8prefill.assert_not_called()
        self.w4decode.assert_not_called()
        self.vit.assert_not_called()
        self.assertEqual(get_thinker_sm120_stats()["errors"], 0)

    def test_cold_capture_never_builds_and_warm_capture_uses_prepared_variants(self):
        self.install()
        self.cuda.is_current_stream_capturing.return_value = True
        layer, x = _row_layer(), Tensor(5, 4096)
        self.assertIs(self.row.apply(layer, x), self.orig_row.return_value)
        self.assertIs(self.row.apply(layer, Tensor(16, 4096)), self.orig_row.return_value)
        for m in (1, 917):
            self.assertIs(self.moq.fp4_gemm(*_packed(m)), self.orig_gemm.return_value)
        for fn in (self.w8decode, self.w8prefill, self.w4decode, self.w4prefill):
            fn.assert_not_called()
        for capture in (False, True):
            self.cuda.is_current_stream_capturing.return_value = capture
            self.assertIs(self.row.apply(layer, x), self.w8decode.return_value)
            self.assertIs(self.moq.fp4_gemm(*_packed(1)), self.w4decode.return_value)
            self.assertIs(self.moq.fp4_gemm(*_packed(917)), self.w4prefill.return_value)
        # M=928 shares the compiled tail with 917. M=960 has a different tail.
        self.assertIs(self.moq.fp4_gemm(*_packed(928)), self.w4prefill.return_value)
        self.assertIs(self.moq.fp4_gemm(*_packed(960)), self.orig_gemm.return_value)
        self.assertIs(self.moq.fp4_gemm(*_packed(917, n=4096, k=12288)), self.orig_gemm.return_value)

    def test_w8a16_capture_requires_warm_stream_and_keeps_prior_scratch_alive(self):
        self.install()
        prefill = import_module("ora_ora.kernels.w8a16_prefill_sm120")
        impl = import_module("ora_ora.kernels._w8a16_prefill_sm120_impl")
        scratch = {}
        torch = NS(cuda=self.cuda, float32="fp32", float16="fp16", empty=Mock(side_effect=lambda *a, **kw: object()))
        with (patch.object(prefill, "_IMPL", impl), patch.object(impl, "torch", torch),
              patch.object(impl, "_SCRATCH", scratch)):
            layer, x = _row_layer(n=12288), Tensor(512, 4096)
            self.assertIs(self.row.apply(layer, x), self.w8prefill.return_value)
            impl._get_scratch(x.device, 7, 512, 4096)
            old = scratch[0, 7]
            self.cuda.is_current_stream_capturing.return_value = True
            torch.empty.reset_mock()
            self.assertIs(self.row.apply(layer, x), self.w8prefill.return_value)
            self.assertIs(self.row.apply(layer, Tensor(1300, 4096)), self.orig_row.return_value)
            self.cuda.current_stream.return_value.cuda_stream = 8
            self.assertIs(self.row.apply(layer, x), self.orig_row.return_value)
            torch.empty.assert_not_called()
            self.cuda.is_current_stream_capturing.return_value = False
            impl._get_scratch(x.device, 7, 1300, 4096)
            self.assertIsNot(scratch[0, 7], old)
            self.assertIs(layer._ora_w8a16_buffers[id(old)], old)

    def visual(self):
        def projection(*shape):
            return NS(weight=Tensor(*shape), bias=Tensor(shape[0]))

        attn = NS(qkv_proj=projection(3456, 1152), proj=projection(1152, 1152), tp_size=1, aux_stream=None,
                  pass_strided_qkv=True, qkv_backend_name="fa4", qk_normalization_by_head_size=False)
        self.vision.ACT2FN = {"gelu_pytorch_tanh": NS(approximate="tanh")}
        mlp = NS(linear_fc1=projection(4304, 1152), linear_fc2=projection(1152, 4304),
                 act=self.vision.ACT2FN["gelu_pytorch_tanh"])
        block = NS(attn=attn, mlp=mlp, norm1=projection(1152), norm2=projection(1152))
        model = self.vision.Qwen3VLMoeVisionModel()
        model.dtype, model.device, model.training = "bf16", Device(0), False
        model.use_data_parallel, model.deepstack_visual_indexes = False, []
        model.num_heads, model.tp_size = 16, 1
        model.spatial_merge_size = 2
        model.blocks = [block] * 27
        model.pos_embed = NS(weight=Tensor(2304, 1152))
        model.patch_embed = NS(proj=projection(1152, 3, 2, 16, 16))
        model.merger = NS(norm=projection(1152), act_fn=NS(approximate="none"),
                          linear_fc1=projection(4608, 4608), linear_fc2=projection(4096, 4608))
        model.parameters = lambda: [model.patch_embed.proj.weight, attn.proj.weight]
        output = Tensor(798, 4096)
        self.vit.return_value = NS(pos=Tensor(3192, 1152), cos=Tensor(3192, 36, dtype="fp32"),
                                   sin=Tensor(3192, 36, dtype="fp32"), cu=Tensor(4, dtype="int32"),
                                   meta=NS(seq_lens=Tensor(3, dtype="int32")), out_bf16=output,
                                   forward=Mock(return_value=output))
        return model, Tensor(3192, 1536), [[1, 28, 38]] * 3

    def vision_owner(self):
        return NS(require_ready=Mock(), generation=0, cache=None,
                  limits=NS(max_input_tokens=4096, max_retained_tensor_bytes=1 << 30))

    def test_vision_uses_bf16_and_owns_outputs_for_each_call(self):
        self.install()
        model, x, grid = self.visual()
        first = model.forward(x, grid_thw=NS(tolist=lambda: grid))
        second = model.forward(x, grid)
        self.assertEqual((first.shape, first.dtype), ((798, 4096), "bf16"))
        self.assertIsNot(first, second)
        self.assertIsNot(first, self.vit.return_value.out_bf16)
        self.vit.assert_called_once_with(model, grid, mode="bf16_v1")
        self.assertEqual(self.vit.return_value.forward.call_count, 2)
        self.orig_vision.assert_not_called()
        self.assertEqual(get_thinker_sm120_stats()["vit_w16a16_hits"], 2)
        model.forward(x, [[1, 38, 28]] * 3)
        self.assertEqual(self.vit.call_count, 2)

    def test_vision_replay_stages_new_pixels_and_respects_weight_generation(self):
        self.install()
        model, x, grid = self.visual()
        owner = self.vision_owner()
        model.one_model_vision_tail = owner
        graph = Mock()

        def record(fn, **kwargs):
            fn()
            return graph

        with patch("ora_ora.serving.direct_actor_runtime._record", side_effect=record) as capture:
            model.forward(x, grid)
            incoming = x.clone()
            model.forward(incoming, grid)
            staged = self.vit.return_value.forward.call_args.args[0]
            self.assertIsNot(staged, x)
            self.assertIs(staged.source, incoming)
            self.assertEqual(graph.replay.call_count, 2)
            self.assertEqual(capture.call_count, 1)
            owner.generation += 1
            model.forward(x, grid)
            model.patch_embed.proj.weight._version += 1
            model.forward(x, grid)
            self.assertEqual(capture.call_count, 3)
            owner.require_ready.side_effect = RuntimeError("updating")
            self.assertIs(model.forward(x, grid), self.orig_vision.return_value)
            self.assertEqual(graph.replay.call_count, 4)

    def test_vision_owner_limits_and_failed_capture_use_original_forward(self):
        self.install()
        model, x, grid = self.visual()
        owner = model.one_model_vision_tail = self.vision_owner()
        with patch("ora_ora.serving.direct_actor_runtime._record", side_effect=RuntimeError) as capture:
            for obj, name, value in ((owner, "cache", object()), (owner.limits, "max_input_tokens", 512),
                                     (owner.limits, "max_retained_tensor_bytes", 1024)):
                with patch.object(obj, name, value):
                    self.assertIs(model.forward(x, grid), self.orig_vision.return_value)
            capture.assert_not_called()
            self.assertIs(model.forward(x, grid), self.orig_vision.return_value)
            capture.assert_called_once()
        self.assertFalse(hasattr(model, "_ora_thinker_vision"))
        self.assertEqual(self.orig_vision.call_count, 4)

    def test_vision_fp8_mutual_exclusion(self):
        with patch("ora_ora.serving.preview_hooks.install_vision") as preview:
            self.install(ORA_VIT_FP8="1", ORA_OPT_KERNELS="1")
            preview.assert_called_once_with(self.vision)
        self.assertIs(self.vision.Qwen3VLMoeVisionModel.forward, self.orig_vision)
        self.vit.assert_not_called()

    def test_vision_rejects_unsupported_grids_weights_and_capture(self):
        self.install()
        model, x, grid = self.visual()
        for bad in ([], [[1, 1, 3192]], [[1, 28, 38]], [[1, 28, 38.0]] * 3, [[1, 28]]):
            self.assertIs(model.forward(x, bad), self.orig_vision.return_value)
        for bad in (Tensor(3192, 1535), Tensor(3192, 1536, dtype="fp16"), Tensor(3192, 1536, device=None)):
            self.assertIs(model.forward(bad, grid), self.orig_vision.return_value)
        for obj, attr, bad in ((model, "blocks", model.blocks[:-1]), (model, "deepstack_visual_indexes", [1]),
                               (model.blocks[0].attn, "tp_size", 2), (model.blocks[0], "_ora_hybrid_fp8", True),
                               (model.blocks[0].attn, "qkv_backend_name", "flashinfer_cudnn"),
                               (model.blocks[0].attn, "pass_strided_qkv", False),
                               (model.blocks[0].mlp, "act", object()), (model.merger.act_fn, "approximate", "tanh"),
                               (sys.modules["torch"], "is_autocast_enabled", lambda: True),
                               (model.blocks[0].mlp.linear_fc1.weight, "dtype", "fp8")):
            with patch.object(obj, attr, bad, create=True):
                self.assertIs(model.forward(x, grid), self.orig_vision.return_value)
        native = NS(SGLANG_VIT_ENABLE_CUDA_GRAPH=NS(get=lambda: True))
        with patch.object(self.vision, "envs", native, create=True):
            self.assertIs(model.forward(x, grid), self.orig_vision.return_value)
        self.cuda.is_current_stream_capturing.return_value = True
        device_grid = NS(tolist=Mock(side_effect=AssertionError("read during capture")))
        self.assertIs(model.forward(x, device_grid), self.orig_vision.return_value)
        device_grid.tolist.assert_not_called()
        self.vit.assert_not_called()

    def test_vision_failures_return_original_output_once(self):
        self.install()
        model, x, grid = self.visual()
        self.vit.side_effect = [RuntimeError("missing library"), self.vit.return_value]
        self.vit.return_value.forward.side_effect = RuntimeError("unsupported backend")
        for _ in range(2):
            self.assertIs(model.forward(x, grid_thw=grid), self.orig_vision.return_value)
        self.orig_vision.assert_called_with(model, x, grid_thw=grid)
        self.assertEqual(self.orig_vision.call_count, 2)
        stats = get_thinker_sm120_stats()
        self.assertEqual((stats["fallbacks"], stats["errors"], stats["vit_w16a16_hits"]), (2, 2, 0))

    def test_dual_row_before_quantization_and_strict_packed_fallback(self):
        provider = Mock(return_value=object())
        module = self.moq

        class Method:
            quant_mode = "w4a4"

            def apply(self, layer, x, bias=None):
                return module.fp4_gemm(*_packed(x.shape[0]))

        original = Method.apply
        module.ModelOptFp4LinearMethod = Method
        module.dual_row_fp4_apply = provider
        self.install(**{DUAL: "1"})
        self.install()
        method, x = Method(), Tensor(16, 4096)
        layer = NS(weight=Tensor(24576, 2048, dtype="u8"), pre_quant_scale=object(), input_scale_inv=object())
        self.assertIs(method.apply(layer, x), provider.return_value)
        provider.assert_called_once_with(layer, x)
        self.orig_gemm.assert_not_called()
        self.assertIs(method.apply(layer, Tensor(5, 4096)), self.w4decode.return_value)
        self.assertIs(method.apply(layer, Tensor(917, 4096)), self.w4prefill.return_value)
        provider.side_effect = [None, RuntimeError("unsupported")]
        for _ in range(2):
            self.assertIs(method.apply(layer, x), self.w4decode.return_value)
        self.assertEqual(provider.call_count, 3)
        stats = dispatch.get_dual_row_fp4_stats(module)
        self.assertEqual((stats["hits"], stats["provider_errors"]), (1, 1))
        self.assertTrue(dispatch.uninstall_dual_row_fp4_thinker_hook(module))
        self.assertIs(Method.apply, original)
        self.assertIs(method.apply(layer, Tensor(1, 4096)), self.w4decode.return_value)

    def test_dual_row_apply_guards_and_optional_module_resolution(self):
        original = Mock(return_value=object())
        cls = type("Method", (), {"apply": original, "quant_mode": "w4a4"})
        module = NS(ModelOptFp4LinearMethod=cls)
        provider = Mock(return_value=object())
        env = {DUAL: "1", "ORA_DUAL_ROW_FP4_APPLY_MODULE": "example.provider:linear"}
        with patch.dict(sys.modules, {"example.provider": NS(linear=provider)}):
            self.assertTrue(dispatch.install_dual_row_fp4_thinker_hook(module, env=env))
        method = cls()
        layer, x = NS(weight=Tensor(4096, 6144, dtype="u8")), Tensor(16, 12288)
        self.assertIs(method.apply(layer=layer, x=x), provider.return_value)
        for bad in (Tensor(16, 12288, dtype="fp16"), Tensor(16, 6144), Tensor(2, 8, 12288), _packed(16)[:2]):
            self.assertIs(method.apply(layer, bad), original.return_value)
        self.assertIs(method.apply(layer, x, object()), original.return_value)
        method.quant_mode = "w4a16"
        self.assertIs(method.apply(layer, x), original.return_value)
        provider.assert_called_once_with(layer, x)
        self.assertTrue(dispatch.uninstall_dual_row_fp4_thinker_hook(module))
        self.assertIs(cls.apply, original)

    def test_both_dual_row_providers_chain_and_uninstall_together(self):
        module, packed = self.moq, _packed(16)

        class Method:
            def apply(self, layer, x, bias=None):
                return module.fp4_gemm(*packed)

        original = Method.apply
        module.ModelOptFp4LinearMethod = Method
        raw, gemm = Mock(return_value=None), Mock(return_value=object())
        self.assertTrue(dispatch.install_dual_row_fp4_thinker_hook(
            module, provider_fn=gemm, apply_provider_fn=raw, env={DUAL: "1"}
        ))
        layer, x = NS(weight=packed[1].T), Tensor(16, 4096)
        self.assertIs(Method().apply(layer, x), gemm.return_value)
        raw.return_value = object()
        self.assertIs(Method().apply(layer, x), raw.return_value)
        gemm.assert_called_once_with(*packed)
        self.orig_gemm.assert_not_called()
        with patch.object(Method, "apply"):
            self.assertFalse(dispatch.uninstall_dual_row_fp4_thinker_hook(module))
            self.assertIs(module.fp4_gemm, module._ora_dual_row_fp4_hook)
        self.assertTrue(dispatch.uninstall_dual_row_fp4_thinker_hook(module))
        self.assertIs(Method.apply, original)
        self.assertIs(module.fp4_gemm, self.orig_gemm)


@patch.dict(os.environ, {}, clear=True)
class TestThinkerConfig(unittest.TestCase):
    def load(self, text):
        with patch.object(Path, "read_text", return_value=text):
            return load_deployment_config("pair.yaml", env={})

    def test_yaml_opt_in_changes_only_thinker_environment(self):
        self.assertIs(ThinkerConfig().sm120_kernels, False)
        default = self.load("name: pair")
        disabled = self.load("thinker:\n  sm120_kernels: false")
        enabled = self.load("thinker:\n  sm120_kernels: true")
        self.assertIs(enabled.thinker.sm120_kernels, True)
        for profile in ("ordinary", "oh-my-gah"):
            baseline = default.build_launch_plan(runtime_profile=profile)
            self.assertNotIn(FLAG, baseline["thinker"]["env"])
            self.assertEqual(disabled.build_launch_plan(runtime_profile=profile), baseline)
            plan = enabled.build_launch_plan(runtime_profile=profile)
            self.assertNotIn(FLAG, plan["actor"]["env"])
            self.assertEqual(plan["thinker"]["env"].pop(FLAG), "1")
            self.assertEqual(plan, baseline)

    def test_shell_opt_in_is_scoped_to_thinker(self):
        os.environ[FLAG] = "1"
        for name in ("pair_2gpu_nvfp4", "pair_2gpu_oh_my_gah_nvfp4", "single_gpu_actor_nvfp4"):
            cfg = load_deployment_config(Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml")
            plan = cfg.build_launch_plan(runtime_profile="oh-my-gah")
            self.assertNotIn(FLAG, _merge_role_env(plan["actor"]["env"]))
            if plan["thinker"]:
                self.assertEqual(_merge_role_env(plan["thinker"]["env"])[FLAG], "1")

    def test_thinker_only_and_strict_boolean(self):
        for value in ('"false"', "1", "null"):
            with self.assertRaisesRegex(ValueError, "boolean"):
                self.load(f"thinker:\n  sm120_kernels: {value}")
        with self.assertRaisesRegex(ValueError, "actor"):
            self.load("actor:\n  sm120_kernels: true")

    def test_vision_peer_forward_matches_w16a16_when_thinker_sm120_enabled_without_opt_kernels(self):
        import types
        from unittest.mock import MagicMock
        from ora_ora.serving import direct_actor_runtime as dar

        fake_engine = MagicMock()
        fake_engine.forward.return_value = "emb"
        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.get_device_capability.return_value = (12, 0)
        fake_qwen3 = types.ModuleType("sglang.srt.models.qwen3_vl")
        fake_qwen3.prepare_vision_attention_metadata = MagicMock()
        fake_kernels = types.ModuleType("ora_ora.kernels")
        fake_kernels.VitW16A16SM120Engine = MagicMock(return_value=fake_engine)
        modules = {
            "torch": fake_torch,
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.models": types.ModuleType("sglang.srt.models"),
            "sglang.srt.models.qwen3_vl": fake_qwen3,
            "ora_ora.kernels": fake_kernels,
        }
        with patch.dict(sys.modules, modules), patch.dict(
            os.environ, {"ORA_OPT_KERNELS": "0", "ORA_THINKER_SM120_KERNELS": "1"}, clear=True
        ):
            fwd, backend = dar._vision_forward(MagicMock(), [[1, 28, 38]])
        self.assertEqual(backend, dar.BACKEND_W16A16_V4)
        self.assertEqual(fwd("px"), "emb")


if __name__ == "__main__":
    unittest.main()
