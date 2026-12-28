# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Strict, opt-in SM120 dispatch for SGLang Thinker workers."""

from __future__ import annotations

from functools import wraps
import os
import sys
from typing import Any, Callable


_COUNTERS = dict.fromkeys((
    "w8a16_decode_hits", "w8a16_prefill_hits", "w4a4_decode_hits", "w4a4_prefill_hits",
    "vit_w16a16_hits", "fallbacks", "errors",
), 0)


# Count Python dispatches, including capture, once per call. Replays bypass Python.
def get_thinker_sm120_stats(module: Any = None) -> dict[str, int]:
    if module is not None:
        return getattr(module, "_ora_thinker_sm120_stats", _COUNTERS).copy()
    totals = _COUNTERS.copy()
    for name in ("ora_sglang_mixed.models", "ora_sglang_mixed.nvfp4",
                 "sglang.srt.layers.quantization.modelopt_quant",
                 "sglang.srt.models.qwen3_vl"):
        for key, value in getattr(sys.modules.get(name), "_ora_thinker_sm120_stats", {}).items():
            totals[key] += value
    return totals


def _install(module: Any, owner: Any, name: str, dispatch: Callable) -> bool:
    if os.environ.get("ORA_THINKER_SM120_KERNELS") != "1":
        return False
    original = getattr(owner, name, None)
    if not callable(original):
        return False
    if hasattr(module, "_ora_thinker_sm120_stats"):
        return True
    stats = _COUNTERS.copy()

    @wraps(original)
    def wrapped(*args, **kwargs):
        try:
            hit = dispatch(*args, **kwargs)
            if hit is not None:
                counter, result = hit
                if result is not None:
                    stats[counter] += 1
                    return result
        except Exception:
            stats["errors"] += 1
        stats["fallbacks"] += 1
        return original(*args, **kwargs)

    setattr(owner, name, wrapped)
    module._ora_thinker_sm120_stats = stats
    return True


# Both decode extensions launch on the current device's stream.
def _sm120(torch, x) -> bool:
    return (x.is_cuda and not torch.compiler.is_compiling()
            and x.device.index == torch.cuda.current_device()
            and torch.cuda.get_device_capability(x.device) == (12, 0))


def install_target_row(module: Any) -> bool:
    warmed = set()

    def apply(self, layer, x, bias=None):
        import torch

        if bias is not None or x.dtype != torch.bfloat16 or x.ndim < 2 or not _sm120(torch, x):
            return None
        w, scale = layer.weight, layer.row_scale
        n, k = w.shape
        if (n <= 0 or k <= 0 or x.shape[-1] != k or w.dtype != torch.float8_e4m3fn
                or scale.dtype != torch.float32 or scale.shape not in ((n,), (n, 1), (1, n))
                or w.device != x.device or scale.device != x.device
                or not w.is_contiguous() or not scale.is_contiguous()):
            return None
        m = x.numel() // k
        decode = (1 <= m <= 8) or (9 <= m <= 16 and n <= 256)
        if not decode and (m < 512 or n < 8192 or x.ndim > 3 or k % 64 or not x.is_contiguous()
                           or x.data_ptr() % 16 or w.data_ptr() % 16 or scale.data_ptr() % 8):
            return None
        # SGLang runs the same forward eagerly before graph capture.
        key = (x.device, m, n, k)
        if torch.cuda.is_current_stream_capturing():
            if key not in warmed:
                return None
            if not decode:
                from ora_ora.kernels.w8a16_prefill_sm120 import graph_buffers

                buffers = graph_buffers(x.device, m, k)
                if buffers is None:
                    return None
                # Graphs keep raw addresses. A larger eager request may replace
                # this scratch, so retain it for the same lifetime as the layer.
                if not hasattr(layer, "_ora_w8a16_buffers"):
                    layer._ora_w8a16_buffers = {}
                layer._ora_w8a16_buffers[id(buffers)] = buffers
        if decode:
            from ora_ora.kernels.w8a16_decode_sm120 import w8a16_decode_sm120

            if m <= 8:
                out = w8a16_decode_sm120(x, w, scale.view(-1))
            else:
                x2d = x.reshape(m, k)
                s1d = scale.view(-1)
                out = torch.cat(
                    (w8a16_decode_sm120(x2d[:8], w, s1d), w8a16_decode_sm120(x2d[8:], w, s1d)),
                    dim=0,
                ).reshape(*x.shape[:-1], n)
        else:
            from ora_ora.kernels.w8a16_prefill_sm120 import w8a16_prefill_linear_sm120

            out = w8a16_prefill_linear_sm120(x, w, scale.view(-1))
        if out is not None:
            warmed.add(key)
        return ("w8a16_decode_hits" if decode else "w8a16_prefill_hits"), out

    return _install(module, getattr(module, "TargetRowMethod", None), "apply", apply)


def install_fp4(module: Any) -> bool:
    warmed = set()
    get_backend = getattr(module, "get_fp4_gemm_runner_backend", None)

    def fp4_gemm(input, weight, input_sf, weight_sf, alpha, out_dtype, out_features, quant_mode="w4a4"):
        import torch

        if (quant_mode != "w4a4" or out_dtype != torch.bfloat16 or input_sf is None
                or input.ndim != 2 or input.dtype != torch.uint8 or not _sm120(torch, input)):
            return None
        m, packed_k = input.shape
        n, k = out_features, packed_k * 2
        decode = 1 <= m <= 16
        if decode:
            if n % 128 or k % (64 if m == 1 else 256):
                return None
        elif m < 64 or n % 256 or k % 128:
            return None

        # SGLang passes column-major B and B scales. Reject shuffled backends
        # even if their tensor shapes match the CUTLASS 128x4 scale layout.
        if get_backend is not None and get_backend().get_flashinfer_backend() not in ("cutlass", "cute-dsl"):
            return None
        scale_types = (torch.uint8, torch.float8_e4m3fn)
        if (n <= 0 or k <= 0 or weight.shape != (packed_k, n) or weight.dtype != torch.uint8
                or input_sf.shape != (((m + 127) // 128) * 128, k // 16)
                or weight_sf.shape != (k // 16, n)
                or input_sf.dtype not in scale_types or weight_sf.dtype not in scale_types
                or alpha.dtype != torch.float32 or alpha.numel() != 1 or alpha.data_ptr() % 4
                or any(t.device != input.device for t in (weight, input_sf, weight_sf, alpha))
                or not input.is_contiguous() or not input_sf.is_contiguous() or not alpha.is_contiguous()
                or not weight.T.is_contiguous() or not weight_sf.T.is_contiguous()):
            return None
        align, sf_align = (16, 4) if decode else (32, 16)
        if (input.data_ptr() % align or weight.data_ptr() % align
                or input_sf.data_ptr() % sf_align or weight_sf.data_ptr() % sf_align):
            return None

        from ora_ora.kernels.w4a4_prefill_sm120 import select_tail_mma_n, w4a4_prefill_sm120

        key = (input.device, n, k, decode, m if decode else select_tail_mma_n(m))
        if torch.cuda.is_current_stream_capturing() and key not in warmed:
            return None
        if decode:
            from ora_ora.kernels.w4a4_decode_sm120 import w4a4_decode_mm_fp4_sm120

            out = w4a4_decode_mm_fp4_sm120(input, weight, input_sf, weight_sf, alpha, b_is_transposed=True)
        else:
            out = w4a4_prefill_sm120(input, weight, input_sf, weight_sf, alpha, out_dtype=out_dtype)
        if out is not None:
            warmed.add(key)
        return ("w4a4_decode_hits" if decode else "w4a4_prefill_hits"), out

    return _install(module, module, "fp4_gemm", fp4_gemm)


def install_draft_fp4(module: Any) -> bool:
    """Route DFlash2 drafter PackedLinear (M=1..16) to bit-exact SM120 W4A4 decode GEMM."""
    cls = getattr(module, "PackedLinear", None)
    fp4_quantize = getattr(module, "fp4_quantize", None)
    if cls is None or not callable(fp4_quantize):
        return False
    warmed = set()

    def forward(self, features):
        import torch

        if features.dtype != torch.bfloat16 or features.ndim < 2 or not _sm120(torch, features):
            return None
        n, packed_k = int(self.packed.shape[0]), int(self.packed.shape[1])
        k = packed_k * 2
        if int(features.shape[-1]) != k:
            return None
        m = features.numel() // k
        if not (1 <= m <= 16) or n % 128 or k % (64 if m == 1 else 256):
            return None
        if (self.packed.dtype != torch.uint8 or self.weight_scales.dtype not in (torch.uint8, torch.float8_e4m3fn)
                or self.alpha.dtype != torch.float32 or self.alpha.numel() != 1
                or not self.packed.is_contiguous() or not self.weight_scales.is_contiguous()
                or not self.alpha.is_contiguous()
                or self.packed.device != features.device or self.weight_scales.device != features.device
                or self.alpha.device != features.device):
            return None

        key = (features.device, m, n, k)
        if torch.cuda.is_current_stream_capturing() and key not in warmed:
            return None
        rows = features.reshape(m, k).contiguous()
        activations, scales = fp4_quantize(rows, self.input_quant, sf_vec_size=16, is_sf_swizzled_layout=True)
        from ora_ora.kernels.w4a4_decode_sm120 import w4a4_decode_mm_fp4_sm120

        out = w4a4_decode_mm_fp4_sm120(
            activations, self.packed, scales, self.weight_scales, self.alpha, b_is_transposed=False
        )
        if out is not None:
            warmed.add(key)
        return "w4a4_decode_hits", out.reshape(*features.shape[:-1], n)

    return _install(module, cls, "forward", forward)


def _vision_weights_ok(model, activations) -> bool:
    def matches(layer, *shape):
        return (layer.weight.shape == shape and layer.bias.shape == (shape[0],)
                and layer.weight.dtype == layer.bias.dtype == model.dtype
                and layer.weight.device == layer.bias.device == model.device)

    # The engine fuses tanh GELU in the blocks and exact GELU in the merger.
    tanh_gelu = type(activations["gelu_pytorch_tanh"])
    merger = model.merger
    if not (model.num_heads == 16 and model.tp_size == 1
            and merger.act_fn.approximate == "none"
            and model.pos_embed.weight.dtype == model.dtype and model.pos_embed.weight.device == model.device
            and matches(model.patch_embed.proj, 1152, 3, 2, 16, 16)
            and matches(merger.norm, 1152) and matches(merger.linear_fc1, 4608, 4608)
            and matches(merger.linear_fc2, 4096, 4608)):
        return False
    for block in model.blocks:
        attn, mlp = block.attn, block.mlp
        # The engine passes strided Q/K/V views and supplies FlashAttention metadata.
        if (type(mlp.act) is not tanh_gelu or getattr(mlp.act, "approximate", "tanh") != "tanh"
                or attn.tp_size != 1 or attn.aux_stream is not None or not attn.pass_strided_qkv
                or attn.qkv_backend_name not in ("fa3", "fa4") or attn.qk_normalization_by_head_size
                or not matches(block.norm1, 1152) or not matches(block.norm2, 1152)
                or not matches(attn.qkv_proj, 3456, 1152) or not matches(attn.proj, 1152, 1152)
                or not matches(mlp.linear_fc1, 4304, 1152) or not matches(mlp.linear_fc2, 1152, 4304)):
            return False
    return True


def _vision_runner(model, grid, x, owner):
    import torch
    from ora_ora.kernels.vit_w16a16_sm120 import VitW16A16SM120Engine

    # The engine's default mode converts the checkpoint to FP16.
    engine = VitW16A16SM120Engine(model, [list(row) for row in grid], mode="bf16_v1")
    tokens = x.shape[0]
    if (engine.pos.shape != (tokens, 1152) or engine.pos.dtype != x.dtype
            or engine.cos.shape != (tokens, 36) or engine.sin.shape != (tokens, 36)
            or engine.cos.dtype != torch.float32 or engine.sin.dtype != torch.float32
            or engine.pos.data_ptr() % 16 or engine.cos.data_ptr() % 8 or engine.sin.data_ptr() % 8
            or any(t.device != x.device or not t.is_contiguous() for t in (engine.pos, engine.cos, engine.sin))):
        raise ValueError("Incompatible vision position tables")
    if owner is None:
        return engine.forward

    from ora_ora.serving.direct_actor_runtime import _record

    retained = (x, engine.pos, engine.cos, engine.sin, engine.cu, engine.meta.seq_lens, engine.out_bf16)
    if sum(t.nbytes for t in retained) > owner.limits.max_retained_tensor_bytes:
        raise ValueError("Vision graph exceeds the retained tensor limit")
    pixels = x.clone()
    graph = _record(lambda: engine.forward(pixels), keep_graph=False)

    def replay(incoming):
        pixels.copy_(incoming)
        graph.replay()
        return engine.out_bf16

    return replay


def install_vision(module: Any) -> bool:
    cls = getattr(module, "Qwen3VLMoeVisionModel", None)

    def forward(self, x, grid_thw):
        import torch
        from ora_ora.serving.direct_actor_runtime import verify_strict_bf16_vit

        if (self.training or self.use_data_parallel or self.deepstack_visual_indexes
                or len(self.blocks) != 27 or self.spatial_merge_size != 2
                or self.dtype != torch.bfloat16 or x.dtype != self.dtype or x.device != self.device
                or x.ndim != 2 or x.shape[1] != 1536 or not x.is_contiguous()
                or not _sm120(torch, x) or torch.is_autocast_enabled() or torch.cuda.is_current_stream_capturing()):
            return None
        envs = getattr(module, "envs", None)
        if envs is not None and envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get():
            return None
        owner = getattr(self, "one_model_vision_tail", None)
        if owner is not None:
            owner.require_ready()
            # Once the native tail owns graphs, keep its lifetime and cache limits intact.
            if owner.cache is not None or x.shape[0] > owner.limits.max_input_tokens:
                return None
        verify_strict_bf16_vit(self)
        rows = grid_thw if isinstance(grid_thw, (tuple, list)) else grid_thw.tolist()
        grid = tuple(tuple(row) for row in rows)
        if (not grid or any(len(row) != 3 or any(type(v) is not int or v <= 0 for v in row)
                            or row[1] % 2 or row[2] % 2 for row in grid)
                or sum(t * h * w for t, h, w in grid) != x.shape[0]):
            return None

        # Keep just one layout per model. The engine owns mutable scratch and output.
        weights = tuple((id(p), p.data_ptr(), p.dtype, p.shape, None if p.is_inference() else p._version)
                        for p in self.parameters())
        key = (grid, x.device, torch.cuda.current_stream(x.device).cuda_stream,
               getattr(owner, "generation", None), weights)
        cached = getattr(self, "_ora_thinker_vision", None)
        if cached is not None and cached[0] == key:
            run = cached[1]
        else:
            if not _vision_weights_ok(self, module.ACT2FN):
                return None
            run = _vision_runner(self, grid, x, owner)
        output = run(x)
        if output.shape != (x.shape[0] // 4, 4096) or output.dtype != x.dtype or output.device != x.device:
            return None
        self._ora_thinker_vision = key, run
        return "vit_w16a16_hits", output.clone()

    return _install(module, cls, "forward", forward)
