# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Single-session NVFP4 Actor. Run in a dedicated process with Ora and its
SGLang serving directory and overlay on PYTHONPATH. No scheduler or ZMQ.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass
import ctypes as ct
from functools import cache, partial, wraps
import os
from pathlib import Path
import re
import shutil
import socket
import tempfile
import time
from typing import Any, Callable, Sequence

from ora_ora.serving.vision_peer import (
    BACKEND_STOCK_BF16, BACKEND_W16A16_V4, DEFAULT_VISION_PEER_DEADLINE_MS,
    VisionPeerClient, VisionPeerPaths, VisionPeerSpec, validate_peer_deadline,
)

_LIVE_ROWS = 917
_PREFILL_BUCKET = 928


@dataclass(frozen=True)
class DirectActorConfig:
    checkpoint: str | Path
    profile: str = "ordinary"
    max_context_tokens: int = 8192
    mem_fraction: float = 0.72
    lazy_suffix: bool = True
    temporal_repeat: bool = True
    enable_gdn_ring: bool = True
    ring_slots: int = 4
    verify_checksum: bool = True
    fast_w8a8_prefill: bool | None = None
    persistent_action_graph: bool = True
    strict_bf16_vit: bool = True
    vit_w16a16: bool = True
    verify_width: int = 4
    post_response_suffix: bool = True
    max_text_tokens: int = 2048
    prevent_repeats: bool = False
    adaptive_action_temperature: bool = False
    base_action_temperature: float = 0.0
    # Approximate action prefill only. Never enable for bit-exact replay.
    fp8_fp16acc_prefill: bool = False
    vision_peer_socket: str | Path | None = None
    vision_peer_deadline_ms: float = DEFAULT_VISION_PEER_DEADLINE_MS
    target_rooted_verify: bool = False
    prefix_invariant_graph: bool = False
    action_top_k: int = 0

    def __post_init__(self) -> None:
        validate_peer_deadline(self.vision_peer_deadline_ms)
        for name in ("target_rooted_verify", "prefix_invariant_graph"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        if type(self.action_top_k) is not int or self.action_top_k < 0:
            raise ValueError("action_top_k must be a non-negative integer")
        if self.profile not in ("ordinary", "oh-my-gah"):
            raise ValueError("Unknown DirectActor profile")
        if self.max_context_tokens < 8:
            raise ValueError("KV window must fit an observation and seven decode rows")
        if not 0.05 <= self.mem_fraction <= 0.95:
            raise ValueError("mem_fraction must be in [0.05, 0.95]")
        if not 2 <= self.ring_slots <= 16:
            raise ValueError("ring_slots must be in [2, 16]")
        if self.verify_width not in (4, 5):
            raise ValueError("verify_width must be 4 or 5")
        if self.max_text_tokens < 1:
            raise ValueError("max_text_tokens must be >= 1")
        if not 0.0 <= self.base_action_temperature <= 2.0:
            raise ValueError("base_action_temperature must be in [0.0, 2.0]")
        if self.fp8_fp16acc_prefill and (self.w8a8 or not (
                self.persistent_action_graph and self.lazy_suffix and self.temporal_repeat)):
            raise ValueError("Dual-pass FP8 requires the W8A16 persistent action graph")

    @property
    def w8a8(self) -> bool:
        return bool(self.fast_w8a8_prefill) if self.fast_w8a8_prefill is not None else False

    # Export before Python startup if the Ora overlay is loaded by sitecustomize.
    def environment(self) -> dict[str, str]:
        w8a8 = "1" if self.w8a8 else "0"
        env = {
            "ORA_PROFILE": self.profile,
            "PLAYGROUND_PRECISION": "mixed",
            "SGLANG_DISABLE_SILU_FP4_QUANT_FUSION": "1",
            "SGLANG_EXTERNAL_MODEL_PACKAGE": "ora_sglang_mixed",
            "OMNI_ATTENTION_BACKEND": "flashinfer",
            "OMNI_VISION_ATTENTION": "fa4",
            "OMNI_GDN_PREFILL_GRAPH": "1" if self.lazy_suffix or self.temporal_repeat else "0",
            "OMNI_GDN_PREFILL_GRAPH_MAX_SEQS": "1",
            "OMNI_VISION_GRAPH": "1",
            "ORA_VISION_GRAPH_FA4": "1",
            "ORA_VIT_FP8": "0" if self.strict_bf16_vit else os.environ.get("ORA_VIT_FP8", "0"),
            "ORA_VIT_W16A16": "1" if self.vit_w16a16 else "0",
            "ORA_OPT_KERNELS": "1",
            "ORA_MIXED_PREFILL_W8A8": w8a8,
            "ORA_MIXED_W8A8_PREFILL": w8a8,
            "ORA_ACTION_HEAD_FAST": "1",
            "ORA_ACTION_HEAD_ALL_STEPS": "1",
            "ORA_FAST_HOST_PIPE": os.environ.get("ORA_FAST_HOST_PIPE", "1"),
        }
        if self.vision_peer_socket:
            env["ORA_VISION_PEER_SOCKET"] = str(self.vision_peer_socket)
            env["ORA_VISION_PEER_DEADLINE_MS"] = str(self.vision_peer_deadline_ms)
        if self.target_rooted_verify:
            env["ORA_TARGET_ROOTED_VERIFY"] = "1"
        if self.prefix_invariant_graph:
            env["ORA_PREFIX_INVARIANT_GRAPH"] = "1"
        if self.action_top_k:
            env["ORA_ACTION_TOP_K"] = str(self.action_top_k)
        return env


@dataclass
class DirectStepResult:
    token_ids: list[int]
    actions: Any  # Contiguous FP32 NumPy action chunk.
    total_ms: float
    prefill_used_graph: bool
    decode_graph_steps: int
    verified_steps: int


class LazySuffixCache:
    # Hold only coordinates. The previous turn still owns its KV and final token.
    def __init__(self) -> None:
        self.pending: tuple[int, int, int] | None = None

    def defer(self, base: int, position: int, *, include_last: bool) -> None:
        if self.pending is not None:
            raise RuntimeError("Cannot overwrite a pending action suffix")
        self.pending = (base, position, 3 if include_last else 2)

    def flush(self, replay: Callable[[int, int, int], None]) -> int:
        if self.pending is None:
            return 0
        base, position, width = self.pending
        replay(base, position, width)
        self.pending = None
        return width

    def reset(self) -> None:
        self.pending = None


class TemporalRepeatVerifier:
    # A draft is valid only within one episode and between consecutive action turns.
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.previous = None
        self.last_root: int | None = None

    def remember(self, tokens) -> None:
        if self.previous is None:
            self.previous = tokens.clone()
        else:
            self.previous.copy_(tokens)

    def verify(self, tokens, block_factory, *, target_rooted: bool = False) -> int:
        if self.previous is None or (not target_rooted and not tokens[:1].equal(self.previous[:1])):
            return 0
        block = block_factory()
        width = len(block.ids) if len(block.ids) else len(tokens)
        block.ids.copy_(self.previous[:width] if width < len(tokens) else self.previous)
        if target_rooted:
            block.ids[:1].copy_(tokens[:1])
        block.graph.replay()
        count = int(block.accepted.item())
        if not 1 <= count <= width:
            raise RuntimeError("Invalid verified action prefix")
        # The target has already corrected the next token. Decode will overwrite
        # its stale KV and all subsequent rows using the restored recurrent state.
        if count < width:
            for dst, checkpoints in zip(block.live, block.saves, strict=True):
                dst.copy_(checkpoints[count - 1])
        return count


# The device gate and the verifier must see the same root. Keep the cold/guard sentinel.
def _root_verify_draft(tokens, draft, ids):
    root = draft[:1]
    root.copy_(tokens[:1].where(root >= 0, root))
    ids[:1].copy_(root)


def _inference(fn):
    @wraps(fn)
    def run(self, *args, **kwargs):
        if self._closed:
            raise RuntimeError("DirectActor is closed")
        with self._torch.inference_mode():
            return fn(self, *args, **kwargs)

    return run


def _decode_jpeg(raw: bytes | memoryview):
    import torch
    from torchvision.io import ImageReadMode, decode_jpeg

    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    return decode_jpeg(data, mode=ImageReadMode.RGB).permute(1, 2, 0).contiguous().numpy()


def _image_spans(ids: Sequence[int], image_id: int, prefix: int) -> list[tuple[int, int]]:
    spans = []
    start = None
    for pos, token in enumerate(ids, prefix):
        if token == image_id:
            if start is None:
                start = pos
        elif start is not None:
            spans.append((start, pos - 1))
            start = None
    if start is not None:
        spans.append((start, prefix + len(ids) - 1))
    return spans


def _literal_plan(text: str) -> str:
    text = re.sub(r"</?think>|<\|(?:im_start|im_end|robot_task_done)\|>", "", text, flags=re.I).strip()
    if len(text) <= 2400:
        return text
    cut = text[:2400]
    end = max(cut.rfind("\n"), cut.rfind(" "))
    return (cut[:end] if end > 1800 else cut).rstrip()


def _pick(logits, allowed):
    best = logits.index_select(0, allowed).argmax().reshape(1)
    return allowed.index_select(0, best)


def _pick_slot(logits, allowed, slot_idx: int, runner):
    """Select an action token with optional in-graph anti-stall repeat guard and Gumbel-max sampling."""
    if not getattr(runner, "_anti_stall_enabled", False):
        return _pick(logits, allowed)
    scores = logits.index_select(0, allowed)
    torch = runner._torch
    scores_f = scores.float()
    guard_slot = runner._guard_slot[0]
    prev_tok = runner._guard_prev[slot_idx]
    active = guard_slot == slot_idx
    if slot_idx > 0:
        active = active & (runner.tokens[:slot_idx] == runner._guard_prev[:slot_idx]).all()
    k = runner.config.action_top_k
    if k:
        active = active & ((allowed != prev_tok) & (scores_f > -torch.inf)).any()
    if slot_idx > 0 and 0 < k < len(allowed):
        # Use the same draws for guard diagnostics and the replacement. Select by index
        # so even tied logits admit exactly k candidates and masked rows stay excluded.
        masked = scores_f.masked_fill(active & (allowed == prev_tok), -torch.inf)
        rows = torch.stack((scores_f, masked))
        values, indices = rows.topk(k, dim=1, sorted=False)
        noise = runner._guard_gumbel[slot_idx].expand_as(rows).gather(1, indices)
        # Fewer than k valid entries leave -inf padding. Keep it excluded even for extreme draws.
        noisy = (values + noise * runner._guard_temp).masked_fill_(values == -torch.inf, -torch.inf)
        sampled = indices.gather(1, noisy.argmax(1, keepdim=True)).flatten()
        # Temperature changes between replays. Greedy ties follow the original allowed order.
        choices = torch.where(runner._guard_temp > 0, sampled, rows.argmax(1))
        top_idx, best = choices[:1], choices[1:]
    else:
        if slot_idx > 0:
            scores_f = scores_f + runner._guard_gumbel[slot_idx] * runner._guard_temp
        top_idx = scores_f.argmax().reshape(1)
        masked = torch.where(active & (allowed == prev_tok), torch.full_like(scores_f, -torch.inf), scores_f)
        best = masked.argmax().reshape(1)
    top_tok = allowed.index_select(0, top_idx)[0]
    hit = active & (top_tok == prev_tok)
    runner._guard_fired[0] = runner._guard_fired[0] | hit.long()
    return allowed.index_select(0, best)


class _PackedPrefill:
    # Prefer custom SM120 tail-balanced CuTe-DSL W4A4 prefill (bit-exact max_abs=0.0);
    # fall back cleanly to FlashInfer CUTLASS tactic 24 if CuTe-DSL is unavailable.
    def __init__(self, torch, device, counters: dict[str, Any] | None = None):
        self.counters = counters
        self._w4a4_prefill = None
        self.kernel = None
        self.workspace = None
        try:
            from ora_ora.kernels import prepare_w4a4_prefill_sm120, w4a4_prefill_sm120

            prepare_w4a4_prefill_sm120(
                shapes=((_PREFILL_BUCKET, 24576, 4096), (_PREFILL_BUCKET, 4096, 12288)),
                device=device,
            )
            self._w4a4_prefill = w4a4_prefill_sm120
        except Exception:
            from flashinfer.gemm.gemm_base import get_gemm_sm120_module_cutlass_fp4

            self.kernel = get_gemm_sm120_module_cutlass_fp4().cutlass_fp4_gemm_runner()
            self.workspace = torch.empty(40 << 20, device=device, dtype=torch.uint8)

    def apply(self, layer, x, bias=None):
        if bias is not None or not isinstance(x, tuple) or len(x[0]) != _PREFILL_BUCKET:
            raise ValueError("Expected a prequantized action prefill")
        q, scales = x
        if self._w4a4_prefill is not None:
            if self.counters is not None:
                self.counters["w4a4_prefill_hits"] += 1
            return self._w4a4_prefill(
                q, layer.weight.T, scales, layer.weight_scale_interleaved.T, layer.alpha,
                out_dtype=layer.params_dtype,
            )
        out = q.new_empty((_PREFILL_BUCKET, len(layer.weight)), dtype=layer.params_dtype)
        inputs = [q, layer.weight.T, scales, layer.weight_scale_interleaved.T, layer.alpha,
                  None, out, None, None, self.workspace]
        self.kernel.forward(inputs, tactic=24)
        return out


class _NarrowPrefill:
    # The GDN gate has 64 output channels. Avoid a half-empty 128-column tile.
    def apply(self, layer, x, bias=None):
        from ora.inference.trtllm.fp8_weights import _fp8_gemm_kernel

        if bias is not None or x.shape != (_PREFILL_BUCKET, 4096) or x.stride(1) != 1:
            raise ValueError("Unexpected GDN gate input")
        y = x.new_empty((_PREFILL_BUCKET, 64))
        _fp8_gemm_kernel[((len(x) + 63) // 64,)](
            x, layer.weight, layer.row_scale, y, len(x), 64, 4096, x.stride(0),
            64, 64, 64, 8, num_warps=4, num_stages=4)
        return y


class _DualProjection:
    # Compute the 917 live rows only. Restore the graph bucket's padding for the next layer.
    def apply(self, layer, x, bias=None):
        from torch.nn.functional import pad
        from ora_ora.kernels import try_fp8_linear

        if x.shape != (_PREFILL_BUCKET, 4096):
            raise ValueError("Unexpected FP8 prefill bucket")
        result = try_fp8_linear(x[:_LIVE_ROWS].contiguous(), layer.weight, layer.row_scale, bias)
        if result is None:
            raise ValueError("Unsupported FP8 prefill projection")
        return pad(result, (0, 0, 0, _PREFILL_BUCKET - _LIVE_ROWS))


class _PreQuantTuple(tuple):
    """Tagged tuple carrying pre-quantized / pre-scaled activations from fused input_layernorm."""

    @property
    def shape(self):
        return self[0].shape


class _W8A8Prefill:
    # Single-pass strict W8A8 FP8-FP16-acc prefill with periodic K-tile FP32 promotion.
    def __init__(self, device, counters: dict[str, int] | None = None):
        import importlib

        self.mod = importlib.import_module("ora_ora.kernels.w8a8_prefill_fp16acc_sm120")
        self.counters = counters
        self.mod.preallocate_buffers(max_m=_PREFILL_BUCKET, k=4096, device=device)

    def apply(self, layer, x, bias=None):
        if bias is not None:
            raise ValueError("Unexpected W8A8 prefill bias")
        if isinstance(x, _PreQuantTuple) and len(x) == 2:
            q_fp8, scale_a = x
            if q_fp8.shape != (_PREFILL_BUCKET, 4096):
                raise ValueError("Unexpected pre-quantized W8A8 prefill bucket")
            if self.counters is not None:
                self.counters["w8a8_prefill_hits"] += 1
            return self.mod.w8a8_gemm_fp16acc_sm120(q_fp8, layer.weight, scale_a, layer.row_scale.view(-1))
        if x.shape != (_PREFILL_BUCKET, 4096):
            raise ValueError("Unexpected W8A8 prefill bucket")
        if self.counters is not None:
            self.counters["w8a8_prefill_hits"] += 1
        return self.mod.w8a8_prefill_linear_fp16acc(x, layer.weight, layer.row_scale.view(-1))


class _W8A16Prefill:
    # Strict W8A16 BF16 x FP8 -> BF16 SM120 prefill (TMA h16816 wide + fused Split-K narrow N<=128).
    def __init__(self, device, counters: dict[str, int] | None = None):
        import importlib

        self.mod = importlib.import_module("ora_ora.kernels.w8a16_prefill_sm120")
        self.counters = counters
        self.mod.preallocate_buffers(max_m=_PREFILL_BUCKET, k=4096, device=device)

    def apply(self, layer, x, bias=None):
        if bias is not None:
            raise ValueError("Unexpected W8A16 prefill bias")
        if isinstance(x, _PreQuantTuple) and len(x) >= 2:
            x_f16, scale_a = x[0], x[1]
            if x_f16.shape != (_PREFILL_BUCKET, 4096):
                raise ValueError("Unexpected pre-scaled W8A16 prefill bucket")
            if self.counters is not None:
                self.counters["w8a16_prefill_hits"] += 1
            return self.mod.w8a16_prefill_gemm_prepped_sm120(x_f16, scale_a, layer.weight, layer.row_scale.view(-1))
        if x.shape != (_PREFILL_BUCKET, 4096):
            raise ValueError("Unexpected W8A16 prefill bucket")
        if self.counters is not None:
            self.counters["w8a16_prefill_hits"] += 1
        return self.mod.w8a16_prefill_linear_sm120(x, layer.weight, layer.row_scale.view(-1))


def verify_strict_bf16_vit(visual_model: Any) -> bool:
    """Assert that hybrid FP8 vision patches are absent on the vision encoder and its blocks."""
    if getattr(visual_model, "_ora_hybrid_fp8", False):
        raise RuntimeError("Hybrid FP8 vision encoder is active while strict_bf16_vit=True")
    for idx, block in enumerate(getattr(visual_model, "blocks", ()) or ()):
        if getattr(block, "_ora_hybrid_fp8", False):
            raise RuntimeError(f"Hybrid FP8 vision block {idx} is active while strict_bf16_vit=True")
    return True


def _install_sm120_decode_kernels(
    resources: ExitStack,
    counters: dict[str, int] | None = None,
) -> dict[str, bool]:
    """Wire SM120 strict-WxAx decode kernels (W4A4 M=1..8 and W8A16 single+dual) with safe fallback."""
    status = {"w4a4_decode": False, "w8a16_decode": False}
    if os.environ.get("ORA_OPT_KERNELS", "1").strip().lower() not in ("1", "true", "yes", "on"):
        return status
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        return status

    # 1. Strict W4A4 NVFP4 small-M decode (M=1..8) across all 64 MLP projections
    try:
        import importlib
        w4a4_mod = importlib.import_module("ora_ora.kernels.w4a4_decode_sm120")
        import sglang.kernels.ops.gemm as sgl_gemm
        import sglang.srt.layers.quantization.modelopt_quant as moq

        w4a4_mod.preallocate_scratch(0)

        def _try_w4a4(input_t, weight, input_sf, weight_sf, alpha, out_dtype, out_features):
            if (
                input_t.is_cuda and input_t.ndim == 2 and input_t.dtype == torch.uint8
                and input_sf is not None and out_dtype == torch.bfloat16
                and 1 <= int(input_t.shape[0]) <= 16
                and weight.dtype == torch.uint8 and weight.stride() == (1, int(input_t.shape[1]))
                and weight_sf.stride() == (1, int(input_t.shape[1]) * 2 // 16)
                and int(out_features) >= 128 and (int(out_features) % 128) == 0
            ):
                m = int(input_t.shape[0])
                k = int(input_t.shape[1]) * 2
                if (m == 1 and k >= 64 and k % 64 == 0) or (2 <= m <= 16 and k >= 256 and k % 256 == 0):
                    if counters is not None:
                        counters["w4a4_decode_hits"] += 1
                    return w4a4_mod.w4a4_decode_mm_fp4_sm120(
                        input_t, weight, input_sf, weight_sf, alpha, b_is_transposed=True
                    )
            return None

        orig_try_qwen3x = getattr(sgl_gemm, "try_qwen3x_nvfp4_gemm", None)
        if orig_try_qwen3x is not None:
            def _hooked_try_qwen3x(input_t, weight, input_sf, weight_sf, alpha, out_dtype, out_features):
                res = _try_w4a4(input_t, weight, input_sf, weight_sf, alpha, out_dtype, out_features)
                return res if res is not None else orig_try_qwen3x(
                    input_t, weight, input_sf, weight_sf, alpha, out_dtype, out_features
                )

            resources.callback(setattr, sgl_gemm, "try_qwen3x_nvfp4_gemm", orig_try_qwen3x)
            sgl_gemm.try_qwen3x_nvfp4_gemm = _hooked_try_qwen3x

        orig_fp4_gemm = getattr(moq, "fp4_gemm", None)
        if orig_fp4_gemm is not None:
            def _hooked_fp4_gemm(input_t, weight, input_sf, weight_sf, alpha, out_dtype, out_features, quant_mode="w4a4"):
                if quant_mode == "w4a4":
                    res = _try_w4a4(input_t, weight, input_sf, weight_sf, alpha, out_dtype, out_features)
                    if res is not None:
                        return res
                return orig_fp4_gemm(input_t, weight, input_sf, weight_sf, alpha, out_dtype, out_features, quant_mode)

            resources.callback(setattr, moq, "fp4_gemm", orig_fp4_gemm)
            moq.fp4_gemm = _hooked_fp4_gemm
        status["w4a4_decode"] = True
    except Exception:
        pass

    # 2. Strict W8A16 FP8 decode (M=1..8) single + fused dual_qkvz_ba projections
    try:
        import importlib
        w8a16_mod = importlib.import_module("ora_ora.kernels.w8a16_decode_sm120")
        import ora_sglang_mixed.models as mixed_models
        import sglang.srt.models.qwen3_5 as q35

        w8a16_mod.get_ext()

        orig_gdn_in_proj = getattr(q35.Qwen3_5GatedDeltaNet, "_forward_input_proj", None)
        if orig_gdn_in_proj is not None:
            def _hooked_gdn_in_proj(self, hidden_states):
                if (
                    isinstance(hidden_states, torch.Tensor)
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.ndim == 2
                    and 1 <= int(hidden_states.shape[0]) <= 8
                    and hasattr(self.in_proj_qkvz, "row_scale")
                    and hasattr(self.in_proj_ba, "row_scale")
                    and self.in_proj_qkvz.weight.dtype == torch.float8_e4m3fn
                    and self.in_proj_ba.weight.dtype == torch.float8_e4m3fn
                ):
                    if counters is not None:
                        counters["w8a16_decode_hits"] += 1
                    return w8a16_mod.w8a16_dual_proj_sm120(
                        hidden_states,
                        self.in_proj_qkvz.weight,
                        self.in_proj_qkvz.row_scale.view(-1),
                        self.in_proj_ba.weight,
                        self.in_proj_ba.row_scale.view(-1),
                    )
                return orig_gdn_in_proj(self, hidden_states)

            resources.callback(setattr, q35.Qwen3_5GatedDeltaNet, "_forward_input_proj", orig_gdn_in_proj)
            q35.Qwen3_5GatedDeltaNet._forward_input_proj = _hooked_gdn_in_proj

        def _wrap_w8a16_apply(orig_fn):
            def _hooked_apply(self, layer, x, bias=None):
                if (
                    bias is None
                    and x.dtype == torch.bfloat16
                    and layer.weight.dtype == torch.float8_e4m3fn
                    and hasattr(layer, "row_scale")
                ):
                    x2d = x.reshape(-1, x.shape[-1])
                    if 1 <= int(x2d.shape[0]) <= 8:
                        if counters is not None:
                            counters["w8a16_decode_hits"] += 1
                        out = w8a16_mod.w8a16_decode_sm120(x2d, layer.weight, layer.row_scale.view(-1))
                        return out.reshape(*x.shape[:-1], int(layer.weight.shape[0]))
                return orig_fn(self, layer, x, bias=bias)
            return _hooked_apply

        orig_target_apply = mixed_models.TargetRowMethod.apply
        resources.callback(setattr, mixed_models.TargetRowMethod, "apply", orig_target_apply)
        mixed_models.TargetRowMethod.apply = _wrap_w8a16_apply(orig_target_apply)

        orig_rowproj_apply = _RowProjection.apply
        resources.callback(setattr, _RowProjection, "apply", orig_rowproj_apply)
        _RowProjection.apply = _wrap_w8a16_apply(orig_rowproj_apply)
        status["w8a16_decode"] = True
    except Exception:
        pass

    return status


def _install_sm120_gdn_kernels(
    runner: DirectActorRunner,
    resources: ExitStack,
    counters: dict[str, Any] | None = None,
) -> bool:
    """Wire strict-lossless SM120 24-layer GDN kernels (prefill M=917, verify, suffix, decode M=1)."""
    if os.environ.get("ORA_OPT_KERNELS", "1").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    if os.environ.get("ORA_GDN_SM120", "1").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    import importlib
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        return False
    try:
        gdn_mod = importlib.import_module("ora_ora.kernels.gdn_sm120")
        import sglang.srt.models.qwen3_5 as q35

        gdn_mod.preallocate_gdn_sm120(device=runner.device, prefill_m=_LIVE_ROWS, max_decode_batch=1)
        cache_idx = torch.tensor([runner.mamba_pool_idx], dtype=torch.int32, device=runner.device)
        has_init_true = torch.tensor([True], dtype=torch.bool, device=runner.device)
        prefill_out = torch.zeros((_PREFILL_BUCKET, 4096), dtype=torch.bfloat16, device=runner.device)

        layer_params: dict[int, tuple[Any, ...]] = {}
        gdn_layers = 0
        for mod in runner.model_runner.model.modules():
            if isinstance(mod, q35.Qwen3_5GatedDeltaNet):
                gdn_layers += 1
                if (mod.num_k_heads // mod.attn_tp_size != 16
                        or mod.num_v_heads // mod.attn_tp_size != 32
                        or mod.head_k_dim != 128 or mod.head_v_dim != 128):
                    continue
                cache = runner.req_pool.mamba2_layer_cache(mod.layer_id)
                conv_state = cache.conv[0]
                ssm_state = cache.temporal
                conv_w = mod.conv1d.weight.detach().view(8192, 4).contiguous()
                conv_bias = mod.conv1d.bias.detach().contiguous() if mod.conv1d.bias is not None else None
                a_log = mod.A_log.detach().float().contiguous()
                dt_bias = mod.dt_bias.detach().float().contiguous()
                norm_w = mod.norm.weight.detach().float().contiguous()
                layer_params[mod.layer_id] = (conv_state, ssm_state, conv_w, conv_bias, a_log, dt_bias, norm_w)

        if not layer_params:
            return False

        orig_forward = q35.Qwen3_5GatedDeltaNet.forward

        def _hooked_gdn_forward(self, hidden_states, forward_batch):
            params = layer_params.get(self.layer_id)
            if params is None:
                return orig_forward(self, hidden_states, forward_batch)
            conv_state, ssm_state, conv_w, conv_bias, a_log, dt_bias, norm_w = params

            # 1. Fixed-bucket action prefill (917 live rows inside 928 padded bucket)
            hs = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
            if getattr(runner, "_in_fixed_prefill", False) and hs.ndim == 2 and hs.shape[0] == _PREFILL_BUCKET:
                if isinstance(hidden_states, _PreQuantTuple):
                    qkvz, _ = self.in_proj_qkvz(hidden_states)
                    ba, _ = self.in_proj_ba(hidden_states)
                else:
                    qkvz, ba = self._forward_input_proj(hidden_states)
                gdn_mod.gdn_prefill_sm120(
                    qkvz[:_LIVE_ROWS], ba[:_LIVE_ROWS],
                    conv_state, conv_w, a_log, dt_bias, ssm_state, norm_w,
                    cache_idx, has_init_true, conv_bias=conv_bias, out=prefill_out[:_LIVE_ROWS],
                )
                if counters is not None:
                    counters["gdn_sm120_hits"] = counters.get("gdn_sm120_hits", 0) + 1
                    counters["gdn_sm120_prefill_hits"] = counters.get("gdn_sm120_prefill_hits", 0) + 1
                return self.out_proj(prefill_out)[0]

            # 2. Captured _ActionBlock (suffix width=2/3 single-launch, verify width=4/5 with checkpoints)
            active_block = getattr(runner, "_active_action_block", None)
            if active_block is not None and hidden_states.ndim == 2 and 1 <= hidden_states.shape[0] <= 8:
                qkvz, ba = self._forward_input_proj(hidden_states)
                width = hidden_states.shape[0]
                if not active_block.verify:
                    core_out = gdn_mod.gdn_decode_sm120(
                        qkvz, ba, conv_state, conv_w, a_log, dt_bias, ssm_state, norm_w,
                        cache_idx, conv_bias=conv_bias,
                    )
                else:
                    src = (conv_state[runner.mamba_pool_idx], ssm_state[runner.mamba_pool_idx])
                    parts = []
                    for i in range(width):
                        parts.append(gdn_mod.gdn_decode_sm120(
                            qkvz[i:i+1], ba[i:i+1], conv_state, conv_w, a_log, dt_bias, ssm_state, norm_w,
                            cache_idx, conv_bias=conv_bias,
                        ))
                        if i < width - 1:
                            for dst, state in zip(active_block.saves, src, strict=True):
                                dst[i, active_block.layer_index].copy_(state)
                    core_out = torch.cat(parts, dim=0)
                active_block.layer_index += 1
                if counters is not None:
                    counters["gdn_sm120_hits"] = counters.get("gdn_sm120_hits", 0) + 1
                    counters["gdn_sm120_decode_hits"] = counters.get("gdn_sm120_decode_hits", 0) + 1
                return self.out_proj(core_out)[0]

            # 3. Single-token decode M=1
            if hidden_states.ndim == 2 and hidden_states.shape[0] == 1 and forward_batch.forward_mode.is_decode():
                qkvz, ba = self._forward_input_proj(hidden_states)
                core_out = gdn_mod.gdn_decode_sm120(
                    qkvz, ba, conv_state, conv_w, a_log, dt_bias, ssm_state, norm_w,
                    cache_idx, conv_bias=conv_bias,
                )
                if counters is not None:
                    counters["gdn_sm120_hits"] = counters.get("gdn_sm120_hits", 0) + 1
                    counters["gdn_sm120_decode_hits"] = counters.get("gdn_sm120_decode_hits", 0) + 1
                return self.out_proj(core_out)[0]

            return orig_forward(self, hidden_states, forward_batch)

        resources.callback(setattr, q35.Qwen3_5GatedDeltaNet, "forward", orig_forward)
        q35.Qwen3_5GatedDeltaNet.forward = _hooked_gdn_forward
        runner._gdn_sm120_refs = (cache_idx, has_init_true, prefill_out, layer_params)
        runner._sm120_gdn_complete = len(layer_params) == gdn_layers
        return True
    except Exception:
        return False


def _install_sm120_attn_kernels(
    runner: DirectActorRunner,
    resources: ExitStack,
    counters: dict[str, Any] | None = None,
) -> bool:
    """Wire strict-lossless SM120 8-layer Full-Attention fusion (prefill M=917, verify/suffix M=2..5, decode M=1)."""
    if os.environ.get("ORA_OPT_KERNELS", "1").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    if os.environ.get("ORA_ATTN_SM120", "1").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    import importlib
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        return False
    try:
        attn_mod = importlib.import_module("ora_ora.kernels.attn_sm120")
        import sglang.srt.models.qwen3_5 as q35

        attn_mod.preallocate_attn_sm120(
            device=runner.device,
            max_m=max(1024, _PREFILL_BUCKET),
            max_kv=(runner.config.max_context_tokens if runner.config.prefix_invariant_graph
                    else min(max(4096, runner.config.max_context_tokens), 8192)),
        )
        kv_i32 = runner._kv.to(dtype=torch.int32).contiguous()
        prefill_out = torch.zeros((_PREFILL_BUCKET, 4096), dtype=torch.bfloat16, device=runner.device)
        indptr_cache: dict[int, torch.Tensor] = {}

        def _get_indptr(kv_len: int) -> torch.Tensor:
            t = indptr_cache.get(kv_len)
            if t is None:
                t = torch.tensor([0, kv_len], dtype=torch.int32, device=runner.device)
                indptr_cache[kv_len] = t
            return t

        layer_params: dict[int, tuple[Any, ...]] = {}
        kv_pool = runner.model_runner.token_to_kv_pool
        attn_layers = 0
        for mod in runner.model_runner.model.modules():
            if isinstance(mod, q35.Qwen3_5AttentionDecoderLayer):
                attn_layers += 1
                if (mod.num_heads != 16 or mod.num_kv_heads != 4 or mod.head_dim != 256
                        or int(getattr(mod.rotary_emb, "rotary_dim", 0)) != 64):
                    continue
                k_cache, v_cache = kv_pool.get_kv_buffer(mod.layer_id)
                if k_cache.dtype != torch.bfloat16 or v_cache.dtype != torch.bfloat16:
                    continue
                q_w = mod.q_norm.weight.detach().contiguous()
                k_w = mod.k_norm.weight.detach().contiguous()
                cos_sin = mod.rotary_emb.cos_sin_cache.detach().float().contiguous()
                axis_map = getattr(mod.rotary_emb, "axis_map", None)
                if axis_map is not None:
                    axis_map = axis_map.detach().to(device=runner.device, dtype=torch.int32).contiguous()
                layer_params[mod.layer_id] = (
                    k_cache, v_cache, q_w, k_w, cos_sin, axis_map,
                    float(mod.q_norm.variance_epsilon), float(mod.scaling), bool(mod.attn_output_gate),
                )

        if not layer_params:
            return False

        orig_self_attn = q35.Qwen3_5AttentionDecoderLayer.self_attention

        def _hooked_self_attention(self, positions, hidden_states, forward_batch):
            params = layer_params.get(self.layer_id)
            if params is None:
                return orig_self_attn(self, positions, hidden_states, forward_batch)
            k_cache, v_cache, q_w, k_w, cos_sin, axis_map, eps, scaling, has_gate = params
            hs = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states

            active_block = runner._active_action_block
            prefill = runner._in_fixed_prefill and hs.ndim == 2 and hs.shape[0] == _PREFILL_BUCKET
            if prefill:
                width = _LIVE_ROWS
                kv_len = runner.resident_tokens + width
            elif active_block is not None and hs.ndim == 2 and 1 <= hs.shape[0] <= 8:
                width = int(hs.shape[0])
                kv_len = active_block.key[0] + width
            elif hs.ndim == 2 and hs.shape[0] == 1 and forward_batch.forward_mode.is_decode():
                width = 1
                kv_len = int(forward_batch.seq_lens_cpu[0])
            else:
                return orig_self_attn(self, positions, hidden_states, forward_batch)

            prefix = runner._capture_prefix
            if prefix is not None:
                indices = prefix.kv_indices
                indptr = prefix.indptr[kv_len - prefix.base]
                kv_len_dev = indptr[1:]
                out_loc = forward_batch.out_cache_loc[:width]
            else:
                indices, indptr, kv_len_dev = kv_i32[:kv_len], _get_indptr(kv_len), None
                out_loc = forward_batch.out_cache_loc[:1] if width == 1 else kv_i32[kv_len-width:kv_len]

            qkv, _ = self.qkv_proj(hidden_states)
            pos = positions[..., :width]
            attn_out = attn_mod.attn_sm120_forward(
                qkv[:width], q_w, k_w, cos_sin, pos, out_loc, k_cache, v_cache, indices, indptr,
                eps=eps, has_gate=has_gate, causal=True, scale=scaling,
                mrope_axis_map=axis_map if pos.ndim == 2 else None,
                max_kv_len=indices.numel(), kv_len_dev=kv_len_dev, reserved_skip_index=0,
                out=prefill_out[:width].view(width, 16, 256) if prefill else None,
            )
            if counters is not None:
                counters["attn_sm120_hits"] = counters.get("attn_sm120_hits", 0) + 1
                key = "attn_sm120_prefill_hits" if prefill else "attn_sm120_decode_hits"
                counters[key] = counters.get(key, 0) + 1
            return self.o_proj(prefill_out if prefill else attn_out.reshape(width, 4096))[0]

        resources.callback(setattr, q35.Qwen3_5AttentionDecoderLayer, "self_attention", orig_self_attn)
        q35.Qwen3_5AttentionDecoderLayer.self_attention = _hooked_self_attention
        runner._attn_sm120_refs = (kv_i32, prefill_out, indptr_cache, layer_params)
        runner._sm120_attn_complete = len(layer_params) == attn_layers
        runner._rotary_capacity = min(params[4].shape[0] for params in layer_params.values())
        return True
    except Exception:
        return False


@cache
def _shared_rows():
    import triton
    import triton.language as tl

    @triton.jit
    def project(X, W, S, Y, N: tl.constexpr, R: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        j = tl.program_id(0) * BN + tl.arange(0, BN)
        acc = ()
        for r in tl.static_range(R):
            acc += (tl.zeros((BN,), tl.float32),)
        for step in range(4096 // BK):
            k = step * BK + tl.arange(0, BK)
            w = tl.load(W + j[:, None] * 4096 + k[None, :]).to(tl.float32)
            updated = ()
            for r in tl.static_range(R):
                x = tl.load(X + r * 4096 + k).to(tl.float32)
                updated += (acc[r] + tl.sum(w * x[None, :], 1),)
            acc = updated
        scales = tl.load(S + j)
        for r in tl.static_range(R):
            tl.store(Y + r * N + j, acc[r] * scales)

    return project


class _RowProjection:
    # Retain the M=1 FP8 reduction order while sharing NVFP4 MLP reads.
    def __init__(self, method, share_weights):
        self.method = method
        self.share_weights = share_weights

    def apply(self, layer, x, bias=None):
        import torch

        if self.share_weights and bias is None and x.ndim == 2 and len(x) in (2, 3, 4, 5):
            w, s = layer.weight, layer.row_scale
            n = len(w)
            if (n in (4096, 10240, 12288) and w.shape == (n, 4096) and x.shape[1] == 4096
                    and s.numel() == n and all(t.is_contiguous() for t in (x, w, s))):
                bn, bk, warps = (8, 2048, 8) if n == 4096 else (16, 1024, 4)
                y = x.new_empty((len(x), n))
                _shared_rows()[(n // bn,)](x, w, s, y, n, len(x), bn, bk, num_warps=warps)
                return y
        return torch.cat([self.method.apply(layer, row, bias) for row in x.split(1)])


class _FixedPrefix:
    # Own all graph inputs that depend on the opening. Row 0 ends the observation,
    # rows 1..7 end the five actions and two terminators, including both suffix widths.
    def __init__(self, runner, positions, position):
        torch, device = runner._torch, runner.device
        self.base = runner.resident_tokens + _LIVE_ROWS
        self.position = position
        # The request owns its page map for its entire lifetime. Only the active range moves.
        self.kv_indices = runner._attn_sm120_refs[0]
        self.indptr = torch.zeros((8, 2), device=device, dtype=torch.int32)
        self.lengths_cpu = torch.arange(self.base, self.base + 8, dtype=torch.int32, device="cpu")
        self.indptr[:, 1].copy_(self.lengths_cpu)
        self.out_loc = runner._kv.new_zeros(_PREFILL_BUCKET)
        self.out_loc[:_LIVE_ROWS].copy_(runner._kv[runner.resident_tokens:self.base])
        self.decode_loc = runner._kv[self.base:self.base+7].clone()
        self.positions = runner._kv.new_zeros(_PREFILL_BUCKET)
        self.positions[:_LIVE_ROWS].copy_(torch.arange(runner.resident_tokens, self.base, device=device))
        self.mrope = runner._kv.new_zeros((3, _PREFILL_BUCKET))
        self.mrope[:, :_LIVE_ROWS].copy_(positions)
        self.decode_pos = torch.arange(position, position + 7, device=device)
        self.decode_mrope = self.decode_pos.expand(3, -1)
        self.prefix_len = self.indptr.new_full((1,), runner.resident_tokens)
        self.batches = []

    def _bind_length(self, batch, end):
        batch.seq_lens = self.indptr[end, 1:]
        batch.seq_lens_cpu = self.lengths_cpu[end:end+1]
        batch.seq_lens_sum = self.base + end
        self.batches.append((batch, end))

    def bind_decode(self, batch, offset, width):
        rows = slice(offset, offset + width)
        batch.positions = self.decode_pos[rows]
        batch.mrope_positions = self.decode_mrope[:, rows]
        batch.out_cache_loc = self.decode_loc[rows]
        self._bind_length(batch, offset + width)

    def bind_prefill(self, shared):
        batch = copy(shared)
        # An opening can reuse this bucket, including its padding and GDN input tables.
        for name in ("input_ids", "input_embeds", "extend_seq_lens", "extend_start_loc", "retained_recurrent_state"):
            tensor = getattr(shared, name, None)
            if tensor is not None:
                setattr(batch, name, tensor.clone())
        batch.positions, batch.mrope_positions = self.positions, self.mrope
        batch.out_cache_loc = self.out_loc
        batch.extend_prefix_lens = self.prefix_len
        batch.extend_prefix_lens_cpu = [self.base - _LIVE_ROWS]
        self._bind_length(batch, 0)
        return batch

    def rebase(self, runner, delta_pos):
        base = runner.resident_tokens + _LIVE_ROWS
        delta = base - self.base
        self.out_loc[:_LIVE_ROWS].copy_(runner._kv[runner.resident_tokens:base])
        self.decode_loc.copy_(runner._kv[base:base+7])
        self.positions[:_LIVE_ROWS].add_(delta)
        self.mrope[:, :_LIVE_ROWS].add_(delta_pos)
        self.decode_pos.add_(delta_pos)
        self.indptr[:, 1].add_(delta)
        self.lengths_cpu.add_(delta)
        self.prefix_len.fill_(runner.resident_tokens)
        for batch, end in self.batches:
            batch.seq_lens_sum = base + end
            if end == 0:
                batch.extend_prefix_lens_cpu[0] = runner.resident_tokens
        self.base, self.position = base, self.position + delta_pos


class _ActionBlock:
    # Capture either the five-slot target verification or a two/three-row suffix.
    def __init__(self, runner: DirectActorRunner, base: int, position: int, width: int):
        from sglang.srt.layers.attention.flashinfer_backend import DecodeMetadata

        torch = runner._torch
        self.runner = runner
        self.key = (base, position)
        self.prefix_meta = prefix = runner._capture_prefix
        if prefix is not None:
            self.offset = base - prefix.base
        self.verify = width in (4, len(runner.allowed))
        self.backend = copy(runner.model_runner.attn_backend)
        self.full = self.backend.full_attn_backend = copy(self.backend.full_attn_backend)
        self.linear = self.backend.linear_attn_backend = copy(self.backend.linear_attn_backend)
        self.rows = []
        self.metadata = []
        # FlashInfer mutates the regular decode plan. Freeze one plan per causal prefix.
        for i in range(width):
            row = runner._decode_batch(base + i, position + i)
            self.rows.append(row)
            if prefix is not None:
                # Every full-attention layer uses SM120. A FlashInfer plan would freeze the old length.
                prefix.bind_decode(row, self.offset + i, 1)
                continue
            self.full.init_forward_metadata_out_graph(row)
            (wrapper,) = self.full.decode_cuda_graph_metadata[1]
            plan = copy(wrapper)
            for name in ("_int_workspace_buffer", "_paged_kv_indptr_buf",
                         "_paged_kv_indices_buf", "_paged_kv_last_page_len_buf"):
                setattr(plan, name, getattr(wrapper, name).clone())
            self.metadata.append(DecodeMetadata([plan]))
        self.linear.init_forward_metadata(self.rows[-1])
        self.batch = copy(self.rows[-1])
        self.batch.batch_size = width
        self.ids = torch.zeros(width, dtype=torch.long, device=runner.device)
        if not self.verify:
            self.ids[-2:].copy_(runner.terminators)
        self.batch.input_ids = self.ids
        if prefix is None:
            self.batch.positions = torch.arange(position, position + width, device=runner.device)
            self.batch.mrope_positions = self.batch.positions.repeat(3, 1)
        else:
            prefix.bind_decode(self.batch, self.offset, width)
        self.batch._init_num_token_non_padded(device=runner.device, is_draft_worker=False)
        self.live = runner._live_state()
        self.saves = [t.new_empty((width - 1, *t.shape)) for t in self.live] if self.verify else []
        self.graph = (torch.cuda.CUDAGraph(keep_graph=True) if self.verify and runner._can_capture
                      else torch.cuda.CUDAGraph())
        self.backend.forward = self._attention
        try:
            self._capture()
        finally:
            del self.backend.forward

    def _attention(self, q=None, k=None, v=None, layer=None, forward_batch=None,
                   save_kv_cache=True, mixed_qkv=None, a=None, b=None, **kwargs):
        torch = self.runner._torch
        outputs = []
        if q is not None:
            for i, row in enumerate(self.rows):
                self.full.forward_metadata = self.metadata[i]
                outputs.append(self.full.forward_decode(q[i:i+1], k[i:i+1], v[i:i+1], layer, row))
            return torch.cat(outputs)

        cache = self.runner.req_pool.mamba2_layer_cache(layer.layer_id)
        src = [t[self.runner.mamba_pool_idx] for t in (*cache.conv, cache.temporal)]
        for i, row in enumerate(self.rows):
            x = (tuple(t[i:i+1] for t in mixed_qkv)
                 if isinstance(mixed_qkv, tuple) else mixed_qkv[i:i+1])
            outputs.append(self.linear.forward_decode(layer, row, x, a[i:i+1], b[i:i+1]))
            if self.verify and i < len(self.rows) - 1:
                for dst, state in zip(self.saves, src, strict=True):
                    dst[i, self.layer_index].copy_(state)
        self.layer_index += 1
        if isinstance(outputs[0], tuple):
            return torch.cat([o[0] for o in outputs], dim=1), torch.cat([o[1] for o in outputs])
        return torch.cat(outputs, dim=1)

    def _run(self):
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

        self.layer_index = 0
        model = self.runner.model_runner.model
        prev_block = getattr(self.runner, "_active_action_block", None)
        self.runner._active_action_block = self
        try:
            with forward_context(ForwardContext(attn_backend=self.backend), forward_batch=self.batch):
                hidden = model.model(input_ids=self.ids, positions=self.batch.mrope_positions, forward_batch=self.batch)
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
                if self.layer_index != self.live[-1].size(0):
                    raise RuntimeError("Incomplete GDN checkpoint")
                if self.verify:
                    tokens = self.runner.tokens
                    for i, allowed in enumerate(self.runner.allowed[1:]):
                        logits = model.logits_processor._compute_lm_head(hidden[i:i+1], model.lm_head)[0]
                        tokens[i+1:i+2].copy_(_pick_slot(logits, allowed, i + 1, self.runner))
                    # Slot zero matched before replay. Later matches count only until the first miss.
                    w = len(self.ids)
                    self.accepted = (tokens[1:w] == self.ids[1:w]).int().cumprod(0).sum() + 1
        finally:
            self.runner._active_action_block = prev_block

    def _capture(self):
        torch = self.runner._torch
        live = [*self.live, self.runner.tokens]
        if self.verify and self.runner._anti_stall_enabled:
            live.append(self.runner._guard_fired)
        saved = [t.clone() for t in live]
        model = self.runner.model_runner.model.model
        methods = [(m, m.quant_method) for m in model.modules()
                   if type(getattr(m, "quant_method", None)).__name__ == "TargetRowMethod"]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        try:
            for module, method in methods:
                module.quant_method = _RowProjection(method, self.runner._can_capture)
            with torch.cuda.stream(stream):
                self._run()
                with torch.cuda.graph(self.graph, stream=stream):
                    self._run()
        finally:
            for module, method in methods:
                module.quant_method = method
            torch.cuda.current_stream().wait_stream(stream)
            for t, original in zip(live, saved, strict=True):
                t.copy_(original)


def _fuse_layer(layer, *, runner=None, counters: dict[str, Any] | None = None,
                w3_mod=None, use_cached_load: bool = False, prefill_scratch=None):
    from ora_ora.kernels import FusedNormQuantNVFP4SM120 as fused

    norm, mlp = layer.post_attention_layernorm, layer.mlp
    gate, down = mlp.gate_up_proj, mlp.down_proj
    original = norm.forward

    def normalize(x, residual=None, post_residual_addition=None, *args, **kwargs):
        if residual is None or post_residual_addition is not None or args or kwargs.get("post_residual_addition") is not None:
            return original(x, residual, *args, **kwargs) if post_residual_addition is None else original(x, residual, post_residual_addition, *args, **kwargs)
        # Small-M decode/verify/suffix (M < 64): Wave-3 fused Add+RMSNorm+NVFP4 eliminates ~148 FusedAddRMSNorm + ~148 quant launches!
        if w3_mod is not None and x.ndim == 2 and 0 < x.shape[0] < 64 and x.shape[1] == 4096:
            q, scales = w3_mod.fused_add_rmsnorm_quant_sm120(
                x, residual, norm.weight,
                mode="nvfp4", global_sf=gate.input_scale_inv,
                eps=norm.variance_epsilon, add_one_weight=True,
            )
            if counters is not None:
                counters["wave3_epilogue_hits"] = counters.get("wave3_epilogue_hits", 0) + 1
                counters["wave3_norm_quant_hits"] = counters.get("wave3_norm_quant_hits", 0) + 1
            return (q, scales), residual
        if len(x) < 64:
            return original(x, residual, *args, **kwargs)
        q, scales, updated = fused.gemma(x, residual, norm.weight, gate.input_scale_inv, norm.variance_epsilon)
        return (q, scales), updated

    def project(x):
        gate_out = gate(x)[0]
        # Small-M decode/verify/suffix (M < 64): Wave-3 PDL + cooperative pad-SF SiLU*Mul+AWQ+NVFP4; M >= 64 keeps 11.2 us awq<256>.
        if w3_mod is not None and gate_out.ndim == 2 and 0 < gate_out.shape[0] < 64:
            packed = w3_mod.fused_silu_mul_nvfp4_quant_sm120(
                gate_out, down.input_scale_inv,
                pre_quant_scale=down.pre_quant_scale,
                use_cached_load=use_cached_load,
            )
            if counters is not None:
                counters["wave3_epilogue_hits"] = counters.get("wave3_epilogue_hits", 0) + 1
                counters["wave3_silu_fp4_hits"] = counters.get("wave3_silu_fp4_hits", 0) + 1
            return down(packed)[0]
        packed = fused.silu_awq(gate_out, down.pre_quant_scale, down.input_scale_inv)
        return down(packed)[0]

    gate._accepts_prequantized_fp4 = down._accepts_prequantized_fp4 = True
    norm.forward = normalize
    mlp.forward = project

    # Fuse input_layernorm + FP8/FP16 prefill quant/prep across all 32 layers during fixed-bucket prefill!
    if w3_mod is not None and runner is not None and hasattr(layer, "input_layernorm"):
        in_norm = layer.input_layernorm
        orig_in_norm = in_norm.forward
        q_fp8_buf, x_f16_buf, scale_buf = prefill_scratch if prefill_scratch is not None else (None, None, None)

        def normalize_input(x, residual=None, post_residual_addition=None, *args, **kwargs):
            if (getattr(runner, "_in_fixed_prefill", False)
                    and post_residual_addition is None and not args and kwargs.get("post_residual_addition") is None
                    and x.ndim == 2 and x.shape == (_PREFILL_BUCKET, 4096)):
                prefill_mode = getattr(runner, "_fixed_prefill_linear_mode", None)
                if prefill_mode == "w8a8":
                    q_fp8, scale_a = w3_mod.fused_add_rmsnorm_quant_sm120(
                        x, residual, in_norm.weight,
                        mode="w8a8_fp8", eps=in_norm.variance_epsilon, add_one_weight=True,
                        out_main=q_fp8_buf, out_scale=scale_buf,
                    )
                    if counters is not None:
                        counters["wave3_epilogue_hits"] = counters.get("wave3_epilogue_hits", 0) + 1
                        counters["wave3_norm_quant_hits"] = counters.get("wave3_norm_quant_hits", 0) + 1
                    pq = _PreQuantTuple((q_fp8, scale_a))
                    return pq if residual is None else (pq, residual)
                if prefill_mode == "w8a16":
                    x_f16, scale_a = w3_mod.fused_add_rmsnorm_quant_sm120(
                        x, residual, in_norm.weight,
                        mode="w8a16_fp16", eps=in_norm.variance_epsilon, add_one_weight=True,
                        out_main=x_f16_buf, out_scale=scale_buf,
                    )
                    if counters is not None:
                        counters["wave3_epilogue_hits"] = counters.get("wave3_epilogue_hits", 0) + 1
                        counters["wave3_norm_quant_hits"] = counters.get("wave3_norm_quant_hits", 0) + 1
                    pq = _PreQuantTuple((x_f16, scale_a))
                    return pq if residual is None else (pq, residual)
            if post_residual_addition is None:
                return orig_in_norm(x, residual, *args, **kwargs) if residual is not None else orig_in_norm(x, *args, **kwargs)
            return orig_in_norm(x, residual, post_residual_addition, *args, **kwargs)

        in_norm.forward = normalize_input


def _install_fusions(model, resources, *, runner=None, counters: dict[str, Any] | None = None):
    from ora.inference.trtllm import fp8_weights

    layers = model.model.layers
    if not all(layer.mlp.gate_up_proj.pre_quant_scale.eq(1).all() for layer in layers):
        return False
    w3_mod = None
    use_cached_load = os.environ.get("ORA_WAVE3_K1_CACHED_LOAD", "0").strip().lower() in ("1", "true", "yes", "on")
    prefill_scratch = None
    if (os.environ.get("ORA_OPT_KERNELS", "1").strip().lower() in ("1", "true", "yes", "on")
            and os.environ.get("ORA_WAVE3_EPILOGUE_SM120", "1").strip().lower() in ("1", "true", "yes", "on")):
        try:
            import importlib
            import torch

            w3_mod = importlib.import_module("ora_ora.kernels.wave3_epilogue_norm_sm120")
            w3_mod.preallocate_wave3_epilogue_sm120()
            dev = layers[0].post_attention_layernorm.weight.device
            # Single L2-resident prefill scratch reused across all 32 layers on the capture stream.
            prefill_scratch = (
                torch.empty((_PREFILL_BUCKET, 4096), dtype=torch.float8_e4m3fn, device=dev),
                torch.empty((_PREFILL_BUCKET, 4096), dtype=torch.float16, device=dev),
                torch.empty((_PREFILL_BUCKET,), dtype=torch.float32, device=dev),
            )
        except Exception:
            w3_mod = None
            prefill_scratch = None
    for layer in layers:
        _fuse_layer(
            layer, runner=runner, counters=counters,
            w3_mod=w3_mod, use_cached_load=use_cached_load, prefill_scratch=prefill_scratch,
        )
    if runner is not None and prefill_scratch is not None:
        runner._wave3_prefill_scratch = prefill_scratch
    original = fp8_weights._launch_config
    resources.callback(setattr, fp8_weights, "_launch_config", original)
    fp8_weights._launch_config = lambda n, k: (8, 2048, 8) if n == k == 4096 else original(n, k)
    return True


# Each phase selects a child graph on the device. A partial match restores
# checkpoint i-1 before the corrected token at i enters the causal decoder.
_BRANCH_SOURCE = r"""
#include <cuda_runtime.h>
using I = long long;
__global__ void decide(cudaGraphConditionalHandle h, I* count, const I* tokens,
                       const I* draft, int phase) {
    if (!phase) *count = 0;
    cudaGraphSetConditional(h, phase ? unsigned(*count) : unsigned(*tokens == *draft));
}
#define CHECK(expr) do { auto rc = (expr); if (rc) return int(rc); } while (0)
struct Graph {
    cudaGraph_t g = nullptr;
    ~Graph() { if (g) cudaGraphDestroy(g); }
};
static int append(cudaGraph_t g, cudaGraphNode_t &last, cudaGraph_t sub) {
    cudaGraphNode_t next;
    CHECK(cudaGraphAddChildGraphNode(&next, g, last ? &last : nullptr, last ? 1 : 0, sub));
    last = next;
    return 0;
}
extern "C" int build(cudaGraphExec_t* exec, cudaGraph_t* subs, I* count, I* tokens, I* draft) {
    Graph root;
    CHECK(cudaGraphCreate(&root.g, 0));
    cudaGraphNode_t last = nullptr;
    CHECK(append(root.g, last, subs[0]));
    for (int phase = 0; phase < 2; ++phase) {
        cudaGraphConditionalHandle h;
        CHECK(cudaGraphConditionalHandleCreate(&h, root.g));
        void* args[] = {&h, &count, &tokens, &draft, &phase};
        cudaKernelNodeParams kernel = {};
        kernel.func = (void*)decide;
        kernel.kernelParams = args;
        kernel.gridDim = kernel.blockDim = dim3(1);
        cudaGraphNode_t gate;
        CHECK(cudaGraphAddKernelNode(&gate, root.g, &last, 1, &kernel));
        cudaGraphNodeParams p = {};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.handle = h;
        p.conditional.type = phase ? cudaGraphCondTypeSwitch : cudaGraphCondTypeIf;
        p.conditional.size = phase ? 6 : 1;
        CHECK(cudaGraphAddNode(&last, root.g, &gate, nullptr, 1, &p));
        for (int i = 0; i < p.conditional.size; ++i) {
            cudaGraph_t body = p.conditional.phGraph_out[i];
            cudaGraphNode_t tail = nullptr;
            if (!phase) {
                CHECK(append(body, tail, subs[1]));
            } else {
                if (i > 0 && i < 5) CHECK(append(body, tail, subs[1+i]));
                for (int j = i; j < 4; ++j) CHECK(append(body, tail, subs[6+j]));
            }
        }
    }
    CHECK(append(root.g, last, subs[10]));
    CHECK(cudaGraphInstantiate(exec, root.g, 0));
    return 0;
}
extern "C" int build_m4(cudaGraphExec_t* exec, cudaGraph_t* subs, I* count, I* tokens, I* draft) {
    Graph root;
    CHECK(cudaGraphCreate(&root.g, 0));
    cudaGraphNode_t last = nullptr;
    CHECK(append(root.g, last, subs[0]));
    for (int phase = 0; phase < 2; ++phase) {
        cudaGraphConditionalHandle h;
        CHECK(cudaGraphConditionalHandleCreate(&h, root.g));
        void* args[] = {&h, &count, &tokens, &draft, &phase};
        cudaKernelNodeParams kernel = {};
        kernel.func = (void*)decide;
        kernel.kernelParams = args;
        kernel.gridDim = kernel.blockDim = dim3(1);
        cudaGraphNode_t gate;
        CHECK(cudaGraphAddKernelNode(&gate, root.g, &last, 1, &kernel));
        cudaGraphNodeParams p = {};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.handle = h;
        p.conditional.type = phase ? cudaGraphCondTypeSwitch : cudaGraphCondTypeIf;
        p.conditional.size = phase ? 5 : 1;
        CHECK(cudaGraphAddNode(&last, root.g, &gate, nullptr, 1, &p));
        for (int i = 0; i < p.conditional.size; ++i) {
            cudaGraph_t body = p.conditional.phGraph_out[i];
            cudaGraphNode_t tail = nullptr;
            if (!phase) {
                CHECK(append(body, tail, subs[1]));
            } else {
                if (i > 0 && i < 4) CHECK(append(body, tail, subs[1+i]));
                for (int j = i; j < 4; ++j) CHECK(append(body, tail, subs[5+j]));
            }
        }
    }
    CHECK(append(root.g, last, subs[9]));
    CHECK(cudaGraphInstantiate(exec, root.g, 0));
    return 0;
}
extern "C" int run(cudaGraphExec_t exec, cudaStream_t stream) { return cudaGraphLaunch(exec, stream); }
extern "C" int drop(cudaGraphExec_t exec) { return cudaGraphExecDestroy(exec); }
"""


@cache
def _branch_library():
    import subprocess

    with tempfile.TemporaryDirectory() as tmp:
        cu = Path(tmp) / "action.cu"
        so = cu.with_suffix(".so")
        cu.write_text(_BRANCH_SOURCE)
        nvcc = Path(os.environ["CUDA_HOME"]) / "bin/nvcc" if "CUDA_HOME" in os.environ else "nvcc"
        subprocess.run([nvcc, "-arch=sm_120a", "-O3", "-lineinfo", "--shared", "-Xcompiler=-fPIC",
                        cu, "-o", so], check=True)
        lib = ct.CDLL(str(so))
    ptr = ct.c_void_p
    lib.build.argtypes = [ct.POINTER(ptr), ct.POINTER(ptr), ptr, ptr, ptr]
    lib.build_m4.argtypes = [ct.POINTER(ptr), ct.POINTER(ptr), ptr, ptr, ptr]
    lib.run.argtypes = [ptr, ptr]
    lib.drop.argtypes = [ptr]
    return lib


def _check_cuda(rc):
    if rc:
        raise RuntimeError(f"Conditional action graph failed with CUDA error {rc}")


@cache
def _resize_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def axis(X, Y, I, W, A: tl.constexpr, B: tl.constexpr, S: tl.constexpr,
             T: tl.constexpr, P: tl.constexpr, N: tl.constexpr):
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        j = i // S % B
        base = i // (S * B) * (S * A) + i % S
        acc = tl.full((256,), 1 << (P - 1), tl.int32)
        for t in tl.static_range(T):
            q = tl.load(I + j * T + t).to(tl.int32)
            w = tl.load(W + j * T + t)
            acc += tl.load(X + base + q * S, i < N, 0).to(tl.int32) * w
        tl.store(Y + i, tl.maximum(0, tl.minimum(255, acc >> P)), i < N)

    return axis


# Preserve the encoder's uint8 rounding boundary between horizontal and vertical taps.
def _resize(x, height, width):
    from ora.inference.streaming.image_resize import _taps

    for axis, size in ((-2, width), (-3, height)):
        old = x.shape[axis]
        if old == size:
            continue
        idx, weights, shift = _taps(old, size, x.device)
        shape = list(x.shape)
        shape[axis] = size
        y = x.new_empty(shape)
        _resize_kernel()[((y.numel() + 255) // 256,)](
            x, y, idx, weights, old, size, x.stride(axis), idx.shape[1], shift, y.numel())
        x = y
    return x


class _CameraPixels:
    # Use the encoder's verified resize, patch geometry and normalization on either role.
    def __init__(self, grid, patch, temporal, merge, stats, device="cuda"):
        import torch

        _, self.height, self.width = map(int, grid[0])
        self.patch, self.temporal, self.merge = patch, temporal, merge
        self.mean, self.std = [torch.tensor(v, device=device, dtype=torch.bfloat16)[:, None] for v in stats]

    def __call__(self, host):
        h, w, p, t, m = self.height, self.width, self.patch, self.temporal, self.merge
        x = _resize(host.to(self.mean.device, non_blocking=True), h * p, w * p)
        x = x.permute(0, 3, 1, 2).unsqueeze(1).expand(-1, t, -1, -1, -1)
        x = x.reshape(len(host), t, 3, h // m, m, p, w // m, m, p).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        x = x.reshape(-1, 3, t * p * p).bfloat16() / 255.0
        return ((x - self.mean) / self.std).view(-1, 3 * t * p * p)


class _Camera:
    def __init__(self, encoder, obs, prepared, layout):
        import torch

        self.encoder = encoder
        self.shape = obs.images[0].shape
        self.camera_keys = tuple(getattr(encoder, "_camera_keys", ()) or ())
        self.host = torch.empty((3, *self.shape), dtype=torch.uint8, pin_memory=True)
        self.images = self.host.numpy()
        self.tokens = prepared.input_ids.pin_memory()
        start = layout.prefix_input_ids.numel()
        end = len(self.tokens) - layout.suffix_input_ids.numel()
        self.state = self.tokens[start:end].numpy()
        self.transform = _CameraPixels(*encoder._cuda_image_shapes[self.shape], encoder._adapter._image_stats)

    def fill(self, obs):
        if len(self.shape) != 3 or self.shape[2] != 3:
            return False
        expected_keys = getattr(self, "camera_keys", ())
        obs_keys = getattr(obs, "camera_keys", None)
        if expected_keys and obs_keys is not None and tuple(obs_keys) != tuple(expected_keys):
            return False
        if len(obs.images) != 3 or any(x.shape != self.shape or x.dtype != "uint8" for x in obs.images):
            return False
        text = self.encoder._state_text(obs)
        state = self.encoder._adapter.processor.tokenizer.encode(text, add_special_tokens=False)
        if len(state) != len(self.state):
            return False
        self.state[:] = state
        # In-place copy into self.host preserves the pinned buffer pointers captured by CUDA Graphs.
        for i, image in enumerate(obs.images):
            self.images[i] = image
        return True

    def pixels(self, count=3):
        return self.transform(self.host[:count])


def _vision_forward(model, grid, *, use_w16a16: bool = True, counters: dict[str, Any] | None = None,
                    engine_cache: dict[Any, Any] | None = None):
    import torch
    from sglang.srt.models.qwen3_vl import prepare_vision_attention_metadata

    if (use_w16a16 and os.environ.get("ORA_VIT_W16A16", "1") == "1"
            and (os.environ.get("ORA_OPT_KERNELS", "1") == "1"
                 or os.environ.get("ORA_THINKER_SM120_KERNELS") == "1")
            and torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
        try:
            from ora_ora.kernels import VitW16A16SM120Engine

            grid_key = tuple(tuple(int(v) for v in g) for g in grid)
            engine = engine_cache.get(grid_key) if engine_cache is not None else None
            if engine is None:
                engine = VitW16A16SM120Engine(model, grid, mode="w16a16_v4")
                if engine_cache is not None:
                    engine_cache[grid_key] = engine
            if counters is not None:
                counters["vit_w16a16_active"] = True

            def forward_w16a16(pixels):
                if counters is not None:
                    counters["vit_w16a16_hits"] = counters.get("vit_w16a16_hits", 0) + 1
                return engine.forward(pixels)

            return forward_w16a16, BACKEND_W16A16_V4
        except Exception:
            if counters is not None:
                counters["vit_w16a16_active"] = False

    interpolate = (model.fast_pos_embed_interpolate_vectorized if model._use_vectorized_pos_embed(len(grid))
                   else model.fast_pos_embed_interpolate_from_list)
    pos = interpolate(grid)
    cos, sin = model.rot_pos_emb(grid)
    lengths = [h * w for t, h, w in grid for _ in range(t)]
    cu = torch.tensor([0, *lengths], device=model.device).cumsum(0, dtype=torch.int32)
    meta = prepare_vision_attention_metadata(cu, device=model.device)

    def forward(pixels):
        x = model.patch_embed(pixels)
        x += pos
        return model._one_model_forward_tail(x.unsqueeze(1), cu, cos, sin, meta)

    return forward, BACKEND_STOCK_BF16


def _record(fn, *, keep_graph=True):
    import torch

    graph = torch.cuda.CUDAGraph(keep_graph=keep_graph)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            fn()
            with torch.cuda.graph(graph, stream=stream):
                fn()
    finally:
        torch.cuda.current_stream().wait_stream(stream)
    return graph


class _SplitVision:
    # Both graphs and the peer upload write in stream order before the action graph.
    def __init__(self, runner, camera, grid, num_tokens, make_vision):
        self.paths = VisionPeerPaths.from_socket(runner.config.vision_peer_socket)
        self.deadline_ms = runner.config.vision_peer_deadline_ms
        self.client = None
        self.vision3, self.backend = make_vision(grid)
        self.embeddings = runner._torch.empty((num_tokens, 4096), device=runner.device, dtype=runner._torch.bfloat16)
        self.local_graph = _record(lambda: self.embeddings.copy_(self.vision3(camera.pixels())), keep_graph=False)
        self.fast_graph = None
        if len(grid) != 3 or not grid[0] == grid[1] == grid[2] or not num_tokens or num_tokens % 3:
            return
        rows = num_tokens // 3
        self.spec = VisionPeerSpec(cam_shape=tuple(camera.shape), emb_shape=(rows, 4096))
        self.cam01, self.cam2 = camera.images[:2], camera.images[2]
        self.prefix, self.tail = self.embeddings[:2 * rows], self.embeddings[2 * rows:]
        try:
            self.vision2, backend2 = make_vision(grid[:2])
            if backend2 == self.backend:
                self.fast_graph = _record(lambda: self.prefix.copy_(self.vision2(camera.pixels(2))), keep_graph=False)
        except (ValueError, RuntimeError, ImportError):
            # An unsupported two-camera shape must leave the local graph usable.
            self.vision2 = None

    def _local(self):
        self.local_graph.replay()
        return self.embeddings

    def _launch(self, _cam01):
        self.fast_graph.replay()
        return self.prefix

    def _join(self, _prefix, shm):
        self.tail.copy_(shm.output_t, non_blocking=True)
        return self.embeddings

    def _dispatch(self):
        if self.fast_graph is None:
            return None
        try:
            if self.client is None:
                self.client = VisionPeerClient(self.paths, spec=self.spec)
            if self.client.shm.is_shutdown_requested():
                self.close()
                return None
            return self.client.encode_3cam(
                self.cam01, self.cam2, local_2cam_launch_fn=self._launch,
                local_3cam_fn=self._local, join_fn=self._join,
                backend=self.backend, deadline_ms=self.deadline_ms,
            ).path
        except (OSError, ValueError, RuntimeError):
            self.close()
            return None

    def run(self, runner):
        path = self._dispatch()
        if path == "offload_2plus1":
            runner._bump_diag("vision_peer_offloads")
            return
        if path is None:
            self._local()
        elif path in ("local_fallback_busy", "local_fallback_rejected_busy"):
            runner._bump_diag("vision_peer_busy_skips")
        runner._bump_diag("vision_peer_fallbacks")

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None


class _FixedAction:
    split_vision = None
    prefix_meta = None

    # SGLang owns the static batch. Keep every tensor referenced by raw child graphs alive.
    def __init__(self, runner, camera, prepared, positions, position, batch):
        torch = runner._torch
        self.prefix = runner.resident_tokens, runner.next_position
        self.camera = camera
        self.prepared = prepared
        self.prefix_meta = meta = runner._capture_prefix
        self.batch = batch if meta is None else meta.bind_prefill(batch)
        self.positions = positions if meta is None else meta.mrope[:, :_LIVE_ROWS]
        self.stream = torch.cuda.current_stream()
        self.lib = _branch_library()
        self.handle = ct.c_void_p()
        backend = runner.model_runner.attn_backend
        self.linear = backend.linear_attn_backend.prefill_graph_metadata
        base = runner.resident_tokens + len(camera.tokens)
        if meta is None:
            wrappers = backend.full_attn_backend.forward_metadata.prefill_wrappers
            self.plans = [vars(wrapper).copy() for wrapper in wrappers]
            self.indptr = self.plans[0]["_paged_kv_indptr_buf"]
            self.saved_ptr = self.indptr.clone()
            if self.saved_ptr[1].item() != base:
                raise RuntimeError("Unexpected prefill KV plan")
        self.verify_width = runner.config.verify_width
        self.block = runner._block(base, position, self.verify_width)
        self.draft = torch.zeros_like(runner.tokens)
        self.host = torch.empty_like(runner.tokens, device="cpu", pin_memory=True)
        self.count = torch.empty((), dtype=torch.long, pin_memory=True)
        self.route_gpu = torch.zeros(3, dtype=torch.float32, device=runner.device)
        self.route_host = torch.zeros(3, dtype=torch.float32, device="cpu", pin_memory=True)
        self.guard_fired_host = torch.zeros(1, dtype=torch.long, device="cpu", pin_memory=True)
        self.capture(runner)

    def rebase(self, runner, prepared):
        meta = self.prefix_meta
        if meta is None or not runner._can_rebase_prefix():
            return False
        delta_pos = runner.next_position - self.prefix[1]
        end = runner.resident_tokens + _LIVE_ROWS + 7
        if (end > min(runner.config.max_context_tokens, meta.kv_indices.numel())
                or meta.position + delta_pos + 7 > runner._rotary_capacity
                or int((prepared.input_ids == runner.policy.image_token_id).sum()) != len(self.index)):
            return False
        meta.rebase(runner, delta_pos)
        for block in runner._blocks.values():
            if block.prefix_meta is meta:
                block.key = meta.base + block.offset, meta.position + block.offset
        # Only a fallback GDN layer reads the shared prefill tables overwritten by the opening.
        if not runner._sm120_gdn_complete:
            runner._prime_fixed(self.prepared, self.positions)
            if runner._fixed is not self:
                return False
        self.prefix = runner.resident_tokens, runner.next_position
        return True

    def capture(self, runner):
        import flashinfer
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

        torch, tokens, block = runner._torch, runner.tokens, self.block
        model = runner.model_runner.model
        prefill = runner.model_runner.prefill_cuda_graph_runner
        batch = self.batch
        grid = self.prepared.image_grid_thw.tolist()
        make_vision = partial(
            _vision_forward, model.visual,
            use_w16a16=runner.config.vit_w16a16, counters=runner._diag,
            engine_cache=getattr(runner, "_vit_w16a16_cache", None),
        )
        self.ids = (self.camera.tokens.to(runner.device) if self.prefix_meta is None
                    else batch.input_ids[:_LIVE_ROWS])
        mask = self.camera.tokens == runner.policy.image_token_id
        self.index = mask.nonzero().flatten().to(runner.device)
        if runner.config.vision_peer_socket:
            self.split_vision = _SplitVision(runner, self.camera, grid, len(self.index), make_vision)
        else:
            self.vision, _ = make_vision(grid)
        decoder = runner.fsq_decoder
        self.offsets = torch.tensor(decoder._slot_offsets, device=runner.device) + decoder._base_len

        def start():
            if self.prefix_meta is None:
                self.indptr.copy_(self.saved_ptr)
            block.ids.copy_(self.draft[:self.verify_width])
            self.ids.copy_(self.camera.tokens, non_blocking=True)
            images = (self.split_vision.embeddings if self.split_vision is not None
                      else self.vision(self.camera.pixels()))
            embeddings = model.model.embed_tokens(self.ids)
            embeddings.index_copy_(0, self.index, images)
            batch.input_embeds[:_LIVE_ROWS].copy_(embeddings)
            runner._in_fixed_prefill = True
            try:
                with prefill.model_context(), prefill._prefill_forward_context(
                        batch, num_tokens=_PREFILL_BUCKET, raw_num_tokens=_LIVE_ROWS):
                    hidden = model.model(batch.input_ids, batch.mrope_positions, batch, input_embeds=batch.input_embeds)
                    if isinstance(hidden, tuple):
                        hidden = hidden[0]
            finally:
                runner._in_fixed_prefill = False
            logits = model.logits_processor._compute_lm_head(hidden[_LIVE_ROWS-1:_LIVE_ROWS], model.lm_head)[0]
            tokens[:1].copy_(_pick_slot(logits, runner.allowed[0], 0, runner))
            if runner._rooted_verify:
                _root_verify_draft(tokens, self.draft, block.ids)
            scores = logits.index_select(0, runner.allowed[0]).float()
            think = logits[runner.policy.protocol.think_token_id].float().reshape(1)
            route = torch.cat((think, scores))
            logp = scores.log_softmax(0)
            self.route_gpu[0].copy_(route.softmax(0)[0])
            self.route_gpu[1].copy_((route.argmax() == 0).float())
            self.route_gpu[2].copy_(-(logp.exp() * logp).sum())

        def restore(i):
            for live, checkpoints in zip(block.live, block.saves, strict=True):
                live.copy_(checkpoints[i])

        def decode(i, row):
            with forward_context(ForwardContext(attn_backend=block.backend), forward_batch=row):
                hidden = model.model(input_ids=row.input_ids, positions=row.mrope_positions, forward_batch=row)
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
                logits = model.logits_processor._compute_lm_head(hidden, model.lm_head)[0]
                tokens[i+1:i+2].copy_(_pick_slot(logits, runner.allowed[i+1], i + 1, runner))

        def finish():
            self.draft.copy_(tokens)
            actions = decoder._forward_gpu((tokens - self.offsets).reshape(1, 5))
            self.host.copy_(tokens, non_blocking=True)
            self.count.copy_(block.accepted, non_blocking=True)
            self.route_host.copy_(self.route_gpu, non_blocking=True)
            if getattr(runner, "_anti_stall_enabled", False):
                self.guard_fired_host.copy_(runner._guard_fired, non_blocking=True)
            decoder._host_out.copy_(actions, non_blocking=True)

        with ExitStack() as scope:
            if runner.config.strict_bf16_vit:
                runner._diag["vit_bf16_verified"] = verify_strict_bf16_vit(model.visual)
            packed = False
            try:
                self.packed = _PackedPrefill(torch, runner.device, counters=runner._diag)
                packed = True
            except Exception:
                packed = False
            w8a8_prefill = None
            w8a16_prefill = None
            if runner.config.w8a8 and not runner.config.fp8_fp16acc_prefill:
                try:
                    w8a8_prefill = _W8A8Prefill(runner.device, counters=runner._diag)
                except Exception:
                    w8a8_prefill = None
            elif (not runner.config.w8a8 and not runner.config.fp8_fp16acc_prefill
                  and os.environ.get("ORA_W8A16_PREFILL_SM120", "1").strip().lower() in ("1", "true", "yes", "on")):
                try:
                    w8a16_prefill = _W8A16Prefill(runner.device, counters=runner._diag)
                except Exception:
                    w8a16_prefill = None
            for module in model.model.modules():
                method = getattr(module, "quant_method", None)
                kind = type(method).__name__
                if (packed and kind == "ModelOptFp4LinearMethod"
                        and module.weight.shape in ((24576, 2048), (4096, 6144))
                        and not getattr(module, "weights_padding_cols", 0)):
                    projection = self.packed
                elif kind == "TargetRowMethod" and runner.config.fp8_fp16acc_prefill:
                    projection = _DualProjection()
                elif kind == "TargetRowMethod" and w8a8_prefill is not None:
                    projection = w8a8_prefill
                elif kind == "TargetRowMethod" and w8a16_prefill is not None:
                    projection = w8a16_prefill
                elif (kind == "TargetRowMethod" and not runner.config.w8a8
                      and module.weight.shape == (64, 4096)):
                    projection = _NarrowPrefill()
                else:
                    continue
                scope.callback(setattr, module, "quant_method", method)
                module.quant_method = projection
            prev_lin_mode = getattr(runner, "_fixed_prefill_linear_mode", None)
            runner._fixed_prefill_linear_mode = (
                "w8a8" if w8a8_prefill is not None else ("w8a16" if w8a16_prefill is not None else None)
            )
            scope.callback(setattr, runner, "_fixed_prefill_linear_mode", prev_lin_mode)
            self.graphs = [_record(start), block.graph]
        restore_count = self.verify_width - 1
        self.graphs.extend(_record(partial(restore, i)) for i in range(restore_count))
        self.rows = []
        for i in range(4):
            row = copy(block.rows[i])
            if self.prefix_meta is None:
                row.positions = block.batch.positions[i:i+1]
                row.mrope_positions = row.positions.repeat(3, 1)
                row.seq_lens = row.seq_lens.new_full((1,), block.key[0] + i + 1)
                row.seq_lens_cpu = row.seq_lens_cpu.new_full((1,), block.key[0] + i + 1)
                block.full.forward_metadata = block.metadata[i]
            else:
                self.prefix_meta.bind_decode(row, i, 1)
            row.input_ids = tokens[i:i+1]
            self.rows.append(row)
            self.graphs.append(_record(partial(decode, i, row)))
        self.graphs.append(_record(finish))
        self.stream.synchronize()
        n_graphs = len(self.graphs)
        graphs = (ct.c_void_p * n_graphs)(*(g.raw_cuda_graph() for g in self.graphs))
        builder = self.lib.build_m4 if self.verify_width == 4 else self.lib.build
        _check_cuda(builder(ct.byref(self.handle), graphs, block.accepted.data_ptr(),
                            tokens.data_ptr(), self.draft.data_ptr()))

    def run(self, runner, start):
        timing = runner._host_timing
        runner._prepare_anti_stall()
        if runner.verifier.previous is None:
            self.draft.fill_(-1)
        elif runner.verifier.previous is not self.draft:
            self.draft.copy_(runner.verifier.previous)
        if runner._guard_blocks_verify():
            self.draft[0] = -1
        if timing:
            prepared = time.perf_counter()
        if self.split_vision is not None:
            self.split_vision.run(runner)
        _check_cuda(self.lib.run(self.handle, self.stream.cuda_stream))
        if timing:
            submitted = time.perf_counter()
        self.stream.synchronize()
        if timing:
            synced = time.perf_counter()
        runner.verifier.previous = self.draft
        count = int(self.count.item())
        verify_w = getattr(self, "verify_width", 5)
        if not 0 <= count <= verify_w:
            raise RuntimeError("Invalid conditional action prefix")
        consumed = 5 if (verify_w == 5 and count == 5) else 4
        base, position = self.block.key
        runner.suffix.defer(base + consumed, position + consumed, include_last=consumed == 4)
        runner.physical_tokens += len(self.camera.tokens) + consumed
        runner.turn += 1
        runner._bump_diag("fixed_graph_replays")
        route_host = getattr(self, "route_host", None)
        if route_host is not None:
            prob, wanted, entropy = route_host.tolist()
            runner._last_route_stats = {
                "server.p_think": float(prob),
                "server.want_think": bool(wanted >= 0.5),
                "server.action_entropy_h0": float(entropy),
            }
        tokens = self.host.tolist()
        runner._record_verify(count, tokens, verify_w)
        if getattr(runner, "_anti_stall_enabled", False):
            runner._update_anti_stall(tokens, bool(self.guard_fired_host.item()))
        actions = runner.fsq_decoder._host_out.numpy().copy()
        end = time.perf_counter()
        if timing:
            runner._diag.update(
                camera_fill_us=runner._camera_fill_s * 1e6,
                prep_us=(prepared - start - runner._camera_fill_s) * 1e6,
                graph_submit_us=(submitted - prepared) * 1e6,
                sync_us=(synced - submitted) * 1e6,
                post_us=(end - synced) * 1e6,
            )
        return DirectStepResult(tokens, actions, (end - start) * 1000, True, consumed - count, count)

    def close(self):
        if self.split_vision is not None:
            self.split_vision.close()
        if self.handle:
            _check_cuda(self.lib.drop(self.handle))
            self.handle = ct.c_void_p()


class DirectActorRunner:
    _fixed = None
    _capture_prefix = None
    _sm120_attn_kernels = False
    _sm120_attn_complete = False
    _sm120_gdn_complete = False
    _can_capture = False
    _rooted_verify = False
    _host_timing = False
    _camera_fill_s = 0.0

    # Own one worker, a permanent request slot and one CUDA stream per Actor process.
    def __init__(self, config: DirectActorConfig):
        self.config = config
        self._rooted_verify = config.target_rooted_verify and config.verify_width == 4
        self._host_timing = os.environ.get("ORA_HOST_TIMING_BREAKDOWN") == "1"
        self.suffix = LazySuffixCache()
        self.verifier = TemporalRepeatVerifier()
        self._blocks: dict[int, _ActionBlock] = {}
        self._closed = False
        self.gdn_ring = None
        self._in_fixed_prefill = False
        self._active_action_block = None
        self._vit_w16a16_cache: dict[Any, Any] = {}
        self._diag: dict[str, Any] = {
            "fixed_graph_replays": 0,
            "fixed_graph_captures": 0,
            "prefix_invariant_reuses": 0,
            "generic_prefill_fallbacks": 0,
            "w4a4_decode_hits": 0,
            "w4a4_prefill_hits": 0,
            "w8a16_decode_hits": 0,
            "w8a16_prefill_hits": 0,
            "w8a8_prefill_hits": 0,
            "gdn_sm120_hits": 0,
            "gdn_sm120_prefill_hits": 0,
            "gdn_sm120_decode_hits": 0,
            "wave3_epilogue_hits": 0,
            "wave3_silu_fp4_hits": 0,
            "wave3_norm_quant_hits": 0,
            "attn_sm120_hits": 0,
            "attn_sm120_prefill_hits": 0,
            "attn_sm120_decode_hits": 0,
            "vit_bf16_verified": False,
            "vit_w16a16_active": False,
            "vit_w16a16_hits": 0,
            "verify_width": self.config.verify_width,
            "verify_accept_hist": [0] * (self.config.verify_width + 1),
            "rooted_verify_hits": 0,
            "vision_peer_offloads": 0,
            "vision_peer_fallbacks": 0,
            "vision_peer_busy_skips": 0,
            "post_response_suffix_flushes": 0,
            "anti_stall_guard_fires": 0,
        }
        self._resources = ExitStack()
        try:
            self._start()
            self.reset_episode()
        except BaseException:
            self.close()
            raise

    def _set_env(self, values: dict[str, str]) -> None:
        for key, value in values.items():
            if key in os.environ:
                self._resources.callback(os.environ.__setitem__, key, os.environ[key])
            else:
                self._resources.callback(os.environ.pop, key, None)
            os.environ[key] = value

    def _start(self) -> None:
        self._set_env(self.config.environment())
        import sitecustomize  # noqa: F401  Ora overlay must precede SGLang.
        import serve
        import torch
        from ora_ora.serving.fsq_gpu_decode import FsqGpuGraphDecoder

        if torch.distributed.is_initialized():
            raise RuntimeError("DirectActor needs its own worker process")
        self._torch = torch
        checkpoint = Path(self.config.checkpoint).resolve()
        self.policy = serve.Policy(checkpoint, max_input_tokens=self.config.max_context_tokens)
        protocol = self.policy.protocol
        if len(protocol.action_schedule) != 5:
            raise ValueError("DirectActor requires the five-slot NVFP4 policy")
        vocab = {token for slot in protocol.action_schedule[1:] for token in slot}
        vocab.update((protocol.stop_token_id, self.policy.newline_token_id,
                      self.policy.terminal_id, self.policy.terminal_b_id))
        self._set_env({
            "OMNI_KEEP_ROUTES": f"{protocol.think_token_id},{self.policy.reply_start_id}",
            "OMNI_ACTION_VOCAB": ",".join(map(str, sorted(vocab))),
        })
        self._start_worker(self._settings(serve, checkpoint))
        self._allocate()
        self._sm120_gdn_kernels = _install_sm120_gdn_kernels(self, self._resources, counters=self._diag)
        self._sm120_attn_kernels = _install_sm120_attn_kernels(self, self._resources, counters=self._diag)
        self.fsq_decoder = FsqGpuGraphDecoder.from_policy(self.policy, device=self.device)
        self._resources.callback(self.fsq_decoder.close)
        self._jpeg = self._resources.enter_context(ThreadPoolExecutor(max_workers=3))
        if self.config.enable_gdn_ring:
            self._open_ring()

    def _settings(self, serve, checkpoint: Path) -> dict[str, Any]:
        from ora.rl.rollout.sglang_serving import _ENGINE_CONTEXT_HEADROOM, SglangServingCfg

        size = self.config.max_context_tokens
        serving = SglangServingCfg(
            max_context_tokens=size, max_running_requests=1,
            max_total_tokens=size + _ENGINE_CONTEXT_HEADROOM,
            mem_fraction_static=self.config.mem_fraction, attention_backend="flashinfer",
        )
        settings = serving.engine_settings(checkpoint)
        shapes = tuple((*map(int, c.split("=")[1].split("x")), 3) for c in serve.DEFAULT_CAMERAS)
        graphs = serve.graph_config(self.policy, shapes, 1, "breakable")
        if self.config.lazy_suffix or self.config.temporal_repeat:
            # The 917-token observation otherwise pads to 1152 rows.
            graphs["prefill"]["bs"] = sorted(set(graphs["prefill"]["bs"]) | {_PREFILL_BUCKET})
        settings.update(
            cuda_graph_config=graphs, chunked_prefill_size=16384, enable_deterministic_inference=False,
            skip_tokenizer_init=True, one_model_vision_tail_graph=not self.config.persistent_action_graph,
            mm_attention_backend="fa4",
            enable_mixed_chunk=True, disable_overlap_schedule=True, quantization="modelopt_fp4",
            fp4_gemm_runner_backend="flashinfer_cutlass",
        )
        return settings

    def _start_worker(self, settings: dict[str, Any]) -> None:
        from sglang.srt.model_executor import one_model_vision_tail
        from ora_ora.serving.vision_graph_sm120 import install_vision_tail_fa4

        install_vision_tail_fa4(one_model_vision_tail)
        from sglang.kernels.ops.mamba import triton_ops
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.distributed import bootstrap, parallel_state
        from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
        from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
        from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
        from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
        from sglang.srt.managers.tp_worker import TpModelWorker
        from sglang.srt.plugins import load_plugins
        from sglang.srt.runtime_context import SpawnRanks, publish
        from sglang.srt.server_args import ServerArgs

        load_plugins()
        init_mm_embedding_cache(0)
        args = ServerArgs(**settings)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        directory = self._resources.enter_context(tempfile.TemporaryDirectory(prefix="ora_direct_"))
        self._set_env({
            "SGLANG_HOST_IP": "127.0.0.1", "HOST_IP": "127.0.0.1",
            "SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE": (Path(directory) / "init").as_uri(),
        })
        # Publish rank metadata only. No scheduler, tokenizer or detokenizer processes.
        publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, dp_rank=0, gpu_id=0))
        model_config = ModelConfig.from_server_args(args)
        self._resources.callback(parallel_state.destroy_distributed_environment)
        bootstrap.init_parallel_runtime(server_args=args, device="cuda", dist_port=port)
        self._resources.callback(parallel_state.destroy_model_parallel)
        bootstrap.init_layer_runtime(model_config=model_config)
        init_mamba = getattr(triton_ops, "initialize_mamba_selective_state_update_backend", None)
        if init_mamba is not None:
            init_mamba(args)
        initialize_fp8_gemm_config()
        initialize_fp4_gemm_config()
        initialize_bf16_gemm_config()
        self.worker = TpModelWorker(server_args=args, gpu_id=0, nccl_port=port)
        self.model_runner = self.worker.model_runner
        self.model_runner.account_preloaded_weights(self.worker.preloaded_weights_bytes)
        self.worker.alloc_memory_pool()
        self.worker.init_attention_backends()
        torch = self._torch
        nvcc = Path(os.environ["CUDA_HOME"]) / "bin/nvcc" if "CUDA_HOME" in os.environ else "nvcc"
        if (self.config.persistent_action_graph and self.config.lazy_suffix and self.config.temporal_repeat
                and torch.cuda.get_device_capability() == (12, 0) and shutil.which(nvcc)
                and hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph")
                and int(torch.version.cuda.split(".")[0]) >= 13):
            self._can_capture = _install_fusions(
                self.model_runner.model, self._resources, runner=self, counters=self._diag
            )
        if self.config.strict_bf16_vit:
            self._diag["vit_bf16_verified"] = verify_strict_bf16_vit(self.model_runner.model.visual)
        self._sm120_decode_kernels = _install_sm120_decode_kernels(self._resources, counters=self._diag)
        self.worker.init_cuda_graphs()
        if getattr(self.model_runner.token_to_kv_pool, "post_capture_active", False):
            self.model_runner.post_capture_resize_kv_pool()

    def _allocate(self) -> None:
        torch = self._torch
        self.device = torch.device("cuda:0")
        pool = self.req_pool = self.model_runner.req_to_token_pool
        self.mamba_pool = pool.mamba_pool
        if self.mamba_pool.enable_linear_replayssm:
            raise ValueError("DirectActor requires ordinary GDN state")
        # Slot zero is reserved for padding in both pools.
        req = next((slot for slot in pool.free_slots if slot != 0), None)
        if req is None:
            raise RuntimeError("No free request slot")
        pool.free_slots.remove(req)
        slot = pool.mamba_allocator.alloc(1)
        if slot is not None and int(slot[0]) == 0:
            slot = pool.mamba_allocator.alloc(1)
        if slot is None or int(slot[0]) <= 0:
            raise RuntimeError("No free GDN slot")
        self.mamba_pool_idx = int(slot[0])
        pool.req_index_to_mamba_index_mapping[req] = self.mamba_pool_idx
        size = self.config.max_context_tokens
        kv = self.model_runner.token_to_kv_pool_allocator.alloc(size)
        if kv is None:
            raise RuntimeError("Insufficient KV capacity for DirectActor")
        self._kv = kv.to(device=self.device, dtype=torch.long)
        pool.req_to_token[req, :size] = self._kv

        self._req_cpu = torch.tensor([req], dtype=torch.long)
        self._req = self._req_cpu.to(self.device)
        self._retained = [torch.tensor([value], device=self.device) for value in (False, True)]
        self._input = torch.zeros(1, dtype=torch.long, device=self.device)
        self._length = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._length_cpu = torch.zeros(1, dtype=torch.int32)
        self._position = torch.zeros_like(self._input)
        self._mrope = torch.zeros((3, 1), dtype=torch.long, device=self.device)
        self._start_loc = torch.zeros_like(self._length)
        self._extend_len = torch.zeros_like(self._length)
        self._prefix_len = torch.zeros_like(self._length)
        protocol = self.policy.protocol
        self.terminators = torch.tensor([protocol.stop_token_id, self.policy.newline_token_id],
                                        dtype=torch.long, device=self.device)
        self.allowed = [torch.tensor(slot, dtype=torch.long, device=self.device)
                        for slot in protocol.action_schedule]
        self.tokens = torch.zeros(len(self.allowed), dtype=torch.long, device=self.device)
        self._init_anti_stall()

    def _init_anti_stall(self) -> None:
        torch = self._torch
        self._anti_stall_enabled = bool(
            self.config.prevent_repeats
            or self.config.adaptive_action_temperature
            or self.config.base_action_temperature > 0.0
        )
        self._repeat_slot = len(self.allowed) - 1
        self._prev_action: list[int] | None = None
        self._next_temp = float(self.config.base_action_temperature)
        if not self._anti_stall_enabled:
            return

        # One pinned transfer: slot, previous IDs, zeroed fired flag, FP32 temperature.
        host = self._guard_host = torch.zeros(
            len(self.allowed) + 3, dtype=torch.long, device="cpu", pin_memory=self.device.type == "cuda"
        )
        self._guard_inputs = host[:-2].numpy()
        self._guard_inputs.fill(-1)
        self._guard_host_temp = host[-1:].view(torch.float32).numpy()
        self._guard_host_temp[0] = self._next_temp
        meta = self._guard_meta = host.to(self.device, copy=True)
        self._guard_slot, self._guard_prev = meta[:1], meta[1:-2]
        self._guard_fired = meta[-2:-1]
        self._guard_temp = meta[-1:].view(torch.float32)[:1]
        sizes = [len(a) for a in self.allowed[1:]]
        self._guard_noise = torch.zeros(sum(sizes), dtype=torch.float32, device=self.device)
        self._guard_gumbel = (None, *self._guard_noise.split(sizes))

    def _open_ring(self) -> None:
        from ora_ora.serving.gdn_transport_ring import (
            GdnTensorSpec, PinnedShmGdnRing, resolve_ring_shm_path,
        )

        spec = GdnTensorSpec.from_mamba_pool(self.mamba_pool, self.mamba_pool_idx,
                                             ring_slots=self.config.ring_slots)
        if spec != GdnTensorSpec(ring_slots=self.config.ring_slots):
            raise ValueError("Expected the canonical 24-layer Ora GDN layout")
        shared = os.environ.get("ORA_GDN_RING_PATH") or os.environ.get("ORA_GDN_PAIR_ID")
        path = resolve_ring_shm_path(pair_id=None if shared else f"direct_{os.getpid()}")
        self.gdn_ring = PinnedShmGdnRing(path, spec=spec, role="actor", device=self.device,
                                         create=True, unlink_on_close=not shared)
        self._resources.callback(self.gdn_ring.close)

    def _live_state(self):
        cache = self.mamba_pool.mamba_cache
        return [t[:, self.mamba_pool_idx] for t in (*cache.conv, cache.temporal)]

    @_inference
    def reset_episode(self) -> None:
        self.suffix.reset()
        self.verifier.reset()
        if hasattr(self, "_guard_slot"):
            self._repeat_slot = len(self.allowed) - 1
            self._prev_action = None
            self._next_temp = float(self.config.base_action_temperature)
            self._guard_inputs.fill(-1)
            self._guard_slot.fill_(-1)
            self._guard_prev.fill_(-1)
            self._guard_fired.zero_()
            self._guard_temp.fill_(self._next_temp)
        for tensor in self._live_state():
            tensor.zero_()
        window = getattr(self.mamba_pool.mamba_cache, "intermediate_conv_window", None)
        if window is not None:
            for w in (window if isinstance(window, (list, tuple)) else (window,)):
                w[:, self.mamba_pool_idx].zero_()
        self.resident_tokens = self.next_position = self.physical_tokens = self.turn = 0
        self._last_route_stats = {}
        self._episode_guard_start = getattr(self, "_diag", {}).get("anti_stall_guard_fires", 0)

    def _batch(self, mode, ids, start, length, length_cpu, positions, mrope, **extras):
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        end = start + ids.numel()
        batch = ForwardBatch(
            forward_mode=mode, global_forward_mode=mode, batch_size=1, input_ids=ids,
            req_pool_indices=self._req, out_cache_loc=self._kv[start:end],
            seq_lens=length, seq_lens_cpu=length_cpu, seq_lens_sum=end,
            positions=positions, mrope_positions=mrope, return_logprob=False,
            is_prefill_only=False, spec_algorithm=SpeculativeAlgorithm.NONE,
            capture_hidden_mode=CaptureHiddenMode.NULL, return_hidden_states_before_norm=False,
            lora_ids=[None], rids=[f"direct:{self.turn}"], **extras,
        )
        translator = self.model_runner.kv_index_translator
        translator.own_plan(batch).bind(batch, translator, cols=None)
        batch._init_num_token_non_padded(device=self.device, is_draft_worker=False)
        return batch

    def _decode_batch(self, index, position):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        self._length.fill_(index + 1)
        self._length_cpu[0] = index + 1
        self._position.fill_(position)
        self._mrope.fill_(position)
        return self._batch(
            ForwardMode.DECODE, self._input, index, self._length, self._length_cpu,
            self._position, self._mrope, is_extend_in_batch=False, can_run_decode_cuda_graph=True,
        )

    def _extend(self, prepared, ids, positions, *, reserve: int, capture_hidden_mode=None):
        from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem, MultimodalInputs
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        torch = self._torch
        prefix = self.resident_tokens
        count = ids.numel()
        end = prefix + count
        if end + reserve > self.config.max_context_tokens:
            raise ValueError("Turn exceeds the static KV window")
        mm = None
        if prepared.pixel_values is not None and prepared.image_grid_thw is not None:
            image_id = self.policy.image_token_id
            item = MultimodalDataItem(
                modality=Modality.IMAGE, hash=self.turn + 1, feature=prepared.pixel_values,
                pad_value=image_id, offsets=_image_spans(ids.tolist(), image_id, prefix),
                model_specific_data={"image_grid_thw": prepared.image_grid_thw},
            )
            mm = [MultimodalInputs(mm_items=[item], im_token_id=image_id)]
        batch = self._batch(
            ForwardMode.EXTEND, ids.to(self.device, dtype=torch.long, non_blocking=True), prefix,
            torch.tensor([end], dtype=torch.int32, device=self.device), torch.tensor([end], dtype=torch.int32),
            torch.arange(prefix, end, device=self.device),
            positions.to(self.device, dtype=torch.long, non_blocking=True),
            req_pool_indices_cpu=self._req_cpu, extend_num_tokens=count,
            extend_seq_lens=self._extend_len.fill_(count), extend_prefix_lens=self._prefix_len.fill_(prefix),
            extend_start_loc=self._start_loc, extend_seq_lens_cpu=[count], extend_prefix_lens_cpu=[prefix],
            extend_logprob_start_lens_cpu=[0], mm_inputs=mm,
            retained_recurrent_state=self._retained[self.physical_tokens > 0],
            is_extend_in_batch=True, can_run_decode_cuda_graph=False, can_run_dp_prefill_cuda_graph=True,
            contains_last_prefill_chunk=True,
        )
        if capture_hidden_mode is not None:
            batch.capture_hidden_mode = capture_hidden_mode
        return self.model_runner.forward(batch)

    def _observation(self, jpegs, state):
        from ora.inference.streaming.backend import StreamingObservation

        if isinstance(jpegs, StreamingObservation):
            return jpegs
        if hasattr(jpegs, "as_streaming_observation"):
            return jpegs.as_streaming_observation(StreamingObservation)
        images = tuple(self._jpeg.map(_decode_jpeg, jpegs))
        return StreamingObservation(observation_seq=self.turn, capture_time_ns=time.time_ns(),
                                   deadline_budget_ms=5000.0, images=images, state=state)

    def _prepare(self, jpegs, state, prompt):
        return self.policy.prepare_gpu(self._observation(jpegs, state), prompt)

    @_inference
    def prefill_opening(self, jpegs, state_np, prompt: str, authored_reasoning: str,
                        max_text_tokens: int | None = None) -> dict[str, Any]:
        torch = self._torch
        self.flush_suffix()
        if self._fixed is not None and self._fixed.stream != torch.cuda.current_stream():
            # Finish prior post-response work before touching live state on a different stream.
            self._discard_fixed()
        self.verifier.reset()
        prepared = self._prepare(jpegs, state_np, prompt)
        ids = prepared.input_ids
        positions = prepared.position_ids.reshape(3, -1) + self.next_position
        limit = self.config.max_text_tokens if max_text_tokens is None else int(max_text_tokens)
        suffix = self.policy.authored_suffix(_literal_plan(authored_reasoning), limit)
        if suffix:
            start = int(positions.max()) + 1
            extra = torch.arange(start, start + len(suffix)).expand(3, -1)
            ids = torch.cat((ids, torch.tensor(suffix, dtype=torch.long)))
            positions = torch.cat((positions, extra), dim=1)
        out = self._extend(prepared, ids, positions, reserve=0)
        self.resident_tokens += ids.numel()
        self.physical_tokens += ids.numel()
        self.next_position = int(positions.max()) + 1
        self.turn += 1
        if self._fixed is not None:
            fixed = self._fixed
            if fixed.prefix_meta is not None:
                try:
                    reused = fixed.rebase(self, prepared)
                except BaseException:
                    self._discard_fixed()
                    raise
                if reused:
                    self._bump_diag("prefix_invariant_reuses")
                else:
                    self._discard_fixed()
            elif fixed.prefix == (self.resident_tokens, self.next_position):
                self._prime_fixed(fixed.prepared, fixed.positions)
            else:
                self._discard_fixed()
        torch.cuda.synchronize(self.device)
        return {"resident_tokens": self.resident_tokens, "next_position": self.next_position, "token_ids": suffix,
                "used_prefill_graph": bool(out.can_run_graph)}

    def _discard_fixed(self):
        if self._fixed is not None:
            torch = getattr(self, "_torch", None)
            device = getattr(self, "device", None)
            if torch is not None and device is not None and hasattr(torch, "cuda"):
                torch.cuda.synchronize(device)
            if isinstance(self._fixed.prefix_meta, _FixedPrefix):
                self._blocks.clear()
            self._fixed.close()
            self._fixed = None

    def _prime_fixed(self, prepared, positions, camera=None, position=None):
        # Refresh the shared prefill tables after an opening. Warmup may write
        # the disposable action KV region, but must never advance live GDN.
        live = [*self._live_state(), self.tokens]
        saved = [t.clone() for t in live]
        backend = self.model_runner.prefill_cuda_graph_runner.backend
        replay = backend.replay
        batches = []

        def observe(key, batch, **kwargs):
            batches.append(batch)
            return replay(key, batch, **kwargs)

        try:
            backend.replay = observe
            try:
                self._extend(prepared, prepared.input_ids, positions, reserve=7)
            finally:
                backend.replay = replay
            if len(batches) != 1 or len(batches[0].input_ids) != _PREFILL_BUCKET:
                self._discard_fixed()
            elif camera is not None:
                self._fixed = _FixedAction(self, camera, prepared, positions, position, batches[0])
                self._bump_diag("fixed_graph_captures")
        finally:
            for t, old in zip(live, saved, strict=True):
                t.copy_(old)

    def _fill_camera(self, camera, obs):
        if not self._host_timing:
            return camera.fill(obs)
        start = time.perf_counter()
        filled = camera.fill(obs)
        self._camera_fill_s = time.perf_counter() - start
        return filled

    def _can_rebase_prefix(self):
        return self.config.prefix_invariant_graph and self._sm120_attn_kernels and self._sm120_attn_complete

    def _try_capture(self, obs, prepared, positions, position):
        if (prepared.input_ids.numel() != _LIVE_ROWS or len(obs.images) != 3
                or prepared.image_grid_thw is None or prepared.pixel_values is None):
            self._diag["last_capture_skip"] = f"shape:ids={prepared.input_ids.numel()},imgs={len(obs.images)}"
            return
        encoder = self.policy.encoder
        key = encoder._observation_layout_key(obs, None)
        layout = encoder._observation_layouts.get(key)
        if layout is None or obs.images[0].shape not in encoder._cuda_image_shapes:
            self._diag["last_capture_skip"] = f"layout:found={layout is not None},img0={obs.images[0].shape}"
            return
        camera = _Camera(encoder, obs, prepared, layout)
        if (not self._fill_camera(camera, obs) or not camera.tokens.equal(prepared.input_ids)
                or not camera.pixels().equal(prepared.pixel_values)):
            self._diag["last_capture_skip"] = "camera_mismatch"
            return
        base = self.resident_tokens + _LIVE_ROWS
        if base + 7 > self.config.max_context_tokens:
            raise ValueError("Turn exceeds the static KV window")
        verify_w = self.config.verify_width
        if self._can_rebase_prefix():
            if position + 7 > self._rotary_capacity:
                raise ValueError("Turn exceeds the rotary position cache")
            # Generic blocks from a previous turn may have the same key but frozen pointers.
            self._blocks.clear()
            self._capture_prefix = _FixedPrefix(self, positions, position)
        try:
            self._block(base, position, verify_w)
            if verify_w == 5:
                self._block(base + 5, position + 5, 2)
            self._block(base + 4, position + 4, 3)
            self._prime_fixed(prepared, positions, camera, position)
        finally:
            if self._capture_prefix is not None and self._fixed is None:
                self._blocks.clear()
            self._capture_prefix = None

    def _block(self, base, position, width):
        block = self._blocks.get(width)
        if block is None or block.key != (base, position):
            block = self._blocks[width] = _ActionBlock(self, base, position, width)
        return block

    def _replay_suffix(self, base, position, width):
        block = self._block(base, position, width)
        if width == 3:
            block.ids[:1].copy_(self.tokens[-1:])
        block.graph.replay()

    @_inference
    def flush_suffix(self) -> None:
        self.physical_tokens += self.suffix.flush(self._replay_suffix)

    def _decode_one(self, token, index, position):
        self._input.copy_(token)
        return self.model_runner.forward(self._decode_batch(index, position))

    def _prepare_anti_stall(self) -> None:
        if not getattr(self, "_anti_stall_enabled", False):
            return
        if self.config.prevent_repeats and self._prev_action is not None:
            self._guard_inputs[0] = self._repeat_slot
            self._guard_inputs[1:] = self._prev_action
        else:
            self._guard_inputs[0] = -1
        self._guard_host_temp[0] = self._next_temp
        self._guard_meta.copy_(self._guard_host, non_blocking=True)
        if self._next_temp > 0.0:
            # Preserve the per-slot RNG calls and reuse the same draws after rollback.
            for g in self._guard_gumbel[1:]:
                g.exponential_()
            self._guard_noise.clamp_min_(1e-9).log_().neg_()

    def _update_anti_stall(self, tokens: list[int], fired: bool) -> None:
        if not getattr(self, "_anti_stall_enabled", False):
            return
        if fired:
            self._bump_diag("anti_stall_guard_fires")
        repeated = fired or (self._prev_action is not None and tokens == self._prev_action)
        if self.config.prevent_repeats:
            n = len(tokens)
            self._repeat_slot = max(self._repeat_slot - 1, 0) if fired else min(self._repeat_slot + 1, n - 1)
            self._prev_action = list(tokens)
        if self.config.adaptive_action_temperature:
            base_t = float(self.config.base_action_temperature)
            self._next_temp = min(self._next_temp + 0.1, 1.0) if repeated else max(self._next_temp - 0.1, base_t)

    def _decode_action(self, logits, base, position):
        self._prepare_anti_stall()
        slots = len(self.allowed)
        verify_w = self.config.verify_width
        tokens = self.tokens
        tokens[:1].copy_(_pick_slot(logits, self.allowed[0], 0, self))
        verified = 0
        if self.config.temporal_repeat:
            if self.verifier.previous is None:
                # Capture during warmup, before the first partial or full match.
                self._block(base, position, verify_w)
                if self.config.lazy_suffix:
                    if verify_w == 5:
                        self._block(base + slots, position + slots, 2)
                    else:
                        self._block(base + 4, position + 4, 3)
            else:
                if self._guard_blocks_verify():
                    verified = 0
                else:
                    verified = self.verifier.verify(
                        tokens, lambda: self._block(base, position, verify_w), target_rooted=self._rooted_verify
                    )

        # Slot four is already known after consuming slot three.
        defer_last = self.config.lazy_suffix and self.config.temporal_repeat and verified < slots
        consumed = slots - int(defer_last)
        hits = 0
        for i in range(verified, consumed):
            out = self._decode_one(tokens[i:i+1], base + i, position + i)
            hits += int(out.can_run_graph)
            if i + 1 < slots:
                prediction = _pick_slot(out.logits_output.next_token_logits[0], self.allowed[i + 1], i + 1, self)
                tokens[i+1:i+2].copy_(prediction)
        if self.config.temporal_repeat:
            self.verifier.remember(tokens)
        if self.config.lazy_suffix:
            self.suffix.defer(base + consumed, position + consumed, include_last=defer_last)
        else:
            for i, token in enumerate(self.terminators.split(1), slots):
                hits += int(self._decode_one(token, base + i, position + i).can_run_graph)
            consumed += 2
        self.physical_tokens += consumed
        if getattr(self, "_anti_stall_enabled", False):
            self._update_anti_stall(tokens.tolist(), bool(self._guard_fired.item()))
        return hits, verified

    def _guard_blocks_verify(self) -> bool:
        return (getattr(self, "_anti_stall_enabled", False) and self.config.prevent_repeats
                and self._prev_action is not None and self._repeat_slot < self.config.verify_width)

    def _record_verify(self, count: int, tokens: list[int], width: int) -> None:
        if "verify_accept_hist" not in self._diag:
            self._diag["verify_accept_hist"] = [0] * (width + 1)
        self._diag["verify_accept_hist"][count] += 1
        if self._rooted_verify:
            # Count only changed roots that previously would have skipped verification.
            if count and self.verifier.last_root is not None and tokens[0] != self.verifier.last_root:
                self._bump_diag("rooted_verify_hits")
            self.verifier.last_root = tokens[0]

    def _bump_diag(self, key: str, delta: int = 1) -> None:
        diag = getattr(self, "_diag", None)
        if diag is None:
            diag = self._diag = {
                "fixed_graph_replays": 0,
                "fixed_graph_captures": 0,
                "prefix_invariant_reuses": 0,
                "generic_prefill_fallbacks": 0,
                "w4a4_decode_hits": 0,
                "w4a4_prefill_hits": 0,
                "w8a16_decode_hits": 0,
                "w8a8_prefill_hits": 0,
                "vit_bf16_verified": False,
            }
        diag[key] = diag.get(key, 0) + delta

    def diagnostics(self) -> dict[str, Any]:
        """Return lightweight runtime counters proving persistent graph and kernel execution."""
        diag = dict(getattr(self, "_diag", {}))
        if "anti_stall_guard_fires" in diag:
            diag["episode_guard_fires"] = diag["anti_stall_guard_fires"] - getattr(self, "_episode_guard_start", 0)
        if "verify_accept_hist" in diag:
            diag["verify_accept_hist"] = diag["verify_accept_hist"].copy()
        return diag

    def _can_use_fixed_graph(self, *, prompt: Any, route_stats: Any) -> bool:
        if not self._can_capture or prompt is not None or route_stats is not None:
            return False
        # Eligible after opening prefill (resident_tokens > 0) OR on turn >= 1 of standalone action sessions
        return bool(self.resident_tokens > 0 or self.physical_tokens > 0)

    @_inference
    def step_action_jpegs(self, jpegs: Sequence[bytes | memoryview], state_np, *,
                          prompt=None, route_stats=None) -> DirectStepResult:
        start = time.perf_counter()
        # Enqueue the old tail before JPEG work and before overwriting any action KV.
        self.flush_suffix()
        obs = None
        if (self._can_use_fixed_graph(prompt=prompt, route_stats=route_stats)
                and self.fsq_decoder._gpu_denorm_scale is not None):
            obs = self._observation(jpegs, state_np)
            if obs.proprioception_enabled:
                fixed = self._fixed
                if (fixed is not None and fixed.prefix == (self.resident_tokens, self.next_position)
                        and fixed.stream == self._torch.cuda.current_stream() and self._fill_camera(fixed.camera, obs)):
                    return fixed.run(self, start)
            else:
                jpegs, obs = obs, None
        self._discard_fixed()
        prepared = self._prepare(obs if obs is not None else jpegs, state_np, prompt)
        ids = prepared.input_ids
        positions = prepared.position_ids.reshape(3, -1) + self.next_position
        position = int(positions.max()) + 1
        if obs is not None:
            self._try_capture(obs, prepared, positions, position)
            if self._fixed is not None:
                return self._fixed.run(self, start)
        self._bump_diag("generic_prefill_fallbacks")
        out = self._extend(prepared, ids, positions, reserve=len(self.allowed) + 2)
        logits = out.logits_output.next_token_logits[0]
        torch = self._torch
        scores = logits.index_select(0, self.allowed[0]).float()
        think = logits[self.policy.protocol.think_token_id].float().reshape(1)
        route = torch.cat((think, scores))
        logp = scores.log_softmax(0)
        values = torch.stack((route.softmax(0)[0], route.argmax() == 0, -(logp.exp() * logp).sum()))
        hits, verified = self._decode_action(logits,
                                             self.resident_tokens + ids.numel(), position)
        token_ids = self.tokens.tolist()
        if self.config.temporal_repeat:
            self._record_verify(verified, token_ids, self.config.verify_width)
        prob, wanted, entropy = values.tolist()
        route_info = {"server.p_think": prob, "server.want_think": bool(wanted),
                      "server.action_entropy_h0": entropy}
        self._last_route_stats = route_info
        if route_stats is not None:
            route_stats.update(route_info)
        actions = self.fsq_decoder.decode_sync(token_ids)
        elapsed = (time.perf_counter() - start) * 1000
        # Action KV is evicted. Only the opening prefix and GDN state persist.
        self.physical_tokens += ids.numel()
        self.turn += 1
        return DirectStepResult(token_ids, actions, elapsed, bool(out.can_run_graph), hits, verified)

    def step_and_publish(
        self,
        jpegs: Sequence[bytes | memoryview],
        state_np: Any,
        publish: Callable[[DirectStepResult], None] | None = None,
        *,
        post_response: bool | None = None,
        prompt: Any = None,
        route_stats: Any = None,
    ) -> DirectStepResult:
        """Execute one action turn, publish immediately, then asynchronously enqueue deferred suffix."""
        result = self.step_action_jpegs(jpegs, state_np, prompt=prompt, route_stats=route_stats)
        if publish is not None:
            publish(result)
        use_post = self.config.post_response_suffix if post_response is None else bool(post_response)
        if use_post and self.suffix.pending is not None:
            self.flush_suffix()
            self._bump_diag("post_response_suffix_flushes")
        return result

    def step_action_shm(self, shm_handle, *, prompt=None, route_stats=None) -> DirectStepResult:
        """Execute one action step from a zero-copy SHM handle and release its slot after GPU consume."""
        if self._closed:
            raise RuntimeError("DirectActorRunner is closed")
        if getattr(shm_handle, "released", False):
            raise ValueError("SHM observation handle is already released")
        completion_event = None
        try:
            return self.step_action_jpegs(
                shm_handle,
                shm_handle.state,
                prompt=prompt,
                route_stats=route_stats,
            )
        finally:
            cuda = getattr(self._torch, "cuda", None)
            if cuda is not None and getattr(cuda, "is_available", lambda: False)():
                event_cls = getattr(cuda, "Event", None)
                cur_stream = getattr(cuda, "current_stream", None)
                if event_cls is not None and cur_stream is not None:
                    try:
                        event = event_cls()
                        event.record(cur_stream())
                        completion_event = event
                    except Exception:
                        completion_event = None
            shm_handle.release(completion_event=completion_event)

    def export_gdn_pinned_shm(self, episode_id: str, session_id: str, seq: int) -> dict[str, Any]:
        if self.gdn_ring is None:
            return {"ok": False, "error": "gdn_ring_disabled"}
        self.flush_suffix()
        return self.gdn_ring.export_slot(
            self.mamba_pool, self.mamba_pool_idx, sid=session_id, seq=seq, episode_id=episode_id,
            pipelined=True, nonblocking=True, verify_checksum=self.config.verify_checksum,
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._discard_fixed()
            self._blocks.clear()
            self.verifier.reset()
            self.suffix.reset()
            self._resources.close()

    def __enter__(self) -> DirectActorRunner:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

if __name__ == "__main__":
    from ora_ora.serving.direct_actor_server import main

    main(DirectActorRunner, DirectActorConfig)
