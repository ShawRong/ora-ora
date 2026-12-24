# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""In-process FP32 FSQ action decoding with optional CUDA Graph capture."""
from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any, Sequence

import numpy as np
import torch

EMBODIMENT_DEFAULT = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"


def enabled() -> bool:
    return os.environ.get("ORA_FSQ_DECODE_GPU", "0") == "1"


class FsqGpuGraphDecoder:
    """FP32 GPU implementation of the FsqDecodePool interface."""

    def __init__(
        self,
        *,
        codec: Any,
        base_tokenizer_len: int,
        num_action_tokens: int,
        n_tokens: int,
        slot_offsets: Sequence[int],
        slot_sizes: Sequence[int],
        action_norm_type: str,
        action_stats: dict[str, Any],
        device: torch.device | str = "cuda",
        use_cuda_graph: bool = True,
        denorm_fn: Any = None,
    ) -> None:
        self._base_len = int(base_tokenizer_len)
        self._num_action_tokens = int(num_action_tokens)
        self._n_tokens = int(n_tokens)
        self._slot_offsets = tuple(int(x) for x in slot_offsets)
        self._slot_sizes = tuple(int(x) for x in slot_sizes)
        self._action_norm_type = str(action_norm_type)
        self._action_stats = dict(action_stats)
        self._denorm_fn = denorm_fn
        self._lock = threading.Lock()

        resolved = torch.device(device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("FsqGpuGraphDecoder requires an available CUDA device when device='cuda'")
        if resolved.type == "cuda" and resolved.index is None:
            resolved = torch.device("cuda", torch.cuda.current_device())
        self.device = resolved
        self.use_cuda_graph = bool(use_cuda_graph and resolved.type == "cuda")

        # Keep exact FP32 codec on target device
        self._codec = codec
        if hasattr(self._codec, "eval"):
            self._codec.eval()
        if hasattr(self._codec, "requires_grad_"):
            self._codec.requires_grad_(False)
        if hasattr(self._codec, "to"):
            self._codec.to(device=self.device, dtype=torch.float32)

        # Pre-cache FSQ quantizer `levels` tensor on device so CUDA Graph capture has ZERO host->device syncs
        self._fsq_levels: torch.Tensor | None = None
        if hasattr(self._codec, "quantizer") and hasattr(self._codec.quantizer, "levels"):
            self._fsq_levels = torch.tensor(self._codec.quantizer.levels, dtype=torch.long, device=self.device)

        # Precompute exact FP32 affine denorm params on GPU when quantile_regularize is used
        self._gpu_denorm_scale: torch.Tensor | None = None
        self._gpu_denorm_offset: torch.Tensor | None = None
        self._gpu_denorm_dim: int = 0
        if self._action_norm_type == "quantile_regularize" and self._denorm_fn is None:
            from ora.models.base_adapter import _quantile_regularize_params

            offset_np, scale_np, stat_dim, _, _ = _quantile_regularize_params(self._action_stats)
            self._gpu_denorm_offset = torch.as_tensor(offset_np, dtype=torch.float32, device=self.device)
            self._gpu_denorm_scale = torch.as_tensor(scale_np, dtype=torch.float32, device=self.device)
            self._gpu_denorm_dim = int(stat_dim)

        # Dedicated CUDA stream + static buffers + CUDA Graph capture
        self._stream: Any = None
        self._graph: Any = None
        self._host_in: torch.Tensor
        self._gpu_in: torch.Tensor
        self._gpu_out: torch.Tensor
        self._host_out: torch.Tensor

        if self.device.type == "cuda":
            self._stream = torch.cuda.Stream(device=self.device)
            self._host_in = torch.zeros((1, self._n_tokens), dtype=torch.long, pin_memory=True)
            self._gpu_in = torch.zeros((1, self._n_tokens), dtype=torch.long, device=self.device)
            self._capture_or_warm_cuda()
        else:
            self._host_in = torch.zeros((1, self._n_tokens), dtype=torch.long)
            self._gpu_in = self._host_in
            with torch.inference_mode():
                out0 = self._forward_gpu(self._gpu_in)
            self._gpu_out = out0.clone()
            self._host_out = self._gpu_out

    def _forward_gpu(self, local_ids_2d: torch.Tensor) -> torch.Tensor:
        if self._fsq_levels is not None and hasattr(self._codec, "quantizer") and hasattr(self._codec, "decoder"):
            # Graph-safe exact equivalent of FSQTokenizer.decode_policy_tokens (host bounds already checked)
            q = self._codec.quantizer
            local = local_ids_2d.reshape(local_ids_2d.shape[0], self._codec.compressed_length, q.groups)
            digits = (local.unsqueeze(-1) // q.radix) % self._fsq_levels
            values = digits.float() - q.half_span
            features = q.out_proj(values.flatten(-2))
            decoded = self._codec._uncompand(self._codec._bound_output(self._codec.decoder(features)))[0].float()
        else:
            decoded = self._codec.decode_policy_tokens(local_ids_2d)[0].float()
        if self._gpu_denorm_scale is not None and self._gpu_denorm_offset is not None:
            d = self._gpu_denorm_dim
            if decoded.shape[-1] == d:
                return decoded * self._gpu_denorm_scale + self._gpu_denorm_offset
            out = decoded.clone()
            out[..., :d] = decoded[..., :d] * self._gpu_denorm_scale + self._gpu_denorm_offset
            return out
        return decoded

    def _capture_or_warm_cuda(self) -> None:
        assert self._stream is not None
        with torch.inference_mode(), torch.cuda.stream(self._stream):
            # Warmup 3 iterations on dedicated stream before CUDA Graph capture
            for _ in range(3):
                out_warm = self._forward_gpu(self._gpu_in)
            self._gpu_out = torch.empty_like(out_warm)
            self._host_out = torch.empty(out_warm.shape, dtype=torch.float32, pin_memory=True)
            self._stream.synchronize()

            if self.use_cuda_graph:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=self._stream):
                    res = self._forward_gpu(self._gpu_in)
                    self._gpu_out.copy_(res)
                self._graph = g
                self._stream.synchronize()

    @classmethod
    def from_adapter(
        cls,
        adapter: Any,
        action_stats: dict[str, Any],
        *,
        device: torch.device | str = "cuda",
        use_cuda_graph: bool = True,
    ) -> "FsqGpuGraphDecoder":
        tok = adapter._action_tokenizer
        resolved = torch.device(device)
        if resolved.type == "cuda":
            tok.configure_decode_device(resolved)
            codec = tok._decode_codec
        else:
            codec = tok.codec
        return cls(
            codec=codec,
            base_tokenizer_len=int(adapter._base_tokenizer_len),
            num_action_tokens=int(adapter._num_action_tokens),
            n_tokens=int(tok.n_tokens),
            slot_offsets=tuple(tok.cfg.expected_slot_offsets),
            slot_sizes=tuple(tok.cfg.expected_slot_sizes),
            action_norm_type=str(adapter.cfg.action_norm_type),
            action_stats=action_stats,
            device=resolved,
            use_cuda_graph=use_cuda_graph,
        )

    @classmethod
    def from_policy(
        cls,
        policy: Any,
        *,
        device: torch.device | str = "cuda",
        use_cuda_graph: bool = True,
    ) -> "FsqGpuGraphDecoder":
        return cls.from_adapter(
            policy.adapter,
            policy.norm_stats.action,
            device=device,
            use_cuda_graph=use_cuda_graph,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        embodiment: str = EMBODIMENT_DEFAULT,
        device: torch.device | str = "cuda",
        use_cuda_graph: bool = True,
    ) -> "FsqGpuGraphDecoder":
        from ora.data.norm_stats import NormStatsRegistry
        from ora.inference.qwen3_5_trt_chat import _load_chat_cfg

        ckpt = Path(checkpoint)
        cfg = _load_chat_cfg(ckpt)
        adapter = cfg.adapter_cls(cfg)
        stats = NormStatsRegistry.from_json(str(ckpt / "norm_stats.json")).get(embodiment).action
        return cls.from_adapter(adapter, stats, device=device, use_cuda_graph=use_cuda_graph)

    def _validate_and_to_local(self, token_ids: Sequence[int]) -> list[int]:
        if len(token_ids) != self._n_tokens:
            raise ValueError(f"expected {self._n_tokens} FSQ IDs, got {len(token_ids)}")
        lo = self._base_len
        hi = lo + self._num_action_tokens
        local: list[int] = []
        for idx, tid in enumerate(token_ids):
            itid = int(tid)
            if itid < lo or itid >= hi:
                raise ValueError(
                    f"generated action span contains non-action token id {itid} outside [{lo}, {hi})"
                )
            loc = (itid - lo) - self._slot_offsets[idx]
            if loc < 0 or loc >= self._slot_sizes[idx]:
                raise ValueError(
                    f"FSQ token ID {itid} (local {loc}) lies outside slot {idx} vocabulary [0, {self._slot_sizes[idx]})"
                )
            local.append(loc)
        return local

    def decode_sync(self, token_ids: Sequence[int]) -> np.ndarray:
        """Synchronously decode one 5-token FSQ span to a contiguous FP32 numpy action chunk."""
        local = self._validate_and_to_local(token_ids)
        with self._lock:
            for idx, loc in enumerate(local):
                self._host_in[0, idx] = loc

            if self.device.type == "cuda":
                assert self._stream is not None
                with torch.inference_mode(), torch.cuda.stream(self._stream):
                    self._gpu_in.copy_(self._host_in, non_blocking=True)
                    if self._graph is not None:
                        self._graph.replay()
                    else:
                        self._gpu_out.copy_(self._forward_gpu(self._gpu_in))
                    self._host_out.copy_(self._gpu_out, non_blocking=True)
                self._stream.synchronize()
                out_np = self._host_out.numpy().copy()
            else:
                with torch.inference_mode():
                    out_np = self._forward_gpu(self._gpu_in).numpy().astype(np.float32, copy=True)

        if self._gpu_denorm_scale is None:
            if self._denorm_fn is not None:
                out_np = self._denorm_fn(out_np, self._action_norm_type, self._action_stats)
            else:
                from ora.models.base_adapter import FMVLAAdapter

                out_np = FMVLAAdapter._denormalize(out_np, self._action_norm_type, self._action_stats)
        return np.ascontiguousarray(out_np, dtype=np.float32)

    async def decode(self, token_ids: Sequence[int]) -> np.ndarray:
        """Async drop-in compatible with `FsqDecodePool.decode()` in `serving/sglang/serve.py`."""
        return self.decode_sync(token_ids)

    def close(self) -> None:
        self._graph = None
