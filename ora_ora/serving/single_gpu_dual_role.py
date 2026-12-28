# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Cooperative single-GPU Thinker and Actor with one NVFP4 worker."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import re
import shutil
import socket
import tempfile
from threading import get_ident
import time
from types import SimpleNamespace
from typing import Any, Callable

from ora_ora.serving.direct_actor_runtime import (
    DirectActorConfig,
    DirectActorRunner,
    DirectStepResult,
    LazySuffixCache,
    _install_fusions,
    _install_sm120_decode_kernels,
    _literal_plan,
    verify_strict_bf16_vit,
)

GDN_BYTES = 51_511_296
_DFLASH_ROW_HEADROOM = 32
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)


class _BatchShim:
    """Weakref-capable lightweight ScheduleBatch/Req shim for DFlashWorkerV2."""

    def __init__(self, **kwargs: Any):
        self.__dict__.update(kwargs)

    def __getattr__(self, name: str) -> Any:
        return None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(float(ordered[lo]), 3)
    frac = idx - lo
    return round(float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac), 3)


def _resolve_close_think_id(policy) -> int | None:
    protocol = getattr(policy, "protocol", None)
    explicit = getattr(protocol, "close_think_token_id", None)
    if type(explicit) is int and explicit >= 0:
        return explicit
    tokenizer = getattr(policy, "tokenizer", None)
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        try:
            ids = encode("</think>", add_special_tokens=False)
        except Exception:
            return None
        if isinstance(ids, (list, tuple)) and len(ids) == 1 and type(ids[0]) is int and ids[0] >= 0:
            return ids[0]
    return None


@dataclass(frozen=True)
class DualRoleConfig:
    checkpoint: str | Path
    dflash_checkpoint: str | Path | None = None
    actor_context_tokens: int = 4096
    thinker_context_tokens: int = 24576
    mem_fraction_static: float = 0.65
    think_tokens: int = 128
    opening_think_tokens: int = 512
    tokens_per_yield: int = 4
    fast_w8a8_prefill: bool = False
    action_top_k: int = 25
    target_rooted_verify: bool = True
    persistent_action_graph: bool = False
    prefix_invariant_graph: bool = False
    prevent_repeats: bool = True
    adaptive_action_temperature: bool = True
    base_action_temperature: float = 0.05
    stop_on_close_think: bool = False
    deadline_margin_ms: float = 4.0
    prefill_budget_ms: float = 25.0
    inject_text_budget_ms: float = 18.0
    inject_fresh_budget_ms: float = 55.0
    dflash_step_budget_ms: float = 14.0

    def __post_init__(self):
        if self.dflash_checkpoint is not None:
            if not isinstance(self.dflash_checkpoint, (str, Path)) or not str(self.dflash_checkpoint).strip():
                raise ValueError("dflash_checkpoint must be a non-empty path or None")
        sizes = (
            self.actor_context_tokens,
            self.thinker_context_tokens,
            self.think_tokens,
            self.opening_think_tokens,
            self.tokens_per_yield,
        )
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("Token counts must be positive integers")
        if not 1 <= self.tokens_per_yield <= 8:
            raise ValueError("Yield after at most eight decode rows")
        if self.thinker_context_tokens < max(self.actor_context_tokens, self.think_tokens + 4):
            raise ValueError("Thinker window must fit a complete plan and observation")
        for flag in (
            "fast_w8a8_prefill",
            "target_rooted_verify",
            "persistent_action_graph",
            "prefix_invariant_graph",
            "prevent_repeats",
            "adaptive_action_temperature",
            "stop_on_close_think",
        ):
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"{flag} must be a boolean")
        for budget in (
            "deadline_margin_ms",
            "prefill_budget_ms",
            "inject_text_budget_ms",
            "inject_fresh_budget_ms",
            "dflash_step_budget_ms",
        ):
            val = getattr(self, budget)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{budget} must be a non-negative finite number")
        self.actor_config()

    @classmethod
    def from_yaml(cls, path: str | Path) -> DualRoleConfig:
        from ora_ora.config import expand_env_vars, load_raw_yaml

        return cls(**expand_env_vars(load_raw_yaml(path))["shared_worker"])

    def actor_config(self) -> _ActorConfig:
        return _ActorConfig(
            self.checkpoint,
            profile="oh-my-gah",
            max_context_tokens=self.actor_context_tokens,
            thinker_context_tokens=self.thinker_context_tokens,
            dflash_checkpoint=self.dflash_checkpoint,
            mem_fraction=self.mem_fraction_static,
            enable_gdn_ring=False,
            fast_w8a8_prefill=self.fast_w8a8_prefill,
            persistent_action_graph=self.persistent_action_graph,
            prefix_invariant_graph=self.prefix_invariant_graph,
            target_rooted_verify=self.target_rooted_verify,
            action_top_k=self.action_top_k,
            prevent_repeats=self.prevent_repeats,
            adaptive_action_temperature=self.adaptive_action_temperature,
            base_action_temperature=self.base_action_temperature,
        )


@dataclass(frozen=True)
class Plan:
    token_ids: tuple[int, ...]
    text: str


@dataclass(frozen=True)
class _QueuedReplan:
    jpegs: Any
    state: Any
    prompt: str | None
    fixed_length: bool
    max_tokens: int


@dataclass(frozen=True)
class _ActorConfig(DirectActorConfig):
    thinker_context_tokens: int = 24576
    dflash_checkpoint: str | Path | None = None
    # A persistent action-only graph assumes exclusive ownership of the attention plans
    # unless prefix-invariant SM120 attention is explicitly enabled.
    persistent_action_graph: bool = False

    def environment(self):
        # Both roles replay the same captured decode graph. Text needs the full head.
        env = {**super().environment(), "ORA_ACTION_HEAD_ALL_STEPS": "0"}
        if self.dflash_checkpoint is not None:
            env["ORA_THINKER_SM120_KERNELS"] = "1"
        return env


class _Actor(DirectActorRunner):
    _thinker_active: bool = False
    dflash_worker: Any = None

    def _start(self):
        q35 = None
        orig_gdn = None
        orig_attn = None
        try:
            import sglang.srt.models.qwen3_5 as q35_mod

            q35 = q35_mod
            orig_gdn = q35.Qwen3_5GatedDeltaNet.forward
            orig_attn = q35.Qwen3_5AttentionDecoderLayer.self_attention
        except Exception:
            q35 = None
        super()._start()
        # SM120 GDN/Attn decode hooks bind to the Actor's single slot. Guard them so
        # Thinker forward calls on its distinct slot always use multi-slot native kernels.
        if q35 is not None:
            hooked_gdn = q35.Qwen3_5GatedDeltaNet.forward
            if orig_gdn is not None and hooked_gdn is not orig_gdn:
                actor_ref = self

                def _role_guarded_gdn(mod_self, hidden_states, forward_batch):
                    if actor_ref._thinker_active:
                        return orig_gdn(mod_self, hidden_states, forward_batch)
                    return hooked_gdn(mod_self, hidden_states, forward_batch)

                self._resources.callback(setattr, q35.Qwen3_5GatedDeltaNet, "forward", hooked_gdn)
                q35.Qwen3_5GatedDeltaNet.forward = _role_guarded_gdn

            hooked_attn = q35.Qwen3_5AttentionDecoderLayer.self_attention
            if orig_attn is not None and hooked_attn is not orig_attn:
                actor_ref = self

                def _role_guarded_attn(mod_self, positions, hidden_states, forward_batch):
                    if actor_ref._thinker_active:
                        return orig_attn(mod_self, positions, hidden_states, forward_batch)
                    return hooked_attn(mod_self, positions, hidden_states, forward_batch)

                self._resources.callback(
                    setattr, q35.Qwen3_5AttentionDecoderLayer, "self_attention", hooked_attn
                )
                q35.Qwen3_5AttentionDecoderLayer.self_attention = _role_guarded_attn

    def _settings(self, serve, checkpoint):
        settings = super()._settings(serve, checkpoint)
        actor = self.config.max_context_tokens
        thinker = self.config.thinker_context_tokens
        # Retain engine headroom and batch-one graphs. Bound the automatic GDN reserve.
        settings["context_length"] += thinker - actor
        settings["max_total_tokens"] += thinker
        settings.update(max_running_requests=2, max_mamba_cache_size=8)
        dflash = getattr(self.config, "dflash_checkpoint", None)
        if dflash is not None:
            settings.update(
                speculative_algorithm="DFLASH",
                speculative_draft_model_path=str(Path(dflash).resolve(strict=True)),
                speculative_num_draft_tokens=16,
                speculative_draft_model_quantization="unquant",
                fp4_gemm_runner_backend="flashinfer_cutlass",
            )
            settings["context_length"] += _DFLASH_ROW_HEADROOM
            settings["max_total_tokens"] += 2 * _DFLASH_ROW_HEADROOM
        return settings

    def _start_worker(self, settings: dict[str, Any]) -> None:
        if getattr(self.config, "dflash_checkpoint", None) is None:
            super()._start_worker(settings)
            return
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
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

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
        self.dflash_worker = DFlashWorkerV2(
            server_args=args, gpu_id=0, nccl_port=port, target_worker=self.worker
        )
        self.model_runner = self.worker.model_runner
        self.model_runner.account_preloaded_weights(
            self.worker.preloaded_weights_bytes + self.dflash_worker.preloaded_weights_bytes
        )
        self.worker.alloc_memory_pool(draft_parallel_layout=self.dflash_worker.draft_parallel_layout)
        pool, allocator = self.worker.get_memory_pool()
        self.dflash_worker.alloc_memory_pool(
            memory_pool_config=self.model_runner.memory_pool_config,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
        )
        self.worker.init_attention_backends()
        self.dflash_worker.init_attention_backends()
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
        try:
            import ora_sglang_mixed.nvfp4 as nvfp4_mod
            from ora_ora.serving.thinker_sm120 import install_draft_fp4

            install_draft_fp4(nvfp4_mod)
        except Exception:
            pass
        self.worker.init_cuda_graphs()
        self.dflash_worker.init_cuda_graphs()
        full_attn = self.model_runner.attn_backend.full_attn_backend
        if 1 not in full_attn.decode_cuda_graph_metadata:
            full_attn.decode_cuda_graph_metadata[1] = full_attn._create_decode_wrappers(1, 1)
        if getattr(self.model_runner.token_to_kv_pool, "post_capture_active", False):
            self.model_runner.post_capture_resize_kv_pool()

    def _decode_one(self, token, index, position):
        if self.dflash_worker is None:
            return super()._decode_one(token, index, position)
        self._input.copy_(token)
        batch = self._decode_batch(index, position)
        runner = self.model_runner
        saved = runner.decode_cuda_graph_runner
        runner.decode_cuda_graph_runner = None
        try:
            return runner.forward(batch)
        finally:
            runner.decode_cuda_graph_runner = saved

    def inject_reasoning_text(self, authored_reasoning: str, max_text_tokens: int | None = None) -> dict[str, Any]:
        """Inject a text-only authored reasoning turn into Actor KV+GDN without re-encoding images."""
        from ora.data.types import Message, ReasoningContent, TextContent
        from ora.models.qwen3_5.adapter_utils import convert_messages_for_template

        torch = self._torch
        self.flush_suffix()
        if self._fixed is not None and self._fixed.stream != torch.cuda.current_stream():
            self._discard_fixed()
        self.verifier.reset()
        cleaned = _literal_plan(authored_reasoning)
        limit = self.config.max_text_tokens if max_text_tokens is None else int(max_text_tokens)
        suffix = self.policy.authored_suffix(cleaned, limit)
        messages = convert_messages_for_template([
            Message(role="user", content=[TextContent(type="text", text="observation")]),
            Message(role="assistant", content=[ReasoningContent(type="reasoning", text=cleaned)]),
        ])
        full_str = self.policy.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=True,
            **self.policy.adapter.render_kwargs,
        )
        full_ids = self.policy.tokenizer.encode(full_str, add_special_tokens=False)
        ids = torch.tensor(full_ids, dtype=torch.long)
        positions = torch.arange(
            self.next_position, self.next_position + ids.numel(), dtype=torch.long
        ).expand(3, -1).contiguous()
        prepared = SimpleNamespace(
            input_ids=ids,
            position_ids=positions,
            pixel_values=None,
            image_grid_thw=None,
            video=None,
        )
        next_obs_reserve = 944
        if self.resident_tokens + ids.numel() + next_obs_reserve > self.config.max_context_tokens:
            raise ValueError("Reasoning injection exceeds Actor KV window")
        out = self._extend(prepared, ids, positions, reserve=next_obs_reserve)
        self.resident_tokens += ids.numel()
        self.physical_tokens += ids.numel()
        self.next_position = int(positions.max()) + 1
        self.turn += 1
        if self._fixed is not None:
            fixed = self._fixed
            if fixed.prefix_meta is not None:
                try:
                    reused = fixed.rebase(self, fixed.prepared)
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
        return {
            "mode": "text_only",
            "resident_tokens": self.resident_tokens,
            "next_position": self.next_position,
            "token_ids": suffix,
            "injected_tokens": ids.numel(),
            "used_prefill_graph": bool(out.can_run_graph),
        }


class _Thinker(DirectActorRunner):
    # Use DirectActor's slot allocator and batch construction without starting another worker.
    def __init__(self, actor: _Actor):
        self._actor = actor
        self._dflash_input: Any = None
        self._dflash_sinfo: Any = None
        self._dflash_req_shim: Any = None
        self._dflash_mm_delta: Any = None
        self._dflash_step_idx: int = 0
        super().__init__(replace(actor.config, max_context_tokens=actor.config.thinker_context_tokens))

    @property
    def has_dflash(self) -> bool:
        return getattr(self._actor, "dflash_worker", None) is not None

    def _start(self):
        actor = self._actor
        self._torch, self.model_runner = actor._torch, actor.model_runner
        self.policy, self._jpeg = actor.policy, actor._jpeg
        self._allocate()

    def reset_episode(self) -> None:
        super().reset_episode()
        self._dflash_input = None
        self._dflash_mm_delta = None
        self._dflash_step_idx = 0

    def _ensure_dflash_sampling(self):
        if self._dflash_sinfo is not None:
            return
        from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
        from sglang.srt.sampling.sampling_params import SamplingParams

        greedy_sp = SamplingParams(temperature=0.0, max_new_tokens=2048)
        self._dflash_req_shim = _BatchShim(
            sampling_params=greedy_sp,
            custom_logit_processor=None,
            grammar=None,
            req_pool_idx=int(self._req_cpu.item()),
            return_sampling_mask=False,
            sampling_logprobs_mode=None,
            eviction_request=None,
            output_ids=[],
            lora_id=None,
            rid="think:0",
            kv=_BatchShim(kv_allocated_len=self.config.max_context_tokens),
        )
        batch_shim = _BatchShim(reqs=[self._dflash_req_shim], batch_size=lambda: 1, device=self.device)
        self._dflash_sinfo = SamplingBatchInfo.from_schedule_batch(
            batch_shim, vocab_size=self.model_runner.model_config.vocab_size
        )

    def observe(self, prepared, reserve, *, seed_token: int | None = None, fixed_length: bool = False):
        torch = self._torch
        ids = prepared.input_ids
        positions = prepared.position_ids.reshape(3, -1) + self.next_position
        dflash = getattr(self._actor, "dflash_worker", None)
        use_dflash = dflash is not None and seed_token is not None
        if use_dflash:
            ids = torch.cat((ids, torch.tensor([int(seed_token)], dtype=torch.long)))
            pos_seed = torch.full((3, 1), int(positions.max()) + 1, dtype=torch.long)
            positions = torch.cat((positions, pos_seed), dim=1)
        prefix = self.resident_tokens
        count = ids.numel()
        self._actor._thinker_active = True
        try:
            if use_dflash:
                from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

                out = self._extend(
                    prepared, ids, positions, reserve=reserve + 16,
                    capture_hidden_mode=CaptureHiddenMode.FULL,
                )
                hidden = out.logits_output.hidden_states
                if hidden is None:
                    raise RuntimeError("DFLASH target prefill returned no aux hidden states")
                ctx_lens = torch.tensor([count], dtype=torch.int32, device=self.device)
                draft_pos = torch.arange(prefix, prefix + count, dtype=torch.int64, device=self.device)
                dflash._append_target_hidden_to_draft_kv_by_loc(
                    target_hidden=hidden,
                    cache_loc=self._kv[prefix : prefix + count],
                    positions=draft_pos,
                    extend_lens=ctx_lens,
                )
                logits = out.logits_output.next_token_logits[0]
                protocol = self.policy.protocol
                text = logits[:protocol.text_vocabulary_size].clone()
                text[self.policy.terminal_b_id] = -float("inf")
                if fixed_length:
                    text[protocol.stop_token_id] = -float("inf")
                first_tok = int(text.argmax().item())
            else:
                self._extend(prepared, ids, positions, reserve=reserve)
                first_tok = None
        finally:
            self._actor._thinker_active = False
        self.resident_tokens += count
        self.physical_tokens += count
        self.next_position = int(positions.max()) + 1
        self.turn += 1
        if use_dflash:
            self._ensure_dflash_sampling()
            mrope_delta = self.next_position - self.resident_tokens
            self._dflash_mm_delta = _BatchShim(
                mrope_position_delta=torch.tensor([[mrope_delta]], dtype=torch.int64)
            )
            self._dflash_input = dflash._make_next_draft_input_prefill(
                bonus_tokens=torch.tensor([first_tok], dtype=torch.int64, device=self.device),
                seq_lens=torch.tensor([self.resident_tokens], dtype=torch.int32, device=self.device),
            )
            self._dflash_req_shim.output_ids = [first_tok]
            self._dflash_step_idx = 0
        return first_tok

    def step_dflash(self) -> list[int]:
        """Run one DFlash2 block-16 draft+verify step on Thinker's resident slot."""
        dflash = getattr(self._actor, "dflash_worker", None)
        if dflash is None or self._dflash_input is None:
            raise RuntimeError("DFlash2 is not initialized for this Thinker turn")
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        torch = self._torch
        seq_len = self.resident_tokens
        seq_t = torch.tensor([seq_len], dtype=torch.int32, device=self.device)
        seq_cpu = torch.tensor([seq_len], dtype=torch.int32)
        sb = _BatchShim(
            forward_mode=ForwardMode.DECODE,
            global_forward_mode=ForwardMode.DECODE,
            is_extend_in_batch=False,
            is_prefill_only=False,
            batch_size=lambda: 1,
            reqs=[self._dflash_req_shim],
            req_pool_indices=self._req,
            req_pool_indices_cpu=self._req_cpu,
            seq_lens=seq_t,
            orig_seq_lens=seq_t,
            seq_lens_cpu=seq_cpu,
            seq_lens_sum=seq_len,
            out_cache_loc=None,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            spec_info=self._dflash_input,
            sampling_info=self._dflash_sinfo,
            has_grammar=False,
            return_logprob=False,
            can_run_decode_cuda_graph=True,
            can_run_dp_draft_cuda_graph=False,
            can_run_dp_prefill_cuda_graph=False,
            multimodal_inputs=[self._dflash_mm_delta],
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )
        self._actor._thinker_active = True
        try:
            res = dflash.forward_batch_generation(sb)
        finally:
            self._actor._thinker_active = False
        acc = int(res.accept_lens[0].item())
        toks = res.next_token_ids[:acc].tolist()
        self.resident_tokens += acc
        self.physical_tokens += acc
        self.next_position += acc
        self._dflash_input = res.next_draft_input
        self._dflash_step_idx += 1
        self._dflash_req_shim.output_ids.extend(toks)
        return toks

    def consume(self, token: int):
        self._input.fill_(token)
        batch = self._decode_batch(self.resident_tokens, self.next_position)
        self._actor._thinker_active = True
        try:
            if getattr(self._actor, "dflash_worker", None) is not None:
                saved = self.model_runner.decode_cuda_graph_runner
                self.model_runner.decode_cuda_graph_runner = None
                try:
                    result = self.model_runner.forward(batch)
                finally:
                    self.model_runner.decode_cuda_graph_runner = saved
            else:
                result = self.model_runner.forward(batch)
        finally:
            self._actor._thinker_active = False
        self.resident_tokens += 1
        self.next_position += 1
        self.physical_tokens += 1
        return result.logits_output.next_token_logits[0]


class _Generation:
    # Count the final token and both forced terminators against the same yield budget.
    def __init__(
        self,
        policy,
        limit: int,
        fixed_length: bool = False,
        *,
        stop_on_close_think: bool = False,
        dflash_first_token: int | None = None,
    ):
        self.policy = policy
        self.limit = limit
        self.fixed_length = fixed_length
        self.stop_on_close_think = bool(stop_on_close_think)
        self.close_think_token_id = _resolve_close_think_id(policy) if self.stop_on_close_think else None
        self.dflash_mode = dflash_first_token is not None
        self.tokens: list[int] = []
        self.pending = [policy.protocol.think_token_id]
        if self.dflash_mode:
            self.pending = []
            self.tokens.append(int(dflash_first_token))
        self.last_steps: int = 0
        self.last_tokens_generated: int = 0
        self.last_deadline_yield: bool = False

    def _is_done(self) -> bool:
        protocol = self.policy.protocol
        if len(self.tokens) >= self.limit:
            return True
        if not self.tokens:
            return False
        last = self.tokens[-1]
        if last == protocol.stop_token_id:
            return True
        if self.close_think_token_id is not None and last == self.close_think_token_id:
            return True
        return False

    def advance_dflash(
        self,
        step_dflash: Callable[[], list[int]],
        budget: int | None,
        *,
        deadline_s: float | None = None,
        clock: Callable[[], float] = time.perf_counter,
        margin_s: float = 0.0,
    ) -> Plan | None:
        protocol = self.policy.protocol
        text_vocab = int(protocol.text_vocabulary_size)
        terminal_b = int(self.policy.terminal_b_id)
        max_tokens = (self.limit - len(self.tokens)) + 16 if budget is None else int(budget)
        self.last_steps = 0
        self.last_tokens_generated = 0
        self.last_deadline_yield = False
        if self._is_done():
            return self._build_plan()
        while self.last_tokens_generated < max_tokens:
            if deadline_s is not None and clock() + margin_s >= deadline_s:
                self.last_deadline_yield = True
                return None
            accepted = step_dflash()
            self.last_steps += 1
            for tok in accepted:
                t = int(tok)
                if t == terminal_b or t >= text_vocab:
                    if not self.fixed_length:
                        return self._build_plan()
                    continue
                self.tokens.append(t)
                self.last_tokens_generated += 1
                if self._is_done():
                    return self._build_plan()
        return None

    def _build_plan(self) -> Plan:
        protocol = self.policy.protocol
        ids = self.tokens[:]
        if ids and ids[-1] == protocol.stop_token_id:
            ids.pop()
        raw_text = self.policy.tokenizer.decode(ids, skip_special_tokens=True)
        cleaned = _THINK_TAG_RE.sub("", raw_text).strip()
        return Plan(tuple(ids), cleaned)

    def advance(
        self,
        consume: Callable,
        budget: int | None,
        *,
        deadline_s: float | None = None,
        clock: Callable[[], float] = time.perf_counter,
        margin_s: float = 0.0,
    ) -> Plan | None:
        protocol = self.policy.protocol
        max_steps = (
            (self.limit - len(self.tokens)) + len(self.pending) + 4
            if budget is None
            else int(budget)
        )
        self.last_steps = 0
        self.last_tokens_generated = 0
        self.last_deadline_yield = False
        for _ in range(max_steps):
            if deadline_s is not None and clock() + margin_s >= deadline_s:
                self.last_deadline_yield = True
                return None
            logits = consume(self.pending.pop(0))
            self.last_steps += 1
            if self.pending:
                continue
            if self._is_done():
                return self._build_plan()
            text = logits[:protocol.text_vocabulary_size]
            text[self.policy.terminal_b_id] = -float("inf")
            if self.fixed_length:
                text[protocol.stop_token_id] = -float("inf")
                if self.close_think_token_id is not None:
                    text[self.close_think_token_id] = -float("inf")
            token = int(text.argmax().item())
            self.tokens.append(token)
            self.last_tokens_generated += 1
            self.pending.append(token)
            if token == protocol.stop_token_id:
                self.pending.append(self.policy.newline_token_id)
            elif (
                self.close_think_token_id is not None
                and token == self.close_think_token_id
                and not self.fixed_length
            ):
                self.pending.extend((protocol.stop_token_id, self.policy.newline_token_id))
            elif len(self.tokens) == self.limit:
                self.pending.extend((protocol.stop_token_id, self.policy.newline_token_id))
        return None


def _validate_slots(actor, thinker):
    torch = actor._torch
    if actor.model_runner is not thinker.model_runner or actor.mamba_pool is not thinker.mamba_pool:
        raise ValueError("Expected a single shared worker")
    if actor._req_cpu.item() == thinker._req_cpu.item() or actor.mamba_pool_idx == thinker.mamba_pool_idx:
        raise ValueError("Request and GDN slots must be distinct")
    kv = torch.cat((actor._kv, thinker._kv))
    if kv.unique().numel() != kv.numel() or kv.min().item() <= 0:
        raise ValueError("KV allocations overlap or include padding")
    for role in (actor, thinker):
        conv, temporal = role._live_state()
        if (conv.shape != (24, 8192, 3) or conv.dtype != torch.bfloat16
                or temporal.shape != (24, 32, 128, 128) or temporal.dtype != torch.float32
                or conv.nbytes + temporal.nbytes != GDN_BYTES):
            raise ValueError("Expected the canonical NVFP4 GDN state")


def _copy_gdn(torch, source, target) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for src, dst in zip(source, target, strict=True):
        dst.copy_(src, non_blocking=True)
    end.record()
    # Compare every byte on-device, including NaN payloads and signed zeros.
    for src, dst in zip(source, target, strict=True):
        if not torch.equal(src.view(torch.uint8), dst.view(torch.uint8)):
            raise RuntimeError("GDN snapshot mismatch")
    return start.elapsed_time(end)


def _fresh_telemetry() -> dict[str, Any]:
    return {
        "slack_slices": 0,
        "think_tokens_generated": 0,
        "think_ms_total": 0.0,
        "think_prefill_ms_total": 0.0,
        "dflash_steps": 0,
        "gdn_copy_ms": [],
        "actor_step_ms": [],
        "inject_ms_total": 0.0,
        "plans_completed": 0,
        "plans_injected": 0,
        "deadline_yields": 0,
        "mid_episode_stall_ms": 0.0,
    }


class SingleGpuDualRole:
    # One host thread owns the graph scratch space. Switch streams only at yield points.
    def __init__(self, config: DualRoleConfig):
        self.config = config
        self._owner = get_ident()
        self._closed = False
        self._generation: _Generation | None = None
        self._queued_replan: _QueuedReplan | None = None
        self.last_sync_ms: float | None = None
        self._stats: dict[str, Any] = _fresh_telemetry()
        self._clock: Callable[[], float] = time.perf_counter
        with ExitStack() as stack:
            actor = self.actor_state = stack.enter_context(_Actor(config.actor_config()))
            self.thinker_state = stack.enter_context(_Thinker(actor))
            _validate_slots(actor, self.thinker_state)
            self._torch = actor._torch
            cuda = self._torch.cuda
            self._actor_stream = cuda.Stream(device=actor.device, priority=-1)
            self._thinker_stream = cuda.Stream(device=actor.device, priority=0)
            self._last = cuda.current_stream(actor.device)
            self._resources = stack.pop_all()

    def _stats_dict(self) -> dict[str, Any]:
        stats = getattr(self, "_stats", None)
        if stats is None:
            stats = self._stats = _fresh_telemetry()
        return stats

    def _now(self) -> float:
        clock = getattr(self, "_clock", time.perf_counter)
        return float(clock())

    @contextmanager
    def _use(self, stream):
        if self._closed or get_ident() != self._owner:
            raise RuntimeError("Use the open runtime on its owner thread")
        if stream is not self._last:
            stream.wait_stream(self._last)
            self._last = stream
        with self._torch.inference_mode(), self._torch.cuda.stream(stream):
            yield

    def reset_episode(self):
        with self._use(self._actor_stream):
            self.actor_state.reset_episode()
            self.thinker_state.reset_episode()
            self._generation = None
            self._queued_replan = None
            self.last_sync_ms = None
            self._stats = _fresh_telemetry()

    def prefill_opening(
        self,
        jpegs,
        state,
        prompt: str,
        authored_reasoning: str,
        *,
        max_text_tokens: int | None = None,
    ):
        with self._use(self._actor_stream):
            if max_text_tokens is None:
                return self.actor_state.prefill_opening(jpegs, state, prompt, authored_reasoning)
            return self.actor_state.prefill_opening(
                jpegs, state, prompt, authored_reasoning, max_text_tokens=max_text_tokens
            )

    def run_opening_think(
        self,
        jpegs,
        state,
        prompt: str,
        *,
        max_tokens: int | None = None,
        inject: bool = True,
    ) -> tuple[Plan, dict[str, Any] | None]:
        """Generate an opening reasoning plan on Thinker and optionally prefill Actor."""
        limit = self.config.opening_think_tokens if max_tokens is None else int(max_tokens)
        self._in_opening = True
        try:
            self.start_replan(jpegs, state, prompt=prompt, fixed_length=False, max_tokens=limit)
            plan: Plan | None = None
            while plan is None:
                plan = self.advance_thinker(max_tokens=limit + 4)
                if plan is None and not self.thinking:
                    raise RuntimeError("Opening think terminated without producing a plan")
        finally:
            self._in_opening = False
        prefill_info = None
        if inject:
            t0 = self._now()
            prefill_info = self.prefill_opening(jpegs, state, prompt, plan.text)
            stats = self._stats_dict()
            stats["inject_ms_total"] += (self._now() - t0) * 1000.0
            stats["plans_injected"] += 1
        return plan, prefill_info

    @property
    def thinking(self) -> bool:
        return self._generation is not None

    @property
    def replan_queued(self) -> bool:
        return getattr(self, "_queued_replan", None) is not None

    @property
    def busy(self) -> bool:
        return self.thinking or self.replan_queued

    def queue_replan(
        self,
        jpegs,
        state,
        *,
        prompt: str | None = None,
        fixed_length: bool = False,
        max_tokens: int | None = None,
    ) -> None:
        """Queue a Thinker replan to execute inside the next inter-chunk slack window."""
        if self.thinking or self.replan_queued:
            raise RuntimeError("Finish the active or queued plan before queueing a new one")
        limit = self.config.think_tokens if max_tokens is None else int(max_tokens)
        if type(limit) is not int or limit <= 0:
            raise ValueError("max_tokens must be a positive integer")
        self._queued_replan = _QueuedReplan(
            jpegs=jpegs,
            state=state,
            prompt=prompt,
            fixed_length=bool(fixed_length),
            max_tokens=limit,
        )

    def start_replan(
        self,
        jpegs,
        state,
        *,
        prompt=None,
        fixed_length: bool = False,
        max_tokens: int | None = None,
    ) -> float:
        if self.thinking:
            raise RuntimeError("Finish the active plan before starting a new one")
        limit = self.config.think_tokens if max_tokens is None else int(max_tokens)
        if type(limit) is not int or limit <= 0:
            raise ValueError("max_tokens must be a positive integer")
        actor, thinker = self.actor_state, self.thinker_state
        reserve = limit + 3
        t0 = self._now()
        # The shared vision graph requires a single caller stream for all observations.
        with self._use(self._actor_stream):
            prepared = thinker._prepare(jpegs, state, prompt)
            if thinker.resident_tokens + prepared.input_ids.numel() + reserve > self.config.thinker_context_tokens:
                raise ValueError("Replan exceeds the Thinker KV window")
            actor.flush_suffix()
            sync_ms = _copy_gdn(self._torch, actor._live_state(), thinker._live_state())
            self.last_sync_ms = sync_ms
            # Keep the Thinker's own attention history and import only the recurrent prefix.
            thinker.physical_tokens = actor.physical_tokens
            if getattr(thinker, "has_dflash", False) is True:
                first_tok = thinker.observe(
                    prepared,
                    reserve + 16,
                    seed_token=thinker.policy.protocol.think_token_id,
                    fixed_length=fixed_length,
                )
            else:
                thinker.observe(prepared, reserve)
                first_tok = None
            self._generation = _Generation(
                thinker.policy,
                limit,
                fixed_length,
                stop_on_close_think=getattr(self.config, "stop_on_close_think", False),
                dflash_first_token=first_tok,
            )
        elapsed_ms = (self._now() - t0) * 1000.0
        stats = self._stats_dict()
        stats["think_prefill_ms_total"] += elapsed_ms
        if isinstance(sync_ms, (int, float)):
            stats["gdn_copy_ms"].append(float(sync_ms))
        return self.last_sync_ms

    def step_action_jpegs(self, jpegs, state, **kwargs) -> DirectStepResult:
        t0 = self._now()
        with self._use(self._actor_stream):
            result = self.actor_state.step_action_jpegs(jpegs, state, **kwargs)
        elapsed_ms = (self._now() - t0) * 1000.0
        step_ms = getattr(result, "total_ms", None)
        self._stats_dict()["actor_step_ms"].append(
            float(step_ms) if isinstance(step_ms, (int, float)) else elapsed_ms
        )
        return result

    def advance_thinker(
        self,
        max_tokens: int | None = None,
        deadline_s: float | None = None,
    ) -> Plan | None:
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens <= 0):
            raise ValueError("max_tokens must be a positive integer")
        stats = self._stats_dict()
        margin_s = float(getattr(self.config, "deadline_margin_ms", 4.0)) / 1000.0

        # Execute deferred Thinker prefill inside the slack window when budget allows.
        queued = getattr(self, "_queued_replan", None)
        if self._generation is None and queued is not None:
            prefill_budget_s = max(
                margin_s,
                float(getattr(self.config, "prefill_budget_ms", 25.0)) / 1000.0,
            )
            if deadline_s is not None and self._now() + prefill_budget_s >= deadline_s:
                stats["deadline_yields"] += 1
                return None
            self._queued_replan = None
            self.start_replan(
                queued.jpegs,
                queued.state,
                prompt=queued.prompt,
                fixed_length=queued.fixed_length,
                max_tokens=queued.max_tokens,
            )
            if deadline_s is not None:
                now = self._now()
                if now > deadline_s:
                    stats["mid_episode_stall_ms"] += (now - deadline_s) * 1000.0
                if now + margin_s >= deadline_s:
                    stats["deadline_yields"] += 1
                    return None

        with self._use(self._thinker_stream):
            if self._generation is None:
                return None
            if max_tokens is not None:
                budget: int | None = max_tokens
            elif deadline_s is not None:
                budget = None
            else:
                budget = self.config.tokens_per_yield
            t0 = self._now()
            if getattr(self._generation, "dflash_mode", False):
                dflash_margin_s = max(
                    margin_s,
                    float(getattr(self.config, "dflash_step_budget_ms", 14.0)) / 1000.0,
                )
                plan = self._generation.advance_dflash(
                    self.thinker_state.step_dflash,
                    budget,
                    deadline_s=deadline_s,
                    clock=self._now,
                    margin_s=dflash_margin_s,
                )
            else:
                plan = self._generation.advance(
                    self.thinker_state.consume,
                    budget,
                    deadline_s=deadline_s,
                    clock=self._now,
                    margin_s=margin_s,
                )
            t1 = self._now()
            elapsed_ms = (t1 - t0) * 1000.0
            gen = self._generation
            if gen.last_steps > 0:
                if not getattr(self, "_in_opening", False):
                    stats["slack_slices"] += 1
                if getattr(gen, "dflash_mode", False):
                    stats["dflash_steps"] = stats.get("dflash_steps", 0) + gen.last_steps
                stats["think_tokens_generated"] += gen.last_tokens_generated
                stats["think_ms_total"] += elapsed_ms
            if deadline_s is not None and t1 > deadline_s and not getattr(self, "_in_opening", False):
                stats["mid_episode_stall_ms"] += (t1 - deadline_s) * 1000.0
            if gen.last_deadline_yield:
                stats["deadline_yields"] += 1
            if plan is not None:
                self._generation = None
                stats["plans_completed"] += 1
            return plan

    def inject_plan(
        self,
        plan: Plan | str,
        jpegs=None,
        state=None,
        *,
        prompt: str | None = None,
        deadline_s: float | None = None,
        max_text_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        """Inject a completed Thinker Plan back into Actor KV+GDN.

        When ``jpegs`` is omitted, performs lightweight text-only injection (~10-15 ms).
        When ``jpegs`` is provided, uses ``prefill_opening`` if Actor KV headroom fits,
        otherwise falls back cleanly to text-only injection.
        Returns ``None`` (deferring without stalling Actor) if ``deadline_s`` is too close.
        """
        stats = self._stats_dict()
        text = plan.text if isinstance(plan, Plan) else str(plan)
        cleaned = _literal_plan(text)
        if not cleaned:
            return {"injected": False, "reason": "empty_plan"}

        use_fresh = jpegs is not None
        if use_fresh:
            actor_res = getattr(self.actor_state, "resident_tokens", 0)
            actor_cap = getattr(self.config, "actor_context_tokens", 4096)
            if isinstance(actor_res, int) and actor_res + 1200 + 928 > actor_cap:
                use_fresh = False

        margin_s = float(getattr(self.config, "deadline_margin_ms", 4.0)) / 1000.0
        need_s = max(
            margin_s,
            float(
                getattr(
                    self.config,
                    "inject_fresh_budget_ms" if use_fresh else "inject_text_budget_ms",
                    55.0 if use_fresh else 18.0,
                )
            )
            / 1000.0,
        )
        if deadline_s is not None and self._now() + need_s >= deadline_s:
            stats["deadline_yields"] += 1
            return None

        t0 = self._now()
        with self._use(self._actor_stream):
            if use_fresh:
                if max_text_tokens is None:
                    info = self.actor_state.prefill_opening(jpegs, state, prompt, cleaned)
                else:
                    info = self.actor_state.prefill_opening(
                        jpegs, state, prompt, cleaned, max_text_tokens=max_text_tokens
                    )
                mode = "fresh_obs"
            else:
                try:
                    info = self.actor_state.inject_reasoning_text(cleaned, max_text_tokens=max_text_tokens)
                except ValueError:
                    return {"injected": False, "reason": "actor_kv_full"}
                mode = "text_only"
        t1 = self._now()
        inject_ms = (t1 - t0) * 1000.0
        if deadline_s is not None and t1 > deadline_s:
            stats["mid_episode_stall_ms"] += (t1 - deadline_s) * 1000.0
        stats["inject_ms_total"] += inject_ms
        stats["plans_injected"] += 1
        out = dict(info) if isinstance(info, dict) else {"result": info}
        out.update(injected=True, mode=mode, inject_ms=round(inject_ms, 3))
        return out

    # Deliver the action immediately. Spend at most one bounded or deadline-limited slack slice.
    def tick(
        self,
        jpegs,
        state,
        publish: Callable[[DirectStepResult], None],
        *,
        deadline_s: float | None = None,
        max_think_tokens: int | None = None,
        **kwargs,
    ) -> Plan | None:
        publish(self.step_action_jpegs(jpegs, state, **kwargs))
        suffix = getattr(self.actor_state, "suffix", None)
        if isinstance(suffix, LazySuffixCache) and suffix.pending is not None:
            with self._use(self._actor_stream):
                self.actor_state.flush_suffix()
                if hasattr(self.actor_state, "_bump_diag"):
                    self.actor_state._bump_diag("post_response_suffix_flushes")
        if not (self.thinking or self.replan_queued):
            return None
        return self.advance_thinker(max_tokens=max_think_tokens, deadline_s=deadline_s)

    def telemetry(self) -> dict[str, Any]:
        stats = self._stats_dict()
        gdn_samples = list(stats["gdn_copy_ms"])
        actor_samples = list(stats["actor_step_ms"])
        return {
            "slack_slices": int(stats["slack_slices"]),
            "think_tokens_generated": int(stats["think_tokens_generated"]),
            "think_ms_total": round(float(stats["think_ms_total"]), 3),
            "think_prefill_ms_total": round(float(stats["think_prefill_ms_total"]), 3),
            "dflash_steps": int(stats.get("dflash_steps", 0)),
            "gdn_copy_ms": [round(x, 4) for x in gdn_samples],
            "gdn_copy_ms_last": round(gdn_samples[-1], 4) if gdn_samples else None,
            "gdn_copy_ms_mean": round(sum(gdn_samples) / len(gdn_samples), 4) if gdn_samples else None,
            "actor_step_ms": [round(x, 3) for x in actor_samples],
            "actor_step_ms_last": round(actor_samples[-1], 3) if actor_samples else None,
            "actor_step_ms_p50": _percentile(actor_samples, 50.0),
            "actor_step_ms_p95": _percentile(actor_samples, 95.0),
            "inject_ms_total": round(float(stats["inject_ms_total"]), 3),
            "plans_completed": int(stats["plans_completed"]),
            "plans_injected": int(stats["plans_injected"]),
            "deadline_yields": int(stats["deadline_yields"]),
            "mid_episode_stall_ms": round(float(stats["mid_episode_stall_ms"]), 3),
        }

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._last.synchronize()
            finally:
                self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
