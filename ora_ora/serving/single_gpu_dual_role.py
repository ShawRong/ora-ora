# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Cooperative single-GPU Thinker and Actor with one NVFP4 worker."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from threading import get_ident
from typing import Callable

from ora_ora.serving.direct_actor_runtime import DirectActorConfig, DirectActorRunner, DirectStepResult

GDN_BYTES = 51_511_296


@dataclass(frozen=True)
class DualRoleConfig:
    checkpoint: str | Path
    actor_context_tokens: int = 4096
    thinker_context_tokens: int = 24576
    mem_fraction_static: float = 0.65
    think_tokens: int = 32
    tokens_per_yield: int = 4

    def __post_init__(self):
        sizes = (self.actor_context_tokens, self.thinker_context_tokens, self.think_tokens, self.tokens_per_yield)
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("Token counts must be positive integers")
        if not 1 <= self.tokens_per_yield <= 8:
            raise ValueError("Yield after at most eight decode rows")
        if self.thinker_context_tokens < max(self.actor_context_tokens, self.think_tokens + 4):
            raise ValueError("Thinker window must fit a complete plan and observation")
        self.actor_config()

    @classmethod
    def from_yaml(cls, path: str | Path) -> DualRoleConfig:
        from ora_ora.config import expand_env_vars, load_raw_yaml

        return cls(**expand_env_vars(load_raw_yaml(path))["shared_worker"])

    def actor_config(self) -> _ActorConfig:
        return _ActorConfig(
            self.checkpoint, profile="oh-my-gah", max_context_tokens=self.actor_context_tokens,
            thinker_context_tokens=self.thinker_context_tokens, mem_fraction=self.mem_fraction_static,
            enable_gdn_ring=False, fast_w8a8_prefill=True,
        )


@dataclass(frozen=True)
class Plan:
    token_ids: tuple[int, ...]
    text: str


@dataclass(frozen=True)
class _ActorConfig(DirectActorConfig):
    thinker_context_tokens: int = 24576
    # A persistent action-only graph assumes exclusive ownership of the attention plans.
    persistent_action_graph: bool = False

    def environment(self):
        # Both roles replay the same captured decode graph. Text needs the full head.
        return {**super().environment(), "ORA_ACTION_HEAD_ALL_STEPS": "0"}


class _Actor(DirectActorRunner):
    def _settings(self, serve, checkpoint):
        settings = super()._settings(serve, checkpoint)
        actor = self.config.max_context_tokens
        thinker = self.config.thinker_context_tokens
        # Retain engine headroom and batch-one graphs. Bound the automatic GDN reserve.
        settings["context_length"] += thinker - actor
        settings["max_total_tokens"] += thinker
        settings.update(max_running_requests=2, max_mamba_cache_size=8)
        return settings


class _Thinker(DirectActorRunner):
    # Use DirectActor's slot allocator and batch construction without starting another worker.
    def __init__(self, actor: _Actor):
        self._actor = actor
        super().__init__(replace(actor.config, max_context_tokens=actor.config.thinker_context_tokens))

    def _start(self):
        actor = self._actor
        self._torch, self.model_runner = actor._torch, actor.model_runner
        self.policy, self._jpeg = actor.policy, actor._jpeg
        self._allocate()

    def observe(self, prepared, reserve):
        ids = prepared.input_ids
        positions = prepared.position_ids.reshape(3, -1) + self.next_position
        self._extend(prepared, ids, positions, reserve=reserve)
        self.resident_tokens += ids.numel()
        self.physical_tokens += ids.numel()
        self.next_position = int(positions.max()) + 1
        self.turn += 1

    def consume(self, token: int):
        self._input.fill_(token)
        batch = self._decode_batch(self.resident_tokens, self.next_position)
        result = self.model_runner.forward(batch)
        self.resident_tokens += 1
        self.next_position += 1
        self.physical_tokens += 1
        return result.logits_output.next_token_logits[0]


class _Generation:
    # Count the final token and both forced terminators against the same yield budget.
    def __init__(self, policy, limit: int, fixed_length: bool):
        self.policy = policy
        self.limit = limit
        self.fixed_length = fixed_length
        self.tokens: list[int] = []
        self.pending = [policy.protocol.think_token_id]

    def advance(self, consume: Callable, budget: int) -> Plan | None:
        protocol = self.policy.protocol
        for _ in range(budget):
            logits = consume(self.pending.pop(0))
            if self.pending:
                continue
            if len(self.tokens) == self.limit or (self.tokens and self.tokens[-1] == protocol.stop_token_id):
                ids = self.tokens[:]
                if ids[-1] == protocol.stop_token_id:
                    ids.pop()
                return Plan(tuple(ids), self.policy.tokenizer.decode(ids, skip_special_tokens=True).strip())
            text = logits[:protocol.text_vocabulary_size]
            text[self.policy.terminal_b_id] = -float("inf")
            if self.fixed_length:
                text[protocol.stop_token_id] = -float("inf")
            token = int(text.argmax().item())
            self.tokens.append(token)
            self.pending.append(token)
            if token == protocol.stop_token_id:
                self.pending.append(self.policy.newline_token_id)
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


class SingleGpuDualRole:
    # One host thread owns the graph scratch space. Switch streams only at yield points.
    def __init__(self, config: DualRoleConfig):
        self.config = config
        self._owner = get_ident()
        self._closed = False
        self._generation: _Generation | None = None
        self.last_sync_ms: float | None = None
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
            self._generation = self.last_sync_ms = None

    def prefill_opening(self, jpegs, state, prompt: str, authored_reasoning: str):
        with self._use(self._actor_stream):
            return self.actor_state.prefill_opening(jpegs, state, prompt, authored_reasoning)

    @property
    def thinking(self) -> bool:
        return self._generation is not None

    def start_replan(self, jpegs, state, *, prompt=None, fixed_length=False) -> float:
        if self.thinking:
            raise RuntimeError("Finish the active plan before starting a new one")
        actor, thinker = self.actor_state, self.thinker_state
        reserve = self.config.think_tokens + 3
        # The shared vision graph requires a single caller stream for all observations.
        with self._use(self._actor_stream):
            prepared = thinker._prepare(jpegs, state, prompt)
            if thinker.resident_tokens + prepared.input_ids.numel() + reserve > self.config.thinker_context_tokens:
                raise ValueError("Replan exceeds the Thinker KV window")
            actor.flush_suffix()
            self.last_sync_ms = _copy_gdn(self._torch, actor._live_state(), thinker._live_state())
            # Keep the Thinker's own attention history and import only the recurrent prefix.
            thinker.physical_tokens = actor.physical_tokens
            thinker.observe(prepared, reserve)
            self._generation = _Generation(thinker.policy, self.config.think_tokens, fixed_length)
            return self.last_sync_ms

    def step_action_jpegs(self, jpegs, state, **kwargs) -> DirectStepResult:
        with self._use(self._actor_stream):
            return self.actor_state.step_action_jpegs(jpegs, state, **kwargs)

    def advance_thinker(self) -> Plan | None:
        with self._use(self._thinker_stream):
            if self._generation is None:
                return None
            plan = self._generation.advance(self.thinker_state.consume, self.config.tokens_per_yield)
            if plan is not None:
                self._generation = None
            return plan

    # Deliver the action immediately. Spend at most one decode slice before polling again.
    def tick(self, jpegs, state, publish: Callable[[DirectStepResult], None], **kwargs) -> Plan | None:
        publish(self.step_action_jpegs(jpegs, state, **kwargs))
        return self.advance_thinker() if self.thinking else None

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
