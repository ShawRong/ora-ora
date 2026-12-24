"""Per-session action drafts for target-verified DFlash short blocks."""
from __future__ import annotations

from collections import OrderedDict, deque
import logging
import os
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger("ora_ora.mtp_drafter")

TEMPORAL_REPEAT_SENTINEL = "temporal_repeat"
FSQ_BASE = 248077
FSQ_VOCAB = 4096
PAD_FSQ = 4096
N_SLOTS = 5
_MAX_SESSIONS = 256

_MODEL: Any = None
_MODEL_CKPT: str | None = None
_MODEL_DEV: Any = None
_LAST_H_PREFILL: Any = None
_SESSION_PREV_FSQ: OrderedDict[str, list[int]] = OrderedDict()
_RECENT_SLOT_HITS: deque[int] = deque(maxlen=160)  # 40 turns x 4 slots
_GUARD_FALLBACK_ACTIVE = False
_STATS = {
    "turns": 0,
    "rounds": 0,
    "exact_slot_hits": 0,
    "exact_slot_total": 0,
    "guard_fallback_turns": 0,
}


def _ckpt_path() -> str:
    return os.environ.get("ORA_MTP_DRAFTER_CKPT", "").strip()


def enabled() -> bool:
    return bool(_ckpt_path())


def is_temporal_repeat(ckpt: str | None = None) -> bool:
    val = _ckpt_path() if ckpt is None else str(ckpt).strip()
    return val.lower() == TEMPORAL_REPEAT_SENTINEL


def reset_session(sid: str | None = None) -> None:
    if sid is None:
        _SESSION_PREV_FSQ.clear()
    else:
        _SESSION_PREV_FSQ.pop(str(sid), None)


def get_stats() -> dict[str, int]:
    return dict(_STATS)


def _resolve_session_id(req: Any, fallback_idx: int) -> str:
    sess = getattr(req, "session", None)
    sid = getattr(sess, "session_id", None) or getattr(req, "session_id", None)
    if sid:
        return str(sid)
    rid = getattr(req, "rid", None)
    if rid:
        return str(rid).rsplit(":", 1)[0]
    return str(fallback_idx)


def _record_prev_fsq(sid: str, codes: list[int]) -> None:
    _SESSION_PREV_FSQ[sid] = codes
    _SESSION_PREV_FSQ.move_to_end(sid)
    while len(_SESSION_PREV_FSQ) > _MAX_SESSIONS:
        _SESSION_PREV_FSQ.popitem(last=False)


def _build_parallel_5slot_mtp() -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _ResBlock(nn.Module):
        def __init__(self, d: int, dropout: float = 0.05) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)
            self.w1 = nn.Linear(d, d * 2, bias=False)
            self.w2 = nn.Linear(d, d, bias=False)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            a, b = self.w1(h).chunk(2, dim=-1)
            return x + self.drop(self.w2(F.silu(a) * b))

    class _Parallel5SlotMTP(nn.Module):
        def __init__(
            self,
            hidden_dim: int = 4096,
            d_model: int = 1024,
            state_dim: int = 20,
            n_layers: int = 3,
        ) -> None:
            super().__init__()
            self.h_proj = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, d_model, bias=False),
            )
            self.prev_emb = nn.Embedding(FSQ_VOCAB + 1, 128)
            self.prev_proj = nn.Linear(N_SLOTS * 128, d_model, bias=False)
            self.state_proj = nn.Linear(state_dim, d_model, bias=False)
            self.blocks = nn.ModuleList([_ResBlock(d_model) for _ in range(n_layers)])
            self.slot_emb = nn.Parameter(torch.randn(N_SLOTS, d_model) * 0.02)
            self.out_norm = nn.LayerNorm(d_model)
            self.heads = nn.ModuleList([nn.Linear(d_model, FSQ_VOCAB, bias=False) for _ in range(N_SLOTS)])

        def forward(self, h_prefill: torch.Tensor, prev_fsq: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
            ctx = (
                self.prev_proj(self.prev_emb(prev_fsq).flatten(1))
                + self.state_proj(state)
                + self.h_proj(h_prefill)
            )
            for blk in self.blocks:
                ctx = blk(ctx)
            return torch.stack(
                [self.heads[s](self.out_norm(ctx + self.slot_emb[s])) for s in range(N_SLOTS)],
                dim=1,
            )

    return _Parallel5SlotMTP()


def capture_prefill_hidden(hidden_states: Any) -> None:
    global _LAST_H_PREFILL
    ckpt = _ckpt_path()
    if not ckpt or is_temporal_repeat(ckpt) or hidden_states is None or getattr(hidden_states, "ndim", 0) != 2:
        return
    if hidden_states.shape[0] != 1 or hidden_states.shape[1] != 4096:
        return
    import torch

    if _LAST_H_PREFILL is None or _LAST_H_PREFILL.device != hidden_states.device:
        _LAST_H_PREFILL = torch.empty((1, 4096), dtype=torch.bfloat16, device=hidden_states.device)
    _LAST_H_PREFILL[0].copy_(hidden_states[0].to(torch.bfloat16))


def _load_state_dict(ckpt: str) -> dict[str, Any]:
    if ckpt.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(ckpt, device="cpu")
    import torch

    return torch.load(ckpt, map_location="cpu", weights_only=True)


def _get_model(device: Any) -> Any:
    global _MODEL, _MODEL_CKPT, _MODEL_DEV
    import torch

    ckpt = _ckpt_path()
    if _MODEL is None or _MODEL_DEV != device or _MODEL_CKPT != ckpt:
        sd = _load_state_dict(ckpt)
        m = _build_parallel_5slot_mtp().to(device=device, dtype=torch.bfloat16)
        m.load_state_dict(sd, strict=True)
        m.eval()
        _MODEL = m
        _MODEL_CKPT = ckpt
        _MODEL_DEV = device
        logger.info(
            "loaded Parallel5SlotMTP (%.2fM) from %s on %s",
            sum(p.numel() for p in m.parameters()) / 1e6,
            ckpt,
            device,
        )
    return _MODEL


# Reuse only verified codes from the same session. Slot zero comes from the target.
def repeat_slots(sid: str) -> list[int]:
    codes = _SESSION_PREV_FSQ.get(sid)
    return [FSQ_BASE + c for c in codes] if codes else [-1] * N_SLOTS


# Unfilled columns stay at -1 so the verifier can fall back to the bonus token.
def draft_action_slots(batch: Any, block: int, device: Any) -> Any:
    global _GUARD_FALLBACK_ACTIVE
    ckpt = _ckpt_path()
    if not ckpt or batch is None or not getattr(batch, "reqs", None):
        return None
    use_repeat_only = is_temporal_repeat(ckpt)
    if not use_repeat_only and _LAST_H_PREFILL is None:
        return None

    import torch

    auto_guard = os.environ.get("ORA_MTP_AUTO_GUARD", "0") == "1"
    min_acc = float(os.environ.get("ORA_MTP_MIN_ACC", "0.15"))
    bs = len(batch.reqs)
    info = getattr(batch, "sampling_info", None)
    params = getattr(info, "custom_params", None) if info is not None else None
    out = torch.full((bs, block - 1), -1, dtype=torch.int64, device=device)

    for i, req in enumerate(batch.reqs):
        pos = len(req.output_ids)
        sid = _resolve_session_id(req, i)
        if pos >= N_SLOTS and not getattr(req, "_mtp_recorded_prev", False):
            codes = [int(t) - FSQ_BASE for t in req.output_ids[:N_SLOTS]]
            if all(0 <= c < FSQ_VOCAB for c in codes):
                _record_prev_fsq(sid, codes)
                req._mtp_recorded_prev = True
                prev_d = getattr(req, "_mtp_draft_5_cpu", None)
                if prev_d is not None:
                    for s in range(1, N_SLOTS):
                        hit = int(prev_d[s] == int(req.output_ids[s]))
                        _STATS["exact_slot_total"] += 1
                        _STATS["exact_slot_hits"] += hit
                        _RECENT_SLOT_HITS.append(hit)
                    if auto_guard and not use_repeat_only and len(_RECENT_SLOT_HITS) >= 80:
                        rolling = sum(_RECENT_SLOT_HITS) / len(_RECENT_SLOT_HITS)
                        if rolling < min_acc and not _GUARD_FALLBACK_ACTIVE:
                            _GUARD_FALLBACK_ACTIVE = True
                            logger.info(
                                "AUTO_GUARD triggered (rolling_s14=%.1f%% < %.1f%%); "
                                "switching to zero-weight temporal_repeat fallback",
                                rolling * 100.0,
                                min_acc * 100.0,
                            )

        _STATS["rounds"] += 1
        draft_5 = getattr(req, "_mtp_draft_5", None)
        if draft_5 is None and pos <= 1:
            if use_repeat_only or _GUARD_FALLBACK_ACTIVE:
                if _GUARD_FALLBACK_ACTIVE:
                    _STATS["guard_fallback_turns"] += 1
                draft_5 = torch.tensor(repeat_slots(sid), dtype=torch.int64, device=device)
            else:
                prev_codes = _SESSION_PREV_FSQ.get(sid, [PAD_FSQ] * N_SLOTS)
                model = _get_model(device)
                prev_t = torch.tensor([prev_codes], dtype=torch.long, device=device)
                st_raw = None
                if params and i < len(params) and isinstance(params[i], dict):
                    st_raw = params[i].get("mtp_state")
                if st_raw and len(st_raw) == 20:
                    st_t = torch.tensor([st_raw], dtype=torch.bfloat16, device=device)
                else:
                    st_t = torch.zeros((1, 20), dtype=torch.bfloat16, device=device)
                with torch.no_grad():
                    logits = model(_LAST_H_PREFILL.to(device=device, dtype=torch.bfloat16), prev_t, st_t)
                    draft_5 = logits.argmax(dim=-1)[0].to(torch.int64) + FSQ_BASE
            req._mtp_draft_5 = draft_5
            req._mtp_draft_5_cpu = draft_5.tolist()
            _STATS["turns"] += 1

        if draft_5 is not None:
            start = max(1, pos)
            end = min(pos + block - 1, N_SLOTS)
            if end > start:
                out[i, start - pos:end - pos] = draft_5[start:end]
    return out


# Keep upstream acceptance and its forced stop/newline. Only replace the draft input.
def install_draft(module: Any) -> None:
    def skip(worker, batch=None):
        import torch

        block = int(worker.block_size)
        sampler = worker._draft_sampler
        if sampler is None:
            raise RuntimeError("DFLASH_ACTION_SKIP requires the folded draft sampler")
        forced = module._forced_suffix(batch, block) if getattr(module, "_FORCED_DRAFTS", True) else None
        draft = draft_action_slots(batch, block, "cpu" if is_temporal_repeat() else worker.device)

        def forward(forward_batch, *args, **kwargs):
            size = forward_batch.batch_size
            bonus = forward_batch.input_ids.view(size, block)[:, :1]
            out = sampler.out[:size * (block - 1)].view(size, block - 1)
            tokens = bonus.expand_as(out)
            if draft is not None and draft.shape == out.shape:
                proposal = draft.to(out.device, non_blocking=True)
                tokens = torch.where(proposal >= 0, proposal, tokens)
            if forced is not None:
                suffix = forced.to(out.device, non_blocking=True)
                tokens = torch.where(suffix >= 0, suffix, tokens)
            out.copy_(tokens)
            return SimpleNamespace(logits_output=None, can_run_graph=True)

        worker.draft_model_runner.forward = forward

    module._skip_draft = skip
