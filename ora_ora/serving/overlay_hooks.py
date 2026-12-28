# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Opt-in serving hooks for the upstream Ora runtime."""

from __future__ import annotations

import builtins
import contextlib
import hashlib
import importlib.abc
import importlib.util
import json
import logging
import os
from pathlib import Path
import struct
import sys
import time
import types
import uuid
from typing import Any, Callable

from ora_ora.connectors import select_transport

logger = logging.getLogger("ora_ora.overlay_hooks")

OGDN_MAGIC = b"OGDN1"
DEFAULT_GDN_V2_SHM_DIR = "/dev/shm/ora_gdn_v2"

_SERVE_META_KEYS = frozenset(
    {
        "disable_think",
        "preserve_gdn",
        "mtp_state",
        "gdn_export_path",
        "gdn_import_path",
        "gdn_sync_sid",
        "dump_first_think_logits_path",
        "route_tag",
    }
)


def _env_flag(name: str, default: str = "0") -> bool:
    return str(os.environ.get(name, default)).strip().lower() in ("1", "true", "yes", "on")


def _preview_checksum() -> bool:
    return os.environ.get("ORA_PROFILE") == "oh-my-gah" and _env_flag("ORA_GDN_VERIFY_CHECKSUM")


def get_gdn_v2_shm_dir(shm_dir: str | Path | None = None) -> Path:
    d = Path(shm_dir if shm_dir is not None else os.environ.get("ORA_GDN_V2_SHM_DIR", DEFAULT_GDN_V2_SHM_DIR))
    d.mkdir(parents=True, exist_ok=True)
    return d


def state_bin_path(sid: str, shm_dir: str | Path | None = None) -> Path:
    return get_gdn_v2_shm_dir(shm_dir) / f"state_{sid}.bin"


def expect_json_path(sid: str, shm_dir: str | Path | None = None) -> Path:
    return get_gdn_v2_shm_dir(shm_dir) / f"expect_{sid}.json"


def import_status_json_path(sid: str, shm_dir: str | Path | None = None) -> Path:
    return get_gdn_v2_shm_dir(shm_dir) / f"import_status_{sid}.json"


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, p)


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    atomic_write_bytes(path, json.dumps(payload, separators=(",", ":")).encode("utf-8"))


def _get_gdn_transport_mode() -> str:
    return select_transport(os.environ.get("ORA_GDN_TRANSPORT", "ogdn1_file")).selected


def _dtype_to_name(dt: Any) -> str:
    s = str(dt)
    return s.split(".")[-1]


def _name_to_dtype(name: str) -> Any:
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
        "uint8": torch.uint8,
        "int32": torch.int32,
        "int64": torch.int64,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported tensor dtype in OGDN1 payload: {name!r}")
    return mapping[name]


def _tensor_to_raw_bytes(t: Any) -> bytes:
    import torch

    cpu_t = t.detach().cpu().contiguous()
    return bytes(memoryview(cpu_t.view(torch.uint8).numpy()))


def _raw_bytes_to_tensor(buf: bytes | memoryview, dtype_name: str, shape: list[int]) -> Any:
    import torch

    dt = _name_to_dtype(dtype_name)
    return torch.frombuffer(bytearray(buf), dtype=dt).view(*shape)


def pack_gdn_state(
    conv_tensors: list[Any],
    temp_tensor: Any,
    *,
    sid: str,
    seq: int,
    source_seq: int | None = None,
    chunk_idx: int = 0,
    episode_id: str = "",
    gdn_mode: str = "correct",
    extra_meta: dict[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Serialize 24-layer conv + temporal GDN tensors into versioned OGDN1 binary format."""
    conv_bytes_list = [_tensor_to_raw_bytes(c) for c in conv_tensors]
    temp_bytes = _tensor_to_raw_bytes(temp_tensor)
    payload = b"".join(conv_bytes_list) + temp_bytes
    sha = hashlib.sha256(payload).hexdigest()

    conv_norm = float(sum(float(c.detach().float().norm().item()) for c in conv_tensors))
    temp_norm = float(temp_tensor.detach().float().norm().item())

    header: dict[str, Any] = {
        "magic": "OGDN1",
        "sid": str(sid),
        "seq": int(seq),
        "source_seq": int(seq if source_seq is None else source_seq),
        "chunk_idx": int(chunk_idx),
        "episode_id": str(episode_id),
        "gdn_mode": str(gdn_mode),
        "conv_specs": [
            {"dtype": _dtype_to_name(c.dtype), "shape": list(c.shape), "nbytes": len(b)}
            for c, b in zip(conv_tensors, conv_bytes_list)
        ],
        "temp_spec": {
            "dtype": _dtype_to_name(temp_tensor.dtype),
            "shape": list(temp_tensor.shape),
            "nbytes": len(temp_bytes),
        },
        "conv_norm": conv_norm,
        "temp_norm": temp_norm,
        "payload_sha256": sha,
    }
    if extra_meta:
        header.update(extra_meta)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = OGDN_MAGIC + struct.pack("<I", len(hdr_bytes)) + hdr_bytes + payload
    return blob, header


def unpack_gdn_state(raw: bytes) -> tuple[dict[str, Any], list[Any], Any]:
    """Validate and deserialize a versioned OGDN1 binary blob."""
    if len(raw) < 9 or raw[:5] != OGDN_MAGIC:
        raise ValueError("Invalid OGDN1 magic header")
    (hdr_len,) = struct.unpack_from("<I", raw, 5)
    hdr_end = 9 + hdr_len
    if hdr_end > len(raw):
        raise ValueError("Truncated OGDN1 header")
    header = json.loads(raw[9:hdr_end].decode("utf-8"))
    payload = memoryview(raw)[hdr_end:]
    expected_sha = header.get("payload_sha256")
    if expected_sha and hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ValueError("OGDN1 payload SHA-256 mismatch")

    off = 0
    conv_list = []
    for spec in header["conv_specs"]:
        nb = int(spec["nbytes"])
        conv_list.append(_raw_bytes_to_tensor(payload[off : off + nb], spec["dtype"], spec["shape"]))
        off += nb
    tspec = header["temp_spec"]
    nb_t = int(tspec["nbytes"])
    temp_cpu = _raw_bytes_to_tensor(payload[off : off + nb_t], tspec["dtype"], tspec["shape"])
    off += nb_t
    if off != len(payload):
        raise ValueError(f"OGDN1 payload size mismatch: consumed {off} != {len(payload)}")
    return header, conv_list, temp_cpu


def export_gdn_from_slot(
    slot: Any,
    mp: Any,
    *,
    sid: str,
    seq: int,
    chunk_idx: int = 0,
    episode_id: str = "",
    gdn_mode: str = "correct",
    shm_dir: str | Path | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export Actor MambaPool slot via pinned shared-memory ring or versioned OGDN1 file."""
    if str(gdn_mode) == "off":
        return {
            "type": "gdn_exported",
            "ok": True,
            "sid": str(sid),
            "seq": int(seq),
            "source_seq": int(seq),
            "gdn_mode": "off",
            "export_ms": 0.0,
            "temp_norm": 0.0,
            "conv_norm": 0.0,
            "path": "",
            "error": None,
        }
    if slot is None or mp is None or not getattr(slot.kv, "holds_mamba", False) or slot.kv.mamba_pool_idx is None:
        return {
            "type": "gdn_exported",
            "ok": False,
            "sid": str(sid),
            "seq": int(seq),
            "source_seq": int(seq),
            "gdn_mode": str(gdn_mode),
            "export_ms": 0.0,
            "temp_norm": 0.0,
            "conv_norm": 0.0,
            "path": "",
            "error": "no active mamba slot for session",
        }
    t0 = time.perf_counter()
    try:
        raw_idx = slot.kv.mamba_pool_idx
        idx = int(raw_idx.item()) if hasattr(raw_idx, "item") else int(raw_idx)
        transport_mode = _get_gdn_transport_mode()
        if transport_mode == "pinned_shm" and str(gdn_mode) == "correct" and out_path is None:
            from ora_ora.serving import gdn_transport_ring as _gtr

            ring = _gtr.get_or_create_ring_bridge(mp, idx, role="actor", shm_dir=shm_dir)
            pipelined = _env_flag("ORA_GDN_PIPELINED", "1")
            nonblocking = _env_flag("ORA_GDN_NONBLOCKING_EXPORT", "0")
            debug_norms = _env_flag("ORA_GDN_DEBUG_NORMS", "0")
            gen = int(os.environ.get("ORA_GDN_GENERATION", "0"))
            return ring.export_slot(
                mp,
                idx,
                sid=sid,
                seq=seq,
                episode_id=episode_id,
                generation=gen,
                chunk_idx=chunk_idx,
                gdn_mode=gdn_mode,
                pipelined=pipelined,
                nonblocking=nonblocking,
                compute_norms=debug_norms,
                verify_checksum=_preview_checksum(),
            )

        live_conv = [c[:, idx].detach().cpu().contiguous() for c in mp.mamba_cache.conv]
        live_temp = mp.mamba_cache.temporal[:, idx].detach().cpu().contiguous()
        blob, hdr = pack_gdn_state(
            live_conv,
            live_temp,
            sid=sid,
            seq=seq,
            source_seq=seq,
            chunk_idx=chunk_idx,
            episode_id=episode_id,
            gdn_mode=gdn_mode,
        )
        dst = Path(out_path) if out_path is not None else state_bin_path(sid, shm_dir)
        atomic_write_bytes(dst, blob)
        dt_ms = (time.perf_counter() - t0) * 1e3
        return {
            "type": "gdn_exported",
            "ok": True,
            "sid": str(sid),
            "seq": int(seq),
            "source_seq": int(seq),
            "gdn_mode": str(gdn_mode),
            "export_ms": round(dt_ms, 3),
            "temp_norm": hdr["temp_norm"],
            "conv_norm": hdr["conv_norm"],
            "path": str(dst),
            "error": None,
        }
    except Exception as exc:
        return {
            "type": "gdn_exported",
            "ok": False,
            "sid": str(sid),
            "seq": int(seq),
            "source_seq": int(seq),
            "gdn_mode": str(gdn_mode),
            "export_ms": round((time.perf_counter() - t0) * 1e3, 3),
            "temp_norm": 0.0,
            "conv_norm": 0.0,
            "path": "",
            "error": f"{type(exc).__name__}: {exc}",
        }


def import_gdn_into_slot(
    slot: Any,
    mp: Any,
    req: Any,
    *,
    sid: str,
    shm_dir: str | Path | None = None,
    slot_was_new: bool = False,
) -> dict[str, Any]:
    """Import Actor GDN state into Thinker MambaPool slot (reused or newly created)."""
    import torch

    t0 = time.perf_counter()
    exp_path = expect_json_path(sid, shm_dir)
    st_path = state_bin_path(sid, shm_dir)
    status_path = import_status_json_path(sid, shm_dir)

    expected_seq = None
    expect_mode = None
    allow_stale_seq = False
    expected_episode_id = None
    expected_generation = None
    if exp_path.exists():
        try:
            exp_obj = json.loads(exp_path.read_text(encoding="utf-8"))
            if exp_obj.get("expected_seq") is not None:
                expected_seq = int(exp_obj["expected_seq"])
            expect_mode = exp_obj.get("gdn_mode")
            allow_stale_seq = bool(exp_obj.get("allow_stale_seq", False))
            if exp_obj.get("episode_id") is not None:
                expected_episode_id = str(exp_obj["episode_id"])
            if exp_obj.get("generation") is not None:
                expected_generation = int(exp_obj["generation"])
        except Exception:
            pass

    def _emit(
        ok: bool,
        status: str,
        *,
        imported_seq: Any = None,
        source_seq: Any = None,
        gdn_mode: str | None = None,
        temp_norm: float = 0.0,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "ok": bool(ok),
            "status": str(status),
            "sid": str(sid),
            "imported_seq": imported_seq,
            "source_seq": source_seq,
            "expected_seq": expected_seq,
            "gdn_mode": gdn_mode if gdn_mode is not None else (expect_mode or "unknown"),
            "import_ms": round((time.perf_counter() - t0) * 1e3, 3),
            "temp_norm": float(temp_norm),
            "slot_was_new": bool(slot_was_new),
        }
        if extra:
            rec.update(extra)
        atomic_write_json(status_path, rec)
        return rec

    if expect_mode == "off":
        return _emit(True, "off", gdn_mode="off")
    if slot is None or mp is None or not getattr(slot.kv, "holds_mamba", False) or slot.kv.mamba_pool_idx is None:
        return _emit(False, "skipped_no_slot")

    transport_mode = _get_gdn_transport_mode()
    if transport_mode == "pinned_shm" and expect_mode in (None, "correct"):
        try:
            from ora_ora.serving import gdn_transport_ring as _gtr

            raw_idx = slot.kv.mamba_pool_idx
            idx = int(raw_idx.item()) if hasattr(raw_idx, "item") else int(raw_idx)
            ring = _gtr.get_or_create_ring_bridge(mp, idx, role="thinker", shm_dir=shm_dir)
            pipelined = _env_flag("ORA_GDN_PIPELINED", "1")
            wait_ms = float(os.environ.get("ORA_GDN_WAIT_TIMEOUT_MS", "50.0"))
            res = ring.import_slot(
                mp,
                idx,
                sid=sid,
                expected_seq=expected_seq,
                expected_episode_id=expected_episode_id,
                expected_generation=expected_generation,
                allow_stale_seq=allow_stale_seq,
                pipelined=pipelined,
                wait_timeout_ms=wait_ms,
                sync_host=True,
                auto_free=True,
                verify_checksum=_preview_checksum(),
            )
            if not res["ok"]:
                return _emit(
                    False,
                    res["status"],
                    imported_seq=res.get("imported_seq"),
                    source_seq=res.get("source_seq"),
                    gdn_mode=expect_mode or "correct",
                    extra={"transport": res.get("transport", "pinned_shm"), "pin_mode": res.get("pin_mode", "")},
                )
            if req is not None and getattr(req, "kv", None) is not None:
                req.kv.mamba_needs_clear = False
                if hasattr(req.kv, "mamba_cow_src_index"):
                    req.kv.mamba_cow_src_index = None
            if req is not None:
                req._omni_gdn_imported = True
                req._omni_gdn_import_done = True
            return _emit(
                True,
                "ok",
                imported_seq=res["imported_seq"],
                source_seq=res["source_seq"],
                gdn_mode=res["gdn_mode"],
                temp_norm=res.get("temp_norm", 0.0),
                extra={
                    "transport": res["transport"],
                    "pin_mode": res["pin_mode"],
                    "slot_id": res["slot_id"],
                    "trigger_to_consumable_ms": res["trigger_to_consumable_ms"],
                    "writer_hash_ms": res.get("writer_hash_ms", 0.0),
                    "reader_hash_ms": res.get("reader_hash_ms", 0.0),
                    "queue_wait_ms": res.get("queue_wait_ms", 0.0),
                    "copy_ms": res.get("copy_ms", 0.0),
                    "commit_ms": res.get("commit_ms", 0.0),
                    "chunk_checksum_verified": bool(res.get("chunk_checksum_verified", False)),
                    **({"checksum_verified": True} if _preview_checksum() else {}),
                },
            )
        except Exception as exc:
            return _emit(
                False,
                "skipped_corrupt",
                gdn_mode=expect_mode or "correct",
                extra={"transport": "pinned_shm", "error": str(exc)[:200]},
            )

    if not st_path.exists():
        return _emit(False, "skipped_missing")

    try:
        header, conv_list, temp_cpu = unpack_gdn_state(st_path.read_bytes())
    except Exception as exc:
        return _emit(False, "skipped_corrupt", extra={"error": str(exc)[:200]})

    hdr_seq = int(header["seq"])
    hdr_src_seq = int(header["source_seq"])
    hdr_mode = str(header["gdn_mode"])
    if expected_seq is not None and (not allow_stale_seq) and hdr_seq != expected_seq:
        return _emit(False, "skipped_seq_mismatch", imported_seq=hdr_seq, source_seq=hdr_src_seq, gdn_mode=hdr_mode)

    try:
        raw_idx = slot.kv.mamba_pool_idx
        idx = int(raw_idx.item()) if hasattr(raw_idx, "item") else int(raw_idx)
        need_cuda_sync = False
        for i, c in enumerate(mp.mamba_cache.conv):
            if c.is_cuda:
                need_cuda_sync = True
            c[:, idx].copy_(conv_list[i].to(c.device, non_blocking=c.is_cuda))
        tp_slice = mp.mamba_cache.temporal[:, idx]
        if tp_slice.is_cuda:
            need_cuda_sync = True
        tp_slice.copy_(temp_cpu.to(tp_slice.device, non_blocking=tp_slice.is_cuda))
        if need_cuda_sync:
            torch.cuda.synchronize()
        if req is not None and getattr(req, "kv", None) is not None:
            req.kv.mamba_needs_clear = False
            if hasattr(req.kv, "mamba_cow_src_index"):
                req.kv.mamba_cow_src_index = None
        if req is not None:
            req._omni_gdn_imported = True
            req._omni_gdn_import_done = True
    except Exception as exc:
        return _emit(
            False,
            "skipped_corrupt",
            imported_seq=hdr_seq,
            source_seq=hdr_src_seq,
            gdn_mode=hdr_mode,
            extra={"error": str(exc)[:200]},
        )

    return _emit(
        True,
        "ok",
        imported_seq=hdr_seq,
        source_seq=hdr_src_seq,
        gdn_mode=hdr_mode,
        temp_norm=header["temp_norm"],
    )


def apply_retained_recurrent_state_for_imported(ret: Any, batch_reqs: list[Any]) -> None:
    """Mark `retained_recurrent_state=True` for any req receiving an imported GDN state."""
    flags = [bool(getattr(r, "_omni_gdn_imported", False)) for r in batch_reqs]
    if not any(flags):
        return
    try:
        import torch

        dev = (
            ret.retained_recurrent_state.device
            if getattr(ret, "retained_recurrent_state", None) is not None
            else (
                ret.extend_prefix_lens.device
                if getattr(ret, "extend_prefix_lens", None) is not None
                else torch.device("cpu")
            )
        )
        imp_mask = torch.tensor(flags, dtype=torch.bool, device=dev)
        if getattr(ret, "retained_recurrent_state", None) is None:
            ret.retained_recurrent_state = imp_mask
        else:
            ret.retained_recurrent_state = ret.retained_recurrent_state | imp_mask
    except ImportError:
        cur = getattr(ret, "retained_recurrent_state", None)
        if cur is None:
            ret.retained_recurrent_state = list(flags)
        else:
            ret.retained_recurrent_state = [bool(a or b) for a, b in zip(cur, flags)]


def handle_scheduler_gdn_rpc(tree_cache: Any, rpc_req: dict[str, Any]) -> dict[str, Any]:
    """Execute synchronous in-scheduler GDN RPC against `tree_cache.session.slots`."""
    op = str(rpc_req.get("op", "export_gdn"))
    target_engine_sid = str(rpc_req.get("engine_session_id", ""))
    sid = str(rpc_req.get("sid") or target_engine_sid)
    shm_dir = rpc_req.get("shm_dir")

    session_mgr = getattr(tree_cache, "session", None)
    slots = getattr(session_mgr, "slots", None) or {}
    slot = slots.get(target_engine_sid)
    if slot is None and target_engine_sid:
        for k, v in slots.items():
            if k == target_engine_sid or k.startswith(f"{target_engine_sid}:"):
                slot = v
                break
    pool = getattr(tree_cache, "req_to_token_pool", None)
    mp = getattr(pool, "mamba_pool", None)

    if op in ("export_gdn", "dump_state"):
        mode = "correct" if op == "dump_state" else str(rpc_req.get("gdn_mode", "correct"))
        return export_gdn_from_slot(
            slot,
            mp,
            sid=sid,
            seq=int(rpc_req.get("seq", 0)),
            chunk_idx=int(rpc_req.get("chunk_idx", 0)),
            episode_id=str(rpc_req.get("episode_id", "")),
            gdn_mode=mode,
            shm_dir=shm_dir,
            out_path=rpc_req.get("out_path"),
        )
    return {"type": "gdn_exported", "ok": False, "sid": sid, "error": f"unknown rpc op: {op!r}"}


# Post-Import Module Hook Registry (opt-in GPU serving patches)
_POST_IMPORT_PATCHES: dict[str, list[Callable[[Any], None]]] = {}
_FINDER_INSTALLED = False


class _OraOraPostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._in_progress: set[str] = set()

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname not in _POST_IMPORT_PATCHES or fullname in self._in_progress:
            return None
        self._in_progress.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._in_progress.discard(fullname)
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def _exec_and_patch(module: Any) -> None:
            orig_exec(module)
            for fn in list(_POST_IMPORT_PATCHES.get(fullname, ())):
                try:
                    fn(module)
                except Exception as exc:
                    logger.warning("[ora-ora] post-import patch failed on %s: %s", fullname, exc)

        spec.loader.exec_module = _exec_and_patch  # type: ignore[method-assign]
        return spec


def register_post_import_patch(module_name: str, patch_fn: Callable[[Any], None]) -> None:
    """Register `patch_fn(module)` to run immediately if imported, or upon first import."""
    global _FINDER_INSTALLED
    patches = _POST_IMPORT_PATCHES.setdefault(module_name, [])
    if patch_fn not in patches:
        patches.append(patch_fn)
    if not _FINDER_INSTALLED:
        sys.meta_path.insert(0, _OraOraPostImportFinder())
        _FINDER_INSTALLED = True
    mod = sys.modules.get(module_name)
    if mod is not None:
        patch_fn(mod)


# Individual Opt-In Hook Installers
def _install_gdn_sync_hooks() -> None:
    # 1. StreamingSession hooks
    try:
        from sglang.srt.session import streaming_session as _ss
    except Exception:
        _ss = None

    if _ss is not None and not getattr(_ss, "_ora_ora_gdn_hook", False):
        _orig_match = _ss.StreamingSession.try_match_prefix
        _orig_take = _ss.StreamingSession.take
        _orig_finish = _ss.StreamingSession.try_cache_finished_req

        def _match_with_gdn_save(self: Any, params: Any) -> Any:
            res = _orig_match(self, params)
            req = params.req
            cp = getattr(getattr(req, "sampling_params", None), "custom_params", None) or {}
            if res is not None:
                slot = self.slots.get(req.session.session_id) if req.session is not None else None
                pool = getattr(self.cache, "req_to_token_pool", None)
                mp = getattr(pool, "mamba_pool", None)
                if slot is not None and mp is not None and slot.kv.holds_mamba and slot.kv.mamba_pool_idx is not None:
                    raw_idx = slot.kv.mamba_pool_idx
                    idx = int(raw_idx.item()) if hasattr(raw_idx, "item") else int(raw_idx)
                    if cp.get("preserve_gdn") and getattr(req, "_omni_saved_gdn", None) is None:
                        saved_conv = [c[:, idx].clone() for c in mp.mamba_cache.conv]
                        saved_temp = mp.mamba_cache.temporal[:, idx].clone()
                        req._omni_saved_gdn = (idx, saved_conv, saved_temp)
                    gdn_sid = cp.get("gdn_sync_sid")
                    if gdn_sid:
                        import_gdn_into_slot(slot, mp, req, sid=gdn_sid, slot_was_new=False)
                        req._omni_gdn_import_done = True
            return res

        def _take_with_gdn_import(self: Any, req: Any) -> None:
            _orig_take(self, req)
            if getattr(req, "_omni_gdn_import_done", False):
                return
            cp = getattr(getattr(req, "sampling_params", None), "custom_params", None) or {}
            gdn_sid = cp.get("gdn_sync_sid")
            if not gdn_sid or req.session is None:
                return
            slot = self.slots.get(req.session.session_id)
            pool = getattr(self.cache, "req_to_token_pool", None)
            mp = getattr(pool, "mamba_pool", None)
            import_gdn_into_slot(slot, mp, req, sid=gdn_sid, slot_was_new=True)
            req._omni_gdn_import_done = True

        def _finish_with_gdn_restore(self: Any, req: Any) -> Any:
            saved = getattr(req, "_omni_saved_gdn", None)
            ok = _orig_finish(self, req)
            if saved is not None:
                if ok:
                    idx, saved_conv, saved_temp = saved
                    pool = getattr(self.cache, "req_to_token_pool", None)
                    mp = getattr(pool, "mamba_pool", None)
                    if mp is not None:
                        for i, c in enumerate(mp.mamba_cache.conv):
                            c[:, idx].copy_(saved_conv[i])
                        mp.mamba_cache.temporal[:, idx].copy_(saved_temp)
                req._omni_saved_gdn = None
            return ok

        _ss.StreamingSession.try_match_prefix = _match_with_gdn_save
        _ss.StreamingSession.take = _take_with_gdn_import
        _ss.StreamingSession.try_cache_finished_req = _finish_with_gdn_restore
        _ss._ora_ora_gdn_hook = True

    # 2. ForwardBatch retained_recurrent_state hook
    try:
        from sglang.srt.model_executor import forward_batch_info as _fbi
    except Exception:
        _fbi = None

    if _fbi is not None and not getattr(_fbi.ForwardBatch, "_ora_ora_gdn_retained_hook", False):
        _orig_init_new = _fbi.ForwardBatch.init_new.__func__

        @classmethod  # type: ignore[misc]
        def _init_new_with_gdn_retained(cls: Any, batch: Any, model_runner: Any, *args: Any, **kwargs: Any) -> Any:
            ret = _orig_init_new(cls, batch, model_runner, *args, **kwargs)
            reqs = getattr(batch, "reqs", None)
            if reqs:
                apply_retained_recurrent_state_for_imported(ret, reqs)
            return ret

        _fbi.ForwardBatch.init_new = _init_new_with_gdn_retained
        _fbi.ForwardBatch._ora_ora_gdn_retained_hook = True

    # 3. Scheduler synchronous RPC hook
    try:
        from sglang.srt.managers import scheduler as _sched_mod
        from sglang.srt.managers.io_struct import OpenSessionReqOutput as _OpenSessionReqOutput
    except Exception:
        _sched_mod = None
        _OpenSessionReqOutput = None

    if _sched_mod is not None and not getattr(_sched_mod.Scheduler, "_ora_ora_gdn_rpc_hook", False):
        _orig_open_session = _sched_mod.Scheduler.open_session

        def _open_session_with_gdn_rpc(self: Any, recv_req: Any) -> Any:
            req_sid = getattr(recv_req, "session_id", "") or ""
            if isinstance(req_sid, str) and req_sid.startswith("__ora_gdn_rpc__:"):
                rpc_id = req_sid.split(":", 1)[1]
                shm_dir = get_gdn_v2_shm_dir()
                req_file = shm_dir / f"rpc_req_{rpc_id}.json"
                resp_file = shm_dir / f"rpc_resp_{rpc_id}.json"
                try:
                    rpc_req = json.loads(req_file.read_text(encoding="utf-8"))
                    resp = handle_scheduler_gdn_rpc(self.tree_cache, rpc_req)
                except Exception as exc:
                    resp = {"type": "gdn_exported", "ok": False, "error": f"{type(exc).__name__}: {exc}"}
                atomic_write_json(resp_file, resp)
                if _OpenSessionReqOutput is not None:
                    return _OpenSessionReqOutput(session_id=req_sid, success=bool(resp.get("ok", False)))
                return None
            return _orig_open_session(self, recv_req)

        _sched_mod.Scheduler.open_session = _open_session_with_gdn_rpc
        _sched_mod.Scheduler._ora_ora_gdn_rpc_hook = True


def _patch_action_head_module(module: Any) -> None:
    """Install opt-in `ORA_ACTION_HEAD_FAST=1` & `ORA_ACTION_HEAD_ALL_STEPS=1` on upstream `action_head`."""
    if getattr(module, "_ora_ora_action_head_patched", False):
        return
    if not (_env_flag("ORA_ACTION_HEAD_FAST") or _env_flag("ORA_ACTION_HEAD_ALL_STEPS")):
        return

    import torch

    capture = None
    if os.environ.get("ORA_MTP_DRAFTER_CKPT"):
        from ora_ora.serving import mtp_action_drafter as mtp

        if not mtp.is_temporal_repeat():
            capture = mtp.capture_prefill_hidden
    orig_install = module.install
    fast_buf: dict[tuple[Any, ...], Any] = {}
    sub_cache: dict[tuple[Any, ...], Any] = {}
    all_steps_cache: dict[str, Any] = {}

    def _all_steps_ids(device: Any) -> Any:
        key = str(torch.device(device))
        if key not in all_steps_cache:
            toks = {int(t) for t in os.environ.get("OMNI_ACTION_VOCAB", "").split(",") if t.strip()}
            for env_name in ("OMNI_KEEP_ROUTES", "OMNI_EXTRA_ACTION_VOCAB"):
                for t in os.environ.get(env_name, "").split(","):
                    if t.strip():
                        toks.add(int(t.strip()))
            all_steps_cache[key] = torch.tensor(sorted(toks), device=device)
        return all_steps_cache[key]

    def _scatter_fast(part: Any, sel: Any, full_vocab: int, out: Any = None) -> Any:
        m = part.shape[0]
        bkey = (m, full_vocab, part.dtype, str(part.device))
        if out is not None and out.dtype == part.dtype and out.shape == (m, full_vocab):
            buf = out if fast_buf.get(bkey) is out else out.fill_(-torch.inf)
        else:
            buf = fast_buf.get(bkey)
            if buf is None:
                buf = torch.full((m, full_vocab), -torch.inf, dtype=part.dtype, device=part.device)
                fast_buf[bkey] = buf
        if full_vocab >= 2:
            buf[:, :2].fill_(-torch.inf)
        buf.index_copy_(1, sel.to(part.device), part)
        return buf

    def _patched_install(logits_mod: Any) -> None:
        orig_install(logits_mod)
        lp_cls = logits_mod.LogitsProcessor
        wrapped_orig = lp_cls._compute_lm_head
        if getattr(wrapped_orig, "_ora_ora_fast_lm_head", False):
            return

        def _compute_lm_head_fast(self: Any, hidden_states: Any, lm_head: Any, embedding_bias: Any = None, *, out: Any = None) -> Any:
            sel = module._active[0]
            if sel is None and capture is not None:
                capture(hidden_states)
            if sel is None and _env_flag("ORA_ACTION_HEAD_ALL_STEPS") and os.environ.get("OMNI_ACTION_VOCAB"):
                sel = _all_steps_ids(hidden_states.device)
            w = getattr(lm_head, "weight", None)
            if (
                sel is None
                or embedding_bias is not None
                or w is None
                or hasattr(lm_head, "set_lora")
                or (
                    getattr(lm_head, "quant_method", None) is not None
                    and logits_mod.should_apply_lm_head_quant_method(lm_head, lm_head.quant_method)
                )
            ):
                return wrapped_orig(self, hidden_states, lm_head, embedding_bias, out=out)
            key = (w.data_ptr(), w.device, sel.data_ptr())
            if key not in sub_cache:
                sub_cache[key] = w.index_select(0, sel.to(w.device)).contiguous()
            head = types.SimpleNamespace(weight=sub_cache[key])
            # Temporarily clear _active to invoke base GEMM without recursion
            prev_active = module._active[0]
            module._active[0] = None
            try:
                part = wrapped_orig(self, hidden_states, head, None, out=None)
            finally:
                module._active[0] = prev_active
            if _env_flag("ORA_ACTION_HEAD_FAST"):
                return _scatter_fast(part, sel, w.shape[0], out=out)
            full = (
                out
                if out is not None and out.dtype == part.dtype and out.shape == (part.shape[0], w.shape[0])
                else torch.empty((part.shape[0], w.shape[0]), dtype=part.dtype, device=part.device)
            )
            full.fill_(-torch.inf)
            return full.index_copy_(1, sel.to(part.device), part)

        _compute_lm_head_fast._ora_ora_fast_lm_head = True  # type: ignore[attr-defined]
        lp_cls._compute_lm_head = _compute_lm_head_fast

    module.install = _patched_install
    module._ora_ora_action_head_patched = True


def _patch_dflash_gpu_chain_module(module: Any) -> None:
    """Whitelist ORA-ORA metadata keys in `dflash_gpu_chain` when opt-in env var is enabled."""
    if getattr(module, "_ora_ora_whitelist_patched", False):
        return
    if not (
        _env_flag("ORA_DFLASH_CHAIN_WHITELIST")
        or _env_flag("ORA_DFLASH_GPU_CHAIN_WHITELIST")
        or _env_flag("ORA_ACTION_HEAD_FAST")
        or bool(os.environ.get("ORA_MTP_DRAFTER_CKPT", "").strip())
    ):
        return
    known = getattr(module, "_KNOWN", None)
    if isinstance(known, set):
        known.update(_SERVE_META_KEYS)
    orig_prepare = getattr(module, "prepare", None)
    if callable(orig_prepare):
        def _wrapped_prepare(base: Any, device: Any, v_size: Any) -> Any:
            for p in base:
                if isinstance(p, dict) and p.get("dump_first_think_logits_path"):
                    return None
            return orig_prepare(base, device, v_size)

        module.prepare = _wrapped_prepare
    module._ora_ora_whitelist_patched = True


def _patch_dflash_serving_patches_module(module: Any) -> None:
    """Fix `_forced_suffix` so `terminal_id` is never folded into 24-layer GDN state (preserves GDN parity)."""
    if getattr(module, "_ora_ora_suffix_fix_patched", False):
        return
    orig_fn = getattr(module, "_forced_suffix", None)
    if not callable(orig_fn):
        return

    def _safe_forced_suffix(batch: Any, block: int) -> Any:
        import torch

        rows = []
        for req in batch.reqs:
            cp = getattr(getattr(req, "sampling_params", None), "custom_params", None) or {}
            suf = cp.get("suffix")
            if not suf or len(suf) < 2:
                return None
            proto_raw = cp.get("one_model_protocol")
            if not proto_raw:
                return None
            proto = json.loads(proto_raw) if isinstance(proto_raw, str) else proto_raw
            n_slots = len(proto["action_schedule"])
            rows.append([len(req.output_ids), n_slots, int(proto["stop_token_id"]), int(suf[0])])
        if not rows:
            return None
        t = torch.tensor(rows, dtype=torch.int64)
        slot = t[:, :1] + torch.arange(block - 1)[None, :]
        f = torch.full_like(slot, -1)
        # Draft ONLY (<|im_end|>, \n); leave terminal_id as the unconsumed bonus token (zero GDN drift)
        for off, col in ((0, 2), (1, 3)):
            f = torch.where(slot == t[:, 1:2] + off, t[:, col : col + 1], f)
        return f.pin_memory()

    if os.environ.get("ORA_MTP_DRAFTER_CKPT"):
        from ora_ora.serving.mtp_action_drafter import install_draft

        install_draft(module)
    module._forced_suffix = _safe_forced_suffix
    module._ora_ora_suffix_fix_patched = True


def _patch_ora_sglang_mixed_models(module: Any) -> None:
    if getattr(module, "_ora_ora_mixed_patched", False):
        return
    if os.environ.get("ORA_THINKER_SM120_KERNELS") == "1" and not _env_flag("ORA_MIXED_PREFILL_W8A8"):
        from ora_ora.serving.thinker_sm120 import install_target_row

        # Strict misses must go directly to row_gemm, including in the preview profile.
        if install_target_row(module):
            module._ora_ora_mixed_patched = True
        return
    if not _env_flag("ORA_OPT_KERNELS"):
        return
    cls = getattr(module, "TargetRowMethod", None)
    if cls is None:
        return

    dual_pass = None
    if _env_flag("ORA_FP8_DUAL_PASS"):
        from ora_ora.kernels.fp8_fp16acc_sm120 import try_fp8_linear as dual_pass
    orig_apply = cls.apply
    cache: dict[str, Any] = {"init": False, "disp": None, "splitk": None, "quant": None, "fp8_mm": None}

    def _ensure_cache() -> dict[str, Any]:
        if not cache["init"]:
            cache["init"] = True
            try:
                from ora_ora.serving.sm120_static_dispatch import Sm120StaticDispatcher, get_active_dispatcher

                cache["disp"] = get_active_dispatcher() or Sm120StaticDispatcher()
            except Exception:
                pass
            try:
                from ora_ora.serving.splitk_w8a16_sm120 import splitk_w8a16_gemm

                cache["splitk"] = splitk_w8a16_gemm
            except Exception:
                pass
            try:
                from sglang.kernels.ops.gemm import fp8_scaled_mm
                from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

                cache["quant"] = sglang_per_token_quant_fp8
                cache["fp8_mm"] = fp8_scaled_mm
            except Exception:
                pass
        return cache

    def _patched_apply(self: Any, layer: Any, x: Any, bias: Any = None) -> Any:
        import torch

        if bias is not None:
            return orig_apply(self, layer, x, bias)
        if x.dtype == torch.bfloat16:
            opt = _ensure_cache()
            x2d = x.reshape(-1, x.shape[-1])
            m = int(x2d.shape[0])
            n, k = int(layer.weight.shape[0]), int(layer.weight.shape[1])
            # The resolved profile controls W8A8. W8A16 preserves the lossless prefill path.
            if m >= 64 and _env_flag("ORA_MIXED_PREFILL_W8A8", "0") and opt["quant"] is not None:
                qx, xs = opt["quant"](x2d)
                if n < 1024:
                    out = torch._scaled_mm(
                        qx, layer.weight.t(), scale_a=xs, scale_b=layer.row_scale.view(1, -1), out_dtype=torch.bfloat16
                    )
                    return out.reshape(*x.shape[:-1], n)
                if opt["fp8_mm"] is not None:
                    out = opt["fp8_mm"](
                        qx, layer.weight.t(), xs, layer.row_scale.view(-1), out_dtype=torch.bfloat16
                    )
                    return out.reshape(*x.shape[:-1], n)
            if dual_pass is not None and m < 64:
                out = dual_pass(x, layer.weight, layer.row_scale)
                if out is not None:
                    return out
            # Decode narrow N<=128 -> Split-K W8A16 SM120
            if m <= 16 and n <= 128 and opt["disp"] is not None and opt["splitk"] is not None:
                backend, rule = opt["disp"].select_fp8_backend(
                    m, n, k, is_capturing=torch.cuda.is_current_stream_capturing()
                )
                if rule is not None and backend == "splitk_w8a16_sm120":
                    out = opt["splitk"](x2d, layer.weight, layer.row_scale.view(-1))
                    return out.reshape(*x.shape[:-1], n)
        return orig_apply(self, layer, x, bias)

    cls.apply = _patched_apply
    module._ora_ora_mixed_patched = True


def _patch_dual_row_fp4(module: Any) -> None:
    from ora_ora.serving.sm120_static_dispatch import install_dual_row_fp4_thinker_hook

    install_dual_row_fp4_thinker_hook(module)


def _install_opt_kernel_hooks() -> None:
    thinker_sm120 = os.environ.get("ORA_THINKER_SM120_KERNELS") == "1"
    if _env_flag("ORA_VISION_GRAPH_FA4"):
        def _install_vision_fa4(module: Any) -> None:
            from ora_ora.serving.vision_graph_sm120 import install_vision_tail_fa4

            install_vision_tail_fa4(module)

        register_post_import_patch("sglang.srt.model_executor.one_model_vision_tail", _install_vision_fa4)

    if _env_flag("ORA_OPT_KERNELS"):
        if _env_flag("ORA_VIT_FP8"):
            from ora_ora.serving.preview_hooks import install_vision

            register_post_import_patch("sglang.srt.models.qwen3_vl", install_vision)
        if _env_flag("ORA_FUSED_NORM_NVFP4"):
            from ora_ora.serving.preview_hooks import install_norm

            register_post_import_patch("sglang.srt.layers.layernorm", install_norm)
        state: dict[str, Any] = {"disp": None, "fp8_hooked": False, "fp4_hooked": False}

        def _get_disp() -> Any:
            if state["disp"] is None:
                from ora_ora.serving.sm120_static_dispatch import Sm120StaticDispatcher

                state["disp"] = Sm120StaticDispatcher()
            return state["disp"]

        def _install_fp8(module: Any) -> None:
            from ora_ora.serving.sm120_static_dispatch import install_sglang_fp8_hook

            if install_sglang_fp8_hook(module, dispatcher=_get_disp()):
                state["fp8_hooked"] = True

        def _install_fp4(module: Any) -> None:
            from ora_ora.serving.sm120_static_dispatch import install_sglang_hook

            if install_sglang_hook(module, dispatcher=_get_disp()):
                state["fp4_hooked"] = True

        def _prewarm(runner: Any) -> None:
            disp = _get_disp()
            raw_dev = getattr(getattr(runner, "model_runner", None), "device", "cuda:0")
            dev = "cuda:0" if str(raw_dev) == "cuda" else str(raw_dev)
            if (state["fp8_hooked"] or state["fp4_hooked"]) and not disp._fp8_prewarmed:
                disp.prewarm_fp8_whitelisted_shapes(device=dev)
            q = str(
                getattr(getattr(getattr(runner, "model_runner", None), "model_config", None), "quantization", "") or ""
            ).lower()
            if state["fp4_hooked"] and ("fp4" in q) and not disp._prewarmed:
                disp.prewarm_whitelisted_shapes(device=dev)

        def _wrap_runner(cls_name: str) -> Callable[[Any], None]:
            def _installer(module: Any) -> None:
                cls = getattr(module, cls_name, None)
                if cls is None or getattr(cls, "_ora_ora_prewarm_wrapped", False):
                    return
                orig_capture = cls._capture

                def _wrapped_capture(self: Any) -> Any:
                    _prewarm(self)
                    return orig_capture(self)

                cls._capture = _wrapped_capture
                cls._ora_ora_prewarm_wrapped = True

            return _installer

        register_post_import_patch("sglang.srt.layers.quantization.fp8_utils", _install_fp8)
        register_post_import_patch("sglang.srt.layers.quantization.fp8", _install_fp8)
        if not thinker_sm120:
            register_post_import_patch("sglang.srt.layers.quantization.modelopt_quant", _install_fp4)
        register_post_import_patch(
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner",
            _wrap_runner("DecodeCudaGraphRunner"),
        )
        register_post_import_patch(
            "sglang.srt.model_executor.runner.prefill_cuda_graph_runner",
            _wrap_runner("PrefillCudaGraphRunner"),
        )

    if thinker_sm120:
        import ora_ora.serving.thinker_sm120 as strict

        register_post_import_patch("sglang.srt.layers.quantization.modelopt_quant", strict.install_fp4)
        register_post_import_patch("ora_sglang_mixed.nvfp4", strict.install_draft_fp4)
        if not _env_flag("ORA_VIT_FP8"):
            register_post_import_patch("sglang.srt.models.qwen3_vl", strict.install_vision)
    if thinker_sm120 or _env_flag("ORA_OPT_KERNELS"):
        register_post_import_patch("ora_sglang_mixed.models", _patch_ora_sglang_mixed_models)

    # Wrap the existing FP4 dispatch so decode and provider misses retain its behavior.
    if os.environ.get("ORA_THINKER_DUAL_ROW_FP4") == "1":
        register_post_import_patch("sglang.srt.layers.quantization.modelopt_quant", _patch_dual_row_fp4)

    register_post_import_patch("action_head", _patch_action_head_module)
    register_post_import_patch("dflash_gpu_chain", _patch_dflash_gpu_chain_module)
    register_post_import_patch("dflash_serving_patches", _patch_dflash_serving_patches_module)


# Pass only the frontend's verified camera layout to the spawned model worker.
def configure_vision_peer(policy: Any, shapes: Any) -> None:
    from ora_ora.serving.vision_peer import DEFAULT_CAM_SHAPE

    os.environ.pop("ORA_VISION_PEER_LAYOUT", None)
    if len(shapes) != 3 or policy.hidden_size != 4096:
        return
    # The server advertises mixed robot sizes. Fixed-graph clients declare equal sizes.
    shape = shapes[2] if shapes[0] == shapes[1] == shapes[2] else DEFAULT_CAM_SHAPE
    try:
        encoder = policy.encoder
        if shape not in encoder._cuda_image_shapes:
            import numpy as np

            encoder._process_image_cuda(np.zeros(shape, dtype=np.uint8))
        route = encoder._cuda_image_shapes.get(shape)
        if not isinstance(route, tuple):
            return
        grid, patch, temporal, merge = route
        os.environ["ORA_VISION_PEER_LAYOUT"] = json.dumps({
            "shape": shape, "grid": grid.tolist(), "patch": int(patch),
            "temporal": int(temporal), "merge": int(merge),
            "stats": [list(map(float, values)) for values in policy.adapter._image_stats],
        })
    except Exception as exc:
        logger.warning("VisionPeer camera layout unavailable, retaining local vision: %s", exc)


class _PeerEncoder:
    # The scheduler owns the Thinker's visual weights and an independent replay stream.
    def __init__(self, visual, shape, grid, patch, temporal, merge, stats):
        import torch
        from ora_ora.serving.direct_actor_runtime import _CameraPixels, _record, _vision_forward, verify_strict_bf16_vit
        from ora_ora.serving.vision_peer import VisionPeerSpec

        verify_strict_bf16_vit(visual)
        _, height, width = grid[0]
        self.spec = VisionPeerSpec(tuple(shape), (height * width // (merge * merge), 4096))
        self.device = visual.device
        with torch.inference_mode(), torch.cuda.device(self.device):
            self.pixels = _CameraPixels(grid, patch, temporal, merge, stats, self.device)
            self.forward, self.backend = _vision_forward(visual, grid)
            self.host = torch.zeros((1, *shape), device="cpu", dtype=torch.uint8, pin_memory=True)
            self.out = torch.empty(self.spec.emb_shape, device=self.device, dtype=torch.bfloat16)
            self.graph = _record(lambda: self.out.copy_(self.forward(self.pixels(self.host))), keep_graph=False)
            self.stream = torch.cuda.Stream(device=self.device)
            self.stream.wait_stream(torch.cuda.current_stream())

    def __call__(self, shm, backend):
        import torch

        if backend != self.backend:
            raise ValueError("VisionPeer encoder backend mismatch")
        with torch.inference_mode(), torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self.host[0].copy_(shm.input_t)
            self.graph.replay()
            shm.output_t.copy_(self.out, non_blocking=True)
            self.stream.synchronize()  # Publish only once the BF16 download has completed.


def _start_vision_peer(scheduler):
    from ora_ora.serving.vision_peer import VisionPeerPaths, VisionPeerServer

    paths = VisionPeerPaths.from_socket(os.environ["ORA_VISION_PEER_SOCKET"])
    layout = json.loads(os.environ["ORA_VISION_PEER_LAYOUT"])
    encode = _PeerEncoder(scheduler.tp_worker.model_runner.model.visual, **layout)
    server = VisionPeerServer(paths, encode, spec=encode.spec, create_shm=True,
                              exclusive_shm=True, unlink_shm_on_close=True)
    try:
        server.start_background()
    except BaseException:
        server.close()
        raise
    return server


def _patch_vision_peer_scheduler(module: Any) -> None:
    cls = module.Scheduler
    if getattr(cls, "_ora_vision_peer", False):
        return
    original_loop = cls.run_event_loop

    def run_event_loop(self, *args, **kwargs):
        try:
            peer = _start_vision_peer(self)
        except Exception as exc:
            logger.warning("VisionPeer unavailable, retaining local vision: %s", exc)
            return original_loop(self, *args, **kwargs)
        with peer, contextlib.ExitStack() as busy:
            run_batch, on_idle = self.run_batch, self.on_idle
            active = False

            # Hold admission closed across prefill, all decode batches and queued results.
            def run_busy(*a, **kw):
                nonlocal active
                if not active:
                    busy.enter_context(peer.thinker_busy())
                    active = True
                return run_batch(*a, **kw)

            def resume_if_idle(*a, **kw):
                nonlocal active
                if active and self.is_fully_idle():
                    busy.close()
                    active = False
                ret = on_idle(*a, **kw)
                # Yield the GIL briefly while SGLang is fully idle so VisionPeerServer isn't starved.
                if not active:
                    time.sleep(0.0005)
                return ret

            self.run_batch, self.on_idle = run_busy, resume_if_idle
            try:
                return original_loop(self, *args, **kwargs)
            finally:
                self.run_batch, self.on_idle = run_batch, on_idle

    cls.run_event_loop = run_event_loop
    cls._ora_vision_peer = True


def install_all_hooks() -> dict[str, bool]:
    """Entry point invoked by upstream `sitecustomize.py` overlay hook."""
    _install_gdn_sync_hooks()
    _install_opt_kernel_hooks()
    if os.environ.get("ORA_VISION_PEER_SOCKET") and os.environ.get("ORA_VISION_PEER_LAYOUT"):
        register_post_import_patch("sglang.srt.managers.scheduler", _patch_vision_peer_scheduler)
    return {
        "gdn_sync": True,
        "opt_kernels": _env_flag("ORA_OPT_KERNELS"),
        "vision_graph_fa4": _env_flag("ORA_VISION_GRAPH_FA4"),
        "action_head_fast": _env_flag("ORA_ACTION_HEAD_FAST"),
        "action_head_all_steps": _env_flag("ORA_ACTION_HEAD_ALL_STEPS"),
        "dflash_chain_whitelist": _env_flag("ORA_DFLASH_CHAIN_WHITELIST"),
        "fast_host_pipe": _env_flag("ORA_FAST_HOST_PIPE"),
        "fsq_decode_gpu": _env_flag("ORA_FSQ_DECODE_GPU"),
    }


# Frontend Helpers Called by Fenced `serve.py` Overlay Hooks
def maybe_pin_pixel_values(owner: Any, pv_src: Any) -> Any:
    """Pin uint8 camera tensor into a reusable host buffer when `ORA_FAST_HOST_PIPE=1`."""
    if not _env_flag("ORA_FAST_HOST_PIPE"):
        return pv_src
    import torch

    if getattr(pv_src, "device", None) is not None and pv_src.device.type == "cpu" and not pv_src.is_pinned():
        pbuf = getattr(owner, "_ora_ora_pinned_pv_buf", None)
        if pbuf is None or pbuf.shape != pv_src.shape or pbuf.dtype != pv_src.dtype:
            pbuf = torch.empty(pv_src.shape, dtype=pv_src.dtype, pin_memory=True)
            owner._ora_ora_pinned_pv_buf = pbuf
        pbuf.copy_(pv_src)
        return pbuf
    return pv_src


def emit_route_stats(logits_row: Any, table: Any, think: int, n: int, key: Any, route_tag: str | None) -> None:
    """Compute and emit route/entropy stats using compact 4k indexing when `ORA_FAST_HOST_PIPE=1`."""
    if not route_tag or _env_flag("ORA_SKIP_ROUTE_STATS"):
        return
    import torch

    if _env_flag("ORA_FAST_HOST_PIPE"):
        rcache = builtins.__dict__.setdefault("_ora_ora_route_compact_cache", {})
        rkey = (key, logits_row.device, logits_row.shape[-1])
        rentry = rcache.get(rkey)
        if rentry is None:
            idx_r0 = (~table[0]).nonzero(as_tuple=False).squeeze(-1).contiguous()
            idx_a0 = (~table[n + 5]).nonzero(as_tuple=False).squeeze(-1).contiguous()
            thk_pos = int((idx_r0 == think).nonzero(as_tuple=False)[0].item())
            rentry = (idx_r0, idx_a0, thk_pos)
            rcache[rkey] = rentry
        idx_r0, idx_a0, thk_pos = rentry
        r0_c = logits_row.index_select(0, idx_r0).float()
        p_thk_t = r0_c.softmax(-1)[thk_pos]
        want_thk_t = (r0_c.argmax() == thk_pos).float()
        a0_c = logits_row.index_select(0, idx_a0).float()
        logp_a0 = torch.log_softmax(a0_c, dim=-1)
        p_a0 = logp_a0.exp()
        h0_t = -(p_a0 * logp_a0).sum()
        vals = torch.stack((p_thk_t, want_thk_t, h0_t)).tolist()
        p_thk, want_thk, h0 = float(vals[0]), int(vals[1] > 0.5), float(vals[2])
    else:
        r0 = logits_row.masked_fill(table[0], -torch.inf).float()
        p_thk = float(r0.softmax(-1)[think].item())
        want_thk = 1 if int(r0.argmax().item()) == think else 0
        a0 = logits_row.masked_fill(table[n + 5], -torch.inf).float()
        logp_a0 = torch.log_softmax(a0, dim=-1)
        p_a0 = logp_a0.exp()
        h0 = float(-(p_a0 * torch.where(p_a0 > 0, logp_a0, torch.zeros_like(logp_a0))).sum().item())
    if -1e-6 < h0 < 0.0:
        h0 = 0.0
    try:
        with open(f"/dev/shm/ora_rt_{route_tag}", "w", encoding="utf-8") as rf:
            rf.write(f"{p_thk:.6f} {want_thk} {h0:.6f}")
    except OSError:
        pass


def create_fsq_decoder(policy: Any, fallback_factory: Callable[[], Any]) -> Any:
    """Instantiate in-process GPU CUDA-Graph FSQ decoder when `ORA_FSQ_DECODE_GPU=1`, else CPU pool."""
    if not _env_flag("ORA_FSQ_DECODE_GPU"):
        return fallback_factory()
    import numpy as np
    from ora_ora.serving.fsq_gpu_decode import FsqGpuGraphDecoder

    warm = [slot[0] for slot in policy.protocol.action_schedule]
    reference = policy.decoder.decode(warm)
    use_graph = _env_flag("ORA_FSQ_DECODE_GRAPH", "1")
    fsq = FsqGpuGraphDecoder.from_policy(policy, device="cuda", use_cuda_graph=use_graph)
    gpu_warm = fsq.decode_sync(warm)
    max_diff = float(np.abs(gpu_warm - reference).max())
    if max_diff > 1e-5:
        raise RuntimeError(f"GPU FSQ decode disagrees with reference (max_abs={max_diff:.3e} > 1e-5)")
    warm2 = [slot[-1] for slot in policy.protocol.action_schedule]
    if warm2 != warm and np.array_equal(gpu_warm, fsq.decode_sync(warm2)):
        raise RuntimeError("GPU FSQ CUDA Graph failed multi-input buffer-swap self-check")
    logger.info("[ora-ora] GPU FSQ decoder active (cuda_graph=%s, max_abs=%.3e)", use_graph, max_diff)
    return fsq


def install_fast_host_jpeg_hook(streaming_server_cls: Any, stream_srv_mod: Any) -> None:
    """Wrap `StreamingInferenceServer._observation_from_message` with 3-cam parallel JPEG decode."""
    if os.environ.get("ORA_PROFILE") == "oh-my-gah" and hasattr(sys.modules["__main__"], "SglangSession"):
        from ora_ora.serving.preview_hooks import install_route_feedback

        install_route_feedback(sys.modules["__main__"].SglangSession)
    if not _env_flag("ORA_FAST_HOST_PIPE") or getattr(streaming_server_cls, "_ora_ora_jpeg_patched", False):
        return
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from ora_ora.serving.async_overlap_runtime import decode_jpeg_exact

    jpeg_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="ora-ora-jpeg")
    orig_decode = streaming_server_cls._observation_from_message

    def _fast_obs(self: Any, message: dict[str, Any], camera_shapes: Any = None) -> Any:
        if message.get("image_encoding") == "jpeg":
            imgs = tuple(message["images"])
            shapes = self.config.camera_shapes if camera_shapes is None else camera_shapes
            if len(imgs) == len(shapes) and len(imgs) > 1:
                if sum(h * w * c for h, w, c in shapes) > self.config.max_message_size:
                    raise stream_srv_mod.ProtocolError("decoded JPEG observations exceed the message size limit")
                t_j0 = time.monotonic_ns()
                try:
                    pbufs = getattr(self, "_ora_ora_pinned_cam_bufs", None)
                    if (
                        pbufs is None
                        or len(pbufs) != len(shapes)
                        or any(tuple(b.shape) != tuple(sh) for b, sh in zip(pbufs, shapes))
                    ):
                        pbufs = [
                            torch.empty(sh, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
                            for sh in shapes
                        ]
                        self._ora_ora_pinned_cam_bufs = pbufs
                    futs = [
                        jpeg_pool.submit(decode_jpeg_exact, im, sh, backend="torchvision", out_buf=pb.numpy())
                        for im, sh, pb in zip(imgs, shapes, pbufs)
                    ]
                    dec_imgs = tuple(f.result() for f in futs)
                except Exception as exc:
                    raise stream_srv_mod.ProtocolError("Invalid observation JPEG") from exc
                stream_srv_mod.trace_latency(
                    "jpeg_decode_completed",
                    message["session_id"],
                    message["observation_seq"],
                    decode_ms=(time.monotonic_ns() - t_j0) / 1e6,
                )
                msg2 = dict(message)
                msg2["image_encoding"] = "raw"
                msg2["images"] = dec_imgs
                return orig_decode(self, msg2, camera_shapes=camera_shapes)
        return orig_decode(self, message, camera_shapes=camera_shapes)

    streaming_server_cls._observation_from_message = _fast_obs
    streaming_server_cls._ora_ora_jpeg_patched = True


async def export_gdn_ws_rpc(
    backend: Any,
    msg: dict[str, Any],
    active_ws_session_id: str | None = None,
) -> dict[str, Any]:
    """Execute on-demand `export_gdn` / `dump_gdn_state` via synchronous SGLang scheduler RPC."""
    from sglang.srt.managers.io_struct import OpenSessionReqInput

    op = "dump_state" if msg.get("type") == "dump_gdn_state" else "export_gdn"
    sid = str(msg.get("sid") or msg.get("session_id") or active_ws_session_id or "")
    seq = int(msg.get("seq", 0))
    gdn_mode = str(msg.get("gdn_mode", "correct"))
    if op == "export_gdn" and gdn_mode == "off":
        return {
            "type": "gdn_exported",
            "ok": True,
            "sid": sid,
            "seq": seq,
            "source_seq": seq,
            "gdn_mode": "off",
            "export_ms": 0.0,
            "temp_norm": 0.0,
            "conv_norm": 0.0,
            "path": "",
            "error": None,
        }

    sessions = getattr(backend, "_active_sessions", {})
    sess = sessions.get(sid)
    if sess is None and active_ws_session_id:
        sess = sessions.get(str(active_ws_session_id))
    if sess is None:
        for k, v in sessions.items():
            if sid and (k.startswith(sid) or sid.startswith(k)):
                sess = v
                break
    if sess is None:
        return {
            "type": "gdn_exported",
            "ok": False,
            "sid": sid,
            "seq": seq,
            "source_seq": seq,
            "gdn_mode": gdn_mode,
            "export_ms": 0.0,
            "temp_norm": 0.0,
            "conv_norm": 0.0,
            "path": "",
            "error": f"unknown active session for sid={sid!r}",
        }

    shm_dir = get_gdn_v2_shm_dir()
    rpc_id = uuid.uuid4().hex
    req_file = shm_dir / f"rpc_req_{rpc_id}.json"
    resp_file = shm_dir / f"rpc_resp_{rpc_id}.json"
    rpc_payload = {
        "op": op,
        "engine_session_id": sess.session.session_id,
        "sid": sid,
        "seq": seq,
        "chunk_idx": int(msg.get("chunk_idx", 0)),
        "episode_id": str(msg.get("episode_id", "")),
        "gdn_mode": gdn_mode,
        "out_path": msg.get("out_path"),
    }
    atomic_write_json(req_file, rpc_payload)
    try:
        await backend.engine.tokenizer_manager.open_session(
            OpenSessionReqInput(
                session_id=f"__ora_gdn_rpc__:{rpc_id}",
                capacity_of_str_len=1,
                streaming=False,
                attention_eviction=False,
            ),
            None,
        )
        if resp_file.exists():
            return json.loads(resp_file.read_text(encoding="utf-8"))
        return {
            "type": "gdn_exported",
            "ok": False,
            "sid": sid,
            "seq": seq,
            "source_seq": seq,
            "gdn_mode": gdn_mode,
            "export_ms": 0.0,
            "temp_norm": 0.0,
            "conv_norm": 0.0,
            "path": "",
            "error": "scheduler did not write rpc_resp",
        }
    finally:
        for f in (req_file, resp_file):
            with contextlib.suppress(FileNotFoundError):
                f.unlink()


class _OraOraWsProxy:
    """Transparently intercepts `export_gdn` / `dump_gdn_state` MsgPack messages before `StreamingInferenceServer`."""

    def __init__(self, ws: Any, backend_ref: Any) -> None:
        self._ws = ws
        self._backend = backend_ref
        self._active_ws_sid: str | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ws, name)

    async def send(self, data: Any) -> Any:
        return await self._ws.send(data)

    async def close(self, *args: Any, **kwargs: Any) -> Any:
        return await self._ws.close(*args, **kwargs)

    def __aiter__(self) -> Any:
        return self._iterate()

    async def _iterate(self) -> Any:
        import msgpack as _mp

        async for payload in self._ws:
            if isinstance(payload, (bytes, bytearray)):
                try:
                    msg = _mp.unpackb(payload, raw=False)
                except Exception:
                    msg = None
                if isinstance(msg, dict):
                    mtype = msg.get("type")
                    if mtype == "start_episode" and msg.get("session_id"):
                        self._active_ws_sid = str(msg["session_id"])
                    elif mtype in ("export_gdn", "dump_gdn_state"):
                        if hasattr(self._backend, "export_direct_gdn"):
                            resp = self._backend.export_direct_gdn(msg, self._active_ws_sid)
                        else:
                            resp = await export_gdn_ws_rpc(self._backend, msg, self._active_ws_sid)
                        await self._ws.send(_mp.packb(resp, use_bin_type=True))
                        continue
            yield payload


def wrap_streaming_server_cls(base_cls: type) -> type:
    """Return a `StreamingInferenceServer` subclass wired with `_OraOraWsProxy`."""

    class _OraOraStreamingServer(base_cls):  # type: ignore[valid-type,misc]
        async def _handle_admitted_client(self, websocket: Any) -> None:
            await super()._handle_admitted_client(_OraOraWsProxy(websocket, self._backend))

    return _OraOraStreamingServer
