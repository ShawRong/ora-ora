# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Install, verify and restore the upstream Ora overlay using one-time backups."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import py_compile
import shutil
import tempfile
from typing import Any

from ora_ora import __version__
from ora_ora.serving.runtime import UPSTREAM_ORA_PINNED_COMMIT

OVERLAY_MARKER_START = "# >>> ora-ora overlay >>>"
OVERLAY_MARKER_END = "# <<< ora-ora overlay <<<"
BACKUP_SUFFIX = ".bak_pre_ora_ora"
MANIFEST_FILENAME = ".ora_ora_overlay.json"

_SITECUSTOMIZE_SNIPPET = f"""
{OVERLAY_MARKER_START}
try:
    import ora_ora.serving.overlay_hooks as _ora_ora_hooks
    _ora_ora_hooks.install_all_hooks()
except Exception as _ora_ora_exc:
    import sys as _ora_ora_sys
    print(f"[ora-ora] overlay hook warning: {{_ora_ora_exc}}", file=_ora_ora_sys.stderr, flush=True)
{OVERLAY_MARKER_END}
"""

# Anchor-verified transformations against upstream amazon-far/Ora (851ec44c) serving/sglang/serve.py
_SERVE_PATCHES: list[tuple[str, str, str]] = [
    (
        "pinned_pixel_values",
        """                pixels = None if not image_grid_thw_cpu.numel() else normalize_uint8_pixels(
                    pixel_values.to(self._device, non_blocking=True), torch.bfloat16, mean, std)""",
        f"""                {OVERLAY_MARKER_START}
                if not image_grid_thw_cpu.numel():
                    pixels = None
                else:
                    from ora_ora.serving.overlay_hooks import maybe_pin_pixel_values as _ora_ora_pin_pv
                    _pv_src = _ora_ora_pin_pv(self, pixel_values)
                    pixels = normalize_uint8_pixels(_pv_src.to(self._device, non_blocking=True), torch.bfloat16, mean, std)
                {OVERLAY_MARKER_END}""",
    ),
    (
        "fast_protocol_route_stats_and_disable_think",
        """            if not out:
                row, t, k = 0, 1.0, 1  # route token: greedy over the allowed first tokens (TRT runner rule)""",
        f"""            if not out:
                {OVERLAY_MARKER_START}
                from ora_ora.serving.overlay_hooks import emit_route_stats as _ora_ora_emit_rt
                _ora_ora_emit_rt(logits[i], table, think, n, key, params.get("route_tag"))
                _disable_think = bool(params.get("disable_think")) and force is None
                row, t, k = (n + 5 if _disable_think else 0), 1.0, 1
                {OVERLAY_MARKER_END}""",
    ),
    (
        "engine_session_init_stats",
        """        self.resident_tokens = self.next_position = self.turn = 0""",
        f"""        self.resident_tokens = self.next_position = self.turn = 0
        {OVERLAY_MARKER_START}
        self.last_p_think = 0.0
        self.last_want_think = False
        self.last_action_entropy_h0 = 0.0
        {OVERLAY_MARKER_END}""",
    ),
    (
        "engine_session_generate_sig",
        """    async def generate(self, prepared, sampling_rule, *, force: int | None = None, chat: bool = False,
                       guard: list[int] | None = None, prefill: bool = False, base: int | None = None,
                       evict: bool = False) -> tuple[str, list[int], bool]:""",
        f"""    async def generate(self, prepared, sampling_rule, *, force: int | None = None, chat: bool = False,
                       guard: list[int] | None = None, prefill: bool = False, base: int | None = None,
                       evict: bool = False, disable_think: bool = False, preserve_gdn: bool = False,
                       gdn_sync_sid: str | None = None) -> tuple[str, list[int], bool]:  # {OVERLAY_MARKER_START}""",
    ),
    (
        "engine_session_custom_params",
        """                    "stop_token_ids_only": True, "custom_params": {**self.custom_params, "sampling": sampling_rule,
                                                                   "force": force, "chat": chat, "guard": guard}}  # fmt: skip""",
        f"""                    "stop_token_ids_only": True, "custom_params": {{**self.custom_params, "sampling": sampling_rule,
                                                                   "force": force, "chat": chat, "guard": guard,
                                                                   "disable_think": disable_think, "preserve_gdn": preserve_gdn,
                                                                   "gdn_sync_sid": gdn_sync_sid,
                                                                   "route_tag": None if (prefill or chat) else f"{{self.session_id}}_{{self.turn}}"}}}}  # {OVERLAY_MARKER_START}""",
    ),
    (
        "sglang_session_register",
        """        self.next_temperature = self.last_base_temperature = None  # adaptive action temperature""",
        f"""        self.next_temperature = self.last_base_temperature = None  # adaptive action temperature
        {OVERLAY_MARKER_START}
        self._register_keys = []
        backend._register_session(self)
        {OVERLAY_MARKER_END}""",
    ),
    (
        "sglang_session_infer_role_split_and_fast_prepare",
        """        prepared = await asyncio.to_thread(p.prepare_gpu, model_obs, self.prompt if self.turns == 0 else None)
        t1 = time.perf_counter()
        rule = self._rule(observation)
        base_t = rule[2]
        if b.adaptive_action_temperature and self.last_base_temperature == base_t:
            rule[2] = self.next_temperature
        guard = [self.repeat_slot, *self.prev_action] if b.prevent_repeats and self.prev_action is not None else None
        force = p.protocol.think_token_id if self.turns == 0 and b.force_opening_reasoning else None
        kind, ids, fired = await self.session.generate(prepared, rule, force=force, guard=guard)""",
        f"""        {OVERLAY_MARKER_START}
        if os.environ.get("ORA_FAST_HOST_PIPE", "0") == "1" and b.engine.server_args.max_running_requests == 1:
            prepared = p.prepare_gpu(model_obs, self.prompt if self.turns == 0 else None)
        else:
            prepared = await asyncio.to_thread(p.prepare_gpu, model_obs, self.prompt if self.turns == 0 else None)
        t1 = time.perf_counter()
        rule = self._rule(observation)
        base_t = rule[2]
        if b.adaptive_action_temperature and self.last_base_temperature == base_t:
            rule[2] = self.next_temperature
        guard = [self.repeat_slot, *self.prev_action] if b.prevent_repeats and self.prev_action is not None else None
        _sess_rid = str(getattr(self.context, "robot_id", "") or "")
        _sess_action_only = b.action_only or _sess_rid.startswith("gdnsync-act:")
        _gdn_sync_sid = _sess_rid.split(":", 1)[1] if _sess_rid.startswith("gdnsync-thk:") else None
        _sess_force_open = False if _sess_action_only else b.force_opening_reasoning
        force = p.protocol.think_token_id if (b.think_only or (self.turns == 0 and _sess_force_open)) else None
        kind, ids, fired = await self.session.generate(
            prepared, rule, force=force, guard=guard,
            disable_think=_sess_action_only, gdn_sync_sid=_gdn_sync_sid,
        )
        {OVERLAY_MARKER_END}""",
    ),
    (
        "sglang_session_prefill_gdn_freeze",
        """        kind, _, _ = await self.session.generate(turn, self._rule(prefill.observation),
                                                 force=p.protocol.think_token_id, prefill=True)  # fmt: skip""",
        f"""        {OVERLAY_MARKER_START}
        _author = str(getattr(prefill, "author", "") or "")
        _preserve_gdn = (":gdn_freeze" in _author) and (self.turns > 0)
        kind, _, _ = await self.session.generate(
            turn, self._rule(prefill.observation),
            force=p.protocol.think_token_id, prefill=True, preserve_gdn=_preserve_gdn,
        )
        {OVERLAY_MARKER_END}""",
    ),
    (
        "sglang_session_close_unregister",
        """    async def close(self) -> None:
        if self.opened:""",
        f"""    async def close(self) -> None:
        {OVERLAY_MARKER_START}
        self.backend._unregister_session(self)
        {OVERLAY_MARKER_END}
        if self.opened:""",
    ),
    (
        "sglang_backend_init_fsq_and_roles",
        """    def __init__(self, engine, policy: Policy, session_cfg, default_sampling, *, prevent_repeats: bool = True,
                 adaptive_action_temperature: bool = True, force_opening_reasoning: bool = True) -> None:  # fmt: skip
        self.engine, self.policy, self.session_cfg = engine, policy, session_cfg
        self.default_sampling = list(default_sampling)
        self.prevent_repeats, self.adaptive_action_temperature = prevent_repeats, adaptive_action_temperature
        self.force_opening_reasoning = force_opening_reasoning
        self.action_temperature_max = 1.0 if adaptive_action_temperature else None
        self.fsq = FsqDecodePool(policy.checkpoint)
        warm = [slot[0] for slot in policy.protocol.action_schedule]
        reference = policy.decoder.decode(warm)
        for f in [self.fsq.pool.submit(_fsq_worker_decode, warm) for _ in range(4)]:  # start + check both workers
            if np.abs(f.result() - reference).max() > 1e-5:
                raise RuntimeError("CPU FSQ decode disagrees with the CUDA decoder")
        self.processor = FastProtocolProcessor.to_str()""",
        f"""    def __init__(self, engine, policy: Policy, session_cfg, default_sampling, *, prevent_repeats: bool = True,
                 adaptive_action_temperature: bool = True, force_opening_reasoning: bool = True,
                 action_only: bool = False, think_only: bool = False) -> None:  # {OVERLAY_MARKER_START}
        self.engine, self.policy, self.session_cfg = engine, policy, session_cfg
        self.default_sampling = list(default_sampling)
        self.prevent_repeats, self.adaptive_action_temperature = prevent_repeats, adaptive_action_temperature
        self.force_opening_reasoning = force_opening_reasoning
        self.action_only = action_only
        self.think_only = think_only
        self.action_temperature_max = 1.0 if adaptive_action_temperature else None
        self._active_sessions: dict[str, SglangSession] = {{}}
        from ora_ora.serving.overlay_hooks import create_fsq_decoder as _ora_ora_create_fsq
        def _cpu_fsq_fallback():
            pool = FsqDecodePool(policy.checkpoint)
            warm = [slot[0] for slot in policy.protocol.action_schedule]
            reference = policy.decoder.decode(warm)
            for f in [pool.pool.submit(_fsq_worker_decode, warm) for _ in range(4)]:
                if np.abs(f.result() - reference).max() > 1e-5:
                    raise RuntimeError("CPU FSQ decode disagrees with the CUDA decoder")
            return pool
        self.fsq = _ora_ora_create_fsq(policy, _cpu_fsq_fallback)
        self.processor = FastProtocolProcessor.to_str()

    def _register_session(self, sess: SglangSession) -> None:
        keys = [str(sess.context.session_id), str(sess.session.session_id)]
        rid = str(getattr(sess.context, "robot_id", "") or "")
        if rid.startswith("gdnsync-act:") or rid.startswith("gdnsync-thk:"):
            keys.append(rid.split(":", 1)[1])
        sess._register_keys = keys
        for k in keys:
            self._active_sessions[k] = sess

    def _unregister_session(self, sess: SglangSession) -> None:
        for k in getattr(sess, "_register_keys", ()):
            if self._active_sessions.get(k) is sess:
                self._active_sessions.pop(k, None)
    {OVERLAY_MARKER_END}""",
    ),
    (
        "cli_role_split_flags",
        """    ap.add_argument("--force-opening-reasoning", action=argparse.BooleanOptionalAction, default=True,
                    help="the episode's first turn is a reasoning turn (TRT streaming contract)")""",
        f"""    ap.add_argument("--force-opening-reasoning", action=argparse.BooleanOptionalAction, default=True,
                    help="the episode's first turn is a reasoning turn (TRT streaming contract)")
    {OVERLAY_MARKER_START}
    ap.add_argument("--action-only", action="store_true", help="mask think_token_id at route slot 0 (Fast-Actor)")
    ap.add_argument("--think-only", action="store_true", help="force think_token_id on every observation (Slow-Thinker)")
    {OVERLAY_MARKER_END}""",
    ),
    (
        "fast_host_jpeg_hook",
        """    from ora.inference.streaming.server import StreamingInferenceServer, StreamingServerCfg""",
        f"""    from ora.inference.streaming.server import StreamingInferenceServer, StreamingServerCfg
    {OVERLAY_MARKER_START}
    import ora.inference.streaming.server as _ora_ora_stream_srv_mod
    from ora_ora.serving.overlay_hooks import (
        install_fast_host_jpeg_hook as _ora_ora_install_jpeg_hook,
        wrap_streaming_server_cls as _ora_ora_wrap_server_cls,
    )
    _ora_ora_install_jpeg_hook(StreamingInferenceServer, _ora_ora_stream_srv_mod)
    {OVERLAY_MARKER_END}""",
    ),
    (
        "skip_detokenizer_opt_in",
        """    settings["mm_feature_transport"] = "cuda_ipc"  # GPU pixels go to the scheduler by CUDA IPC, not pickle""",
        f"""    settings["mm_feature_transport"] = "cuda_ipc"  # GPU pixels go to the scheduler by CUDA IPC, not pickle
    {OVERLAY_MARKER_START}
    if os.environ.get("ORA_FAST_HOST_PIPE", "0") == "1" and args.action_only and os.environ.get("ORA_SKIP_DETOKENIZER", "1") == "1":
        settings["skip_tokenizer_init"] = True
    if os.environ.get("ORA_VISION_PEER_SOCKET") and (args.think_only or os.environ.get("ORA_VISION_PEER_SERVER") == "1"):
        from ora_ora.serving.overlay_hooks import configure_vision_peer
        configure_vision_peer(policy, shapes)
    {OVERLAY_MARKER_END}""",
    ),
    (
        "sglang_backend_construct_and_ws_proxy",
        """    backend = SglangBackend(engine, policy, session_cfg, (float(s[0]), int(s[1]), float(s[2]), int(s[3])),
                            prevent_repeats=args.prevent_repeated_action_turns,
                            adaptive_action_temperature=args.adaptive_action_temperature,
                            force_opening_reasoning=args.force_opening_reasoning)  # fmt: skip
    image_processor = policy.adapter.processor.image_processor

    def image_tokens(shape) -> int:  # model tokens of one camera image (processor resize grid, merged)
        return image_processor.get_number_of_image_patches(shape[0], shape[1], {}) // image_processor.merge_size**2

    server = StreamingInferenceServer(""",
        f"""    backend = SglangBackend(engine, policy, session_cfg, (float(s[0]), int(s[1]), float(s[2]), int(s[3])),
                            prevent_repeats=args.prevent_repeated_action_turns,
                            adaptive_action_temperature=args.adaptive_action_temperature,
                            force_opening_reasoning=args.force_opening_reasoning,
                            action_only=args.action_only, think_only=args.think_only)  # {OVERLAY_MARKER_START}
    image_processor = policy.adapter.processor.image_processor

    def image_tokens(shape) -> int:  # model tokens of one camera image (processor resize grid, merged)
        return image_processor.get_number_of_image_patches(shape[0], shape[1], {{}}) // image_processor.merge_size**2

    server = _ora_ora_wrap_server_cls(StreamingInferenceServer)(  # {OVERLAY_MARKER_END}""",
    ),
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_ora_paths(ora_root: str | Path) -> tuple[Path, Path, Path, Path]:
    root = Path(ora_root).expanduser().resolve()
    serve_py = root / "serving" / "sglang" / "serve.py"
    sitecustomize_py = root / "serving" / "sglang" / "overlay" / "sitecustomize.py"
    manifest = root / "serving" / "sglang" / MANIFEST_FILENAME
    return root, serve_py, sitecustomize_py, manifest


@dataclass
class OverlayStatus:
    action: str
    ora_root: str
    installed: bool
    sitecustomize_hooked: bool
    serve_py_hooked: bool
    backups_present: bool
    external_role_split_present: bool
    ora_ora_version: str = __version__
    pinned_upstream_commit: str = UPSTREAM_ORA_PINNED_COMMIT
    details: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_overlay(ora_root: str | Path) -> OverlayStatus:
    """Inspect whether the ORA-ORA overlay is installed on `ora_root`."""
    root, serve_py, sitecustomize_py, _ = _resolve_ora_paths(ora_root)
    errors: list[str] = []
    details: list[str] = []

    if not serve_py.is_file():
        errors.append(f"Missing upstream Ora file: {serve_py}")
    if not sitecustomize_py.is_file():
        errors.append(f"Missing upstream Ora file: {sitecustomize_py}")

    sc_hooked = False
    srv_hooked = False
    ext_role_split = False
    if sitecustomize_py.is_file():
        sc_txt = sitecustomize_py.read_text(encoding="utf-8", errors="ignore")
        sc_hooked = OVERLAY_MARKER_START in sc_txt and "ora_ora.serving.overlay_hooks" in sc_txt
    if serve_py.is_file():
        srv_txt = serve_py.read_text(encoding="utf-8", errors="ignore")
        srv_hooked = OVERLAY_MARKER_START in srv_txt and "--action-only" in srv_txt and "--think-only" in srv_txt
        ext_role_split = (not srv_hooked) and ("--action-only" in srv_txt and "--think-only" in srv_txt)

    sc_bak = sitecustomize_py.with_name(sitecustomize_py.name + BACKUP_SUFFIX)
    srv_bak = serve_py.with_name(serve_py.name + BACKUP_SUFFIX)
    backups_present = sc_bak.is_file() and srv_bak.is_file()

    installed = (not errors) and sc_hooked and srv_hooked
    if installed:
        details.append("ORA-ORA overlay is cleanly installed on both sitecustomize.py and serve.py.")
    elif ext_role_split:
        details.append("serve.py contains external --action-only/--think-only edits without ORA-ORA overlay markers.")
    elif not errors:
        details.append("Upstream Ora checkout detected without ORA-ORA overlay installed.")

    return OverlayStatus(
        action="check",
        ora_root=str(root),
        installed=installed,
        sitecustomize_hooked=sc_hooked,
        serve_py_hooked=srv_hooked,
        backups_present=backups_present,
        external_role_split_present=ext_role_split,
        details=details,
        errors=errors,
    )


def _apply_serve_patches(src: str) -> tuple[str, list[str]]:
    patched = src
    missing_anchors: list[str] = []
    for name, target, replacement in _SERVE_PATCHES:
        if target not in patched:
            missing_anchors.append(name)
        else:
            patched = patched.replace(target, replacement, 1)
    return patched, missing_anchors


def _compile_check(path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(path), cfile=str(Path(td) / f"{path.name}c"), doraise=True)


def install_overlay(ora_root: str | Path, *, force: bool = False) -> OverlayStatus:
    """Install the ORA-ORA overlay onto upstream `amazon-far/Ora` idempotently and reversibly."""
    root, serve_py, sitecustomize_py, manifest_path = _resolve_ora_paths(ora_root)
    cur = check_overlay(root)
    if cur.errors:
        cur.action = "install"
        return cur

    if cur.installed and not force:
        return OverlayStatus(
            action="install",
            ora_root=str(root),
            installed=True,
            sitecustomize_hooked=True,
            serve_py_hooked=True,
            backups_present=cur.backups_present,
            external_role_split_present=False,
            details=["Overlay already installed (idempotent no-op; pass --force to reinstall from backup)."],
        )

    sc_bak = sitecustomize_py.with_name(sitecustomize_py.name + BACKUP_SUFFIX)
    srv_bak = serve_py.with_name(serve_py.name + BACKUP_SUFFIX)

    # Restore clean upstream source from backup if reinstalling with --force
    if force and sc_bak.is_file() and srv_bak.is_file():
        sc_src = sc_bak.read_text(encoding="utf-8")
        srv_src = srv_bak.read_text(encoding="utf-8")
    else:
        sc_src = sitecustomize_py.read_text(encoding="utf-8")
        srv_src = serve_py.read_text(encoding="utf-8")

    # Apply serve.py anchor patches in memory first (fail-closed before touching disk)
    new_srv, missing = _apply_serve_patches(srv_src)
    if missing:
        return OverlayStatus(
            action="install",
            ora_root=str(root),
            installed=False,
            sitecustomize_hooked=cur.sitecustomize_hooked,
            serve_py_hooked=cur.serve_py_hooked,
            backups_present=cur.backups_present,
            external_role_split_present=cur.external_role_split_present,
            errors=[
                f"Upstream serve.py did not match expected amazon-far/Ora ({UPSTREAM_ORA_PINNED_COMMIT[:8]}) "
                f"anchors: {missing}. Checkout commit {UPSTREAM_ORA_PINNED_COMMIT[:8]} or restore clean upstream files."
            ],
        )

    new_sc = sc_src if OVERLAY_MARKER_START in sc_src else (sc_src.rstrip("\n") + "\n" + _SITECUSTOMIZE_SNIPPET.lstrip("\n"))

    # Create reversible backups once
    if not sc_bak.exists():
        shutil.copy2(sitecustomize_py, sc_bak)
    if not srv_bak.exists():
        shutil.copy2(serve_py, srv_bak)

    orig_sc_bytes = sitecustomize_py.read_bytes()
    orig_srv_bytes = serve_py.read_bytes()
    try:
        sitecustomize_py.write_text(new_sc, encoding="utf-8")
        serve_py.write_text(new_srv, encoding="utf-8")
        _compile_check(sitecustomize_py)
        _compile_check(serve_py)
    except Exception as exc:
        # Fail-closed rollback
        sitecustomize_py.write_bytes(orig_sc_bytes)
        serve_py.write_bytes(orig_srv_bytes)
        return OverlayStatus(
            action="install",
            ora_root=str(root),
            installed=False,
            sitecustomize_hooked=False,
            serve_py_hooked=False,
            backups_present=sc_bak.is_file() and srv_bak.is_file(),
            external_role_split_present=False,
            errors=[f"Overlay failed compile verification and was rolled back: {exc}"],
        )

    manifest = {
        "schema": "ora_ora_overlay_manifest_v1",
        "ora_ora_version": __version__,
        "pinned_upstream_commit": UPSTREAM_ORA_PINNED_COMMIT,
        "files": {
            "serving/sglang/overlay/sitecustomize.py": {
                "backup": sc_bak.name,
                "backup_sha256": _sha256_file(sc_bak),
                "patched_sha256": _sha256_file(sitecustomize_py),
            },
            "serving/sglang/serve.py": {
                "backup": srv_bak.name,
                "backup_sha256": _sha256_file(srv_bak),
                "patched_sha256": _sha256_file(serve_py),
            },
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return OverlayStatus(
        action="install",
        ora_root=str(root),
        installed=True,
        sitecustomize_hooked=True,
        serve_py_hooked=True,
        backups_present=True,
        external_role_split_present=False,
        details=[
            f"Installed ORA-ORA v{__version__} overlay onto {root}",
            f"Backups preserved at {sc_bak.name} and {srv_bak.name}",
            "Compiled sitecustomize.py and serve.py with 0 syntax errors.",
        ],
    )


def uninstall_overlay(ora_root: str | Path) -> OverlayStatus:
    """Restore upstream `amazon-far/Ora` files cleanly from `.bak_pre_ora_ora` backups."""
    root, serve_py, sitecustomize_py, manifest_path = _resolve_ora_paths(ora_root)
    sc_bak = sitecustomize_py.with_name(sitecustomize_py.name + BACKUP_SUFFIX)
    srv_bak = serve_py.with_name(serve_py.name + BACKUP_SUFFIX)

    errors: list[str] = []
    details: list[str] = []

    if not sc_bak.is_file() and not srv_bak.is_file():
        cur = check_overlay(root)
        if not cur.installed:
            return OverlayStatus(
                action="uninstall",
                ora_root=str(root),
                installed=False,
                sitecustomize_hooked=False,
                serve_py_hooked=False,
                backups_present=False,
                external_role_split_present=cur.external_role_split_present,
                details=["No ORA-ORA overlay or backups found (already clean)."],
            )
        errors.append("Overlay markers detected but .bak_pre_ora_ora backups are missing; restore via git checkout.")
        return OverlayStatus(
            action="uninstall",
            ora_root=str(root),
            installed=cur.installed,
            sitecustomize_hooked=cur.sitecustomize_hooked,
            serve_py_hooked=cur.serve_py_hooked,
            backups_present=False,
            external_role_split_present=cur.external_role_split_present,
            errors=errors,
        )

    for dst, bak in ((sitecustomize_py, sc_bak), (serve_py, srv_bak)):
        if bak.is_file():
            shutil.copy2(bak, dst)
            bak.unlink()
            details.append(f"Restored {dst.name} from {bak.name} and removed backup.")

    if manifest_path.exists():
        manifest_path.unlink()

    after = check_overlay(root)
    return OverlayStatus(
        action="uninstall",
        ora_root=str(root),
        installed=after.installed,
        sitecustomize_hooked=after.sitecustomize_hooked,
        serve_py_hooked=after.serve_py_hooked,
        backups_present=after.backups_present,
        external_role_split_present=after.external_role_split_present,
        details=details,
        errors=after.errors,
    )
