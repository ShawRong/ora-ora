# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Preflight inspection for upstream Amazon-FAR/Ora + ORA-ORA GPU overlays."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
import os
from pathlib import Path
from typing import Any

# Tested upstream Amazon-FAR/Ora reference commit for CLI/protocol parity
UPSTREAM_ORA_PINNED_COMMIT = "851ec44c128d8507c576c1036290cf78af5b2fad"
_OVERLAY_MARKER = "# >>> ora-ora overlay >>>"


@dataclass
class ServingRuntimeReport:
    ready: bool
    ora_serve_script: str
    ora_serve_exists: bool
    overlay_sitecustomize_exists: bool
    overlay_installed: bool
    supports_role_split_flags: bool
    gdn_ring_overlay_available: bool
    sm120_dispatch_overlay_available: bool
    missing_items: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _has_optional_module(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def inspect_serving_runtime(
    *,
    ora_serve_script: str | Path,
    require_disagg_overlay: bool = False,
    checkpoints: list[str] | None = None,
) -> ServingRuntimeReport:
    """Inspect whether upstream Ora serving runtime, overlays, and checkpoints exist."""
    serve_path = Path(ora_serve_script)
    serve_exists = serve_path.is_file()
    overlay_path = serve_path.parent / "overlay" / "sitecustomize.py"
    overlay_exists = overlay_path.is_file()

    supports_role_split = False
    serve_has_marker = False
    if serve_exists:
        try:
            src = serve_path.read_text(encoding="utf-8", errors="ignore")
            supports_role_split = ("--action-only" in src) and ("--think-only" in src)
            serve_has_marker = _OVERLAY_MARKER in src
        except OSError:
            supports_role_split = False

    sc_has_marker = False
    if overlay_exists:
        try:
            sc_src = overlay_path.read_text(encoding="utf-8", errors="ignore")
            sc_has_marker = (_OVERLAY_MARKER in sc_src) and ("ora_ora.serving.overlay_hooks" in sc_src)
        except OSError:
            sc_has_marker = False

    overlay_installed = serve_has_marker and sc_has_marker
    gdn_ring_ok = _has_optional_module("ora_ora.serving.gdn_transport_ring")
    sm120_disp_ok = _has_optional_module("ora_ora.serving.sm120_static_dispatch")

    missing: list[str] = []
    warnings: list[str] = []

    if not serve_exists:
        missing.append(
            f"Upstream Ora serve entrypoint missing: {serve_path} "
            f"(clone https://github.com/amazon-far/Ora @ {UPSTREAM_ORA_PINNED_COMMIT[:8]} "
            "or pass --ora-serve-script /path/to/Ora/serving/sglang/serve.py)"
        )
    if not overlay_exists:
        missing.append(f"SGLang overlay missing: {overlay_path}")
    if require_disagg_overlay and serve_exists and not supports_role_split:
        missing.append(
            f"{serve_path} does not expose --action-only / --think-only role-split flags "
            "(run `ora-ora install-overlay --ora-root /path/to/Ora`)"
        )
    if require_disagg_overlay and serve_exists and supports_role_split and not overlay_installed:
        warnings.append(
            "Role-split flags detected without ORA-ORA overlay markers; "
            "run `ora-ora install-overlay --ora-root /path/to/Ora --check` to verify hook wiring."
        )

    for ckpt in checkpoints or []:
        if ckpt and not Path(ckpt).exists():
            missing.append(f"Checkpoint path not found: {ckpt}")

    if not gdn_ring_ok:
        warnings.append("CUDA host-pinned GDN ring overlay (`ora_ora.serving.gdn_transport_ring`) not installed yet.")
    if not sm120_disp_ok:
        warnings.append("SM120 static kernel dispatch overlay (`ora_ora.serving.sm120_static_dispatch`) not installed yet.")
    if os.name != "posix":
        warnings.append("Live GPU serving targets Linux x86_64 with CUDA 13.0+.")

    return ServingRuntimeReport(
        ready=len(missing) == 0,
        ora_serve_script=str(serve_path),
        ora_serve_exists=serve_exists,
        overlay_sitecustomize_exists=overlay_exists,
        overlay_installed=overlay_installed,
        supports_role_split_flags=supports_role_split,
        gdn_ring_overlay_available=gdn_ring_ok,
        sm120_dispatch_overlay_available=sm120_disp_ok,
        missing_items=missing,
        warnings=warnings,
    )
