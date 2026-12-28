#!/usr/bin/env python3
"""Command-line entry points for Ora serving and deployment checks."""

from __future__ import annotations

import argparse
from dataclasses import replace
from ipaddress import IPv4Address, IPv6Address
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlparse

from ora_ora import __version__
from ora_ora.config import (
    ACTOR_RUNNERS, PREVIEW_KERNELS, RUNTIME_PROFILES, DeploymentConfig, SharedWorkerDeployment, load_deployment_config,
)
from ora_ora.connectors import CANONICAL_ORA_GDN_SPEC, VALID_TRANSPORTS, select_transport
from ora_ora.coordinator import VALID_PRECISIONS
from ora_ora.serving import (
    DEFAULT_DISPATCH_JSON,
    check_overlay,
    inspect_serving_runtime,
    install_overlay,
    uninstall_overlay,
)


def _resolve_ora_root(args: argparse.Namespace) -> Path | None:
    ora_root = getattr(args, "ora_root", None) or os.environ.get("ORA_REPO_DIR")
    return Path(ora_root).expanduser().resolve() if ora_root else None


def _resolve_serve_script(args: argparse.Namespace) -> str:
    if getattr(args, "ora_serve_script", None):
        return str(args.ora_serve_script)
    ora_root = _resolve_ora_root(args)
    if ora_root is not None:
        return str(ora_root / "serving" / "sglang" / "serve.py")
    return "serving/sglang/serve.py"


def wait_port(
    host: str,
    port: int,
    *,
    timeout_s: float = 300.0,
    poll_interval_s: float = 0.5,
    proc: subprocess.Popen[Any] | None = None,
) -> bool:
    """Wait until `(host, port)` accepts a TCP connection, or fail fast if `proc` exits."""
    wildcard_hosts = ("", str(IPv4Address(0)), str(IPv6Address(0)))
    probe_host = "127.0.0.1" if host in wildcard_hosts else host
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with socket.create_connection((probe_host, int(port)), timeout=1.0):
                return True
        except OSError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(poll_interval_s)


def _terminate_process_group(proc: subprocess.Popen[Any], grace_s: float = 5.0) -> None:
    # start_new_session=True makes the PID the PGID even after the leader exits.
    if hasattr(os, "killpg"):
        pgid = proc.pid
        try:
            os.killpg(pgid, signal.SIGTERM)
            deadline = time.monotonic() + grace_s
            while time.monotonic() < deadline:
                proc.poll()  # Reap the leader before probing for surviving workers.
                os.killpg(pgid, 0)
                time.sleep(0.1)
            os.killpg(pgid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass

    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            proc.kill()


def _merge_role_env(role_env: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    # Discard inherited drafter settings before applying the resolved role environment.
    env.pop("ORA_MTP_DRAFTER_CKPT", None)
    env.pop("DFLASH_SHORT_BLOCK", None)
    env.pop("DFLASH_ACTION_SKIP", None)
    env.pop("MIXED_DRAFT_CALIBRATION", None)
    # The launch plan resolves the shell opt-in for the Thinker only.
    env.pop("ORA_THINKER_SM120_KERNELS", None)
    # Only the resolved DirectActor pair may inherit the peer endpoint and role.
    for key in ("ORA_VISION_PEER_SOCKET", "ORA_VISION_PEER_DEADLINE_MS", "ORA_VISION_PEER_SERVER",
                "ORA_VISION_PEER_LAYOUT", "ORA_TARGET_ROOTED_VERIFY", "ORA_HOST_TIMING_BREAKDOWN",
                "ORA_PREFIX_INVARIANT_GRAPH", "ORA_ACTION_TOP_K"):
        env.pop(key, None)
    for flag in PREVIEW_KERNELS:
        env.pop("ORA_" + flag.upper(), None)
    existing_pp = env.get("PYTHONPATH", "")
    new_pp = role_env.get("PYTHONPATH", "")
    for k, v in role_env.items():
        if k == "PYTHONPATH":
            continue
        env[k] = v
    if new_pp:
        parts = [p for p in new_pp.split(os.pathsep) if p]
        if existing_pp:
            parts.extend(p for p in existing_pp.split(os.pathsep) if p and p not in parts)
        env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _cmd_install_overlay(args: argparse.Namespace) -> int:
    ora_root = _resolve_ora_root(args)
    if ora_root is None:
        print("[ora-ora] --ora-root /path/to/Ora (or $ORA_REPO_DIR) is required.", file=sys.stderr)
        return 2
    if args.check:
        status = check_overlay(ora_root)
        print(json.dumps(status.to_dict(), indent=2))
        return 0 if status.installed else 1
    if args.uninstall:
        status = uninstall_overlay(ora_root)
        print(json.dumps(status.to_dict(), indent=2))
        return 0 if (not status.installed and not status.errors) else 1
    status = install_overlay(ora_root, force=bool(args.force))
    print(json.dumps(status.to_dict(), indent=2))
    return 0 if (status.installed and not status.errors) else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        cfg = load_deployment_config(args.config) if args.config else DeploymentConfig()
        if isinstance(cfg, SharedWorkerDeployment):
            if not args.dry_run:
                raise ValueError("Use --dry-run for the plan or run SingleGpuDualRole in your Python control loop")
            precisions = (args.precision, args.actor_precision, args.thinker_precision)
            if (args.actor_runner or args.actor_checkpoint or args.thinker_checkpoint
                    or args.mtp_drafter is not None or args.no_temporal_repeat or args.action_top_k is not None
                    or args.transport or args.w_wait_ms is not None or args.wait_ready
                    or any(p not in (None, "nvfp4") for p in precisions)):
                raise ValueError("Shared NVFP4 worker accepts --model-dir and no separate server overrides")
            if args.model_dir:
                cfg.shared_worker = replace(cfg.shared_worker, checkpoint=str(Path(args.model_dir) / "policy-nvfp4"))
            plan = cfg.build_launch_plan(ora_serve_script=_resolve_serve_script(args), runtime_profile=args.profile,
                                         fast_w8a8_prefill=args.fast_w8a8_prefill)
            print(f"[ora-ora] {plan['profile_notice']} {plan['deployment_notice']}", file=sys.stderr)
            print(json.dumps(plan, indent=2))
            return 0
    except ValueError as exc:
        print(f"[ora-ora] {exc}", file=sys.stderr)
        return 2

    if args.actor_precision or args.thinker_precision or args.precision or args.model_dir:
        ap = args.actor_precision or args.precision
        tp = args.thinker_precision or args.precision
        cfg.apply_overrides(
            actor_precision=ap,
            thinker_precision=tp,
            model_dir=args.model_dir,
        )
    if args.actor_runner:
        cfg.actor.runner_mode = args.actor_runner
    if args.actor_checkpoint:
        cfg.actor.checkpoint = args.actor_checkpoint
    if args.thinker_checkpoint:
        cfg.thinker.checkpoint = args.thinker_checkpoint
    if args.no_temporal_repeat:
        cfg.actor.mtp_drafter.enabled = False
    elif args.mtp_drafter is not None:
        cfg.actor.mtp_drafter.enabled = True
        cfg.actor.mtp_drafter.checkpoint = args.mtp_drafter
    if args.transport:
        cfg.gdn_bridge.transport = args.transport
    if args.w_wait_ms is not None:
        cfg.w_wait_ms = float(args.w_wait_ms)
    # A YAML setting alone must never switch ordinary serving to W8A8.
    if args.profile == "ordinary":
        cfg.actor.mixed_prefill_w8a8 = False

    serve_script = _resolve_serve_script(args)
    try:
        plan = cfg.build_launch_plan(ora_serve_script=serve_script, runtime_profile=args.profile,
                                     fast_w8a8_prefill=args.fast_w8a8_prefill, action_top_k=args.action_top_k)
    except ValueError as exc:
        print(f"[ora-ora] {exc}", file=sys.stderr)
        return 2
    for notice in (plan["profile_notice"], plan["deployment_notice"]):
        if notice:
            print(f"[ora-ora] {notice}", file=sys.stderr)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    runtime = inspect_serving_runtime(
        ora_serve_script=serve_script,
        require_disagg_overlay=bool(plan["requires_ora_ora_overlay"]),
        checkpoints=cfg.configured_checkpoints(),
    )
    if not runtime.ready:
        print("[ora-ora] Preflight check failed (missing upstream Ora runtime, overlay, or checkpoints):", file=sys.stderr)
        for item in runtime.missing_items:
            print(f"  - {item}", file=sys.stderr)
        print("Run `ora-ora install-overlay --ora-root /path/to/Ora` or pass --dry-run to inspect the launch plan.", file=sys.stderr)
        return 2

    procs: list[subprocess.Popen[Any]] = []
    shutting_down = False

    def _shutdown(signum: int, _frame: Any) -> None:
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True
        for p in reversed(procs):
            _terminate_process_group(p)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    serialized = bool(plan["gpu_topology"]["serialized_startup_required"]) or bool(getattr(args, "wait_ready", False))
    ready_timeout = float(getattr(args, "ready_timeout", 300.0))

    try:
        for role_key in ("actor", "thinker"):
            role = plan.get(role_key)
            if not role:
                continue
            env = _merge_role_env(role["env"])
            print(f"[ora-ora] Starting {role_key} ({role['precision']}) on GPU {role['gpu_id']} -> {role['ws_url']}")
            proc = subprocess.Popen(role["cmd"], env=env, start_new_session=True)
            procs.append(proc)

            if role_key == "actor" and plan.get("thinker") is not None and serialized:
                parsed = urlparse(role["ws_url"])
                host = parsed.hostname or "127.0.0.1"
                port = parsed.port or 18060
                print(f"[ora-ora] Waiting for actor readiness on {host}:{port} (timeout {ready_timeout:.0f}s)...")
                if not wait_port(host, port, timeout_s=ready_timeout, proc=proc):
                    print(f"[ora-ora] Actor failed to become ready on {host}:{port} (exit={proc.poll()}).", file=sys.stderr)
                    return proc.poll() if proc.poll() not in (None, 0) else 1
                print(f"[ora-ora] Actor is ready on {host}:{port}; starting thinker.")

        return max((p.wait() for p in procs), default=0)
    finally:
        for p in reversed(procs):
            _terminate_process_group(p)


def _cmd_doctor(args: argparse.Namespace) -> int:
    transport: str | None = os.environ.get("ORA_GDN_TRANSPORT", "auto")
    model_dir = Path(os.environ.get("ORA_MODEL_DIR", "./models"))
    opt_deps = {}
    for mod in ("huggingface_hub", "yaml", "msgpack", "numpy", "websockets", "torch"):
        try:
            __import__(mod)
            opt_deps[mod] = True
        except ImportError:
            opt_deps[mod] = False

    runtime_report: dict[str, Any] | None = None
    gpu_topology: dict[str, Any] | None = None
    deployment_notice: str | None = None
    ready = True
    if args.config is not None:
        try:
            cfg = load_deployment_config(args.config)
            plan = cfg.build_launch_plan(ora_serve_script=_resolve_serve_script(args), runtime_profile=args.profile)
        except ValueError as exc:
            print(json.dumps({"ready": False, "error": str(exc)}))
            return 1
        bridge = plan["gdn_bridge"]
        transport = bridge["transport"] if bridge["enabled"] and bridge["transport"] != "d2d" else None
        gpu_topology = dict(plan["gpu_topology"])
        deployment_notice = plan.get("deployment_notice")
        rt = inspect_serving_runtime(
            ora_serve_script=_resolve_serve_script(args),
            require_disagg_overlay=bool(plan["requires_ora_ora_overlay"]),
            checkpoints=cfg.configured_checkpoints(),
        )
        runtime_report = rt.to_dict()
        ready = rt.ready

    try:
        selection = select_transport(transport) if transport is not None else None
    except ValueError as exc:
        print(json.dumps({"ready": False, "error": str(exc)}))
        return 1
    dispatch = json.loads(DEFAULT_DISPATCH_JSON.read_text(encoding="utf-8"))
    gpu = dispatch["target_gpu"]
    report = {
        "ora_ora_version": __version__,
        "runtime_profile": args.profile,
        "python": platform.python_version(),
        "python_ge_3_12": sys.version_info >= (3, 12),
        "platform": platform.platform(),
        "target_hardware": f"{gpu['name']} ({gpu['sm_arch']})",
        "deployment_notice": deployment_notice,
        "gpu_topology": gpu_topology,
        "gdn_state_spec": CANONICAL_ORA_GDN_SPEC.to_dict(),
        "gdn_transport_selection": vars(selection) if selection else None,
        "sm120_hot_kernels": sorted({r["kernel_id"] for r in dispatch["rules"] + dispatch["fp8_rules"]}),
        "ora_model_dir": str(model_dir),
        "ora_model_dir_exists": model_dir.exists(),
        "optional_dependencies": opt_deps,
        "serving_runtime": runtime_report,
        "ready": ready and (sys.version_info >= (3, 12)),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ora-ora",
        description="ORA-ORA: Disaggregated Thinker-Actor serving and GDN state transfer for Ora VLA checkpoints (RTX 5090 sm_120a).",
    )
    parser.add_argument("--version", action="version", version=f"ora-ora {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # install-overlay
    p_ov = sub.add_parser("install-overlay", help="Install, verify, or uninstall the reversible ORA-ORA serving overlay on upstream Ora")
    p_ov.add_argument("--ora-root", default=None, help="Path to upstream amazon-far/Ora checkout (or $ORA_REPO_DIR)")
    p_ov_mode = p_ov.add_mutually_exclusive_group()
    p_ov_mode.add_argument("--check", action="store_true", help="Check whether the overlay is installed (exits 0 if installed, 1 otherwise)")
    p_ov_mode.add_argument("--uninstall", action="store_true", help="Restore upstream Ora files from .bak_pre_ora_ora backups")
    p_ov.add_argument("--force", action="store_true", help="Reinstall overlay cleanly from .bak_pre_ora_ora backups")
    p_ov.set_defaults(func=_cmd_install_overlay)

    # serve
    p_serve = sub.add_parser("serve", help="Inspect (--dry-run) or launch Actor/Thinker serving processes")
    p_serve.add_argument(
        "--profile", choices=RUNTIME_PROFILES, default="ordinary",
        help="ordinary (default) uses lossless W8A16 with SGLang. oh-my-gah enables 9-kernel DirectActor/SM120 "
             "serving (defaulting to strict lossless W8A16; pass --fast-w8a8-prefill to opt into W8A8).",
    )
    p_serve.add_argument("--config", type=Path, default=None, help="Path to YAML deployment config")
    p_serve.add_argument("--precision", choices=VALID_PRECISIONS, default=None, help="Shared Actor+Thinker precision override")
    p_serve.add_argument("--actor-runner", choices=ACTOR_RUNNERS,
                         help="Override the Actor runner. direct_actor requires oh-my-gah, NVFP4 and one action-only client.")
    p_serve.add_argument("--actor-precision", choices=VALID_PRECISIONS, default=None, help="Independent Fast-Actor precision (e.g. nvfp4)")
    p_serve.add_argument("--thinker-precision", choices=VALID_PRECISIONS, default=None, help="Independent Slow-Thinker precision (e.g. fp8)")
    p_serve.add_argument("--actor-checkpoint", default=None, help="Override Fast-Actor checkpoint path")
    p_serve.add_argument("--thinker-checkpoint", default=None, help="Override Slow-Thinker checkpoint path")
    p_serve.add_argument("--model-dir", default=None, help="Base directory for Ora checkpoints (default: $ORA_MODEL_DIR or ./models)")
    drafter = p_serve.add_mutually_exclusive_group()
    drafter.add_argument("--mtp-drafter", help="Actor drafter override. temporal_repeat is the zero-weight default. "
                         "Learned checkpoints require --profile oh-my-gah.")
    drafter.add_argument("--no-temporal-repeat", action="store_true",
                         help="Disable the Actor drafter for this launch. Thinker DFlash2 stays enabled.")
    p_serve.add_argument("--transport", choices=VALID_TRANSPORTS, default=None, help="GDN StateConnector transport")
    p_serve.add_argument("--w-wait-ms", type=float, default=None, help="Mid-episode bounded wait ms (0 = pure async)")
    p_serve.add_argument("--action-top-k", type=int, help="DirectActor sampling limit (0 disables)")
    p_serve.add_argument("--fast-w8a8-prefill", action=argparse.BooleanOptionalAction,
                         help="Opt into W8A8 NVFP4 prefill. Both ordinary and oh-my-gah default to strict lossless "
                              "W8A16 prefill; pass --fast-w8a8-prefill (or mixed_prefill_w8a8: true in oh-my-gah YAML) for W8A8.")
    p_serve.add_argument("--wait-ready", action="store_true", help="Wait for Actor port readiness before launching Thinker (always on in 1-GPU co-located mode)")
    p_serve.add_argument("--ready-timeout", type=float, default=300.0, help="Seconds to wait for Actor TCP readiness in serialized startup")
    p_serve.add_argument("--ora-root", default=None, help="Path to upstream amazon-far/Ora checkout (or $ORA_REPO_DIR)")
    p_serve.add_argument("--ora-serve-script", default=None, help="Explicit path to Ora serving/sglang/serve.py")
    p_serve.add_argument("--dry-run", action="store_true",
                         help="Print the resolved JSON launch plan without starting servers. Required for shared workers.")
    p_serve.set_defaults(func=_cmd_serve)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check ORA-ORA environment and optional deployment readiness")
    p_doc.add_argument("--profile", choices=RUNTIME_PROFILES, default="ordinary", help="Serving profile to check")
    p_doc.add_argument("--config", type=Path, default=None, help="Verify upstream Ora runtime, overlay, and checkpoints for this config")
    p_doc.add_argument("--ora-root", default=None, help="Path to upstream amazon-far/Ora checkout (or $ORA_REPO_DIR)")
    p_doc.add_argument("--ora-serve-script", default=None, help="Explicit path to Ora serving/sglang/serve.py")
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
