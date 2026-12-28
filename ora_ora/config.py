"""Load deployment settings and build per-role launch plans."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

from ora_ora.connectors import VALID_TRANSPORTS
from ora_ora.coordinator.multi_actor_hub import RobotPolicy
from ora_ora.coordinator.phase_gate import PhaseGateConfig
from ora_ora.serving.mtp_action_drafter import TEMPORAL_REPEAT_SENTINEL, is_temporal_repeat
from ora_ora.serving.single_gpu_dual_role import DualRoleConfig
from ora_ora.serving.vision_peer import DEFAULT_VISION_PEER_DEADLINE_MS, validate_peer_deadline
from ora_ora.coordinator.bounded_wait import (
    CoordinatorConfig,
    VALID_BRIDGES,
    VALID_PRECISIONS,
    validate_asymmetric_precision_pair,
)

try:
    import yaml  # type: ignore[import-not-found]
except ImportError:
    yaml = None  # type: ignore[assignment]

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")

ACTOR_RUNNERS = ("sglang", "direct_actor")
PREVIEW_KERNELS = ("vit_fp8", "fused_norm_nvfp4", "fp8_dual_pass")
_PREVIEW_DEFAULTS: dict[str, bool] = {
    "vit_fp8": False,
    "fused_norm_nvfp4": True,
    "fp8_dual_pass": True,
}
RUNTIME_PROFILES = ("ordinary", "oh-my-gah")

PRECISION_DEFAULTS: dict[str, dict[str, str]] = {
    "nvfp4": {
        "policy_subdir": "policy-nvfp4",
        "dflash2_subdir": "dflash2-nvfp4",
        "quantization": "modelopt_fp4",
        "fp4_gemm_backend": "flashinfer_cutlass",
        "external_model_package": "ora_sglang_mixed",
    },
    "fp8": {
        "policy_subdir": "policy-fp8",
        "dflash2_subdir": "dflash2-fp8",
        "quantization": "fp8",
        "fp4_gemm_backend": "none",
        "external_model_package": "none",
    },
    "bf16": {
        "policy_subdir": "policy-bf16",
        "dflash2_subdir": "dflash2-bf16",
        "quantization": "none",
        "fp4_gemm_backend": "none",
        "external_model_package": "none",
    },
}

_METADATA_KEYS = {"name", "profile", "target_arch"}
_ALLOWED_TOP_KEYS = _METADATA_KEYS | {"actor", "thinker", "gdn_bridge", "coordinator", "fleet"}
_ALLOWED_ACTOR_KEYS = {
    "runner_mode",
    *PREVIEW_KERNELS,
    "gpu_id",
    "host",
    "port",
    "max_clients",
    "mem_fraction_static",
    "precision",
    "checkpoint",
    "dflash2_checkpoint",
    "quantization",
    "fp4_gemm_backend",
    "external_model_package",
    "action_only",
    "evict_action_kv",
    "max_context_tokens",
    "chunked_prefill_size",
    "vision_attention",
    "vision_graph",
    "gdn_prefill_graph",
    "opt_kernels",
    "fsq_decode_gpu",
    "fast_host_pipe",
    "mixed_prefill_w8a8",
    "vision_peer_socket",
    "vision_peer_deadline_ms",
    "target_rooted_verify",
    "prefix_invariant_graph",
    "action_top_k",
    "mtp_drafter",
}
_ALLOWED_THINKER_KEYS = {
    *PREVIEW_KERNELS,
    "enabled",
    "gpu_id",
    "host",
    "port",
    "max_clients",
    "mem_fraction_static",
    "precision",
    "checkpoint",
    "dflash2_checkpoint",
    "quantization",
    "fp4_gemm_backend",
    "external_model_package",
    "think_only",
    "max_context_tokens",
    "chunked_prefill_size",
    "vision_attention",
    "vision_graph",
    "opt_kernels",
    "dual_row_fp4",
    "sm120_kernels",
}
_ALLOWED_MTP_KEYS = {"enabled", "checkpoint", "short_block_size"}
_ALLOWED_GDN_KEYS = {"transport", "ring_slots", "gdn_mode", "export_mode", "verify_checksum"}
_ALLOWED_COORD_KEYS = {
    "sync_opening_think", "w_wait_ms", "bridge_policy", "phase_gate",
    "max_idle_chunks", "guard_fire_replan_thresh",
}
_ALLOWED_PHASE_GATE_KEYS = {
    "enabled",
    "max_stale_chunks",
    "joint_delta_thresh",
    "motion_defer_thresh",
    "max_phase_defers",
}


def _reject_unknown_keys(section: str, data: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown configuration key(s) in {section}: {unknown}")


def expand_env_vars(value: Any, env: dict[str, str] | None = None) -> Any:
    """Recursively expand `${VAR:-default}` placeholders in strings/dicts/lists."""
    environ = os.environ if env is None else env
    if isinstance(value, str):
        def _repl(match: re.Match[str]) -> str:
            var, default = match.group(1), match.group(2)
            val = environ.get(var)
            if val is not None and val != "":
                return val
            return default if default is not None else ""

        return _ENV_PATTERN.sub(_repl, value)
    if isinstance(value, dict):
        return {k: expand_env_vars(v, environ) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env_vars(v, environ) for v in value]
    return value


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if s == "" or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def parse_yaml_minimal(text: str) -> dict[str, Any]:
    """Pure-stdlib nested-mapping YAML parser used when PyYAML is not installed."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.strip()
        if ":" not in stripped:
            raise ValueError(f"Unsupported YAML line in minimal parser: {raw_line!r}")
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if rest == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(rest)
    return root


def load_raw_yaml(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    if yaml is not None:
        loaded = yaml.safe_load(text)
        if not isinstance(loaded, dict):
            raise ValueError(f"Config {path} must deserialize to a mapping")
        return loaded
    return parse_yaml_minimal(text)


@dataclass
class MtpDrafterConfig:
    enabled: bool = True
    checkpoint: str = TEMPORAL_REPEAT_SENTINEL
    short_block_size: int = 6


@dataclass
class ActorRoleConfig:
    gpu_id: int = 0
    host: str = "127.0.0.1"
    port: int = 18060
    max_clients: int | None = None
    mem_fraction_static: float | None = None
    precision: str = "nvfp4"
    checkpoint: str = "./models/policy-nvfp4"
    dflash2_checkpoint: str = ""
    quantization: str = "modelopt_fp4"
    fp4_gemm_backend: str = "flashinfer_cutlass"
    external_model_package: str = "ora_sglang_mixed"
    action_only: bool = True
    evict_action_kv: bool = True
    max_context_tokens: int | None = None
    chunked_prefill_size: int | None = None
    vision_attention: str = "fa4"
    vision_graph: bool = True
    gdn_prefill_graph: bool = False
    opt_kernels: bool = True
    fsq_decode_gpu: bool = False
    fast_host_pipe: bool = True
    mixed_prefill_w8a8: bool = False
    mtp_drafter: MtpDrafterConfig = field(default_factory=MtpDrafterConfig)
    runner_mode: str = "sglang"
    vit_fp8: bool = False
    fused_norm_nvfp4: bool = True
    fp8_dual_pass: bool = True
    vision_peer_socket: str | None = None
    vision_peer_deadline_ms: float = DEFAULT_VISION_PEER_DEADLINE_MS
    target_rooted_verify: bool = False
    prefix_invariant_graph: bool = False
    action_top_k: int = 0

    @property
    def temporal_repeat(self) -> bool:
        return self.mtp_drafter.enabled and is_temporal_repeat(self.mtp_drafter.checkpoint)

    @property
    def actor_dflash2(self) -> str:
        # Resolve after CLI overrides so changing runner, policy or drafter never leaves a stale path.
        if self.runner_mode == "direct_actor":
            return ""
        if self.temporal_repeat and not self.dflash2_checkpoint:
            return str(Path(self.checkpoint).parent / PRECISION_DEFAULTS[self.precision]["dflash2_subdir"])
        return self.dflash2_checkpoint


@dataclass
class ThinkerRoleConfig:
    enabled: bool = True
    gpu_id: int = 1
    host: str = "127.0.0.1"
    port: int = 18061
    max_clients: int | None = None
    mem_fraction_static: float | None = None
    precision: str = "nvfp4"
    checkpoint: str = "./models/policy-nvfp4"
    dflash2_checkpoint: str = "./models/dflash2-nvfp4"
    quantization: str = "modelopt_fp4"
    fp4_gemm_backend: str = "flashinfer_cutlass"
    external_model_package: str = "ora_sglang_mixed"
    think_only: bool = True
    max_context_tokens: int = 24576
    chunked_prefill_size: int | None = None
    vision_attention: str = "fa4"
    vision_graph: bool = True
    opt_kernels: bool = True
    vit_fp8: bool = False
    fused_norm_nvfp4: bool = True
    fp8_dual_pass: bool = True
    max_text_tokens: int | None = None
    dual_row_fp4: bool = False
    sm120_kernels: bool = False


ThinkerConfig = ThinkerRoleConfig


@dataclass
class GdnBridgeConfig:
    transport: str = "pinned_shm"
    ring_slots: int = 4
    gdn_mode: str = "correct"
    export_mode: str = "on_demand"
    verify_checksum: bool = True
    shm_root: str | None = None


def _serving_pythonpath(serve_script: str, preview: bool) -> str:
    serving = Path(serve_script).parent
    paths = [serving / "overlay", Path(__file__).resolve().parent.parent]
    if preview:
        paths.extend((serving, serving.parent.parent))
    return os.pathsep.join(map(str, paths))


def _profile_notice(preview: bool, w8a8: bool) -> str | None:
    if preview:
        if w8a8:
            return "oh-my-gah preview with opt-in W8A8 prefill. Outputs may differ from lossless W8A16."
        return "oh-my-gah preview uses strict lossless W8A16 prefill (9 SM120 kernels)."
    if w8a8:
        return "ordinary with W8A8 prefill override. Outputs may differ from lossless W8A16."
    return None


@dataclass
class SharedWorkerDeployment:
    name: str
    shared_worker: DualRoleConfig
    profile: str = "P2_single_gpu_shared"
    target_arch: str = "sm_120a"

    def configured_checkpoints(self) -> list[str]:
        return [str(self.shared_worker.checkpoint)]

    def validate(self) -> None:
        checkpoint = self.shared_worker.checkpoint
        if not isinstance(checkpoint, str) or not checkpoint.strip():
            raise ValueError("shared_worker.checkpoint must be a nonempty path")
        if self.profile != "P2_single_gpu_shared" or self.target_arch != "sm_120a":
            raise ValueError("shared_worker requires P2_single_gpu_shared on sm_120a")

    def build_launch_plan(
        self, *, runtime_profile: str = "ordinary", fast_w8a8_prefill: bool | None = None,
        ora_serve_script: str = "serving/sglang/serve.py",
    ) -> dict[str, Any]:
        from dataclasses import replace as _dc_replace

        self.validate()
        worker = (
            _dc_replace(self.shared_worker, fast_w8a8_prefill=bool(fast_w8a8_prefill))
            if fast_w8a8_prefill is not None
            else self.shared_worker
        )
        actor = worker.actor_config()
        if runtime_profile != actor.profile:
            raise ValueError("SingleGpuDualRole requires --profile oh-my-gah")
        return {
            "name": self.name, "profile": self.profile, "target_arch": self.target_arch,
            "runtime_profile": runtime_profile, "deployment_mode": "single_gpu_shared_1plus1",
            "profile_notice": _profile_notice(preview=True, w8a8=actor.w8a8),
            "deployment_notice": "Use SingleGpuDualRole with DualRoleConfig in your Python control loop.",
            "gpu_topology": {"required_gpus": 1, "colocated_single_gpu": True,
                             "serialized_startup_required": False, "min_vram_gb_per_gpu": 32,
                             "actor_gpu_id": 0, "thinker_gpu_id": 0},
            "requires_ora_ora_overlay": True,
            "runtime": "ora_ora.serving.single_gpu_dual_role.SingleGpuDualRole",
            "shared_worker": asdict(worker),
            "env": {**actor.environment(), "PYTHONPATH": _serving_pythonpath(ora_serve_script, True)},
            "gdn_bridge": {"enabled": True, "transport": "d2d"},
        }


@dataclass
class DeploymentConfig:
    name: str = "pair_2gpu_nvfp4"
    profile: str = "P2_pair_2gpu"
    target_arch: str = "sm_120a"
    actor: ActorRoleConfig = field(default_factory=ActorRoleConfig)
    thinker: ThinkerRoleConfig = field(default_factory=ThinkerRoleConfig)
    gdn_bridge: GdnBridgeConfig = field(default_factory=GdnBridgeConfig)
    sync_opening_think: bool = True
    w_wait_ms: float = 0.0
    bridge_policy: str = "hybrid_open_fresh"
    phase_gate: dict[str, Any] = field(
        default_factory=lambda: {
            "enabled": True,
            "max_stale_chunks": 8,
            "joint_delta_thresh": 0.85,
            "motion_defer_thresh": 0.35,
            "max_phase_defers": 3,
        }
    )

    fleet: dict[str, Any] | None = None
    max_idle_chunks: int = 0
    guard_fire_replan_thresh: int = 0

    def coordinator_config(self) -> CoordinatorConfig:
        return CoordinatorConfig(
            w_wait_ms=self.w_wait_ms, sync_opening_think=self.sync_opening_think,
            bridge_policy=self.bridge_policy, gdn_mode=self.gdn_bridge.gdn_mode,
            actor_precision=self.actor.precision, thinker_precision=self.thinker.precision,
            phase_gate=PhaseGateConfig(**self.phase_gate), max_idle_chunks=self.max_idle_chunks,
            guard_fire_replan_thresh=self.guard_fire_replan_thresh,
        )

    @property
    def is_colocated_single_gpu(self) -> bool:
        return bool(self.thinker.enabled and self.actor.gpu_id == self.thinker.gpu_id)

    @property
    def required_gpu_count(self) -> int:
        if not self.thinker.enabled or self.is_colocated_single_gpu:
            return 1
        return 2

    @property
    def min_vram_gb_per_gpu(self) -> int:
        return 32

    def deployment_notice(self) -> str | None:
        if self.is_colocated_single_gpu:
            return (
                f"Experimental two-process 1+1 on GPU {self.actor.gpu_id}. "
                "This configuration ran out of memory on a 32 GB RTX 5090. "
                "Use the shared-weight worker on that card."
            )
        return None

    def validate(self) -> dict[str, Any]:
        if self.fleet is not None:
            self._validate_fleet()
        if self.actor.runner_mode not in ACTOR_RUNNERS:
            raise ValueError(f"Invalid actor.runner_mode={self.actor.runner_mode!r}")
        validate_peer_deadline(self.actor.vision_peer_deadline_ms)
        for name in ("target_rooted_verify", "prefix_invariant_graph"):
            if not isinstance(getattr(self.actor, name), bool):
                raise ValueError(f"actor.{name} must be a boolean")
        if type(self.actor.action_top_k) is not int or self.actor.action_top_k < 0:
            raise ValueError("actor.action_top_k must be a non-negative integer")
        if self.actor.precision not in VALID_PRECISIONS:
            raise ValueError(f"Invalid actor.precision={self.actor.precision!r}")
        if self.thinker.precision not in VALID_PRECISIONS:
            raise ValueError(f"Invalid thinker.precision={self.thinker.precision!r}")
        for name in ("dual_row_fp4", "sm120_kernels"):
            if not isinstance(getattr(self.thinker, name), bool):
                raise ValueError(f"thinker.{name} must be a boolean")
        if self.gdn_bridge.transport not in VALID_TRANSPORTS:
            raise ValueError(f"Invalid gdn_bridge.transport={self.gdn_bridge.transport!r}")
        if self.gdn_bridge.gdn_mode not in ("correct", "off"):
            raise ValueError(f"Invalid gdn_bridge.gdn_mode={self.gdn_bridge.gdn_mode!r}")
        if self.bridge_policy not in VALID_BRIDGES:
            raise ValueError(f"Invalid coordinator.bridge_policy={self.bridge_policy!r}")
        self.coordinator_config()
        if self.actor.mtp_drafter.short_block_size < 1:
            raise ValueError("actor.mtp_drafter.short_block_size must be >= 1")
        if self.actor.mtp_drafter.enabled and not self.actor.mtp_drafter.checkpoint.strip():
            raise ValueError("actor.mtp_drafter.enabled=true requires temporal_repeat or a learned checkpoint path")
        for role_name, frac in (
            ("actor.mem_fraction_static", self.actor.mem_fraction_static),
            ("thinker.mem_fraction_static", self.thinker.mem_fraction_static),
        ):
            if frac is not None and not (0.05 <= float(frac) <= 0.95):
                raise ValueError(f"{role_name} must be in [0.05, 0.95], got {frac}")
        if self.thinker.enabled and self.actor.host == self.thinker.host and self.actor.port == self.thinker.port:
            raise ValueError(
                f"actor.port and thinker.port collide on {self.actor.host}:{self.actor.port}"
            )
        if self.is_colocated_single_gpu:
            a_frac = self.actor.mem_fraction_static
            t_frac = self.thinker.mem_fraction_static
            if a_frac is not None and t_frac is not None and (a_frac + t_frac) > 0.95:
                raise ValueError(
                    f"Co-located single-GPU combined mem_fraction_static ({a_frac} + {t_frac} = {a_frac + t_frac:.2f}) "
                    "exceeds safe 0.95 budget on 32 GB GPU"
                )
        return validate_asymmetric_precision_pair(self.actor.precision, self.thinker.precision)

    def _validate_fleet(self) -> None:
        fleet = self.fleet
        if not isinstance(fleet, dict) or self.profile != "fleet_1plusN":
            raise ValueError("fleet requires a mapping and the fleet_1plusN profile")
        _reject_unknown_keys("fleet", fleet, {"robots", "dispatch", "max_pending_per_robot"})
        ids = fleet.get("robots")
        if not isinstance(ids, list) or len(ids) < 2 or ids != [f"robot_{i}" for i in range(len(ids))]:
            raise ValueError("fleet.robots must start with robot_0, robot_1 and be consecutive")
        limit = fleet.get("max_pending_per_robot")
        if fleet.get("dispatch") != "deadline_fifo" or type(limit) is not int or limit != 1:
            raise ValueError("MultiActorHub requires deadline_fifo and one pending plan per robot")
        if not self.thinker.enabled or self.actor.runner_mode != "sglang" or (
            self.actor.max_clients is not None and self.actor.max_clients < len(ids)
        ):
            raise ValueError("Fleet requires a Thinker and an SGLang Actor with capacity for every robot")
        tokens = self.thinker.max_text_tokens
        if type(tokens) is not int or not 0 < tokens <= self.thinker.max_context_tokens:
            raise ValueError("Fleet thinker.max_text_tokens must fit the Thinker context")
        bridge = self.gdn_bridge
        if (bridge.transport != "pinned_shm" or bridge.gdn_mode != "correct" or not bridge.verify_checksum
                or not 2 <= bridge.ring_slots <= 32 or not isinstance(bridge.shm_root, str) or not bridge.shm_root.strip()):
            raise ValueError("Fleet requires a checked pinned_shm bridge with shm_root and 2–32 slots")
        if not self.sync_opening_think or self.bridge_policy != "hybrid_open_fresh":
            raise ValueError("MultiActorHub requires a synchronous opening and hybrid_open_fresh")
        RobotPolicy(w_wait_ms=self.w_wait_ms)

    def apply_overrides(
        self,
        *,
        actor_precision: str | None = None,
        thinker_precision: str | None = None,
        model_dir: str | None = None,
    ) -> None:
        """Apply precision and/or standalone model_dir overrides consistently."""
        base_dir = Path(model_dir or os.environ.get("ORA_MODEL_DIR", "./models"))

        if actor_precision:
            ap = actor_precision.strip().lower()
            if ap not in PRECISION_DEFAULTS:
                raise ValueError(f"Unsupported actor precision: {ap!r}")
            d = PRECISION_DEFAULTS[ap]
            self.actor.precision = ap
            self.actor.quantization = d["quantization"]
            self.actor.fp4_gemm_backend = d["fp4_gemm_backend"]
            self.actor.external_model_package = d["external_model_package"]
            self.actor.checkpoint = str(base_dir / d["policy_subdir"])
            if self.actor.dflash2_checkpoint:
                self.actor.dflash2_checkpoint = str(base_dir / d["dflash2_subdir"])
        elif model_dir:
            d = PRECISION_DEFAULTS[self.actor.precision]
            self.actor.checkpoint = str(base_dir / d["policy_subdir"])
            if self.actor.dflash2_checkpoint:
                self.actor.dflash2_checkpoint = str(base_dir / d["dflash2_subdir"])

        if thinker_precision:
            tp = thinker_precision.strip().lower()
            if tp not in PRECISION_DEFAULTS:
                raise ValueError(f"Unsupported thinker precision: {tp!r}")
            d = PRECISION_DEFAULTS[tp]
            self.thinker.precision = tp
            self.thinker.quantization = d["quantization"]
            self.thinker.fp4_gemm_backend = d["fp4_gemm_backend"]
            self.thinker.external_model_package = d["external_model_package"]
            self.thinker.checkpoint = str(base_dir / d["policy_subdir"])
            self.thinker.dflash2_checkpoint = str(base_dir / d["dflash2_subdir"])
        elif model_dir:
            d = PRECISION_DEFAULTS[self.thinker.precision]
            self.thinker.checkpoint = str(base_dir / d["policy_subdir"])
            self.thinker.dflash2_checkpoint = str(base_dir / d["dflash2_subdir"])

        self.validate()

    def apply_precision_overrides(
        self,
        *,
        actor_precision: str | None = None,
        thinker_precision: str | None = None,
        model_dir: str | None = None,
    ) -> None:
        self.apply_overrides(
            actor_precision=actor_precision,
            thinker_precision=thinker_precision,
            model_dir=model_dir,
        )

    def configured_checkpoints(self) -> list[str]:
        ckpts = [self.actor.checkpoint]
        if verifier := self.actor.actor_dflash2:
            ckpts.append(verifier)
        if self.actor.mtp_drafter.enabled and not self.actor.temporal_repeat:
            ckpts.append(self.actor.mtp_drafter.checkpoint)
        if self.thinker.enabled:
            ckpts.append(self.thinker.checkpoint)
            if self.thinker.dflash2_checkpoint:
                ckpts.append(self.thinker.dflash2_checkpoint)
        return ckpts

    # Match the official policy and DFlash2 layout used by scripts/download_models.sh.
    def _validate_ordinary_weights(self) -> None:
        if self.actor.mtp_drafter.enabled and not self.actor.temporal_repeat:
            raise ValueError("Learned Actor drafters require --profile oh-my-gah")
        roles = (self.actor, self.thinker) if self.thinker.enabled else (self.actor,)
        for role in roles:
            defaults = PRECISION_DEFAULTS[role.precision]
            if (
                role.precision not in ("nvfp4", "fp8")
                or Path(role.checkpoint).name != defaults["policy_subdir"]
                or (role.dflash2_checkpoint and Path(role.dflash2_checkpoint).name != defaults["dflash2_subdir"])
            ):
                raise ValueError(
                    "ordinary requires official FP8 or NVFP4 checkpoints in the scripts/download_models.sh "
                    "layout. Use --model-dir to select the weights directory."
                )

    def build_launch_plan(
        self,
        *,
        ora_serve_script: str = "serving/sglang/serve.py",
        python_executable: str | None = None,
        runtime_profile: str = "ordinary",
        fast_w8a8_prefill: bool | None = None,
        action_top_k: int | None = None,
    ) -> dict[str, Any]:
        """Build portable environment + launch commands matching upstream `amazon-far/Ora` `serve.py`."""
        prec_info = self.validate()
        if runtime_profile not in RUNTIME_PROFILES:
            raise ValueError(f"Unknown runtime profile: {runtime_profile!r}")
        if runtime_profile == "ordinary":
            self._validate_ordinary_weights()
        preview = runtime_profile == "oh-my-gah"
        direct = self.actor.runner_mode == "direct_actor"
        if action_top_k is not None and (not direct or type(action_top_k) is not int or action_top_k < 0):
            raise ValueError("--action-top-k requires direct_actor and a non-negative integer")
        if direct:
            if not preview or self.actor.precision != "nvfp4" or not self.actor.action_only:
                raise ValueError("direct_actor requires an NVFP4 action-only Actor and --profile oh-my-gah")
            if self.actor.max_clients not in (None, 1) or (self.actor.mtp_drafter.enabled and not self.actor.temporal_repeat):
                raise ValueError("direct_actor supports one client and only the temporal_repeat drafter")
            if self.thinker.enabled and self.gdn_bridge.gdn_mode != "off" and self.gdn_bridge.transport != "pinned_shm":
                raise ValueError("direct_actor requires pinned_shm for live GDN transfer")
        w8a8 = (bool(self.actor.mixed_prefill_w8a8) if preview else False) if fast_w8a8_prefill is None else bool(fast_w8a8_prefill)
        profile_env = {
            "ORA_PROFILE": runtime_profile,
            "ORA_MIXED_PREFILL_W8A8": "1" if w8a8 else "0",
        }
        # The launcher inherits the parent environment in both workers. Scope a shell
        # opt-in to the NVFP4 Thinker, leaving ordinary launch plans unchanged.
        inherited_dual_row = os.environ.get("ORA_THINKER_DUAL_ROW_FP4") == "1"
        if inherited_dual_row:
            profile_env["ORA_THINKER_DUAL_ROW_FP4"] = "0"
        py_bin = python_executable or sys.executable
        cross_gpu_gdn = self.thinker.enabled and self.gdn_bridge.gdn_mode != "off"
        base_pythonpath = _serving_pythonpath(ora_serve_script, preview)

        actor_env: dict[str, str] = {
            **profile_env,
            "CUDA_VISIBLE_DEVICES": str(self.actor.gpu_id),
            "PYTHONPATH": base_pythonpath,
            "ORA_OPT_KERNELS": "1" if self.actor.opt_kernels else "0",
            "ORA_FAST_HOST_PIPE": "1" if (self.actor.fast_host_pipe and self.actor.opt_kernels) else "0",
            "ORA_ACTION_HEAD_FAST": "1" if self.actor.opt_kernels else "0",
            "ORA_ACTION_HEAD_ALL_STEPS": "1" if (self.actor.opt_kernels and self.actor.action_only) else "0",
            "ORA_DFLASH_CHAIN_WHITELIST": "1" if self.actor.opt_kernels else "0",
            "OMNI_VISION_ATTENTION": self.actor.vision_attention,
            "OMNI_VISION_GRAPH": "1" if self.actor.vision_graph else "0",
            "ORA_VISION_GRAPH_FA4": "1" if (self.actor.vision_graph and self.actor.vision_attention == "fa4") else "0",
            "OMNI_GDN_PREFILL_GRAPH": "1" if self.actor.gdn_prefill_graph else "0",
            "ORA_EVICT_ACTION_KV": "1" if self.actor.evict_action_kv else "0",
        }
        if self.target_arch == "sm_120a":
            actor_env["OMNI_ATTENTION_BACKEND"] = "flashinfer"
        if cross_gpu_gdn:
            actor_env["ORA_GDN_TRANSPORT"] = self.gdn_bridge.transport
            actor_env["ORA_GDN_EXPORT_MODE"] = self.gdn_bridge.export_mode
            actor_env["ORA_GDN_RING_SLOTS"] = str(self.gdn_bridge.ring_slots)
            actor_env["ORA_GDN_VERIFY_CHECKSUM"] = "1" if self.gdn_bridge.verify_checksum else "0"
        actor_dflash2 = self.actor.actor_dflash2
        if self.actor.precision == "nvfp4":
            actor_env["PLAYGROUND_PRECISION"] = "mixed"
            actor_env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = self.actor.external_model_package
            # Mandatory for NVFP4_AWQ parity (prevents skipped pre_quant_scale fusion bug)
            actor_env["SGLANG_DISABLE_SILU_FP4_QUANT_FUSION"] = "1"
            if actor_dflash2:
                actor_env["MIXED_DRAFT_CALIBRATION"] = str(
                    Path(actor_dflash2) / "draft-calibration.json"
                )
        if self.actor.mtp_drafter.enabled:
            actor_env["ORA_MTP_DRAFTER_CKPT"] = self.actor.mtp_drafter.checkpoint
            if not direct:
                actor_env["DFLASH_SHORT_BLOCK"] = str(self.actor.mtp_drafter.short_block_size)
                actor_env["DFLASH_ACTION_SKIP"] = "1"
        if self.actor.fsq_decode_gpu:
            actor_env["ORA_FSQ_DECODE_GPU"] = "1"

        actor_cmd = [
            py_bin,
            *(["-m", "ora_ora.serving.direct_actor_runtime"] if direct else [ora_serve_script]),
            "--checkpoint",
            self.actor.checkpoint,
            "--host",
            self.actor.host,
            "--port",
            str(self.actor.port),
            *(["--profile", runtime_profile] if direct else ["--prefill-graph", "breakable"]),
        ]
        if self.actor.max_clients is not None:
            actor_cmd += ["--max-clients", str(self.actor.max_clients)]
        if self.actor.mem_fraction_static is not None:
            # Upstream amazon-far/Ora serve.py exposes `--mem-fraction` (mapped to SGLang `mem_fraction_static`)
            actor_cmd += ["--mem-fraction", f"{self.actor.mem_fraction_static:g}"]
        if actor_dflash2:
            actor_cmd += ["--dflash", actor_dflash2]
        if self.actor.max_context_tokens is not None:
            actor_cmd += ["--max-context-tokens", str(self.actor.max_context_tokens)]
        if direct:
            actor_env["OMNI_GDN_PREFILL_GRAPH"] = "1"
            peer = os.environ.get("ORA_VISION_PEER_SOCKET", self.actor.vision_peer_socket)
            if peer:
                deadline = float(os.environ.get("ORA_VISION_PEER_DEADLINE_MS", self.actor.vision_peer_deadline_ms))
                validate_peer_deadline(deadline)
                actor_env["ORA_VISION_PEER_SOCKET"] = str(peer)
                actor_env["ORA_VISION_PEER_DEADLINE_MS"] = str(deadline)
            if os.environ.get("ORA_TARGET_ROOTED_VERIFY", "1" if self.actor.target_rooted_verify else "0") == "1":
                actor_env["ORA_TARGET_ROOTED_VERIFY"] = "1"
            if os.environ.get("ORA_PREFIX_INVARIANT_GRAPH", "1" if self.actor.prefix_invariant_graph else "0") == "1":
                actor_env["ORA_PREFIX_INVARIANT_GRAPH"] = "1"
            if action_top_k is not None:
                actor_cmd += ["--action-top-k", str(action_top_k)]
            else:
                top_k = int(os.environ.get("ORA_ACTION_TOP_K", self.actor.action_top_k))
                if top_k < 0:
                    raise ValueError("ORA_ACTION_TOP_K must be a non-negative integer")
                if top_k:
                    actor_env["ORA_ACTION_TOP_K"] = str(top_k)
            if os.environ.get("ORA_HOST_TIMING_BREAKDOWN") == "1":
                actor_env["ORA_HOST_TIMING_BREAKDOWN"] = "1"
            if cross_gpu_gdn:
                actor_env["ORA_GDN_PAIR_ID"] = os.environ.get("ORA_GDN_PAIR_ID") or "default"
            else:
                actor_env["ORA_GDN_TRANSPORT"] = "off"
        elif self.actor.chunked_prefill_size is not None:
            actor_cmd += ["--chunked-prefill", str(self.actor.chunked_prefill_size)]
        if not direct and self.actor.quantization != "none":
            actor_cmd += ["--quantization", self.actor.quantization]
        if not direct and self.actor.fp4_gemm_backend != "none":
            actor_cmd += ["--engine-json", json.dumps({"fp4_gemm_runner_backend": self.actor.fp4_gemm_backend})]
        if not direct and self.actor.action_only:
            actor_cmd.append("--action-only")

        plan: dict[str, Any] = {
            "name": self.name,
            "profile": self.profile,
            "runtime_profile": runtime_profile,
            "profile_notice": _profile_notice(preview, w8a8),
            "target_arch": self.target_arch,
            "deployment_mode": (
                "colocated_1gpu_1plus1"
                if self.is_colocated_single_gpu
                else ("disagg_2gpu_1plus1" if self.thinker.enabled else "single_gpu_1proc")
            ),
            "deployment_notice": self.deployment_notice(),
            "gpu_topology": {
                "required_gpus": self.required_gpu_count,
                "colocated_single_gpu": self.is_colocated_single_gpu,
                "serialized_startup_required": self.is_colocated_single_gpu,
                "min_vram_gb_per_gpu": self.min_vram_gb_per_gpu,
                "actor_gpu_id": self.actor.gpu_id,
                "thinker_gpu_id": self.thinker.gpu_id if self.thinker.enabled else None,
            },
            "requires_ora_ora_overlay": bool(self.actor.action_only or self.thinker.enabled),
            "precision_compatibility": prec_info,
            "gdn_bridge": {
                "enabled": cross_gpu_gdn,
                "transport": self.gdn_bridge.transport if cross_gpu_gdn else "none",
                "ring_slots": self.gdn_bridge.ring_slots,
                "gdn_mode": self.gdn_bridge.gdn_mode,
                "export_mode": self.gdn_bridge.export_mode,
                "verify_checksum": self.gdn_bridge.verify_checksum,
            },
            "coordinator": {
                "sync_opening_think": self.sync_opening_think,
                "w_wait_ms": self.w_wait_ms,
                "bridge_policy": self.bridge_policy,
                "phase_gate": dict(self.phase_gate),
                **({"max_idle_chunks": self.max_idle_chunks} if self.max_idle_chunks else {}),
                **({"guard_fire_replan_thresh": self.guard_fire_replan_thresh} if self.guard_fire_replan_thresh else {}),
            },
            "actor": {
                "ws_url": f"ws://{self.actor.host}:{self.actor.port}/",
                "gpu_id": self.actor.gpu_id,
                "precision": self.actor.precision,
                "dflash2_checkpoint": actor_dflash2,
                "mem_fraction_static": self.actor.mem_fraction_static,
                "mtp_enabled": bool(self.actor.mtp_drafter.enabled),
                "env": actor_env,
                "cmd": actor_cmd,
            },
            "thinker": None,
        }

        if self.thinker.enabled:
            thinker_env: dict[str, str] = {
                **profile_env,
                "CUDA_VISIBLE_DEVICES": str(self.thinker.gpu_id),
                "PYTHONPATH": base_pythonpath,
                "ORA_OPT_KERNELS": "1" if self.thinker.opt_kernels else "0",
                "ORA_DFLASH_CHAIN_WHITELIST": "1" if self.thinker.opt_kernels else "0",
                "OMNI_VISION_ATTENTION": self.thinker.vision_attention,
                "OMNI_VISION_GRAPH": "1" if self.thinker.vision_graph else "0",
                "ORA_VISION_GRAPH_FA4": "1" if (self.thinker.vision_graph and self.thinker.vision_attention == "fa4") else "0",
            }
            if self.target_arch == "sm_120a":
                thinker_env["OMNI_ATTENTION_BACKEND"] = "flashinfer"
            if self.thinker.sm120_kernels or os.environ.get("ORA_THINKER_SM120_KERNELS") == "1":
                thinker_env["ORA_THINKER_SM120_KERNELS"] = "1"
            if cross_gpu_gdn:
                thinker_env["ORA_GDN_TRANSPORT"] = self.gdn_bridge.transport
                thinker_env["ORA_GDN_EXPORT_MODE"] = self.gdn_bridge.export_mode
                thinker_env["ORA_GDN_RING_SLOTS"] = str(self.gdn_bridge.ring_slots)
                thinker_env["ORA_GDN_VERIFY_CHECKSUM"] = "1" if self.gdn_bridge.verify_checksum else "0"
            if "ORA_VISION_PEER_SOCKET" in actor_env:
                thinker_env["ORA_VISION_PEER_SOCKET"] = actor_env["ORA_VISION_PEER_SOCKET"]
                thinker_env["ORA_VISION_PEER_SERVER"] = "1"
            if self.thinker.precision == "nvfp4":
                if self.thinker.dual_row_fp4 or inherited_dual_row:
                    thinker_env["ORA_THINKER_DUAL_ROW_FP4"] = "1"
                thinker_env["PLAYGROUND_PRECISION"] = "mixed"
                thinker_env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = self.thinker.external_model_package
                thinker_env["SGLANG_DISABLE_SILU_FP4_QUANT_FUSION"] = "1"
                if self.thinker.dflash2_checkpoint:
                    thinker_env["MIXED_DRAFT_CALIBRATION"] = str(
                        Path(self.thinker.dflash2_checkpoint) / "draft-calibration.json"
                    )

            thinker_cmd = [
                py_bin,
                ora_serve_script,
                "--checkpoint",
                self.thinker.checkpoint,
                "--dflash",
                self.thinker.dflash2_checkpoint,
                "--host",
                self.thinker.host,
                "--port",
                str(self.thinker.port),
                "--prefill-graph",
                "breakable",
                "--max-context-tokens",
                str(self.thinker.max_context_tokens),
            ]
            if self.thinker.max_clients is not None:
                thinker_cmd += ["--max-clients", str(self.thinker.max_clients)]
            if self.thinker.mem_fraction_static is not None:
                thinker_cmd += ["--mem-fraction", f"{self.thinker.mem_fraction_static:g}"]
            if self.thinker.chunked_prefill_size is not None:
                thinker_cmd += ["--chunked-prefill", str(self.thinker.chunked_prefill_size)]
            if self.thinker.quantization != "none":
                thinker_cmd += ["--quantization", self.thinker.quantization]
            if self.thinker.fp4_gemm_backend != "none":
                thinker_cmd += ["--engine-json", json.dumps({"fp4_gemm_runner_backend": self.thinker.fp4_gemm_backend})]
            if self.thinker.think_only:
                thinker_cmd.append("--think-only")

            plan["thinker"] = {
                "ws_url": f"ws://{self.thinker.host}:{self.thinker.port}/",
                "gpu_id": self.thinker.gpu_id,
                "precision": self.thinker.precision,
                "mem_fraction_static": self.thinker.mem_fraction_static,
                "env": thinker_env,
                "cmd": thinker_cmd,
            }

        if self.fleet is not None:
            plan["deployment_mode"] = "fleet_1plusN"
            plan["fleet"] = dict(self.fleet)
            plan["thinker"]["max_text_tokens"] = self.thinker.max_text_tokens
            plan["gdn_bridge"]["shm_root"] = self.gdn_bridge.shm_root
            plan["coordinator"]["class"] = "ora_ora.coordinator.MultiActorHub"
            plan["deployment_notice"] = "Drive the Actor sessions and serialized Thinker with MultiActorHub."
        if preview:
            plan["actor"]["runner_mode"] = self.actor.runner_mode
            for key, role in (("actor", self.actor), ("thinker", self.thinker)):
                if plan[key]:
                    for flag in PREVIEW_KERNELS:
                        enabled = role.opt_kernels and getattr(role, flag) and self.target_arch == "sm_120a"
                        plan[key]["env"]["ORA_" + flag.upper()] = "1" if enabled else "0"
        return plan


def load_deployment_config(
    path: str | Path,
    *,
    env: dict[str, str] | None = None,
) -> DeploymentConfig | SharedWorkerDeployment:
    """Load, interpolate environment variables, and strictly validate an ORA-ORA YAML config."""
    raw = expand_env_vars(load_raw_yaml(path), env=env)
    if "shared_worker" in raw or raw.get("profile") == "P2_single_gpu_shared":
        _reject_unknown_keys("root", raw, _METADATA_KEYS | {"shared_worker"})
        raw.setdefault("name", Path(path).stem)
        worker = raw.pop("shared_worker", None)
        try:
            shared = SharedWorkerDeployment(shared_worker=DualRoleConfig(**worker), **raw)
        except TypeError as exc:
            raise ValueError(f"Invalid shared_worker configuration: {exc}") from exc
        shared.validate()
        return shared
    _reject_unknown_keys("root", raw, _ALLOWED_TOP_KEYS)
    is_fleet = "fleet" in raw or raw.get("profile") == "fleet_1plusN"
    if is_fleet and not isinstance(raw.get("fleet"), dict):
        raise ValueError("fleet must be a mapping")

    act_d = dict(raw.get("actor") or {})
    _reject_unknown_keys("actor", act_d, _ALLOWED_ACTOR_KEYS)
    mtp_d = dict(act_d.pop("mtp_drafter", {}) or {})
    _reject_unknown_keys("actor.mtp_drafter", mtp_d, _ALLOWED_MTP_KEYS)

    thk_d = dict(raw.get("thinker") or {})
    _reject_unknown_keys("thinker", thk_d, _ALLOWED_THINKER_KEYS | ({"max_text_tokens"} if is_fleet else set()))

    gdn_d = dict(raw.get("gdn_bridge") or {})
    _reject_unknown_keys("gdn_bridge", gdn_d, _ALLOWED_GDN_KEYS | ({"shm_root"} if is_fleet else set()))

    coord_d = dict(raw.get("coordinator") or {})
    _reject_unknown_keys("coordinator", coord_d, _ALLOWED_COORD_KEYS)
    pg_d = dict(coord_d.get("phase_gate") or {})
    _reject_unknown_keys("coordinator.phase_gate", pg_d, _ALLOWED_PHASE_GATE_KEYS)

    raw_gdn_mode = gdn_d.get("gdn_mode", "correct")
    if isinstance(raw_gdn_mode, bool):
        raise ValueError(
            "gdn_bridge.gdn_mode parsed as boolean; quote \"off\" in YAML to ensure PyYAML parity."
        )

    for role in (act_d, thk_d):
        for flag in PREVIEW_KERNELS:
            if flag in role and not isinstance(role[flag], bool):
                raise ValueError(f"{flag} must be a boolean")

    actor_cfg = ActorRoleConfig(
        runner_mode=act_d.get("runner_mode", "sglang"),
        **{flag: act_d.get(flag, _PREVIEW_DEFAULTS[flag]) for flag in PREVIEW_KERNELS},
        gpu_id=int(act_d.get("gpu_id", 0)),
        host=str(act_d.get("host", "127.0.0.1")),
        port=int(act_d.get("port", 18060)),
        max_clients=int(act_d["max_clients"]) if act_d.get("max_clients") is not None else None,
        mem_fraction_static=(
            float(act_d["mem_fraction_static"]) if act_d.get("mem_fraction_static") is not None else None
        ),
        precision=str(act_d.get("precision", "nvfp4")).lower(),
        checkpoint=str(act_d.get("checkpoint", "./models/policy-nvfp4")),
        dflash2_checkpoint=str(act_d.get("dflash2_checkpoint") or ""),
        quantization=str(act_d.get("quantization", "modelopt_fp4")),
        fp4_gemm_backend=str(act_d.get("fp4_gemm_backend", "flashinfer_cutlass")),
        external_model_package=str(act_d.get("external_model_package", "ora_sglang_mixed")),
        action_only=bool(act_d.get("action_only", True)),
        evict_action_kv=bool(act_d.get("evict_action_kv", True)),
        max_context_tokens=(
            int(act_d["max_context_tokens"]) if act_d.get("max_context_tokens") is not None else None
        ),
        chunked_prefill_size=(
            int(act_d["chunked_prefill_size"]) if act_d.get("chunked_prefill_size") is not None else None
        ),
        vision_attention=str(act_d.get("vision_attention", "fa4")),
        vision_graph=bool(act_d.get("vision_graph", True)),
        gdn_prefill_graph=bool(act_d.get("gdn_prefill_graph", False)),
        opt_kernels=bool(act_d.get("opt_kernels", True)),
        fsq_decode_gpu=bool(act_d.get("fsq_decode_gpu", False)),
        fast_host_pipe=bool(act_d.get("fast_host_pipe", True)),
        mixed_prefill_w8a8=bool(act_d.get("mixed_prefill_w8a8", False)),
        vision_peer_socket=act_d.get("vision_peer_socket") or None,
        vision_peer_deadline_ms=float(act_d.get("vision_peer_deadline_ms", DEFAULT_VISION_PEER_DEADLINE_MS)),
        target_rooted_verify=act_d.get("target_rooted_verify", False),
        prefix_invariant_graph=act_d.get("prefix_invariant_graph", False),
        action_top_k=act_d.get("action_top_k", 0),
        mtp_drafter=MtpDrafterConfig(
            enabled=bool(mtp_d.get("enabled", act_d.get("action_only", True))),
            checkpoint=str(mtp_d.get("checkpoint", TEMPORAL_REPEAT_SENTINEL) or ""),
            short_block_size=int(mtp_d.get("short_block_size", 6)),
        ),
    )

    thinker_cfg = ThinkerRoleConfig(
        max_text_tokens=thk_d.get("max_text_tokens"),
        dual_row_fp4=thk_d.get("dual_row_fp4", False),
        sm120_kernels=thk_d.get("sm120_kernels", False),
        **{flag: thk_d.get(flag, _PREVIEW_DEFAULTS[flag]) for flag in PREVIEW_KERNELS},
        enabled=bool(thk_d.get("enabled", True)),
        gpu_id=int(thk_d.get("gpu_id", 1)),
        host=str(thk_d.get("host", "127.0.0.1")),
        port=int(thk_d.get("port", 18061)),
        max_clients=int(thk_d["max_clients"]) if thk_d.get("max_clients") is not None else None,
        mem_fraction_static=(
            float(thk_d["mem_fraction_static"]) if thk_d.get("mem_fraction_static") is not None else None
        ),
        precision=str(thk_d.get("precision", "nvfp4")).lower(),
        checkpoint=str(thk_d.get("checkpoint", "./models/policy-nvfp4")),
        dflash2_checkpoint=str(thk_d.get("dflash2_checkpoint", "./models/dflash2-nvfp4")),
        quantization=str(thk_d.get("quantization", "modelopt_fp4")),
        fp4_gemm_backend=str(thk_d.get("fp4_gemm_backend", "flashinfer_cutlass")),
        external_model_package=str(thk_d.get("external_model_package", "ora_sglang_mixed")),
        think_only=bool(thk_d.get("think_only", True)),
        max_context_tokens=int(thk_d.get("max_context_tokens", 24576)),
        chunked_prefill_size=(
            int(thk_d["chunked_prefill_size"]) if thk_d.get("chunked_prefill_size") is not None else None
        ),
        vision_attention=str(thk_d.get("vision_attention", "fa4")),
        vision_graph=bool(thk_d.get("vision_graph", True)),
        opt_kernels=bool(thk_d.get("opt_kernels", True)),
    )

    gdn_cfg = GdnBridgeConfig(
        shm_root=gdn_d.get("shm_root"),
        transport=str(gdn_d.get("transport", "pinned_shm")).lower(),
        ring_slots=int(gdn_d.get("ring_slots", 4)),
        gdn_mode=str(raw_gdn_mode).lower(),
        export_mode=str(gdn_d.get("export_mode", "on_demand")).lower(),
        verify_checksum=bool(gdn_d.get("verify_checksum", True)),
    )

    cfg = DeploymentConfig(
        fleet=raw.get("fleet"),
        name=str(raw.get("name", Path(path).stem)),
        profile=str(raw.get("profile", "P2_pair_2gpu")),
        target_arch=str(raw.get("target_arch", "sm_120a")),
        actor=actor_cfg,
        thinker=thinker_cfg,
        gdn_bridge=gdn_cfg,
        sync_opening_think=bool(coord_d.get("sync_opening_think", True)),
        w_wait_ms=float(coord_d.get("w_wait_ms", 0.0)),
        bridge_policy=str(coord_d.get("bridge_policy", "hybrid_open_fresh")),
        phase_gate=pg_d,
        max_idle_chunks=coord_d.get("max_idle_chunks", 0),
        guard_fire_replan_thresh=coord_d.get("guard_fire_replan_thresh", 0),
    )
    cfg.validate()
    return cfg
