# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Select FP8 and NVFP4 backends by shape and capture mode on SM120."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from functools import wraps
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Mapping

logger = logging.getLogger("ora.sm120_static_dispatch")

DEFAULT_DISPATCH_JSON = Path(__file__).with_name("dispatch_sm120.json")


def is_ora_opt_kernels_enabled(
    env: Mapping[str, str] | None = None,
    *,
    kernel_id: str | None = None,
) -> bool:
    """Return True iff `ORA_OPT_KERNELS` is explicitly enabled (`1/true/yes/on`)."""
    src = os.environ if env is None else env
    raw = str(src.get("ORA_OPT_KERNELS", "0")).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        allow = str(src.get("ORA_OPT_KERNELS_ALLOW", "")).strip()
        if allow and kernel_id is not None:
            allowed = {tok.strip() for tok in allow.split(",") if tok.strip()}
            return kernel_id in allowed
        return True
    return False


@dataclass(frozen=True)
class DispatchRule:
    rule_id: str
    kernel_id: str
    quant_mode: str
    m_exact: int
    n: int
    k: int
    graph_only: bool
    backend: str


class Sm120StaticDispatcher:
    """O(1) fail-closed static dispatcher backed by `dispatch_sm120.json` for NVFP4 & FP8."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> None:
        env_override = (os.environ if env is None else env).get("ORA_SM120_DISPATCH_JSON")
        resolved = Path(config_path or env_override or DEFAULT_DISPATCH_JSON).expanduser().resolve()
        data = json.loads(resolved.read_text(encoding="utf-8"))
        if data.get("schema") != "ora_sm120_static_dispatch_v1":
            raise ValueError(f"Unsupported dispatch schema in {resolved}: {data.get('schema')!r}")

        self.config_path = resolved
        self.raw_config = data
        self.default_backend: str = str(data.get("default_backend", "cutlass"))
        self.default_fp8_backend: str = str(data.get("default_fp8_backend", "sgl_fp8_scaled_mm"))
        self.require_cuda_graph_capture: bool = bool(data.get("require_cuda_graph_capture", True))
        self._env = env

        self._table: dict[tuple[str, int, int, int], DispatchRule] = {}
        for r in data.get("rules", []):
            rule = DispatchRule(
                rule_id=str(r["rule_id"]),
                kernel_id=str(r["kernel_id"]),
                quant_mode=str(r["quant_mode"]),
                m_exact=int(r["m_exact"]),
                n=int(r["n"]),
                k=int(r["k"]),
                graph_only=bool(r.get("graph_only", True)),
                backend=str(r["backend"]),
            )
            key = (rule.quant_mode, rule.m_exact, rule.n, rule.k)
            if key in self._table:
                raise ValueError(f"Duplicate NVFP4 dispatch rule key {key} in {resolved}")
            self._table[key] = rule

        self._fp8_table: dict[tuple[int, int, int], DispatchRule] = {}
        for r in data.get("fp8_rules", []):
            rule = DispatchRule(
                rule_id=str(r["rule_id"]),
                kernel_id=str(r["kernel_id"]),
                quant_mode="fp8_rowwise",
                m_exact=int(r["m_exact"]),
                n=int(r["n"]),
                k=int(r["k"]),
                graph_only=bool(r.get("graph_only", True)),
                backend=str(r["backend"]),
            )
            key = (rule.m_exact, rule.n, rule.k)
            if key in self._fp8_table:
                raise ValueError(f"Duplicate FP8 dispatch rule key {key} in {resolved}")
            self._fp8_table[key] = rule

        self._stats: dict[str, int] = {
            "total_calls": 0,
            "disabled_passthrough": 0,
            "graph_whitelist_hits": 0,
            "eager_blocked_passthrough": 0,
            "shape_miss_passthrough": 0,
            "fallback_errors": 0,
            "fp8_total_calls": 0,
            "fp8_whitelist_hits": 0,
            "fp8_eager_blocked_passthrough": 0,
            "fp8_shape_miss_passthrough": 0,
            "fp8_noncontig_miss": 0,
        }
        self._hits_by_rule: dict[str, int] = {
            r.rule_id: 0 for r in list(self._table.values()) + list(self._fp8_table.values())
        }
        self._prewarmed: bool = False
        self._fp8_prewarmed: bool = False

    @property
    def enabled(self) -> bool:
        return is_ora_opt_kernels_enabled(self._env)

    @property
    def rules(self) -> list[DispatchRule]:
        return list(self._table.values())

    @property
    def fp8_rules(self) -> list[DispatchRule]:
        return list(self._fp8_table.values())

    def stats(self) -> dict[str, Any]:
        return {
            **self._stats,
            "hits_by_rule": dict(self._hits_by_rule),
            "enabled": self.enabled,
            "prewarmed": self._prewarmed,
            "fp8_prewarmed": self._fp8_prewarmed,
            "config_path": str(self.config_path),
        }

    def reset_stats(self) -> None:
        for k in self._stats:
            self._stats[k] = 0
        for k in self._hits_by_rule:
            self._hits_by_rule[k] = 0

    def select_fp4_backend(
        self,
        m: int,
        n: int,
        k: int,
        *,
        quant_mode: str = "w4a4",
        is_capturing: bool = False,
        default_backend: str | None = None,
    ) -> tuple[str, DispatchRule | None]:
        """Select FlashInfer FP4 GEMM backend strictly enforcing graph-only whitelist."""
        fallback = default_backend or self.default_backend
        self._stats["total_calls"] += 1

        if not is_ora_opt_kernels_enabled(self._env, kernel_id="nvfp4_mlp_gemm_silu_quant"):
            self._stats["disabled_passthrough"] += 1
            return fallback, None

        key = (str(quant_mode), int(m), int(n), int(k))
        rule = self._table.get(key)
        if rule is None:
            self._stats["shape_miss_passthrough"] += 1
            return fallback, None

        if (self.require_cuda_graph_capture or rule.graph_only) and not is_capturing:
            self._stats["eager_blocked_passthrough"] += 1
            return fallback, None

        self._stats["graph_whitelist_hits"] += 1
        self._hits_by_rule[rule.rule_id] += 1
        return rule.backend, rule

    def select_fp8_backend(
        self,
        m: int,
        n: int,
        k: int,
        *,
        is_capturing: bool = False,
        default_backend: str | None = None,
    ) -> tuple[str, DispatchRule | None]:
        """Select rowwise FP8 GEMM backend from the configured `fp8_rules`."""
        fallback = default_backend or self.default_fp8_backend
        self._stats["fp8_total_calls"] += 1

        if not is_ora_opt_kernels_enabled(self._env, kernel_id="fp8_linear_gemm"):
            self._stats["disabled_passthrough"] += 1
            return fallback, None

        rule = self._fp8_table.get((int(m), int(n), int(k)))
        if rule is None:
            self._stats["fp8_shape_miss_passthrough"] += 1
            return fallback, None

        if rule.graph_only and not is_capturing:
            self._stats["fp8_eager_blocked_passthrough"] += 1
            return fallback, None

        self._stats["fp8_whitelist_hits"] += 1
        self._hits_by_rule[rule.rule_id] += 1
        return rule.backend, rule

    def prewarm_whitelisted_shapes(
        self,
        *,
        device: str = "cuda:0",
        out_dtype: Any = None,
    ) -> dict[str, Any]:
        """Eagerly compile CuTe-DSL kernels for all whitelisted NVFP4 (M, N, K) shapes BEFORE graph capture."""
        import torch
        import flashinfer

        if out_dtype is None:
            out_dtype = torch.bfloat16

        compiled: list[str] = []
        errors: list[str] = []
        with torch.no_grad():
            for rule in self._table.values():
                if rule.quant_mode != "w4a4":
                    continue
                try:
                    x = torch.randn((rule.m_exact, rule.k), dtype=out_dtype, device=device) * 0.1
                    w = torch.randn((rule.n, rule.k), dtype=out_dtype, device=device) * 0.1
                    gs = torch.tensor([1.0], dtype=torch.float32, device=device)
                    alpha = torch.tensor([1.0], dtype=torch.float32, device=device)
                    x_fp4, x_sf = flashinfer.fp4_quantize(x, gs, is_sf_swizzled_layout=True)
                    w_fp4, w_sf = flashinfer.fp4_quantize(w, gs, is_sf_swizzled_layout=True)
                    _ = flashinfer.mm_fp4(
                        x_fp4, w_fp4.T, x_sf, w_sf.T, alpha, out_dtype, backend=rule.backend
                    )
                    compiled.append(rule.rule_id)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{rule.rule_id}: {type(exc).__name__}: {exc}")
        torch.cuda.synchronize(device)
        self._prewarmed = len(errors) == 0 and len(compiled) > 0
        return {"prewarmed": self._prewarmed, "compiled_rules": compiled, "errors": errors}

    def prewarm_fp8_whitelisted_shapes(
        self,
        *,
        device: str = "cuda:0",
        out_dtype: Any = None,
    ) -> dict[str, Any]:
        """Eagerly compile/prewarm FP8 W8A16/W8A8 kernels + scratch buffers BEFORE CUDA graph capture."""
        import torch

        if out_dtype is None:
            out_dtype = torch.bfloat16

        row_gemm_fn = None
        try:
            from ora.inference.trtllm import fp8_weights as _fw
            row_gemm_fn = _fw.row_gemm
        except Exception:
            pass

        splitk_w8a16_fn = None
        prealloc_fn = None
        for _mod_name in (
            "ora_ora.serving.splitk_w8a16_sm120",
        ):
            try:
                import importlib
                _m = importlib.import_module(_mod_name)
                splitk_w8a16_fn = getattr(_m, "splitk_w8a16_gemm", None)
                prealloc_fn = getattr(_m, "preallocate_splitk_scratch", None)
                if splitk_w8a16_fn is not None:
                    break
            except Exception:
                continue

        if prealloc_fn is not None:
            prealloc_fn(device=device)

        triton_scaled_mm_fn = None
        per_token_quant_fn = None
        try:
            from sglang.srt.layers.quantization import fp8_utils as _fu
            triton_scaled_mm_fn = getattr(_fu, "triton_scaled_mm", None)
        except Exception:
            pass
        try:
            from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
            per_token_quant_fn = sglang_per_token_quant_fp8
        except Exception:
            pass

        compiled: list[str] = []
        errors: list[str] = []
        with torch.no_grad():
            for rule in self._fp8_table.values():
                try:
                    x = torch.randn((rule.m_exact, rule.k), dtype=out_dtype, device=device) * 0.1
                    w_nk = torch.randn((rule.n, rule.k), dtype=out_dtype, device=device).to(torch.float8_e4m3fn)
                    s_n = torch.ones((rule.n,), dtype=torch.float32, device=device)
                    if rule.backend == "splitk_w8a16_sm120" and splitk_w8a16_fn is not None:
                        _ = splitk_w8a16_fn(x, w_nk, s_n)
                        compiled.append(rule.rule_id)
                    elif rule.backend == "ora_row_gemm_w8a16" and row_gemm_fn is not None:
                        _ = row_gemm_fn(x, w_nk, s_n)
                        compiled.append(rule.rule_id)
                    elif rule.backend == "sglang_triton_scaled_mm" and triton_scaled_mm_fn is not None and per_token_quant_fn is not None:
                        q, s = per_token_quant_fn(x)
                        _ = triton_scaled_mm_fn(q, w_nk.t(), s, s_n, out_dtype)
                        compiled.append(rule.rule_id)
                    elif rule.backend == "torch_scaled_mm" and per_token_quant_fn is not None:
                        q, s = per_token_quant_fn(x)
                        _ = torch._scaled_mm(q, w_nk.t(), scale_a=s, scale_b=s_n.view(1, -1), out_dtype=out_dtype)
                        compiled.append(rule.rule_id)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{rule.rule_id}: {type(exc).__name__}: {exc}")
        torch.cuda.synchronize(device)
        self._fp8_prewarmed = len(errors) == 0 and len(compiled) > 0
        return {"fp8_prewarmed": self._fp8_prewarmed, "compiled_rules": compiled, "errors": errors}


_ACTIVE_DISPATCHER: Sm120StaticDispatcher | None = None


def get_active_dispatcher() -> Sm120StaticDispatcher | None:
    return _ACTIVE_DISPATCHER


def _default_is_capturing() -> bool:
    import torch

    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def install_sglang_hook(
    modelopt_quant_module: Any = None,
    *,
    dispatcher: Sm120StaticDispatcher | None = None,
    is_capturing_fn: Callable[[], bool] | None = None,
    flashinfer_fp4_gemm_fn: Callable[..., Any] | None = None,
    prewarm_device: str | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Install strict opt-in sm_120a Graph-only static dispatch onto `modelopt_quant.fp4_gemm`."""
    global _ACTIVE_DISPATCHER
    disp = dispatcher or Sm120StaticDispatcher(env=env)
    if not is_ora_opt_kernels_enabled(env or disp._env, kernel_id="nvfp4_mlp_gemm_silu_quant"):
        return False

    if modelopt_quant_module is None:
        from sglang.srt.layers.quantization import modelopt_quant as modelopt_quant_module

    if getattr(modelopt_quant_module, "_ora_sm120_static_dispatch_installed", False):
        _ACTIVE_DISPATCHER = disp
        return True

    orig_fp4_gemm = modelopt_quant_module.fp4_gemm
    cap_fn = is_capturing_fn or _default_is_capturing

    if flashinfer_fp4_gemm_fn is None:
        flashinfer_fp4_gemm_fn = getattr(modelopt_quant_module, "flashinfer_fp4_gemm", None)
        if flashinfer_fp4_gemm_fn is None:
            try:
                from flashinfer import mm_fp4 as flashinfer_fp4_gemm_fn
            except Exception:  # noqa: BLE001
                flashinfer_fp4_gemm_fn = None

    if prewarm_device is not None:
        disp.prewarm_whitelisted_shapes(device=prewarm_device)

    def _ora_sm120_fp4_gemm(
        input,
        weight,
        input_sf,
        weight_sf,
        alpha,
        out_dtype,
        out_features,
        quant_mode: str = "w4a4",
    ):
        m = int(input.shape[0])
        k = int(input.shape[1]) * 2
        n = int(out_features)
        is_cap = bool(cap_fn())

        backend, rule = disp.select_fp4_backend(
            m, n, k, quant_mode=quant_mode, is_capturing=is_cap, default_backend=disp.default_backend
        )
        if rule is not None and flashinfer_fp4_gemm_fn is not None:
            try:
                return flashinfer_fp4_gemm_fn(
                    input, weight, input_sf, weight_sf, alpha, out_dtype, backend=backend
                )
            except Exception as exc:  # noqa: BLE001
                disp._stats["fallback_errors"] += 1
                logger.warning(
                    "sm120_static_dispatch NVFP4 fallback on %s (M=%d,N=%d,K=%d): %s",
                    rule.rule_id, m, n, k, exc,
                )
        return orig_fp4_gemm(
            input, weight, input_sf, weight_sf, alpha, out_dtype, out_features, quant_mode
        )

    modelopt_quant_module._ora_sm120_orig_fp4_gemm = orig_fp4_gemm
    modelopt_quant_module.fp4_gemm = _ora_sm120_fp4_gemm
    modelopt_quant_module._ora_sm120_static_dispatch_installed = True
    modelopt_quant_module._ora_sm120_dispatcher = disp
    _ACTIVE_DISPATCHER = disp
    logger.info(
        "Installed Ora sm_120a strict Graph-only NVFP4 static dispatch (%d rules from %s).",
        len(disp.rules), disp.config_path,
    )
    return True


def uninstall_sglang_hook(modelopt_quant_module: Any) -> bool:
    if not getattr(modelopt_quant_module, "_ora_sm120_static_dispatch_installed", False):
        return False
    modelopt_quant_module.fp4_gemm = modelopt_quant_module._ora_sm120_orig_fp4_gemm
    delattr(modelopt_quant_module, "_ora_sm120_orig_fp4_gemm")
    modelopt_quant_module._ora_sm120_static_dispatch_installed = False
    return True


_MID_BATCH_MAX_M = 128


@dataclass(frozen=True)
class DualRowFP4DispatchConfig:
    min_m: int = 9
    max_m: int = _MID_BATCH_MAX_M
    enable_prefill: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> DualRowFP4DispatchConfig:
        env = os.environ if env is None else env
        return cls(
            min_m=int(env.get("ORA_DUAL_ROW_FP4_MIN_M", cls.min_m)),
            max_m=int(env.get("ORA_DUAL_ROW_FP4_MAX_M", cls.max_m)),
            enable_prefill=env.get("ORA_DUAL_ROW_FP4_PREFILL") == "1",
        )

    def __post_init__(self) -> None:
        if not 1 <= self.min_m <= self.max_m <= _MID_BATCH_MAX_M:
            raise ValueError("Invalid dual-row FP4 mid-batch range")

    def eligible(self, m: int, n: int, k: int) -> bool:
        return (
            (self.min_m <= m <= self.max_m or (self.enable_prefill and m > _MID_BATCH_MAX_M))
            and n > 0 and n % 128 == 0
            and k > 0 and k % 64 == 0
        )


def _load_dual_row_fp4_provider(module: Any, spec: str, default: str) -> Callable[..., Any] | None:
    if not spec:
        return getattr(module, default, None)
    name, _, attr = spec.partition(":")
    if not attr.isidentifier() or not all(part.isidentifier() for part in name.split(".")):
        raise ValueError("Expected a module:callable for dual-row FP4")
    return getattr(import_module(name), attr)


_DUAL_ROW_FP4_DEFAULT_STATS = {
    "hits": 0,
    "fallbacks": 0,
    "mid_batch_hits": 0,
    "prefill_hits": 0,
    "provider_errors": 0,
    "active": False,
}


def get_dual_row_fp4_stats(modelopt_quant_module: Any) -> dict[str, int | bool]:
    return getattr(modelopt_quant_module, "_ora_dual_row_fp4_stats", _DUAL_ROW_FP4_DEFAULT_STATS).copy()


# Packed providers receive the original GEMM arguments. Apply providers receive
# (layer, x) before AWQ scaling and quantization, and own both steps on a hit.
def install_dual_row_fp4_thinker_hook(
    modelopt_quant_module: Any,
    *,
    provider_fn: Callable[..., Any] | None = None,
    apply_provider_fn: Callable[..., Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    src = os.environ if env is None else env
    if src.get("ORA_THINKER_DUAL_ROW_FP4") != "1":
        return False
    installed = getattr(modelopt_quant_module, "_ora_dual_row_fp4_hooks", ())
    if installed:
        return all(getattr(owner, name, None) is hook for owner, name, hook in installed)
    orig_fp4_gemm = getattr(modelopt_quant_module, "fp4_gemm", None)
    cls = getattr(modelopt_quant_module, "ModelOptFp4LinearMethod", None)
    orig_apply = getattr(cls, "apply", None)
    if not callable(orig_fp4_gemm) and not callable(orig_apply):
        return False

    try:
        config = DualRowFP4DispatchConfig.from_env(src)
        if provider_fn is None and callable(orig_fp4_gemm):
            spec = src.get("ORA_DUAL_ROW_FP4_MODULE", "").strip()
            provider_fn = _load_dual_row_fp4_provider(modelopt_quant_module, spec, "dual_row_fp4_gemm")
        if apply_provider_fn is None and callable(orig_apply):
            spec = src.get("ORA_DUAL_ROW_FP4_APPLY_MODULE", "").strip()
            apply_provider_fn = _load_dual_row_fp4_provider(modelopt_quant_module, spec, "dual_row_fp4_apply")
    except Exception as exc:
        logger.warning("Skipping dual-row residual FP4 dispatch (%s)", type(exc).__name__)
        return False
    stats = _DUAL_ROW_FP4_DEFAULT_STATS.copy()
    stats["active"] = True

    def try_provider(provider, m, *args, **kwargs):
        try:
            result = provider(*args, **kwargs)
        except Exception:
            stats["provider_errors"] += 1
            return None
        if result is not None:
            stats["hits"] += 1
            stats["prefill_hits" if m > _MID_BATCH_MAX_M else "mid_batch_hits"] += 1
        return result

    @wraps(orig_fp4_gemm)
    def _dual_row_fp4_gemm(*args, **kwargs):
        # Read only the routing arguments. Preserve the caller's exact signature on both paths.
        x = args[0] if args else kwargs.get("input")
        n = args[6] if len(args) > 6 else kwargs.get("out_features")
        mode = args[7] if len(args) > 7 else kwargs.get("quant_mode", "w4a4")
        try:
            m, packed_k = x.shape
            eligible = mode == "w4a4" and config.eligible(m, n, packed_k * 2)
        except (AttributeError, TypeError, ValueError):
            eligible = False
        if eligible:
            result = try_provider(provider_fn, m, *args, **kwargs)
            if result is not None:
                return result
        stats["fallbacks"] += 1
        return orig_fp4_gemm(*args, **kwargs)

    def try_apply(self, layer, x, bias=None):
        import torch

        if (bias is not None or getattr(self, "quant_mode", "w4a4") != "w4a4"
                or x.dtype != torch.bfloat16 or layer.weight.dtype != torch.uint8):
            return None
        m, k = x.shape
        n, packed_k = layer.weight.shape
        if (k != packed_k * 2 or getattr(layer, "weights_padding_cols", 0)
                or getattr(layer, "output_size_per_partition", n) != n or not config.eligible(m, n, k)):
            return None
        return try_provider(apply_provider_fn, m, layer, x)

    @wraps(orig_apply)
    def _dual_row_apply(self, *args, **kwargs):
        try:
            result = try_apply(self, *args, **kwargs)
        except (AttributeError, ImportError, TypeError, ValueError):
            result = None
        if result is not None:
            return result
        stats["fallbacks"] += 1
        return orig_apply(self, *args, **kwargs)

    hooks = []
    if callable(orig_fp4_gemm) and callable(provider_fn):
        hooks.append((modelopt_quant_module, "fp4_gemm", _dual_row_fp4_gemm))
        modelopt_quant_module._ora_dual_row_fp4_hook = _dual_row_fp4_gemm
    if callable(orig_apply) and callable(apply_provider_fn):
        hooks.append((cls, "apply", _dual_row_apply))
    if not hooks:
        return False
    for owner, name, hook in hooks:
        setattr(owner, name, hook)
    modelopt_quant_module._ora_dual_row_fp4_stats = stats
    modelopt_quant_module._ora_dual_row_fp4_hooks = hooks
    return True


def uninstall_dual_row_fp4_thinker_hook(modelopt_quant_module: Any) -> bool:
    hooks = getattr(modelopt_quant_module, "_ora_dual_row_fp4_hooks", ())
    if not hooks or any(getattr(owner, name, None) is not hook for owner, name, hook in hooks):
        return False
    for owner, name, hook in hooks:
        setattr(owner, name, hook.__wrapped__)
    if hasattr(modelopt_quant_module, "_ora_dual_row_fp4_hook"):
        del modelopt_quant_module._ora_dual_row_fp4_hook
    del modelopt_quant_module._ora_dual_row_fp4_hooks
    modelopt_quant_module._ora_dual_row_fp4_stats["active"] = False
    return True


# Enable shape-specific FP8 dispatch when ORA_OPT_KERNELS=1.
def install_sglang_fp8_hook(
    fp8_utils_module: Any = None,
    *,
    dispatcher: Sm120StaticDispatcher | None = None,
    is_capturing_fn: Callable[[], bool] | None = None,
    row_gemm_fn: Callable[..., Any] | None = None,
    splitk_w8a16_fn: Callable[..., Any] | None = None,
    triton_scaled_mm_fn: Callable[..., Any] | None = None,
    torch_scaled_mm_fn: Callable[..., Any] | None = None,
    per_token_quant_fn: Callable[..., Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    global _ACTIVE_DISPATCHER
    import torch

    disp = dispatcher or Sm120StaticDispatcher(env=env)
    if not is_ora_opt_kernels_enabled(env or disp._env, kernel_id="fp8_linear_gemm"):
        return False

    if fp8_utils_module is None:
        from sglang.srt.layers.quantization import fp8_utils as fp8_utils_module

    if getattr(fp8_utils_module, "_ora_sm120_fp8_dispatch_installed", False):
        _ACTIVE_DISPATCHER = disp
        return True

    dual_pass = None
    if (env or disp._env or os.environ).get("ORA_FP8_DUAL_PASS") == "1":
        from ora_ora.kernels.fp8_fp16acc_sm120 import try_fp8_linear as dual_pass
    orig_apply = fp8_utils_module.apply_fp8_linear
    cap_fn = is_capturing_fn or _default_is_capturing

    if row_gemm_fn is None:
        try:
            from ora.inference.trtllm import fp8_weights as _fw
            row_gemm_fn = _fw.row_gemm
        except Exception:  # noqa: BLE001
            row_gemm_fn = None

    if splitk_w8a16_fn is None:
        for _mod_name in (
            "ora_ora.serving.splitk_w8a16_sm120",
        ):
            try:
                import importlib
                _m = importlib.import_module(_mod_name)
                splitk_w8a16_fn = getattr(_m, "splitk_w8a16_gemm", None)
                if splitk_w8a16_fn is not None:
                    break
            except Exception:  # noqa: BLE001
                continue

    if triton_scaled_mm_fn is None:
        triton_scaled_mm_fn = getattr(fp8_utils_module, "triton_scaled_mm", None)
        if triton_scaled_mm_fn is None:
            try:
                from sglang.srt.layers.quantization import fp8_utils as _fu
                triton_scaled_mm_fn = getattr(_fu, "triton_scaled_mm", None)
            except Exception:  # noqa: BLE001
                triton_scaled_mm_fn = None
    if torch_scaled_mm_fn is None:
        torch_scaled_mm_fn = getattr(torch, "_scaled_mm", None)
    if per_token_quant_fn is None:
        try:
            from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
            per_token_quant_fn = sglang_per_token_quant_fp8
        except Exception:  # noqa: BLE001
            per_token_quant_fn = None

    def _ora_sm120_apply_fp8_linear(
        input,
        weight,
        weight_scale,
        input_scale=None,
        *args,
        bias=None,
        **kw,
    ):
        # Only intercept standard BF16 dynamic rowwise FP8 linear (no bias, no static input_scale)
        if (
            disp.enabled
            and input_scale is None
            and bias is None
            and not args
            and not kw
            and input.ndim >= 2
            and input.dtype == torch.bfloat16
            and weight.ndim == 2
            and weight.dtype == torch.float8_e4m3fn
            and int(input.shape[-1]) == int(weight.shape[0])
            and weight_scale.dtype == torch.float32
            and weight_scale.numel() == weight.shape[1]
        ):
            if dual_pass is not None:
                out = dual_pass(input, weight.t(), weight_scale)
                if out is not None:
                    return out
            k, n = int(weight.shape[0]), int(weight.shape[1])
            m = int(input.numel() // k)
            is_cap = bool(cap_fn())
            backend, rule = disp.select_fp8_backend(
                m, n, k, is_capturing=is_cap, default_backend=disp.default_fp8_backend
            )
            if rule is not None:
                try:
                    x2d = input.reshape(-1, k)
                    ws_1d = weight_scale.reshape(-1).contiguous()
                    if backend == "splitk_w8a16_sm120" and splitk_w8a16_fn is not None:
                        w_nk = weight.t()
                        if w_nk.is_contiguous():
                            out = splitk_w8a16_fn(x2d, w_nk, ws_1d)
                            return out.reshape(*input.shape[:-1], n)
                        disp._stats["fp8_noncontig_miss"] += 1
                    elif backend == "ora_row_gemm_w8a16" and row_gemm_fn is not None:
                        # weight is [K, N] column-major view of [N, K] contiguous weight
                        w_nk = weight.t()
                        if w_nk.is_contiguous():
                            out = row_gemm_fn(x2d, w_nk, ws_1d)
                            return out.reshape(*input.shape[:-1], n)
                        disp._stats["fp8_noncontig_miss"] += 1
                    elif backend == "sglang_triton_scaled_mm" and triton_scaled_mm_fn is not None and per_token_quant_fn is not None:
                        q, s = per_token_quant_fn(x2d)
                        out = triton_scaled_mm_fn(q, weight, s, ws_1d, torch.bfloat16)
                        return out.reshape(*input.shape[:-1], n)
                    elif backend == "torch_scaled_mm" and torch_scaled_mm_fn is not None and per_token_quant_fn is not None:
                        q, s = per_token_quant_fn(x2d)
                        out = torch_scaled_mm_fn(q, weight, scale_a=s, scale_b=ws_1d.view(1, -1), out_dtype=torch.bfloat16)
                        return out.reshape(*input.shape[:-1], n)
                except Exception as exc:  # noqa: BLE001
                    disp._stats["fallback_errors"] += 1
                    logger.warning(
                        "sm120_static_dispatch FP8 fallback on %s (M=%d,N=%d,K=%d): %s",
                        rule.rule_id, m, n, k, exc,
                    )
        return orig_apply(input, weight, weight_scale, input_scale, *args, bias=bias, **kw)

    fp8_utils_module._ora_sm120_orig_apply_fp8_linear = orig_apply
    fp8_utils_module.apply_fp8_linear = _ora_sm120_apply_fp8_linear
    fp8_utils_module._ora_sm120_fp8_dispatch_installed = True
    fp8_utils_module._ora_sm120_fp8_dispatcher = disp
    _ACTIVE_DISPATCHER = disp
    logger.info(
        "Installed Ora sm_120a FP8 rowwise static dispatch (%d rules from %s).",
        len(disp.fp8_rules), disp.config_path,
    )
    return True


def uninstall_sglang_fp8_hook(fp8_utils_module: Any) -> bool:
    if not getattr(fp8_utils_module, "_ora_sm120_fp8_dispatch_installed", False):
        return False
    fp8_utils_module.apply_fp8_linear = fp8_utils_module._ora_sm120_orig_apply_fp8_linear
    delattr(fp8_utils_module, "_ora_sm120_orig_apply_fp8_linear")
    fp8_utils_module._ora_sm120_fp8_dispatch_installed = False
    return True
