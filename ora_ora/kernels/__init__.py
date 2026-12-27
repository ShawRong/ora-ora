# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM120 inference kernels. Prepare weights and warm up before graph capture."""

from typing import Any


def _require_sm120(x: Any) -> None:
    if not x.is_cuda:
        raise ValueError("Expected a CUDA tensor on SM120")
    import torch

    if torch.cuda.get_device_capability(x.device) != (12, 0):
        raise ValueError("Expected compute capability 12.0")


def _check(t: Any, device: Any, dtype: Any, size: int, alignment: int = 1) -> None:
    if (t.device != device or t.dtype != dtype or t.numel() != size
            or not t.is_contiguous() or t.data_ptr() % alignment):
        raise ValueError(f"Expected {size} contiguous {dtype} elements on {device}, alignment {alignment}")


_MODULE_EXPORTS: dict[str, str] = {
    "HybridFP8VisionSM120": "vit_fp8_sm120",
    "install_hybrid_fp8_vision": "vit_fp8_sm120",
    "VitW16A16SM120Engine": "vit_w16a16_sm120",
    "vit_h16816_gemm": "vit_w16a16_sm120",
    "vit_fa_d72_fp16": "vit_w16a16_sm120",
    "vit_fused_qk_rope_inplace": "vit_w16a16_sm120",
    "vit_fused_add_ln_d1152": "vit_w16a16_sm120",
    "FusedNormQuantNVFP4SM120": "fused_norm_nvfp4_sm120",
    "DualPassFP8LinearSM120": "fp8_fp16acc_sm120",
    "SingleGemmThreeTermNVFP4SM120": "fp8_fp16acc_sm120",
    "try_fp8_linear": "fp8_fp16acc_sm120",
    "w4a4_decode_mm_fp4_sm120": "w4a4_decode_sm120",
    "w4a4_prefill_sm120": "w4a4_prefill_sm120",
    "prepare_w4a4_prefill_sm120": "w4a4_prefill_sm120",
    "w8a16_decode_sm120": "w8a16_decode_sm120",
    "w8a16_dual_proj_sm120": "w8a16_decode_sm120",
    "w8a16_prefill_linear_sm120": "w8a16_prefill_sm120",
    "preallocate_w8a16_prefill_buffers": "w8a16_prefill_sm120",
    "gdn_decode_sm120": "gdn_sm120",
    "gdn_prefill_sm120": "gdn_sm120",
    "preallocate_gdn_sm120": "gdn_sm120",
    "per_token_quant_fp8_fp16safe": "w8a8_prefill_fp16acc_sm120",
    "w8a8_gemm_fp16acc_sm120": "w8a8_prefill_fp16acc_sm120",
    "w8a8_prefill_linear_fp16acc": "w8a8_prefill_fp16acc_sm120",
    "fused_silu_mul_nvfp4_quant_sm120": "wave3_epilogue_norm_sm120",
    "fused_silu_mul_dual_fp4_sm120": "wave3_epilogue_norm_sm120",
    "fused_add_rmsnorm_quant_sm120": "wave3_epilogue_norm_sm120",
    "preallocate_wave3_epilogue_sm120": "wave3_epilogue_norm_sm120",
    "fused_qknorm_mrope_kvappend_sm120": "attn_sm120",
    "attn_decode_sm120": "attn_sm120",
    "attn_prefill_sm120": "attn_sm120",
    "attn_sm120_forward": "attn_sm120",
    "preallocate_attn_sm120": "attn_sm120",
}


def __getattr__(name: str) -> Any:
    from importlib import import_module

    module = _MODULE_EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    mod = import_module(f".{module}", __name__)
    value = getattr(mod, name)
    globals()[name] = value
    # Prevent submodule binding (e.g. ora_ora.kernels.w4a4_prefill_sm120) from shadowing
    # a same-named exported function when a sibling symbol is imported first.
    if module in _MODULE_EXPORTS and module != name:
        globals()[module] = getattr(mod, module)
    return value


__all__ = list(_MODULE_EXPORTS.keys())
