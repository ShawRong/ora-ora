# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Internal CUDA implementation for SM120 Strict-W16A16 27-layer ViT kernel suite.

Strictly W16A16 (16-bit weights & activations; ZERO FP8/FP4 quantization).
Provides:
  - Flagship `w16a16_v4`: SM120 Warp-Specialized TMA h16816 GEMMs (with periodic
    K-tile FP32 promotion + fused Bias/GELU epilogues + coalesced FP16 Split-K
    fused directly into exact 2-pass Add+Bias+LayerNorm), Vec2 in-place QK RoPE,
    and custom SM120 D=72 Vision FlashAttention (`vit_fa_d72_fp16`).
  - Pure BF16 `bf16_v1`: 100% BF16 GEMMs + SM120 CUDA Add+LN, Vec2 RoPE, GELU.
  - Standalone validated primitives with per-(device, stream) workspaces (multi-stream safe).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

_DIR = Path(__file__).resolve().parent
_CU_PATH = _DIR / "vit_w16a16_sm120.cu"

_LIB = None
_LIB_LOCK = threading.Lock()
_WORKSPACES: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_WS_LOCK = threading.Lock()


def _find_nvcc() -> str:
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        cand = os.path.join(cuda_home, "bin", "nvcc")
        if os.path.isfile(cand):
            return cand
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in ("/usr/local/cuda-13.0/bin/nvcc", "/usr/local/cuda/bin/nvcc"):
        if os.path.isfile(cand):
            return cand
    raise RuntimeError("SM120a requires nvcc. Set CUDA_HOME or add nvcc to PATH")


def _cache_so_path() -> Path:
    src_hash = hashlib.sha256(_CU_PATH.read_bytes()).hexdigest()[:12]
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")))
    return cache_root / "ora_ora" / "vit_w16a16_sm120" / f"libvit_w16a16_sm120_{src_hash}.so"


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        if not _CU_PATH.is_file():
            raise FileNotFoundError(f"Missing CUDA kernel source: {_CU_PATH}")
        target_so = _cache_so_path()
        if not target_so.is_file():
            target_so.parent.mkdir(parents=True, exist_ok=True)
            tmp_so = target_so.with_suffix(f".so.tmp.{os.getpid()}")
            nvcc = _find_nvcc()
            cmd = [
                nvcc, "-O3", "-arch=sm_120a", "-std=c++20",
                "--shared", "-Xcompiler", "-fPIC",
                "-o", str(tmp_so), str(_CU_PATH), "-lcuda",
            ]
            subprocess.run(cmd, check=True)
            os.replace(tmp_so, target_so)

        lib = ctypes.CDLL(str(target_so))
        lib.vit_h16816_gemm.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        lib.vit_h16816_gemm.restype = ctypes.c_int

        lib.vit_h16816_splitk_f16.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        lib.vit_h16816_splitk_f16.restype = ctypes.c_int

        lib.vit_fused_splitk_add_ln_d1152.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.vit_fused_splitk_add_ln_d1152.restype = ctypes.c_int

        lib.vit_fused_qk_rope_inplace.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.vit_fused_qk_rope_inplace.restype = ctypes.c_int

        lib.vit_fused_gelu_inplace.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.vit_fused_gelu_inplace.restype = ctypes.c_int

        lib.vit_fa_d72_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.vit_fa_d72_fp16.restype = ctypes.c_int

        lib.vit_sm_clock_probe.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.vit_sm_clock_probe.restype = None

        _LIB = lib
        return lib


def _get_stream_ws(device: torch.device, stream_ptr: int, min_elems: int) -> torch.Tensor:
    key = (device.index if device.index is not None else torch.cuda.current_device(), stream_ptr)
    with _WS_LOCK:
        pair = _WORKSPACES.get(key)
        if pair is None or pair[0].numel() < min_elems:
            ws = torch.empty((max(min_elems, 3 * 3192 * 1152),), device=device, dtype=torch.float16)
            ws2 = torch.empty((2 * 798 * 4608,), device=device, dtype=torch.float16)
            _WORKSPACES[key] = (ws, ws2)
            return ws
        return pair[0]


def vit_h16816_gemm(
    a: torch.Tensor,
    b_nk: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    epilogue: str = "bias",
    cfg_id: int = 2,
    split_k: int = 1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Strict W16A16 (IEEE FP16) SM120 TMA h16816 GEMM: out = epi(a @ b_nk.T + bias)."""
    if not (a.is_cuda and b_nk.is_cuda):
        raise ValueError("a and b_nk must be CUDA tensors")
    if a.device != b_nk.device:
        raise ValueError(f"Device mismatch: a={a.device}, b_nk={b_nk.device}")
    if a.dtype != torch.float16 or b_nk.dtype != torch.float16:
        raise ValueError(f"Expected float16 tensors, got a={a.dtype}, b_nk={b_nk.dtype}")
    if a.ndim < 2 or b_nk.ndim != 2:
        raise ValueError(f"Expected a.ndim>=2 and b_nk.ndim==2, got {a.shape}, {b_nk.shape}")
    if not a.is_contiguous() or not b_nk.is_contiguous():
        raise ValueError("a and b_nk must be contiguous")

    lead = a.shape[:-1]
    k = a.shape[-1]
    n, bk = b_nk.shape
    if k != bk:
        raise ValueError(f"K mismatch: a={k}, b_nk={bk}")
    m = 1
    for _d in lead:
        m *= _d

    epi_map = {"none": 0, "bias": 1, "gelu_tanh": 2, "gelu_erf": 3}
    if epilogue not in epi_map:
        raise ValueError(f"Unknown epilogue: {epilogue}")
    epi_mode = epi_map[epilogue]
    if epi_mode > 0:
        if bias is None:
            raise ValueError(f"bias required for epilogue={epilogue}")
        if not bias.is_cuda or bias.device != a.device or bias.dtype != torch.float16 or not bias.is_contiguous() or bias.shape != (n,):
            raise ValueError(f"Invalid bias: shape={bias.shape}, dtype={bias.dtype}, device={bias.device}")

    if out is not None:
        if tuple(out.shape) != (*lead, n) or out.dtype != torch.float16 or out.device != a.device or not out.is_contiguous():
            raise ValueError(f"Invalid out tensor: shape={out.shape}, expected={(*lead, n)}")
        y = out
    else:
        y = torch.empty((*lead, n), device=a.device, dtype=torch.float16)

    if m == 0 or n == 0:
        return y
    if k == 0:
        y.zero_()
        if epi_mode == 1 and bias is not None:
            y.add_(bias)
        elif epi_mode == 2 and bias is not None:
            y.copy_(F.gelu(bias.float(), approximate="tanh").to(torch.float16).expand_as(y))
        elif epi_mode == 3 and bias is not None:
            y.copy_(F.gelu(bias.float()).to(torch.float16).expand_as(y))
        return y

    if (k % 8 != 0) or (n % 8 != 0) or (a.data_ptr() % 16 != 0) or (b_nk.data_ptr() % 16 != 0):
        res = F.linear(a.reshape(m, k).float(), b_nk.float(), bias.float() if (epi_mode > 0 and bias is not None) else None)
        if epi_mode == 2:
            res = F.gelu(res, approximate="tanh")
        elif epi_mode == 3:
            res = F.gelu(res)
        y.reshape(m, n).copy_(res.to(torch.float16))
        return y

    lib = get_lib()
    st = torch.cuda.current_stream(a.device).cuda_stream
    b_ptr = bias.data_ptr() if (epi_mode > 0 and bias is not None) else 0
    if split_k > 1 and (k >= split_k * 64):
        ws = _get_stream_ws(a.device, st, split_k * m * n)
        rc = lib.vit_h16816_splitk_f16(
            a.data_ptr(), b_nk.data_ptr(), b_ptr, y.data_ptr(), ws.data_ptr(),
            m, n, k, int(split_k), int(cfg_id), epi_mode, 1, st,
        )
    else:
        rc = lib.vit_h16816_gemm(
            a.data_ptr(), b_nk.data_ptr(), b_ptr, y.data_ptr(),
            m, n, k, int(cfg_id), epi_mode, st,
        )
    if rc != 0:
        raise RuntimeError(f"vit_h16816_gemm failed with rc={rc}")
    return y


def vit_fa_d72_fp16(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    softmax_scale: float,
    *,
    qk_fp16_acc: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SM120 custom non-causal Vision FlashAttention for exact head_dim=72, H=16 (FP16)."""
    if not (qkv.is_cuda and cu_seqlens.is_cuda) or qkv.device != cu_seqlens.device:
        raise ValueError("qkv and cu_seqlens must be on the same CUDA device")
    if qkv.dtype != torch.float16 or not qkv.is_contiguous():
        raise ValueError("qkv must be contiguous float16")
    if cu_seqlens.dtype != torch.int32 or cu_seqlens.ndim != 1 or not cu_seqlens.is_contiguous() or cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must be 1D contiguous int32 with len >= 2")
    if qkv.numel() % 3456 != 0:
        raise ValueError(f"qkv numel must be divisible by 3456 (48*72), got {qkv.shape}")
    total_n = qkv.numel() // 3456
    bsz = int(cu_seqlens.numel() - 1)
    if out is not None:
        if out.shape != (total_n, 16, 72) or out.dtype != torch.float16 or out.device != qkv.device or not out.is_contiguous():
            raise ValueError(f"Invalid out tensor: {out.shape}")
        y = out
    else:
        y = torch.empty((total_n, 16, 72), device=qkv.device, dtype=torch.float16)
    if total_n == 0 or max_seqlen <= 0 or bsz <= 0:
        return y
    lib = get_lib()
    st = torch.cuda.current_stream(qkv.device).cuda_stream
    rc = lib.vit_fa_d72_fp16(
        qkv.data_ptr(), cu_seqlens.data_ptr(), y.data_ptr(),
        bsz, int(max_seqlen), float(softmax_scale), 1 if qk_fp16_acc else 0, st,
    )
    if rc != 0:
        raise RuntimeError(f"vit_fa_d72_fp16 failed with rc={rc}")
    return y


def vit_fused_qk_rope_inplace(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """In-place Vec2 Vision RoPE on qkv [N, 3456] (or [N, 48, 72]), BF16 or FP16."""
    if not (qkv.is_cuda and cos.is_cuda and sin.is_cuda):
        raise ValueError("qkv, cos, sin must be CUDA tensors")
    if qkv.device != cos.device or qkv.device != sin.device:
        raise ValueError("Device mismatch")
    if qkv.dtype not in (torch.float16, torch.bfloat16) or not qkv.is_contiguous():
        raise ValueError("qkv must be contiguous float16 or bfloat16")
    if qkv.numel() % 3456 != 0:
        raise ValueError("qkv numel must be divisible by 3456")
    n = qkv.numel() // 3456
    if cos.shape != (n, 36) or sin.shape != (n, 36) or cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise ValueError(f"cos/sin must be float32 ({n}, 36)")
    if not (cos.is_contiguous() and sin.is_contiguous()):
        raise ValueError("cos/sin must be contiguous")
    if n == 0:
        return qkv
    lib = get_lib()
    st = torch.cuda.current_stream(qkv.device).cuda_stream
    is_bf16 = 1 if qkv.dtype == torch.bfloat16 else 0
    lib.vit_fused_qk_rope_inplace(qkv.data_ptr(), cos.data_ptr(), sin.data_ptr(), n, is_bf16, st)
    return qkv


def vit_fused_add_ln_d1152(
    x: torch.Tensor,
    delta: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    w_f32: torch.Tensor,
    b_f32: torch.Tensor,
    eps: float = 1e-6,
    *,
    split_k: int = 1,
    update_x_inplace: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact 2-pass register-resident Fused [Split-K 1..3 / Delta + Bias + Residual X] + LayerNorm (D=1152)."""
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16) or not x.is_contiguous():
        raise ValueError("x must be contiguous CUDA float16/bfloat16")
    if x.numel() % 1152 != 0:
        raise ValueError("x numel must be divisible by 1152")
    m = x.numel() // 1152
    if w_f32.shape != (1152,) or b_f32.shape != (1152,) or w_f32.dtype != torch.float32 or b_f32.dtype != torch.float32:
        raise ValueError("w_f32 and b_f32 must be float32 (1152,)")
    if w_f32.device != x.device or b_f32.device != x.device:
        raise ValueError("Device mismatch for LN params")
    if out is None:
        y = torch.empty_like(x)
    else:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device or not out.is_contiguous():
            raise ValueError("Invalid out tensor")
        y = out
    if m == 0:
        return y
    sk = 0 if delta is None else int(split_k)
    if delta is not None:
        if sk not in (1, 2, 3):
            raise ValueError(f"split_k must be 1, 2, or 3, got {sk}")
        if delta.device != x.device or delta.dtype != x.dtype or not delta.is_contiguous():
            raise ValueError("Invalid delta tensor")
        if delta.numel() < sk * m * 1152:
            raise ValueError("delta too small for split_k")
    if bias is not None:
        if bias.device != x.device or bias.dtype != x.dtype or not bias.is_contiguous() or bias.shape != (1152,):
            raise ValueError("Invalid bias tensor")
    lib = get_lib()
    st = torch.cuda.current_stream(x.device).cuda_stream
    is_bf16 = 1 if x.dtype == torch.bfloat16 else 0
    lib.vit_fused_splitk_add_ln_d1152(
        x.data_ptr(),
        delta.data_ptr() if delta is not None else 0,
        bias.data_ptr() if bias is not None else 0,
        w_f32.data_ptr(), b_f32.data_ptr(), y.data_ptr(),
        m, float(eps), sk, 1 if bias is not None else 0, 1 if update_x_inplace else 0, is_bf16, st,
    )
    return y


class VitW16A16SM120Engine:
    """Zero-allocation, single-CUDA-Graph-capturable strict-W16A16 27-layer Qwen3.5 ViT engine."""

    def __init__(self, model, grid, mode: str = "w16a16_v4", *, qk_fp16_acc: bool = True):
        if mode not in ("w16a16_v4", "w16a16_v3", "w16a16_v2", "bf16_v1"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.qk_fp16_acc = qk_fp16_acc
        self.lib = get_lib()
        self.device = model.device
        self.dtype = torch.bfloat16 if mode == "bf16_v1" else torch.float16
        self.is_bf16 = 1 if self.dtype == torch.bfloat16 else 0

        from sglang.srt.models.qwen3_vl import prepare_vision_attention_metadata

        pos = (
            model.fast_pos_embed_interpolate_vectorized
            if model._use_vectorized_pos_embed(len(grid))
            else model.fast_pos_embed_interpolate_from_list
        )(grid)
        cos, sin = model.rot_pos_emb(grid)
        self.pos = pos.to(self.dtype).contiguous()
        self.cos = cos.float().contiguous()
        self.sin = sin.float().contiguous()
        seqlens = [h * w for t, h, w in grid for _ in range(t)]
        self.num_tokens = int(sum(seqlens))
        self.num_imgs = len(seqlens)
        self.max_seqlen = max(seqlens)
        self.cu = torch.tensor([0] + seqlens, device=self.device, dtype=torch.int32).cumsum(0, dtype=torch.int32).contiguous()
        self.meta = prepare_vision_attention_metadata(self.cu, device=self.device)
        self.merged_tokens = self.num_tokens // 4

        self.pe_w = model.patch_embed.proj.weight.detach().reshape(1152, 1536).to(self.dtype).contiguous()
        self.pe_b = model.patch_embed.proj.bias.detach().to(self.dtype).contiguous()

        self.blocks = []
        for blk in model.blocks:
            self.blocks.append({
                "n1w": blk.norm1.weight.detach().float().contiguous(),
                "n1b": blk.norm1.bias.detach().float().contiguous(),
                "n1e": float(blk.norm1.eps),
                "wq": blk.attn.qkv_proj.weight.detach().to(self.dtype).contiguous(),
                "bq": blk.attn.qkv_proj.bias.detach().to(self.dtype).contiguous(),
                "wp": blk.attn.proj.weight.detach().to(self.dtype).contiguous(),
                "bp": blk.attn.proj.bias.detach().to(self.dtype).contiguous(),
                "n2w": blk.norm2.weight.detach().float().contiguous(),
                "n2b": blk.norm2.bias.detach().float().contiguous(),
                "n2e": float(blk.norm2.eps),
                "w1": blk.mlp.linear_fc1.weight.detach().to(self.dtype).contiguous(),
                "b1": blk.mlp.linear_fc1.bias.detach().to(self.dtype).contiguous(),
                "w2": blk.mlp.linear_fc2.weight.detach().to(self.dtype).contiguous(),
                "b2": blk.mlp.linear_fc2.bias.detach().to(self.dtype).contiguous(),
                "backend": blk.attn.qkv_backend,
                "scale": float(blk.attn.softmax_scale) if blk.attn.softmax_scale is not None else (72.0 ** -0.5),
            })

        self.mn_w = model.merger.norm.weight.detach().float().contiguous()
        self.mn_b = model.merger.norm.bias.detach().float().contiguous()
        self.mn_e = float(model.merger.norm.eps)
        self.m1_w = model.merger.linear_fc1.weight.detach().to(self.dtype).contiguous()
        self.m1_b = model.merger.linear_fc1.bias.detach().to(self.dtype).contiguous()
        self.m2_w = model.merger.linear_fc2.weight.detach().to(self.dtype).contiguous()
        self.m2_b = model.merger.linear_fc2.bias.detach().to(self.dtype).contiguous()

        N = self.num_tokens
        M = self.merged_tokens
        dt = self.dtype
        self.x_act = torch.empty((N, 1152), device=self.device, dtype=dt)
        self.norm_buf = torch.empty((N, 1152), device=self.device, dtype=dt)
        self.qkv_buf = torch.empty((N, 3456), device=self.device, dtype=dt)
        self.attn_buf = torch.empty((N, 16, 72), device=self.device, dtype=dt)
        self.h1_buf = torch.empty((N, 4304), device=self.device, dtype=dt)
        self.ws_sk = torch.empty((3, N, 1152), device=self.device, dtype=dt)
        self.ws_m = torch.empty((2, M, 4608), device=self.device, dtype=dt)
        self.m_norm_buf = torch.empty((N, 1152), device=self.device, dtype=dt)
        self.mh_buf = torch.empty((M, 4608), device=self.device, dtype=dt)
        self.out_h = torch.empty((M, 4096), device=self.device, dtype=dt)
        self.out_bf16 = torch.empty((M, 4096), device=self.device, dtype=torch.bfloat16)

    def forward_entry(self, x_in: torch.Tensor) -> None:
        s = torch.cuda.current_stream(self.device).cuda_stream
        N = self.num_tokens
        if self.mode in ("w16a16_v4", "w16a16_v3"):
            xin = x_in.to(torch.float16)
            self.lib.vit_h16816_gemm(xin.data_ptr(), self.pe_w.data_ptr(), self.pe_b.data_ptr(), self.x_act.data_ptr(), N, 1152, 1536, 0, 1, s)
        else:
            prev = torch.backends.cuda.matmul.allow_fp16_accumulation
            torch.backends.cuda.matmul.allow_fp16_accumulation = (self.mode == "w16a16_v2")
            try:
                xin = x_in if self.is_bf16 else x_in.to(torch.float16)
                self.x_act.copy_(F.linear(xin, self.pe_w, self.pe_b))
            finally:
                torch.backends.cuda.matmul.allow_fp16_accumulation = prev
        b0 = self.blocks[0]
        self.lib.vit_fused_splitk_add_ln_d1152(
            self.x_act.data_ptr(), self.pos.data_ptr(), 0,
            b0["n1w"].data_ptr(), b0["n1b"].data_ptr(), self.norm_buf.data_ptr(),
            N, b0["n1e"], 1, 0, 1, self.is_bf16, s,
        )

    def forward_block(self, i: int) -> None:
        s = torch.cuda.current_stream(self.device).cuda_stream
        N = self.num_tokens
        blk = self.blocks[i]
        if self.mode in ("w16a16_v4", "w16a16_v3"):
            if i > 0:
                pb2 = self.blocks[i - 1]["b2"]
                self.lib.vit_fused_splitk_add_ln_d1152(
                    self.x_act.data_ptr(), self.ws_sk.data_ptr(), pb2.data_ptr(),
                    blk["n1w"].data_ptr(), blk["n1b"].data_ptr(), self.norm_buf.data_ptr(),
                    N, blk["n1e"], 3, 1, 1, 0, s,
                )
            self.lib.vit_h16816_gemm(self.norm_buf.data_ptr(), blk["wq"].data_ptr(), blk["bq"].data_ptr(), self.qkv_buf.data_ptr(), N, 3456, 1152, 0, 1, s)
            self.lib.vit_fused_qk_rope_inplace(self.qkv_buf.data_ptr(), self.cos.data_ptr(), self.sin.data_ptr(), N, 0, s)
            if self.mode == "w16a16_v4":
                self.lib.vit_fa_d72_fp16(
                    self.qkv_buf.data_ptr(), self.cu.data_ptr(), self.attn_buf.data_ptr(),
                    self.num_imgs, self.max_seqlen, blk["scale"], 1 if self.qk_fp16_acc else 0, s,
                )
                attn_ptr = self.attn_buf.data_ptr()
            else:
                qv = self.qkv_buf.view(N, 48, 72)
                a = blk["backend"](qv[:, :16], qv[:, 16:32], qv[:, 32:], self.cu, 1, N, softmax_scale=blk["scale"], forward_metadata=self.meta)
                attn_ptr = a.data_ptr()
            self.lib.vit_h16816_splitk_f16(attn_ptr, blk["wp"].data_ptr(), 0, 0, self.ws_sk.data_ptr(), N, 1152, 1152, 3, 0, 0, 0, s)
            self.lib.vit_fused_splitk_add_ln_d1152(
                self.x_act.data_ptr(), self.ws_sk.data_ptr(), blk["bp"].data_ptr(),
                blk["n2w"].data_ptr(), blk["n2b"].data_ptr(), self.norm_buf.data_ptr(),
                N, blk["n2e"], 3, 1, 1, 0, s,
            )
            self.lib.vit_h16816_gemm(self.norm_buf.data_ptr(), blk["w1"].data_ptr(), blk["b1"].data_ptr(), self.h1_buf.data_ptr(), N, 4304, 1152, 0, 2, s)
            self.lib.vit_h16816_splitk_f16(self.h1_buf.data_ptr(), blk["w2"].data_ptr(), 0, 0, self.ws_sk.data_ptr(), N, 1152, 4304, 3, 2, 0, 0, s)
        else:
            prev = torch.backends.cuda.matmul.allow_fp16_accumulation
            torch.backends.cuda.matmul.allow_fp16_accumulation = (self.mode == "w16a16_v2")
            try:
                if i > 0:
                    self.lib.vit_fused_splitk_add_ln_d1152(
                        self.x_act.data_ptr(), self.ws_sk[0].data_ptr(), 0,
                        blk["n1w"].data_ptr(), blk["n1b"].data_ptr(), self.norm_buf.data_ptr(),
                        N, blk["n1e"], 1, 0, 1, self.is_bf16, s,
                    )
                qkv = F.linear(self.norm_buf, blk["wq"], blk["bq"])
                self.lib.vit_fused_qk_rope_inplace(qkv.data_ptr(), self.cos.data_ptr(), self.sin.data_ptr(), N, self.is_bf16, s)
                qv = qkv.view(N, 48, 72)
                a = blk["backend"](qv[:, :16], qv[:, 16:32], qv[:, 32:], self.cu, 1, N, softmax_scale=blk["scale"], forward_metadata=self.meta)
                p = F.linear(a.view(N, 1152), blk["wp"], blk["bp"])
                self.lib.vit_fused_splitk_add_ln_d1152(
                    self.x_act.data_ptr(), p.data_ptr(), 0,
                    blk["n2w"].data_ptr(), blk["n2b"].data_ptr(), self.norm_buf.data_ptr(),
                    N, blk["n2e"], 1, 0, 1, self.is_bf16, s,
                )
                h1 = F.linear(self.norm_buf, blk["w1"], blk["b1"])
                self.lib.vit_fused_gelu_inplace(h1.data_ptr(), h1.numel(), 0, self.is_bf16, s)
                d = F.linear(h1, blk["w2"], blk["b2"])
                self.ws_sk[0].copy_(d)
            finally:
                torch.backends.cuda.matmul.allow_fp16_accumulation = prev

    def forward_merger(self) -> torch.Tensor:
        s = torch.cuda.current_stream(self.device).cuda_stream
        N = self.num_tokens
        M = self.merged_tokens
        if self.mode in ("w16a16_v4", "w16a16_v3"):
            pb2 = self.blocks[-1]["b2"]
            self.lib.vit_fused_splitk_add_ln_d1152(
                self.x_act.data_ptr(), self.ws_sk.data_ptr(), pb2.data_ptr(),
                self.mn_w.data_ptr(), self.mn_b.data_ptr(), self.m_norm_buf.data_ptr(),
                N, self.mn_e, 3, 1, 0, 0, s,
            )
            prev = torch.backends.cuda.matmul.allow_fp16_accumulation
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
            try:
                mh = F.linear(self.m_norm_buf.view(M, 4608), self.m1_w, self.m1_b)
                self.lib.vit_fused_gelu_inplace(mh.data_ptr(), mh.numel(), 1, 0, s)
                self.out_h.copy_(F.linear(mh, self.m2_w, self.m2_b))
            finally:
                torch.backends.cuda.matmul.allow_fp16_accumulation = prev
            self.out_bf16.copy_(self.out_h)
            return self.out_bf16
        prev = torch.backends.cuda.matmul.allow_fp16_accumulation
        torch.backends.cuda.matmul.allow_fp16_accumulation = (self.mode == "w16a16_v2")
        try:
            self.lib.vit_fused_splitk_add_ln_d1152(
                self.x_act.data_ptr(), self.ws_sk[0].data_ptr(), 0,
                self.mn_w.data_ptr(), self.mn_b.data_ptr(), self.m_norm_buf.data_ptr(),
                N, self.mn_e, 1, 0, 0, self.is_bf16, s,
            )
            mh = F.linear(self.m_norm_buf.view(M, 4608), self.m1_w, self.m1_b)
            self.lib.vit_fused_gelu_inplace(mh.data_ptr(), mh.numel(), 1, self.is_bf16, s)
            out = F.linear(mh, self.m2_w, self.m2_b)
            self.out_bf16.copy_(out)
            return self.out_bf16
        finally:
            torch.backends.cuda.matmul.allow_fp16_accumulation = prev

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        self.forward_entry(x_in)
        for i in range(len(self.blocks)):
            self.forward_block(i)
        return self.forward_merger()


VitSm120Engine = VitW16A16SM120Engine
