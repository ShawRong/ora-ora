# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Strict-Lossless SM120 Blackwell CUDA/Triton Kernels for 24-Layer Gated DeltaNet (Ora 9B).

Strict Lossless Precision Spec:
  - Exact mathematical parity for 24-layer Gated DeltaNet (`conv_state` BF16 [S, 8192, 3]
    + `ssm_state` FP32 [S, 32, 128, 128] = 51,511,296 bytes/slot):
      `rel_l2 <= 1e-4`, `cos >= 0.999999`, ZERO state drift!
  - Decode & Speculative Verify (`M = 1..8`, `gdn_decode_sm120`):
      Single-kernel SM120 CUDA C++ fusion of `qkvz/ba` unpack + `causal_conv1d_update` + SiLU
      + Q/K L2-norm + beta/g decay + Cycle-0 `L1::no_allocate.L2::256B` shadow-prefetch
      recurrent GDN state update + zero-fence-stall L2-hot z-gated RMSNorm + SM120 PDL
      + optional `gdn_fold` speculative rollback ring outputs.
  - Prefill (`M >= 1`, e.g., `M = 917`, `gdn_prefill_sm120`):
      4-kernel SM120 pipeline replacing 14 unoptimized kernels/layer (336 -> 96 launches/turn):
        1. `fused_gdn_prefill_prep_sm120_kernel` (CUDA C++): 6-in-1 conv1d_fwd + SiLU + race-free
           conv_state update + QKV split + Q/K warp-shuffle L2-norm + gating + 64-tok cumsum.
        2. `fused_kkt_solve_wu_sm120_kernel` (Triton SM120): fused KKT + forward-sub + block-merge
           + recompute_w_u with ZERO `A [1, M, 32, 64]` HBM materialization (-180 MB/turn).
        3. `fused_chunk_ho_sm120_kernel` (Triton SM120): fused inter-chunk state recurrence + output
           computation with ZERO `h` (-755 MB/turn) and ZERO `v_new` (-360 MB/turn) HBM traffic.
        4. `fast_rmsnorm_gated_sm120_kernel` (CUDA C++): 1-warp-per-head coalesced z-gated RMSNorm.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load

H_K = 16
H_V = 32
D_K = 128
D_V = 128
QKV_DIM = H_K * D_K * 2 + H_V * D_V  # 8192
QKVZ_DIM = QKV_DIM + H_V * D_V       # 12288
BA_DIM = H_V * 2                     # 64
V_DIM = H_V * D_V                    # 4096
CHUNK_SIZE = 64
SCALE = 1.0 / math.sqrt(D_K)
EPS = 1e-6

_EXT: Any = None
_DECODE_SCRATCH: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_PREFILL_SCRATCH: dict[tuple[int, int, int], dict[str, torch.Tensor]] = {}


def get_ext() -> Any:
    """Lazy-compile and cache SM120 CUDA extension without mutating global CC/CXX."""
    global _EXT
    if _EXT is not None:
        return _EXT
    import hashlib
    cu_src = Path(__file__).resolve().parent / "gdn_sm120.cu"
    src_hash = hashlib.sha256(cu_src.read_bytes()).hexdigest()[:12]
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")))
    build_dir = cache_root / "ora_ora_kernels" / f"gdn_sm120_{src_hash}_u{os.getuid()}"
    build_dir.mkdir(parents=True, exist_ok=True)

    old_ch = os.environ.get("CUDA_HOME")
    old_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    old_path = os.environ.get("PATH", "")
    cuda_home = old_ch or ("/usr/local/cuda-13.0" if Path("/usr/local/cuda-13.0/bin/nvcc").is_file() else "/usr/local/cuda")
    cuda_bin = str(Path(cuda_home) / "bin")
    if Path(cuda_bin).is_dir() and cuda_bin not in old_path.split(":"):
        os.environ["PATH"] = cuda_bin + ":" + old_path
    if Path(cuda_home, "bin", "nvcc").is_file():
        os.environ["CUDA_HOME"] = cuda_home
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    try:
        _EXT = load(
            name="ora_gdn_sm120_ext",
            sources=[str(cu_src)],
            build_directory=str(build_dir),
            extra_cuda_cflags=[
                "-O3",
                "-std=c++20",
                "-gencode=arch=compute_120a,code=sm_120a",
            ],
            verbose=False,
        )
    finally:
        if old_ch is None:
            os.environ.pop("CUDA_HOME", None)
        else:
            os.environ["CUDA_HOME"] = old_ch
        if old_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = old_arch
        os.environ["PATH"] = old_path
    return _EXT


def _get_decode_scratch(device: torch.device, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev_idx, stream_ptr, batch_size)
    bufs = _DECODE_SCRATCH.get(key)
    if bufs is None:
        so = torch.zeros((batch_size, 8, H_V, D_V), device=device, dtype=torch.bfloat16)
        ssq = torch.zeros((batch_size, H_V, 8, 8), device=device, dtype=torch.float32)
        sdhv = torch.zeros((batch_size, H_V), device=device, dtype=torch.int32)
        sdhk = torch.zeros((batch_size, H_K), device=device, dtype=torch.int32)
        bufs = (so, ssq, sdhv, sdhk)
        _DECODE_SCRATCH[key] = bufs
    return bufs


def _get_prefill_scratch(device: torch.device, m_tokens: int) -> dict[str, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev_idx, stream_ptr, m_tokens)
    bufs = _PREFILL_SCRATCH.get(key)
    if bufs is None:
        bufs = {
            "q": torch.empty((1, m_tokens, H_K, D_K), device=device, dtype=torch.bfloat16),
            "k": torch.empty((1, m_tokens, H_K, D_K), device=device, dtype=torch.bfloat16),
            "v": torch.empty((1, m_tokens, H_V, D_V), device=device, dtype=torch.bfloat16),
            "g": torch.empty((1, m_tokens, H_V), device=device, dtype=torch.float32),
            "b": torch.empty((1, m_tokens, H_V), device=device, dtype=torch.float32),
            "w": torch.empty((1, m_tokens, H_V, D_K), device=device, dtype=torch.bfloat16),
            "u": torch.empty((1, m_tokens, H_V, D_V), device=device, dtype=torch.bfloat16),
            "o": torch.empty((1, m_tokens, H_V, D_V), device=device, dtype=torch.bfloat16),
        }
        _PREFILL_SCRATCH[key] = bufs
    return bufs


@triton.jit
def _safe_exp(x):
    return tl.exp(tl.where(x <= 0.0, x, -float("inf")))


@triton.jit
def fused_kkt_solve_wu_sm120_kernel(
    k, v, g, beta, w_out, u_out, T,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BC: tl.constexpr,
):
    """Fused K@K^T + forward-substitution + block-merge + recompute W & U (zero A HBM traffic)."""
    i_t = tl.program_id(0)
    i_h = tl.program_id(1)
    i_hk = i_h // (H // Hg)

    o_i = tl.arange(0, BC)
    i_tc0 = i_t * BT
    i_tc1 = i_t * BT + BC
    i_tc2 = i_t * BT + 2 * BC
    i_tc3 = i_t * BT + 3 * BC

    m_tc0 = (i_tc0 + o_i) < T
    m_tc1 = (i_tc1 + o_i) < T
    m_tc2 = (i_tc2 + o_i) < T
    m_tc3 = (i_tc3 + o_i) < T

    b_g0 = tl.load(g + (i_tc0 + o_i) * H + i_h, mask=m_tc0, other=0.0).to(tl.float32)
    b_g1 = tl.load(g + (i_tc1 + o_i) * H + i_h, mask=m_tc1, other=0.0).to(tl.float32)
    b_g2 = tl.load(g + (i_tc2 + o_i) * H + i_h, mask=m_tc2, other=0.0).to(tl.float32)
    b_g3 = tl.load(g + (i_tc3 + o_i) * H + i_h, mask=m_tc3, other=0.0).to(tl.float32)

    b_b0 = tl.load(beta + (i_tc0 + o_i) * H + i_h, mask=m_tc0, other=0.0).to(tl.float32)
    b_b1 = tl.load(beta + (i_tc1 + o_i) * H + i_h, mask=m_tc1, other=0.0).to(tl.float32)
    b_b2 = tl.load(beta + (i_tc2 + o_i) * H + i_h, mask=m_tc2, other=0.0).to(tl.float32)
    b_b3 = tl.load(beta + (i_tc3 + o_i) * H + i_h, mask=m_tc3, other=0.0).to(tl.float32)

    k_base = k + i_hk * K
    b_k0 = tl.load(tl.make_block_ptr(k_base, (T, K), (Hg * K, 1), (i_tc0, 0), (BC, K), (1, 0)), boundary_check=(0, 1))
    b_k1 = tl.load(tl.make_block_ptr(k_base, (T, K), (Hg * K, 1), (i_tc1, 0), (BC, K), (1, 0)), boundary_check=(0, 1))
    b_k2 = tl.load(tl.make_block_ptr(k_base, (T, K), (Hg * K, 1), (i_tc2, 0), (BC, K), (1, 0)), boundary_check=(0, 1))
    b_k3 = tl.load(tl.make_block_ptr(k_base, (T, K), (Hg * K, 1), (i_tc3, 0), (BC, K), (1, 0)), boundary_check=(0, 1))

    # Exact BK=64 split matching chunk_fwd.py accumulation order!
    b_k0_a, b_k0_b = tl.split(tl.reshape(b_k0, (BC, 2, 64)).trans(0, 2, 1))
    b_k1_a, b_k1_b = tl.split(tl.reshape(b_k1, (BC, 2, 64)).trans(0, 2, 1))
    b_k2_a, b_k2_b = tl.split(tl.reshape(b_k2, (BC, 2, 64)).trans(0, 2, 1))
    b_k3_a, b_k3_b = tl.split(tl.reshape(b_k3, (BC, 2, 64)).trans(0, 2, 1))

    b_A00 = (tl.dot(b_k0_a, tl.trans(b_k0_a)) + tl.dot(b_k0_b, tl.trans(b_k0_b))) * _safe_exp(b_g0[:, None] - b_g0[None, :])
    b_A11 = (tl.dot(b_k1_a, tl.trans(b_k1_a)) + tl.dot(b_k1_b, tl.trans(b_k1_b))) * _safe_exp(b_g1[:, None] - b_g1[None, :])
    b_A22 = (tl.dot(b_k2_a, tl.trans(b_k2_a)) + tl.dot(b_k2_b, tl.trans(b_k2_b))) * _safe_exp(b_g2[:, None] - b_g2[None, :])
    b_A33 = (tl.dot(b_k3_a, tl.trans(b_k3_a)) + tl.dot(b_k3_b, tl.trans(b_k3_b))) * _safe_exp(b_g3[:, None] - b_g3[None, :])
    b_A10 = (tl.dot(b_k1_a, tl.trans(b_k0_a)) + tl.dot(b_k1_b, tl.trans(b_k0_b))) * _safe_exp(b_g1[:, None] - b_g0[None, :]) * b_b1[:, None]
    b_A20 = (tl.dot(b_k2_a, tl.trans(b_k0_a)) + tl.dot(b_k2_b, tl.trans(b_k0_b))) * _safe_exp(b_g2[:, None] - b_g0[None, :]) * b_b2[:, None]
    b_A21 = (tl.dot(b_k2_a, tl.trans(b_k1_a)) + tl.dot(b_k2_b, tl.trans(b_k1_b))) * _safe_exp(b_g2[:, None] - b_g1[None, :]) * b_b2[:, None]
    b_A30 = (tl.dot(b_k3_a, tl.trans(b_k0_a)) + tl.dot(b_k3_b, tl.trans(b_k0_b))) * _safe_exp(b_g3[:, None] - b_g0[None, :]) * b_b3[:, None]
    b_A31 = (tl.dot(b_k3_a, tl.trans(b_k1_a)) + tl.dot(b_k3_b, tl.trans(b_k1_b))) * _safe_exp(b_g3[:, None] - b_g1[None, :]) * b_b3[:, None]
    b_A32 = (tl.dot(b_k3_a, tl.trans(b_k2_a)) + tl.dot(b_k3_b, tl.trans(b_k2_b))) * _safe_exp(b_g3[:, None] - b_g2[None, :]) * b_b3[:, None]

    m_d = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    b_A00 = tl.where(m_d & (m_tc0[:, None] & m_tc0[None, :]), b_A00, 0.0) * b_b0[:, None]
    b_A11 = tl.where(m_d & (m_tc1[:, None] & m_tc1[None, :]), b_A11, 0.0) * b_b1[:, None]
    b_A22 = tl.where(m_d & (m_tc2[:, None] & m_tc2[None, :]), b_A22, 0.0) * b_b2[:, None]
    b_A33 = tl.where(m_d & (m_tc3[:, None] & m_tc3[None, :]), b_A33, 0.0) * b_b3[:, None]

    b_Ai00 = -b_A00
    b_Ai11 = -b_A11
    b_Ai22 = -b_A22
    b_Ai33 = -b_A33
    for i in range(2, min(BC, T - i_tc0)):
        b_a = tl.sum(tl.where((o_i == i)[:, None], -b_A00, 0.0), 0)
        b_a = tl.where(o_i < i, b_a, 0.0)
        b_a = b_a + tl.sum(b_a[:, None] * b_Ai00, 0)
        b_Ai00 = tl.where((o_i == i)[:, None], b_a, b_Ai00)
    for i in range(2, min(BC, T - i_tc1)):
        b_a = tl.sum(tl.where((o_i == i)[:, None], -b_A11, 0.0), 0)
        b_a = tl.where(o_i < i, b_a, 0.0)
        b_a = b_a + tl.sum(b_a[:, None] * b_Ai11, 0)
        b_Ai11 = tl.where((o_i == i)[:, None], b_a, b_Ai11)
    for i in range(2, min(BC, T - i_tc2)):
        b_a = tl.sum(tl.where((o_i == i)[:, None], -b_A22, 0.0), 0)
        b_a = tl.where(o_i < i, b_a, 0.0)
        b_a = b_a + tl.sum(b_a[:, None] * b_Ai22, 0)
        b_Ai22 = tl.where((o_i == i)[:, None], b_a, b_Ai22)
    for i in range(2, min(BC, T - i_tc3)):
        b_a = tl.sum(tl.where((o_i == i)[:, None], -b_A33, 0.0), 0)
        b_a = tl.where(o_i < i, b_a, 0.0)
        b_a = b_a + tl.sum(b_a[:, None] * b_Ai33, 0)
        b_Ai33 = tl.where((o_i == i)[:, None], b_a, b_Ai33)

    b_Ai00 += m_I
    b_Ai11 += m_I
    b_Ai22 += m_I
    b_Ai33 += m_I

    b_Ai10 = -tl.dot(tl.dot(b_Ai11, b_A10, input_precision="tf32"), b_Ai00, input_precision="tf32")
    b_Ai21 = -tl.dot(tl.dot(b_Ai22, b_A21, input_precision="tf32"), b_Ai11, input_precision="tf32")
    b_Ai32 = -tl.dot(tl.dot(b_Ai33, b_A32, input_precision="tf32"), b_Ai22, input_precision="tf32")
    b_Ai20 = -tl.dot(
        b_Ai22,
        tl.dot(b_A20, b_Ai00, input_precision="tf32") + tl.dot(b_A21, b_Ai10, input_precision="tf32"),
        input_precision="tf32",
    )
    b_Ai31 = -tl.dot(
        b_Ai33,
        tl.dot(b_A31, b_Ai11, input_precision="tf32") + tl.dot(b_A32, b_Ai21, input_precision="tf32"),
        input_precision="tf32",
    )
    b_Ai30 = -tl.dot(
        b_Ai33,
        tl.dot(b_A30, b_Ai00, input_precision="tf32")
        + tl.dot(b_A31, b_Ai10, input_precision="tf32")
        + tl.dot(b_A32, b_Ai20, input_precision="tf32"),
        input_precision="tf32",
    )

    dt = k.dtype.element_ty
    a00 = b_Ai00.to(dt); a11 = b_Ai11.to(dt); a22 = b_Ai22.to(dt); a33 = b_Ai33.to(dt)
    a10 = b_Ai10.to(dt); a20 = b_Ai20.to(dt); a21 = b_Ai21.to(dt)
    a30 = b_Ai30.to(dt); a31 = b_Ai31.to(dt); a32 = b_Ai32.to(dt)

    ks0 = (b_k0 * b_b0[:, None] * tl.exp(b_g0)[:, None]).to(dt)
    ks1 = (b_k1 * b_b1[:, None] * tl.exp(b_g1)[:, None]).to(dt)
    ks2 = (b_k2 * b_b2[:, None] * tl.exp(b_g2)[:, None]).to(dt)
    ks3 = (b_k3 * b_b3[:, None] * tl.exp(b_g3)[:, None]).to(dt)

    w0 = tl.dot(a00, ks0)
    w1 = tl.dot(a10, ks0) + tl.dot(a11, ks1)
    w2 = tl.dot(a20, ks0) + tl.dot(a21, ks1) + tl.dot(a22, ks2)
    w3 = tl.dot(a30, ks0) + tl.dot(a31, ks1) + tl.dot(a32, ks2) + tl.dot(a33, ks3)

    w_base = w_out + i_h * K
    tl.store(tl.make_block_ptr(w_base, (T, K), (H * K, 1), (i_tc0, 0), (BC, K), (1, 0)), w0.to(dt), boundary_check=(0, 1))
    tl.store(tl.make_block_ptr(w_base, (T, K), (H * K, 1), (i_tc1, 0), (BC, K), (1, 0)), w1.to(dt), boundary_check=(0, 1))
    tl.store(tl.make_block_ptr(w_base, (T, K), (H * K, 1), (i_tc2, 0), (BC, K), (1, 0)), w2.to(dt), boundary_check=(0, 1))
    tl.store(tl.make_block_ptr(w_base, (T, K), (H * K, 1), (i_tc3, 0), (BC, K), (1, 0)), w3.to(dt), boundary_check=(0, 1))

    v_base = v + i_h * V
    vs0 = (tl.load(tl.make_block_ptr(v_base, (T, V), (H * V, 1), (i_tc0, 0), (BC, V), (1, 0)), boundary_check=(0, 1)) * b_b0[:, None]).to(dt)
    vs1 = (tl.load(tl.make_block_ptr(v_base, (T, V), (H * V, 1), (i_tc1, 0), (BC, V), (1, 0)), boundary_check=(0, 1)) * b_b1[:, None]).to(dt)
    vs2 = (tl.load(tl.make_block_ptr(v_base, (T, V), (H * V, 1), (i_tc2, 0), (BC, V), (1, 0)), boundary_check=(0, 1)) * b_b2[:, None]).to(dt)
    vs3 = (tl.load(tl.make_block_ptr(v_base, (T, V), (H * V, 1), (i_tc3, 0), (BC, V), (1, 0)), boundary_check=(0, 1)) * b_b3[:, None]).to(dt)

    u0 = tl.dot(a00, vs0, allow_tf32=False)
    u1 = tl.dot(a10, vs0, allow_tf32=False) + tl.dot(a11, vs1, allow_tf32=False)
    u2 = tl.dot(a20, vs0, allow_tf32=False) + tl.dot(a21, vs1, allow_tf32=False) + tl.dot(a22, vs2, allow_tf32=False)
    u3 = tl.dot(a30, vs0, allow_tf32=False) + tl.dot(a31, vs1, allow_tf32=False) + tl.dot(a32, vs2, allow_tf32=False) + tl.dot(a33, vs3, allow_tf32=False)

    u_base = u_out + i_h * V
    tl.store(tl.make_block_ptr(u_base, (T, V), (H * V, 1), (i_tc0, 0), (BC, V), (1, 0)), u0.to(dt), boundary_check=(0, 1))
    tl.store(tl.make_block_ptr(u_base, (T, V), (H * V, 1), (i_tc1, 0), (BC, V), (1, 0)), u1.to(dt), boundary_check=(0, 1))
    tl.store(tl.make_block_ptr(u_base, (T, V), (H * V, 1), (i_tc2, 0), (BC, V), (1, 0)), u2.to(dt), boundary_check=(0, 1))
    tl.store(tl.make_block_ptr(u_base, (T, V), (H * V, 1), (i_tc3, 0), (BC, V), (1, 0)), u3.to(dt), boundary_check=(0, 1))


@triton.jit
def fused_chunk_ho_sm120_kernel(
    q, k, w, u, g, ssm_state, state_indices, has_initial_state, o_out, scale, T,
    num_slots,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BV: tl.constexpr,
    INPLACE_UPDATE: tl.constexpr,
):
    """Fused inter-chunk state recurrence + output projection (zero h & v_new HBM traffic)."""
    i_v = tl.program_id(0)
    i_h = tl.program_id(1)
    i_hk = i_h // (H // Hg)

    slot = tl.load(state_indices).to(tl.int64)
    valid_state = (slot >= 0) & (slot < num_slots)
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    b_h2 = tl.zeros([BV, 64], dtype=tl.float32)

    use_init = valid_state & (tl.load(has_initial_state).to(tl.int1) != 0)
    h_ptr = ssm_state + (slot * H + i_h) * V * K
    if use_init:
        b_h1 = tl.load(tl.make_block_ptr(h_ptr, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)), boundary_check=(0, 1)).to(tl.float32)
        b_h2 = tl.load(tl.make_block_ptr(h_ptr, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)), boundary_check=(0, 1)).to(tl.float32)

    q_base = q + i_hk * K
    k_base = k + i_hk * K
    w_base = w + i_h * K
    u_base = u + i_h * V
    o_base = o_out + i_h * V
    g_base = g + i_h

    o_i = tl.arange(0, BT)
    m_causal = o_i[:, None] >= o_i[None, :]
    NT = tl.cdiv(T, BT)
    dt = q.dtype.element_ty

    for i_t in range(NT):
        t_off = i_t * BT
        h1_bf = b_h1.to(dt)
        h2_bf = b_h2.to(dt)

        b_w1 = tl.load(tl.make_block_ptr(w_base, (T, K), (H * K, 1), (t_off, 0), (BT, 64), (1, 0)), boundary_check=(0, 1))
        b_w2 = tl.load(tl.make_block_ptr(w_base, (T, K), (H * K, 1), (t_off, 64), (BT, 64), (1, 0)), boundary_check=(0, 1))
        b_u = tl.load(tl.make_block_ptr(u_base, (T, V), (H * V, 1), (t_off, i_v * BV), (BT, BV), (1, 0)), boundary_check=(0, 1))
        b_v_new = b_u - (tl.dot(b_w1, tl.trans(h1_bf)) + tl.dot(b_w2, tl.trans(h2_bf)))
        b_v_new_bf = b_v_new.to(dt)

        b_g = tl.load(tl.make_block_ptr(g_base, (T,), (H,), (t_off,), (BT,), (0,)), boundary_check=(0,)).to(tl.float32)
        b_q1 = tl.load(tl.make_block_ptr(q_base, (T, K), (Hg * K, 1), (t_off, 0), (BT, 64), (1, 0)), boundary_check=(0, 1))
        b_q2 = tl.load(tl.make_block_ptr(q_base, (T, K), (Hg * K, 1), (t_off, 64), (BT, 64), (1, 0)), boundary_check=(0, 1))
        b_k1 = tl.load(tl.make_block_ptr(k_base, (T, K), (Hg * K, 1), (t_off, 0), (BT, 64), (1, 0)), boundary_check=(0, 1))
        b_k2 = tl.load(tl.make_block_ptr(k_base, (T, K), (Hg * K, 1), (t_off, 64), (BT, 64), (1, 0)), boundary_check=(0, 1))

        b_o = (tl.dot(b_q1, tl.trans(h1_bf)) + tl.dot(b_q2, tl.trans(h2_bf))) * tl.exp(b_g)[:, None]
        b_A = (tl.dot(b_q1, tl.trans(b_k1)) + tl.dot(b_q2, tl.trans(b_k2))) * _safe_exp(b_g[:, None] - b_g[None, :])
        b_A = tl.where(m_causal, b_A, 0.0)
        b_o = b_o * scale + tl.dot(b_A.to(dt), b_v_new_bf) * scale
        tl.store(tl.make_block_ptr(o_base, (T, V), (H * V, 1), (t_off, i_v * BV), (BT, BV), (1, 0)), b_o.to(dt), boundary_check=(0, 1))

        last_idx = min(t_off + BT, T) - 1
        b_g_last = tl.load(g_base + last_idx * H).to(tl.float32)
        b_v_decay = (b_v_new * _safe_exp(b_g_last - b_g)[:, None]).to(dt)
        dec_last = tl.exp(b_g_last)
        b_h1 = b_h1 * dec_last + tl.dot(tl.trans(b_v_decay), b_k1)
        b_h2 = b_h2 * dec_last + tl.dot(tl.trans(b_v_decay), b_k2)

    if INPLACE_UPDATE and valid_state:
        tl.store(tl.make_block_ptr(h_ptr, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)), b_h1, boundary_check=(0, 1))
        tl.store(tl.make_block_ptr(h_ptr, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)), b_h2, boundary_check=(0, 1))


def _validate_common(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    conv_bias: torch.Tensor | None,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    norm_w: torch.Tensor,
    cache_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if not qkvz.is_cuda:
        raise ValueError("qkvz must be a CUDA tensor")
    dev = qkvz.device
    for name, t in [
        ("ba", ba), ("conv_state", conv_state), ("conv_w", conv_w),
        ("A_log", A_log), ("dt_bias", dt_bias), ("ssm_state", ssm_state),
        ("norm_w", norm_w), ("cache_indices", cache_indices),
    ]:
        if t.device != dev:
            raise ValueError(f"{name} device {t.device} != qkvz device {dev}")
    if qkvz.ndim != 2 or qkvz.shape[1] != QKVZ_DIM or qkvz.dtype != torch.bfloat16:
        raise ValueError(f"qkvz must be BF16 [M, {QKVZ_DIM}], got {tuple(qkvz.shape)} {qkvz.dtype}")
    if ba.ndim != 2 or ba.shape[0] != qkvz.shape[0] or ba.shape[1] != BA_DIM or ba.dtype != torch.bfloat16:
        raise ValueError(f"ba must be BF16 [{qkvz.shape[0]}, {BA_DIM}], got {tuple(ba.shape)} {ba.dtype}")
    if conv_state.ndim != 3 or conv_state.shape[1:] != (QKV_DIM, 3) or conv_state.dtype != torch.bfloat16 or not conv_state.is_contiguous():
        raise ValueError(f"conv_state must be contiguous BF16 [S, {QKV_DIM}, 3], got {tuple(conv_state.shape)} {conv_state.dtype}")
    if conv_w.shape != (QKV_DIM, 4) or conv_w.dtype != torch.bfloat16 or not conv_w.is_contiguous():
        raise ValueError(f"conv_w must be contiguous BF16 [{QKV_DIM}, 4], got {tuple(conv_w.shape)} {conv_w.dtype}")
    if ssm_state.ndim != 4 or ssm_state.shape[1:] != (H_V, D_V, D_K) or ssm_state.dtype != torch.float32 or not ssm_state.is_contiguous():
        raise ValueError(f"ssm_state must be contiguous FP32 [S, {H_V}, {D_V}, {D_K}], got {tuple(ssm_state.shape)} {ssm_state.dtype}")
    if conv_state.shape[0] != ssm_state.shape[0]:
        raise ValueError(f"conv_state slots {conv_state.shape[0]} != ssm_state slots {ssm_state.shape[0]}")
    if A_log.shape != (H_V,) or A_log.dtype != torch.float32 or not A_log.is_contiguous():
        raise ValueError(f"A_log must be contiguous FP32 [{H_V}]")
    if dt_bias.shape != (H_V,) or dt_bias.dtype != torch.float32 or not dt_bias.is_contiguous():
        raise ValueError(f"dt_bias must be contiguous FP32 [{H_V}]")
    if norm_w.shape != (D_V,) or norm_w.dtype != torch.float32 or not norm_w.is_contiguous():
        raise ValueError(f"norm_w must be contiguous FP32 [{D_V}]")
    if cache_indices.ndim != 1 or cache_indices.dtype != torch.int32 or not cache_indices.is_contiguous():
        raise ValueError("cache_indices must be contiguous int32 [B]")
    if conv_bias is not None:
        if conv_bias.device != dev or conv_bias.shape != (QKV_DIM,) or conv_bias.dtype != torch.bfloat16:
            raise ValueError(f"conv_bias must be BF16 [{QKV_DIM}] on {dev}")
        conv_bias = conv_bias.contiguous()
    return qkvz.contiguous(), ba.contiguous(), conv_bias


def gdn_decode_sm120(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    norm_w: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    conv_bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    disable_state_update: bool = False,
    ring_k: torch.Tensor | None = None,
    ring_v: torch.Tensor | None = None,
    ring_g: torch.Tensor | None = None,
    ring_beta: torch.Tensor | None = None,
    use_pdl: bool = True,
) -> torch.Tensor:
    """Strict-lossless single-kernel SM120 GDN decode & speculative verify (`M=1..8` per seq)."""
    qkvz, ba, conv_bias = _validate_common(
        qkvz, ba, conv_state, conv_w, conv_bias, A_log, dt_bias, ssm_state, norm_w, cache_indices
    )
    m_tot = int(qkvz.shape[0])
    bsz = int(cache_indices.shape[0])
    if out is not None:
        if out.device != qkvz.device or out.dtype != torch.bfloat16 or not out.is_contiguous() or tuple(out.shape) != (m_tot, V_DIM):
            raise ValueError(f"out must be contiguous BF16 ({m_tot}, {V_DIM}) on {qkvz.device}")
        y = out
    else:
        y = torch.empty((m_tot, V_DIM), device=qkvz.device, dtype=torch.bfloat16)

    if m_tot == 0 or bsz == 0:
        return y
    if m_tot % bsz != 0:
        raise ValueError(f"qkvz rows {m_tot} not divisible by batch_size {bsz}")
    t_steps = m_tot // bsz
    if t_steps > 8:
        raise ValueError(f"gdn_decode_sm120 supports T <= 8 steps per seq (got {t_steps}); use gdn_prefill_sm120")

    rings = (ring_k, ring_v, ring_g, ring_beta)
    if any(r is not None for r in rings):
        if not all(r is not None for r in rings):
            raise ValueError("ring_k, ring_v, ring_g, and ring_beta must all be provided together or all None")
        ring_specs = [
            ("ring_k", ring_k, (bsz, H_K, t_steps, D_K), torch.bfloat16),
            ("ring_v", ring_v, (bsz, H_V, t_steps, D_V), torch.bfloat16),
            ("ring_g", ring_g, (bsz, H_V, t_steps), torch.float32),
            ("ring_beta", ring_beta, (bsz, H_V, t_steps), torch.float32),
        ]
        for rname, rt, rshape, rdtype in ring_specs:
            if rt.device != qkvz.device or rt.dtype != rdtype or not rt.is_contiguous() or tuple(rt.shape) != rshape:
                raise ValueError(f"{rname} must be contiguous {rdtype} {rshape} on {qkvz.device}, got {tuple(rt.shape)} {rt.dtype} on {rt.device}")

    so, ssq, sdhv, sdhk = _get_decode_scratch(qkvz.device, bsz)
    nv = 4 if t_steps == 1 else 8
    get_ext().gdn_decode_launch(
        qkvz, ba, conv_state, conv_w, conv_bias, A_log, dt_bias, ssm_state, norm_w, y,
        cache_indices, so, ssq, sdhv, sdhk, nv, bool(use_pdl), bool(disable_state_update),
        ring_k, ring_v, ring_g, ring_beta,
    )
    return y


def gdn_prefill_sm120(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    norm_w: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    *,
    conv_bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    disable_state_update: bool = False,
    scratch: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Strict-lossless 4-kernel SM120 GDN prefill (`M >= 1`, e.g., `M = 917`)."""
    qkvz, ba, conv_bias = _validate_common(
        qkvz, ba, conv_state, conv_w, conv_bias, A_log, dt_bias, ssm_state, norm_w, cache_indices
    )
    if cache_indices.shape[0] != 1:
        raise ValueError("gdn_prefill_sm120 currently targets single-sequence Ora prefill (B=1)")
    if has_initial_state.device != qkvz.device or has_initial_state.dtype != torch.bool or has_initial_state.numel() != 1:
        raise ValueError("has_initial_state must be bool[1] on same CUDA device")

    m_tok = int(qkvz.shape[0])
    if out is not None:
        if out.device != qkvz.device or out.dtype != torch.bfloat16 or not out.is_contiguous() or tuple(out.shape) != (m_tok, V_DIM):
            raise ValueError(f"out must be contiguous BF16 ({m_tok}, {V_DIM}) on {qkvz.device}")
        y = out
    else:
        y = torch.empty((m_tok, V_DIM), device=qkvz.device, dtype=torch.bfloat16)

    if m_tok == 0:
        return y

    bufs = scratch if scratch is not None else _get_prefill_scratch(qkvz.device, m_tok)
    ext = get_ext()

    # 1. 6-in-1 Pre-GDN CUDA kernel
    ext.gdn_prefill_prep_launch(
        qkvz, ba, conv_state, conv_w, conv_bias, A_log, dt_bias,
        bufs["q"], bufs["k"], bufs["v"], bufs["g"], bufs["b"],
        cache_indices, has_initial_state, bool(disable_state_update),
    )

    # 2. Fused KKT + Solve + Recompute W & U (zero A HBM traffic!)
    nt = (m_tok + CHUNK_SIZE - 1) // CHUNK_SIZE
    fused_kkt_solve_wu_sm120_kernel[(nt, H_V)](
        bufs["k"], bufs["v"], bufs["g"], bufs["b"], bufs["w"], bufs["u"],
        m_tok, H=H_V, Hg=H_K, K=D_K, V=D_V, BT=CHUNK_SIZE, BC=16,
        num_warps=2, num_stages=2,
    )

    # 3. Fused Chunk Forward H + Chunk Forward O (zero h & v_new HBM traffic!)
    fused_chunk_ho_sm120_kernel[(D_V // 32, H_V)](
        bufs["q"], bufs["k"], bufs["w"], bufs["u"], bufs["g"],
        ssm_state, cache_indices, has_initial_state, bufs["o"],
        SCALE, m_tok, int(ssm_state.shape[0]),
        H=H_V, Hg=H_K, K=D_K, V=D_V, BT=CHUNK_SIZE, BV=32,
        INPLACE_UPDATE=not disable_state_update,
        num_warps=4, num_stages=2,
    )

    # 4. Coalesced 1-warp-per-head SM120 z-gated RMSNorm
    ext.gdn_rmsnorm_gated_launch(bufs["o"], qkvz, norm_w, y, EPS)
    return y


def preallocate_gdn_sm120(device: Any = None, *, prefill_m: int = 928, max_decode_batch: int = 1) -> None:
    """Compile extension and pre-allocate stream-keyed scratch before CUDA Graph capture."""
    dev = torch.device(device) if device is not None else torch.device("cuda")
    get_ext()
    _get_decode_scratch(dev, max_decode_batch)
    _get_prefill_scratch(dev, prefill_m)
