# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Narrow-tile W8A16 and W4A16 kernels for SM120."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

# Narrow-Tile Split-K W8A16 SM120 Kernels (170-SM wave-aligned Split-K + Fused SiLU)
_SPLIT_K_SCRATCH: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def preallocate_splitk_scratch(
    device: Any = "cuda:0",
    *,
    max_partials_elems: int = 1048576,
    max_num_tiles: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-allocate persistent device-keyed Split-K scratch BEFORE CUDA graph capture."""
    dev = torch.device(device)
    stream_id = int(torch.cuda.current_stream(dev).cuda_stream) if dev.type == "cuda" else 0
    key = (str(dev), stream_id)
    sc = _SPLIT_K_SCRATCH.get(key)
    if sc is None or sc[0].numel() < max_partials_elems or sc[1].numel() < max_num_tiles:
        pe = max(max_partials_elems, sc[0].numel() if sc is not None else 0)
        nt = max(max_num_tiles, sc[1].numel() if sc is not None else 0)
        sc = (
            torch.empty(pe, dtype=torch.float32, device=dev),
            torch.zeros(nt, dtype=torch.int32, device=dev),
        )
        _SPLIT_K_SCRATCH[key] = sc
    return sc


def _get_split_k_scratch(device: Any, partials_elems: int, num_tiles: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev = torch.device(device)
    stream_id = int(torch.cuda.current_stream(dev).cuda_stream) if dev.type == "cuda" else 0
    key = (str(dev), stream_id)
    sc = _SPLIT_K_SCRATCH.get(key)
    if sc is None or sc[0].numel() < partials_elems or sc[1].numel() < num_tiles:
        if sc is not None:
            partials_elems = max(partials_elems, sc[0].numel())
            num_tiles = max(num_tiles, sc[1].numel())
        sc = (
            torch.empty(partials_elems, dtype=torch.float32, device=dev),
            torch.zeros(num_tiles, dtype=torch.int32, device=dev),
        )
        _SPLIT_K_SCRATCH[key] = sc
    return sc


# Accumulate in FP32 and reduce splits in a deterministic order.
@triton.jit
def _splitk_w8a16_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    partial_ptr,
    arrival_ptr,
    M,
    N,
    K,
    x_stride_m,
    k_per_split,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr,
    USE_DOT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    k_start = pid_s * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    if not USE_DOT:
        # Pure vector-MAC path for M=1 (zero padding waste on tensor cores, minimal smem/regs)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(k_start, k_end, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < k_end
            x = tl.load(x_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)

        if SPLIT > 1:
            base = pid_n * SPLIT * BLOCK_N
            tl.store(partial_ptr + base + pid_s * BLOCK_N + tl.arange(0, BLOCK_N), acc, cache_modifier=".cg")
            tl.debug_barrier()
            if tl.atomic_add(arrival_ptr + pid_n, 1, sem="acq_rel") == SPLIT - 1:
                tot = tl.zeros((BLOCK_N,), dtype=tl.float32)
                for s in range(SPLIT):
                    tot += tl.load(partial_ptr + base + s * BLOCK_N + tl.arange(0, BLOCK_N), cache_modifier=".cg")
                tot = tot * tl.load(s_ptr + offs_n, mask=mask_n, other=0.0)
                tl.store(y_ptr + offs_n, tot.to(tl.bfloat16), mask=mask_n)
                tl.atomic_xchg(arrival_ptr + pid_n, 0)
        else:
            acc = acc * tl.load(s_ptr + offs_n, mask=mask_n, other=0.0)
            tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)
    else:
        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_start, k_end, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < k_end
            x = tl.load(x_ptr + offs_m[:, None] * x_stride_m + offs_k[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0)
            # FP8 E4M3 -> FP16 is exact; BF16 decoder activations convert cleanly -> FP32 acc
            acc = tl.dot(x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)), acc)

        mask_mn = mask_m[:, None] & mask_n[None, :]
        if SPLIT > 1:
            tile = offs_m[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
            base = pid_n * SPLIT * BLOCK_M * BLOCK_N
            tl.store(partial_ptr + base + pid_s * BLOCK_M * BLOCK_N + tile, acc, cache_modifier=".cg")
            tl.debug_barrier()
            if tl.atomic_add(arrival_ptr + pid_n, 1, sem="acq_rel") == SPLIT - 1:
                tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for s in range(SPLIT):
                    tot += tl.load(partial_ptr + base + s * BLOCK_M * BLOCK_N + tile, cache_modifier=".cg")
                tot = tot * tl.load(s_ptr + offs_n, mask=mask_n, other=0.0)[None, :]
                tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :], tot.to(tl.bfloat16), mask=mask_mn)
                tl.atomic_xchg(arrival_ptr + pid_n, 0)
        else:
            acc = acc * tl.load(s_ptr + offs_n, mask=mask_n, other=0.0)[None, :]
            tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.bfloat16), mask=mask_mn)


def _splitk_w8a16_config_sm120(m: int, n: int, k: int) -> tuple[int, int, int, int, int, int, bool]:
    """(BLOCK_M, BLOCK_N, BLOCK_K, SPLIT, num_warps, num_stages, USE_DOT) tuned for 170-SM RTX 5090."""
    if m == 1:
        if n <= 128:
            return 1, 16, 256, 16, 4, 2, False
        if n <= 4096 and k >= 12288:
            # mlp_down (4096, 12288): 256 tiles x 2 splits = 512 CTAs = 3 full 170-SM waves
            return 1, 16, 1024, 2, 4, 2, False
        if n <= 4096:
            # out_o_proj (4096, 4096): 256 tiles x 2 splits = 512 CTAs
            return 1, 16, 512, 2, 4, 2, False
        if n <= 12288:
            # in_proj_qkvz (12288, 4096): 768 tiles (~4.5 waves)
            return 1, 16, 1024, 1, 4, 2, False
        # mlp_gate_up (24576, 4096): 1536 tiles
        return 1, 16, 1024, 1, 4, 2, False
    # M in 2..16 (narrow-tile M=16 tensor core + SM120 Split-K)
    if n <= 128:
        return 16, 16, 256, 16, 2, 3, True
    if n <= 4096 and k >= 12288:
        # 128 tiles x 4 splits = 512 CTAs (~3 waves on 170 SMs)
        return 16, 32, 256, 4, 2, 4, True
    if n <= 4096:
        # 64 tiles x 8 splits = 512 CTAs (~3 waves on 170 SMs)
        return 16, 64, 128, 8, 2, 3, True
    if n <= 12288:
        # 192 tiles x 2 splits = 384 CTAs (~2.26 waves on 170 SMs)
        return 16, 64, 128, 2, 2, 3, True
    # mlp_gate_up (24576, 4096): 384 tiles (~2.26 waves on 170 SMs, zero split-K overhead)
    return 16, 64, 256, 1, 4, 3, True


def splitk_w8a16_gemm(x: torch.Tensor, w_nk_fp8: torch.Tensor, scale_n: torch.Tensor) -> torch.Tensor:
    """Narrow-tile SM120 W8A16 GEMM for M in 1..16 on RTX 5090 (sm_120a)."""
    if x.ndim < 2:
        raise ValueError(f"splitk_w8a16_gemm requires x.ndim >= 2, got {x.ndim}")
    x2d = x.reshape(-1, x.shape[-1])
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    m, k = int(x2d.shape[0]), int(x2d.shape[1])
    if w_nk_fp8.ndim != 2 or int(w_nk_fp8.shape[1]) != k:
        raise ValueError(f"w_nk_fp8 shape {tuple(w_nk_fp8.shape)} incompatible with K={k}")
    n = int(w_nk_fp8.shape[0])
    if not w_nk_fp8.is_contiguous():
        w_nk_fp8 = w_nk_fp8.contiguous()
    scale_n = scale_n.reshape(-1)
    if scale_n.numel() != n:
        raise ValueError(f"scale_n numel {scale_n.numel()} != N={n}")
    if not scale_n.is_contiguous():
        scale_n = scale_n.contiguous()
    bm, bn, bk, split, warps, stages, use_dot = _splitk_w8a16_config_sm120(m, n, k)
    if m > bm:
        raise ValueError(f"splitk_w8a16_gemm supports M <= {bm}, got M={m}")
    tiles_n = triton.cdiv(n, bn)
    k_per_split = triton.cdiv(triton.cdiv(k, split), bk) * bk
    if split > 1:
        partials, arrivals = _get_split_k_scratch(x2d.device, tiles_n * split * bm * bn, tiles_n)
    else:
        partials, arrivals = x2d, x2d
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x2d.device)
    _splitk_w8a16_kernel[(tiles_n, split)](
        x2d, w_nk_fp8, scale_n, y, partials, arrivals,
        m, n, k, x2d.stride(0), k_per_split,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT=split, USE_DOT=use_dot,
        num_warps=warps, num_stages=stages,
    )
    return y.reshape(*x.shape[:-1], n)


@triton.jit
def _splitk_w8a16_gate_up_silu_small_m_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, M, N_HALF, K, x_stride_m,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Fuse W8A16 gate and up projections with SiLU multiplication for M in 2..16."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N_HALF

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(x_ptr + offs_m[:, None] * x_stride_m + offs_k[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.bfloat16)
        wg = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.bfloat16)
        wu = tl.load(w_ptr + (N_HALF + offs_n)[:, None] * K + offs_k[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.bfloat16)
        acc_g = tl.dot(x, tl.trans(wg), acc_g)
        acc_u = tl.dot(x, tl.trans(wu), acc_u)

    sg = tl.load(s_ptr + offs_n, mask=mask_n, other=0.0)[None, :]
    su = tl.load(s_ptr + N_HALF + offs_n, mask=mask_n, other=0.0)[None, :]
    g = (acc_g * sg).to(tl.bfloat16).to(tl.float32)
    u = (acc_u * su).to(tl.bfloat16).to(tl.float32)
    out = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    tl.store(y_ptr + offs_m[:, None] * N_HALF + offs_n[None, :], out, mask=mask_m[:, None] & mask_n[None, :])


def splitk_w8a16_gate_up_silu(x: torch.Tensor, w_2nk_fp8: torch.Tensor, scale_2n: torch.Tensor) -> torch.Tensor:
    """Fused W8A16 `silu(x @ W_gate.T) * (x @ W_up.T)` for M in 1..16."""
    if x.ndim < 2:
        raise ValueError(f"splitk_w8a16_gate_up_silu requires x.ndim >= 2, got {x.ndim}")
    x2d = x.reshape(-1, x.shape[-1])
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    m, k = int(x2d.shape[0]), int(x2d.shape[1])
    if m > 16:
        raise ValueError(f"splitk_w8a16_gate_up_silu supports M <= 16, got M={m}")
    if w_2nk_fp8.ndim != 2 or int(w_2nk_fp8.shape[1]) != k or (int(w_2nk_fp8.shape[0]) % 2 != 0):
        raise ValueError(f"w_2nk_fp8 shape {tuple(w_2nk_fp8.shape)} incompatible with K={k}")
    if not w_2nk_fp8.is_contiguous():
        w_2nk_fp8 = w_2nk_fp8.contiguous()
    scale_2n = scale_2n.reshape(-1)
    if not scale_2n.is_contiguous():
        scale_2n = scale_2n.contiguous()
    n_half = int(w_2nk_fp8.shape[0]) // 2
    if m == 1:
        from ora.inference.trtllm import fp8_weights as _fw
        return _fw.single_row_gate_up_silu(x2d, w_2nk_fp8, scale_2n).reshape(*x.shape[:-1], n_half)
    y = torch.empty((m, n_half), dtype=torch.bfloat16, device=x2d.device)
    bn = 32
    _splitk_w8a16_gate_up_silu_small_m_kernel[(triton.cdiv(n_half, bn),)](
        x2d, w_2nk_fp8, scale_2n, y, m, n_half, k, x2d.stride(0),
        BLOCK_M=16, BLOCK_N=bn, BLOCK_K=128, num_warps=4, num_stages=3,
    )
    return y.reshape(*x.shape[:-1], n_half)


# W4A16 with FP8 block scales and fused AWQ input scaling
@triton.jit
def _decode_fp4_e2m1_nibble(nib):
    """Branchless IEEE-exact FP4 E2M1 nibble (0..15) -> float32 decode in registers.
    E2M1 table: 0:0, 1:0.5, 2:1.0, 3:1.5, 4:2.0, 5:3.0, 6:4.0, 7:6.0; bit3 = sign.
    """
    sign = tl.where((nib & 8) != 0, -1.0, 1.0)
    mag = nib & 7
    # Piecewise exact mapping using register selects (zero memory lookup latency)
    val = tl.where(
        mag == 0, 0.0,
        tl.where(
            mag == 1, 0.5,
            tl.where(
                mag == 2, 1.0,
                tl.where(
                    mag == 3, 1.5,
                    tl.where(
                        mag == 4, 2.0,
                        tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    return sign * val


# Decode packed FP4 weights and apply AWQ input scales in registers.
@triton.jit
def _w4a16_awq_gemv_kernel(
    x_ptr,
    pqs_ptr,
    w_u8_ptr,
    wsf_ptr,
    alpha_ptr,
    y_ptr,
    partial_ptr,
    arrival_ptr,
    N,
    K,
    k_per_split,
    HAS_PQS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,  # must be multiple of 16 (and even)
    SPLIT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    k_start = pid_s * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    K_HALF = K // 2
    K_BLK = K // 16
    BK_HALF: tl.constexpr = BLOCK_K // 2
    BK_BLK: tl.constexpr = BLOCK_K // 16

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        kb0 = k0 // 2
        ks0 = k0 // 16
        offs_kb = kb0 + tl.arange(0, BK_HALF)
        offs_ks = ks0 + tl.arange(0, BK_BLK)
        mask_kb = (offs_kb * 2) < k_end
        mask_ks = (offs_ks * 16) < k_end

        # Load paired activations (even = 2i, odd = 2i+1) & fuse AWQ pre_quant_scale in registers
        xe = tl.load(x_ptr + offs_kb * 2, mask=mask_kb, other=0.0).to(tl.float32)
        xo = tl.load(x_ptr + offs_kb * 2 + 1, mask=mask_kb, other=0.0).to(tl.float32)
        if HAS_PQS:
            pe = tl.load(pqs_ptr + offs_kb * 2, mask=mask_kb, other=1.0).to(tl.float32)
            po = tl.load(pqs_ptr + offs_kb * 2 + 1, mask=mask_kb, other=1.0).to(tl.float32)
            xe = xe * pe
            xo = xo * po

        # Load packed weights [BLOCK_N, BK_HALF] uint8 and block scales [BLOCK_N, BK_BLK] fp8_e4m3
        wb = tl.load(w_u8_ptr + offs_n[:, None] * K_HALF + offs_kb[None, :], mask=mask_n[:, None] & mask_kb[None, :], other=0)
        ws = tl.load(wsf_ptr + offs_n[:, None] * K_BLK + offs_ks[None, :], mask=mask_n[:, None] & mask_ks[None, :], other=0.0).to(tl.float32)

        we = _decode_fp4_e2m1_nibble(wb & 0x0F)
        wo = _decode_fp4_e2m1_nibble((wb >> 4) & 0x0F)
        # Reshape into [BLOCK_N, BK_BLK, 8] pairs per 16-elem block so block scale multiplies cleanly
        prod = we * xe[None, :] + wo * xo[None, :]
        prod_blk = tl.reshape(prod, (BLOCK_N, BK_BLK, 8))
        blk_sum = tl.sum(prod_blk, axis=2)
        acc += tl.sum(blk_sum * ws, axis=1)

    alpha = tl.load(alpha_ptr).to(tl.float32)
    if SPLIT > 1:
        base = pid_n * SPLIT * BLOCK_N
        tl.store(partial_ptr + base + pid_s * BLOCK_N + tl.arange(0, BLOCK_N), acc, cache_modifier=".cg")
        tl.debug_barrier()
        if tl.atomic_add(arrival_ptr + pid_n, 1, sem="acq_rel") == SPLIT - 1:
            tot = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for s in range(SPLIT):
                tot += tl.load(partial_ptr + base + s * BLOCK_N + tl.arange(0, BLOCK_N), cache_modifier=".cg")
            tl.store(y_ptr + offs_n, (tot * alpha).to(tl.bfloat16), mask=mask_n)
            tl.atomic_xchg(arrival_ptr + pid_n, 0)
    else:
        tl.store(y_ptr + offs_n, (acc * alpha).to(tl.bfloat16), mask=mask_n)


def w4a16_awq_gemv(
    x_bf16: torch.Tensor,
    w_u8: torch.Tensor,
    w_sf_unswizzled: torch.Tensor,
    weight_scale_2: torch.Tensor,
    pre_quant_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Narrow-tile SM120 W4A16 GEMV (M=1) with fused in-register AWQ pre_quant_scale."""
    x2d = x_bf16.reshape(-1, x_bf16.shape[-1])
    m, k = x2d.shape
    assert m == 1, "w4a16_awq_gemv targets M=1"
    n = w_u8.shape[0]
    bn = 16
    bk = 512 if k >= 8192 else 256
    split = 2 if n <= 4096 else 1
    tiles_n = triton.cdiv(n, bn)
    k_per_split = triton.cdiv(triton.cdiv(k, split), bk) * bk
    if split > 1:
        partials, arrivals = _get_split_k_scratch(x2d.device, tiles_n * split * bn, tiles_n)
    else:
        partials, arrivals = x2d, x2d
    y = torch.empty((1, n), dtype=torch.bfloat16, device=x2d.device)
    pqs = pre_quant_scale if pre_quant_scale is not None else x2d
    _w4a16_awq_gemv_kernel[(tiles_n, split)](
        x2d, pqs, w_u8, w_sf_unswizzled, weight_scale_2, y, partials, arrivals,
        n, k, k_per_split,
        HAS_PQS=(pre_quant_scale is not None),
        BLOCK_N=bn, BLOCK_K=bk, SPLIT=split,
        num_warps=4, num_stages=2,
    )
    return y.reshape(*x_bf16.shape[:-1], n)
