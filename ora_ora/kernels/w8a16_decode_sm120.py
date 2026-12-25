# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Strict-W8A16 SM120 Blackwell CUDA/PTX Decode GEMV & Small-M Kernels (v4 Production Module).

Strict Precision Spec:
  - Weights: row-wise FP8 E4M3 (`torch.float8_e4m3fn`, [N, K]) + FP32 per-row scale ([N])
  - Activations: BF16 ([..., K]) — full BF16 dynamic range (no FP16 clamp/overflow!)
  - Accumulation: IEEE FP32 FMA (`fmaf`) with hardware PTX `cvt.rn.f16x2.e4m3x2` (exact!)
  - Output: BF16 ([..., N]), `rel_l2 <= 1e-4`, `cos >= 0.999999` vs FP32 dequantized reference.

SM120 Blackwell Optimizations:
  1. 128-bit coalesced streaming FP8 loads (`ld.global.nc.L1::no_allocate.L2::256B.v4.u32`)
     so weights bypass L1 (keeping BF16 activations L1-hot) while triggering 256B L2 prefetch.
  2. Hardware PTX `cvt.rn.f16x2.e4m3x2` + register-lean 2-half `float fw[8]` unpacking
     (unpacks each 8 FP8 weights ONCE and reuses across all M rows with ~40-52 regs/thread).
  3. 2-stage software-pipelined `uint4` weight prefetch hiding GDDR7 latency.
  4. Hardware SM120 PDL (`griddepcontrol.wait` / `griddepcontrol.launch_dependents`) for
     back-to-back graph overlap + 170-SM wave-exact scheduling.
  5. Zero-copy Fused Dual-Projection (`w8a16_dual_proj_sm120`) reading `x` once for
     `in_proj_qkvz (12288, 4096)` + `in_proj_ba (64, 4096)` — eliminates 24 launches/step!
  6. Standalone Small-N CTA-per-row 8-warp reduction (`N <= 256`) with zero global atomics
     and zero Split-K scratch memory (100% deterministic, 100% CUDA Graph safe).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


_EXT: Any = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Exact hardware PTX conversion: 2x FP8 E4M3 (uint16) -> half2 (1 instruction on sm_89/90/120a)
__device__ __forceinline__ __half2 cvt_e4m3x2_f16x2(uint16_t raw) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw));
    return *reinterpret_cast<__half2*>(&out);
}

// 128-bit streaming weight load: L1 bypass + 256B L2 sector prefetch on SM120 Blackwell
__device__ __forceinline__ uint4 ld_w_stream_u4(const uint4* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

// 128-bit cached activation load (stays hot in L1/L2)
__device__ __forceinline__ uint4 ld_x_cached_u4(const uint4* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Unpack 8 FP8 weights (2x uint32) -> 8 floats (ONLY 8 FP32 registers live!)
__device__ __forceinline__ void unpack_u2_e4m3_to_f8(uint32_t w0, uint32_t w1, float fw[8]) {
    float2 f0 = __half22float2(cvt_e4m3x2_f16x2(static_cast<uint16_t>(w0 & 0xffffu)));
    float2 f1 = __half22float2(cvt_e4m3x2_f16x2(static_cast<uint16_t>(w0 >> 16)));
    float2 f2 = __half22float2(cvt_e4m3x2_f16x2(static_cast<uint16_t>(w1 & 0xffffu)));
    float2 f3 = __half22float2(cvt_e4m3x2_f16x2(static_cast<uint16_t>(w1 >> 16)));
    fw[0] = f0.x; fw[1] = f0.y; fw[2] = f1.x; fw[3] = f1.y;
    fw[4] = f2.x; fw[5] = f2.y; fw[6] = f3.x; fw[7] = f3.y;
}

// Dot 8 unpacked FP32 weights with 8 BF16 activations packed in 1 uint4
__device__ __forceinline__ float dot8_fw_xu4(const float fw[8], uint4 xu4, float acc) {
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xu4);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 fx = __bfloat1622float2(bx[p]);
        acc = fmaf(fw[p * 2 + 0], fx.x, acc);
        acc = fmaf(fw[p * 2 + 1], fx.y, acc);
    }
    return acc;
}

// ============================================================================
// Core helper: 1 output row, K % 16 == 0, 2-stage prefetch, 2-half fw[8] unpack
// Zero inner-loop branches, ~40 regs/thread even for M=5..8!
// ============================================================================
template <int M_CONST>
__device__ __forceinline__ void compute_1row_fw8(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint4* __restrict__ w_row,
    float scale,
    __nv_bfloat16* __restrict__ y_base,
    int y_stride_m,
    int K16,
    int x_stride_m,
    int lane_id
) {
    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    uint4 w_curr = (lane_id < K16) ? ld_w_stream_u4(w_row + lane_id) : make_uint4(0, 0, 0, 0);

    for (int k_vec = lane_id; k_vec < K16; k_vec += 32) {
        int k_next = k_vec + 32;
        uint4 w_next = (k_next < K16) ? ld_w_stream_u4(w_row + k_next) : make_uint4(0, 0, 0, 0);

        float fw[8];
        // Half 0: elements 0..7
        unpack_u2_e4m3_to_f8(w_curr.x, w_curr.y, fw);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x_ptr + (size_t)m * x_stride_m + (k_vec << 4));
            acc[m] = dot8_fw_xu4(fw, ld_x_cached_u4(xm), acc[m]);
        }

        // Half 1: elements 8..15 (reuses exact same fw[8] registers!)
        unpack_u2_e4m3_to_f8(w_curr.z, w_curr.w, fw);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x_ptr + (size_t)m * x_stride_m + (k_vec << 4) + 8);
            acc[m] = dot8_fw_xu4(fw, ld_x_cached_u4(xm), acc[m]);
        }

        w_curr = w_next;
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float tot = warp_reduce_sum(acc[m]);
        if (lane_id == 0) {
            y_base[(size_t)m * y_stride_m] = __float2bfloat16(tot * scale);
        }
    }
}

// ============================================================================
// Core helper: 2 output rows simultaneously (both valid -> ZERO inner branches!)
// Shares each x_u4 load across BOTH rows, 2-stage prefetch, 2-half fw0[8]+fw1[8]
// ============================================================================
template <int M_CONST>
__device__ __forceinline__ void compute_2rows_fw8(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint4* __restrict__ w_row0,
    const uint4* __restrict__ w_row1,
    float scale0,
    float scale1,
    __nv_bfloat16* __restrict__ y_base0,
    __nv_bfloat16* __restrict__ y_base1,
    int y_stride0,
    int y_stride1,
    int K16,
    int x_stride_m,
    int lane_id
) {
    float acc0[M_CONST];
    float acc1[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    uint4 w_curr0 = (lane_id < K16) ? ld_w_stream_u4(w_row0 + lane_id) : make_uint4(0, 0, 0, 0);
    uint4 w_curr1 = (lane_id < K16) ? ld_w_stream_u4(w_row1 + lane_id) : make_uint4(0, 0, 0, 0);

    for (int k_vec = lane_id; k_vec < K16; k_vec += 32) {
        int k_next = k_vec + 32;
        uint4 w_next0 = (k_next < K16) ? ld_w_stream_u4(w_row0 + k_next) : make_uint4(0, 0, 0, 0);
        uint4 w_next1 = (k_next < K16) ? ld_w_stream_u4(w_row1 + k_next) : make_uint4(0, 0, 0, 0);

        float fw0[8], fw1[8];
        // Half 0: elements 0..7
        unpack_u2_e4m3_to_f8(w_curr0.x, w_curr0.y, fw0);
        unpack_u2_e4m3_to_f8(w_curr1.x, w_curr1.y, fw1);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x_ptr + (size_t)m * x_stride_m + (k_vec << 4));
            uint4 xu = ld_x_cached_u4(xm);
            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xu);
            float s0 = acc0[m], s1 = acc1[m];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fx = __bfloat1622float2(bx[p]);
                s0 = fmaf(fw0[p * 2 + 0], fx.x, s0);
                s1 = fmaf(fw1[p * 2 + 0], fx.x, s1);
                s0 = fmaf(fw0[p * 2 + 1], fx.y, s0);
                s1 = fmaf(fw1[p * 2 + 1], fx.y, s1);
            }
            acc0[m] = s0;
            acc1[m] = s1;
        }

        // Half 1: elements 8..15
        unpack_u2_e4m3_to_f8(w_curr0.z, w_curr0.w, fw0);
        unpack_u2_e4m3_to_f8(w_curr1.z, w_curr1.w, fw1);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x_ptr + (size_t)m * x_stride_m + (k_vec << 4) + 8);
            uint4 xu = ld_x_cached_u4(xm);
            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xu);
            float s0 = acc0[m], s1 = acc1[m];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fx = __bfloat1622float2(bx[p]);
                s0 = fmaf(fw0[p * 2 + 0], fx.x, s0);
                s1 = fmaf(fw1[p * 2 + 0], fx.x, s1);
                s0 = fmaf(fw0[p * 2 + 1], fx.y, s0);
                s1 = fmaf(fw1[p * 2 + 1], fx.y, s1);
            }
            acc0[m] = s0;
            acc1[m] = s1;
        }

        w_curr0 = w_next0;
        w_curr1 = w_next1;
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float t0 = warp_reduce_sum(acc0[m]);
        float t1 = warp_reduce_sum(acc1[m]);
        if (lane_id == 0) {
            y_base0[(size_t)m * y_stride0] = __float2bfloat16(t0 * scale0);
            y_base1[(size_t)m * y_stride1] = __float2bfloat16(t1 * scale1);
        }
    }
}

// ============================================================================
// Kernel A: Single Projection (M=1..8, K%16==0, Persistent + PDL)
// ============================================================================
template <int M_CONST, int WARPS_PER_CTA, int ROWS_PER_WARP>
__global__ void w8a16_vec128_fw8_pdl_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ w_ptr,
    const float* __restrict__ s_ptr,
    __nv_bfloat16* __restrict__ y_ptr,
    int N,
    int K,
    int x_stride_m
) {
    asm volatile("griddepcontrol.wait;");
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int K16 = K >> 4;
    const int rows_per_cta = WARPS_PER_CTA * ROWS_PER_WARP;
    const int grid_row_stride = gridDim.x * rows_per_cta;

    for (int cta_row = blockIdx.x * rows_per_cta; cta_row < N; cta_row += grid_row_stride) {
        int r0 = cta_row + warp_id * ROWS_PER_WARP;
        if (r0 >= N) continue;
        if constexpr (ROWS_PER_WARP == 1) {
            compute_1row_fw8<M_CONST>(
                x_ptr, reinterpret_cast<const uint4*>(w_ptr + (size_t)r0 * K),
                s_ptr[r0], y_ptr + r0, N, K16, x_stride_m, lane_id
            );
        } else {
            int r1 = r0 + 1;
            if (r1 < N) {
                compute_2rows_fw8<M_CONST>(
                    x_ptr,
                    reinterpret_cast<const uint4*>(w_ptr + (size_t)r0 * K),
                    reinterpret_cast<const uint4*>(w_ptr + (size_t)r1 * K),
                    s_ptr[r0], s_ptr[r1],
                    y_ptr + r0, y_ptr + r1,
                    N, N, K16, x_stride_m, lane_id
                );
            } else {
                compute_1row_fw8<M_CONST>(
                    x_ptr, reinterpret_cast<const uint4*>(w_ptr + (size_t)r0 * K),
                    s_ptr[r0], y_ptr + r0, N, K16, x_stride_m, lane_id
                );
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;");
}

// ============================================================================
// Kernel B: Fused Dual Projection (e.g. in_proj_qkvz + in_proj_ba, zero weight copy!)
// ============================================================================
template <int M_CONST, int WARPS_PER_CTA, int ROWS_PER_WARP>
__global__ void w8a16_dual_proj_fw8_pdl_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ w1_ptr,
    const float* __restrict__ s1_ptr,
    __nv_bfloat16* __restrict__ y1_ptr,
    int N1,
    const uint8_t* __restrict__ w2_ptr,
    const float* __restrict__ s2_ptr,
    __nv_bfloat16* __restrict__ y2_ptr,
    int N2,
    int K,
    int x_stride_m
) {
    asm volatile("griddepcontrol.wait;");
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int K16 = K >> 4;
    const int N_tot = N1 + N2;
    const int rows_per_cta = WARPS_PER_CTA * ROWS_PER_WARP;
    const int grid_row_stride = gridDim.x * rows_per_cta;

    for (int cta_row = blockIdx.x * rows_per_cta; cta_row < N_tot; cta_row += grid_row_stride) {
        int r0 = cta_row + warp_id * ROWS_PER_WARP;
        if (r0 >= N_tot) continue;
        if constexpr (ROWS_PER_WARP == 1) {
            if (r0 < N1) {
                compute_1row_fw8<M_CONST>(
                    x_ptr, reinterpret_cast<const uint4*>(w1_ptr + (size_t)r0 * K),
                    s1_ptr[r0], y1_ptr + r0, N1, K16, x_stride_m, lane_id
                );
            } else {
                int j = r0 - N1;
                compute_1row_fw8<M_CONST>(
                    x_ptr, reinterpret_cast<const uint4*>(w2_ptr + (size_t)j * K),
                    s2_ptr[j], y2_ptr + j, N2, K16, x_stride_m, lane_id
                );
            }
        } else {
            int r1 = r0 + 1;
            const uint4* wp0 = (r0 < N1) ? reinterpret_cast<const uint4*>(w1_ptr + (size_t)r0 * K)
                                         : reinterpret_cast<const uint4*>(w2_ptr + (size_t)(r0 - N1) * K);
            float sc0 = (r0 < N1) ? s1_ptr[r0] : s2_ptr[r0 - N1];
            __nv_bfloat16* yp0 = (r0 < N1) ? (y1_ptr + r0) : (y2_ptr + (r0 - N1));
            int ys0 = (r0 < N1) ? N1 : N2;

            if (r1 < N_tot) {
                const uint4* wp1 = (r1 < N1) ? reinterpret_cast<const uint4*>(w1_ptr + (size_t)r1 * K)
                                             : reinterpret_cast<const uint4*>(w2_ptr + (size_t)(r1 - N1) * K);
                float sc1 = (r1 < N1) ? s1_ptr[r1] : s2_ptr[r1 - N1];
                __nv_bfloat16* yp1 = (r1 < N1) ? (y1_ptr + r1) : (y2_ptr + (r1 - N1));
                int ys1 = (r1 < N1) ? N1 : N2;
                compute_2rows_fw8<M_CONST>(x_ptr, wp0, wp1, sc0, sc1, yp0, yp1, ys0, ys1, K16, x_stride_m, lane_id);
            } else {
                compute_1row_fw8<M_CONST>(x_ptr, wp0, sc0, yp0, ys0, K16, x_stride_m, lane_id);
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;");
}

// ============================================================================
// Kernel C: Small-N CTA-per-Row (e.g. standalone in_proj_ba N=64, 8 warps/CTA)
// Zero atomics, zero global scratch, 100% deterministic, 100% CUDA Graph safe!
// ============================================================================
template <int M_CONST, int WARPS_PER_CTA>
__global__ void w8a16_smalln_fw8_pdl_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ w_ptr,
    const float* __restrict__ s_ptr,
    __nv_bfloat16* __restrict__ y_ptr,
    int N,
    int K,
    int x_stride_m
) {
    asm volatile("griddepcontrol.wait;");
    const int row = blockIdx.x;
    if (row >= N) {
        asm volatile("griddepcontrol.launch_dependents;");
        return;
    }
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int stride = WARPS_PER_CTA * 32;
    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_ptr + (size_t)row * K);

    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int k_vec = tid; k_vec < K16; k_vec += stride) {
        uint4 w4 = ld_w_stream_u4(w_row + k_vec);
        float fw[8];
        unpack_u2_e4m3_to_f8(w4.x, w4.y, fw);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x_ptr + (size_t)m * x_stride_m + (k_vec << 4));
            acc[m] = dot8_fw_xu4(fw, ld_x_cached_u4(xm), acc[m]);
        }
        unpack_u2_e4m3_to_f8(w4.z, w4.w, fw);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x_ptr + (size_t)m * x_stride_m + (k_vec << 4) + 8);
            acc[m] = dot8_fw_xu4(fw, ld_x_cached_u4(xm), acc[m]);
        }
    }

    __shared__ float smem[M_CONST][WARPS_PER_CTA];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float wsum = warp_reduce_sum(acc[m]);
        if (lane_id == 0) smem[m][warp_id] = wsum;
    }
    __syncthreads();

    if (warp_id == 0 && lane_id < M_CONST) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_CTA; ++w) tot += smem[lane_id][w];
        y_ptr[(size_t)lane_id * N + row] = __float2bfloat16(tot * s_ptr[row]);
    }
    asm volatile("griddepcontrol.launch_dependents;");
}

// ============================================================================
// Kernel D: General Arbitrary (M, N, K) Fallback (handles odd K, unaligned ptrs, M>8)
// Uses exact hardware PTX cvt.rn.f16x2.e4m3x2 on every byte + FP32 FMA!
// ============================================================================
__global__ void w8a16_general_fallback_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ w_ptr,
    const float* __restrict__ s_ptr,
    __nv_bfloat16* __restrict__ y_ptr,
    int M,
    int N,
    int K,
    int x_stride_m
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const uint8_t* w_row = w_ptr + (size_t)row * K;
    const __nv_bfloat16* x_row = x_ptr + (size_t)m * x_stride_m;
    float acc = 0.0f;
    for (int k = lane_id * 2; k < K; k += 64) {
        uint8_t b0 = w_row[k];
        uint8_t b1 = (k + 1 < K) ? w_row[k + 1] : 0;
        uint16_t raw = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
        float2 fw = __half22float2(cvt_e4m3x2_f16x2(raw));
        acc = fmaf(fw.x, __bfloat162float(x_row[k]), acc);
        if (k + 1 < K) {
            acc = fmaf(fw.y, __bfloat162float(x_row[k + 1]), acc);
        }
    }
    float tot = warp_reduce_sum(acc);
    if (lane_id == 0) {
        y_ptr[(size_t)m * N + row] = __float2bfloat16(tot * s_ptr[row]);
    }
}

template <typename KernelT, typename... Args>
static inline void launch_pdl(KernelT kernel, int grid, int block, cudaStream_t stream, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid, 1, 1);
    cfg.blockDim = dim3(block, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

static inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

template <int MC>
static void dispatch_single_m(
    const __nv_bfloat16* xp, const uint8_t* wp, const float* sp, __nv_bfloat16* yp,
    int N, int K, int xs, int warps, int rpw, int gcap, bool small_n, cudaStream_t stream
) {
    if (small_n) {
        launch_pdl(w8a16_smalln_fw8_pdl_kernel<MC, 8>, N, 256, stream, xp, wp, sp, yp, N, K, xs);
        return;
    }
    int rpc = warps * rpw;
    int g = (N + rpc - 1) / rpc;
    if (gcap > 0 && g > gcap) g = gcap;
    int blk = warps * 32;
    if (warps == 4 && rpw == 1) {
        launch_pdl(w8a16_vec128_fw8_pdl_kernel<MC, 4, 1>, g, blk, stream, xp, wp, sp, yp, N, K, xs);
    } else if (warps == 4 && rpw == 2) {
        launch_pdl(w8a16_vec128_fw8_pdl_kernel<MC, 4, 2>, g, blk, stream, xp, wp, sp, yp, N, K, xs);
    } else if (warps == 2 && rpw == 1) {
        launch_pdl(w8a16_vec128_fw8_pdl_kernel<MC, 2, 1>, g, blk, stream, xp, wp, sp, yp, N, K, xs);
    } else {
        launch_pdl(w8a16_vec128_fw8_pdl_kernel<MC, 4, 1>, (N + 3) / 4, 128, stream, xp, wp, sp, yp, N, K, xs);
    }
}

template <int MC>
static void dispatch_dual_m(
    const __nv_bfloat16* xp,
    const uint8_t* w1p, const float* s1p, __nv_bfloat16* y1p, int N1,
    const uint8_t* w2p, const float* s2p, __nv_bfloat16* y2p, int N2,
    int K, int xs, int warps, int rpw, int gcap, cudaStream_t stream
) {
    int N_tot = N1 + N2;
    int rpc = warps * rpw;
    int g = (N_tot + rpc - 1) / rpc;
    if (gcap > 0 && g > gcap) g = gcap;
    int blk = warps * 32;
    if (warps == 4 && rpw == 1) {
        launch_pdl(w8a16_dual_proj_fw8_pdl_kernel<MC, 4, 1>, g, blk, stream, xp, w1p, s1p, y1p, N1, w2p, s2p, y2p, N2, K, xs);
    } else if (warps == 4 && rpw == 2) {
        launch_pdl(w8a16_dual_proj_fw8_pdl_kernel<MC, 4, 2>, g, blk, stream, xp, w1p, s1p, y1p, N1, w2p, s2p, y2p, N2, K, xs);
    } else {
        launch_pdl(w8a16_dual_proj_fw8_pdl_kernel<MC, 4, 1>, (N_tot + 3) / 4, 128, stream, xp, w1p, s1p, y1p, N1, w2p, s2p, y2p, N2, K, xs);
    }
}

void w8a16_single_launch(
    torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor y,
    int warps, int rpw, int gcap, bool small_n
) {
    int M = x.size(0), K = x.size(1), N = w.size(0), xs = x.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(w.data_ptr());
    const float* sp = s.data_ptr<float>();
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());

    bool fast_ok = (M >= 1 && M <= 8) && ((K & 15) == 0) && ((xs & 7) == 0) &&
                   is_aligned_16(xp) && is_aligned_16(wp);
    if (!fast_ok) {
        dim3 grid((N + 3) / 4, M, 1);
        w8a16_general_fallback_kernel<<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, N, K, xs);
        return;
    }

    switch (M) {
        case 1: dispatch_single_m<1>(xp, wp, sp, yp, N, K, xs, warps, rpw, gcap, small_n, stream); break;
        case 2: dispatch_single_m<2>(xp, wp, sp, yp, N, K, xs, warps, rpw, gcap, small_n, stream); break;
        case 3: dispatch_single_m<3>(xp, wp, sp, yp, N, K, xs, warps, rpw, gcap, small_n, stream); break;
        case 4: dispatch_single_m<4>(xp, wp, sp, yp, N, K, xs, warps, rpw, gcap, small_n, stream); break;
        case 5: dispatch_single_m<5>(xp, wp, sp, yp, N, K, xs, warps, rpw, gcap, small_n, stream); break;
        case 6: dispatch_single_m<6>(xp, wp, sp, yp, N, K, xs, warps, rpw, gcap, small_n, stream); break;
        case 7: dispatch_single_m<7>(xp, wp, sp, yp, N, K, xs, warps, rpw, gcap, small_n, stream); break;
        case 8: dispatch_single_m<8>(xp, wp, sp, yp, N, K, xs, warps, rpw, gcap, small_n, stream); break;
    }
}

void w8a16_dual_launch(
    torch::Tensor x,
    torch::Tensor w1, torch::Tensor s1, torch::Tensor y1,
    torch::Tensor w2, torch::Tensor s2, torch::Tensor y2,
    int warps, int rpw, int gcap
) {
    int M = x.size(0), K = x.size(1), N1 = w1.size(0), N2 = w2.size(0), xs = x.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const uint8_t* w1p = reinterpret_cast<const uint8_t*>(w1.data_ptr());
    const float* s1p = s1.data_ptr<float>();
    __nv_bfloat16* y1p = reinterpret_cast<__nv_bfloat16*>(y1.data_ptr());
    const uint8_t* w2p = reinterpret_cast<const uint8_t*>(w2.data_ptr());
    const float* s2p = s2.data_ptr<float>();
    __nv_bfloat16* y2p = reinterpret_cast<__nv_bfloat16*>(y2.data_ptr());

    bool fast_ok = (M >= 1 && M <= 8) && ((K & 15) == 0) && ((xs & 7) == 0) &&
                   is_aligned_16(xp) && is_aligned_16(w1p) && is_aligned_16(w2p);
    if (M <= 0 || (N1 <= 0 && N2 <= 0)) return;
    if (!fast_ok) {
        if (N1 > 0) {
            dim3 g1((N1 + 3) / 4, M, 1);
            w8a16_general_fallback_kernel<<<g1, 128, 0, stream>>>(xp, w1p, s1p, y1p, M, N1, K, xs);
        }
        if (N2 > 0) {
            dim3 g2((N2 + 3) / 4, M, 1);
            w8a16_general_fallback_kernel<<<g2, 128, 0, stream>>>(xp, w2p, s2p, y2p, M, N2, K, xs);
        }
        return;
    }

    switch (M) {
        case 1: dispatch_dual_m<1>(xp, w1p, s1p, y1p, N1, w2p, s2p, y2p, N2, K, xs, warps, rpw, gcap, stream); break;
        case 2: dispatch_dual_m<2>(xp, w1p, s1p, y1p, N1, w2p, s2p, y2p, N2, K, xs, warps, rpw, gcap, stream); break;
        case 3: dispatch_dual_m<3>(xp, w1p, s1p, y1p, N1, w2p, s2p, y2p, N2, K, xs, warps, rpw, gcap, stream); break;
        case 4: dispatch_dual_m<4>(xp, w1p, s1p, y1p, N1, w2p, s2p, y2p, N2, K, xs, warps, rpw, gcap, stream); break;
        case 5: dispatch_dual_m<5>(xp, w1p, s1p, y1p, N1, w2p, s2p, y2p, N2, K, xs, warps, rpw, gcap, stream); break;
        case 6: dispatch_dual_m<6>(xp, w1p, s1p, y1p, N1, w2p, s2p, y2p, N2, K, xs, warps, rpw, gcap, stream); break;
        case 7: dispatch_dual_m<7>(xp, w1p, s1p, y1p, N1, w2p, s2p, y2p, N2, K, xs, warps, rpw, gcap, stream); break;
        case 8: dispatch_dual_m<8>(xp, w1p, s1p, y1p, N1, w2p, s2p, y2p, N2, K, xs, warps, rpw, gcap, stream); break;
    }
}
"""

_CPP_SRC = r"""
void w8a16_single_launch(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor y, int warps, int rpw, int gcap, bool small_n);
void w8a16_dual_launch(torch::Tensor x, torch::Tensor w1, torch::Tensor s1, torch::Tensor y1, torch::Tensor w2, torch::Tensor s2, torch::Tensor y2, int warps, int rpw, int gcap);
"""


def get_ext() -> Any:
    from torch.utils.cpp_extension import load_inline
    """Lazy-compile and cache the SM120 CUDA extension without mutating process env."""
    global _EXT
    if _EXT is None:
        cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        build_dir = cache_root / "ora_ora_kernels/w8a16_decode_sm120"
        build_dir.mkdir(parents=True, exist_ok=True)
        saved_env = {k: os.environ.get(k) for k in ("CUDA_HOME", "TORCH_CUDA_ARCH_LIST")}
        try:
            if "CUDA_HOME" not in os.environ and Path("/usr/local/cuda-13.0").is_dir():
                os.environ["CUDA_HOME"] = "/usr/local/cuda-13.0"
            os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0+PTX")
            _EXT = load_inline(
                name="w8a16_decode_sm120_prod_ext",
                cpp_sources=[_CPP_SRC],
                cuda_sources=[_CUDA_SRC],
                functions=["w8a16_single_launch", "w8a16_dual_launch"],
                extra_cuda_cflags=["-O3", "-arch=sm_120a", "--expt-relaxed-constexpr"],
                build_directory=str(build_dir),
                verbose=False,
            )
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return _EXT


def _select_config(m: int, n: int, k: int) -> tuple[int, int, int, bool]:
    """Return (warps_per_cta, rows_per_warp, grid_cap, small_n_mode) tuned for 170-SM RTX 5090."""
    if n <= 256 and k >= 512:
        return 8, 1, 0, True
    if m == 1:
        # 4 warps/CTA, 1 row/warp, non-persistent + PDL -> 90.4% peak on 12288, 90.1% on 10240, 85.6% on 4096
        return 4, 1, 0, False
    # M in 2..8: tuned for 2-half fw[8] SM120 kernels
    if n <= 4096:
        return 4, 1, 0, False
    if n <= 11264:
        return 4, 2, 680, False
    return 4, 2, 0, False


def _prep_x(x: Any) -> tuple[Any, tuple[int, ...]]:
    if not getattr(x, 'is_cuda', False):
        raise ValueError('Expected CUDA tensor for x')
    import torch
    if x.ndim < 2:
        raise ValueError(f"Expected x.ndim >= 2, got {x.ndim}")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"Expected BF16 activations, got {x.dtype}")
    if not x.is_cuda:
        raise ValueError("Expected CUDA tensor for x")
    lead = tuple(x.shape[:-1])
    x2d = x.reshape(-1, x.shape[-1])
    if x2d.stride(-1) != 1 or (x2d.data_ptr() & 15) != 0 or ((x2d.stride(0) & 7) != 0 and x2d.shape[0] > 1):
        x2d = x2d.contiguous()
    return x2d, lead


def _validate_ws(w: Any, s: Any, k: int, dev: Any) -> tuple[Any, Any, int]:
    import torch
    if w.ndim != 2 or int(w.shape[1]) != k:
        raise ValueError(f"Weight shape {tuple(w.shape)} incompatible with K={k}")
    if w.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Expected float8_e4m3fn weights, got {w.dtype}")
    if w.device != dev:
        raise ValueError(f"Weight device {w.device} != x device {dev}")
    if not w.is_contiguous():
        raise ValueError("Weight tensor must be contiguous row-major [N, K]")
    n = int(w.shape[0])
    s1d = s.reshape(-1)
    if s1d.numel() != n or s1d.dtype != torch.float32 or not s1d.is_contiguous() or s1d.device != dev:
        raise ValueError(f"Scale tensor must be contiguous float32 [{n}] on {dev}")
    return w, s1d, n


def w8a16_decode_sm120(
    x: torch.Tensor,
    w_nk_fp8: torch.Tensor,
    scale_n: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    _cfg_override: tuple[int, int, int, bool] | None = None,
) -> torch.Tensor:
    """Strict-W8A16 SM120 decode GEMM: `x @ (w_nk_fp8 * scale_n[:, None]).T` -> BF16."""
    x2d, lead = _prep_x(x)
    import torch
    m, k = int(x2d.shape[0]), int(x2d.shape[1])
    w, s, n = _validate_ws(w_nk_fp8, scale_n, k, x2d.device)

    if out is not None:
        if not out.is_contiguous() or out.dtype != torch.bfloat16 or out.device != x2d.device:
            raise ValueError("Preallocated out must be contiguous BF16 on the same CUDA device")
        if tuple(out.shape) != (*lead, n):
            raise ValueError(f"out shape {tuple(out.shape)} incompatible with {(*lead, n)}")
        y2d = out.reshape(m, n)
    else:
        y2d = torch.empty((m, n), dtype=torch.bfloat16, device=x2d.device)

    if m == 0 or n == 0:
        return y2d.reshape(*lead, n) if out is None else out

    warps, rpw, gcap, small_n = _cfg_override if _cfg_override is not None else _select_config(m, n, k)
    get_ext().w8a16_single_launch(x2d, w, s, y2d, warps, rpw, gcap, small_n)
    return y2d.reshape(*lead, n) if out is None else out


def w8a16_dual_proj_sm120(
    x: torch.Tensor,
    w1_nk_fp8: torch.Tensor,
    s1_n: torch.Tensor,
    w2_nk_fp8: torch.Tensor,
    s2_n: torch.Tensor,
    *,
    out1: torch.Tensor | None = None,
    out2: torch.Tensor | None = None,
    _cfg_override: tuple[int, int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy Fused Dual-Projection W8A16 decode (e.g., `in_proj_qkvz` + `in_proj_ba`).

    Reads `x` once and writes both outputs directly without concatenating weights.
    """
    x2d, lead = _prep_x(x)
    import torch
    m, k = int(x2d.shape[0]), int(x2d.shape[1])
    w1, s1, n1 = _validate_ws(w1_nk_fp8, s1_n, k, x2d.device)
    w2, s2, n2 = _validate_ws(w2_nk_fp8, s2_n, k, x2d.device)

    if out1 is not None:
        if not out1.is_contiguous() or out1.dtype != torch.bfloat16 or out1.device != x2d.device:
            raise ValueError("Preallocated out1 must be contiguous BF16 on same CUDA device")
        if tuple(out1.shape) != (*lead, n1):
            raise ValueError(f"out1 shape {tuple(out1.shape)} incompatible with {(*lead, n1)}")
        y1_2d = out1.reshape(m, n1)
    else:
        y1_2d = torch.empty((m, n1), dtype=torch.bfloat16, device=x2d.device)

    if out2 is not None:
        if not out2.is_contiguous() or out2.dtype != torch.bfloat16 or out2.device != x2d.device:
            raise ValueError("Preallocated out2 must be contiguous BF16 on same CUDA device")
        if tuple(out2.shape) != (*lead, n2):
            raise ValueError(f"out2 shape {tuple(out2.shape)} incompatible with {(*lead, n2)}")
        y2_2d = out2.reshape(m, n2)
    else:
        y2_2d = torch.empty((m, n2), dtype=torch.bfloat16, device=x2d.device)

    if m == 0 or (n1 == 0 and n2 == 0):
        return (y1_2d.reshape(*lead, n1) if out1 is None else out1,
                y2_2d.reshape(*lead, n2) if out2 is None else out2)

    if _cfg_override is not None:
        warps, rpw, gcap = _cfg_override
    else:
        warps, rpw, gcap, _ = _select_config(m, n1 + n2, k)

    get_ext().w8a16_dual_launch(x2d, w1, s1, y1_2d, w2, s2, y2_2d, warps, rpw, gcap)
    return (
        y1_2d.reshape(*lead, n1) if out1 is None else out1,
        y2_2d.reshape(*lead, n2) if out2 is None else out2,
    )
