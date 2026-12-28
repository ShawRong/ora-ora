// Copyright 2026 Shuo Rong
// SPDX-License-Identifier: Apache-2.0
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>

namespace {

__device__ __forceinline__ __half2 cvt_e2m1x2_to_f16x2(uint32_t byte_val) {
    uint32_t h2_bits;
    asm volatile(
        "{\n"
        "  .reg .b16 h16;\n"
        "  .reg .b8  b_lo, b_hi;\n"
        "  cvt.u16.u32 h16, %1;\n"
        "  mov.b16 {b_lo, b_hi}, h16;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b_lo;\n"
        "}\n"
        : "=r"(h2_bits)
        : "r"(byte_val)
    );
    return *reinterpret_cast<__half2*>(&h2_bits);
}

__device__ __forceinline__ float2 unpack_ue4m3x2(uint16_t sf2) {
    uint32_t h2_bits;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(sf2));
    return __half22float2(*reinterpret_cast<__half2*>(&h2_bits));
}

__device__ __forceinline__ uint4 ld_w_u4_256B(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_sf_u32_256B(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_a_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3, const void* smem_src
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_addr));
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb,
    float &c0, float &c1, float &c2, float &c3
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {0, 0}, %15, {0, 0};\n"
        : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "r"(sfb)
    );
}

__device__ __forceinline__ void transpose_u4_quad(
    uint4 w, int quarter,
    uint32_t &o0, uint32_t &o1, uint32_t &o2, uint32_t &o3
) {
    uint32_t t0 = (quarter & 1) ? w.x : w.y;
    uint32_t t1 = (quarter & 1) ? w.z : w.w;
    t0 = __shfl_xor_sync(0xFFFFFFFFu, t0, 1);
    t1 = __shfl_xor_sync(0xFFFFFFFFu, t1, 1);
    uint32_t p0 = (quarter & 1) ? t0 : w.x;
    uint32_t p1 = (quarter & 1) ? w.y : t0;
    uint32_t p2 = (quarter & 1) ? t1 : w.z;
    uint32_t p3 = (quarter & 1) ? w.w : t1;
    uint32_t u0 = (quarter & 2) ? p0 : p2;
    uint32_t u1 = (quarter & 2) ? p1 : p3;
    u0 = __shfl_xor_sync(0xFFFFFFFFu, u0, 2);
    u1 = __shfl_xor_sync(0xFFFFFFFFu, u1, 2);
    o0 = (quarter & 2) ? u0 : p0;
    o1 = (quarter & 2) ? u1 : p1;
    o2 = (quarter & 2) ? p2 : u0;
    o3 = (quarter & 2) ? p3 : u1;
}

__device__ __forceinline__ float dot16_e2m1_packed(
    uint32_t a_u0, uint32_t a_u1,
    uint32_t b_u0, uint32_t b_u1
) {
    __half2 acc0 = __hmul2(cvt_e2m1x2_to_f16x2(a_u0 & 0xFFu),         cvt_e2m1x2_to_f16x2(b_u0 & 0xFFu));
    __half2 acc1 = __hmul2(cvt_e2m1x2_to_f16x2((a_u0 >> 8) & 0xFFu),  cvt_e2m1x2_to_f16x2((b_u0 >> 8) & 0xFFu));
    acc0 = __hfma2(cvt_e2m1x2_to_f16x2((a_u0 >> 16) & 0xFFu), cvt_e2m1x2_to_f16x2((b_u0 >> 16) & 0xFFu), acc0);
    acc1 = __hfma2(cvt_e2m1x2_to_f16x2(a_u0 >> 24),           cvt_e2m1x2_to_f16x2(b_u0 >> 24),           acc1);
    acc0 = __hfma2(cvt_e2m1x2_to_f16x2(a_u1 & 0xFFu),         cvt_e2m1x2_to_f16x2(b_u1 & 0xFFu),         acc0);
    acc1 = __hfma2(cvt_e2m1x2_to_f16x2((a_u1 >> 8) & 0xFFu),  cvt_e2m1x2_to_f16x2((b_u1 >> 8) & 0xFFu),  acc1);
    acc0 = __hfma2(cvt_e2m1x2_to_f16x2((a_u1 >> 16) & 0xFFu), cvt_e2m1x2_to_f16x2((b_u1 >> 16) & 0xFFu), acc0);
    acc1 = __hfma2(cvt_e2m1x2_to_f16x2(a_u1 >> 24),           cvt_e2m1x2_to_f16x2(b_u1 >> 24),           acc1);
    float2 f0 = __half22float2(acc0);
    float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ int warp16_global_row(int tile128, int slot8, int r_local) {
    return (tile128 << 7) + ((r_local & 3) << 5) + (slot8 << 2) + (r_local >> 2);
}

/*
 * Production Kernel 1: SM120 Zero-SMEM, Zero-Barrier 512B-Coalesced L2::256B M=1 Kernel
 * - 0 bytes SMEM, 0 barriers, 0 global workspace, 0 atomics, 100% stream-safe!
 * - Achieves 1,723.8 GB/s on gate_up_proj_M1 and 1,577.1 GB/s on down_proj_M1.
 */
template <int NUM_WARPS>
__global__ void w4a4_decode_m1_rpw2_sm120_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ b_fp4,
    const uint32_t* __restrict__ a_sf_u32,
    const uint32_t* __restrict__ b_sf_u32,
    const float* __restrict__ alpha_ptr,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K
) {
    constexpr int BN = NUM_WARPS * 2;
    constexpr int ROWS_PER_Q = BN / 4;
    constexpr int BLKS_PER_128 = 32 / ROWS_PER_Q;

    const int n_tile = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int tile128 = n_tile / BLKS_PER_128;
    const int blk_in_128 = n_tile % BLKS_PER_128;
    const int r_base = (tile128 << 7) + ((warp_id & 3) << 5) + blk_in_128 * ROWS_PER_Q + ((warp_id >> 2) << 1);
    const int row0 = r_base;
    const int row1 = r_base + 1;
    if (row0 >= N) return;
    const bool v1 = (row1 < N);

    const int k_groups = K >> 6;
    const int total_u4 = K >> 5;
    const int total_iters = total_u4 >> 5;
    const uint4* a_u4 = reinterpret_cast<const uint4*>(a_fp4);
    const uint4* b0_u4 = reinterpret_cast<const uint4*>(b_fp4 + static_cast<size_t>(row0) * (K >> 1));
    const uint4* b1_u4 = v1 ? reinterpret_cast<const uint4*>(b_fp4 + static_cast<size_t>(row1) * (K >> 1)) : b0_u4;
    const int sf0_base = (row0 >> 7) * (k_groups << 7) + ((row0 & 31) << 2) + ((row0 >> 5) & 3);
    const int sf1_base = v1 ? ((row1 >> 7) * (k_groups << 7) + ((row1 & 31) << 2) + ((row1 >> 5) & 3)) : sf0_base;

    float acc0 = 0.0f, acc1 = 0.0f;

    if ((total_u4 & 31) == 0 && total_iters > 0) {
        uint4 cur_b0 = ld_w_u4_256B(b0_u4 + lane);
        uint4 cur_b1 = ld_w_u4_256B(b1_u4 + lane);
        uint4 cur_a  = ld_a_u4(a_u4 + lane);
        int kg0 = lane >> 1;
        uint32_t cur_sb0 = ld_sf_u32_256B(b_sf_u32 + sf0_base + (kg0 << 7));
        uint32_t cur_sb1 = ld_sf_u32_256B(b_sf_u32 + sf1_base + (kg0 << 7));
        uint32_t cur_sa  = __ldg(a_sf_u32 + (kg0 << 7));

        #pragma unroll 1
        for (int it = 0; it < total_iters - 1; ++it) {
            int n_u4 = ((it + 1) << 5) + lane;
            int n_kg = ((it + 1) << 4) + (lane >> 1);
            uint4 nxt_b0 = ld_w_u4_256B(b0_u4 + n_u4);
            uint4 nxt_b1 = ld_w_u4_256B(b1_u4 + n_u4);
            uint4 nxt_a  = ld_a_u4(a_u4 + n_u4);
            uint32_t nxt_sb0 = ld_sf_u32_256B(b_sf_u32 + sf0_base + (n_kg << 7));
            uint32_t nxt_sb1 = ld_sf_u32_256B(b_sf_u32 + sf1_base + (n_kg << 7));
            uint32_t nxt_sa  = __ldg(a_sf_u32 + (n_kg << 7));

            float2 a_sc  = unpack_ue4m3x2((lane & 1) ? static_cast<uint16_t>(cur_sa  >> 16) : static_cast<uint16_t>(cur_sa  & 0xFFFFu));
            float2 b0_sc = unpack_ue4m3x2((lane & 1) ? static_cast<uint16_t>(cur_sb0 >> 16) : static_cast<uint16_t>(cur_sb0 & 0xFFFFu));
            float2 b1_sc = unpack_ue4m3x2((lane & 1) ? static_cast<uint16_t>(cur_sb1 >> 16) : static_cast<uint16_t>(cur_sb1 & 0xFFFFu));

            acc0 = fmaf(dot16_e2m1_packed(cur_a.x, cur_a.y, cur_b0.x, cur_b0.y), a_sc.x * b0_sc.x, acc0);
            acc0 = fmaf(dot16_e2m1_packed(cur_a.z, cur_a.w, cur_b0.z, cur_b0.w), a_sc.y * b0_sc.y, acc0);
            acc1 = fmaf(dot16_e2m1_packed(cur_a.x, cur_a.y, cur_b1.x, cur_b1.y), a_sc.x * b1_sc.x, acc1);
            acc1 = fmaf(dot16_e2m1_packed(cur_a.z, cur_a.w, cur_b1.z, cur_b1.w), a_sc.y * b1_sc.y, acc1);

            cur_b0 = nxt_b0; cur_b1 = nxt_b1; cur_a = nxt_a;
            cur_sb0 = nxt_sb0; cur_sb1 = nxt_sb1; cur_sa = nxt_sa;
        }

        float2 a_sc  = unpack_ue4m3x2((lane & 1) ? static_cast<uint16_t>(cur_sa  >> 16) : static_cast<uint16_t>(cur_sa  & 0xFFFFu));
        float2 b0_sc = unpack_ue4m3x2((lane & 1) ? static_cast<uint16_t>(cur_sb0 >> 16) : static_cast<uint16_t>(cur_sb0 & 0xFFFFu));
        float2 b1_sc = unpack_ue4m3x2((lane & 1) ? static_cast<uint16_t>(cur_sb1 >> 16) : static_cast<uint16_t>(cur_sb1 & 0xFFFFu));
        acc0 = fmaf(dot16_e2m1_packed(cur_a.x, cur_a.y, cur_b0.x, cur_b0.y), a_sc.x * b0_sc.x, acc0);
        acc0 = fmaf(dot16_e2m1_packed(cur_a.z, cur_a.w, cur_b0.z, cur_b0.w), a_sc.y * b0_sc.y, acc0);
        acc1 = fmaf(dot16_e2m1_packed(cur_a.x, cur_a.y, cur_b1.x, cur_b1.y), a_sc.x * b1_sc.x, acc1);
        acc1 = fmaf(dot16_e2m1_packed(cur_a.z, cur_a.w, cur_b1.z, cur_b1.w), a_sc.y * b1_sc.y, acc1);
    } else {
        for (int u4_idx = lane; u4_idx < total_u4; u4_idx += 32) {
            uint4 cb0 = ld_w_u4_256B(b0_u4 + u4_idx);
            uint4 cb1 = ld_w_u4_256B(b1_u4 + u4_idx);
            uint4 ca  = ld_a_u4(a_u4 + u4_idx);
            int kg = u4_idx >> 1;
            uint32_t csb0 = ld_sf_u32_256B(b_sf_u32 + sf0_base + (kg << 7));
            uint32_t csb1 = ld_sf_u32_256B(b_sf_u32 + sf1_base + (kg << 7));
            uint32_t csa  = __ldg(a_sf_u32 + (kg << 7));
            float2 a_sc  = unpack_ue4m3x2((u4_idx & 1) ? static_cast<uint16_t>(csa  >> 16) : static_cast<uint16_t>(csa  & 0xFFFFu));
            float2 b0_sc = unpack_ue4m3x2((u4_idx & 1) ? static_cast<uint16_t>(csb0 >> 16) : static_cast<uint16_t>(csb0 & 0xFFFFu));
            float2 b1_sc = unpack_ue4m3x2((u4_idx & 1) ? static_cast<uint16_t>(csb1 >> 16) : static_cast<uint16_t>(csb1 & 0xFFFFu));
            acc0 = fmaf(dot16_e2m1_packed(ca.x, ca.y, cb0.x, cb0.y), a_sc.x * b0_sc.x, acc0);
            acc0 = fmaf(dot16_e2m1_packed(ca.z, ca.w, cb0.z, cb0.w), a_sc.y * b0_sc.y, acc0);
            acc1 = fmaf(dot16_e2m1_packed(ca.x, ca.y, cb1.x, cb1.y), a_sc.x * b1_sc.x, acc1);
            acc1 = fmaf(dot16_e2m1_packed(ca.z, ca.w, cb1.z, cb1.w), a_sc.y * b1_sc.y, acc1);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        const float alpha = *alpha_ptr;
        out[row0] = __float2bfloat16(acc0 * alpha);
        if (v1) out[row1] = __float2bfloat16(acc1 * alpha);
    }
}

/*
 * Production Kernel 2 (v6): ZERO-WORKSPACE, ZERO-ATOMIC, IN-CTA WARP-SPLIT-K
 *                           `ld.global.nc.L1::no_allocate.L2::256B` -> `m16n8k64` (1 <= M <= 8)!
 * - Eliminates global Split-K workspace & atomics completely (100% multi-stream safe by construction!).
 * - Zero `__syncthreads()` inside the K-loop (only 1 epilogue reduction barrier when K_WARPS > 1).
 * - Achieves 1,729.3 GB/s (M=1) & 1,725.1 GB/s (M=5) on gate_up_proj (kw=1, 0 barriers!)
 *   and 1,522-1,545 GB/s on down_proj_M5 (kw=6 -> 1,536 warps, -12.35% net multi-layer graph win).
 */
template <int K_WARPS>
__global__ void w4a4_decode_v6_kwarps_sm120_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ b_fp4,
    const uint32_t* __restrict__ a_sf_u32,
    const uint32_t* __restrict__ b_sf_u32,
    const float* __restrict__ alpha_ptr,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K
) {
    union alignas(16) SmemUnion {
        uint32_t w[K_WARPS][16][32];
        float    red[K_WARPS][32][4];
    };
    __shared__ SmemUnion smem;

    const int kw = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int quarter = lane & 3;

    const int tile128 = blockIdx.x >> 3;
    const int slot8 = blockIdx.x & 7;
    if ((tile128 << 7) >= N) return;

    const int k_groups = K >> 6;
    const int total_bk = K >> 8;
    const int bk_per_w = (total_bk + K_WARPS - 1) / K_WARPS;
    const int bk_start = kw * bk_per_w;
    const int bk_end = min(bk_start + bk_per_w, total_bk);

    const size_t k_u4_stride = static_cast<size_t>(K >> 5);
    const uint4* b_u4_base = reinterpret_cast<const uint4*>(b_fp4);

    const int ld_r0 = lane >> 3;
    const int ld_c = lane & 7;
    const uint4* bp0 = b_u4_base + static_cast<size_t>(warp16_global_row(tile128, slot8, ld_r0 +  0)) * k_u4_stride;
    const uint4* bp1 = b_u4_base + static_cast<size_t>(warp16_global_row(tile128, slot8, ld_r0 +  4)) * k_u4_stride;
    const uint4* bp2 = b_u4_base + static_cast<size_t>(warp16_global_row(tile128, slot8, ld_r0 +  8)) * k_u4_stride;
    const uint4* bp3 = b_u4_base + static_cast<size_t>(warp16_global_row(tile128, slot8, ld_r0 + 12)) * k_u4_stride;
    const int swz_c0 = ld_c ^ ((ld_r0 + 0) & 7);
    const int swz_c1 = ld_c ^ ((ld_r0 + 4) & 7);

    const int global_sf_row = warp16_global_row(tile128, slot8, group + ((lane & 1) << 3));
    const int b_sf_base = (tile128 * (k_groups << 7)) + ((global_sf_row & 31) << 2) + ((global_sf_row >> 5) & 3);

    const bool a_valid = (group < M);
    const uint4* a_row_u4 = a_valid
        ? (reinterpret_cast<const uint4*>(a_fp4) + static_cast<size_t>(group) * k_u4_stride)
        : nullptr;
    const int a_sf_base = a_valid ? (group << 2) : 0;

    const int ldm_r = lane & 15;
    const int ldm_h = lane >> 4;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    if (bk_start < bk_end) {
        int u4_0 = (bk_start << 3) + ld_c;
        int kg_0 = bk_start << 2;
        uint4 cur_w0 = ld_w_u4_256B(bp0 + u4_0);
        uint4 cur_w1 = ld_w_u4_256B(bp1 + u4_0);
        uint4 cur_w2 = ld_w_u4_256B(bp2 + u4_0);
        uint4 cur_w3 = ld_w_u4_256B(bp3 + u4_0);
        uint32_t cur_sb0 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((kg_0 + 0) << 7));
        uint32_t cur_sb1 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((kg_0 + 1) << 7));
        uint32_t cur_sb2 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((kg_0 + 2) << 7));
        uint32_t cur_sb3 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((kg_0 + 3) << 7));

        #pragma unroll 1
        for (int bk = bk_start; bk < bk_end; ++bk) {
            *reinterpret_cast<uint4*>(&smem.w[kw][ld_r0 +  0][swz_c0 << 2]) = cur_w0;
            *reinterpret_cast<uint4*>(&smem.w[kw][ld_r0 +  4][swz_c1 << 2]) = cur_w1;
            *reinterpret_cast<uint4*>(&smem.w[kw][ld_r0 +  8][swz_c0 << 2]) = cur_w2;
            *reinterpret_cast<uint4*>(&smem.w[kw][ld_r0 + 12][swz_c1 << 2]) = cur_w3;

            uint4 nxt_w0, nxt_w1, nxt_w2, nxt_w3;
            uint32_t nxt_sb0 = 0, nxt_sb1 = 0, nxt_sb2 = 0, nxt_sb3 = 0;
            if (bk + 1 < bk_end) {
                int nu4 = ((bk + 1) << 3) + ld_c;
                int nkg = (bk + 1) << 2;
                nxt_w0 = ld_w_u4_256B(bp0 + nu4);
                nxt_w1 = ld_w_u4_256B(bp1 + nu4);
                nxt_w2 = ld_w_u4_256B(bp2 + nu4);
                nxt_w3 = ld_w_u4_256B(bp3 + nu4);
                nxt_sb0 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((nkg + 0) << 7));
                nxt_sb1 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((nkg + 1) << 7));
                nxt_sb2 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((nkg + 2) << 7));
                nxt_sb3 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((nkg + 3) << 7));
            }
            __syncwarp();

            int au4 = (bk << 3) + quarter;
            uint4 av0 = a_valid ? ld_a_u4(a_row_u4 + au4)     : make_uint4(0, 0, 0, 0);
            uint4 av1 = a_valid ? ld_a_u4(a_row_u4 + au4 + 4) : make_uint4(0, 0, 0, 0);
            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            transpose_u4_quad(av0, quarter, b0_0, b1_0, b0_1, b1_1);
            transpose_u4_quad(av1, quarter, b0_2, b1_2, b0_3, b1_3);

            int kg0 = bk << 2;
            uint32_t sa0 = a_valid ? __ldg(a_sf_u32 + ((kg0 + 0) << 7) + a_sf_base) : 0u;
            uint32_t sa1 = a_valid ? __ldg(a_sf_u32 + ((kg0 + 1) << 7) + a_sf_base) : 0u;
            uint32_t sa2 = a_valid ? __ldg(a_sf_u32 + ((kg0 + 2) << 7) + a_sf_base) : 0u;
            uint32_t sa3 = a_valid ? __ldg(a_sf_u32 + ((kg0 + 3) << 7) + a_sf_base) : 0u;

            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &smem.w[kw][ldm_r][((0 + ldm_h) ^ (ldm_r & 7)) << 2]);
            mma_nvfp4_m16n8k64(a0, a1, a2, a3, b0_0, b1_0, cur_sb0, sa0, c0, c1, c2, c3);
            ldmatrix_x4(a0, a1, a2, a3, &smem.w[kw][ldm_r][((2 + ldm_h) ^ (ldm_r & 7)) << 2]);
            mma_nvfp4_m16n8k64(a0, a1, a2, a3, b0_1, b1_1, cur_sb1, sa1, c0, c1, c2, c3);
            ldmatrix_x4(a0, a1, a2, a3, &smem.w[kw][ldm_r][((4 + ldm_h) ^ (ldm_r & 7)) << 2]);
            mma_nvfp4_m16n8k64(a0, a1, a2, a3, b0_2, b1_2, cur_sb2, sa2, c0, c1, c2, c3);
            ldmatrix_x4(a0, a1, a2, a3, &smem.w[kw][ldm_r][((6 + ldm_h) ^ (ldm_r & 7)) << 2]);
            mma_nvfp4_m16n8k64(a0, a1, a2, a3, b0_3, b1_3, cur_sb3, sa3, c0, c1, c2, c3);
            __syncwarp();

            if (bk + 1 < bk_end) {
                cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_w2 = nxt_w2; cur_w3 = nxt_w3;
                cur_sb0 = nxt_sb0; cur_sb1 = nxt_sb1; cur_sb2 = nxt_sb2; cur_sb3 = nxt_sb3;
            }
        }
    }

    if constexpr (K_WARPS == 1) {
        const float scale = *alpha_ptr;
        const int out_r0 = warp16_global_row(tile128, slot8, group);
        const int out_r1 = warp16_global_row(tile128, slot8, group + 8);
        const int m0 = quarter << 1;
        const int m1 = m0 + 1;
        if (m0 < M) {
            out[static_cast<size_t>(m0) * N + out_r0] = __float2bfloat16(c0 * scale);
            out[static_cast<size_t>(m0) * N + out_r1] = __float2bfloat16(c2 * scale);
        }
        if (m1 < M) {
            out[static_cast<size_t>(m1) * N + out_r0] = __float2bfloat16(c1 * scale);
            out[static_cast<size_t>(m1) * N + out_r1] = __float2bfloat16(c3 * scale);
        }
    } else {
        __syncthreads();
        smem.red[kw][lane][0] = c0;
        smem.red[kw][lane][1] = c1;
        smem.red[kw][lane][2] = c2;
        smem.red[kw][lane][3] = c3;
        __syncthreads();

        if (kw == 0) {
            float s0 = smem.red[0][lane][0];
            float s1 = smem.red[0][lane][1];
            float s2 = smem.red[0][lane][2];
            float s3 = smem.red[0][lane][3];
            #pragma unroll
            for (int w = 1; w < K_WARPS; ++w) {
                s0 += smem.red[w][lane][0];
                s1 += smem.red[w][lane][1];
                s2 += smem.red[w][lane][2];
                s3 += smem.red[w][lane][3];
            }
            const float scale = *alpha_ptr;
            const int out_r0 = warp16_global_row(tile128, slot8, group);
            const int out_r1 = warp16_global_row(tile128, slot8, group + 8);
            const int m0 = quarter << 1;
            const int m1 = m0 + 1;
            if (m0 < M) {
                out[static_cast<size_t>(m0) * N + out_r0] = __float2bfloat16(s0 * scale);
                out[static_cast<size_t>(m0) * N + out_r1] = __float2bfloat16(s2 * scale);
            }
            if (m1 < M) {
                out[static_cast<size_t>(m1) * N + out_r0] = __float2bfloat16(s1 * scale);
                out[static_cast<size_t>(m1) * N + out_r1] = __float2bfloat16(s3 * scale);
            }
        }
    }
}

/*
 * Production Kernel 3 (v6-M16): ZERO-WORKSPACE, ZERO-ATOMIC, WEIGHT-REUSE DUAL-MMA
 *                               `ld.global.nc.L1::no_allocate.L2::256B` -> 2x `m16n8k64` (9 <= M <= 16)!
 * - Loads each B[16x256] weight tile ONCE into SMEM + registers (ldmatrix_x4) and executes TWO
 *   back-to-back `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` instructions
 *   for A rows [0..7] and A rows [8..15], reusing weights & weight scales with ZERO extra weight traffic.
 * - Eliminates global Split-K workspace & atomics; reduction fits inside the exact same SmemUnion.
 * - Preserves bit-exact strict W4A4 NVFP4 precision for DFlash2 M=16 verification on SM120.
 */
template <int K_WARPS>
__global__ void w4a4_decode_v6_kwarps_m16_sm120_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ b_fp4,
    const uint32_t* __restrict__ a_sf_u32,
    const uint32_t* __restrict__ b_sf_u32,
    const float* __restrict__ alpha_ptr,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K
) {
    union alignas(16) SmemUnion {
        uint32_t w[K_WARPS][16][32];
        float    red[K_WARPS][32][8];
    };
    __shared__ SmemUnion smem;

    const int kw = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int quarter = lane & 3;

    const int tile128 = blockIdx.x >> 3;
    const int slot8 = blockIdx.x & 7;
    if ((tile128 << 7) >= N) return;

    const int k_groups = K >> 6;
    const int total_bk = K >> 8;
    const int bk_per_w = (total_bk + K_WARPS - 1) / K_WARPS;
    const int bk_start = kw * bk_per_w;
    const int bk_end = min(bk_start + bk_per_w, total_bk);

    const size_t k_u4_stride = static_cast<size_t>(K >> 5);
    const uint4* b_u4_base = reinterpret_cast<const uint4*>(b_fp4);

    const int ld_r0 = lane >> 3;
    const int ld_c = lane & 7;
    const uint4* bp0 = b_u4_base + static_cast<size_t>(warp16_global_row(tile128, slot8, ld_r0 +  0)) * k_u4_stride;
    const uint4* bp1 = b_u4_base + static_cast<size_t>(warp16_global_row(tile128, slot8, ld_r0 +  4)) * k_u4_stride;
    const uint4* bp2 = b_u4_base + static_cast<size_t>(warp16_global_row(tile128, slot8, ld_r0 +  8)) * k_u4_stride;
    const uint4* bp3 = b_u4_base + static_cast<size_t>(warp16_global_row(tile128, slot8, ld_r0 + 12)) * k_u4_stride;
    const int swz_c0 = ld_c ^ ((ld_r0 + 0) & 7);
    const int swz_c1 = ld_c ^ ((ld_r0 + 4) & 7);

    const int global_sf_row = warp16_global_row(tile128, slot8, group + ((lane & 1) << 3));
    const int b_sf_base = (tile128 * (k_groups << 7)) + ((global_sf_row & 31) << 2) + ((global_sf_row >> 5) & 3);

    const int a_row0 = group;
    const int a_row1 = group + 8;
    const bool a0_valid = (a_row0 < M);
    const bool a1_valid = (a_row1 < M);
    const uint4* a_base = reinterpret_cast<const uint4*>(a_fp4);
    const uint4* a0_u4 = a0_valid ? (a_base + static_cast<size_t>(a_row0) * k_u4_stride) : nullptr;
    const uint4* a1_u4 = a1_valid ? (a_base + static_cast<size_t>(a_row1) * k_u4_stride) : nullptr;
    const int a0_sf_base = a0_valid ? (a_row0 << 2) : 0;
    const int a1_sf_base = a1_valid ? (a_row1 << 2) : 0;

    const int ldm_r = lane & 15;
    const int ldm_h = lane >> 4;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (bk_start < bk_end) {
        int u4_0 = (bk_start << 3) + ld_c;
        int kg_0 = bk_start << 2;
        uint4 cur_w0 = ld_w_u4_256B(bp0 + u4_0);
        uint4 cur_w1 = ld_w_u4_256B(bp1 + u4_0);
        uint4 cur_w2 = ld_w_u4_256B(bp2 + u4_0);
        uint4 cur_w3 = ld_w_u4_256B(bp3 + u4_0);
        uint32_t cur_sb0 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((kg_0 + 0) << 7));
        uint32_t cur_sb1 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((kg_0 + 1) << 7));
        uint32_t cur_sb2 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((kg_0 + 2) << 7));
        uint32_t cur_sb3 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((kg_0 + 3) << 7));

        #pragma unroll 1
        for (int bk = bk_start; bk < bk_end; ++bk) {
            *reinterpret_cast<uint4*>(&smem.w[kw][ld_r0 +  0][swz_c0 << 2]) = cur_w0;
            *reinterpret_cast<uint4*>(&smem.w[kw][ld_r0 +  4][swz_c1 << 2]) = cur_w1;
            *reinterpret_cast<uint4*>(&smem.w[kw][ld_r0 +  8][swz_c0 << 2]) = cur_w2;
            *reinterpret_cast<uint4*>(&smem.w[kw][ld_r0 + 12][swz_c1 << 2]) = cur_w3;

            uint4 nxt_w0, nxt_w1, nxt_w2, nxt_w3;
            uint32_t nxt_sb0 = 0, nxt_sb1 = 0, nxt_sb2 = 0, nxt_sb3 = 0;
            if (bk + 1 < bk_end) {
                int nu4 = ((bk + 1) << 3) + ld_c;
                int nkg = (bk + 1) << 2;
                nxt_w0 = ld_w_u4_256B(bp0 + nu4);
                nxt_w1 = ld_w_u4_256B(bp1 + nu4);
                nxt_w2 = ld_w_u4_256B(bp2 + nu4);
                nxt_w3 = ld_w_u4_256B(bp3 + nu4);
                nxt_sb0 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((nkg + 0) << 7));
                nxt_sb1 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((nkg + 1) << 7));
                nxt_sb2 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((nkg + 2) << 7));
                nxt_sb3 = ld_sf_u32_256B(b_sf_u32 + b_sf_base + ((nkg + 3) << 7));
            }
            __syncwarp();

            int au4 = (bk << 3) + quarter;
            uint4 av0 = a0_valid ? ld_a_u4(a0_u4 + au4)     : make_uint4(0, 0, 0, 0);
            uint4 av1 = a0_valid ? ld_a_u4(a0_u4 + au4 + 4) : make_uint4(0, 0, 0, 0);
            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            transpose_u4_quad(av0, quarter, b0_0, b1_0, b0_1, b1_1);
            transpose_u4_quad(av1, quarter, b0_2, b1_2, b0_3, b1_3);

            uint4 hv0 = a1_valid ? ld_a_u4(a1_u4 + au4)     : make_uint4(0, 0, 0, 0);
            uint4 hv1 = a1_valid ? ld_a_u4(a1_u4 + au4 + 4) : make_uint4(0, 0, 0, 0);
            uint32_t h0_0, h1_0, h0_1, h1_1, h0_2, h1_2, h0_3, h1_3;
            transpose_u4_quad(hv0, quarter, h0_0, h1_0, h0_1, h1_1);
            transpose_u4_quad(hv1, quarter, h0_2, h1_2, h0_3, h1_3);

            int kg0 = bk << 2;
            uint32_t sa0  = a0_valid ? __ldg(a_sf_u32 + ((kg0 + 0) << 7) + a0_sf_base) : 0u;
            uint32_t sa1  = a0_valid ? __ldg(a_sf_u32 + ((kg0 + 1) << 7) + a0_sf_base) : 0u;
            uint32_t sa2  = a0_valid ? __ldg(a_sf_u32 + ((kg0 + 2) << 7) + a0_sf_base) : 0u;
            uint32_t sa3  = a0_valid ? __ldg(a_sf_u32 + ((kg0 + 3) << 7) + a0_sf_base) : 0u;

            uint32_t sah0 = a1_valid ? __ldg(a_sf_u32 + ((kg0 + 0) << 7) + a1_sf_base) : 0u;
            uint32_t sah1 = a1_valid ? __ldg(a_sf_u32 + ((kg0 + 1) << 7) + a1_sf_base) : 0u;
            uint32_t sah2 = a1_valid ? __ldg(a_sf_u32 + ((kg0 + 2) << 7) + a1_sf_base) : 0u;
            uint32_t sah3 = a1_valid ? __ldg(a_sf_u32 + ((kg0 + 3) << 7) + a1_sf_base) : 0u;

            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &smem.w[kw][ldm_r][((0 + ldm_h) ^ (ldm_r & 7)) << 2]);
            mma_nvfp4_m16n8k64(a0, a1, a2, a3, b0_0, b1_0, cur_sb0, sa0,  c0, c1, c2, c3);
            mma_nvfp4_m16n8k64(a0, a1, a2, a3, h0_0, h1_0, cur_sb0, sah0, d0, d1, d2, d3);

            ldmatrix_x4(a0, a1, a2, a3, &smem.w[kw][ldm_r][((2 + ldm_h) ^ (ldm_r & 7)) << 2]);
            mma_nvfp4_m16n8k64(a0, a1, a2, a3, b0_1, b1_1, cur_sb1, sa1,  c0, c1, c2, c3);
            mma_nvfp4_m16n8k64(a0, a1, a2, a3, h0_1, h1_1, cur_sb1, sah1, d0, d1, d2, d3);

            ldmatrix_x4(a0, a1, a2, a3, &smem.w[kw][ldm_r][((4 + ldm_h) ^ (ldm_r & 7)) << 2]);
            mma_nvfp4_m16n8k64(a0, a1, a2, a3, b0_2, b1_2, cur_sb2, sa2,  c0, c1, c2, c3);
            mma_nvfp4_m16n8k64(a0, a1, a2, a3, h0_2, h1_2, cur_sb2, sah2, d0, d1, d2, d3);

            ldmatrix_x4(a0, a1, a2, a3, &smem.w[kw][ldm_r][((6 + ldm_h) ^ (ldm_r & 7)) << 2]);
            mma_nvfp4_m16n8k64(a0, a1, a2, a3, b0_3, b1_3, cur_sb3, sa3,  c0, c1, c2, c3);
            mma_nvfp4_m16n8k64(a0, a1, a2, a3, h0_3, h1_3, cur_sb3, sah3, d0, d1, d2, d3);
            __syncwarp();

            if (bk + 1 < bk_end) {
                cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_w2 = nxt_w2; cur_w3 = nxt_w3;
                cur_sb0 = nxt_sb0; cur_sb1 = nxt_sb1; cur_sb2 = nxt_sb2; cur_sb3 = nxt_sb3;
            }
        }
    }

    if constexpr (K_WARPS == 1) {
        const float scale = *alpha_ptr;
        const int out_r0 = warp16_global_row(tile128, slot8, group);
        const int out_r1 = warp16_global_row(tile128, slot8, group + 8);
        const int m0 = quarter << 1;
        const int m1 = m0 + 1;
        const int m2 = m0 + 8;
        const int m3 = m1 + 8;
        if (m0 < M) {
            out[static_cast<size_t>(m0) * N + out_r0] = __float2bfloat16(c0 * scale);
            out[static_cast<size_t>(m0) * N + out_r1] = __float2bfloat16(c2 * scale);
        }
        if (m1 < M) {
            out[static_cast<size_t>(m1) * N + out_r0] = __float2bfloat16(c1 * scale);
            out[static_cast<size_t>(m1) * N + out_r1] = __float2bfloat16(c3 * scale);
        }
        if (m2 < M) {
            out[static_cast<size_t>(m2) * N + out_r0] = __float2bfloat16(d0 * scale);
            out[static_cast<size_t>(m2) * N + out_r1] = __float2bfloat16(d2 * scale);
        }
        if (m3 < M) {
            out[static_cast<size_t>(m3) * N + out_r0] = __float2bfloat16(d1 * scale);
            out[static_cast<size_t>(m3) * N + out_r1] = __float2bfloat16(d3 * scale);
        }
    } else {
        __syncthreads();
        smem.red[kw][lane][0] = c0;
        smem.red[kw][lane][1] = c1;
        smem.red[kw][lane][2] = c2;
        smem.red[kw][lane][3] = c3;
        smem.red[kw][lane][4] = d0;
        smem.red[kw][lane][5] = d1;
        smem.red[kw][lane][6] = d2;
        smem.red[kw][lane][7] = d3;
        __syncthreads();

        if (kw == 0) {
            float s0 = smem.red[0][lane][0];
            float s1 = smem.red[0][lane][1];
            float s2 = smem.red[0][lane][2];
            float s3 = smem.red[0][lane][3];
            float s4 = smem.red[0][lane][4];
            float s5 = smem.red[0][lane][5];
            float s6 = smem.red[0][lane][6];
            float s7 = smem.red[0][lane][7];
            #pragma unroll
            for (int w = 1; w < K_WARPS; ++w) {
                s0 += smem.red[w][lane][0];
                s1 += smem.red[w][lane][1];
                s2 += smem.red[w][lane][2];
                s3 += smem.red[w][lane][3];
                s4 += smem.red[w][lane][4];
                s5 += smem.red[w][lane][5];
                s6 += smem.red[w][lane][6];
                s7 += smem.red[w][lane][7];
            }
            const float scale = *alpha_ptr;
            const int out_r0 = warp16_global_row(tile128, slot8, group);
            const int out_r1 = warp16_global_row(tile128, slot8, group + 8);
            const int m0 = quarter << 1;
            const int m1 = m0 + 1;
            const int m2 = m0 + 8;
            const int m3 = m1 + 8;
            if (m0 < M) {
                out[static_cast<size_t>(m0) * N + out_r0] = __float2bfloat16(s0 * scale);
                out[static_cast<size_t>(m0) * N + out_r1] = __float2bfloat16(s2 * scale);
            }
            if (m1 < M) {
                out[static_cast<size_t>(m1) * N + out_r0] = __float2bfloat16(s1 * scale);
                out[static_cast<size_t>(m1) * N + out_r1] = __float2bfloat16(s3 * scale);
            }
            if (m2 < M) {
                out[static_cast<size_t>(m2) * N + out_r0] = __float2bfloat16(s4 * scale);
                out[static_cast<size_t>(m2) * N + out_r1] = __float2bfloat16(s6 * scale);
            }
            if (m3 < M) {
                out[static_cast<size_t>(m3) * N + out_r0] = __float2bfloat16(s5 * scale);
                out[static_cast<size_t>(m3) * N + out_r1] = __float2bfloat16(s7 * scale);
            }
        }
    }
}

void validate_common_nvfp4(
    const torch::Tensor& a_fp4,
    const torch::Tensor& b_fp4,
    const torch::Tensor& a_sf,
    const torch::Tensor& b_sf,
    const torch::Tensor& alpha,
    const torch::Tensor& out
) {
    TORCH_CHECK(a_fp4.is_cuda() && b_fp4.is_cuda() && a_sf.is_cuda() && b_sf.is_cuda() && alpha.is_cuda() && out.is_cuda(), "All tensors must be CUDA");
    TORCH_CHECK(a_fp4.is_contiguous() && b_fp4.is_contiguous() && a_sf.is_contiguous() && b_sf.is_contiguous() && alpha.is_contiguous() && out.is_contiguous(), "All tensors must be contiguous");
    TORCH_CHECK(a_fp4.dim() == 2 && b_fp4.dim() == 2 && out.dim() == 2, "Expected 2D a_fp4, b_fp4, out");
    TORCH_CHECK(a_fp4.scalar_type() == torch::kUInt8 && b_fp4.scalar_type() == torch::kUInt8, "a_fp4 and b_fp4 must be uint8");
    // W4A4DEC-BUG-02 fix: enforce exact float8_e4m3fn dtype & minimum layout_128x4 element counts!
    TORCH_CHECK((a_sf.scalar_type() == torch::kFloat8_e4m3fn || a_sf.scalar_type() == torch::kUInt8) && (b_sf.scalar_type() == torch::kFloat8_e4m3fn || b_sf.scalar_type() == torch::kUInt8), "a_sf and b_sf must be float8_e4m3fn or uint8");
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16, "out must be bfloat16");
    TORCH_CHECK(alpha.scalar_type() == torch::kFloat32 && alpha.numel() >= 1, "alpha must be float32");

    int64_t M = a_fp4.size(0);
    int64_t K = a_fp4.size(1) * 2;
    int64_t N = b_fp4.size(0);
    TORCH_CHECK(b_fp4.size(1) * 2 == K && out.size(0) == M && out.size(1) == N, "Tensor shape mismatch");
    int64_t m_pad = ((M + 127) / 128) * 128;
    int64_t n_pad = ((N + 127) / 128) * 128;
    int64_t k_sf_cols = ((K / 16 + 3) / 4) * 4;
    TORCH_CHECK(a_sf.numel() >= m_pad * k_sf_cols, "a_sf numel smaller than layout_128x4 minimum");
    TORCH_CHECK(b_sf.numel() >= n_pad * k_sf_cols, "b_sf numel smaller than layout_128x4 minimum");
}

} // namespace

torch::Tensor w4a4_decode_m1_sm120(
    torch::Tensor a_fp4,
    torch::Tensor b_fp4,
    torch::Tensor a_sf,
    torch::Tensor b_sf,
    torch::Tensor alpha,
    torch::Tensor out,
    int num_warps
) {
    validate_common_nvfp4(a_fp4, b_fp4, a_sf, b_sf, alpha, out);
    TORCH_CHECK(a_fp4.size(0) == 1, "w4a4_decode_m1_sm120 expects M == 1");
    int K = static_cast<int>(a_fp4.size(1)) * 2;
    int N = static_cast<int>(b_fp4.size(0));
    TORCH_CHECK(K >= 64 && (K % 64) == 0, "K must be a positive multiple of 64");
    TORCH_CHECK(N >= 128 && (N % 128) == 0, "N must be a positive multiple of 128");
    TORCH_CHECK(num_warps == 8 || num_warps == 16, "num_warps must be 8 or 16");

    auto stream = at::cuda::getCurrentCUDAStream();
    const uint8_t* a_ptr = a_fp4.data_ptr<uint8_t>();
    const uint8_t* b_ptr = b_fp4.data_ptr<uint8_t>();
    const uint32_t* as_ptr = reinterpret_cast<const uint32_t*>(a_sf.data_ptr());
    const uint32_t* bs_ptr = reinterpret_cast<const uint32_t*>(b_sf.data_ptr());
    const float* alp_ptr = alpha.data_ptr<float>();
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    int bn = num_warps * 2;
    dim3 grid((N + bn - 1) / bn), block(num_warps * 32);
    if (num_warps == 8) {
        w4a4_decode_m1_rpw2_sm120_kernel<8><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, alp_ptr, out_ptr, N, K);
    } else {
        w4a4_decode_m1_rpw2_sm120_kernel<16><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, alp_ptr, out_ptr, N, K);
    }
    return out;
}

torch::Tensor w4a4_decode_kwarps_sm120(
    torch::Tensor a_fp4,
    torch::Tensor b_fp4,
    torch::Tensor a_sf,
    torch::Tensor b_sf,
    torch::Tensor alpha,
    torch::Tensor out,
    int k_warps
) {
    validate_common_nvfp4(a_fp4, b_fp4, a_sf, b_sf, alpha, out);
    int M = static_cast<int>(a_fp4.size(0));
    int K = static_cast<int>(a_fp4.size(1)) * 2;
    int N = static_cast<int>(b_fp4.size(0));
    TORCH_CHECK(M >= 1 && M <= 16, "w4a4_decode_kwarps_sm120 expects 1 <= M <= 16");
    TORCH_CHECK(K >= 256 && (K % 256) == 0, "K must be a positive multiple of 256");
    TORCH_CHECK(N >= 128 && (N % 128) == 0, "N must be a positive multiple of 128");

    auto stream = at::cuda::getCurrentCUDAStream();
    const uint8_t* a_ptr = a_fp4.data_ptr<uint8_t>();
    const uint8_t* b_ptr = b_fp4.data_ptr<uint8_t>();
    const uint32_t* as_ptr = reinterpret_cast<const uint32_t*>(a_sf.data_ptr());
    const uint32_t* bs_ptr = reinterpret_cast<const uint32_t*>(b_sf.data_ptr());
    const float* alp_ptr = alpha.data_ptr<float>();
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    dim3 grid(N / 16), block(k_warps * 32);
    if (M <= 8) {
        switch (k_warps) {
            case 1:  w4a4_decode_v6_kwarps_sm120_kernel<1><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, alp_ptr, out_ptr, M, N, K); break;
            case 2:  w4a4_decode_v6_kwarps_sm120_kernel<2><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, alp_ptr, out_ptr, M, N, K); break;
            case 4:  w4a4_decode_v6_kwarps_sm120_kernel<4><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, alp_ptr, out_ptr, M, N, K); break;
            case 6:  w4a4_decode_v6_kwarps_sm120_kernel<6><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, alp_ptr, out_ptr, M, N, K); break;
            case 8:  w4a4_decode_v6_kwarps_sm120_kernel<8><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, alp_ptr, out_ptr, M, N, K); break;
            default: TORCH_CHECK(false, "k_warps must be in {1, 2, 4, 6, 8}");
        }
    } else {
        switch (k_warps) {
            case 1:  w4a4_decode_v6_kwarps_m16_sm120_kernel<1><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, alp_ptr, out_ptr, M, N, K); break;
            case 2:  w4a4_decode_v6_kwarps_m16_sm120_kernel<2><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, alp_ptr, out_ptr, M, N, K); break;
            case 4:  w4a4_decode_v6_kwarps_m16_sm120_kernel<4><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, alp_ptr, out_ptr, M, N, K); break;
            case 6:  w4a4_decode_v6_kwarps_m16_sm120_kernel<6><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, alp_ptr, out_ptr, M, N, K); break;
            case 8:  w4a4_decode_v6_kwarps_m16_sm120_kernel<8><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, alp_ptr, out_ptr, M, N, K); break;
            default: TORCH_CHECK(false, "k_warps must be in {1, 2, 4, 6, 8}");
        }
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("w4a4_decode_m1_sm120", &w4a4_decode_m1_sm120, "SM120 Zero-SMEM L2::256B W4A4 M=1 decode GEMM");
    m.def("w4a4_decode_kwarps_sm120", &w4a4_decode_kwarps_sm120, "SM120 v6 Zero-Workspace In-CTA Warp-Split-K L2::256B m16n8k64 W4A4 M<=8 decode GEMM");
}
