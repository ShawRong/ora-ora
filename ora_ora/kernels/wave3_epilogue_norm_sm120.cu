// ============================================================================
// SM120 Blackwell Fused Inter-Layer Elementwise + Quantization Kernels (v2)
//   1. fused_silu_mul_nvfp4_quant_sm120  ([M, 2*N] BF16 -> NVFP4 + layout_128x4 SF)
//   2. fused_silu_mul_dual_fp4_sm120      ([M, 2*N] BF16 -> row_pair [2M, N/2] FP4 + SF)
//   3. fused_add_rmsnorm_quant_sm120     (4 modes: NVFP4, DUAL_FP4, W8A8_FP8, W8A16_FP16)
// v2 optimizations:
//   - Exact FlashInfer rcp_approx_ftz(sf_dec * rcp_approx_ftz(gsf)) -> 0-diff bit-exact NVFP4!
//   - Exact dual-row gsf * rcp_approx_ftz(sf_dec) -> 0-diff bit-exact DUAL_FP4!
//   - Cooperative parallel uint4 pad-SF zeroing (zero serial loops; 0.15 us at M=1..5, 0 us at M=917)!
//   - SM120 PDL (griddepcontrol), GemmaRMSNorm (1+w) & RMSNorm (w), optional residual & norm_bf16!
// ============================================================================
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ float rcp_approx_ftz(float a) {
    float b;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
    return b;
}

__device__ __forceinline__ uint4 ld_v4_nc(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_v4_ca(const void* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ float bf16_round_f(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float silu_f(float x) {
    return __fdiv_rn(x, 1.0f + expf(-x));
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float a, float b) {
    uint16_t res;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(res) : "f"(a), "f"(b));
    return res;
}

__device__ __forceinline__ uint32_t fp32x8_to_e2m1(const float (&v)[8]) {
    uint32_t val;
    asm volatile(
        "{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "  mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(val)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
          "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return val;
}

__device__ __forceinline__ uint32_t fp32x8_to_e2m1_with_dequant(
    const float (&in)[8], float (&deq)[8]
) {
    uint32_t packed_u32;
    uint32_t f16x2_0, f16x2_1, f16x2_2, f16x2_3;
    asm volatile(
        "{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %6,  %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %8,  %7;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %10, %9;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %12, %11;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "  mov.b32 %4, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(f16x2_0), "=r"(f16x2_1), "=r"(f16x2_2), "=r"(f16x2_3), "=r"(packed_u32)
        : "f"(in[0]), "f"(in[1]), "f"(in[2]), "f"(in[3]),
          "f"(in[4]), "f"(in[5]), "f"(in[6]), "f"(in[7]));
    auto unpack = [](uint32_t u, float& x, float& y) {
        __half2 h2 = *reinterpret_cast<const __half2*>(&u);
        float2 f = __half22float2(h2);
        x = f.x; y = f.y;
    };
    unpack(f16x2_0, deq[0], deq[1]);
    unpack(f16x2_1, deq[2], deq[3]);
    unpack(f16x2_2, deq[4], deq[5]);
    unpack(f16x2_3, deq[6], deq[7]);
    return packed_u32;
}

__device__ __forceinline__ int64_t sf_offset_128x4(int mIdx, int kIdx, int numKTiles) {
    int mTile = mIdx >> 7;
    int kTile = kIdx >> 2;
    int outerM = mIdx & 31;
    int innerM = (mIdx & 127) >> 5;
    int innerK = kIdx & 3;
    return (static_cast<int64_t>(mTile) * numKTiles + kTile) * 512
         + outerM * 16 + innerM * 4 + innerK;
}

__device__ __forceinline__ uint8_t encode_sf_e4m3(float sf_val, float& sf_decoded) {
    __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(sf_val);
    sf_decoded = float(tmp);
    uint8_t b;
    reinterpret_cast<__nv_fp8_e4m3&>(b) = tmp;
    return b;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Exact FlashInfer NVFP4 quant (8 elems/lane, paired with lane^1)
__device__ __forceinline__ uint32_t quant8_pair_nvfp4(
    const float (&y)[8], float gsf, float inv_gsf, uint8_t& sf_byte_out
) {
    float lmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(y[i]));
    float vmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
    float sf_val = gsf * (vmax * rcp_approx_ftz(6.0f));
    float sf_dec;
    sf_byte_out = encode_sf_e4m3(sf_val, sf_dec);
    float out_scale = (sf_dec != 0.0f) ? rcp_approx_ftz(sf_dec * inv_gsf) : 0.0f;
    float sc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) sc[i] = y[i] * out_scale;
    return fp32x8_to_e2m1(sc);
}

// Exact dual-row dual_fp4 quant (8 elems/lane, paired with lane^1)
__device__ __forceinline__ void quant8_pair_dual_fp4(
    const float (&y)[8], float gsf_base, float gsf_res,
    uint32_t& base_fp4, uint32_t& res_fp4,
    uint8_t& base_sf_byte, uint8_t& res_sf_byte
) {
    float lmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(y[i]));
    float vmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
    float sf_val = gsf_base * (vmax * rcp_approx_ftz(6.0f));
    float sf_dec;
    base_sf_byte = encode_sf_e4m3(sf_val, sf_dec);
    float out_scale = (sf_dec != 0.0f) ? (gsf_base * rcp_approx_ftz(sf_dec)) : 0.0f;

    float sc[8], deq[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) sc[i] = y[i] * out_scale;
    base_fp4 = fp32x8_to_e2m1_with_dequant(sc, deq);

    float inv_scale = (out_scale != 0.0f) ? rcp_approx_ftz(out_scale) : 0.0f;
    float res[8];
    float rmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        res[i] = y[i] - deq[i] * inv_scale;
        rmax = fmaxf(rmax, fabsf(res[i]));
    }
    float vrmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
    float rsf_val = gsf_res * (vrmax * rcp_approx_ftz(6.0f));
    float rsf_dec;
    res_sf_byte = encode_sf_e4m3(rsf_val, rsf_dec);
    float rout_scale = (rsf_dec != 0.0f) ? (gsf_res * rcp_approx_ftz(rsf_dec)) : 0.0f;
    float rsc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) rsc[i] = res[i] * rout_scale;
    res_fp4 = fp32x8_to_e2m1(rsc);
}

// Pack 4 SF bytes from lanes (base+0,2,4,6); when m_out_rows <= 32, write uint4{packed,0,0,0}
// to zero innerM=1,2,3 in the SAME 16B coalesced transaction!
__device__ __forceinline__ void store_sf_packed4(
    uint8_t* sf_out, int mIdx, int kGrpBase, int numKTiles, uint8_t my_sf, int lane, bool small_m_tile, bool active = true
) {
    uint32_t b0 = my_sf;
    uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 2);
    uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 4);
    uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 6);
    if (active && (lane & 7) == 0) {
        uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        int64_t off = sf_offset_128x4(mIdx, kGrpBase, numKTiles);
        if (small_m_tile) {
            *reinterpret_cast<uint4*>(sf_out + off) = make_uint4(packed, 0u, 0u, 0u);
        } else {
            *reinterpret_cast<uint32_t*>(sf_out + off) = packed;
        }
    }
}

// Cooperative zeroing of trailing pad SF rows distributed across all row-CTAs!
__device__ __forceinline__ void zero_pad_sf_coop(
    uint8_t* sf_out, int cta_row_id, int cta_row_stride,
    int m_out_rows, int m_pad_rows, int kGrpBase, int numKTiles, int lane
) {
    if ((lane & 7) != 0) return;
    if (m_out_rows <= 32) {
        // innerM=1,2,3 for outerM < m_out_rows already zeroed by uint4{packed,0,0,0}!
        // Only outerM in [m_out_rows .. 31] need uint4(0,0,0,0)!
        for (int om = m_out_rows + cta_row_id; om < 32; om += cta_row_stride) {
            int64_t off = static_cast<int64_t>(kGrpBase >> 2) * 512 + om * 16;
            *reinterpret_cast<uint4*>(sf_out + off) = make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
        for (int pr = m_out_rows + cta_row_id; pr < m_pad_rows; pr += cta_row_stride) {
            int64_t off = sf_offset_128x4(pr, kGrpBase, numKTiles);
            *reinterpret_cast<uint32_t*>(sf_out + off) = 0u;
        }
    }
}

// ============================================================================
// KERNEL 1 & 2: Fused SiLU*Mul + NVFP4 (IS_DUAL_ROW=false) / DUAL_FP4 (IS_DUAL_ROW=true)
// ============================================================================
template <bool IS_DUAL_ROW, bool USE_PDL, bool HAS_PQS, bool USE_CACHED_LOAD>
__global__ void __launch_bounds__(256)
fused_silu_mul_fp4_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, 2*N]
    const __nv_bfloat16* __restrict__ pqs,    // [N] optional AWQ pre_quant_scale
    const float* __restrict__ global_sf,      // [1] or [2]
    uint8_t* __restrict__ out_fp4,            // [M, N/2] or [2*M, N/2]
    uint8_t* __restrict__ out_sf,             // [round_up(M_out, 128), N/16]
    int M,
    int N,
    int num_sf_scales
) {
    if constexpr (USE_PDL) asm volatile("griddepcontrol.wait;");
    const int row = blockIdx.y;
    const int col8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = col8 * 8;
    if ((col8 & ~31) * 8 >= N) return;  // warp-uniform early exit!
    const bool active = (col < N);

    const int lane = threadIdx.x & 31;
    const int numKTiles = (N + 63) >> 6;
    const int kGrp = col >> 4;
    const int m_out_rows = IS_DUAL_ROW ? (2 * M) : M;
    const int m_pad_rows = ((m_out_rows + 127) >> 7) << 7;
    const bool small_m = (m_out_rows <= 32);

    if (row < M) {
        const float gsf_base = global_sf[0];
        float y[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (active) {
            const int64_t row_off = static_cast<int64_t>(row) * (2 * N);
            const uint4 g_raw = USE_CACHED_LOAD ? ld_v4_ca(x + row_off + col) : ld_v4_nc(x + row_off + col);
            const uint4 u_raw = USE_CACHED_LOAD ? ld_v4_ca(x + row_off + N + col) : ld_v4_nc(x + row_off + N + col);
            const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
            const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&u_raw);
            if constexpr (HAS_PQS) {
                const uint4 w_raw = ld_v4_ca(pqs + col);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gb[i]);
                    float2 uf = __bfloat1622float2(ub[i]);
                    __nv_bfloat16 s0 = __float2bfloat16_rn(silu_f(gf.x) * uf.x);
                    __nv_bfloat16 s1 = __float2bfloat16_rn(silu_f(gf.y) * uf.y);
                    y[2 * i + 0] = __bfloat162float(s0 * wb[i].x);
                    y[2 * i + 1] = __bfloat162float(s1 * wb[i].y);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gb[i]);
                    float2 uf = __bfloat1622float2(ub[i]);
                    y[2 * i + 0] = bf16_round_f(silu_f(gf.x) * uf.x);
                    y[2 * i + 1] = bf16_round_f(silu_f(gf.y) * uf.y);
                }
            }
        }

        if constexpr (!IS_DUAL_ROW) {
            const float inv_gsf = rcp_approx_ftz(gsf_base);
            uint8_t sf_b;
            uint32_t fp4 = quant8_pair_nvfp4(y, gsf_base, inv_gsf, sf_b);
            if (active) *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<int64_t>(row) * (N >> 1) + (col >> 1)) = fp4;
            store_sf_packed4(out_sf, row, kGrp, numKTiles, sf_b, lane, small_m, active);
        } else {
            const float gsf_res = (num_sf_scales > 1) ? global_sf[1] : gsf_base;
            uint32_t b_fp4, r_fp4;
            uint8_t b_sf, r_sf;
            quant8_pair_dual_fp4(y, gsf_base, gsf_res, b_fp4, r_fp4, b_sf, r_sf);
            const int64_t stride_fp4 = N >> 1;
            if (active) {
                *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<int64_t>(2 * row) * stride_fp4 + (col >> 1)) = b_fp4;
                *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<int64_t>(2 * row + 1) * stride_fp4 + (col >> 1)) = r_fp4;
            }
            store_sf_packed4(out_sf, 2 * row, kGrp, numKTiles, b_sf, lane, small_m, active);
            store_sf_packed4(out_sf, 2 * row + 1, kGrp, numKTiles, r_sf, lane, small_m, active);
        }
    }

    if (active) zero_pad_sf_coop(out_sf, row, gridDim.y, m_out_rows, m_pad_rows, kGrp, numKTiles, lane);
    if constexpr (USE_PDL) asm volatile("griddepcontrol.launch_dependents;");
}

// ============================================================================
// KERNEL 3: Unified Fused Add + GemmaRMSNorm/RMSNorm + Quant/Prep (v2)
// ============================================================================
template <int MODE, bool ADD_ONE_WEIGHT, bool HAS_RESIDUAL, bool WRITE_NORM_BF16, bool USE_PDL>
__global__ void __launch_bounds__(256)
fused_add_rmsnorm_quant_sm120_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ global_sf,
    void* __restrict__ out_main,
    void* __restrict__ out_scale,
    __nv_bfloat16* __restrict__ norm_bf16_out,
    int M,
    int K,
    float eps,
    int num_sf_scales
) {
    if constexpr (USE_PDL) asm volatile("griddepcontrol.wait;");
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // For NVFP4 / DUAL_FP4 small-M cooperative pad-SF zeroing, extra CTAs (row >= M) ONLY zero pad SF!
    if constexpr (MODE == 0 || MODE == 1) {
        if (row >= M) {
            constexpr bool IS_DUAL_ROW = (MODE == 1);
            uint8_t* sf_ptr = reinterpret_cast<uint8_t*>(out_scale);
            const int numKTiles = (K + 63) >> 6;
            const int m_out_rows = IS_DUAL_ROW ? (2 * M) : M;
            const int m_pad_rows = ((m_out_rows + 127) >> 7) << 7;
            if (K == 4096) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int col = wid * 512 + c * 256 + lane * 8;
                    zero_pad_sf_coop(sf_ptr, row, gridDim.x, m_out_rows, m_pad_rows, col >> 4, numKTiles, lane);
                }
            } else {
                for (int base = wid * 256; base < K; base += 8 * 256) {
                    const int col = base + lane * 8;
                    if (col < K) zero_pad_sf_coop(sf_ptr, row, gridDim.x, m_out_rows, m_pad_rows, col >> 4, numKTiles, lane);
                }
            }
            if constexpr (USE_PDL) asm volatile("griddepcontrol.launch_dependents;");
            return;
        }
    } else {
        if (row >= M) return;
    }

    const __nv_bfloat16* h_row = hidden + static_cast<int64_t>(row) * K;
    __nv_bfloat16* r_row = HAS_RESIDUAL ? (residual + static_cast<int64_t>(row) * K) : nullptr;

    __shared__ float smem_sq[8];
    __shared__ float smem_rstd;

    if (K == 4096) {
        float rf[16];
        float wf[16];
        float lsq = 0.0f;

        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = wid * 512 + c * 256 + lane * 8;
            const uint4 hu = ld_v4_nc(h_row + col);
            const uint4 wu = __ldg(reinterpret_cast<const uint4*>(weight + col));
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hu);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);

            if constexpr (HAS_RESIDUAL) {
                const uint4 ru = *reinterpret_cast<const uint4*>(r_row + col);
                const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
                uint4 r_new_u;
                __nv_bfloat162* rnb = reinterpret_cast<__nv_bfloat162*>(&r_new_u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 hf = __bfloat1622float2(hb[i]);
                    float2 rf2 = __bfloat1622float2(rb[i]);
                    float2 wf2 = __bfloat1622float2(wb[i]);
                    float sx = hf.x + rf2.x;
                    float sy = hf.y + rf2.y;
                    rf[c * 8 + 2 * i + 0] = sx;
                    rf[c * 8 + 2 * i + 1] = sy;
                    wf[c * 8 + 2 * i + 0] = ADD_ONE_WEIGHT ? (1.0f + wf2.x) : wf2.x;
                    wf[c * 8 + 2 * i + 1] = ADD_ONE_WEIGHT ? (1.0f + wf2.y) : wf2.y;
                    lsq = fmaf(sx, sx, lsq);
                    lsq = fmaf(sy, sy, lsq);
                    rnb[i] = __floats2bfloat162_rn(sx, sy);
                }
                *reinterpret_cast<uint4*>(r_row + col) = r_new_u;
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 hf = __bfloat1622float2(hb[i]);
                    float2 wf2 = __bfloat1622float2(wb[i]);
                    rf[c * 8 + 2 * i + 0] = hf.x;
                    rf[c * 8 + 2 * i + 1] = hf.y;
                    wf[c * 8 + 2 * i + 0] = ADD_ONE_WEIGHT ? (1.0f + wf2.x) : wf2.x;
                    wf[c * 8 + 2 * i + 1] = ADD_ONE_WEIGHT ? (1.0f + wf2.y) : wf2.y;
                    lsq = fmaf(hf.x, hf.x, lsq);
                    lsq = fmaf(hf.y, hf.y, lsq);
                }
            }
        }

        lsq = warp_reduce_sum(lsq);
        if (lane == 0) smem_sq[wid] = lsq;
        __syncthreads();
        if (tid == 0) {
            float tot = (smem_sq[0] + smem_sq[1]) + (smem_sq[2] + smem_sq[3])
                      + (smem_sq[4] + smem_sq[5]) + (smem_sq[6] + smem_sq[7]);
            smem_rstd = rsqrtf(tot * (1.0f / 4096.0f) + eps);
        }
        __syncthreads();
        const float rstd = smem_rstd;

        float y[16];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            uint4 nu;
            __nv_bfloat162* nb = reinterpret_cast<__nv_bfloat162*>(&nu);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float y0 = bf16_round_f(rf[c * 8 + 2 * i + 0] * rstd * wf[c * 8 + 2 * i + 0]);
                float y1 = bf16_round_f(rf[c * 8 + 2 * i + 1] * rstd * wf[c * 8 + 2 * i + 1]);
                y[c * 8 + 2 * i + 0] = y0;
                y[c * 8 + 2 * i + 1] = y1;
                if constexpr (WRITE_NORM_BF16) {
                    nb[i] = __floats2bfloat162_rn(y0, y1);
                }
            }
            if constexpr (WRITE_NORM_BF16) {
                const int col = wid * 512 + c * 256 + lane * 8;
                *reinterpret_cast<uint4*>(norm_bf16_out + static_cast<int64_t>(row) * K + col) = nu;
            }
        }

        if constexpr (MODE == 0 || MODE == 1) {
            constexpr bool IS_DUAL_ROW = (MODE == 1);
            const float gsf_base = global_sf[0];
            const float inv_gsf = rcp_approx_ftz(gsf_base);
            const float gsf_res = (IS_DUAL_ROW && num_sf_scales > 1) ? global_sf[1] : gsf_base;
            uint8_t* fp4_ptr = reinterpret_cast<uint8_t*>(out_main);
            uint8_t* sf_ptr = reinterpret_cast<uint8_t*>(out_scale);
            const int numKTiles = 64;
            const int m_out_rows = IS_DUAL_ROW ? (2 * M) : M;
            const int m_pad_rows = ((m_out_rows + 127) >> 7) << 7;
            const bool small_m = (m_out_rows <= 32);

            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int col = wid * 512 + c * 256 + lane * 8;
                const int kGrp = col >> 4;
                float yc[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) yc[i] = y[c * 8 + i];
                if constexpr (!IS_DUAL_ROW) {
                    uint8_t sf_b;
                    uint32_t fp4 = quant8_pair_nvfp4(yc, gsf_base, inv_gsf, sf_b);
                    *reinterpret_cast<uint32_t*>(fp4_ptr + static_cast<int64_t>(row) * 2048 + (col >> 1)) = fp4;
                    store_sf_packed4(sf_ptr, row, kGrp, numKTiles, sf_b, lane, small_m);
                } else {
                    uint32_t b_fp4, r_fp4;
                    uint8_t b_sf, r_sf;
                    quant8_pair_dual_fp4(yc, gsf_base, gsf_res, b_fp4, r_fp4, b_sf, r_sf);
                    *reinterpret_cast<uint32_t*>(fp4_ptr + static_cast<int64_t>(2 * row) * 2048 + (col >> 1)) = b_fp4;
                    *reinterpret_cast<uint32_t*>(fp4_ptr + static_cast<int64_t>(2 * row + 1) * 2048 + (col >> 1)) = r_fp4;
                    store_sf_packed4(sf_ptr, 2 * row, kGrp, numKTiles, b_sf, lane, small_m);
                    store_sf_packed4(sf_ptr, 2 * row + 1, kGrp, numKTiles, r_sf, lane, small_m);
                }
                zero_pad_sf_coop(sf_ptr, row, gridDim.x, m_out_rows, m_pad_rows, kGrp, numKTiles, lane);
            }
        } else {
            float local_max = 0.0f;
            float max_win_l1 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                float win_sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float ay = fabsf(y[c * 8 + i]);
                    local_max = fmaxf(local_max, ay);
                    win_sum += ay;
                }
                win_sum += __shfl_xor_sync(0xffffffffu, win_sum, 8);
                win_sum += __shfl_xor_sync(0xffffffffu, win_sum, 4);
                win_sum += __shfl_xor_sync(0xffffffffu, win_sum, 2);
                win_sum += __shfl_xor_sync(0xffffffffu, win_sum, 1);
                max_win_l1 = fmaxf(max_win_l1, win_sum);
            }
            local_max = warp_reduce_max(local_max);
            max_win_l1 = warp_reduce_max(max_win_l1);

            __shared__ float smem_max[8], smem_l1[8], smem_inv_s;
            if (lane == 0) { smem_max[wid] = local_max; smem_l1[wid] = max_win_l1; }
            __syncthreads();
            if (tid == 0) {
                float amax = smem_max[0], l1 = smem_l1[0];
                #pragma unroll
                for (int i = 1; i < 8; ++i) {
                    amax = fmaxf(amax, smem_max[i]);
                    l1 = fmaxf(l1, smem_l1[i]);
                }
                float scale;
                if constexpr (MODE == 2) {
                    float s_std = fmaxf(__fdiv_rn(amax, 448.0f), 1e-12f);
                    float s_min = l1 * (1.0f / 136.0f);
                    scale = s_std;
                    if (s_min > s_std) {
                        int p = static_cast<int>(ceilf(log2f(__fdiv_rn(s_min, s_std))));
                        scale = ldexpf(s_std, p);
                    }
                } else {
                    float s_min = fmaxf(l1 * (1.0f / 136.0f), fmaxf(amax * (1.0f / 512.0f), 1e-30f));
                    scale = ldexpf(1.0f, static_cast<int>(ceilf(log2f(s_min))));
                }
                reinterpret_cast<float*>(out_scale)[row] = scale;
                smem_inv_s = __fdiv_rn(1.0f, scale);
            }
            __syncthreads();
            const float inv_s = smem_inv_s;

            if constexpr (MODE == 2) {
                uint8_t* q_row = reinterpret_cast<uint8_t*>(out_main) + static_cast<int64_t>(row) * 4096;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int col = wid * 512 + c * 256 + lane * 8;
                    uint16_t p0 = cvt_f32x2_to_e4m3x2(y[c*8 + 0] * inv_s, y[c*8 + 1] * inv_s);
                    uint16_t p1 = cvt_f32x2_to_e4m3x2(y[c*8 + 2] * inv_s, y[c*8 + 3] * inv_s);
                    uint16_t p2 = cvt_f32x2_to_e4m3x2(y[c*8 + 4] * inv_s, y[c*8 + 5] * inv_s);
                    uint16_t p3 = cvt_f32x2_to_e4m3x2(y[c*8 + 6] * inv_s, y[c*8 + 7] * inv_s);
                    uint2 out8;
                    out8.x = (static_cast<uint32_t>(p1) << 16) | p0;
                    out8.y = (static_cast<uint32_t>(p3) << 16) | p2;
                    *reinterpret_cast<uint2*>(q_row + col) = out8;
                }
            } else {
                __half* f16_row = reinterpret_cast<__half*>(out_main) + static_cast<int64_t>(row) * 4096;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int col = wid * 512 + c * 256 + lane * 8;
                    uint4 o8;
                    __half2* h2 = reinterpret_cast<__half2*>(&o8);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        h2[i] = __floats2half2_rn(y[c*8 + 2*i + 0] * inv_s, y[c*8 + 2*i + 1] * inv_s);
                    }
                    *reinterpret_cast<uint4*>(f16_row + col) = o8;
                }
            }
        }
    } else {
        // General K % 64 == 0 path (exact FP32 h+r; residual updated in final pass!)
        float lsq = 0.0f;
        for (int base = wid * 256; base < K; base += 8 * 256) {
            const int col = base + lane * 8;
            if (col < K) {
                const uint4 hu = ld_v4_nc(h_row + col);
                const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hu);
                if constexpr (HAS_RESIDUAL) {
                    const uint4 ru = *reinterpret_cast<const uint4*>(r_row + col);
                    const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 hf = __bfloat1622float2(hb[i]), rf2 = __bfloat1622float2(rb[i]);
                        float sx = hf.x + rf2.x, sy = hf.y + rf2.y;
                        lsq = fmaf(sx, sx, lsq); lsq = fmaf(sy, sy, lsq);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 hf = __bfloat1622float2(hb[i]);
                        lsq = fmaf(hf.x, hf.x, lsq); lsq = fmaf(hf.y, hf.y, lsq);
                    }
                }
            }
        }
        lsq = warp_reduce_sum(lsq);
        if (lane == 0) smem_sq[wid] = lsq;
        __syncthreads();
        if (tid == 0) {
            float tot = (smem_sq[0] + smem_sq[1]) + (smem_sq[2] + smem_sq[3])
                      + (smem_sq[4] + smem_sq[5]) + (smem_sq[6] + smem_sq[7]);
            smem_rstd = rsqrtf(tot / static_cast<float>(K) + eps);
        }
        __syncthreads();
        const float rstd = smem_rstd;

        if constexpr (MODE == 0 || MODE == 1) {
            constexpr bool IS_DUAL_ROW = (MODE == 1);
            const float gsf_base = global_sf[0];
            const float inv_gsf = rcp_approx_ftz(gsf_base);
            const float gsf_res = (IS_DUAL_ROW && num_sf_scales > 1) ? global_sf[1] : gsf_base;
            uint8_t* fp4_ptr = reinterpret_cast<uint8_t*>(out_main);
            uint8_t* sf_ptr = reinterpret_cast<uint8_t*>(out_scale);
            const int numKTiles = (K + 63) >> 6;
            const int m_out_rows = IS_DUAL_ROW ? (2 * M) : M;
            const int m_pad_rows = ((m_out_rows + 127) >> 7) << 7;
            const bool small_m = (m_out_rows <= 32);
            for (int base = wid * 256; base < K; base += 8 * 256) {
                const int col = base + lane * 8;
                const bool active = (col < K);
                float y[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (active) {
                    const uint4 hu = ld_v4_nc(h_row + col);
                    const uint4 wu = __ldg(reinterpret_cast<const uint4*>(weight + col));
                    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hu);
                    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
                    uint4 nu; __nv_bfloat162* nb = reinterpret_cast<__nv_bfloat162*>(&nu);
                    if constexpr (HAS_RESIDUAL) {
                        const uint4 ru = *reinterpret_cast<const uint4*>(r_row + col);
                        const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
                        uint4 rnu; __nv_bfloat162* rnb = reinterpret_cast<__nv_bfloat162*>(&rnu);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float2 hf = __bfloat1622float2(hb[i]), rf2 = __bfloat1622float2(rb[i]), wf2 = __bfloat1622float2(wb[i]);
                            float sx = hf.x + rf2.x, sy = hf.y + rf2.y;
                            rnb[i] = __floats2bfloat162_rn(sx, sy);
                            y[2*i+0] = bf16_round_f(sx * rstd * (ADD_ONE_WEIGHT ? (1.0f + wf2.x) : wf2.x));
                            y[2*i+1] = bf16_round_f(sy * rstd * (ADD_ONE_WEIGHT ? (1.0f + wf2.y) : wf2.y));
                            if constexpr (WRITE_NORM_BF16) nb[i] = __floats2bfloat162_rn(y[2*i+0], y[2*i+1]);
                        }
                        *reinterpret_cast<uint4*>(r_row + col) = rnu;
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float2 hf = __bfloat1622float2(hb[i]), wf2 = __bfloat1622float2(wb[i]);
                            y[2*i+0] = bf16_round_f(hf.x * rstd * (ADD_ONE_WEIGHT ? (1.0f + wf2.x) : wf2.x));
                            y[2*i+1] = bf16_round_f(hf.y * rstd * (ADD_ONE_WEIGHT ? (1.0f + wf2.y) : wf2.y));
                            if constexpr (WRITE_NORM_BF16) nb[i] = __floats2bfloat162_rn(y[2*i+0], y[2*i+1]);
                        }
                    }
                    if constexpr (WRITE_NORM_BF16) *reinterpret_cast<uint4*>(norm_bf16_out + static_cast<int64_t>(row) * K + col) = nu;
                }
                const int kGrp = col >> 4;
                if constexpr (!IS_DUAL_ROW) {
                    uint8_t sf_b;
                    uint32_t fp4 = quant8_pair_nvfp4(y, gsf_base, inv_gsf, sf_b);
                    if (active) *reinterpret_cast<uint32_t*>(fp4_ptr + static_cast<int64_t>(row) * (K >> 1) + (col >> 1)) = fp4;
                    store_sf_packed4(sf_ptr, row, kGrp, numKTiles, sf_b, lane, small_m, active);
                } else {
                    uint32_t b_fp4, r_fp4; uint8_t b_sf, r_sf;
                    quant8_pair_dual_fp4(y, gsf_base, gsf_res, b_fp4, r_fp4, b_sf, r_sf);
                    if (active) {
                        *reinterpret_cast<uint32_t*>(fp4_ptr + static_cast<int64_t>(2*row) * (K >> 1) + (col >> 1)) = b_fp4;
                        *reinterpret_cast<uint32_t*>(fp4_ptr + static_cast<int64_t>(2*row+1) * (K >> 1) + (col >> 1)) = r_fp4;
                    }
                    store_sf_packed4(sf_ptr, 2*row, kGrp, numKTiles, b_sf, lane, small_m, active);
                    store_sf_packed4(sf_ptr, 2*row+1, kGrp, numKTiles, r_sf, lane, small_m, active);
                }
                if (active) zero_pad_sf_coop(sf_ptr, row, gridDim.x, m_out_rows, m_pad_rows, kGrp, numKTiles, lane);
            }
        } else {
            float local_max = 0.0f, max_win_l1 = 0.0f;
            for (int base = wid * 256; base < K; base += 8 * 256) {
                const int col = base + lane * 8;
                float win_sum = 0.0f;
                if (col < K) {
                    const uint4 hu = ld_v4_nc(h_row + col);
                    const uint4 wu = __ldg(reinterpret_cast<const uint4*>(weight + col));
                    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hu);
                    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
                    uint4 ru;
                    const __nv_bfloat162* rb = nullptr;
                    if constexpr (HAS_RESIDUAL) {
                        ru = *reinterpret_cast<const uint4*>(r_row + col);
                        rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 hf = __bfloat1622float2(hb[i]), wf2 = __bfloat1622float2(wb[i]);
                        float sx = hf.x, sy = hf.y;
                        if constexpr (HAS_RESIDUAL) { float2 rf2 = __bfloat1622float2(rb[i]); sx += rf2.x; sy += rf2.y; }
                        float y0 = bf16_round_f(sx * rstd * (ADD_ONE_WEIGHT ? (1.0f + wf2.x) : wf2.x));
                        float y1 = bf16_round_f(sy * rstd * (ADD_ONE_WEIGHT ? (1.0f + wf2.y) : wf2.y));
                        float a0 = fabsf(y0), a1 = fabsf(y1);
                        local_max = fmaxf(local_max, fmaxf(a0, a1));
                        win_sum += a0 + a1;
                    }
                }
                win_sum += __shfl_xor_sync(0xffffffffu, win_sum, 8);
                win_sum += __shfl_xor_sync(0xffffffffu, win_sum, 4);
                win_sum += __shfl_xor_sync(0xffffffffu, win_sum, 2);
                win_sum += __shfl_xor_sync(0xffffffffu, win_sum, 1);
                max_win_l1 = fmaxf(max_win_l1, win_sum);
            }
            local_max = warp_reduce_max(local_max);
            max_win_l1 = warp_reduce_max(max_win_l1);
            __shared__ float smem_max[8], smem_l1[8], smem_inv_s;
            if (lane == 0) { smem_max[wid] = local_max; smem_l1[wid] = max_win_l1; }
            __syncthreads();
            if (tid == 0) {
                float amax = smem_max[0], l1 = smem_l1[0];
                for (int i = 1; i < 8; ++i) { amax = fmaxf(amax, smem_max[i]); l1 = fmaxf(l1, smem_l1[i]); }
                float scale;
                if constexpr (MODE == 2) {
                    float s_std = fmaxf(__fdiv_rn(amax, 448.0f), 1e-12f);
                    float s_min = l1 * (1.0f / 136.0f);
                    scale = s_std;
                    if (s_min > s_std) scale = ldexpf(s_std, static_cast<int>(ceilf(log2f(__fdiv_rn(s_min, s_std)))));
                } else {
                    float s_min = fmaxf(l1 * (1.0f / 136.0f), fmaxf(amax * (1.0f / 512.0f), 1e-30f));
                    scale = ldexpf(1.0f, static_cast<int>(ceilf(log2f(s_min))));
                }
                reinterpret_cast<float*>(out_scale)[row] = scale;
                smem_inv_s = __fdiv_rn(1.0f, scale);
            }
            __syncthreads();
            const float inv_s = smem_inv_s;
            for (int base = wid * 256; base < K; base += 8 * 256) {
                const int col = base + lane * 8;
                if (col < K) {
                    const uint4 hu = ld_v4_nc(h_row + col);
                    const uint4 wu = __ldg(reinterpret_cast<const uint4*>(weight + col));
                    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hu);
                    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
                    float y[8];
                    uint4 nu; __nv_bfloat162* nb = reinterpret_cast<__nv_bfloat162*>(&nu);
                    if constexpr (HAS_RESIDUAL) {
                        const uint4 ru = *reinterpret_cast<const uint4*>(r_row + col);
                        const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
                        uint4 rnu; __nv_bfloat162* rnb = reinterpret_cast<__nv_bfloat162*>(&rnu);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float2 hf = __bfloat1622float2(hb[i]), rf2 = __bfloat1622float2(rb[i]), wf2 = __bfloat1622float2(wb[i]);
                            float sx = hf.x + rf2.x, sy = hf.y + rf2.y;
                            rnb[i] = __floats2bfloat162_rn(sx, sy);
                            y[2*i+0] = bf16_round_f(sx * rstd * (ADD_ONE_WEIGHT ? (1.0f + wf2.x) : wf2.x));
                            y[2*i+1] = bf16_round_f(sy * rstd * (ADD_ONE_WEIGHT ? (1.0f + wf2.y) : wf2.y));
                            if constexpr (WRITE_NORM_BF16) nb[i] = __floats2bfloat162_rn(y[2*i+0], y[2*i+1]);
                        }
                        *reinterpret_cast<uint4*>(r_row + col) = rnu;
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float2 hf = __bfloat1622float2(hb[i]), wf2 = __bfloat1622float2(wb[i]);
                            y[2*i+0] = bf16_round_f(hf.x * rstd * (ADD_ONE_WEIGHT ? (1.0f + wf2.x) : wf2.x));
                            y[2*i+1] = bf16_round_f(hf.y * rstd * (ADD_ONE_WEIGHT ? (1.0f + wf2.y) : wf2.y));
                            if constexpr (WRITE_NORM_BF16) nb[i] = __floats2bfloat162_rn(y[2*i+0], y[2*i+1]);
                        }
                    }
                    if constexpr (WRITE_NORM_BF16) *reinterpret_cast<uint4*>(norm_bf16_out + static_cast<int64_t>(row) * K + col) = nu;
                    if constexpr (MODE == 2) {
                        uint8_t* q_row = reinterpret_cast<uint8_t*>(out_main) + static_cast<int64_t>(row) * K;
                        uint16_t p0 = cvt_f32x2_to_e4m3x2(y[0]*inv_s, y[1]*inv_s);
                        uint16_t p1 = cvt_f32x2_to_e4m3x2(y[2]*inv_s, y[3]*inv_s);
                        uint16_t p2 = cvt_f32x2_to_e4m3x2(y[4]*inv_s, y[5]*inv_s);
                        uint16_t p3 = cvt_f32x2_to_e4m3x2(y[6]*inv_s, y[7]*inv_s);
                        uint2 out8{(static_cast<uint32_t>(p1)<<16)|p0, (static_cast<uint32_t>(p3)<<16)|p2};
                        *reinterpret_cast<uint2*>(q_row + col) = out8;
                    } else {
                        __half* f16_row = reinterpret_cast<__half*>(out_main) + static_cast<int64_t>(row) * K;
                        uint4 o8; __half2* h2 = reinterpret_cast<__half2*>(&o8);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) h2[i] = __floats2half2_rn(y[2*i]*inv_s, y[2*i+1]*inv_s);
                        *reinterpret_cast<uint4*>(f16_row + col) = o8;
                    }
                }
            }
        }
    }

    if constexpr (USE_PDL) asm volatile("griddepcontrol.launch_dependents;");
}

// Standalone exact reference w8a16_prep_fp16 kernel (for apples-to-apples graph_bench v0 baseline!)
__global__ void __launch_bounds__(128)
ref_w8a16_prep_fp16_kernel(
    const __nv_bfloat16* __restrict__ X,
    __half* __restrict__ X_f16,
    float* __restrict__ scale_a,
    int M, int K
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* x_row = X + static_cast<size_t>(row) * K;
    __half* out_row = X_f16 + static_cast<size_t>(row) * K;
    float local_max = 0.0f, max_win_l1 = 0.0f;
    __shared__ float smem_max[4], smem_l1[4], smem_inv_s;
    float v[32];
    if (K == 4096) {
        uint4 raws[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) raws[c] = *reinterpret_cast<const uint4*>(x_row + warp_id * 1024 + c * 256 + lane * 8);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raws[c]);
            float win_sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(b2[i]);
                v[c * 8 + i * 2 + 0] = f.x; v[c * 8 + i * 2 + 1] = f.y;
                float ax = fabsf(f.x), ay = fabsf(f.y);
                local_max = fmaxf(local_max, fmaxf(ax, ay));
                win_sum += ax + ay;
            }
            win_sum += __shfl_xor_sync(0xffffffffu, win_sum, 8);
            win_sum += __shfl_xor_sync(0xffffffffu, win_sum, 4);
            win_sum += __shfl_xor_sync(0xffffffffu, win_sum, 2);
            win_sum += __shfl_xor_sync(0xffffffffu, win_sum, 1);
            max_win_l1 = fmaxf(max_win_l1, win_sum);
        }
        local_max = warp_reduce_max(local_max);
        max_win_l1 = warp_reduce_max(max_win_l1);
        if (lane == 0) { smem_max[warp_id] = local_max; smem_l1[warp_id] = max_win_l1; }
        __syncthreads();
        if (tid == 0) {
            float amax = fmaxf(fmaxf(smem_max[0], smem_max[1]), fmaxf(smem_max[2], smem_max[3]));
            float l1 = fmaxf(fmaxf(smem_l1[0], smem_l1[1]), fmaxf(smem_l1[2], smem_l1[3]));
            float s_min = fmaxf(l1 * (1.0f / 136.0f), fmaxf(amax * (1.0f / 512.0f), 1e-30f));
            float scale = ldexpf(1.0f, static_cast<int>(ceilf(log2f(s_min))));
            scale_a[row] = scale;
            smem_inv_s = 1.0f / scale;
        }
        __syncthreads();
        float inv_s = smem_inv_s;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col = warp_id * 1024 + c * 256 + lane * 8;
            uint4 o8; __half2* h2 = reinterpret_cast<__half2*>(&o8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) h2[i] = __floats2half2_rn(v[c*8 + i*2 + 0]*inv_s, v[c*8 + i*2 + 1]*inv_s);
            *reinterpret_cast<uint4*>(out_row + col) = o8;
        }
    }
}

template <typename KFn, typename... Args>
static void launch_pdl(KFn k, dim3 grid, dim3 block, bool use_pdl, cudaStream_t s, Args... args) {
    if (!use_pdl) { k<<<grid, block, 0, s>>>(args...); return; }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.stream = s;
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    void* ptrs[] = { reinterpret_cast<void*>(&args)... };
    cudaError_t err = cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(k), ptrs);
    TORCH_CHECK(err == cudaSuccess, "launch_pdl failed: ", cudaGetErrorString(err));
}

} // anonymous namespace

void silu_mul_fp4_launch(
    torch::Tensor x, c10::optional<torch::Tensor> pre_quant_scale,
    torch::Tensor global_sf, torch::Tensor out_fp4, torch::Tensor out_sf,
    bool is_dual_row, bool use_pdl, bool use_cached_load
) {
    const int M = static_cast<int>(x.size(0));
    const int N = static_cast<int>(x.size(1)) / 2;
    if (M == 0) return;
    const int num_sf_scales = static_cast<int>(global_sf.numel());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    const int n_col8 = N / 8;
    const int threads = 256;
    const int m_out = is_dual_row ? (2 * M) : M;
    const int grid_y = (m_out <= 32) ? std::max(M, 16) : std::max(M, 32);
    dim3 grid((n_col8 + threads - 1) / threads, grid_y);
    dim3 block(threads);
    auto px = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto ppqs = pre_quant_scale.has_value() ? reinterpret_cast<const __nv_bfloat16*>(pre_quant_scale.value().data_ptr()) : nullptr;
    auto pgsf = global_sf.data_ptr<float>();
    auto pfp4 = out_fp4.data_ptr<uint8_t>();
    auto psf = out_sf.data_ptr<uint8_t>();
    const bool has_pqs = pre_quant_scale.has_value();

    #define LAUNCH_SILU(DR, PDL, PQS, CA)         if constexpr (PDL) launch_pdl(fused_silu_mul_fp4_sm120_kernel<DR, true, PQS, CA>, grid, block, true, s, px, ppqs, pgsf, pfp4, psf, M, N, num_sf_scales);         else fused_silu_mul_fp4_sm120_kernel<DR, false, PQS, CA><<<grid, block, 0, s>>>(px, ppqs, pgsf, pfp4, psf, M, N, num_sf_scales);

    #define DISPATCH_CA(DR, PDL, PQS)         if (use_cached_load) { LAUNCH_SILU(DR, PDL, PQS, true) } else { LAUNCH_SILU(DR, PDL, PQS, false) }

    #define DISPATCH_PQS(DR, PDL)         if (has_pqs) { DISPATCH_CA(DR, PDL, true) } else { DISPATCH_CA(DR, PDL, false) }

    if (!is_dual_row) {
        if (use_pdl) { DISPATCH_PQS(false, true) } else { DISPATCH_PQS(false, false) }
    } else {
        if (use_pdl) { DISPATCH_PQS(true, true) } else { DISPATCH_PQS(true, false) }
    }
    #undef DISPATCH_PQS
    #undef DISPATCH_CA
    #undef LAUNCH_SILU
}

void add_rmsnorm_quant_launch(
    torch::Tensor hidden,
    c10::optional<torch::Tensor> residual,
    torch::Tensor weight,
    c10::optional<torch::Tensor> global_sf,
    torch::Tensor out_main,
    torch::Tensor out_scale,
    c10::optional<torch::Tensor> norm_bf16_out,
    int mode,
    bool add_one_weight,
    float eps,
    bool use_pdl
) {
    const int M = static_cast<int>(hidden.size(0));
    const int K = static_cast<int>(hidden.size(1));
    if (M == 0) return;
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    auto ph = reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr());
    auto pr = residual.has_value() ? reinterpret_cast<__nv_bfloat16*>(residual.value().data_ptr()) : nullptr;
    auto pw = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
    auto pgsf = global_sf.has_value() ? global_sf.value().data_ptr<float>() : nullptr;
    int num_sf_scales = global_sf.has_value() ? static_cast<int>(global_sf.value().numel()) : 0;
    void* pm = out_main.data_ptr();
    void* ps = out_scale.data_ptr();
    auto pnb = norm_bf16_out.has_value() ? reinterpret_cast<__nv_bfloat16*>(norm_bf16_out.value().data_ptr()) : nullptr;
    const bool has_res = residual.has_value();
    const bool write_nb = norm_bf16_out.has_value();

    int grid_x = M;
    if (mode == 0 || mode == 1) {
        int m_out = (mode == 1) ? (2 * M) : M;
        grid_x = (m_out <= 32) ? std::max(M, 8) : std::max(M, 32);
    }
    dim3 grid(grid_x), block(256);

    #define DISPATCH_INNER(M_VAL, AOW_VAL, HR_VAL, WNB_VAL) \
        if (use_pdl) launch_pdl(fused_add_rmsnorm_quant_sm120_kernel<M_VAL, AOW_VAL, HR_VAL, WNB_VAL, true>, grid, block, true, s, ph, pr, pw, pgsf, pm, ps, pnb, M, K, eps, num_sf_scales); \
        else fused_add_rmsnorm_quant_sm120_kernel<M_VAL, AOW_VAL, HR_VAL, WNB_VAL, false><<<grid, block, 0, s>>>(ph, pr, pw, pgsf, pm, ps, pnb, M, K, eps, num_sf_scales);

    #define DISPATCH_FLAGS(M_VAL) \
        if (add_one_weight) { \
            if (has_res) { if (write_nb) { DISPATCH_INNER(M_VAL, true, true, true) } else { DISPATCH_INNER(M_VAL, true, true, false) } } \
            else         { if (write_nb) { DISPATCH_INNER(M_VAL, true, false, true) } else { DISPATCH_INNER(M_VAL, true, false, false) } } \
        } else { \
            if (has_res) { if (write_nb) { DISPATCH_INNER(M_VAL, false, true, true) } else { DISPATCH_INNER(M_VAL, false, true, false) } } \
            else         { if (write_nb) { DISPATCH_INNER(M_VAL, false, false, true) } else { DISPATCH_INNER(M_VAL, false, false, false) } } \
        }

    if (mode == 0) { DISPATCH_FLAGS(0) }
    else if (mode == 1) { DISPATCH_FLAGS(1) }
    else if (mode == 2) { DISPATCH_FLAGS(2) }
    else if (mode == 3) { DISPATCH_FLAGS(3) }
    else { TORCH_CHECK(false, "Invalid mode: ", mode); }
    #undef DISPATCH_FLAGS
    #undef DISPATCH_INNER
}

void ref_w8a16_prep_fp16_launch(torch::Tensor X, torch::Tensor X_f16, torch::Tensor scale_a) {
    const int M = static_cast<int>(X.size(0));
    const int K = static_cast<int>(X.size(1));
    if (M == 0) return;
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    ref_w8a16_prep_fp16_kernel<<<M, 128, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
        reinterpret_cast<__half*>(X_f16.data_ptr()),
        scale_a.data_ptr<float>(), M, K
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("silu_mul_fp4_launch", &silu_mul_fp4_launch, "SM120 Fused SiLU*Mul + NVFP4 / DUAL_FP4 Quant");
    m.def("add_rmsnorm_quant_launch", &add_rmsnorm_quant_launch, "SM120 Fused Add+RMSNorm + Quant/Prep");
    m.def("ref_w8a16_prep_fp16_launch", &ref_w8a16_prep_fp16_launch, "Reference W8A16 FP16 Prep");
}
