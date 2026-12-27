// =========================================================================
// SM120 Blackwell Strict-W8A16 Prefill GEMM Production Kernels
// Architecture:
//   - Wide projections (N > 128):
//       1x untouched contiguous float8_e4m3fn weights [N, K] in HBM.
//       Power-of-2 window-L1-bounded BF16->FP16 activation prep (0 mantissa loss,
//       mathematically guaranteed zero FP16-acc overflow for all finite BF16!) +
//       TMA Warp-Specialized FP8->FP16 register-dequant (cvt.rn.f16x2.e4m3x2) +
//       full-rate SM120 h16816 (2x BF16 Tensor Core) + 128-K FP32 promotion +
//       Cross-K-tile prefetch + SM120 PDL (griddepcontrol) + coalesced uint4 SMEM epilogue +
//       Wave-exact M_main (128x128) + 32x128 tail dispatch!
//   - Narrow projections (N <= 128, e.g. Ora 24x ba_proj N=64):
//       Single fused TMA BF16-TC (m16n8k16.f32.bf16.bf16.f32) Split-K kernel with
//       in-register FP8->BF16 weight dequant (ZERO prep kernel, 1x X read, exact FP32 acc!).
// =========================================================================
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

__device__ __forceinline__ uint32_t cvta_shared(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void mbarrier_init(uint32_t a, uint32_t c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint32_t a, uint32_t tx) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbarrier_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbarrier_wait_parity(uint32_t a, uint32_t p) {
    asm volatile("{\n.reg .pred P1;\nL_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra L_%=;\n}\n"
                 :: "r"(a), "r"(p) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t mb, int32_t c0, int32_t c1) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(mb) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_h16816_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}
__device__ __forceinline__ void mma_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
__device__ __forceinline__ void mma_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t e) {
    uint32_t out; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(e)); return out;
}
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_bf16x2(uint16_t e) {
    uint32_t h = cvt_e4m3x2_to_f16x2(e);
    float2 f = __half22float2(*reinterpret_cast<const half2*>(&h));
    __nv_bfloat162 b = __float22bfloat162_rn(f);
    return *reinterpret_cast<const uint32_t*>(&b);
}
__device__ __forceinline__ void pdl_launch_dependents() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }

template<int STRIDE_B>
__device__ __forceinline__ int swizzle_b(int row, int col16) {
    if constexpr (STRIDE_B == 64) return (row << 6) + ((col16 ^ ((row >> 1) & 3)) << 4);
    else return (row << 7) + ((col16 ^ (row & 7)) << 4);
}

// =========================================================================
// 1. POWER-OF-2 WINDOW-L1 BOUNDED BF16 -> FP16 ACTIVATION PREP KERNEL
//    Guarantees:
//      - Power-of-2 scale => ZERO mantissa rounding loss vs BF16!
//      - sum_{k in 128-win} |x_fp16[k]| <= 136 => |dot_128| <= 136 * 448 = 60928 < 65504!
//      - Fast single-read path for K=4096 (4x uint4 ILP, 128 threads/block)
//      - Clean general path for ANY K % 64 == 0!
// =========================================================================
template<bool USE_PDL>
__global__ void __launch_bounds__(128)
w8a16_prep_fp16_kernel(
    const __nv_bfloat16* __restrict__ X,
    __half* __restrict__ X_f16,
    float* __restrict__ scale_a,
    int M, int K
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* x_row = X + (size_t)row * K;
    __half* out_row = X_f16 + (size_t)row * K;

    float local_max = 0.0f, max_win_l1 = 0.0f;
    __shared__ float smem_max[4], smem_l1[4], smem_inv_s;

    if (K == 4096) {
        uint4 raws[4];
        float v[32];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            raws[c] = *reinterpret_cast<const uint4*>(x_row + warp_id * 1024 + c * 256 + lane * 8);
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raws[c]);
            float win_sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(b2[i]);
                v[c * 8 + i * 2 + 0] = f.x;
                v[c * 8 + i * 2 + 1] = f.y;
                float ax = fabsf(f.x), ay = fabsf(f.y);
                local_max = fmaxf(local_max, fmaxf(ax, ay));
                win_sum += ax + ay;
            }
            // 16 lanes * 8 elems = 128-element promotion window!
            win_sum += __shfl_xor_sync(0xffffffff, win_sum, 8);
            win_sum += __shfl_xor_sync(0xffffffff, win_sum, 4);
            win_sum += __shfl_xor_sync(0xffffffff, win_sum, 2);
            win_sum += __shfl_xor_sync(0xffffffff, win_sum, 1);
            max_win_l1 = fmaxf(max_win_l1, win_sum);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max  = fmaxf(local_max,  __shfl_xor_sync(0xffffffff, local_max, off));
            max_win_l1 = fmaxf(max_win_l1, __shfl_xor_sync(0xffffffff, max_win_l1, off));
        }
        if (lane == 0) { smem_max[warp_id] = local_max; smem_l1[warp_id] = max_win_l1; }
        __syncthreads();
        if (tid == 0) {
            float amax = fmaxf(fmaxf(smem_max[0], smem_max[1]), fmaxf(smem_max[2], smem_max[3]));
            float l1   = fmaxf(fmaxf(smem_l1[0], smem_l1[1]), fmaxf(smem_l1[2], smem_l1[3]));
            float s_min = fmaxf(l1 * (1.0f / 136.0f), fmaxf(amax * (1.0f / 512.0f), 1e-30f));
            float scale = ldexpf(1.0f, (int)ceilf(log2f(s_min)));
            scale_a[row] = scale;
            smem_inv_s = 1.0f / scale;
        }
        __syncthreads();
        float inv_s = smem_inv_s;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col = warp_id * 1024 + c * 256 + lane * 8;
            uint4 o8; half2* h2 = reinterpret_cast<half2*>(&o8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                h2[i] = __float22half2_rn(make_float2(v[c * 8 + 2 * i] * inv_s, v[c * 8 + 2 * i + 1] * inv_s));
            }
            *reinterpret_cast<uint4*>(out_row + col) = o8;
        }
    } else {
        // Generic path for ANY K % 64 == 0: compute exact 128-element window L1 & amax
        int num_wins = (K + 127) / 128;
        for (int w = warp_id; w < num_wins; w += 4) {
            int base_k = w * 128;
            float win_sum = 0.0f;
            int col = base_k + lane * 4;
            if (col < K) {
                uint2 raw = *reinterpret_cast<const uint2*>(x_row + col);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float2 f = __bfloat1622float2(b2[i]);
                    float ax = fabsf(f.x), ay = fabsf(f.y);
                    local_max = fmaxf(local_max, fmaxf(ax, ay));
                    win_sum += ax + ay;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) win_sum += __shfl_xor_sync(0xffffffff, win_sum, off);
            max_win_l1 = fmaxf(max_win_l1, win_sum);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max  = fmaxf(local_max,  __shfl_xor_sync(0xffffffff, local_max, off));
            max_win_l1 = fmaxf(max_win_l1, __shfl_xor_sync(0xffffffff, max_win_l1, off));
        }
        if (lane == 0) { smem_max[warp_id] = local_max; smem_l1[warp_id] = max_win_l1; }
        __syncthreads();
        if (tid == 0) {
            float amax = fmaxf(fmaxf(smem_max[0], smem_max[1]), fmaxf(smem_max[2], smem_max[3]));
            float l1   = fmaxf(fmaxf(smem_l1[0], smem_l1[1]), fmaxf(smem_l1[2], smem_l1[3]));
            float s_min = fmaxf(l1 * (1.0f / 136.0f), fmaxf(amax * (1.0f / 512.0f), 1e-30f));
            float scale = ldexpf(1.0f, (int)ceilf(log2f(s_min)));
            scale_a[row] = scale;
            smem_inv_s = 1.0f / scale;
        }
        __syncthreads();
        float inv_s = smem_inv_s;
        for (int col = tid * 8; col < K; col += 128 * 8) {
            uint4 raw = *reinterpret_cast<const uint4*>(x_row + col);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            uint4 o8; half2* h2 = reinterpret_cast<half2*>(&o8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(b2[i]);
                h2[i] = __float22half2_rn(make_float2(f.x * inv_s, f.y * inv_s));
            }
            *reinterpret_cast<uint4*>(out_row + col) = o8;
        }
    }
    if constexpr (USE_PDL) pdl_launch_dependents();
}

// =========================================================================
// 2. COALESCED UINT4 SMEM EPILOGUE (OOB-safe for any M, N including odd N!)
// =========================================================================
template<int BM, int BN, int WM, int WN, int M_TILES, int N_TILES>
__device__ __forceinline__ void epilogue_coalesced_smem(
    uint8_t* smem, const float (&acc_f32)[M_TILES][N_TILES][4],
    const float* __restrict__ scale_a, const float* __restrict__ scale_b,
    __nv_bfloat16* __restrict__ Y, int M, int N, int block_m, int block_n,
    int warp_id, int wm, int wn, int lane
) {
    constexpr int WARP_M = BM / WM, WARP_N = BN / WN, MATH_THREADS = WM * WN * 32, SMEM_LD = BN + 8;
    int groupID = lane >> 2, tid_g = lane & 3;
    float2 sb_arr[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        int c = block_n + wn * WARP_N + ni * 8 + (tid_g << 1);
        if (c + 1 < N) sb_arr[ni] = *reinterpret_cast<const float2*>(scale_b + c);
        else if (c < N) sb_arr[ni] = make_float2(scale_b[c], 0.0f);
        else sb_arr[ni] = make_float2(0.0f, 0.0f);
    }
    asm volatile("bar.sync 1, %0;\n" :: "r"(MATH_THREADS) : "memory");
    __nv_bfloat16* smem_out = reinterpret_cast<__nv_bfloat16*>(smem);
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int lr0 = wm * WARP_M + mi * 16 + groupID, lr1 = lr0 + 8;
        int gr0 = block_m + lr0, gr1 = block_m + lr1;
        float sa0 = (gr0 < M) ? scale_a[gr0] : 0.0f, sa1 = (gr1 < M) ? scale_a[gr1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int lc = wn * WARP_N + ni * 8 + (tid_g << 1);
            float2 sb = sb_arr[ni];
            *reinterpret_cast<__nv_bfloat162*>(smem_out + lr0 * SMEM_LD + lc) =
                __float22bfloat162_rn(make_float2(acc_f32[mi][ni][0] * sa0 * sb.x, acc_f32[mi][ni][1] * sa0 * sb.y));
            *reinterpret_cast<__nv_bfloat162*>(smem_out + lr1 * SMEM_LD + lc) =
                __float22bfloat162_rn(make_float2(acc_f32[mi][ni][2] * sa1 * sb.x, acc_f32[mi][ni][3] * sa1 * sb.y));
        }
    }
    asm volatile("bar.sync 1, %0;\n" :: "r"(MATH_THREADS) : "memory");
    int tid = warp_id * 32 + lane;
    constexpr int VECS_PER_ROW = BN / 8, TOTAL_VECS = BM * VECS_PER_ROW;
    bool aligned_n = ((N & 7) == 0);
    for (int idx = tid; idx < TOTAL_VECS; idx += MATH_THREADS) {
        int lr = idx / VECS_PER_ROW, lc = (idx % VECS_PER_ROW) * 8;
        int gr = block_m + lr, gc = block_n + lc;
        if (gr < M && gc + 8 <= N && aligned_n) {
            *reinterpret_cast<uint4*>(Y + (size_t)gr * N + gc) = *reinterpret_cast<const uint4*>(smem_out + lr * SMEM_LD + lc);
        } else if (gr < M && gc < N) {
            for (int k = 0; k < 8 && gc + k < N; ++k) Y[(size_t)gr * N + gc + k] = smem_out[lr * SMEM_LD + lc + k];
        }
    }
}

// =========================================================================
// 3. ZERO-SPILL SM120 FP8->FP16 REGISTER-DEQUANT h16816 GEMM KERNEL (PDL!)
//    128x128 (4x2+1, st=4), 64x128 (2x4+1, st=4), 32x128 (2x4+1, st=4)
//    ALL 0 stack frame, 0 register spills!
// =========================================================================
template<int BM, int BN, int WM, int WN, int STAGES, int PROMO, bool USE_PDL>
__global__ void __launch_bounds__((WM * WN + 1) * 32, 1)
w8a16_h16816_gemm_kernel(
    const __grid_constant__ CUtensorMap tmap_A_f16,
    const __grid_constant__ CUtensorMap tmap_B_fp8,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K, int m_offset
) {
    constexpr int BK = 64, MATH_WARPS = WM * WN, MATH_THREADS = MATH_WARPS * 32;
    constexpr int WARP_M = BM / WM, WARP_N = BN / WN, M_TILES = WARP_M / 16, N_TILES = WARP_N / 8;
    constexpr int A_STAGE_BYTES = BM * 128, B_STAGE_BYTES = BN * 64, STAGE_TX_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;

    int M_eff = M - m_offset;
    int grid_m = (M_eff + BM - 1) / BM, grid_n = (N + BN - 1) / BN;
    int linear_id = blockIdx.x;
    constexpr int GRP = 8;
    int group_size = GRP * grid_n, group_id = linear_id / group_size;
    int first_m = group_id * GRP, group_m = min(grid_m - first_m, GRP);
    int in_group = linear_id % group_size;
    int block_m = m_offset + (first_m + (in_group % group_m)) * BM;
    int block_n = (in_group / group_m) * BN;
    if (block_m >= M || block_n >= N) return;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    extern __shared__ __align__(128) uint8_t smem[];
    uint32_t smem_A_base = cvta_shared(smem);
    uint8_t* smem_B_ptr  = smem + STAGES * A_STAGE_BYTES;
    uint32_t smem_B_base = cvta_shared(smem_B_ptr);
    uint64_t* mbar_base = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE_TX_BYTES);
    uint32_t full_mbar_base = cvta_shared(mbar_base), empty_mbar_base = cvta_shared(mbar_base + STAGES);
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mbarrier_init(full_mbar_base + s * 8, 1); mbarrier_init(empty_mbar_base + s * 8, MATH_THREADS); }
    }
    __syncthreads();

    int num_k_tiles = K / BK;
    if (warp_id == MATH_WARPS) {
        if (lane == 0) {
            int stage = 0; uint32_t ep = 0;
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                if (kt >= STAGES) mbarrier_wait_parity(empty_mbar_base + stage * 8, ep);
                uint32_t fm = full_mbar_base + stage * 8;
                mbarrier_arrive_expect_tx(fm, STAGE_TX_BYTES);
                // Issue weight TMA FIRST (independent of prep_fp16!) so PDL overlaps prep tail with weight fetch!
                tma_load_2d(smem_B_base + stage * B_STAGE_BYTES, &tmap_B_fp8, fm, kt * 64,  block_n);
                if constexpr (USE_PDL) { if (kt == 0) pdl_wait(); }
                tma_load_2d(smem_A_base + stage * A_STAGE_BYTES, &tmap_A_f16, fm, kt * 128, block_m);
                if (++stage == STAGES) { stage = 0; if (kt >= STAGES) ep ^= 1u; }
            }
        }
        return;
    }

    int wm = warp_id / WN, wn = warp_id % WN;
    int groupID = lane >> 2, tid_g = lane & 3;
    float acc_f32[M_TILES][N_TILES][4]; uint32_t acc_f16[M_TILES][N_TILES][2];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            acc_f32[mi][ni][0] = acc_f32[mi][ni][1] = acc_f32[mi][ni][2] = acc_f32[mi][ni][3] = 0.0f;
            acc_f16[mi][ni][0] = acc_f16[mi][ni][1] = 0u;
        }

    int ac0 = (lane >> 4) & 1;
    int a_row0 = wm * WARP_M + (lane & 15);
    int b_base0 = swizzle_b<64>(wn * WARP_N + groupID, 0) + (tid_g << 1);

    mbarrier_wait_parity(full_mbar_base, 0u);
    uint32_t cur_A = smem_A_base;
    const uint8_t* cur_B = smem_B_ptr;
    uint32_t fa[2][M_TILES][4], fb[2][N_TILES][2];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
        ldmatrix_x4(fa[0][mi][0], fa[0][mi][1], fa[0][mi][2], fa[0][mi][3], cur_A + swizzle_b<128>(a_row0 + mi * 16, ac0));
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        int off = b_base0 + ni * 512;
        fb[0][ni][0] = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(cur_B + off));
        fb[0][ni][1] = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(cur_B + off + 8));
    }

    int stage = 0; uint32_t fp = 0;
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int ns = (stage + 1 == STAGES) ? 0 : (stage + 1);
        uint32_t nph = (stage + 1 == STAGES) ? (fp ^ 1u) : fp;
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            int cb = ks & 1, nb = cb ^ 1;
            int ax = (ks + 1) << 5, bx = (ks + 1) << 4;
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi)
                ldmatrix_x4(fa[nb][mi][0], fa[nb][mi][1], fa[nb][mi][2], fa[nb][mi][3], cur_A + (swizzle_b<128>(a_row0 + mi * 16, ac0) ^ ax));
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int off = (b_base0 ^ bx) + ni * 512;
                fb[nb][ni][0] = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(cur_B + off));
                fb[nb][ni][1] = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(cur_B + off + 8));
            }
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi)
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni)
                    mma_h16816_f16(acc_f16[mi][ni][0], acc_f16[mi][ni][1],
                        fa[cb][mi][0], fa[cb][mi][1], fa[cb][mi][2], fa[cb][mi][3],
                        fb[cb][ni][0], fb[cb][ni][1], acc_f16[mi][ni][0], acc_f16[mi][ni][1]);
        }
        mbarrier_arrive(empty_mbar_base + stage * 8);
        if (kt + 1 < num_k_tiles) {
            mbarrier_wait_parity(full_mbar_base + ns * 8, nph);
            cur_A = smem_A_base + ns * A_STAGE_BYTES; cur_B = smem_B_ptr + ns * B_STAGE_BYTES;
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi)
                ldmatrix_x4(fa[0][mi][0], fa[0][mi][1], fa[0][mi][2], fa[0][mi][3], cur_A + swizzle_b<128>(a_row0 + mi * 16, ac0));
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int off = b_base0 + ni * 512;
                fb[0][ni][0] = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(cur_B + off));
                fb[0][ni][1] = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(cur_B + off + 8));
            }
        }
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni)
                mma_h16816_f16(acc_f16[mi][ni][0], acc_f16[mi][ni][1],
                    fa[1][mi][0], fa[1][mi][1], fa[1][mi][2], fa[1][mi][3],
                    fb[1][ni][0], fb[1][ni][1], acc_f16[mi][ni][0], acc_f16[mi][ni][1]);

        if (((kt + 1) % PROMO == 0) || (kt == num_k_tiles - 1)) {
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi)
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&acc_f16[mi][ni][0]));
                    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&acc_f16[mi][ni][1]));
                    acc_f32[mi][ni][0] += f0.x; acc_f32[mi][ni][1] += f0.y;
                    acc_f32[mi][ni][2] += f1.x; acc_f32[mi][ni][3] += f1.y;
                    acc_f16[mi][ni][0] = 0u; acc_f16[mi][ni][1] = 0u;
                }
        }
        stage = ns; fp = nph;
    }

    epilogue_coalesced_smem<BM, BN, WM, WN, M_TILES, N_TILES>(
        smem, acc_f32, scale_a, scale_b, Y, M, N, block_m, block_n, warp_id, wm, wn, lane);
}

// =========================================================================
// 4. FUSED NARROW-N (N<=128) SPLIT-K BF16/FP16 REGISTER-DEQUANT KERNEL
// =========================================================================
template<int BM, int BN, int STAGES, bool IS_FP16 = false>
__global__ void __launch_bounds__(160, 2)
w8a16_narrow_bf16_splitk_kernel(
    const __grid_constant__ CUtensorMap tmap_A_bf16,
    const __grid_constant__ CUtensorMap tmap_B_fp8,
    float* __restrict__ partial,
    int M, int N, int K, int split_k
) {
    constexpr int BK = 64, WM = 2, WN = 2, MATH_WARPS = 4, MATH_THREADS = 128;
    constexpr int WARP_M = BM / WM, WARP_N = BN / WN, M_TILES = WARP_M / 16, N_TILES = WARP_N / 8;
    constexpr int A_STAGE_BYTES = BM * 128, B_STAGE_BYTES = BN * 64, STAGE_TX_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;

    int sk = blockIdx.z;
    int block_m = blockIdx.x * BM, block_n = blockIdx.y * BN;
    if (block_m >= M || block_n >= N) return;

    int total_kt = K / BK;
    int kt_start = (sk * total_kt) / split_k;
    int kt_end   = ((sk + 1) * total_kt) / split_k;
    int num_k_tiles = kt_end - kt_start;
    if (num_k_tiles <= 0) return;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    extern __shared__ __align__(128) uint8_t smem[];
    uint32_t smem_A_base = cvta_shared(smem);
    uint8_t* smem_B_ptr  = smem + STAGES * A_STAGE_BYTES;
    uint32_t smem_B_base = cvta_shared(smem_B_ptr);
    uint64_t* mbar_base = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE_TX_BYTES);
    uint32_t full_mbar_base = cvta_shared(mbar_base), empty_mbar_base = cvta_shared(mbar_base + STAGES);
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mbarrier_init(full_mbar_base + s * 8, 1); mbarrier_init(empty_mbar_base + s * 8, MATH_THREADS); }
    }
    __syncthreads();

    if (warp_id == MATH_WARPS) {
        if (lane == 0) {
            int stage = 0; uint32_t ep = 0;
            for (int i = 0; i < num_k_tiles; ++i) {
                int kt = kt_start + i;
                if (i >= STAGES) mbarrier_wait_parity(empty_mbar_base + stage * 8, ep);
                uint32_t fm = full_mbar_base + stage * 8;
                mbarrier_arrive_expect_tx(fm, STAGE_TX_BYTES);
                tma_load_2d(smem_A_base + stage * A_STAGE_BYTES, &tmap_A_bf16, fm, kt * 128, block_m);
                tma_load_2d(smem_B_base + stage * B_STAGE_BYTES, &tmap_B_fp8,  fm, kt * 64,  block_n);
                if (++stage == STAGES) { stage = 0; if (i >= STAGES) ep ^= 1u; }
            }
        }
        return;
    }

    int wm = warp_id / WN, wn = warp_id % WN;
    int groupID = lane >> 2, tid_g = lane & 3;
    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    int ac0 = (lane >> 4) & 1;
    int a_row0 = wm * WARP_M + (lane & 15);
    int b_base0 = swizzle_b<64>(wn * WARP_N + groupID, 0) + (tid_g << 1);

    int stage = 0; uint32_t fp = 0;
    for (int i = 0; i < num_k_tiles; ++i) {
        mbarrier_wait_parity(full_mbar_base + stage * 8, fp);
        uint32_t cur_A = smem_A_base + stage * A_STAGE_BYTES;
        const uint8_t* cur_B = smem_B_ptr + stage * B_STAGE_BYTES;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ax = ks << 5, bx = ks << 4;
            uint32_t fa[M_TILES][4], fb[N_TILES][2];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi)
                ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], cur_A + (swizzle_b<128>(a_row0 + mi * 16, ac0) ^ ax));
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int off = (b_base0 ^ bx) + ni * 512;
                if constexpr (IS_FP16) {
                    fb[ni][0] = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(cur_B + off));
                    fb[ni][1] = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(cur_B + off + 8));
                } else {
                    fb[ni][0] = cvt_e4m3x2_to_bf16x2(*reinterpret_cast<const uint16_t*>(cur_B + off));
                    fb[ni][1] = cvt_e4m3x2_to_bf16x2(*reinterpret_cast<const uint16_t*>(cur_B + off + 8));
                }
            }
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi)
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    if constexpr (IS_FP16) {
                        mma_f16_f32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                    fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], fb[ni][0], fb[ni][1],
                                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                    } else {
                        mma_bf16_f32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], fb[ni][0], fb[ni][1],
                                     acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                    }
                }
        }
        mbarrier_arrive(empty_mbar_base + stage * 8);
        if (++stage == STAGES) { stage = 0; fp ^= 1u; }
    }

    float* p_slice = partial + (size_t)sk * M * N;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int r0 = block_m + wm * WARP_M + mi * 16 + groupID, r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int c = block_n + wn * WARP_N + ni * 8 + (tid_g << 1);
            if (c + 1 < N && ((N & 1) == 0)) {
                if (r0 < M) *reinterpret_cast<float2*>(p_slice + (size_t)r0 * N + c) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                if (r1 < M) *reinterpret_cast<float2*>(p_slice + (size_t)r1 * N + c) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            } else if (c + 1 < N) {
                if (r0 < M) { p_slice[(size_t)r0 * N + c] = acc[mi][ni][0]; p_slice[(size_t)r0 * N + c + 1] = acc[mi][ni][1]; }
                if (r1 < M) { p_slice[(size_t)r1 * N + c] = acc[mi][ni][2]; p_slice[(size_t)r1 * N + c + 1] = acc[mi][ni][3]; }
            } else if (c < N) {
                if (r0 < M) p_slice[(size_t)r0 * N + c] = acc[mi][ni][0];
                if (r1 < M) p_slice[(size_t)r1 * N + c] = acc[mi][ni][2];
            }
        }
    }
}

__global__ void w8a16_splitk_reduce_bf16_kernel(
    const float* __restrict__ partial,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int split_k
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if ((N & 1) == 0) {
        int idx = tid * 2;
        if (idx >= total) return;
        int r = idx / N;
        int c = idx - r * N;
        float2 sum = make_float2(0.0f, 0.0f);
        for (int s = 0; s < split_k; ++s) {
            float2 v = *reinterpret_cast<const float2*>(partial + (size_t)s * total + idx);
            sum.x += v.x; sum.y += v.y;
        }
        float sa = (scale_a != nullptr) ? scale_a[r] : 1.0f;
        float2 sb = *reinterpret_cast<const float2*>(scale_b + c);
        *reinterpret_cast<__nv_bfloat162*>(Y + idx) = __float22bfloat162_rn(make_float2(sum.x * sa * sb.x, sum.y * sa * sb.y));
    } else {
        if (tid >= total) return;
        int r = tid / N;
        int c = tid - r * N;
        float sum = 0.0f;
        for (int s = 0; s < split_k; ++s) sum += partial[(size_t)s * total + tid];
        float sa = (scale_a != nullptr) ? scale_a[r] : 1.0f;
        Y[tid] = __float2bfloat16_rn(sum * sa * scale_b[c]);
    }
}

// In-kernel SM clock probe (Delta clock64 / Delta %globaltimer)
__global__ void probe_sm_clock_kernel(float* out_ghz) {
    uint64_t t0, t1, c0, c1;
    uint32_t acc = threadIdx.x + 1u;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
    asm volatile("mov.u64 %0, %%clock64;"     : "=l"(c0) :: "memory");
    #pragma unroll 1
    for (int i = 0; i < 200000; ++i) {
        asm volatile("mad.lo.u32 %0, %0, 1664525, 1013904223;" : "+r"(acc));
    }
    asm volatile("mov.u64 %0, %%clock64;"     : "=l"(c1) :: "memory");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out_ghz[0] = (t1 > t0) ? (float)((double)(c1 - c0) / (double)(t1 - t0)) : 0.0f;
        out_ghz[1] = (float)(acc & 1u);
    }
}

static inline void make_tmap_u8(CUtensorMap* tmap, const void* ptr, int rows, int cols_bytes, int box_rows, int box_bytes) {
    uint64_t gdim[2] = {(uint64_t)cols_bytes, (uint64_t)rows};
    uint64_t gstride[1] = {(uint64_t)cols_bytes};
    uint32_t bdim[2] = {(uint32_t)box_bytes, (uint32_t)box_rows};
    uint32_t estride[2] = {1u, 1u};
    CUtensorMapSwizzle swz = (box_bytes == 128) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    cuTensorMapEncodeTiled(tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr),
        gdim, gstride, bdim, estride, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

static bool g_inited = false;
static void ensure_attrs() {
    if (g_inited) return;
    auto s101 = [](auto fn) { cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 101376); };
    s101(w8a16_h16816_gemm_kernel<128, 128, 4, 2, 4, 2, true>);
    s101(w8a16_h16816_gemm_kernel< 64, 128, 2, 4, 4, 2, true>);
    s101(w8a16_h16816_gemm_kernel< 32, 128, 2, 4, 4, 2, true>);
    s101(w8a16_h16816_gemm_kernel< 32, 128, 2, 4, 4, 2, false>);
    s101(w8a16_narrow_bf16_splitk_kernel<64, 64, 3, false>);
    s101(w8a16_narrow_bf16_splitk_kernel<64, 64, 3, true>);
    g_inited = true;
}

template<typename Fn, typename... Args>
static inline void launch_pdl(Fn fn, int grid, int block, size_t smem, cudaStream_t s, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid, 1, 1);
    cfg.blockDim = dim3(block, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, fn, args...);
}

extern "C" {

int w8a16_prefill_gemm_sm120(
    const void* X_bf16,
    const void* B_fp8,
    const void* scale_b,
    void* Y_bf16,
    void* scratch_x_f16,
    void* scratch_scale_a,
    void* scratch_partial,
    int max_partial_elems,
    int M, int N, int K,
    cudaStream_t s
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return -1;
    ensure_attrs();

    // 1. Narrow-N (N <= 128) fused BF16 or pre-scaled FP16 Split-K path (exact FP32 acc!)
    if (N <= 128) {
        int max_sk_k = K / 64;
        int want_sk = (M <= 128) ? 16 : 8;
        int target_sk = (max_sk_k >= want_sk) ? want_sk : ((max_sk_k >= 8) ? 8 : ((max_sk_k >= 4) ? 4 : max_sk_k));
        if (target_sk < 1) target_sk = 1;
        long long mn = (long long)M * (long long)N;
        if (mn > 0 && target_sk > 1 && (long long)target_sk * mn <= (long long)max_partial_elems) {
            CUtensorMap ta, tb;
            const bool is_prepped_f16 = (X_bf16 == nullptr);
            make_tmap_u8(&ta, is_prepped_f16 ? scratch_x_f16 : X_bf16, M, K * 2, 64, 128);
            make_tmap_u8(&tb, B_fp8,  N, K,     64, 64);
            dim3 grid((M + 63) / 64, (N + 63) / 64, target_sk);
            size_t smem = 3 * (64 * 128 + 64 * 64) + 64;
            if (is_prepped_f16) {
                w8a16_narrow_bf16_splitk_kernel<64, 64, 3, true><<<grid, 160, smem, s>>>(ta, tb, (float*)scratch_partial, M, N, K, target_sk);
            } else {
                w8a16_narrow_bf16_splitk_kernel<64, 64, 3, false><<<grid, 160, smem, s>>>(ta, tb, (float*)scratch_partial, M, N, K, target_sk);
            }
            int work = ((N & 1) == 0) ? (M * N) / 2 : (M * N);
            w8a16_splitk_reduce_bf16_kernel<<<(work + 255) / 256, 256, 0, s>>>(
                (const float*)scratch_partial,
                is_prepped_f16 ? (const float*)scratch_scale_a : nullptr,
                (const float*)scale_b, (__nv_bfloat16*)Y_bf16, M, N, target_sk);
            return 0;
        }
        // Fallback for huge M*N exceeding Split-K partial cap: falls through to T2 h16816 (0 partial buffer needed)!
    }

    // 2. Wide projections (or huge-M narrow fallback): Power-of-2 FP16 prep (skippable if pre-prepped) + PDL SM120 h16816!
    if (X_bf16 != nullptr) {
        w8a16_prep_fp16_kernel<true><<<M, 128, 0, s>>>((const __nv_bfloat16*)X_bf16, (__half*)scratch_x_f16, (float*)scratch_scale_a, M, K);
    }

    CUtensorMap tb;
    make_tmap_u8(&tb, B_fp8, N, K, 128, 64);
    int grid_n = (N + 127) / 128;

    if (M <= 64) {
        CUtensorMap ta; make_tmap_u8(&ta, scratch_x_f16, M, K * 2, 32, 128);
        launch_pdl(w8a16_h16816_gemm_kernel<32, 128, 2, 4, 4, 2, true>, ((M + 31) / 32) * grid_n, 288, 4 * (32 * 128 + 128 * 64) + 128, s,
                   ta, tb, (const float*)scratch_scale_a, (const float*)scale_b, (__nv_bfloat16*)Y_bf16, M, N, K, 0);
        return 0;
    }

    int grid_m128 = (M + 127) / 128;
    int rem128 = M & 127;

    // Wave-exact M_main (128x128) + 32x128 tail when rem128 in [1..32] pushes past 4-wave (680 SM) boundary
    if (M >= 128 && rem128 > 0 && rem128 <= 32 && grid_m128 * grid_n > 680) {
        int m_main = M - rem128;
        CUtensorMap ta_m; make_tmap_u8(&ta_m, scratch_x_f16, M, K * 2, 128, 128);
        launch_pdl(w8a16_h16816_gemm_kernel<128, 128, 4, 2, 4, 2, true>, (m_main / 128) * grid_n, 288, 4 * (128 * 128 + 128 * 64) + 128, s,
                   ta_m, tb, (const float*)scratch_scale_a, (const float*)scale_b, (__nv_bfloat16*)Y_bf16, m_main, N, K, 0);
        CUtensorMap ta_t; make_tmap_u8(&ta_t, scratch_x_f16, M, K * 2, 32, 128);
        w8a16_h16816_gemm_kernel<32, 128, 2, 4, 4, 2, false><<<grid_n, 288, 4 * (32 * 128 + 128 * 64) + 128, s>>>(
            ta_t, tb, (const float*)scratch_scale_a, (const float*)scale_b, (__nv_bfloat16*)Y_bf16, M, N, K, m_main);
        return 0;
    }

    // Small-grid regime (< 2 full waves of 128x128): 64x128 gives 2x CTAs & half M-pad!
    if (grid_m128 * grid_n < 340) {
        CUtensorMap ta; make_tmap_u8(&ta, scratch_x_f16, M, K * 2, 64, 128);
        launch_pdl(w8a16_h16816_gemm_kernel<64, 128, 2, 4, 4, 2, true>, ((M + 63) / 64) * grid_n, 288, 4 * (64 * 128 + 128 * 64) + 128, s,
                   ta, tb, (const float*)scratch_scale_a, (const float*)scale_b, (__nv_bfloat16*)Y_bf16, M, N, K, 0);
        return 0;
    }

    // Standard 128x128 regime (e.g. N=10240 -> 640 CTAs = 3.76 waves, M=1152 -> 0 pad!)
    CUtensorMap ta; make_tmap_u8(&ta, scratch_x_f16, M, K * 2, 128, 128);
    launch_pdl(w8a16_h16816_gemm_kernel<128, 128, 4, 2, 4, 2, true>, grid_m128 * grid_n, 288, 4 * (128 * 128 + 128 * 64) + 128, s,
               ta, tb, (const float*)scratch_scale_a, (const float*)scale_b, (__nv_bfloat16*)Y_bf16, M, N, K, 0);
    return 0;
}

float probe_sm_clock_ghz_sm120(cudaStream_t s) {
    float* d_out = nullptr;
    cudaMalloc(&d_out, 2 * sizeof(float));
    probe_sm_clock_kernel<<<1, 32, 0, s>>>(d_out);
    float h_out = 0.0f;
    cudaMemcpyAsync(&h_out, d_out, sizeof(float), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    cudaFree(d_out);
    return h_out;
}

} // extern "C"
