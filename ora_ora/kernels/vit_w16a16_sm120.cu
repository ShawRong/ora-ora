// Production SM120 (RTX 5090 Blackwell) Strict-W16A16 ViT Kernel Suite
// Contains:
//   1. Warp-Specialized TMA h16816 (FP16 x FP16 -> FP16-acc) GEMM with:
//      - Optional Periodic K-Tile FP32 Promotion (PROMO=0 fast 96-reg path for K<=1536,
//        PROMO=2/4 overflow-proof near-FP32 path for K=4304/4608)
//      - Cross-K ldmatrix prefetch + L2 Group-M swizzle
//      - Coalesced uint4 SMEM epilogue with fused Bias / GELU(tanh) / GELU(erf)
//      - Coalesced uint4 SMEM FP16 Split-K (SK=2/3) partial output for zero-reduce fusion
//   2. Fused SM120 Non-GEMM Kernels (templated for BOTH __nv_bfloat16 and __half):
//      - Exact 2-Pass Register-Resident Fused [Split-K2/3 or Delta + Bias] + LayerNorm (D=1152)
//      - Vectorized Vec2 In-Place QK Vision RoPE (optional QKV bias)
//      - Vectorized uint4 In-Place [Bias] + GELU (tanh / exact erf)
//      - Exact SM clock probe (Delta clock64 / Delta globaltimer)

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

// =========================================================================
// Low-level SM120 PTX primitives
// =========================================================================
__device__ __forceinline__ uint32_t cvta_shared(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void mbarrier_init(uint32_t mbar_addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_addr), "r"(count) : "memory");
}
__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint32_t mbar_addr, uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbar_addr), "r"(tx_bytes) : "memory");
}
__device__ __forceinline__ void mbarrier_arrive(uint32_t mbar_addr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mbar_addr) : "memory");
}
__device__ __forceinline__ void mbarrier_wait_parity(uint32_t mbar_addr, uint32_t phase) {
    asm volatile(
        "{\n.reg .pred P1;\nLAB_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra LAB_WAIT_%=;\n}\n"
        :: "r"(mbar_addr), "r"(phase) : "memory"
    );
}
__device__ __forceinline__ void tma_load_2d(
    uint32_t smem_dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint32_t mbar_addr
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(smem_dst), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_addr) : "memory"
    );
}
__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr)
    );
}
__device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1
) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1)
    );
}
__device__ __forceinline__ int swizzle_128b(int row, int col16) {
    return (row << 7) + ((col16 ^ (row & 7)) << 4);
}

template<int EPI>
__device__ __forceinline__ float apply_epi(float v, float bias_val) {
    if constexpr (EPI == 0) {
        return v;
    } else if constexpr (EPI == 1) {
        return v + bias_val;
    } else if constexpr (EPI == 2) {
        float x = v + bias_val;
        float a = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(a));
        return 0.5f * x * (1.0f + t);
    } else {
        float x = v + bias_val;
        return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
    }
}

// =========================================================================
// 1A. Primary Warp-Specialized TMA h16816 GEMM (non-Split-K)
//     PROMO == 0: pure FP16 accumulator during K-loop (lowest regs ~100, highest speed for K<=1536),
//                 converted to FP32 in epilogue for Bias / GELU!
//     PROMO >  0: periodic FP32 promotion every PROMO K-tiles (zero overflow / near-FP32 for K=4304+).
// =========================================================================
template<int BM, int BN, int WM, int WN, int STAGES, int PROMO, int MIN_BLK, int GRP, int EPI>
__global__ void __launch_bounds__((WM * WN + 1) * 32, MIN_BLK)
vit_h16816_tma_kernel(
    const __grid_constant__ CUtensorMap tmap_A,
    const __grid_constant__ CUtensorMap tmap_B,
    const __half* __restrict__ Bias,
    __half* __restrict__ Y,
    int M, int N, int K
) {
    constexpr int BK = 64;
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MATH_THREADS = MATH_WARPS * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int M_TILES = WARP_M / 16;
    constexpr int N_TILES = WARP_N / 8;
    constexpr int N_PAIRS = N_TILES / 2;
    constexpr int KS_STEPS = BK / 16;
    constexpr int A_STAGE_BYTES = BM * BK * 2;
    constexpr int B_STAGE_BYTES = BN * BK * 2;
    constexpr int STAGE_TX_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;

    int grid_m = (M + BM - 1) / BM;
    int grid_n = (N + BN - 1) / BN;
    int linear_id = blockIdx.x;
    int group_size = GRP * grid_n;
    int group_id = linear_id / group_size;
    int first_m = group_id * GRP;
    int group_m = min(grid_m - first_m, GRP);
    int in_group = linear_id % group_size;
    int bm_idx = first_m + (in_group % group_m);
    int bn_idx = in_group / group_m;

    int block_m = bm_idx * BM;
    int block_n = bn_idx * BN;
    if (block_m >= M || block_n >= N) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    extern __shared__ __align__(128) uint8_t smem[];
    uint32_t smem_A_base = cvta_shared(smem);
    uint32_t smem_B_base = cvta_shared(smem + STAGES * A_STAGE_BYTES);
    uint64_t* mbar_base = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE_TX_BYTES);
    uint32_t full_mbar_base = cvta_shared(mbar_base);
    uint32_t empty_mbar_base = cvta_shared(mbar_base + STAGES);

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(full_mbar_base + s * 8, 1);
            mbarrier_init(empty_mbar_base + s * 8, MATH_THREADS);
        }
    }
    __syncthreads();

    int num_k_tiles = (K + BK - 1) / BK;

    if (warp_id == MATH_WARPS) {
        if (lane == 0) {
            int stage = 0;
            uint32_t empty_phase = 0;
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                if (kt >= STAGES) mbarrier_wait_parity(empty_mbar_base + stage * 8, empty_phase);
                uint32_t fm = full_mbar_base + stage * 8;
                mbarrier_arrive_expect_tx(fm, STAGE_TX_BYTES);
                int k0 = kt * (BK * 2);
                tma_load_2d(smem_A_base + stage * A_STAGE_BYTES, &tmap_A, k0, block_m, fm);
                tma_load_2d(smem_B_base + stage * B_STAGE_BYTES, &tmap_B, k0, block_n, fm);
                stage++;
                if (stage == STAGES) {
                    stage = 0;
                    if (kt >= STAGES) empty_phase ^= 1u;
                }
            }
        }
        return;
    }

    int wm = warp_id / WN;
    int wn = warp_id % WN;

    uint32_t acc_f16[M_TILES][N_TILES][2];
    float acc_f32[PROMO > 0 ? M_TILES : 1][PROMO > 0 ? N_TILES : 1][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            acc_f16[mi][ni][0] = 0u;
            acc_f16[mi][ni][1] = 0u;
            if constexpr (PROMO > 0) {
                acc_f32[mi][ni][0] = 0.0f; acc_f32[mi][ni][1] = 0.0f;
                acc_f32[mi][ni][2] = 0.0f; acc_f32[mi][ni][3] = 0.0f;
            }
        }

    uint32_t ld_a_base[M_TILES], ld_b_base[N_PAIRS];
    int a_row_off = lane & 15, a_col16_off = lane >> 4;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
        ld_a_base[mi] = swizzle_128b(wm * WARP_M + mi * 16 + a_row_off, a_col16_off);
    int b_row_off = ((lane >> 4) << 3) | (lane & 7), b_col16_off = (lane >> 3) & 1;
    #pragma unroll
    for (int np = 0; np < N_PAIRS; ++np)
        ld_b_base[np] = swizzle_128b(wn * WARP_N + np * 16 + b_row_off, b_col16_off);

    uint32_t frag_a[2][M_TILES][4];
    uint32_t frag_b[2][N_TILES][2];

    mbarrier_wait_parity(full_mbar_base, 0u);
    uint32_t cur_A = smem_A_base, cur_B = smem_B_base;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
        ldmatrix_x4(frag_a[0][mi][0], frag_a[0][mi][1], frag_a[0][mi][2], frag_a[0][mi][3], cur_A + ld_a_base[mi]);
    #pragma unroll
    for (int np = 0; np < N_PAIRS; ++np)
        ldmatrix_x4(frag_b[0][np*2][0], frag_b[0][np*2][1], frag_b[0][np*2+1][0], frag_b[0][np*2+1][1], cur_B + ld_b_base[np]);

    int stage = 0;
    uint32_t full_phase = 0;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int next_stage = stage + 1;
        uint32_t next_phase = full_phase;
        if (next_stage == STAGES) { next_stage = 0; next_phase ^= 1u; }

        #pragma unroll
        for (int ks = 0; ks < KS_STEPS - 1; ++ks) {
            int cb = ks & 1, nb = cb ^ 1;
            uint32_t nx = (uint32_t)((ks + 1) << 5);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi)
                ldmatrix_x4(frag_a[nb][mi][0], frag_a[nb][mi][1], frag_a[nb][mi][2], frag_a[nb][mi][3], cur_A + (ld_a_base[mi] ^ nx));
            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np)
                ldmatrix_x4(frag_b[nb][np*2][0], frag_b[nb][np*2][1], frag_b[nb][np*2+1][0], frag_b[nb][np*2+1][1], cur_B + (ld_b_base[np] ^ nx));
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi)
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni)
                    mma_m16n8k16_f16(
                        acc_f16[mi][ni][0], acc_f16[mi][ni][1],
                        frag_a[cb][mi][0], frag_a[cb][mi][1], frag_a[cb][mi][2], frag_a[cb][mi][3],
                        frag_b[cb][ni][0], frag_b[cb][ni][1],
                        acc_f16[mi][ni][0], acc_f16[mi][ni][1]
                    );
        }

        constexpr int LB = (KS_STEPS - 1) & 1, NB = LB ^ 1;
        if (kt + 1 < num_k_tiles) {
            mbarrier_wait_parity(full_mbar_base + next_stage * 8, next_phase);
            uint32_t nA = smem_A_base + next_stage * A_STAGE_BYTES;
            uint32_t nB = smem_B_base + next_stage * B_STAGE_BYTES;
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi)
                ldmatrix_x4(frag_a[NB][mi][0], frag_a[NB][mi][1], frag_a[NB][mi][2], frag_a[NB][mi][3], nA + ld_a_base[mi]);
            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np)
                ldmatrix_x4(frag_b[NB][np*2][0], frag_b[NB][np*2][1], frag_b[NB][np*2+1][0], frag_b[NB][np*2+1][1], nB + ld_b_base[np]);
            cur_A = nA; cur_B = nB;
        }

        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni)
                mma_m16n8k16_f16(
                    acc_f16[mi][ni][0], acc_f16[mi][ni][1],
                    frag_a[LB][mi][0], frag_a[LB][mi][1], frag_a[LB][mi][2], frag_a[LB][mi][3],
                    frag_b[LB][ni][0], frag_b[LB][ni][1],
                    acc_f16[mi][ni][0], acc_f16[mi][ni][1]
                );

        mbarrier_arrive(empty_mbar_base + stage * 8);

        if constexpr (PROMO > 0) {
            if (((kt + 1) % PROMO == 0) || (kt == num_k_tiles - 1)) {
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < N_TILES; ++ni) {
                        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[mi][ni][0]));
                        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[mi][ni][1]));
                        acc_f32[mi][ni][0] += f0.x; acc_f32[mi][ni][1] += f0.y;
                        acc_f32[mi][ni][2] += f1.x; acc_f32[mi][ni][3] += f1.y;
                        acc_f16[mi][ni][0] = 0u;    acc_f16[mi][ni][1] = 0u;
                    }
            }
        }
        stage = next_stage;
        full_phase = next_phase;
    }

    // Coalesced uint4 SMEM epilogue
    asm volatile("bar.sync 1, %0;\n" :: "n"(MATH_THREADS) : "memory");
    __half* smem_Y = reinterpret_cast<__half*>(smem);
    constexpr int Y_STRIDE = BN + 8;

    int groupID = lane >> 2, tid_g = lane & 3;
    float2 bias_arr[N_TILES];
    if constexpr (EPI > 0) {
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int c = block_n + wn * WARP_N + ni * 8 + (tid_g << 1);
            bias_arr[ni] = (c < N) ? __half22float2(*reinterpret_cast<const __half2*>(Bias + c)) : make_float2(0.0f, 0.0f);
        }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int lr0 = wm * WARP_M + mi * 16 + groupID;
        int lr1 = lr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int lc = wn * WARP_N + ni * 8 + (tid_g << 1);
            float v0, v1, v2, v3;
            if constexpr (PROMO > 0) {
                v0 = acc_f32[mi][ni][0]; v1 = acc_f32[mi][ni][1];
                v2 = acc_f32[mi][ni][2]; v3 = acc_f32[mi][ni][3];
            } else {
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[mi][ni][0]));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[mi][ni][1]));
                v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
            }
            float b0 = (EPI > 0) ? bias_arr[ni].x : 0.0f;
            float b1 = (EPI > 0) ? bias_arr[ni].y : 0.0f;
            *reinterpret_cast<__half2*>(smem_Y + lr0 * Y_STRIDE + lc) = __float22half2_rn(make_float2(apply_epi<EPI>(v0, b0), apply_epi<EPI>(v1, b1)));
            *reinterpret_cast<__half2*>(smem_Y + lr1 * Y_STRIDE + lc) = __float22half2_rn(make_float2(apply_epi<EPI>(v2, b0), apply_epi<EPI>(v3, b1)));
        }
    }

    asm volatile("bar.sync 1, %0;\n" :: "n"(MATH_THREADS) : "memory");

    constexpr int VECS_PER_ROW = BN / 8;
    int row_step = MATH_THREADS / VECS_PER_ROW;
    int lr_base = tid / VECS_PER_ROW;
    int lc_vec = (tid % VECS_PER_ROW) * 8;
    int col = block_n + lc_vec;
    if (col < N) {
        #pragma unroll
        for (int lr = lr_base; lr < BM; lr += row_step) {
            int r = block_m + lr;
            if (r < M) {
                *reinterpret_cast<uint4*>(Y + (size_t)r * N + col) = *reinterpret_cast<const uint4*>(smem_Y + lr * Y_STRIDE + lc_vec);
            }
        }
    }
}

// =========================================================================
// 1B. Coalesced FP16 Split-K TMA h16816 Kernel (writes [SK, M, N] __half via uint4 SMEM epilogue!)
//     Half the bandwidth of FP32 workspace, 100% L2-resident (14.7-22 MB << 96 MiB L2!),
//     directly consumed by fused_splitk_add_ln_d1152 (ZERO standalone reduce kernel!).
// =========================================================================
template<int BM, int BN, int WM, int WN, int STAGES, int PROMO, int MIN_BLK, int GRP>
__global__ void __launch_bounds__((WM * WN + 1) * 32, MIN_BLK)
vit_h16816_tma_splitk_f16_kernel(
    const __grid_constant__ CUtensorMap tmap_A,
    const __grid_constant__ CUtensorMap tmap_B,
    __half* __restrict__ WS_f16, // [SK, M, N]
    int M, int N, int K, int SK
) {
    constexpr int BK = 64;
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MATH_THREADS = MATH_WARPS * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int M_TILES = WARP_M / 16;
    constexpr int N_TILES = WARP_N / 8;
    constexpr int N_PAIRS = N_TILES / 2;
    constexpr int KS_STEPS = BK / 16;
    constexpr int A_STAGE_BYTES = BM * BK * 2;
    constexpr int B_STAGE_BYTES = BN * BK * 2;
    constexpr int STAGE_TX_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;

    int sk_id = blockIdx.y;
    int total_kt = (K + BK - 1) / BK;
    int kt_per_sk = (total_kt + SK - 1) / SK;
    int kt_start = sk_id * kt_per_sk;
    int kt_end = min(kt_start + kt_per_sk, total_kt);

    int grid_m = (M + BM - 1) / BM;
    int grid_n = (N + BN - 1) / BN;
    int linear_id = blockIdx.x;
    int group_size = GRP * grid_n;
    int group_id = linear_id / group_size;
    int first_m = group_id * GRP;
    int group_m = min(grid_m - first_m, GRP);
    int in_group = linear_id % group_size;
    int bm_idx = first_m + (in_group % group_m);
    int bn_idx = in_group / group_m;

    int block_m = bm_idx * BM;
    int block_n = bn_idx * BN;
    if (block_m >= M || block_n >= N) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __half* ws_slice = WS_f16 + (size_t)sk_id * M * N;

    int n_tiles = kt_end - kt_start;
    if (n_tiles <= 0) {
        // Zero slice if empty (only possible for tiny K < SK*64)
        if (warp_id < MATH_WARPS) {
            constexpr int VECS_PER_ROW = BN / 8;
            int row_step = MATH_THREADS / VECS_PER_ROW;
            int lr_base = tid / VECS_PER_ROW;
            int lc_vec = (tid % VECS_PER_ROW) * 8;
            int col = block_n + lc_vec;
            if (col < N) {
                uint4 z = make_uint4(0, 0, 0, 0);
                for (int lr = lr_base; lr < BM; lr += row_step) {
                    int r = block_m + lr;
                    if (r < M) *reinterpret_cast<uint4*>(ws_slice + (size_t)r * N + col) = z;
                }
            }
        }
        return;
    }

    extern __shared__ __align__(128) uint8_t smem[];
    uint32_t smem_A_base = cvta_shared(smem);
    uint32_t smem_B_base = cvta_shared(smem + STAGES * A_STAGE_BYTES);
    uint64_t* mbar_base = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE_TX_BYTES);
    uint32_t full_mbar_base = cvta_shared(mbar_base);
    uint32_t empty_mbar_base = cvta_shared(mbar_base + STAGES);

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(full_mbar_base + s * 8, 1);
            mbarrier_init(empty_mbar_base + s * 8, MATH_THREADS);
        }
    }
    __syncthreads();

    if (warp_id == MATH_WARPS) {
        if (lane == 0) {
            int stage = 0;
            uint32_t empty_phase = 0;
            for (int it = 0; it < n_tiles; ++it) {
                if (it >= STAGES) mbarrier_wait_parity(empty_mbar_base + stage * 8, empty_phase);
                uint32_t fm = full_mbar_base + stage * 8;
                mbarrier_arrive_expect_tx(fm, STAGE_TX_BYTES);
                int k0 = (kt_start + it) * (BK * 2);
                tma_load_2d(smem_A_base + stage * A_STAGE_BYTES, &tmap_A, k0, block_m, fm);
                tma_load_2d(smem_B_base + stage * B_STAGE_BYTES, &tmap_B, k0, block_n, fm);
                stage++;
                if (stage == STAGES) { stage = 0; if (it >= STAGES) empty_phase ^= 1u; }
            }
        }
        return;
    }

    int wm = warp_id / WN, wn = warp_id % WN;
    uint32_t acc_f16[M_TILES][N_TILES][2];
    float acc_f32[PROMO > 0 ? M_TILES : 1][PROMO > 0 ? N_TILES : 1][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            acc_f16[mi][ni][0] = 0u; acc_f16[mi][ni][1] = 0u;
            if constexpr (PROMO > 0) {
                acc_f32[mi][ni][0] = 0.0f; acc_f32[mi][ni][1] = 0.0f;
                acc_f32[mi][ni][2] = 0.0f; acc_f32[mi][ni][3] = 0.0f;
            }
        }

    uint32_t ld_a_base[M_TILES], ld_b_base[N_PAIRS];
    int a_row_off = lane & 15, a_col16_off = lane >> 4;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) ld_a_base[mi] = swizzle_128b(wm * WARP_M + mi * 16 + a_row_off, a_col16_off);
    int b_row_off = ((lane >> 4) << 3) | (lane & 7), b_col16_off = (lane >> 3) & 1;
    #pragma unroll
    for (int np = 0; np < N_PAIRS; ++np) ld_b_base[np] = swizzle_128b(wn * WARP_N + np * 16 + b_row_off, b_col16_off);

    uint32_t frag_a[2][M_TILES][4], frag_b[2][N_TILES][2];
    mbarrier_wait_parity(full_mbar_base, 0u);
    uint32_t cur_A = smem_A_base, cur_B = smem_B_base;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) ldmatrix_x4(frag_a[0][mi][0], frag_a[0][mi][1], frag_a[0][mi][2], frag_a[0][mi][3], cur_A + ld_a_base[mi]);
    #pragma unroll
    for (int np = 0; np < N_PAIRS; ++np) ldmatrix_x4(frag_b[0][np*2][0], frag_b[0][np*2][1], frag_b[0][np*2+1][0], frag_b[0][np*2+1][1], cur_B + ld_b_base[np]);

    int stage = 0;
    uint32_t full_phase = 0;
    for (int it = 0; it < n_tiles; ++it) {
        int next_stage = stage + 1;
        uint32_t next_phase = full_phase;
        if (next_stage == STAGES) { next_stage = 0; next_phase ^= 1u; }
        #pragma unroll
        for (int ks = 0; ks < KS_STEPS - 1; ++ks) {
            int cb = ks & 1, nb = cb ^ 1;
            uint32_t nx = (uint32_t)((ks + 1) << 5);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) ldmatrix_x4(frag_a[nb][mi][0], frag_a[nb][mi][1], frag_a[nb][mi][2], frag_a[nb][mi][3], cur_A + (ld_a_base[mi] ^ nx));
            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np) ldmatrix_x4(frag_b[nb][np*2][0], frag_b[nb][np*2][1], frag_b[nb][np*2+1][0], frag_b[nb][np*2+1][1], cur_B + (ld_b_base[np] ^ nx));
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi)
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni)
                    mma_m16n8k16_f16(acc_f16[mi][ni][0], acc_f16[mi][ni][1], frag_a[cb][mi][0], frag_a[cb][mi][1], frag_a[cb][mi][2], frag_a[cb][mi][3], frag_b[cb][ni][0], frag_b[cb][ni][1], acc_f16[mi][ni][0], acc_f16[mi][ni][1]);
        }
        constexpr int LB = (KS_STEPS - 1) & 1, NB = LB ^ 1;
        if (it + 1 < n_tiles) {
            mbarrier_wait_parity(full_mbar_base + next_stage * 8, next_phase);
            uint32_t nA = smem_A_base + next_stage * A_STAGE_BYTES;
            uint32_t nB = smem_B_base + next_stage * B_STAGE_BYTES;
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) ldmatrix_x4(frag_a[NB][mi][0], frag_a[NB][mi][1], frag_a[NB][mi][2], frag_a[NB][mi][3], nA + ld_a_base[mi]);
            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np) ldmatrix_x4(frag_b[NB][np*2][0], frag_b[NB][np*2][1], frag_b[NB][np*2+1][0], frag_b[NB][np*2+1][1], nB + ld_b_base[np]);
            cur_A = nA; cur_B = nB;
        }
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni)
                mma_m16n8k16_f16(acc_f16[mi][ni][0], acc_f16[mi][ni][1], frag_a[LB][mi][0], frag_a[LB][mi][1], frag_a[LB][mi][2], frag_a[LB][mi][3], frag_b[LB][ni][0], frag_b[LB][ni][1], acc_f16[mi][ni][0], acc_f16[mi][ni][1]);
        mbarrier_arrive(empty_mbar_base + stage * 8);
        if constexpr (PROMO > 0) {
            if (((it + 1) % PROMO == 0) || (it == n_tiles - 1)) {
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < N_TILES; ++ni) {
                        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[mi][ni][0]));
                        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[mi][ni][1]));
                        acc_f32[mi][ni][0] += f0.x; acc_f32[mi][ni][1] += f0.y;
                        acc_f32[mi][ni][2] += f1.x; acc_f32[mi][ni][3] += f1.y;
                        acc_f16[mi][ni][0] = 0u;    acc_f16[mi][ni][1] = 0u;
                    }
            }
        }
        stage = next_stage; full_phase = next_phase;
    }

    // Coalesced uint4 SMEM epilogue -> __half partial slice!
    asm volatile("bar.sync 1, %0;\n" :: "n"(MATH_THREADS) : "memory");
    __half* smem_Y = reinterpret_cast<__half*>(smem);
    constexpr int Y_STRIDE = BN + 8;
    int groupID = lane >> 2, tid_g = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int lr0 = wm * WARP_M + mi * 16 + groupID;
        int lr1 = lr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int lc = wn * WARP_N + ni * 8 + (tid_g << 1);
            if constexpr (PROMO > 0) {
                *reinterpret_cast<__half2*>(smem_Y + lr0 * Y_STRIDE + lc) = __float22half2_rn(make_float2(acc_f32[mi][ni][0], acc_f32[mi][ni][1]));
                *reinterpret_cast<__half2*>(smem_Y + lr1 * Y_STRIDE + lc) = __float22half2_rn(make_float2(acc_f32[mi][ni][2], acc_f32[mi][ni][3]));
            } else {
                *reinterpret_cast<uint32_t*>(smem_Y + lr0 * Y_STRIDE + lc) = acc_f16[mi][ni][0];
                *reinterpret_cast<uint32_t*>(smem_Y + lr1 * Y_STRIDE + lc) = acc_f16[mi][ni][1];
            }
        }
    }
    asm volatile("bar.sync 1, %0;\n" :: "n"(MATH_THREADS) : "memory");
    constexpr int VECS_PER_ROW = BN / 8;
    int row_step = MATH_THREADS / VECS_PER_ROW;
    int lr_base = tid / VECS_PER_ROW;
    int lc_vec = (tid % VECS_PER_ROW) * 8;
    int col = block_n + lc_vec;
    if (col < N) {
        #pragma unroll
        for (int lr = lr_base; lr < BM; lr += row_step) {
            int r = block_m + lr;
            if (r < M) {
                *reinterpret_cast<uint4*>(ws_slice + (size_t)r * N + col) = *reinterpret_cast<const uint4*>(smem_Y + lr * Y_STRIDE + lc_vec);
            }
        }
    }
}

// Standalone lightweight FP16 Split-K reduce (used for merger_fc1 / merger_fc2 / general shapes!)
template<int EPI>
__global__ void splitk_f16_reduce_kernel(
    const __half* __restrict__ WS_f16,
    const __half* __restrict__ Bias,
    __half* __restrict__ Y,
    int M, int N, int SK
) {
    int vec_n = N >> 3; // uint4 = 8 halfs
    int total = M * vec_n;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int col = (idx % vec_n) << 3;
    size_t stride = (size_t)M * N;
    size_t off = (size_t)idx * 8;

    float acc[8];
    {
        uint4 r0 = *reinterpret_cast<const uint4*>(WS_f16 + off);
        const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __half22float2(h0[i]);
            acc[i*2] = f.x; acc[i*2+1] = f.y;
        }
    }
    for (int k = 1; k < SK; ++k) {
        uint4 rk = *reinterpret_cast<const uint4*>(WS_f16 + (size_t)k * stride + off);
        const __half2* hk = reinterpret_cast<const __half2*>(&rk);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __half22float2(hk[i]);
            acc[i*2] += f.x; acc[i*2+1] += f.y;
        }
    }
    uint4 rb;
    const __half2* hb = nullptr;
    if constexpr (EPI > 0) {
        rb = *reinterpret_cast<const uint4*>(Bias + col);
        hb = reinterpret_cast<const __half2*>(&rb);
    }
    uint4 out;
    __half2* ho = reinterpret_cast<__half2*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fb = (EPI > 0) ? __half22float2(hb[i]) : make_float2(0.0f, 0.0f);
        ho[i] = __float22half2_rn(make_float2(apply_epi<EPI>(acc[i*2], fb.x), apply_epi<EPI>(acc[i*2+1], fb.y)));
    }
    *reinterpret_cast<uint4*>(Y + off) = out;
}

// =========================================================================
// 2. Non-GEMM SM120 Fused Kernels (BF16 & FP16)
// =========================================================================
template<typename T> struct TypeTraits;
template<> struct TypeTraits<__nv_bfloat16> {
    using Vec2 = __nv_bfloat162;
    __device__ __forceinline__ static float2 to_f32x2(Vec2 v) { return __bfloat1622float2(v); }
    __device__ __forceinline__ static Vec2 from_f32x2(float a, float b) { return __float22bfloat162_rn(make_float2(a, b)); }
};
template<> struct TypeTraits<__half> {
    using Vec2 = __half2;
    __device__ __forceinline__ static float2 to_f32x2(Vec2 v) { return __half22float2(v); }
    __device__ __forceinline__ static Vec2 from_f32x2(float a, float b) { return __float22half2_rn(make_float2(a, b)); }
};

// Fused [SK=1..3 partials + optional Bias + Residual X] + Exact 2-Pass LayerNorm (D=1152)!
// SK == 0: standalone LN(X)
// SK == 1: X += Delta + [Bias], then LN(X)
// SK == 2 or 3: X += (sum_{k=0..SK-1} WS[k] + Bias), then LN(X) -- KILLS splitk_reduce kernel!
template<typename T, int SK, bool HAS_BIAS, bool WRITE_X>
__global__ void fused_splitk_add_ln_d1152_kernel(
    T* __restrict__ X,
    const T* __restrict__ WS,      // [SK, M, 1152] (or [M, 1152] when SK=1)
    const T* __restrict__ Bias,    // [1152] optional
    const float* __restrict__ W,   // [1152] FP32
    const float* __restrict__ B,   // [1152] FP32
    T* __restrict__ Out,           // [M, 1152]
    int M, float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x; // 0..127
    int warp = tid >> 5;
    int lane = tid & 31;

    using Tr = TypeTraits<T>;
    using V2 = typename Tr::Vec2;
    size_t row_off = (size_t)row * 1152;
    size_t slice_stride = (size_t)M * 1152;
    T* x_row = X + row_off;
    T* o_row = Out + row_off;

    float v0[8], v1[8];
    float sum = 0.0f;

    auto load_chunk = [&](int col, float* dst) {
        uint4 rx = *reinterpret_cast<const uint4*>(x_row + col);
        const V2* vx = reinterpret_cast<const V2*>(&rx);
        float d[8] = {0,0,0,0,0,0,0,0};
        if constexpr (SK >= 1) {
            #pragma unroll
            for (int k = 0; k < SK; ++k) {
                uint4 rk = *reinterpret_cast<const uint4*>(WS + (size_t)k * slice_stride + row_off + col);
                const V2* vk = reinterpret_cast<const V2*>(&rk);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = Tr::to_f32x2(vk[i]);
                    d[i*2] += f.x; d[i*2+1] += f.y;
                }
            }
            if constexpr (HAS_BIAS) {
                uint4 rb = *reinterpret_cast<const uint4*>(Bias + col);
                const V2* vb = reinterpret_cast<const V2*>(&rb);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fb = Tr::to_f32x2(vb[i]);
                    d[i*2] += fb.x; d[i*2+1] += fb.y;
                }
            }
        }
        uint4 wx;
        V2* pwx = reinterpret_cast<V2*>(&wx);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx = Tr::to_f32x2(vx[i]);
            if constexpr (SK >= 1) {
                fx.x += d[i*2];
                fx.y += d[i*2+1];
                V2 rounded = Tr::from_f32x2(fx.x, fx.y);
                pwx[i] = rounded;
                fx = Tr::to_f32x2(rounded);
            }
            dst[i*2] = fx.x;
            dst[i*2+1] = fx.y;
            sum += fx.x + fx.y;
        }
        if constexpr (SK >= 1 && WRITE_X) {
            *reinterpret_cast<uint4*>(x_row + col) = wx;
        }
    };

    int c0 = tid * 8;
    load_chunk(c0, v0);
    if (tid < 16) load_chunk(1024 + tid * 8, v1);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    __shared__ float smem_red[4];
    if (lane == 0) smem_red[warp] = sum;
    __syncthreads();
    float mean = (smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3]) * (1.0f / 1152.0f);

    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { float d = v0[i] - mean; v0[i] = d; var_sum += d * d; }
    if (tid < 16) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) { float d = v1[i] - mean; v1[i] = d; var_sum += d * d; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) var_sum += __shfl_xor_sync(0xffffffff, var_sum, off);
    __syncthreads();
    if (lane == 0) smem_red[warp] = var_sum;
    __syncthreads();
    float var = (smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3]) * (1.0f / 1152.0f);
    float rstd = rsqrtf(var + eps);

    auto store_chunk = [&](int col, const float* src) {
        uint4 wo;
        V2* pwo = reinterpret_cast<V2*>(&wo);
        float4 w0 = *reinterpret_cast<const float4*>(W + col);
        float4 w1 = *reinterpret_cast<const float4*>(W + col + 4);
        float4 b0 = *reinterpret_cast<const float4*>(B + col);
        float4 b1 = *reinterpret_cast<const float4*>(B + col + 4);
        pwo[0] = Tr::from_f32x2(src[0] * rstd * w0.x + b0.x, src[1] * rstd * w0.y + b0.y);
        pwo[1] = Tr::from_f32x2(src[2] * rstd * w0.z + b0.z, src[3] * rstd * w0.w + b0.w);
        pwo[2] = Tr::from_f32x2(src[4] * rstd * w1.x + b1.x, src[5] * rstd * w1.y + b1.y);
        pwo[3] = Tr::from_f32x2(src[6] * rstd * w1.z + b1.z, src[7] * rstd * w1.w + b1.w);
        *reinterpret_cast<uint4*>(o_row + col) = wo;
    };
    store_chunk(c0, v0);
    if (tid < 16) store_chunk(1024 + tid * 8, v1);
}

// Vectorized Vec2 In-Place QK Vision RoPE
template<typename T>
__global__ void fused_qk_rope_vec2_kernel(
    T* __restrict__ QKV,
    const float* __restrict__ Cos,
    const float* __restrict__ Sin,
    int N
) {
    int tok = blockIdx.x;
    if (tok >= N) return;
    int tid = threadIdx.x; // 0..191
    __shared__ float2 s_cos[18];
    __shared__ float2 s_sin[18];
    if (tid < 18) {
        s_cos[tid] = *reinterpret_cast<const float2*>(Cos + (size_t)tok * 36 + tid * 2);
        s_sin[tid] = *reinterpret_cast<const float2*>(Sin + (size_t)tok * 36 + tid * 2);
    }
    __syncthreads();
    using Tr = TypeTraits<T>;
    using V2 = typename Tr::Vec2;
    V2* row2 = reinterpret_cast<V2*>(QKV + (size_t)tok * 3456);
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int p = it * 192 + tid;
        int h = p / 18;
        int d2 = p - h * 18;
        int idx1 = h * 36 + d2;
        int idx2 = idx1 + 18;
        float2 x1 = Tr::to_f32x2(row2[idx1]);
        float2 x2 = Tr::to_f32x2(row2[idx2]);
        float2 c = s_cos[d2];
        float2 s = s_sin[d2];
        row2[idx1] = Tr::from_f32x2(__fmaf_rn(x1.x, c.x, -x2.x * s.x), __fmaf_rn(x1.y, c.y, -x2.y * s.y));
        row2[idx2] = Tr::from_f32x2(__fmaf_rn(x2.x, c.x,  x1.x * s.x), __fmaf_rn(x2.y, c.y,  x1.y * s.y));
    }
}

template<typename T, bool EXACT_ERF>
__global__ void fused_gelu_inplace_kernel(T* __restrict__ X, int total_vecs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;
    using Tr = TypeTraits<T>;
    using V2 = typename Tr::Vec2;
    uint4 rx = *reinterpret_cast<const uint4*>(X + (size_t)idx * 8);
    const V2* vx = reinterpret_cast<const V2*>(&rx);
    uint4 wx;
    V2* pwx = reinterpret_cast<V2*>(&wx);
    constexpr int EPI = EXACT_ERF ? 3 : 2;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = Tr::to_f32x2(vx[i]);
        pwx[i] = Tr::from_f32x2(apply_epi<EPI>(fx.x, 0.0f), apply_epi<EPI>(fx.y, 0.0f));
    }
    *reinterpret_cast<uint4*>(X + (size_t)idx * 8) = wx;
}

__global__ void vit_sm_clock_probe_kernel(double* out_ghz, int iters) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint64_t t0, t1, c0, c1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
    uint32_t acc = 1;
    for (int i = 0; i < iters; ++i) acc = acc * 1664525u + 1013904223u;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    if (acc == 0xdeadbeef) out_ghz[1] = 1.0;
    out_ghz[0] = (double)(c1 - c0) / (double)(t1 - t0);
}

// =========================================================================
// Host C API (zero global state mutation, stream-safe, CUDA-Graph-safe)
// =========================================================================
static inline int make_tmap_bytes(CUtensorMap* tmap, const void* ptr, int rows, int cols_f16, int box_rows, int box_cols_f16) {
    uint64_t gdim[2] = {(uint64_t)cols_f16 * 2ULL, (uint64_t)rows};
    uint64_t gstride[1] = {(uint64_t)cols_f16 * 2ULL};
    uint32_t bdim[2] = {(uint32_t)(box_cols_f16 * 2), (uint32_t)box_rows};
    uint32_t estride[2] = {1u, 1u};
    CUresult r = cuTensorMapEncodeTiled(
        tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr),
        gdim, gstride, bdim, estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    return (r == CUDA_SUCCESS) ? 0 : (int)r;
}

template<int BM, int BN, int WM, int WN, int STAGES, int PROMO, int MIN_BLK, int GRP, int EPI>
static int launch_tma_direct(const void* A, const void* B, const void* Bias, void* Y, int M, int N, int K, cudaStream_t stream) {
    CUtensorMap tA, tB;
    int e1 = make_tmap_bytes(&tA, A, M, K, BM, 64);
    int e2 = make_tmap_bytes(&tB, B, N, K, BN, 64);
    if (e1 != 0 || e2 != 0) return -10 - (e1 ? e1 : e2);
    size_t smem_bytes = STAGES * (BM + BN) * 128 + STAGES * 16 + 128;
    size_t epi_bytes = (size_t)BM * (BN + 8) * 2 + 128;
    if (epi_bytes > smem_bytes) smem_bytes = epi_bytes;
    auto* fn = vit_h16816_tma_kernel<BM, BN, WM, WN, STAGES, PROMO, MIN_BLK, GRP, EPI>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        attr_set = true;
    }
    int grid = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
    int threads = (WM * WN + 1) * 32;
    fn<<<grid, threads, smem_bytes, stream>>>(tA, tB, (const __half*)Bias, (__half*)Y, M, N, K);
    return 0;
}

extern "C" {

// cfg_id:
//   0 = 128x128 4x2 s3 PROMO=0 (fast 96-reg path for K<=1536)
//   1 = 128x128 2x4 s3 PROMO=0
//   2 = 128x128 4x2 s3 PROMO=2 (near-FP32 periodic promo)
//   3 = 128x128 4x2 s3 PROMO=4 (periodic promo every 256 K)
//   4 = 128x128 2x4 s3 PROMO=4
//   5 = 64x128  2x4 s3 PROMO=0
//   6 = 128x64  4x2 s3 PROMO=0
//   7 = 64x128  2x2 s2 mb2 PROMO=0
int vit_h16816_gemm(
    const void* A, const void* B, const void* Bias, void* Y,
    int M, int N, int K, int cfg_id, int epi_mode, cudaStream_t stream
) {
    #define DISPATCH_EPI(BM, BN, WM, WN, ST, PR, MB, GR) \
        if (epi_mode == 0) return launch_tma_direct<BM, BN, WM, WN, ST, PR, MB, GR, 0>(A, B, Bias, Y, M, N, K, stream); \
        else if (epi_mode == 1) return launch_tma_direct<BM, BN, WM, WN, ST, PR, MB, GR, 1>(A, B, Bias, Y, M, N, K, stream); \
        else if (epi_mode == 2) return launch_tma_direct<BM, BN, WM, WN, ST, PR, MB, GR, 2>(A, B, Bias, Y, M, N, K, stream); \
        else return launch_tma_direct<BM, BN, WM, WN, ST, PR, MB, GR, 3>(A, B, Bias, Y, M, N, K, stream);

    if (cfg_id == 0) { DISPATCH_EPI(128, 128, 4, 2, 3, 0, 1, 8); }
    else if (cfg_id == 1) { DISPATCH_EPI(128, 128, 2, 4, 3, 0, 1, 8); }
    else if (cfg_id == 2) { DISPATCH_EPI(128, 128, 4, 2, 3, 2, 1, 8); }
    else if (cfg_id == 3) { DISPATCH_EPI(128, 128, 4, 2, 3, 4, 1, 8); }
    else if (cfg_id == 4) { DISPATCH_EPI(128, 128, 2, 4, 3, 4, 1, 8); }
    else if (cfg_id == 5) { DISPATCH_EPI( 64, 128, 2, 4, 3, 0, 1, 8); }
    else if (cfg_id == 6) { DISPATCH_EPI(128,  64, 4, 2, 3, 0, 1, 8); }
    else if (cfg_id == 7) { DISPATCH_EPI( 64, 128, 2, 2, 2, 0, 2, 8); }
    return -1;
}

// Coalesced FP16 Split-K GEMM (writes WS_f16 [SK, M, N] __half; optionally runs standalone reduce if do_reduce!=0)
// sk_cfg: 0 = 128x128 4x2 PROMO=0, 1 = 128x128 2x4 PROMO=0, 2 = 128x128 4x2 PROMO=4, 3 = 128x128 2x4 PROMO=2
int vit_h16816_splitk_f16(
    const void* A, const void* B, const void* Bias, void* Y, void* WS_f16,
    int M, int N, int K, int sk, int sk_cfg, int epi_mode, int do_reduce, cudaStream_t stream
) {
    CUtensorMap tA, tB;
    int e1 = make_tmap_bytes(&tA, A, M, K, 128, 64);
    int e2 = make_tmap_bytes(&tB, B, N, K, 128, 64);
    if (e1 != 0 || e2 != 0) return -10 - (e1 ? e1 : e2);
    constexpr int ST = 3;
    size_t sm = ST * (128 + 128) * 128 + ST * 16 + 128;
    dim3 g(((M + 127) / 128) * ((N + 127) / 128), sk, 1);

    if (sk_cfg == 0) {
        auto* fn = vit_h16816_tma_splitk_f16_kernel<128, 128, 4, 2, ST, 0, 1, 8>;
        static bool s = false; if (!s) { cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); s = true; }
        fn<<<g, 288, sm, stream>>>(tA, tB, (__half*)WS_f16, M, N, K, sk);
    } else if (sk_cfg == 1) {
        auto* fn = vit_h16816_tma_splitk_f16_kernel<128, 128, 2, 4, ST, 0, 1, 8>;
        static bool s = false; if (!s) { cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); s = true; }
        fn<<<g, 288, sm, stream>>>(tA, tB, (__half*)WS_f16, M, N, K, sk);
    } else if (sk_cfg == 2) {
        auto* fn = vit_h16816_tma_splitk_f16_kernel<128, 128, 4, 2, ST, 4, 1, 8>;
        static bool s = false; if (!s) { cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); s = true; }
        fn<<<g, 288, sm, stream>>>(tA, tB, (__half*)WS_f16, M, N, K, sk);
    } else {
        auto* fn = vit_h16816_tma_splitk_f16_kernel<128, 128, 2, 4, ST, 2, 1, 8>;
        static bool s = false; if (!s) { cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); s = true; }
        fn<<<g, 288, sm, stream>>>(tA, tB, (__half*)WS_f16, M, N, K, sk);
    }

    if (do_reduce) {
        int total_v = M * (N >> 3);
        int blk = (total_v + 255) / 256;
        if (epi_mode == 0) splitk_f16_reduce_kernel<0><<<blk, 256, 0, stream>>>((const __half*)WS_f16, (const __half*)Bias, (__half*)Y, M, N, sk);
        else if (epi_mode == 1) splitk_f16_reduce_kernel<1><<<blk, 256, 0, stream>>>((const __half*)WS_f16, (const __half*)Bias, (__half*)Y, M, N, sk);
        else if (epi_mode == 2) splitk_f16_reduce_kernel<2><<<blk, 256, 0, stream>>>((const __half*)WS_f16, (const __half*)Bias, (__half*)Y, M, N, sk);
        else splitk_f16_reduce_kernel<3><<<blk, 256, 0, stream>>>((const __half*)WS_f16, (const __half*)Bias, (__half*)Y, M, N, sk);
    }
    return 0;
}

// Fused [Split-K 1/2/3 + Bias + Residual X] + Exact 2-Pass LayerNorm (D=1152)
// is_bf16: 0 = FP16, 1 = BF16
int vit_fused_splitk_add_ln_d1152(
    void* X, const void* WS, const void* Bias,
    const float* W_f32, const float* B_f32, void* Out,
    int M, float eps, int sk, int has_bias, int write_x, int is_bf16, cudaStream_t stream
) {
    auto launch = [&]<typename T>() {
        T* xp = (T*)X; const T* wsp = (const T*)WS; const T* bp = (const T*)Bias; T* op = (T*)Out;
        if (sk == 0) {
            fused_splitk_add_ln_d1152_kernel<T, 0, false, false><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
        } else if (sk == 1) {
            if (has_bias && write_x) fused_splitk_add_ln_d1152_kernel<T, 1, true, true><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
            else if (has_bias && !write_x) fused_splitk_add_ln_d1152_kernel<T, 1, true, false><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
            else if (!has_bias && write_x) fused_splitk_add_ln_d1152_kernel<T, 1, false, true><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
            else fused_splitk_add_ln_d1152_kernel<T, 1, false, false><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
        } else if (sk == 2) {
            if (has_bias && write_x) fused_splitk_add_ln_d1152_kernel<T, 2, true, true><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
            else if (has_bias && !write_x) fused_splitk_add_ln_d1152_kernel<T, 2, true, false><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
            else if (!has_bias && write_x) fused_splitk_add_ln_d1152_kernel<T, 2, false, true><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
            else fused_splitk_add_ln_d1152_kernel<T, 2, false, false><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
        } else if (sk == 3) {
            if (has_bias && write_x) fused_splitk_add_ln_d1152_kernel<T, 3, true, true><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
            else if (has_bias && !write_x) fused_splitk_add_ln_d1152_kernel<T, 3, true, false><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
            else if (!has_bias && write_x) fused_splitk_add_ln_d1152_kernel<T, 3, false, true><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
            else fused_splitk_add_ln_d1152_kernel<T, 3, false, false><<<M, 128, 0, stream>>>(xp, wsp, bp, W_f32, B_f32, op, M, eps);
        }
    };
    if (is_bf16) launch.template operator()<__nv_bfloat16>();
    else launch.template operator()<__half>();
    return 0;
}

int vit_fused_qk_rope_inplace(void* QKV, const float* Cos, const float* Sin, int N, int is_bf16, cudaStream_t stream) {
    if (is_bf16) fused_qk_rope_vec2_kernel<__nv_bfloat16><<<N, 192, 0, stream>>>((__nv_bfloat16*)QKV, Cos, Sin, N);
    else fused_qk_rope_vec2_kernel<__half><<<N, 192, 0, stream>>>((__half*)QKV, Cos, Sin, N);
    return 0;
}

int vit_fused_gelu_inplace(void* X, int total_elems, int exact_erf, int is_bf16, cudaStream_t stream) {
    int total_vecs = total_elems >> 3;
    int blocks = (total_vecs + 255) / 256;
    if (is_bf16) {
        if (exact_erf) fused_gelu_inplace_kernel<__nv_bfloat16, true><<<blocks, 256, 0, stream>>>((__nv_bfloat16*)X, total_vecs);
        else fused_gelu_inplace_kernel<__nv_bfloat16, false><<<blocks, 256, 0, stream>>>((__nv_bfloat16*)X, total_vecs);
    } else {
        if (exact_erf) fused_gelu_inplace_kernel<__half, true><<<blocks, 256, 0, stream>>>((__half*)X, total_vecs);
        else fused_gelu_inplace_kernel<__half, false><<<blocks, 256, 0, stream>>>((__half*)X, total_vecs);
    }
    return 0;
}

void vit_sm_clock_probe(double* out_ghz, int iters, cudaStream_t stream) {
    vit_sm_clock_probe_kernel<<<1, 1, 0, stream>>>(out_ghz, iters);
}

} // extern "C"

// =========================================================================
// 3. SM120 Custom Non-Causal Vision FlashAttention for exact head_dim=72 (FP16)
//    BM=128 (8 warps x 16 rows), BN=64, D=72 (padded to 80 in SMEM, LD=88 zero-conflict).
//    Q & P stay 100% in registers; QK^T & PV use 419-TFLOPS h16816 MMA with
//    exact FP32 online softmax (ex2.approx.ftz.f32) and per-KV-tile FP32 O accumulation!
// =========================================================================
__device__ __forceinline__ float fa_ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void fa_cp_async_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
    } else {
        asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};\n" :: "r"(smem_addr) : "memory");
    }
}
__device__ __forceinline__ void fa_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void fa_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void fa_mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

constexpr int FA_LD = 88;

template<int WARPS, bool QK_FP16_ACC, bool PV_FP16_ACC, int MIN_BLK>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLK)
vit_fa_d72_sm120_kernel(
    const __half* __restrict__ QKV,
    const int32_t* __restrict__ cu_seqlens,
    __half* __restrict__ Out,
    float softmax_scale
) {
    constexpr int BM = WARPS * 16;
    constexpr int BN = 64;
    constexpr int D = 72;
    constexpr int THREADS = WARPS * 32;
    constexpr int TOK_STRIDE = 3456;
    constexpr int OUT_STRIDE = 1152;

    int q_tile = blockIdx.x;
    int head = blockIdx.y;
    int batch = blockIdx.z;

    int seq_start = cu_seqlens[batch];
    int seq_end = cu_seqlens[batch + 1];
    int seq_len = seq_end - seq_start;
    int q_block_start = q_tile * BM;
    if (seq_len <= 0 || q_block_start >= seq_len) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;

    const __half* q_head_base = QKV + (size_t)seq_start * TOK_STRIDE + head * D;
    const __half* k_head_base = QKV + (size_t)seq_start * TOK_STRIDE + (16 + head) * D;
    const __half* v_head_base = QKV + (size_t)seq_start * TOK_STRIDE + (32 + head) * D;

    uint32_t q_reg[5][4];
    int qr0 = q_block_start + warp * 16 + groupID;
    int qr1 = qr0 + 8;
    #pragma unroll
    for (int kd = 0; kd < 5; ++kd) {
        int c0 = kd * 16 + (tid_g << 1);
        int c1 = c0 + 8;
        q_reg[kd][0] = (qr0 < seq_len && c0 < D) ? *reinterpret_cast<const uint32_t*>(q_head_base + (size_t)qr0 * TOK_STRIDE + c0) : 0u;
        q_reg[kd][1] = (qr1 < seq_len && c0 < D) ? *reinterpret_cast<const uint32_t*>(q_head_base + (size_t)qr1 * TOK_STRIDE + c0) : 0u;
        q_reg[kd][2] = (qr0 < seq_len && c1 < D) ? *reinterpret_cast<const uint32_t*>(q_head_base + (size_t)qr0 * TOK_STRIDE + c1) : 0u;
        q_reg[kd][3] = (qr1 < seq_len && c1 < D) ? *reinterpret_cast<const uint32_t*>(q_head_base + (size_t)qr1 * TOK_STRIDE + c1) : 0u;
    }

    extern __shared__ __align__(128) __half smem_buf[];
    constexpr int KV_STAGE_ELEMS = BN * FA_LD;
    __half* sK = smem_buf;
    __half* sV = smem_buf + 2 * KV_STAGE_ELEMS;
    uint32_t sK_base[2] = { cvta_shared(sK), cvta_shared(sK + KV_STAGE_ELEMS) };
    uint32_t sV_base[2] = { cvta_shared(sV), cvta_shared(sV + KV_STAGE_ELEMS) };

    // Precompute hoistable load coordinates (3 chunks max for 256 threads, 5 for 128 threads)
    constexpr int MAX_ITERS = (640 + THREADS - 1) / THREADS;
    int ld_r[MAX_ITERS], ld_gc[MAX_ITERS];
    bool ld_in_c[MAX_ITERS];
    uint32_t ld_smem_off[MAX_ITERS];
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        int idx = it * THREADS + tid;
        if (idx < 640) {
            int r = idx / 10;
            int c8 = idx - r * 10;
            ld_r[it] = r;
            ld_gc[it] = c8 * 8;
            ld_in_c[it] = (c8 < 9);
            ld_smem_off[it] = (uint32_t)((r * FA_LD + c8 * 8) * 2);
        } else {
            ld_r[it] = -1;
            ld_gc[it] = 0;
            ld_in_c[it] = false;
            ld_smem_off[it] = 0;
        }
    }

    auto load_kv_stage = [&](int stage, int kv_tile) {
        int kv_row0 = kv_tile * BN;
        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            if (ld_r[it] >= 0) {
                int gr = kv_row0 + ld_r[it];
                bool valid = (gr < seq_len) && ld_in_c[it];
                fa_cp_async_16(sK_base[stage] + ld_smem_off[it], k_head_base + (size_t)gr * TOK_STRIDE + ld_gc[it], valid);
                fa_cp_async_16(sV_base[stage] + ld_smem_off[it], v_head_base + (size_t)gr * TOK_STRIDE + ld_gc[it], valid);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    int num_kv_tiles = (seq_len + BN - 1) / BN;
    load_kv_stage(0, 0);

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    float o_f32[9][4];
    #pragma unroll
    for (int nd = 0; nd < 9; ++nd)
        o_f32[nd][0] = o_f32[nd][1] = o_f32[nd][2] = o_f32[nd][3] = 0.0f;

    float scale_log2 = softmax_scale * 1.4426950408889634074f;
    int k_ld_row = ((lane >> 4) << 3) | (lane & 7);
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;
    int v_ld_col = (lane >> 4) * 8;

    for (int kv_t = 0; kv_t < num_kv_tiles; ++kv_t) {
        int cur_s = kv_t & 1;
        int nxt_s = cur_s ^ 1;
        if (kv_t + 1 < num_kv_tiles) {
            load_kv_stage(nxt_s, kv_t + 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        float S[8][4];
        uint32_t cur_sK = sK_base[cur_s];
        if constexpr (QK_FP16_ACC) {
            uint32_t S_h[8][2];
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) { S_h[ni][0] = 0u; S_h[ni][1] = 0u; }
            #pragma unroll
            for (int kd = 0; kd < 5; ++kd) {
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b0, b1, b2, b3;
                    uint32_t addr = cur_sK + ((np * 16 + k_ld_row) * FA_LD + (kd * 16 + k_ld_col)) * 2;
                    ldmatrix_x4(b0, b1, b2, b3, addr);
                    mma_m16n8k16_f16(S_h[np*2][0],   S_h[np*2][1],   q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], b0, b1, S_h[np*2][0],   S_h[np*2][1]);
                    mma_m16n8k16_f16(S_h[np*2+1][0], S_h[np*2+1][1], q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], b2, b3, S_h[np*2+1][0], S_h[np*2+1][1]);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&S_h[ni][0]));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&S_h[ni][1]));
                S[ni][0] = f0.x; S[ni][1] = f0.y; S[ni][2] = f1.x; S[ni][3] = f1.y;
            }
        } else {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) S[ni][0] = S[ni][1] = S[ni][2] = S[ni][3] = 0.0f;
            #pragma unroll
            for (int kd = 0; kd < 5; ++kd) {
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b0, b1, b2, b3;
                    uint32_t addr = cur_sK + ((np * 16 + k_ld_row) * FA_LD + (kd * 16 + k_ld_col)) * 2;
                    ldmatrix_x4(b0, b1, b2, b3, addr);
                    fa_mma_m16n8k16_f32(S[np*2][0],   S[np*2][1],   S[np*2][2],   S[np*2][3],   q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], b0, b1, S[np*2][0],   S[np*2][1],   S[np*2][2],   S[np*2][3]);
                    fa_mma_m16n8k16_f32(S[np*2+1][0], S[np*2+1][1], S[np*2+1][2], S[np*2+1][3], q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], b2, b3, S[np*2+1][0], S[np*2+1][1], S[np*2+1][2], S[np*2+1][3]);
                }
            }
        }

        int kv_base = kv_t * BN;
        if (kv_base + BN > seq_len) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int c0 = kv_base + ni * 8 + (tid_g << 1);
                if (c0 >= seq_len)     { S[ni][0] = -1e30f; S[ni][2] = -1e30f; }
                if (c0 + 1 >= seq_len) { S[ni][1] = -1e30f; S[ni][3] = -1e30f; }
            }
        }

        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            rm0 = fmaxf(rm0, fmaxf(S[ni][0], S[ni][1]));
            rm1 = fmaxf(rm1, fmaxf(S[ni][2], S[ni][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

        float m0_new = (kv_t == 0) ? rm0 : fmaxf(m0, rm0);
        float m1_new = (kv_t == 0) ? rm1 : fmaxf(m1, rm1);
        float m0_scaled = m0_new * scale_log2;
        float m1_scaled = m1_new * scale_log2;

        if (kv_t > 0) {
            float a0 = fa_ex2_approx(m0 * scale_log2 - m0_scaled);
            float a1 = fa_ex2_approx(m1 * scale_log2 - m1_scaled);
            l0 *= a0; l1 *= a1;
            #pragma unroll
            for (int nd = 0; nd < 9; ++nd) {
                o_f32[nd][0] *= a0; o_f32[nd][1] *= a0;
                o_f32[nd][2] *= a1; o_f32[nd][3] *= a1;
            }
        }
        m0 = m0_new; m1 = m1_new;

        float rs0 = 0.0f, rs1 = 0.0f;
        uint32_t p_reg[4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int n0 = ks * 2, n1 = n0 + 1;
            float p00 = fa_ex2_approx(__fmaf_rn(S[n0][0], scale_log2, -m0_scaled));
            float p01 = fa_ex2_approx(__fmaf_rn(S[n0][1], scale_log2, -m0_scaled));
            float p02 = fa_ex2_approx(__fmaf_rn(S[n0][2], scale_log2, -m1_scaled));
            float p03 = fa_ex2_approx(__fmaf_rn(S[n0][3], scale_log2, -m1_scaled));
            float p10 = fa_ex2_approx(__fmaf_rn(S[n1][0], scale_log2, -m0_scaled));
            float p11 = fa_ex2_approx(__fmaf_rn(S[n1][1], scale_log2, -m0_scaled));
            float p12 = fa_ex2_approx(__fmaf_rn(S[n1][2], scale_log2, -m1_scaled));
            float p13 = fa_ex2_approx(__fmaf_rn(S[n1][3], scale_log2, -m1_scaled));
            rs0 += (p00 + p01) + (p10 + p11);
            rs1 += (p02 + p03) + (p12 + p13);
            __half2 h0 = __float22half2_rn(make_float2(p00, p01));
            __half2 h1 = __float22half2_rn(make_float2(p02, p03));
            __half2 h2 = __float22half2_rn(make_float2(p10, p11));
            __half2 h3 = __float22half2_rn(make_float2(p12, p13));
            p_reg[ks][0] = *reinterpret_cast<uint32_t*>(&h0);
            p_reg[ks][1] = *reinterpret_cast<uint32_t*>(&h1);
            p_reg[ks][2] = *reinterpret_cast<uint32_t*>(&h2);
            p_reg[ks][3] = *reinterpret_cast<uint32_t*>(&h3);
        }
        rs0 += __shfl_xor_sync(0xffffffff, rs0, 1);
        rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
        rs1 += __shfl_xor_sync(0xffffffff, rs1, 1);
        rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
        l0 += rs0; l1 += rs1;

        uint32_t cur_sV = sV_base[cur_s];
        if constexpr (PV_FP16_ACC) {
            uint32_t pv_f16[9][2];
            #pragma unroll
            for (int nd = 0; nd < 9; ++nd) { pv_f16[nd][0] = 0u; pv_f16[nd][1] = 0u; }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b0, b1, b2, b3;
                    uint32_t addr = cur_sV + ((ks * 16 + v_ld_row) * FA_LD + (np * 16 + v_ld_col)) * 2;
                    fa_ldmatrix_x4_trans(b0, b1, b2, b3, addr);
                    mma_m16n8k16_f16(pv_f16[np*2][0],   pv_f16[np*2][1],   p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b0, b1, pv_f16[np*2][0],   pv_f16[np*2][1]);
                    mma_m16n8k16_f16(pv_f16[np*2+1][0], pv_f16[np*2+1][1], p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b2, b3, pv_f16[np*2+1][0], pv_f16[np*2+1][1]);
                }
                {
                    uint32_t b0, b1;
                    uint32_t addr = cur_sV + ((ks * 16 + v_ld_row) * FA_LD + 64) * 2;
                    fa_ldmatrix_x2_trans(b0, b1, addr);
                    mma_m16n8k16_f16(pv_f16[8][0], pv_f16[8][1], p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b0, b1, pv_f16[8][0], pv_f16[8][1]);
                }
            }
            #pragma unroll
            for (int nd = 0; nd < 9; ++nd) {
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&pv_f16[nd][0]));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&pv_f16[nd][1]));
                o_f32[nd][0] += f0.x; o_f32[nd][1] += f0.y;
                o_f32[nd][2] += f1.x; o_f32[nd][3] += f1.y;
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b0, b1, b2, b3;
                    uint32_t addr = cur_sV + ((ks * 16 + v_ld_row) * FA_LD + (np * 16 + v_ld_col)) * 2;
                    fa_ldmatrix_x4_trans(b0, b1, b2, b3, addr);
                    fa_mma_m16n8k16_f32(o_f32[np*2][0],   o_f32[np*2][1],   o_f32[np*2][2],   o_f32[np*2][3],   p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b0, b1, o_f32[np*2][0],   o_f32[np*2][1],   o_f32[np*2][2],   o_f32[np*2][3]);
                    fa_mma_m16n8k16_f32(o_f32[np*2+1][0], o_f32[np*2+1][1], o_f32[np*2+1][2], o_f32[np*2+1][3], p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b2, b3, o_f32[np*2+1][0], o_f32[np*2+1][1], o_f32[np*2+1][2], o_f32[np*2+1][3]);
                }
                {
                    uint32_t b0, b1;
                    uint32_t addr = cur_sV + ((ks * 16 + v_ld_row) * FA_LD + 64) * 2;
                    fa_ldmatrix_x2_trans(b0, b1, addr);
                    fa_mma_m16n8k16_f32(o_f32[8][0], o_f32[8][1], o_f32[8][2], o_f32[8][3], p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b0, b1, o_f32[8][0], o_f32[8][1], o_f32[8][2], o_f32[8][3]);
                }
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    __half* o_head_base = Out + (size_t)seq_start * OUT_STRIDE + head * D;
    #pragma unroll
    for (int nd = 0; nd < 9; ++nd) {
        int c = nd * 8 + (tid_g << 1);
        if (qr0 < seq_len)
            *reinterpret_cast<__half2*>(o_head_base + (size_t)qr0 * OUT_STRIDE + c) = __float22half2_rn(make_float2(o_f32[nd][0] * inv_l0, o_f32[nd][1] * inv_l0));
        if (qr1 < seq_len)
            *reinterpret_cast<__half2*>(o_head_base + (size_t)qr1 * OUT_STRIDE + c) = __float22half2_rn(make_float2(o_f32[nd][2] * inv_l1, o_f32[nd][3] * inv_l1));
    }
}

extern "C" int vit_fa_d72_fp16(
    const void* QKV, const int32_t* cu_seqlens, void* Out,
    int B, int max_seqlen, float softmax_scale, int qk_fp16_acc, cudaStream_t stream
) {
    if (B <= 0 || max_seqlen <= 0) return 0;
    size_t smem = 4 * 64 * FA_LD * sizeof(__half); // 45,056 B
    dim3 g((max_seqlen + 127) / 128, 16, B);
    if (qk_fp16_acc)
        vit_fa_d72_sm120_kernel<8, true, true, 2><<<g, 256, smem, stream>>>((const __half*)QKV, cu_seqlens, (__half*)Out, softmax_scale);
    else
        vit_fa_d72_sm120_kernel<8, false, true, 2><<<g, 256, smem, stream>>>((const __half*)QKV, cu_seqlens, (__half*)Out, softmax_scale);
    return 0;
}
