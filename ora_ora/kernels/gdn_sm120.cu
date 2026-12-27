// Copyright 2026 Shuo Rong
// SPDX-License-Identifier: Apache-2.0
// Strict-Lossless SM120 Blackwell CUDA Kernels for 24-Layer Gated DeltaNet (Ora 9B)
//  - v1: fused_gdn_decode_sm120_kernel (M=1..8 single-kernel: qkvz/ba unpack + conv1d_update
//        + SiLU + Q/K L2-norm + beta/g decay + Cycle-0 shadow-prefetch recurrent GDN state
//        update + zero-fence-stall L2-hot RMSNormGated + optional gdn_fold ring outputs)
//  - v2: fused_gdn_prefill_prep_sm120_kernel (6-in-1 pre-GDN prefill: conv1d_fwd + SiLU
//        + race-free conv_state update + QKV split + Q/K warp-shuffle L2-norm + gating + 64-tok cumsum)
//  - v4: fast_rmsnorm_gated_sm120_kernel (1-warp-per-head coalesced z-gated RMSNorm)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>

static constexpr int H_K = 16;
static constexpr int H_V = 32;
static constexpr int D_K = 128;
static constexpr int D_V = 128;
static constexpr int Q_DIM = H_K * D_K;               // 2048
static constexpr int K_DIM = H_K * D_K;               // 2048
static constexpr int V_DIM = H_V * D_V;               // 4096
static constexpr int QKV_DIM = Q_DIM + K_DIM + V_DIM; // 8192
static constexpr int QKVZ_DIM = QKV_DIM + V_DIM;      // 12288
static constexpr int BA_DIM = H_V * 2;                // 64
static constexpr int GQA_RATIO = H_V / H_K;           // 2
static constexpr int CHUNK_SIZE = 64;
static constexpr int MAX_T = 8;

__device__ __forceinline__ float4 ld_stream_f4(const float4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return *reinterpret_cast<float4*>(&v);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float bf16_round_f(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ float fast_silu_f(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float ieee_silu_f(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// v1: Single-Kernel SM120 Fused GDN Decode & Speculative Verify (M=1..8)
// ============================================================================
template <int NV, bool USE_PDL, int T_CONST>
__global__ void fused_gdn_decode_sm120_kernel(
    const __nv_bfloat16* __restrict__ qkvz,        // [B*T, 12288]
    const __nv_bfloat16* __restrict__ ba,          // [B*T, 64]
    __nv_bfloat16* __restrict__ conv_state,        // [S, 8192, 3]
    const __nv_bfloat16* __restrict__ conv_w,      // [8192, 4]
    const __nv_bfloat16* __restrict__ conv_bias,   // [8192] or nullptr
    const float* __restrict__ A_log,               // [32]
    const float* __restrict__ dt_bias,             // [32]
    float* __restrict__ ssm_state,                 // [S, 32, 128, 128]
    const float* __restrict__ norm_w,              // [128]
    __nv_bfloat16* __restrict__ out,               // [B*T, 4096]
    const int32_t* __restrict__ cache_indices,     // [B]
    __nv_bfloat16* __restrict__ scratch_o,         // [B, MAX_T, 32, 128]
    float* __restrict__ scratch_sq,                // [B, 32, MAX_T]
    int32_t* __restrict__ scratch_done_hv,         // [B, 32]
    int32_t* __restrict__ scratch_done_hk,         // [B, 16]
    int num_slots,
    int T_dyn,
    float scale,
    float eps,
    bool disable_state_update,
    __nv_bfloat16* __restrict__ ring_k,            // optional [B, 16, T, 128]
    __nv_bfloat16* __restrict__ ring_v,            // optional [B, 32, T, 128]
    float* __restrict__ ring_g,                    // optional [B, 32, T]
    float* __restrict__ ring_beta                  // optional [B, 32, T]
) {
    static constexpr int NW = 8;
    static constexpr int BV = D_V / NV;
    static constexpr int R = BV / NW;
    static_assert(D_V % NV == 0 && BV % NW == 0, "Bad NV");

    const int cta_v = blockIdx.x;
    const int hv = blockIdx.y;
    const int b = blockIdx.z;
    const int hk = hv >> 1;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;    // 0..7
    const int lane = tid & 31;   // 0..31

    const int slot = cache_indices[b];
    if (slot < 0 || slot >= num_slots) return;

    if constexpr (USE_PDL) asm volatile("griddepcontrol.wait;");

    const int T = (T_CONST > 0) ? T_CONST : T_dyn;
    static constexpr int T_ARR = (T_CONST > 0) ? T_CONST : MAX_T;

    // Cycle 0: Issue all R ssm_state float4 GDDR7 streaming loads BEFORE Conv1D!
    float* h_head = ssm_state + ((static_cast<int64_t>(slot) * H_V + hv) * D_V + cta_v * BV) * D_K;
    float4 h_reg[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = r * NW + wid;
        h_reg[r] = ld_stream_f4(reinterpret_cast<const float4*>(h_head + row * D_K) + lane);
    }

    __shared__ float smem_q[T_ARR][D_K];
    __shared__ float smem_k[T_ARR][D_K];
    __shared__ float smem_v[T_ARR][BV];
    __shared__ float smem_decay[T_ARR];
    __shared__ float smem_beta[T_ARR];
    __shared__ float smem_o[T_ARR][BV];
    __shared__ float smem_qk_sq[T_ARR][8];

    const int64_t conv_slot_off = static_cast<int64_t>(slot) * QKV_DIM * 3;
    const int64_t q_ch_base = static_cast<int64_t>(hk) * D_K;
    const int64_t k_ch_base = static_cast<int64_t>(Q_DIM) + static_cast<int64_t>(hk) * D_K;
    const int64_t v_ch_base = static_cast<int64_t>(Q_DIM + K_DIM) + static_cast<int64_t>(hv) * D_V + cta_v * BV;

    // Stage 1: All 256 threads compute Q(0..127) and K(0..127) conv1d+SiLU+L2norm in parallel!
    const bool is_q = (tid < 128);
    const int qk_local = tid & 127;
    const int64_t qk_ch = (is_q ? q_ch_base : k_ch_base) + qk_local;

    const __nv_bfloat16* qk_cs = conv_state + conv_slot_off + qk_ch * 3;
    float qks0 = __bfloat162float(qk_cs[0]);
    float qks1 = __bfloat162float(qk_cs[1]);
    float qks2 = __bfloat162float(qk_cs[2]);
    const uint2 qkwu = *reinterpret_cast<const uint2*>(conv_w + qk_ch * 4);
    const __nv_bfloat162* qkwb = reinterpret_cast<const __nv_bfloat162*>(&qkwu);
    float2 qkf01 = __bfloat1622float2(qkwb[0]), qkf23 = __bfloat1622float2(qkwb[1]);
    const float qkw0 = qkf01.x, qkw1 = qkf01.y, qkw2 = qkf23.x, qkw3 = qkf23.y;
    const float qkbi = (conv_bias != nullptr) ? __bfloat162float(conv_bias[qk_ch]) : 0.0f;

    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f, vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f, vbi = 0.0f;
    if (tid < BV) {
        const int64_t vc = v_ch_base + tid;
        const __nv_bfloat16* vcs = conv_state + conv_slot_off + vc * 3;
        vs0 = __bfloat162float(vcs[0]); vs1 = __bfloat162float(vcs[1]); vs2 = __bfloat162float(vcs[2]);
        const uint2 vwu = *reinterpret_cast<const uint2*>(conv_w + vc * 4);
        const __nv_bfloat162* vwb = reinterpret_cast<const __nv_bfloat162*>(&vwu);
        float2 vf01 = __bfloat1622float2(vwb[0]), vf23 = __bfloat1622float2(vwb[1]);
        vw0 = vf01.x; vw1 = vf01.y; vw2 = vf23.x; vw3 = vf23.y;
        vbi = (conv_bias != nullptr) ? __bfloat162float(conv_bias[vc]) : 0.0f;
    }

    if (tid >= 128 && tid < 128 + T) {
        const int t = tid - 128;
        const int tok = b * T + t;
        const float b_val = __bfloat162float(ba[static_cast<int64_t>(tok) * BA_DIM + hv]);
        const float a_val = __bfloat162float(ba[static_cast<int64_t>(tok) * BA_DIM + H_V + hv]);
        const float x = a_val + dt_bias[hv];
        const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
        const float g_val = -expf(A_log[hv]) * sp;
        const float beta_val = bf16_round_f(1.0f / (1.0f + expf(-b_val)));
        smem_decay[t] = expf(g_val);
        smem_beta[t] = beta_val;
        if (cta_v == 0) {
            if (ring_g != nullptr) ring_g[(static_cast<int64_t>(b) * H_V + hv) * T + t] = g_val;
            if (ring_beta != nullptr) ring_beta[(static_cast<int64_t>(b) * H_V + hv) * T + t] = beta_val;
        }
    }

    float qk_act[T_ARR];
    #pragma unroll
    for (int t = 0; t < T_ARR; ++t) {
        if (t >= T) break;
        const int64_t tok = static_cast<int64_t>(b * T + t);
        const float qkx = __bfloat162float(qkvz[tok * QKVZ_DIM + qk_ch]);
        float acc = qkbi + bf16_round_f(qks0*qkw0) + bf16_round_f(qks1*qkw1)
                         + bf16_round_f(qks2*qkw2) + bf16_round_f(qkx*qkw3);
        float act = bf16_round_f(fast_silu_f(acc));
        qk_act[t] = act;
        qks0 = qks1; qks1 = qks2; qks2 = qkx;

        float wsq = warp_reduce_sum(act * act);
        if (lane == 0) smem_qk_sq[t][wid] = wsq;

        if (!is_q && cta_v == 0 && (hv & 1) == 0 && ring_k != nullptr) {
            ring_k[((static_cast<int64_t>(b) * H_K + hk) * T + t) * D_K + qk_local] = __float2bfloat16(act);
        }

        if (tid < BV) {
            const float vx = __bfloat162float(qkvz[tok * QKVZ_DIM + v_ch_base + tid]);
            float vacc = vbi + bf16_round_f(vs0*vw0) + bf16_round_f(vs1*vw1)
                             + bf16_round_f(vs2*vw2) + bf16_round_f(vx*vw3);
            float vact = bf16_round_f(fast_silu_f(vacc));
            smem_v[t][tid] = vact;
            vs0 = vs1; vs1 = vs2; vs2 = vx;
            if (ring_v != nullptr) {
                ring_v[((static_cast<int64_t>(b) * H_V + hv) * T + t) * D_V + cta_v * BV + tid] = __float2bfloat16(vact);
            }
        }
    }

    __syncthreads();

    #pragma unroll
    for (int t = 0; t < T_ARR; ++t) {
        if (t >= T) break;
        if (is_q) {
            float total_sq = smem_qk_sq[t][0] + smem_qk_sq[t][1] + smem_qk_sq[t][2] + smem_qk_sq[t][3];
            smem_q[t][qk_local] = qk_act[t] * rsqrtf(total_sq + 1e-6f) * scale;
        } else {
            float total_sq = smem_qk_sq[t][4] + smem_qk_sq[t][5] + smem_qk_sq[t][6] + smem_qk_sq[t][7];
            smem_k[t][qk_local] = qk_act[t] * rsqrtf(total_sq + 1e-6f);
        }
    }
    __syncthreads();

    // Stage 2: Recurrent GDN update on h_reg[0..R-1]
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = r * NW + wid;
        float4 h = h_reg[r];
        #pragma unroll
        for (int t = 0; t < T_ARR; ++t) {
            if (t >= T) break;
            const float4 k4 = reinterpret_cast<const float4*>(smem_k[t])[lane];
            const float4 q4 = reinterpret_cast<const float4*>(smem_q[t])[lane];
            const float dec = smem_decay[t];
            const float bet = smem_beta[t];
            h.x *= dec; h.y *= dec; h.z *= dec; h.w *= dec;
            float kv = warp_reduce_sum(h.x * k4.x + h.y * k4.y + h.z * k4.z + h.w * k4.w);
            float delta = (smem_v[t][row] - kv) * bet;
            h.x = fmaf(delta, k4.x, h.x);
            h.y = fmaf(delta, k4.y, h.y);
            h.z = fmaf(delta, k4.z, h.z);
            h.w = fmaf(delta, k4.w, h.w);
            float ov = warp_reduce_sum(h.x * q4.x + h.y * q4.y + h.z * q4.z + h.w * q4.w);
            if (lane == 0) {
                float ov_r = bf16_round_f(ov);
                smem_o[t][row] = ov_r;
                scratch_o[((static_cast<int64_t>(b) * MAX_T + t) * H_V + hv) * D_V + cta_v * BV + row] = __float2bfloat16(ov_r);
            }
        }
        h_reg[r] = h;
    }

    __syncthreads();

    if (wid == 0 && lane < T) {
        float psq = 0.0f;
        #pragma unroll
        for (int i = 0; i < BV; ++i) psq = fmaf(smem_o[lane][i], smem_o[lane][i], psq);
        scratch_sq[((b * H_V + hv) * MAX_T + lane) * 8 + cta_v] = psq;
    }
    __syncthreads();

    __shared__ int is_last_hk;
    __shared__ int is_last_hv;
    if (tid == 0) {
        __threadfence();
        int prev_hk = atomicAdd(&scratch_done_hk[b * H_K + hk], 1);
        is_last_hk = (prev_hk == (GQA_RATIO * NV - 1)) ? 1 : 0;
        if (is_last_hk) scratch_done_hk[b * H_K + hk] = 0;
        int prev_hv = atomicAdd(&scratch_done_hv[b * H_V + hv], 1);
        is_last_hv = (prev_hv == (NV - 1)) ? 1 : 0;
        if (is_last_hv) scratch_done_hv[b * H_V + hv] = 0;
    }
    __syncthreads();

    // Store updated ssm_state & V conv_state AFTER fence (zero fence stall on 2MB DRAM writes!)
    if (!disable_state_update) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = r * NW + wid;
            *(reinterpret_cast<float4*>(h_head + row * D_K) + lane) = h_reg[r];
        }
        if (tid < BV) {
            __nv_bfloat16* vcs = conv_state + conv_slot_off + (v_ch_base + tid) * 3;
            vcs[0] = __float2bfloat16(vs0);
            vcs[1] = __float2bfloat16(vs1);
            vcs[2] = __float2bfloat16(vs2);
        }
        if (is_last_hk) {
            __nv_bfloat16* cs = conv_state + conv_slot_off + qk_ch * 3;
            cs[0] = __float2bfloat16(qks0);
            cs[1] = __float2bfloat16(qks1);
            cs[2] = __float2bfloat16(qks2);
        }
    }

    // Last CTA for hv runs strict IEEE RMSNormGated for ALL T tokens in parallel (1 warp/token)!
    if (is_last_hv && wid < T) {
        const int t = wid;
        float total_sq = 0.0f;
        #pragma unroll
        for (int pv = 0; pv < NV; ++pv) {
            total_sq += scratch_sq[((b * H_V + hv) * MAX_T + t) * 8 + pv];
        }
        const float rstd = rsqrtf(total_sq * (1.0f / 128.0f) + eps);
        const int c4 = lane * 4;
        const int64_t tok = static_cast<int64_t>(b * T + t);
        const uint2 ou = *reinterpret_cast<const uint2*>(scratch_o + ((static_cast<int64_t>(b) * MAX_T + t) * H_V + hv) * D_V + c4);
        const uint2 zu = *reinterpret_cast<const uint2*>(qkvz + tok * QKVZ_DIM + QKV_DIM + hv * D_V + c4);
        const float4 nw = *reinterpret_cast<const float4*>(norm_w + c4);
        const __nv_bfloat162* ob = reinterpret_cast<const __nv_bfloat162*>(&ou);
        const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&zu);
        float2 o01 = __bfloat1622float2(ob[0]), o23 = __bfloat1622float2(ob[1]);
        float2 z01 = __bfloat1622float2(zb[0]), z23 = __bfloat1622float2(zb[1]);
        uint2 yu;
        reinterpret_cast<__nv_bfloat162*>(&yu)[0] = __floats2bfloat162_rn(o01.x * rstd * nw.x * ieee_silu_f(z01.x), o01.y * rstd * nw.y * ieee_silu_f(z01.y));
        reinterpret_cast<__nv_bfloat162*>(&yu)[1] = __floats2bfloat162_rn(o23.x * rstd * nw.z * ieee_silu_f(z23.x), o23.y * rstd * nw.w * ieee_silu_f(z23.y));
        *reinterpret_cast<uint2*>(out + tok * V_DIM + hv * D_V + c4) = yu;
        // No reset needed: each CTA overwrites its deterministic cta_v slot!
    }

    if constexpr (USE_PDL) asm volatile("griddepcontrol.launch_dependents;");
}

// ============================================================================
// v2: 6-in-1 Fused SM120 Prefill Pre-GDN Kernel
// ============================================================================
template <int WARPS_PER_CTA, int TOK_PER_WARP>
__global__ void fused_gdn_prefill_prep_sm120_kernel(
    const __nv_bfloat16* __restrict__ qkvz,       // [M, 12288]
    const __nv_bfloat16* __restrict__ ba,         // [M, 64]
    __nv_bfloat16* __restrict__ conv_state,       // [S, 8192, 3]
    const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4]
    const __nv_bfloat16* __restrict__ conv_bias,  // [8192] or nullptr
    const float* __restrict__ A_log,              // [32]
    const float* __restrict__ dt_bias,            // [32]
    __nv_bfloat16* __restrict__ q_out,            // [1, M, 16, 128]
    __nv_bfloat16* __restrict__ k_out,            // [1, M, 16, 128]
    __nv_bfloat16* __restrict__ v_out,            // [1, M, 32, 128]
    float* __restrict__ g_cs_out,                 // [1, M, 32]
    float* __restrict__ beta_out,                 // [1, M, 32] (FP32, BF16-rounded sigmoid matching v0!)
    const int32_t* __restrict__ cache_indices,    // [1]
    const bool* __restrict__ has_initial_state,   // [1]
    int num_slots,
    int M,
    bool disable_state_update
) {
    const int blk = blockIdx.x;
    const int tb = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int slot = cache_indices[0];
    const bool valid_slot = (slot >= 0 && slot < num_slots);
    const bool has_init = valid_slot && (has_initial_state != nullptr ? has_initial_state[0] : true);

    // Zero-spill SMEM buffer for blk==64 Hillis-Steele cumsum (2 chunks/tb == 128 tok/tb == BT!)
    __shared__ float smem_g[2][CHUNK_SIZE][33];

    if (blk == 64) {
        // Each CTA covers 2 chunks (128 tokens); use 4 warps per chunk (parallel load/scan/store)!
        const int local_c = wid >> 2;        // 0 or 1
        const int sub_w = wid & 3;           // 0..3 within this chunk
        const int chunk_idx = tb * 2 + local_c;
        const int t_start = chunk_idx * CHUNK_SIZE;
        const int hv = lane;
        const float alog_neg_exp = -__expf(A_log[hv]);
        const float dtb = dt_bias[hv];
        const int n_chunk = (t_start < M) ? min(CHUNK_SIZE, M - t_start) : 0;

        for (int i = sub_w; i < n_chunk; i += 4) {
            const int t = t_start + i;
            const float b_val = __bfloat162float(ba[static_cast<int64_t>(t) * BA_DIM + hv]);
            const float a_val = __bfloat162float(ba[static_cast<int64_t>(t) * BA_DIM + H_V + hv]);
            const float x = a_val + dtb;
            const float sp = (x <= 20.0f) ? logf(1.0f + __expf(x)) : x;
            smem_g[local_c][i][hv] = alog_neg_exp * sp;
            beta_out[static_cast<int64_t>(t) * H_V + hv] = bf16_round_f(1.0f / (1.0f + expf(-b_val)));
        }
        __syncthreads();
        // Parallel Hillis-Steele prefix sum over CHUNK_SIZE=64 (zero local memory spills!)
        #pragma unroll
        for (int stride = 1; stride < CHUNK_SIZE; stride <<= 1) {
            float tmp[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int i = sub_w + k * 4;
                if (i < n_chunk && i >= stride) {
                    tmp[k] = __fadd_rn(smem_g[local_c][i][hv], smem_g[local_c][i - stride][hv]);
                }
            }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int i = sub_w + k * 4;
                if (i < n_chunk && i >= stride) {
                    smem_g[local_c][i][hv] = tmp[k];
                }
            }
            __syncthreads();
        }
        for (int i = sub_w; i < n_chunk; i += 4) {
            g_cs_out[static_cast<int64_t>(t_start + i) * H_V + hv] = smem_g[local_c][i][hv];
        }
        return;
    }

    static constexpr int BT = WARPS_PER_CTA * TOK_PER_WARP;
    static_assert(TOK_PER_WARP >= 4, "Need TOK_PER_WARP >= 4 for race-free conv_state");
    const int t0 = tb * BT + wid * TOK_PER_WARP;
    const int64_t ch_base = static_cast<int64_t>(blk) * 128 + lane * 4;
    const int64_t conv_slot_off = valid_slot ? (static_cast<int64_t>(slot) * QKV_DIM * 3) : 0;

    float w0[4], w1[4], w2[4], w3[4], bi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t ch = ch_base + i;
        const uint2 wu = *reinterpret_cast<const uint2*>(conv_w + ch * 4);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        float2 f01 = __bfloat1622float2(wb[0]), f23 = __bfloat1622float2(wb[1]);
        w0[i] = f01.x; w1[i] = f01.y; w2[i] = f23.x; w3[i] = f23.y;
        bi[i] = (conv_bias != nullptr) ? __bfloat162float(conv_bias[ch]) : 0.0f;
    }

    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s2[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto load_qkv4 = [&](int tok, float dst[4]) {
        const uint2 xu = *reinterpret_cast<const uint2*>(qkvz + static_cast<int64_t>(tok) * QKVZ_DIM + ch_base);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
        float2 x01 = __bfloat1622float2(xb[0]), x23 = __bfloat1622float2(xb[1]);
        dst[0] = x01.x; dst[1] = x01.y; dst[2] = x23.x; dst[3] = x23.y;
    };

    if (t0 < M) {
        if (t0 >= 3) {
            load_qkv4(t0 - 3, s0);
            load_qkv4(t0 - 2, s1);
            load_qkv4(t0 - 1, s2);
        } else if (has_init) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __nv_bfloat16* cs = conv_state + conv_slot_off + (ch_base + i) * 3;
                s0[i] = __bfloat162float(cs[0]);
                s1[i] = __bfloat162float(cs[1]);
                s2[i] = __bfloat162float(cs[2]);
            }
        }
    }

    // Race-free conv_state update: ONLY (tb==0 && wid==0) touches conv_state!
    if (tb == 0 && wid == 0 && valid_slot && !disable_state_update) {
        float ns0[4], ns1[4], ns2[4];
        if (M >= 3) {
            load_qkv4(M - 3, ns0);
            load_qkv4(M - 2, ns1);
            load_qkv4(M - 1, ns2);
        } else if (M == 2) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) ns0[i] = s2[i];
            load_qkv4(0, ns1);
            load_qkv4(1, ns2);
        } else if (M == 1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) { ns0[i] = s1[i]; ns1[i] = s2[i]; }
            load_qkv4(0, ns2);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) { ns0[i] = s0[i]; ns1[i] = s1[i]; ns2[i] = s2[i]; }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat16* cs = conv_state + conv_slot_off + (ch_base + i) * 3;
            cs[0] = __float2bfloat16(ns0[i]);
            cs[1] = __float2bfloat16(ns1[i]);
            cs[2] = __float2bfloat16(ns2[i]);
        }
    }

    if (t0 >= M) return;
    const int t_end = min(t0 + TOK_PER_WARP, M);
    for (int t = t0; t < t_end; ++t) {
        float xv[4];
        load_qkv4(t, xv);
        float act[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float acc = bi[i] + bf16_round_f(s0[i]*w0[i]) + bf16_round_f(s1[i]*w1[i]) + bf16_round_f(s2[i]*w2[i]) + bf16_round_f(xv[i]*w3[i]);
            float y = bf16_round_f(fast_silu_f(acc));
            act[i] = y;
            s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = xv[i];
        }
        if (blk < 32) {
            float sq_e = __fadd_rn(__fmul_rn(act[0], act[0]), __fmul_rn(act[2], act[2]));
            float sq_o = __fadd_rn(__fmul_rn(act[1], act[1]), __fmul_rn(act[3], act[3]));
            sq_e = __fadd_rn(sq_e, __shfl_xor_sync(0xffffffffu, sq_e, 1));
            sq_o = __fadd_rn(sq_o, __shfl_xor_sync(0xffffffffu, sq_o, 1));
            float sq = __fadd_rn(sq_e, sq_o);
            #pragma unroll
            for (int off = 16; off >= 2; off >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, off));
            float denom;
            asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(denom) : "f"(__fadd_rn(sq, 1e-6f)));
            uint2 yu;
            reinterpret_cast<__nv_bfloat162*>(&yu)[0] = __floats2bfloat162_rn(__fdividef(act[0], denom), __fdividef(act[1], denom));
            reinterpret_cast<__nv_bfloat162*>(&yu)[1] = __floats2bfloat162_rn(__fdividef(act[2], denom), __fdividef(act[3], denom));
            if (blk < 16) {
                *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(t) * H_K + blk) * D_K + lane * 4) = yu;
            } else {
                *reinterpret_cast<uint2*>(k_out + (static_cast<int64_t>(t) * H_K + (blk - 16)) * D_K + lane * 4) = yu;
            }
        } else {
            uint2 yu;
            reinterpret_cast<__nv_bfloat162*>(&yu)[0] = __floats2bfloat162_rn(act[0], act[1]);
            reinterpret_cast<__nv_bfloat162*>(&yu)[1] = __floats2bfloat162_rn(act[2], act[3]);
            *reinterpret_cast<uint2*>(v_out + (static_cast<int64_t>(t) * H_V + (blk - 32)) * D_V + lane * 4) = yu;
        }
    }
}

// ============================================================================
// v4: Coalesced 1-Warp-Per-Head SM120 z-Gated RMSNorm (Prefill Epilogue)
// ============================================================================
__global__ void fast_rmsnorm_gated_sm120_kernel(
    const __nv_bfloat16* __restrict__ o_in,   // [M, 32, 128]
    const __nv_bfloat16* __restrict__ qkvz,   // [M, 12288] (reads z directly from +8192!)
    const float* __restrict__ norm_w,         // [128]
    __nv_bfloat16* __restrict__ out,          // [M, 4096]
    int M,
    float eps
) {
    const int hg = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (hg >= M * H_V) return;
    const int tok = hg >> 5;
    const int hv = hg & 31;
    const int c4 = lane * 4;

    const uint2 ou = *reinterpret_cast<const uint2*>(o_in + static_cast<int64_t>(hg) * D_V + c4);
    const uint2 zu = *reinterpret_cast<const uint2*>(qkvz + static_cast<int64_t>(tok) * QKVZ_DIM + QKV_DIM + hv * D_V + c4);
    const float4 nw = *reinterpret_cast<const float4*>(norm_w + c4);
    const __nv_bfloat162* ob = reinterpret_cast<const __nv_bfloat162*>(&ou);
    const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&zu);
    float2 o01 = __bfloat1622float2(ob[0]), o23 = __bfloat1622float2(ob[1]);
    float2 z01 = __bfloat1622float2(zb[0]), z23 = __bfloat1622float2(zb[1]);
    float sq = warp_reduce_sum(o01.x * o01.x + o01.y * o01.y + o23.x * o23.x + o23.y * o23.y);
    const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);
    uint2 yu;
    reinterpret_cast<__nv_bfloat162*>(&yu)[0] = __floats2bfloat162_rn(o01.x * rstd * nw.x * ieee_silu_f(z01.x), o01.y * rstd * nw.y * ieee_silu_f(z01.y));
    reinterpret_cast<__nv_bfloat162*>(&yu)[1] = __floats2bfloat162_rn(o23.x * rstd * nw.z * ieee_silu_f(z23.x), o23.y * rstd * nw.w * ieee_silu_f(z23.y));
    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(tok) * V_DIM + hv * D_V + c4) = yu;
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

void gdn_decode_launch(
    torch::Tensor qkvz, torch::Tensor ba, torch::Tensor conv_state, torch::Tensor conv_w,
    c10::optional<torch::Tensor> conv_bias, torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor ssm_state, torch::Tensor norm_w, torch::Tensor out, torch::Tensor cache_indices,
    torch::Tensor so, torch::Tensor ssq, torch::Tensor sdhv, torch::Tensor sdhk,
    int nv, bool use_pdl, bool disable_state_update,
    c10::optional<torch::Tensor> ring_k, c10::optional<torch::Tensor> ring_v,
    c10::optional<torch::Tensor> ring_g, c10::optional<torch::Tensor> ring_beta
) {
    const int B = static_cast<int>(cache_indices.size(0));
    if (B == 0 || qkvz.size(0) == 0) return;
    TORCH_CHECK(qkvz.size(0) % B == 0, "qkvz.size(0) must be divisible by B");
    const int T = static_cast<int>(qkvz.size(0)) / B;
    TORCH_CHECK(T >= 1 && T <= MAX_T, "T must be in [1, 8]");
    const int num_slots = static_cast<int>(conv_state.size(0));
    const float scale = 1.0f / sqrtf(static_cast<float>(D_K));
    const float eps = 1e-6f;
    cudaStream_t s = at::cuda::getCurrentCUDAStream();

    auto pqkvz = reinterpret_cast<const __nv_bfloat16*>(qkvz.data_ptr());
    auto pba = reinterpret_cast<const __nv_bfloat16*>(ba.data_ptr());
    auto pcs = reinterpret_cast<__nv_bfloat16*>(conv_state.data_ptr());
    auto pcw = reinterpret_cast<const __nv_bfloat16*>(conv_w.data_ptr());
    auto pcb = conv_bias.has_value() ? reinterpret_cast<const __nv_bfloat16*>(conv_bias.value().data_ptr()) : nullptr;
    auto palog = A_log.data_ptr<float>(), pdtb = dt_bias.data_ptr<float>();
    auto pssm = ssm_state.data_ptr<float>(), pnw = norm_w.data_ptr<float>();
    auto pout = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    auto pidx = cache_indices.data_ptr<int32_t>();
    auto pso = reinterpret_cast<__nv_bfloat16*>(so.data_ptr());
    auto psq = ssq.data_ptr<float>();
    auto pdhv = sdhv.data_ptr<int32_t>(), pdhk = sdhk.data_ptr<int32_t>();
    auto prk = ring_k.has_value() ? reinterpret_cast<__nv_bfloat16*>(ring_k.value().data_ptr()) : nullptr;
    auto prv = ring_v.has_value() ? reinterpret_cast<__nv_bfloat16*>(ring_v.value().data_ptr()) : nullptr;
    auto prg = ring_g.has_value() ? ring_g.value().data_ptr<float>() : nullptr;
    auto prb = ring_beta.has_value() ? ring_beta.value().data_ptr<float>() : nullptr;

    #define CALL_DEC(NV_V, PDL_V, TC_V) \
        launch_pdl(fused_gdn_decode_sm120_kernel<NV_V, PDL_V, TC_V>, dim3(NV_V, H_V, B), dim3(256), PDL_V, s, \
                   pqkvz, pba, pcs, pcw, pcb, palog, pdtb, pssm, pnw, pout, pidx, pso, psq, pdhv, pdhk, \
                   num_slots, T, scale, eps, disable_state_update, prk, prv, prg, prb)

    if (T == 1) {
        if (nv == 4 && use_pdl) CALL_DEC(4, true, 1);
        else if (nv == 4 && !use_pdl) CALL_DEC(4, false, 1);
        else if (nv == 8 && use_pdl) CALL_DEC(8, true, 1);
        else CALL_DEC(8, false, 1);
    } else if (T == 5) {
        if (nv == 8 && use_pdl) CALL_DEC(8, true, 5);
        else if (nv == 8 && !use_pdl) CALL_DEC(8, false, 5);
        else CALL_DEC(4, true, 5);
    } else {
        if (use_pdl) CALL_DEC(8, true, 0);
        else CALL_DEC(8, false, 0);
    }
    #undef CALL_DEC
}

void gdn_prefill_prep_launch(
    torch::Tensor qkvz, torch::Tensor ba, torch::Tensor conv_state, torch::Tensor conv_w,
    c10::optional<torch::Tensor> conv_bias, torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor q_out, torch::Tensor k_out, torch::Tensor v_out,
    torch::Tensor g_cs_out, torch::Tensor beta_out,
    torch::Tensor cache_indices, torch::Tensor has_initial_state,
    bool disable_state_update
) {
    const int M = static_cast<int>(qkvz.size(0));
    if (M == 0) return;
    const int num_slots = static_cast<int>(conv_state.size(0));
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    static constexpr int W = 8;
    static constexpr int TPW = 16;
    static constexpr int BT = W * TPW;
    const int grid_y = std::max((M + BT - 1) / BT, ((M + CHUNK_SIZE - 1) / CHUNK_SIZE + W - 1) / W);

    fused_gdn_prefill_prep_sm120_kernel<W, TPW><<<dim3(65, grid_y, 1), dim3(W * 32), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkvz.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(ba.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(conv_state.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(conv_w.data_ptr()),
        conv_bias.has_value() ? reinterpret_cast<const __nv_bfloat16*>(conv_bias.value().data_ptr()) : nullptr,
        A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr()),
        g_cs_out.data_ptr<float>(), beta_out.data_ptr<float>(),
        cache_indices.data_ptr<int32_t>(), has_initial_state.data_ptr<bool>(),
        num_slots, M, disable_state_update
    );
}

void gdn_rmsnorm_gated_launch(
    torch::Tensor o_in, torch::Tensor qkvz, torch::Tensor norm_w, torch::Tensor out, float eps
) {
    const int M = static_cast<int>(qkvz.size(0));
    if (M == 0) return;
    const int grid = (M * H_V + 3) / 4;
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    fast_rmsnorm_gated_sm120_kernel<<<grid, 128, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(o_in.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(qkvz.data_ptr()),
        norm_w.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M, eps
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_decode_launch", &gdn_decode_launch);
    m.def("gdn_prefill_prep_launch", &gdn_prefill_prep_launch);
    m.def("gdn_rmsnorm_gated_launch", &gdn_rmsnorm_gated_launch);
}
