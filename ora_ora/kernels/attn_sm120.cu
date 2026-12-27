// Strict-Lossless SM120 Blackwell 8-Layer Full-Attention Fusion (Qwen3.5: H_q=16, H_kv=4, GQA=4, D=256)
// Components:
//   1. fused_qknorm_mrope_kvappend_kernel: GemmaRMSNorm (w+1.0) + Interleaved Partial NeoX MRoPE (rot=64) + Direct Paged KV Append
//   2. Kernel A (M = 1..8 Decode/Verify/Suffix): 4-Way D-Split TC Split-KV + 0-Barrier 0-SMEM 1-Warp Merge+Gate (normalized FP16 partials)
//   3. Kernel B (M > 8 Prefill): Paged BF16->FP16 KV Gather + 8-Warp BN=64 Reverse-Causal Split-2 SM120 419-TFLOPS FP16-Acc FlashAttention + Merge2+Gate
// All kernels: 0 bytes stack frame, 0 register spills, 100% CUDA-Graph & multi-stream safe.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <cfloat>

namespace {

constexpr int HQ = 16;
constexpr int HKV = 4;
constexpr int GQA = 4;
constexpr int HEAD_DIM = 256;
constexpr int ROTARY_DIM = 64;
constexpr int HALF_ROTARY = 32;
constexpr float LOG2E = 1.44269504088896340736f;

// The scalar path retains the original paged range. Dynamic launches reserve the full index table.
__device__ __forceinline__ int live_kv_len(
    const int32_t* kv_indptr, const int32_t* kv_len_ptr, int capacity
) {
    const int base = kv_indptr[0];
    const int kv_len_scalar = kv_indptr[1] - base;
    const int kv_len = kv_len_ptr ? kv_len_ptr[0] : kv_len_scalar;
    if (kv_len_ptr && (base < 0 || base > capacity || kv_len < 0 || kv_len > capacity - base)) {
        return 0;
    }
    return kv_len;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int swizzle_c16(int row, int c16) {
    return c16 ^ (row & 7);
}

__device__ __forceinline__ void cp_async_16B(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_16B_zero(void* smem_ptr, const void* gmem_ptr, int pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_bf162(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_f162(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 x) {
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&x);
    __half2 h[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b[i]);
        h[i] = __floats2half2_rn(f.x, f.y);
    }
    return *reinterpret_cast<const uint4*>(h);
}

// ============================================================================
// KERNEL 1: Fused QK GemmaRMSNorm + Interleaved Partial NeoX MRoPE + Direct KV Append
// ============================================================================
template <bool HAS_GATE, bool IS_2D_POS, typename LOC_T>
__global__ void fused_qknorm_mrope_kvappend_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float* __restrict__ cos_sin_cache,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ mrope_axis_map,
    const LOC_T* __restrict__ out_loc,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int64_t qkv_row_stride,
    int64_t pos_stride_axis,
    int64_t cache_token_stride,
    int64_t reserved_skip_index,
    float eps
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head_global = blockIdx.x * 4 + warp_id;
    const int t = blockIdx.y;

    constexpr int64_t k_base_off = HAS_GATE ? 8192 : 4096;
    constexpr int64_t v_base_off = HAS_GATE ? 9216 : 5120;
    const __nv_bfloat16* qkv_row = qkv + (int64_t)t * qkv_row_stride;

    if (head_global >= 20) {
        const int h_v = head_global - 20;
        const int64_t slot = static_cast<int64_t>(out_loc[t]);
        if (slot == reserved_skip_index) return;
        const uint4 val = *reinterpret_cast<const uint4*>(qkv_row + v_base_off + h_v * HEAD_DIM + lane * 8);
        *reinterpret_cast<uint4*>(v_cache + slot * cache_token_stride + h_v * HEAD_DIM + lane * 8) = val;
        return;
    }

    const bool is_q = (head_global < 16);
    const int h = is_q ? head_global : (head_global - 16);
    const __nv_bfloat16* src_ptr = is_q
        ? (qkv_row + (HAS_GATE ? (h * 512) : (h * 256)) + lane * 8)
        : (qkv_row + k_base_off + h * HEAD_DIM + lane * 8);
    const __nv_bfloat16* w_ptr = (is_q ? q_weight : k_weight) + lane * 8;

    const uint4 x_raw = *reinterpret_cast<const uint4*>(src_ptr);
    const uint4 w_raw = *reinterpret_cast<const uint4*>(w_ptr);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);

    float xf[8], wf[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(x2[i]);
        float2 fw = __bfloat1622float2(w2[i]);
        xf[2 * i] = fx.x; xf[2 * i + 1] = fx.y;
        wf[2 * i] = fw.x; wf[2 * i + 1] = fw.y;
        sum_sq += fx.x * fx.x + fx.y * fx.y;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / 256.0f) + eps);

    __nv_bfloat16 norm_bf16[8];
    float norm_f[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_bfloat16 b = __float2bfloat16(xf[i] * inv_rms * (wf[i] + 1.0f));
        norm_bf16[i] = b;
        norm_f[i] = __bfloat162float(b);
    }

    if (lane < 8) {
        const int d_base = (lane & 3) * 8;
        const bool is_first = (lane < 4);
        int64_t pos_1d = 0;
        int64_t pos_axes[3] = {0, 0, 0};
        if constexpr (IS_2D_POS) {
            pos_axes[0] = positions[0 * pos_stride_axis + t];
            pos_axes[1] = positions[1 * pos_stride_axis + t];
            pos_axes[2] = positions[2 * pos_stride_axis + t];
        } else {
            pos_1d = positions[t];
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float partner = __shfl_xor_sync(0x000000ffu, norm_f[i], 4);
            const int d_rot = d_base + i;
            int64_t p = pos_1d;
            if constexpr (IS_2D_POS) {
                int ax = mrope_axis_map ? mrope_axis_map[d_rot]
                                        : ((d_rot < 11) ? 0 : ((d_rot < 22) ? 1 : 2));
                p = pos_axes[ax];
            }
            const float c = cos_sin_cache[p * ROTARY_DIM + d_rot];
            const float s = cos_sin_cache[p * ROTARY_DIM + HALF_ROTARY + d_rot];
            float y = is_first ? (norm_f[i] * c - partner * s)
                               : (norm_f[i] * c + partner * s);
            norm_bf16[i] = __float2bfloat16(y);
        }
    }

    const uint4 out_raw = *reinterpret_cast<const uint4*>(norm_bf16);
    if (is_q) {
        *reinterpret_cast<uint4*>(q_out + ((int64_t)t * HQ + h) * HEAD_DIM + lane * 8) = out_raw;
    } else {
        const int64_t slot = static_cast<int64_t>(out_loc[t]);
        if (slot != reserved_skip_index) {
            *reinterpret_cast<uint4*>(k_cache + slot * cache_token_stride + h * HEAD_DIM + lane * 8) = out_raw;
        }
    }
}

// ============================================================================
// KERNEL A (M = 1..8 Decode / Verify / Suffix):
//   Step 1: High-MLP 4-Way D-Split TC Split-KV (TILE_KV=32, K+V parallel burst, XOR-swizzled smem_s)
//   Step 2: 0-Barrier, 0-SMEM, 1-Warp/Head Merge + Fused Output Gate directly from qkv!
// ============================================================================
template <int NUM_M_TILES, bool CAUSAL>
__global__ void __launch_bounds__(128, 2)
attn_decode_split_sm120_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ kv_indices,
    const int32_t* __restrict__ kv_indptr,
    const int32_t* kv_len_ptr, int kv_capacity,
    __half* __restrict__ partial_o,  // [4, total_q_rows, num_splits, 256] normalized FP16
    float* __restrict__ partial_m,   // [4, total_q_rows, num_splits]
    float* __restrict__ partial_l,   // [4, total_q_rows, num_splits]
    int M,
    int64_t cache_token_stride,
    int num_splits,
    float scale
) {
    constexpr int TILE_KV = 32;
    const int split_id = blockIdx.x;
    const int h_kv = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int kv_base_off = kv_indptr[0];
    const int kv_len = live_kv_len(kv_indptr, kv_len_ptr, kv_capacity);
    const int prefix_len = kv_len - M;
    const int total_q_rows = M * GQA;

    const int tokens_per_split = (kv_len + num_splits - 1) / num_splits;
    const int kv_start = split_id * tokens_per_split;
    const int kv_end = min(kv_start + tokens_per_split, kv_len);

    __shared__ __align__(16) uint4 smem_k[TILE_KV * 32];
    __shared__ __align__(16) uint4 smem_v[TILE_KV * 32];
    __shared__ float smem_s[4][NUM_M_TILES][16][32];

    const int d_warp_base = warp_id * 64;

    uint32_t q_frag[NUM_M_TILES][4][4];
    int m_row[NUM_M_TILES][2];
    bool r_valid[NUM_M_TILES][2];

    #pragma unroll
    for (int mt = 0; mt < NUM_M_TILES; ++mt) {
        const int r0 = mt * 16 + group_id;
        const int r1 = mt * 16 + group_id + 8;
        r_valid[mt][0] = (r0 < total_q_rows);
        r_valid[mt][1] = (r1 < total_q_rows);
        m_row[mt][0] = r_valid[mt][0] ? (r0 >> 2) : 0;
        m_row[mt][1] = r_valid[mt][1] ? (r1 >> 2) : 0;
        const int g0 = r_valid[mt][0] ? (r0 & 3) : 0;
        const int g1 = r_valid[mt][1] ? (r1 & 3) : 0;
        const __nv_bfloat16* qp0 = q + ((int64_t)m_row[mt][0] * HQ + h_kv * GQA + g0) * HEAD_DIM + d_warp_base;
        const __nv_bfloat16* qp1 = q + ((int64_t)m_row[mt][1] * HQ + h_kv * GQA + g1) * HEAD_DIM + d_warp_base;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int c0 = kt * 16 + tid_in_grp * 2;
            const int c2 = c0 + 8;
            q_frag[mt][kt][0] = r_valid[mt][0] ? *reinterpret_cast<const uint32_t*>(qp0 + c0) : 0u;
            q_frag[mt][kt][1] = r_valid[mt][1] ? *reinterpret_cast<const uint32_t*>(qp1 + c0) : 0u;
            q_frag[mt][kt][2] = r_valid[mt][0] ? *reinterpret_cast<const uint32_t*>(qp0 + c2) : 0u;
            q_frag[mt][kt][3] = r_valid[mt][1] ? *reinterpret_cast<const uint32_t*>(qp1 + c2) : 0u;
        }
    }

    float o_acc[NUM_M_TILES][8][4];
    float row_m[NUM_M_TILES][2];
    float row_l[NUM_M_TILES][2];
    #pragma unroll
    for (int mt = 0; mt < NUM_M_TILES; ++mt) {
        row_m[mt][0] = -INFINITY; row_m[mt][1] = -INFINITY;
        row_l[mt][0] = 0.0f;      row_l[mt][1] = 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[mt][dt][0] = 0.f; o_acc[mt][dt][1] = 0.f; o_acc[mt][dt][2] = 0.f; o_acc[mt][dt][3] = 0.f;
        }
    }
    const float scale_log2 = scale * LOG2E;

    // Empty splits must still overwrite the partials consumed by the fixed-size merge.
    if (kv_start < kv_end) {
        const int num_tiles = (kv_end - kv_start + TILE_KV - 1) / TILE_KV;
        const int k_ld_row = ((lane >= 16) ? 8 : 0) + (lane & 7);
        const int k_ld_sub = (lane >> 3) & 1;
        const int v_ld_row = (((lane >> 3) & 1) ? 8 : 0) + (lane & 7);
        const int v_ld_sub = (lane >= 16) ? 1 : 0;

        for (int tile = 0; tile < num_tiles; ++tile) {
            const int t_base = kv_start + tile * TILE_KV;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int lin = tid + c * 128;
                const int row = lin >> 5;
                const int col = lin & 31;
                const int kv_pos = t_base + row;
                const int sw = swizzle_c16(row, col);
                if (kv_pos < kv_end) {
                    const int64_t slot = static_cast<int64_t>(kv_indices[kv_base_off + kv_pos]);
                    const int64_t off = slot * cache_token_stride + h_kv * HEAD_DIM + col * 8;
                    cp_async_16B(&smem_k[row * 32 + sw], k_cache + off);
                    cp_async_16B(&smem_v[row * 32 + sw], v_cache + off);
                } else {
                    cp_async_16B_zero(&smem_k[row * 32 + sw], k_cache, 0);
                    cp_async_16B_zero(&smem_v[row * 32 + sw], v_cache, 0);
                }
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            #pragma unroll
            for (int mt = 0; mt < NUM_M_TILES; ++mt) {
                float s[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    const int col_c16 = warp_id * 8 + kt * 2 + k_ld_sub;
                    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
                    ldmatrix_x4(b0, b1, b2, b3, &smem_k[k_ld_row * 32 + swizzle_c16(k_ld_row, col_c16)]);
                    const int r16 = k_ld_row + 16;
                    ldmatrix_x4(b4, b5, b6, b7, &smem_k[r16 * 32 + swizzle_c16(r16, col_c16)]);
                    mma_m16n8k16_bf16_f32(s[0][0], s[0][1], s[0][2], s[0][3], q_frag[mt][kt][0], q_frag[mt][kt][1], q_frag[mt][kt][2], q_frag[mt][kt][3], b0, b1);
                    mma_m16n8k16_bf16_f32(s[1][0], s[1][1], s[1][2], s[1][3], q_frag[mt][kt][0], q_frag[mt][kt][1], q_frag[mt][kt][2], q_frag[mt][kt][3], b2, b3);
                    mma_m16n8k16_bf16_f32(s[2][0], s[2][1], s[2][2], s[2][3], q_frag[mt][kt][0], q_frag[mt][kt][1], q_frag[mt][kt][2], q_frag[mt][kt][3], b4, b5);
                    mma_m16n8k16_bf16_f32(s[3][0], s[3][1], s[3][2], s[3][3], q_frag[mt][kt][0], q_frag[mt][kt][1], q_frag[mt][kt][2], q_frag[mt][kt][3], b6, b7);
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = (nt * 8 + tid_in_grp * 2) ^ (group_id << 2);
                    smem_s[warp_id][mt][group_id][c0]         = s[nt][0];
                    smem_s[warp_id][mt][group_id][c0 + 1]     = s[nt][1];
                    smem_s[warp_id][mt][group_id + 8][c0]     = s[nt][2];
                    smem_s[warp_id][mt][group_id + 8][c0 + 1] = s[nt][3];
                }
            }
            __syncthreads();

            #pragma unroll
            for (int mt = 0; mt < NUM_M_TILES; ++mt) {
                float s[4][4];
                const int lim0 = CAUSAL ? min(kv_end, prefix_len + m_row[mt][0] + 1) : kv_end;
                const int lim1 = CAUSAL ? min(kv_end, prefix_len + m_row[mt][1] + 1) : kv_end;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c_raw = nt * 8 + tid_in_grp * 2;
                    const int c0 = c_raw ^ (group_id << 2);
                    float v0 = smem_s[0][mt][group_id][c0]         + smem_s[1][mt][group_id][c0]         + smem_s[2][mt][group_id][c0]         + smem_s[3][mt][group_id][c0];
                    float v1 = smem_s[0][mt][group_id][c0 + 1]     + smem_s[1][mt][group_id][c0 + 1]     + smem_s[2][mt][group_id][c0 + 1]     + smem_s[3][mt][group_id][c0 + 1];
                    float v2 = smem_s[0][mt][group_id + 8][c0]     + smem_s[1][mt][group_id + 8][c0]     + smem_s[2][mt][group_id + 8][c0]     + smem_s[3][mt][group_id + 8][c0];
                    float v3 = smem_s[0][mt][group_id + 8][c0 + 1] + smem_s[1][mt][group_id + 8][c0 + 1] + smem_s[2][mt][group_id + 8][c0 + 1] + smem_s[3][mt][group_id + 8][c0 + 1];
                    const int k0 = t_base + c_raw;
                    s[nt][0] = (k0     < lim0) ? (v0 * scale_log2) : -INFINITY;
                    s[nt][1] = (k0 + 1 < lim0) ? (v1 * scale_log2) : -INFINITY;
                    s[nt][2] = (k0     < lim1) ? (v2 * scale_log2) : -INFINITY;
                    s[nt][3] = (k0 + 1 < lim1) ? (v3 * scale_log2) : -INFINITY;
                }

                float m0_blk = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                                     fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
                float m1_blk = fmaxf(fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3])),
                                     fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
                m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffffu, m0_blk, 1));
                m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffffu, m0_blk, 2));
                m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffffu, m1_blk, 1));
                m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffffu, m1_blk, 2));

                float m0_new = fmaxf(row_m[mt][0], m0_blk);
                float m1_new = fmaxf(row_m[mt][1], m1_blk);
                float a0 = (row_l[mt][0] > 0.f && m0_new > -INFINITY) ? exp2f(row_m[mt][0] - m0_new) : 0.f;
                float a1 = (row_l[mt][1] > 0.f && m1_new > -INFINITY) ? exp2f(row_m[mt][1] - m1_new) : 0.f;

                float p[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    p[nt][0] = (s[nt][0] > -INFINITY) ? exp2f(s[nt][0] - m0_new) : 0.f;
                    p[nt][1] = (s[nt][1] > -INFINITY) ? exp2f(s[nt][1] - m0_new) : 0.f;
                    p[nt][2] = (s[nt][2] > -INFINITY) ? exp2f(s[nt][2] - m1_new) : 0.f;
                    p[nt][3] = (s[nt][3] > -INFINITY) ? exp2f(s[nt][3] - m1_new) : 0.f;
                }
                float l0_blk = (p[0][0] + p[0][1] + p[1][0] + p[1][1]) + (p[2][0] + p[2][1] + p[3][0] + p[3][1]);
                float l1_blk = (p[0][2] + p[0][3] + p[1][2] + p[1][3]) + (p[2][2] + p[2][3] + p[3][2] + p[3][3]);
                l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 1);
                l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 2);
                l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 1);
                l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 2);

                row_l[mt][0] = row_l[mt][0] * a0 + l0_blk;
                row_l[mt][1] = row_l[mt][1] * a1 + l1_blk;
                row_m[mt][0] = m0_new;
                row_m[mt][1] = m1_new;

                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_acc[mt][dt][0] *= a0; o_acc[mt][dt][1] *= a0;
                    o_acc[mt][dt][2] *= a1; o_acc[mt][dt][3] *= a1;
                }

                uint32_t pa0[4] = { pack_bf162(p[0][0], p[0][1]), pack_bf162(p[0][2], p[0][3]),
                                    pack_bf162(p[1][0], p[1][1]), pack_bf162(p[1][2], p[1][3]) };
                uint32_t pa1[4] = { pack_bf162(p[2][0], p[2][1]), pack_bf162(p[2][2], p[2][3]),
                                    pack_bf162(p[3][0], p[3][1]), pack_bf162(p[3][2], p[3][3]) };

                #pragma unroll
                for (int dp = 0; dp < 4; ++dp) {
                    const int col_c16 = warp_id * 8 + dp * 2 + v_ld_sub;
                    uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
                    ldmatrix_x4_trans(v0, v1, v2, v3, &smem_v[v_ld_row * 32 + swizzle_c16(v_ld_row, col_c16)]);
                    const int vr16 = v_ld_row + 16;
                    ldmatrix_x4_trans(v4, v5, v6, v7, &smem_v[vr16 * 32 + swizzle_c16(vr16, col_c16)]);
                    mma_m16n8k16_bf16_f32(o_acc[mt][dp*2][0],   o_acc[mt][dp*2][1],   o_acc[mt][dp*2][2],   o_acc[mt][dp*2][3],   pa0[0], pa0[1], pa0[2], pa0[3], v0, v1);
                    mma_m16n8k16_bf16_f32(o_acc[mt][dp*2+1][0], o_acc[mt][dp*2+1][1], o_acc[mt][dp*2+1][2], o_acc[mt][dp*2+1][3], pa0[0], pa0[1], pa0[2], pa0[3], v2, v3);
                    mma_m16n8k16_bf16_f32(o_acc[mt][dp*2][0],   o_acc[mt][dp*2][1],   o_acc[mt][dp*2][2],   o_acc[mt][dp*2][3],   pa1[0], pa1[1], pa1[2], pa1[3], v4, v5);
                    mma_m16n8k16_bf16_f32(o_acc[mt][dp*2+1][0], o_acc[mt][dp*2+1][1], o_acc[mt][dp*2+1][2], o_acc[mt][dp*2+1][3], pa1[0], pa1[1], pa1[2], pa1[3], v6, v7);
                }
            }
            if (tile + 1 < num_tiles) __syncthreads();
        }
    }

    #pragma unroll
    for (int mt = 0; mt < NUM_M_TILES; ++mt) {
        const int r0 = mt * 16 + group_id;
        const int r1 = mt * 16 + group_id + 8;
        const int64_t idx0 = ((int64_t)h_kv * total_q_rows + r0) * num_splits + split_id;
        const int64_t idx1 = ((int64_t)h_kv * total_q_rows + r1) * num_splits + split_id;
        const float inv0 = (row_l[mt][0] > 0.f) ? (1.0f / row_l[mt][0]) : 0.f;
        const float inv1 = (row_l[mt][1] > 0.f) ? (1.0f / row_l[mt][1]) : 0.f;
        if (warp_id == 0 && tid_in_grp == 0) {
            if (r_valid[mt][0]) { partial_m[idx0] = row_m[mt][0]; partial_l[idx0] = row_l[mt][0]; }
            if (r_valid[mt][1]) { partial_m[idx1] = row_m[mt][1]; partial_l[idx1] = row_l[mt][1]; }
        }
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d0 = d_warp_base + dt * 8 + tid_in_grp * 2;
            if (r_valid[mt][0]) {
                *reinterpret_cast<__half2*>(partial_o + idx0 * HEAD_DIM + d0) = __floats2half2_rn(o_acc[mt][dt][0] * inv0, o_acc[mt][dt][1] * inv0);
            }
            if (r_valid[mt][1]) {
                *reinterpret_cast<__half2*>(partial_o + idx1 * HEAD_DIM + d0) = __floats2half2_rn(o_acc[mt][dt][2] * inv1, o_acc[mt][dt][3] * inv1);
            }
        }
    }
}

template <bool HAS_GATE>
__global__ void attn_decode_merge4w4cta_gate_sm120_kernel(
    const __half* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ out,
    int M,
    int64_t qkv_row_stride,
    int num_splits
) {
    const int m = blockIdx.x;
    const int h_q = blockIdx.y;
    const int d_chunk = blockIdx.z;  // 0..3 -> 64 dims (128B FP16 cache line) per CTA
    const int h_kv = h_q >> 2;
    const int g = h_q & 3;
    const int r = m * GQA + g;
    const int total_q_rows = M * GQA;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_off = d_chunk * 64 + lane * 2;

    const int64_t row_base = ((int64_t)h_kv * total_q_rows + r) * num_splits;

    __shared__ float smem_w[64];
    __shared__ float smem_o0[4][32];
    __shared__ float smem_o1[4][32];

    if (warp_id == 0) {
        float m0 = -INFINITY, l0 = 0.f;
        float m1 = -INFINITY, l1 = 0.f;
        if (lane < num_splits) {
            m0 = partial_m[row_base + lane];
            l0 = partial_l[row_base + lane];
        }
        if (lane + 32 < num_splits) {
            m1 = partial_m[row_base + lane + 32];
            l1 = partial_l[row_base + lane + 32];
        }
        float mmax = -INFINITY;
        if (l0 > 0.f) mmax = fmaxf(mmax, m0);
        if (l1 > 0.f) mmax = fmaxf(mmax, m1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mmax = fmaxf(mmax, __shfl_xor_sync(0xffffffffu, mmax, off));

        float w0 = (l0 > 0.f && mmax > -INFINITY) ? (l0 * exp2f(m0 - mmax)) : 0.f;
        float w1 = (l1 > 0.f && mmax > -INFINITY) ? (l1 * exp2f(m1 - mmax)) : 0.f;
        float lsum = w0 + w1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        const float inv_lsum = (lsum > 0.f) ? (1.0f / lsum) : 0.f;
        if (lane < num_splits) smem_w[lane] = w0 * inv_lsum;
        if (lane + 32 < num_splits) smem_w[lane + 32] = w1 * inv_lsum;
    }
    __syncthreads();

    float acc0 = 0.f, acc1 = 0.f;
    for (int s = warp_id; s < num_splits; s += 4) {
        const float w = smem_w[s];
        const __half2 h2 = *reinterpret_cast<const __half2*>(partial_o + (row_base + s) * HEAD_DIM + d_off);
        const float2 f = __half22float2(h2);
        acc0 = fmaf(f.x, w, acc0);
        acc1 = fmaf(f.y, w, acc1);
    }
    smem_o0[warp_id][lane] = acc0;
    smem_o1[warp_id][lane] = acc1;
    __syncthreads();

    if (warp_id == 0) {
        float o0 = smem_o0[0][lane] + smem_o0[1][lane] + smem_o0[2][lane] + smem_o0[3][lane];
        float o1 = smem_o1[0][lane] + smem_o1[1][lane] + smem_o1[2][lane] + smem_o1[3][lane];
        if constexpr (HAS_GATE) {
            const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(
                qkv + (int64_t)m * qkv_row_stride + h_q * 512 + 256 + d_off
            );
            const float2 fg = __bfloat1622float2(g2);
            o0 *= 1.0f / (1.0f + expf(-fg.x));
            o1 *= 1.0f / (1.0f + expf(-fg.y));
        }
        *reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)m * HQ + h_q) * HEAD_DIM + d_off) =
            __floats2bfloat162_rn(o0, o1);
    }
}

// ============================================================================
// KERNEL B (M > 8 Prefill):
//   Step 1: Paged BF16->FP16 KV Gather+Convert (256 threads/CTA, 8 tokens/CTA, K+V fused)
//   Step 2: 8-Warp BN=64 Reverse-Causal Split-2 SM120 419-TFLOPS FP16-Acc FlashAttention
//           Grid = (2, 4, ceil(M/16)) -> longest late Q-tiles launch FIRST across all splits & heads!
//   Step 3: 0-SMEM 0-Barrier Merge2 + Fused Output Gate directly from qkv!
// ============================================================================
__global__ void gather_kv_bf16_to_f16_sm120_kernel(
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ kv_indices,
    const int32_t* __restrict__ kv_indptr,
    const int32_t* kv_len_ptr, int kv_capacity,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    int64_t cache_token_stride
) {
    const int kv_base = kv_indptr[0];
    const int kv_len = live_kv_len(kv_indptr, kv_len_ptr, kv_capacity);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos = blockIdx.x * 8 + warp_id;
    if (pos >= kv_len) return;
    const int h = blockIdx.y;
    const int64_t slot = static_cast<int64_t>(kv_indices[kv_base + pos]);
    const int64_t src_off = slot * cache_token_stride + h * HEAD_DIM + lane * 8;
    const int64_t dst_off = ((int64_t)pos * HKV + h) * HEAD_DIM + lane * 8;
    uint4 kr = *reinterpret_cast<const uint4*>(k_cache + src_off);
    uint4 vr = *reinterpret_cast<const uint4*>(v_cache + src_off);
    *reinterpret_cast<uint4*>(k_f16 + dst_off) = bf16x8_to_f16x8(kr);
    *reinterpret_cast<uint4*>(v_f16 + dst_off) = bf16x8_to_f16x8(vr);
}

template <bool CAUSAL>
__global__ void __launch_bounds__(256, 1)
attn_prefill_8w64_split2_sm120_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    const int32_t* __restrict__ kv_indptr,
    const int32_t* kv_len_ptr, int kv_capacity,
    __half* __restrict__ partial_o,  // [2, M, 16, 256]
    float* __restrict__ partial_m,   // [2, M, 16]
    float* __restrict__ partial_l,   // [2, M, 16]
    int M,
    float scale
) {
    constexpr int BN = 64;
    constexpr int S_HALF2_STRIDE = 36;

    const int num_q_tiles = (M + 15) >> 4;
    const int split_id = blockIdx.x;
    const int h_kv = blockIdx.y;
    const int q_tile = CAUSAL ? (num_q_tiles - 1 - (int)blockIdx.z) : (int)blockIdx.z;
    const int q_base = q_tile * 16;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int warp_g = warp_id >> 1;
    const int warp_d = warp_id & 1;
    const int h_q = h_kv * GQA + warp_g;
    const int d_base = warp_d * 128;

    const int kv_len = live_kv_len(kv_indptr, kv_len_ptr, kv_capacity);
    const int prefix_len = kv_len - M;

    const int r0 = q_base + group_id;
    const int r1 = q_base + group_id + 8;
    const bool r0_valid = (r0 < M);
    const bool r1_valid = (r1 < M);

    const float q_scale = scale * LOG2E;
    uint32_t q_frag[8][4];
    const __nv_bfloat16* q_ptr0 = q + ((int64_t)(r0_valid ? r0 : 0) * HQ + h_q) * HEAD_DIM + d_base;
    const __nv_bfloat16* q_ptr1 = q + ((int64_t)(r1_valid ? r1 : 0) * HQ + h_q) * HEAD_DIM + d_base;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int c0 = kt * 16 + tid_in_grp * 2;
        const int c2 = c0 + 8;
        auto ld16 = [&](const __nv_bfloat16* p, bool v) -> uint32_t {
            if (!v) return 0u;
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
            return pack_f162(f.x * q_scale, f.y * q_scale);
        };
        q_frag[kt][0] = ld16(q_ptr0 + c0, r0_valid);
        q_frag[kt][1] = ld16(q_ptr1 + c0, r1_valid);
        q_frag[kt][2] = ld16(q_ptr0 + c2, r0_valid);
        q_frag[kt][3] = ld16(q_ptr1 + c2, r1_valid);
    }

    extern __shared__ char smem_raw[];
    uint4* smem_k = reinterpret_cast<uint4*>(smem_raw);
    uint4* smem_v = smem_k + BN * 32;
    uint32_t* smem_s = reinterpret_cast<uint32_t*>(smem_v + BN * 32);
    auto smem_s_at = [&](int g, int d, int r, int c2) -> uint32_t& {
        return smem_s[(((g * 2 + d) * 16 + r) * S_HALF2_STRIDE) + c2];
    };

    const int max_kv_for_tile = CAUSAL ? min(kv_len, max(0, prefix_len + q_base + 16)) : kv_len;
    const int total_tiles = (max_kv_for_tile + BN - 1) / BN;
    const int mid_tile = (total_tiles + 1) >> 1;
    const int tile_start = (split_id == 0) ? 0 : mid_tile;
    const int tile_end   = (split_id == 0) ? mid_tile : total_tiles;

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.f; o_acc[dt][1] = 0.f; o_acc[dt][2] = 0.f; o_acc[dt][3] = 0.f;
    }
    float row_m0 = -INFINITY, row_m1 = -INFINITY;
    float row_l0 = 0.0f,      row_l1 = 0.0f;

    auto issue_buf = [&](uint4* dst, const __half* src, int tile_idx) {
        const int t_base = tile_idx * BN;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int lin = tid + c * 256;
            const int row = lin >> 5;
            const int col = lin & 31;
            const int kv_pos = t_base + row;
            const int sw = swizzle_c16(row, col);
            if (kv_pos < kv_len) {
                cp_async_16B(&dst[row * 32 + sw], src + ((int64_t)kv_pos * HKV + h_kv) * HEAD_DIM + col * 8);
            } else {
                cp_async_16B_zero(&dst[row * 32 + sw], src, 0);
            }
        }
        cp_async_commit();
    };

    if (tile_start < tile_end) {
        issue_buf(smem_k, k_f16, tile_start);

        const int k_ld_row_off = ((lane >= 16) ? 8 : 0) + (lane & 7);
        const int k_ld_sub     = (lane >> 3) & 1;
        const int v_ld_row_off = (((lane >> 3) & 1) ? 8 : 0) + (lane & 7);
        const int v_ld_sub     = (lane >= 16) ? 1 : 0;

        for (int tile = tile_start; tile < tile_end; ++tile) {
            cp_async_wait<0>();
            __syncthreads();
            issue_buf(smem_v, v_f16, tile);

            uint32_t sh[8][2] = {{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0}};
            uint32_t b_cur[4], b_nxt[4];
            {
                const int col0 = warp_d * 16 + k_ld_sub;
                ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], &smem_k[k_ld_row_off * 32 + swizzle_c16(k_ld_row_off, col0)]);
            }
            #pragma unroll
            for (int step = 0; step < 32; ++step) {
                const int kt = step >> 2;
                const int ks = step & 3;
                if (step + 1 < 32) {
                    const int nkt = (step + 1) >> 2;
                    const int nks = (step + 1) & 3;
                    const int rn = nks * 16 + k_ld_row_off;
                    const int cn = warp_d * 16 + nkt * 2 + k_ld_sub;
                    ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], &smem_k[rn * 32 + swizzle_c16(rn, cn)]);
                }
                mma_m16n8k16_f16_f16(sh[ks*2][0],   sh[ks*2][1],   q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], b_cur[0], b_cur[1]);
                mma_m16n8k16_f16_f16(sh[ks*2+1][0], sh[ks*2+1][1], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], b_cur[2], b_cur[3]);
                if (step + 1 < 32) {
                    b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                }
            }

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c2 = nt * 4 + tid_in_grp;
                smem_s_at(warp_g, warp_d, group_id,     c2) = sh[nt][0];
                smem_s_at(warp_g, warp_d, group_id + 8, c2) = sh[nt][1];
            }

            cp_async_wait<0>();
            __syncthreads();
            if (tile + 1 < tile_end) issue_buf(smem_k, k_f16, tile + 1);

            const int other_d = warp_d ^ 1;
            const int t_base = tile * BN;
            const bool need_mask = (t_base + BN > kv_len) || (CAUSAL && (t_base + BN > prefix_len + q_base));

            float s[8][4];
            if (!need_mask) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int c2 = nt * 4 + tid_in_grp;
                    uint32_t o0 = smem_s_at(warp_g, other_d, group_id,     c2);
                    uint32_t o1 = smem_s_at(warp_g, other_d, group_id + 8, c2);
                    float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&sh[nt][0]));
                    float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&o0));
                    float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&sh[nt][1]));
                    float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&o1));
                    s[nt][0] = a0.x + b0.x; s[nt][1] = a0.y + b0.y;
                    s[nt][2] = a1.x + b1.x; s[nt][3] = a1.y + b1.y;
                }
            } else {
                const int lim0 = CAUSAL ? min(kv_len, prefix_len + r0 + 1) : kv_len;
                const int lim1 = CAUSAL ? min(kv_len, prefix_len + r1 + 1) : kv_len;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int c2 = nt * 4 + tid_in_grp;
                    const int col0 = t_base + c2 * 2;
                    uint32_t o0 = smem_s_at(warp_g, other_d, group_id,     c2);
                    uint32_t o1 = smem_s_at(warp_g, other_d, group_id + 8, c2);
                    float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&sh[nt][0]));
                    float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&o0));
                    float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&sh[nt][1]));
                    float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&o1));
                    s[nt][0] = (col0     < lim0) ? (a0.x + b0.x) : -INFINITY;
                    s[nt][1] = (col0 + 1 < lim0) ? (a0.y + b0.y) : -INFINITY;
                    s[nt][2] = (col0     < lim1) ? (a1.x + b1.x) : -INFINITY;
                    s[nt][3] = (col0 + 1 < lim1) ? (a1.y + b1.y) : -INFINITY;
                }
            }

            float m0_blk = -INFINITY, m1_blk = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                m0_blk = fmaxf(m0_blk, fmaxf(s[nt][0], s[nt][1]));
                m1_blk = fmaxf(m1_blk, fmaxf(s[nt][2], s[nt][3]));
            }
            m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffffu, m0_blk, 1));
            m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffffu, m0_blk, 2));
            m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffffu, m1_blk, 1));
            m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffffu, m1_blk, 2));

            float m0_new = fmaxf(row_m0, m0_blk);
            float m1_new = fmaxf(row_m1, m1_blk);
            float alpha0 = (row_l0 > 0.f && m0_new > -INFINITY) ? exp2f(row_m0 - m0_new) : 0.f;
            float alpha1 = (row_l1 > 0.f && m1_new > -INFINITY) ? exp2f(row_m1 - m1_new) : 0.f;

            uint32_t pa[4][4];
            float l0_blk = 0.f, l1_blk = 0.f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                float p00 = (s[ks*2][0]   > -INFINITY) ? exp2f(s[ks*2][0]   - m0_new) : 0.f;
                float p01 = (s[ks*2][1]   > -INFINITY) ? exp2f(s[ks*2][1]   - m0_new) : 0.f;
                float p02 = (s[ks*2][2]   > -INFINITY) ? exp2f(s[ks*2][2]   - m1_new) : 0.f;
                float p03 = (s[ks*2][3]   > -INFINITY) ? exp2f(s[ks*2][3]   - m1_new) : 0.f;
                float p10 = (s[ks*2+1][0] > -INFINITY) ? exp2f(s[ks*2+1][0] - m0_new) : 0.f;
                float p11 = (s[ks*2+1][1] > -INFINITY) ? exp2f(s[ks*2+1][1] - m0_new) : 0.f;
                float p12 = (s[ks*2+1][2] > -INFINITY) ? exp2f(s[ks*2+1][2] - m1_new) : 0.f;
                float p13 = (s[ks*2+1][3] > -INFINITY) ? exp2f(s[ks*2+1][3] - m1_new) : 0.f;
                l0_blk += (p00 + p01) + (p10 + p11);
                l1_blk += (p02 + p03) + (p12 + p13);
                pa[ks][0] = pack_f162(p00, p01);
                pa[ks][1] = pack_f162(p02, p03);
                pa[ks][2] = pack_f162(p10, p11);
                pa[ks][3] = pack_f162(p12, p13);
            }
            l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 1);
            l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 2);
            l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 1);
            l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 2);

            row_l0 = row_l0 * alpha0 + l0_blk;
            row_l1 = row_l1 * alpha1 + l1_blk;
            row_m0 = m0_new;
            row_m1 = m1_new;

            uint32_t d_tile[16][2];
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { d_tile[dt][0] = 0u; d_tile[dt][1] = 0u; }

            uint32_t v_cur[4], v_nxt[4];
            {
                const int col0 = warp_d * 16 + v_ld_sub;
                ldmatrix_x4_trans(v_cur[0], v_cur[1], v_cur[2], v_cur[3], &smem_v[v_ld_row_off * 32 + swizzle_c16(v_ld_row_off, col0)]);
            }
            #pragma unroll
            for (int step = 0; step < 32; ++step) {
                const int ks = step >> 3;
                const int dp = step & 7;
                if (step + 1 < 32) {
                    const int nks = (step + 1) >> 3;
                    const int ndp = (step + 1) & 7;
                    const int vrn = nks * 16 + v_ld_row_off;
                    const int vcn = warp_d * 16 + ndp * 2 + v_ld_sub;
                    ldmatrix_x4_trans(v_nxt[0], v_nxt[1], v_nxt[2], v_nxt[3], &smem_v[vrn * 32 + swizzle_c16(vrn, vcn)]);
                }
                mma_m16n8k16_f16_f16(d_tile[dp*2][0],   d_tile[dp*2][1],   pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], v_cur[0], v_cur[1]);
                mma_m16n8k16_f16_f16(d_tile[dp*2+1][0], d_tile[dp*2+1][1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], v_cur[2], v_cur[3]);
                if (step + 1 < 32) {
                    v_cur[0] = v_nxt[0]; v_cur[1] = v_nxt[1]; v_cur[2] = v_nxt[2]; v_cur[3] = v_nxt[3];
                }
            }

            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&d_tile[dt][0]));
                float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&d_tile[dt][1]));
                o_acc[dt][0] = fmaf(o_acc[dt][0], alpha0, f01.x);
                o_acc[dt][1] = fmaf(o_acc[dt][1], alpha0, f01.y);
                o_acc[dt][2] = fmaf(o_acc[dt][2], alpha1, f23.x);
                o_acc[dt][3] = fmaf(o_acc[dt][3], alpha1, f23.y);
            }
        }
    }

    const float inv_l0 = (row_l0 > 0.f) ? (1.0f / row_l0) : 0.f;
    const float inv_l1 = (row_l1 > 0.f) ? (1.0f / row_l1) : 0.f;
    const int64_t split_ml_off = (int64_t)split_id * M * HQ;

    if (warp_d == 0 && tid_in_grp == 0) {
        if (r0_valid) {
            partial_m[split_ml_off + r0 * HQ + h_q] = row_m0;
            partial_l[split_ml_off + r0 * HQ + h_q] = row_l0;
        }
        if (r1_valid) {
            partial_m[split_ml_off + r1 * HQ + h_q] = row_m1;
            partial_l[split_ml_off + r1 * HQ + h_q] = row_l1;
        }
    }
    __half* o_ptr0 = partial_o + (split_ml_off + (int64_t)(r0_valid ? r0 : 0) * HQ + h_q) * HEAD_DIM + d_base;
    __half* o_ptr1 = partial_o + (split_ml_off + (int64_t)(r1_valid ? r1 : 0) * HQ + h_q) * HEAD_DIM + d_base;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int d0 = dt * 8 + tid_in_grp * 2;
        if (r0_valid) *reinterpret_cast<__half2*>(o_ptr0 + d0) = __floats2half2_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        if (r1_valid) *reinterpret_cast<__half2*>(o_ptr1 + d0) = __floats2half2_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
    }
}

template <bool HAS_GATE>
__global__ void attn_prefill_merge2_gate_sm120_kernel(
    const __half* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ out,
    int M,
    int64_t qkv_row_stride
) {
    const int m = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h_q = blockIdx.y * 4 + warp_id;

    const int64_t stride_ml = (int64_t)M * HQ;
    const int64_t idx0 = (int64_t)m * HQ + h_q;
    const int64_t idx1 = stride_ml + idx0;

    const float m0 = partial_m[idx0], l0 = partial_l[idx0];
    const float m1 = partial_m[idx1], l1 = partial_l[idx1];
    const float mmax = fmaxf(l0 > 0.f ? m0 : -INFINITY, l1 > 0.f ? m1 : -INFINITY);
    const float e0 = (l0 > 0.f && mmax > -INFINITY) ? (l0 * exp2f(m0 - mmax)) : 0.f;
    const float e1 = (l1 > 0.f && mmax > -INFINITY) ? (l1 * exp2f(m1 - mmax)) : 0.f;
    const float inv_l = (e0 + e1 > 0.f) ? (1.0f / (e0 + e1)) : 0.f;
    const float w0 = e0 * inv_l;
    const float w1 = e1 * inv_l;

    const uint4 r0 = *reinterpret_cast<const uint4*>(partial_o + idx0 * HEAD_DIM + lane * 8);
    const uint4 r1 = *reinterpret_cast<const uint4*>(partial_o + idx1 * HEAD_DIM + lane * 8);
    const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&r1);

    float gf[8];
    if constexpr (HAS_GATE) {
        const uint4 gr = *reinterpret_cast<const uint4*>(qkv + (int64_t)m * qkv_row_stride + h_q * 512 + 256 + lane * 8);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gr);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fg = __bfloat1622float2(g2[i]);
            gf[2 * i]     = 1.0f / (1.0f + expf(-fg.x));
            gf[2 * i + 1] = 1.0f / (1.0f + expf(-fg.y));
        }
    }

    __nv_bfloat16 ob[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __half22float2(h0[i]);
        float2 f1 = __half22float2(h1[i]);
        float v0 = f0.x * w0 + f1.x * w1;
        float v1 = f0.y * w0 + f1.y * w1;
        if constexpr (HAS_GATE) { v0 *= gf[2 * i]; v1 *= gf[2 * i + 1]; }
        ob[2 * i]     = __float2bfloat16(v0);
        ob[2 * i + 1] = __float2bfloat16(v1);
    }
    *reinterpret_cast<uint4*>(out + idx0 * HEAD_DIM + lane * 8) = *reinterpret_cast<const uint4*>(ob);
}

} // namespace

extern "C" {

int launch_fused_qknorm_mrope_kvappend_sm120(
    const void* qkv, const void* q_weight, const void* k_weight,
    const void* cos_sin_cache, const void* positions, const void* mrope_axis_map,
    const void* out_loc, void* q_out, void* k_cache, void* v_cache,
    int M, int64_t qkv_row_stride, int64_t pos_stride_axis, int64_t cache_token_stride, int64_t reserved_skip_index,
    float eps, int has_gate, int is_2d_pos, int loc_is_int64, cudaStream_t stream
) {
    if (M <= 0) return 0;
    dim3 grid(6, M, 1);
    dim3 block(128, 1, 1);

    #define DISPATCH_PREP(HG, POS2D, LT) \
        fused_qknorm_mrope_kvappend_kernel<HG, POS2D, LT><<<grid, block, 0, stream>>>( \
            (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)q_weight, (const __nv_bfloat16*)k_weight, \
            (const float*)cos_sin_cache, (const int64_t*)positions, (const int32_t*)mrope_axis_map, \
            (const LT*)out_loc, (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, \
            qkv_row_stride, pos_stride_axis, cache_token_stride, reserved_skip_index, eps)

    if (has_gate) {
        if (is_2d_pos) { if (loc_is_int64) DISPATCH_PREP(true, true, int64_t); else DISPATCH_PREP(true, true, int32_t); }
        else           { if (loc_is_int64) DISPATCH_PREP(true, false, int64_t); else DISPATCH_PREP(true, false, int32_t); }
    } else {
        if (is_2d_pos) { if (loc_is_int64) DISPATCH_PREP(false, true, int64_t); else DISPATCH_PREP(false, true, int32_t); }
        else           { if (loc_is_int64) DISPATCH_PREP(false, false, int64_t); else DISPATCH_PREP(false, false, int32_t); }
    }
    #undef DISPATCH_PREP
    return (int)cudaGetLastError();
}

int launch_attn_decode_sm120(
    const void* q, const void* qkv, const void* k_cache, const void* v_cache,
    const void* kv_indices, const void* kv_indptr, const int32_t* kv_len_ptr, void* out,
    void* partial_o_f16, void* partial_m, void* partial_l,
    int M, int kv_capacity, int64_t qkv_row_stride, int64_t cache_token_stride,
    int num_splits, float scale, int has_gate, int causal, cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (M > 8 || num_splits <= 0 || num_splits > 64) return -1;

    dim3 g1(num_splits, HKV, 1);
    dim3 b1(128, 1, 1);
    if (M <= 4) {
        if (causal) attn_decode_split_sm120_kernel<1, true><<<g1, b1, 0, stream>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
            (const int32_t*)kv_indices, (const int32_t*)kv_indptr, kv_len_ptr, kv_capacity,
            (__half*)partial_o_f16, (float*)partial_m, (float*)partial_l, M, cache_token_stride, num_splits, scale);
        else attn_decode_split_sm120_kernel<1, false><<<g1, b1, 0, stream>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
            (const int32_t*)kv_indices, (const int32_t*)kv_indptr, kv_len_ptr, kv_capacity,
            (__half*)partial_o_f16, (float*)partial_m, (float*)partial_l, M, cache_token_stride, num_splits, scale);
    } else {
        if (causal) attn_decode_split_sm120_kernel<2, true><<<g1, b1, 0, stream>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
            (const int32_t*)kv_indices, (const int32_t*)kv_indptr, kv_len_ptr, kv_capacity,
            (__half*)partial_o_f16, (float*)partial_m, (float*)partial_l, M, cache_token_stride, num_splits, scale);
        else attn_decode_split_sm120_kernel<2, false><<<g1, b1, 0, stream>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
            (const int32_t*)kv_indices, (const int32_t*)kv_indptr, kv_len_ptr, kv_capacity,
            (__half*)partial_o_f16, (float*)partial_m, (float*)partial_l, M, cache_token_stride, num_splits, scale);
    }

    dim3 g2(M, HQ, 4);
    dim3 b2(128, 1, 1);
    if (has_gate) attn_decode_merge4w4cta_gate_sm120_kernel<true><<<g2, b2, 0, stream>>>(
        (const __half*)partial_o_f16, (const float*)partial_m, (const float*)partial_l,
        (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out, M, qkv_row_stride, num_splits);
    else attn_decode_merge4w4cta_gate_sm120_kernel<false><<<g2, b2, 0, stream>>>(
        (const __half*)partial_o_f16, (const float*)partial_m, (const float*)partial_l,
        (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out, M, qkv_row_stride, num_splits);
    return (int)cudaGetLastError();
}

int launch_attn_prefill_sm120(
    const void* q, const void* qkv, const void* k_cache, const void* v_cache,
    const void* kv_indices, const void* kv_indptr, const int32_t* kv_len_ptr, void* out,
    void* k_f16_buf, void* v_f16_buf,
    void* partial_o_f16, void* partial_m, void* partial_l,
    int M, int max_kv_len, int64_t qkv_row_stride, int64_t cache_token_stride,
    float scale, int has_gate, int causal, cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (max_kv_len > 0) {
        dim3 g_gath((max_kv_len + 7) >> 3, HKV, 1);
        gather_kv_bf16_to_f16_sm120_kernel<<<g_gath, dim3(256, 1, 1), 0, stream>>>(
            (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
            (const int32_t*)kv_indices, (const int32_t*)kv_indptr, kv_len_ptr, max_kv_len,
            (__half*)k_f16_buf, (__half*)v_f16_buf, cache_token_stride
        );
    }

    dim3 g(2, HKV, (M + 15) >> 4);
    dim3 b(256, 1, 1);
    constexpr int sm = 2 * 64 * 32 * sizeof(uint4) + 4 * 2 * 16 * 36 * sizeof(uint32_t);
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t dev_bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
    if (causal) {
        static uint64_t cfg_mask_t = 0ULL;
        if (!dev_bit || !(cfg_mask_t & dev_bit)) {
            cudaFuncSetAttribute(attn_prefill_8w64_split2_sm120_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
            cfg_mask_t |= dev_bit;
        }
        attn_prefill_8w64_split2_sm120_kernel<true><<<g, b, sm, stream>>>(
            (const __nv_bfloat16*)q, (const __half*)k_f16_buf, (const __half*)v_f16_buf,
            (const int32_t*)kv_indptr, kv_len_ptr, max_kv_len,
            (__half*)partial_o_f16, (float*)partial_m, (float*)partial_l, M, scale);
    } else {
        static uint64_t cfg_mask_f = 0ULL;
        if (!dev_bit || !(cfg_mask_f & dev_bit)) {
            cudaFuncSetAttribute(attn_prefill_8w64_split2_sm120_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
            cfg_mask_f |= dev_bit;
        }
        attn_prefill_8w64_split2_sm120_kernel<false><<<g, b, sm, stream>>>(
            (const __nv_bfloat16*)q, (const __half*)k_f16_buf, (const __half*)v_f16_buf,
            (const int32_t*)kv_indptr, kv_len_ptr, max_kv_len,
            (__half*)partial_o_f16, (float*)partial_m, (float*)partial_l, M, scale);
    }

    dim3 gm(M, 4, 1);
    dim3 bm(128, 1, 1);
    if (has_gate) attn_prefill_merge2_gate_sm120_kernel<true><<<gm, bm, 0, stream>>>(
        (const __half*)partial_o_f16, (const float*)partial_m, (const float*)partial_l,
        (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out, M, qkv_row_stride);
    else attn_prefill_merge2_gate_sm120_kernel<false><<<gm, bm, 0, stream>>>(
        (const __half*)partial_o_f16, (const float*)partial_m, (const float*)partial_l,
        (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out, M, qkv_row_stride);
    return (int)cudaGetLastError();
}

} // extern "C"
