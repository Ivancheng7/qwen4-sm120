#include "qwen4_sm120/qsa_indexer.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace qwen4::qsa_idx {
namespace {

constexpr unsigned kFullMask = 0xFFFFFFFFu;

__host__ __device__ __forceinline__ std::size_t align_up_256(std::size_t n) {
    return (n + 255ULL) & ~255ULL;
}

__device__ __forceinline__ float warp_sum_32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ unsigned float_to_sortable_u32(float x) {
    if (x == 0.0f) x = 0.0f;
    const unsigned u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// =============================================================================
// Kernel 1: Indexer Q Head-Wise RMSNorm(128) + FP64 NeoX Partial RoPE(64)
//   Grid: (T, 4, 1), Block: 32 (1 warp per (tok, h); 4 dims/lane = 128)
// =============================================================================
__global__ void __launch_bounds__(32, 16) qsa_idx_prepare_q_kernel(
    const __nv_bfloat16* __restrict__ q_idx_raw,  // [T, 4, 128]
    const float* __restrict__ q_norm_w,           // [128]
    __nv_bfloat16* __restrict__ q_idx_out,        // [T, 4, 128]
    int T,
    int pos_offset_fallback,
    const int* __restrict__ d_pos,
    float eps,
    double rope_theta) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y);  // 0..3
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    if (tok >= T || h >= kIdxHeads || lane >= 32) return;

    const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset_fallback;
    const int pos      = base_pos + tok;
    if (pos < 0) return;

    const std::size_t off = (static_cast<std::size_t>(tok) * static_cast<std::size_t>(kIdxHeads) +
                             static_cast<std::size_t>(h)) * static_cast<std::size_t>(kIdxHeadDim);
    const __nv_bfloat16* src = q_idx_raw + off;
    __nv_bfloat16*       dst = q_idx_out + off;

    float vals[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + lane;
        vals[i] = __bfloat162float(src[d]);
        ss = fmaf(vals[i], vals[i], ss);
    }
    ss = warp_sum_32(ss);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] *= inv * q_norm_w[i * 32 + lane];
    }

    // NeoX partial RoPE on dims [0..63]: pair (lane, lane + 32) = (vals[0], vals[1])
    float s_th = 0.0f, c_th = 1.0f;
    qwen4::paged_kv::rope_sincos_f64(pos, lane, kIdxRotaryDim, rope_theta, &s_th, &c_th);
    const float q0 = vals[0];
    const float q1 = vals[1];
    vals[0] = q0 * c_th - q1 * s_th;
    vals[1] = q0 * s_th + q1 * c_th;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i * 32 + lane] = __float2bfloat16_rn(vals[i]);
    }
}

// =============================================================================
// Kernel 2a: Parallel 4-Token Mean Compress + RMSNorm(128) + FP64 RoPE(64) -> GPU Indexer K
//   Grid: ((T + 3) / 4 + 1), Block: 32 (1 warp per completed block b)
//   Exact Qwen4 spec: pooled_k[b] = RoPE_64(RMSNorm_128(bf16(mean(k_raw[4b..4b+3]))), 4*b)
// =============================================================================
__global__ void __launch_bounds__(32, 16) qsa_idx_compress_append_k_kernel(
    const __nv_bfloat16* __restrict__ k_idx_raw,  // [T, 128]
    const float* __restrict__ k_norm_w,           // [128]
    const __nv_bfloat16* __restrict__ d_tail_k,   // [3, 128] prior partial block keys
    IndexerKLayerDeviceView idx_k,
    const std::int32_t* __restrict__ d_block_table,
    int num_logical_pages,
    int T,
    int pos_offset_fallback,
    const int* __restrict__ d_pos,
    float eps,
    double rope_theta) {
    const int lane = static_cast<int>(threadIdx.x);
    if (lane >= 32) return;

    const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset_fallback;
    if (base_pos < 0) return;

    const int b     = (base_pos >> 2) + static_cast<int>(blockIdx.x);
    const int p0    = b << 2;
    const int end_p = p0 + 3;
    if (end_p < base_pos || end_p >= base_pos + T) return;

    const int logical_page = b >> 2;  // 4 blocks per 16-token page
    const int sub_blk      = b & 3;
    if (logical_page < 0 || logical_page >= num_logical_pages) return;
    const int pid = d_block_table[logical_page];
    if (pid < 0 || pid >= idx_k.total_pages) return;

    float vals[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + lane;
        float sum4 = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int pm = p0 + m;
            const __nv_bfloat16 kb = (pm >= base_pos)
                                         ? k_idx_raw[static_cast<std::size_t>(pm - base_pos) * 128u + d]
                                         : d_tail_k[static_cast<std::size_t>(m) * 128u + d];
            sum4 += __bfloat162float(kb);
        }
        // Match Qwen4 bf16(mean(...)) prior to RMSNorm
        const float mean_v = __bfloat162float(__float2bfloat16_rn(sum4 * 0.25f));
        vals[i] = mean_v;
        ss = fmaf(mean_v, mean_v, ss);
    }

    ss = warp_sum_32(ss);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] *= inv * k_norm_w[i * 32 + lane];
    }

    float s_th = 0.0f, c_th = 1.0f;
    qwen4::paged_kv::rope_sincos_f64(p0, lane, kIdxRotaryDim, rope_theta, &s_th, &c_th);
    const float k0 = vals[0];
    const float k1 = vals[1];
    vals[0] = k0 * c_th - k1 * s_th;
    vals[1] = k0 * s_th + k1 * c_th;

    std::uint8_t* dst = idx_k.block_data_ptr(pid, sub_blk);
    if (idx_k.format == IndexerKFormat::BF16) {
        __nv_bfloat16* dst_bf16 = reinterpret_cast<__nv_bfloat16*>(dst);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst_bf16[i * 32 + lane] = __float2bfloat16_rn(vals[i]);
        }
    } else {
        float amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])),
                           fmaxf(fabsf(vals[2]), fabsf(vals[3])));
        amax = warp_max_32(amax);
        const float scale = (amax > 1.0e-30f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        if (lane == 0) {
            *idx_k.block_scale_ptr(pid, sub_blk) = scale;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint16_t packed2 = qwen4::paged_kv::cvt_f32x2_to_e4m3x2_kv(vals[i] * inv_s, 0.0f);
            dst[i * 32 + lane] = static_cast<std::uint8_t>(packed2 & 0xFFu);
        }
    }
}

// =============================================================================
// Kernel 2b: Update Rolling 3-Token Raw-K Tail Ring (Graph-Safe via *d_pos!)
//   Grid: 1, Block: 128 (1 thread per dim d = 0..127)
// =============================================================================
__global__ void __launch_bounds__(128, 4) qsa_idx_update_tail_kernel(
    const __nv_bfloat16* __restrict__ k_idx_raw,  // [T, 128]
    __nv_bfloat16* __restrict__ d_tail_k,         // [3, 128]
    int T,
    int pos_offset_fallback,
    const int* __restrict__ d_pos) {
    const int d = static_cast<int>(threadIdx.x);
    if (d >= kIdxHeadDim) return;

    const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset_fallback;
    if (base_pos < 0) return;

    const int end_pos    = base_pos + T;
    const int new_rem    = end_pos & 3;  // 0..3 trailing raw tokens in incomplete block
    const int tail_start = end_pos - new_rem;
    for (int m = 0; m < new_rem; ++m) {
        const int pm = tail_start + m;
        if (pm >= base_pos) {
            d_tail_k[static_cast<std::size_t>(m) * 128u + d] =
                k_idx_raw[static_cast<std::size_t>(pm - base_pos) * 128u + d];
        }
    }
}

// =============================================================================
// Kernel 3a: Multi-Head Paged Indexer Block Scoring (Graph-Safe via *d_pos!)
//   Grid: (num_score_ctas, T, 1), Block: 128 (4 warps/CTA, 1 warp per block b)
//   score[tok, b] = rsqrt(128) * sum_{h=0..3} ReLU(<q_idx[tok, h], pooled_k[b]>)
// =============================================================================
__global__ void __launch_bounds__(128, 4) qsa_idx_score_paged_kernel(
    const __nv_bfloat16* __restrict__ q_idx,      // [T, 4, 128]
    IndexerKLayerDeviceView idx_k,
    const std::int32_t* __restrict__ d_block_table,
    int num_logical_pages,
    float* __restrict__ scores_out,               // [T, score_stride]
    int score_stride,
    int top_k_groups,
    int T,
    int pos_offset_fallback,
    const int* __restrict__ d_pos) {
    const int tok = static_cast<int>(blockIdx.y);
    if (tok >= T) return;

    const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset_fallback;
    const int pos      = base_pos + tok;
    const int num_blks = (pos + 1) >> 2;  // complete 4-token blocks
    if (num_blks <= top_k_groups) return; // dense fast path — skip scoring!

    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp_local = static_cast<int>(threadIdx.x) >> 5;
    const int warps_blk  = static_cast<int>(blockDim.x) >> 5;
    const int warp_id    = static_cast<int>(blockIdx.x) * warps_blk + warp_local;
    const int num_warps  = static_cast<int>(gridDim.x) * warps_blk;
    const int col        = lane * 4;
    const int max_blks   = min(num_blks, min(score_stride, num_logical_pages * kIdxBlocksPerPage));

    // Preload all 4 query heads into registers (16 FP32 regs/lane)
    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
    const __nv_bfloat16* q_tok = q_idx + static_cast<std::size_t>(tok) * 512u;

    float q0[4], q1[4], q2[4], q3[4];
    auto load_q = [&](int h, float (&qr)[4]) {
        const uint2 raw = *reinterpret_cast<const uint2*>(q_tok + h * 128 + col);
        __nv_bfloat162 h0, h1;
        std::memcpy(&h0, &raw.x, sizeof(h0));
        std::memcpy(&h1, &raw.y, sizeof(h1));
        const float2 f0 = __bfloat1622float2(h0);
        const float2 f1 = __bfloat1622float2(h1);
        qr[0] = f0.x; qr[1] = f0.y; qr[2] = f1.x; qr[3] = f1.y;
    };
    load_q(0, q0);
    load_q(1, q1);
    load_q(2, q2);
    load_q(3, q3);

    float* row_scores = scores_out + static_cast<std::size_t>(tok) * static_cast<std::size_t>(score_stride);

    for (int b = warp_id; b < max_blks; b += num_warps) {
        const int pid     = d_block_table[b >> 2];
        const int sub_blk = b & 3;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;

        if (pid >= 0 && pid < idx_k.total_pages) {
            const std::uint8_t* kp = idx_k.block_data_ptr(pid, sub_blk);
            if (idx_k.format == IndexerKFormat::BF16) {
                const uint2 raw = *reinterpret_cast<const uint2*>(kp + static_cast<std::size_t>(col) * 2u);
                __nv_bfloat162 h0, h1;
                std::memcpy(&h0, &raw.x, sizeof(h0));
                std::memcpy(&h1, &raw.y, sizeof(h1));
                const float2 f0 = __bfloat1622float2(h0);
                const float2 f1 = __bfloat1622float2(h1);
                k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
            } else {
                const float sc = *idx_k.block_scale_ptr(pid, sub_blk);
                const std::uint32_t raw4 = *reinterpret_cast<const std::uint32_t*>(kp + col);
                const float2 f0 = qwen4::paged_kv::cvt_e4m3x2_to_f32x2_kv(static_cast<std::uint16_t>(raw4 & 0xFFFFu));
                const float2 f1 = qwen4::paged_kv::cvt_e4m3x2_to_f32x2_kv(static_cast<std::uint16_t>(raw4 >> 16));
                k0 = f0.x * sc; k1 = f0.y * sc; k2 = f1.x * sc; k3 = f1.y * sc;
            }
        }

        float d0 = warp_sum_32(fmaf(q0[0], k0, fmaf(q0[1], k1, fmaf(q0[2], k2, q0[3] * k3))));
        float d1 = warp_sum_32(fmaf(q1[0], k0, fmaf(q1[1], k1, fmaf(q1[2], k2, q1[3] * k3))));
        float d2 = warp_sum_32(fmaf(q2[0], k0, fmaf(q2[1], k1, fmaf(q2[2], k2, q2[3] * k3))));
        float d3 = warp_sum_32(fmaf(q3[0], k0, fmaf(q3[1], k1, fmaf(q3[2], k2, q3[3] * k3))));

        if (lane == 0) {
            row_scores[b] = (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) +
                             fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * kScale;
        }
    }
}

// =============================================================================
// Kernel 3b: Dynamic-pos 4-Pass 8-Bit GPU Radix Select -> Ascending Top-512 IDs
//   Grid: T, Block: 512 (1 CTA per query token; 0 B stack / 0 spill!)
// =============================================================================
__global__ void __launch_bounds__(512, 1) qsa_idx_radix_top512_dpos_kernel(
    const float* __restrict__ scores,             // [T, score_stride]
    std::int32_t* __restrict__ top_groups_out,    // [T, top_k_groups]
    std::int32_t* __restrict__ sel_counts_out,    // [T] (-1 = dense, else top_k_groups)
    int score_stride,
    int num_logical_pages,
    int top_k_groups,
    int T,
    int pos_offset_fallback,
    const int* __restrict__ d_pos) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tok >= T) return;

    const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset_fallback;
    const int pos      = base_pos + tok;
    const int num_blks = min((pos + 1) >> 2, min(score_stride, num_logical_pages * kIdxBlocksPerPage));

    if (num_blks <= top_k_groups) {
        if (tid == 0) sel_counts_out[tok] = -1;  // Dense attention covers all tokens [0..pos]
        return;
    }

    const float* row_scores = scores + static_cast<std::size_t>(tok) * static_cast<std::size_t>(score_stride);
    std::int32_t* row_out   = top_groups_out + static_cast<std::size_t>(tok) * static_cast<std::size_t>(top_k_groups);

    __shared__ unsigned hist[256];
    __shared__ unsigned warp_sums[16];
    __shared__ unsigned warp_excl[16];
    __shared__ unsigned sm_prefix;
    __shared__ unsigned sm_mask;
    __shared__ int      sm_remaining;
    __shared__ int      sm_block_total;

    if (tid == 0) {
        sm_prefix    = 0u;
        sm_mask      = 0u;
        sm_remaining = top_k_groups;
        sel_counts_out[tok] = top_k_groups;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int      shift  = 24 - pass * 8;
        const unsigned prefix = sm_prefix;
        const unsigned mask   = sm_mask;
        const int      rem    = sm_remaining;

        if (tid < 256) hist[tid] = 0u;
        __syncthreads();

        for (int g = tid; g < num_blks; g += 512) {
            const unsigned key = float_to_sortable_u32(row_scores[g]);
            if ((key & mask) == prefix) {
                const unsigned bucket = (key >> shift) & 0xFFu;
                atomicAdd(&hist[bucket], 1u);
            }
        }
        __syncthreads();

        unsigned orig = 0u, scan = 0u;
        if (tid < 256) {
            orig = hist[255 - tid];
            scan = orig;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned prev = __shfl_up_sync(kFullMask, scan, off);
                if (lane >= off) scan += prev;
            }
            if (lane == 31) warp_sums[warp] = scan;
        }
        __syncthreads();

        if (tid < 8) {
            const unsigned wo = warp_sums[tid];
            unsigned ws = wo;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const unsigned prev = __shfl_up_sync(0xFFu, ws, off);
                if (tid >= off) ws += prev;
            }
            warp_excl[tid] = ws - wo;
        }
        __syncthreads();

        if (tid < 256) {
            const unsigned incl = scan + warp_excl[warp];
            const unsigned excl = incl - orig;
            if (excl < static_cast<unsigned>(rem) && incl >= static_cast<unsigned>(rem)) {
                const unsigned b = static_cast<unsigned>(255 - tid);
                sm_prefix    = prefix | (b << shift);
                sm_mask      = mask | (0xFFu << shift);
                sm_remaining = rem - static_cast<int>(excl);
            }
        }
        __syncthreads();
    }

    const unsigned thresh = sm_prefix;
    const int need_eq     = sm_remaining;
    int eq_seen           = 0;
    int out_count         = 0;

    for (int base = 0; base < num_blks; base += 512) {
        const int g = base + tid;
        int is_gt   = 0;
        int is_eq   = 0;
        if (g < num_blks) {
            const unsigned key = float_to_sortable_u32(row_scores[g]);
            is_gt = (key > thresh) ? 1 : 0;
            is_eq = (key == thresh) ? 1 : 0;
        }

        int eq_scan = is_eq;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up_sync(kFullMask, eq_scan, off);
            if (lane >= off) eq_scan += prev;
        }
        if (lane == 31) warp_sums[warp] = static_cast<unsigned>(eq_scan);
        __syncthreads();
        if (tid < 16) {
            const unsigned wo = warp_sums[tid];
            unsigned ws = wo;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const unsigned prev = __shfl_up_sync(0xFFFFu, ws, off);
                if (tid >= off) ws += prev;
            }
            warp_excl[tid] = ws - wo;
            if (tid == 15) sm_block_total = static_cast<int>(ws);
        }
        __syncthreads();
        const int eq_rank        = eq_seen + static_cast<int>(warp_excl[warp]) + (eq_scan - is_eq);
        const int block_eq_total = sm_block_total;
        __syncthreads();

        const int take = (is_gt || (is_eq && (eq_rank < need_eq))) ? 1 : 0;

        int tk_scan = take;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up_sync(kFullMask, tk_scan, off);
            if (lane >= off) tk_scan += prev;
        }
        if (lane == 31) warp_sums[warp] = static_cast<unsigned>(tk_scan);
        __syncthreads();
        if (tid < 16) {
            const unsigned wo = warp_sums[tid];
            unsigned ws = wo;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const unsigned prev = __shfl_up_sync(0xFFFFu, ws, off);
                if (tid >= off) ws += prev;
            }
            warp_excl[tid] = ws - wo;
            if (tid == 15) sm_block_total = static_cast<int>(ws);
        }
        __syncthreads();
        const int out_pos        = out_count + static_cast<int>(warp_excl[warp]) + (tk_scan - take);
        const int block_tk_total = sm_block_total;
        if (take && out_pos < top_k_groups) {
            row_out[out_pos] = g;
        }
        eq_seen   += block_eq_total;
        out_count += block_tk_total;
        __syncthreads();

        if (out_count >= top_k_groups) break;
    }
}

// =============================================================================
// Kernel 4a: Split-K Sparse Paged QSA Decode Attention Stage 1 (T=1..4, 0 spill!)
//   Grid: (div_up(T * 16, 4), kQsaSparseSplitK, 1), Block: 128 (4 warps/CTA)
// =============================================================================
__global__ void __launch_bounds__(128, 4) qsa_sparse_paged_attend_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,               // [T, 16, 256] BF16
    qwen4::paged_kv::PagedKvLayerDeviceView kv,
    const std::int32_t* __restrict__ d_block_table,
    int num_logical_pages,
    const std::int32_t* __restrict__ d_top_groups,     // [T, top_k_groups]
    const std::int32_t* __restrict__ d_sel_counts,     // [T] (-1 = dense)
    int top_k_groups,
    float* __restrict__ partial_m,                     // [T, 16, kQsaSparseSplitK]
    float* __restrict__ partial_l,                     // [T, 16, kQsaSparseSplitK]
    float* __restrict__ partial_o,                     // [T, 16, kQsaSparseSplitK, 256]
    int T,
    int pos_offset_fallback,
    const int* __restrict__ d_pos) {
    const int warp_g = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int sk     = static_cast<int>(blockIdx.y);
    if (warp_g >= T * 16 || sk >= kQsaSparseSplitK) return;

    const int tok      = warp_g >> 4;
    const int hq       = warp_g & 15;
    const int hkv      = hq >> 3;
    const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset_fallback;
    const int pos      = base_pos + tok;
    const int kv_len   = pos + 1;
    const int sel_cnt  = d_sel_counts[tok];

    const int tail_start  = kv_len & ~3;
    const int tail_len    = kv_len - tail_start;
    const int total_items = (sel_cnt < 0) ? kv_len : (sel_cnt * kIdxCompressRatio + tail_len);

    const int u_start = (total_items * sk) / kQsaSparseSplitK;
    const int u_end   = (total_items * (sk + 1)) / kQsaSparseSplitK;
    const std::size_t ml_idx = (static_cast<std::size_t>(tok) * 16u + static_cast<std::size_t>(hq)) *
                                   static_cast<std::size_t>(kQsaSparseSplitK) + static_cast<std::size_t>(sk);

    if (u_start >= u_end || kv_len <= 0) {
        if (lane == 0) {
            partial_m[ml_idx] = -1.0e30f;
            partial_l[ml_idx] = 0.0f;
        }
        return;
    }

    // Load 8 contiguous Q dims per lane ([lane*8 .. lane*8 + 7])
    const std::size_t q_off = (static_cast<std::size_t>(tok) * 16u + static_cast<std::size_t>(hq)) * 256u +
                              static_cast<std::size_t>(lane) * 8u;
    const uint4 qraw = *reinterpret_cast<const uint4*>(q + q_off);
    __nv_bfloat162 qh0, qh1, qh2, qh3;
    std::memcpy(&qh0, &qraw.x, sizeof(qh0)); std::memcpy(&qh1, &qraw.y, sizeof(qh1));
    std::memcpy(&qh2, &qraw.z, sizeof(qh2)); std::memcpy(&qh3, &qraw.w, sizeof(qh3));
    const float2 qf0 = __bfloat1622float2(qh0), qf1 = __bfloat1622float2(qh1);
    const float2 qf2 = __bfloat1622float2(qh2), qf3 = __bfloat1622float2(qh3);

    const std::int32_t* tok_groups = d_top_groups + static_cast<std::size_t>(tok) * static_cast<std::size_t>(top_k_groups);
    const int sparse_tokens        = (sel_cnt > 0) ? (sel_cnt * kIdxCompressRatio) : 0;

    float m_run = -1.0e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)

    for (int u = u_start; u < u_end; ++u) {
        int kp = u;
        if (sel_cnt >= 0) {
            if (u < sparse_tokens) {
                const int grp = tok_groups[u >> 2];
                kp = (grp << 2) + (u & 3);
            } else {
                kp = tail_start + (u - sparse_tokens);
            }
        }
        const int lp   = kp >> 4;
        const int slot = kp & 15;
        if (lp < 0 || lp >= num_logical_pages) continue;
        const int pid = d_block_table[lp];
        if (pid < 0 || pid >= (kv.num_gpu_pages + kv.num_host_pages)) continue;

        float kv_k[8];
        qwen4::paged_kv::paged_kv_load_vec8_f32(kv, /*is_value=*/false, pid, slot, hkv, lane, kv_k);
        const float dot = fmaf(qf0.x, kv_k[0], fmaf(qf0.y, kv_k[1],
                          fmaf(qf1.x, kv_k[2], fmaf(qf1.y, kv_k[3],
                          fmaf(qf2.x, kv_k[4], fmaf(qf2.y, kv_k[5],
                          fmaf(qf3.x, kv_k[6], qf3.y * kv_k[7])))))));
        const float score = warp_sum_32(dot) * kScale;

        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float p     = __expf(score - m_new);
        l_run = fmaf(l_run, alpha, p);
        m_run = m_new;

        float kv_v[8];
        qwen4::paged_kv::paged_kv_load_vec8_f32(kv, /*is_value=*/true, pid, slot, hkv, lane, kv_v);
        o0 = fmaf(o0, alpha, p * kv_v[0]); o1 = fmaf(o1, alpha, p * kv_v[1]);
        o2 = fmaf(o2, alpha, p * kv_v[2]); o3 = fmaf(o3, alpha, p * kv_v[3]);
        o4 = fmaf(o4, alpha, p * kv_v[4]); o5 = fmaf(o5, alpha, p * kv_v[5]);
        o6 = fmaf(o6, alpha, p * kv_v[6]); o7 = fmaf(o7, alpha, p * kv_v[7]);
    }

    if (lane == 0) {
        partial_m[ml_idx] = m_run;
        partial_l[ml_idx] = l_run;
    }
    float* po = partial_o + ml_idx * 256u + static_cast<std::size_t>(lane) * 8u;
    *reinterpret_cast<float4*>(po + 0) = make_float4(o0, o1, o2, o3);
    *reinterpret_cast<float4*>(po + 4) = make_float4(o4, o5, o6, o7);
}

// =============================================================================
// Kernel 4b: Split-K Sparse Paged QSA Reduce Stage 2 (1 CTA per (tok, hq), 128 threads)
// =============================================================================
__global__ void __launch_bounds__(128, 4) qsa_sparse_paged_reduce_splitk_kernel(
    const float* __restrict__ partial_m,   // [T, 16, kQsaSparseSplitK]
    const float* __restrict__ partial_l,   // [T, 16, kQsaSparseSplitK]
    const float* __restrict__ partial_o,   // [T, 16, kQsaSparseSplitK, 256]
    __nv_bfloat16* __restrict__ out,       // [T, 16, 256]
    int T) {
    const int head_g = static_cast<int>(blockIdx.x);
    if (head_g >= T * 16) return;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ float sm_alpha[kQsaSparseSplitK];
    __shared__ float sm_inv_l;

    if (tid < kQsaSparseSplitK) {
        const std::size_t base_ml = static_cast<std::size_t>(head_g) * static_cast<std::size_t>(kQsaSparseSplitK);
        const float m_val = partial_m[base_ml + tid];
        const float l_val = partial_l[base_ml + tid];
        float m_max = m_val;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            m_max = fmaxf(m_max, __shfl_xor_sync(0x0000FFFFu, m_max, off));
        }
        const float a = (l_val > 0.0f) ? __expf(m_val - m_max) : 0.0f;
        sm_alpha[tid] = a;
        float l_sum = l_val * a;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            l_sum += __shfl_xor_sync(0x0000FFFFu, l_sum, off);
        }
        if (tid == 0) sm_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    __syncthreads();

    const float inv_l = sm_inv_l;
    const float* po_base = partial_o + static_cast<std::size_t>(head_g) * static_cast<std::size_t>(kQsaSparseSplitK) * 256u;
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int s = 0; s < kQsaSparseSplitK; ++s) {
        const float a = sm_alpha[s];
        if (a > 0.0f) {
            const float* ps = po_base + static_cast<std::size_t>(s) * 256u;
            acc0 = fmaf(ps[tid],       a, acc0);
            acc1 = fmaf(ps[tid + 128], a, acc1);
        }
    }
    __nv_bfloat16* dst = out + static_cast<std::size_t>(head_g) * 256u;
    dst[tid]       = __float2bfloat16_rn(acc0 * inv_l);
    dst[tid + 128] = __float2bfloat16_rn(acc1 * inv_l);
}

// =============================================================================
// Kernel 5: Chunked-Prefill Sparse Paged QSA Attention (1 warp per (tok, hq))
//   Grid: div_up(sub_T * 16, 4), Block: 128 (4 warps/CTA, 0 B stack / 0 spill!)
// =============================================================================
__global__ void __launch_bounds__(128, 4) qsa_sparse_paged_prefill_kernel(
    const __nv_bfloat16* __restrict__ q,               // [sub_T, 16, 256]
    qwen4::paged_kv::PagedKvLayerDeviceView kv,
    const std::int32_t* __restrict__ d_block_table,
    int num_logical_pages,
    const std::int32_t* __restrict__ d_top_groups,     // [sub_T, top_k_groups]
    const std::int32_t* __restrict__ d_sel_counts,     // [sub_T] (-1 = dense)
    int top_k_groups,
    __nv_bfloat16* __restrict__ out,                   // [sub_T, 16, 256]
    int sub_T,
    int pos_offset) {
    const int warp_g = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    if (warp_g >= sub_T * 16) return;

    const int tok         = warp_g >> 4;
    const int hq          = warp_g & 15;
    const int hkv         = hq >> 3;
    const int pos         = pos_offset + tok;
    const int kv_len      = pos + 1;
    const int sel_cnt     = d_sel_counts[tok];
    const int tail_start  = kv_len & ~3;
    const int tail_len    = kv_len - tail_start;
    const int total_items = (sel_cnt < 0) ? kv_len : (sel_cnt * kIdxCompressRatio + tail_len);

    const std::size_t q_off = (static_cast<std::size_t>(tok) * 16u + static_cast<std::size_t>(hq)) * 256u +
                              static_cast<std::size_t>(lane) * 8u;
    const uint4 qraw = *reinterpret_cast<const uint4*>(q + q_off);
    __nv_bfloat162 qh0, qh1, qh2, qh3;
    std::memcpy(&qh0, &qraw.x, sizeof(qh0)); std::memcpy(&qh1, &qraw.y, sizeof(qh1));
    std::memcpy(&qh2, &qraw.z, sizeof(qh2)); std::memcpy(&qh3, &qraw.w, sizeof(qh3));
    const float2 qf0 = __bfloat1622float2(qh0), qf1 = __bfloat1622float2(qh1);
    const float2 qf2 = __bfloat1622float2(qh2), qf3 = __bfloat1622float2(qh3);

    const std::int32_t* tok_groups = d_top_groups + static_cast<std::size_t>(tok) * static_cast<std::size_t>(top_k_groups);
    const int sparse_tokens        = (sel_cnt > 0) ? (sel_cnt * kIdxCompressRatio) : 0;

    float m_run = -1.0e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    constexpr float kScale = 0.0625f;

    for (int u = 0; u < total_items; ++u) {
        int kp = u;
        if (sel_cnt >= 0) {
            if (u < sparse_tokens) {
                const int grp = tok_groups[u >> 2];
                kp = (grp << 2) + (u & 3);
            } else {
                kp = tail_start + (u - sparse_tokens);
            }
        }
        const int lp   = kp >> 4;
        const int slot = kp & 15;
        if (lp < 0 || lp >= num_logical_pages) continue;
        const int pid = d_block_table[lp];
        if (pid < 0 || pid >= (kv.num_gpu_pages + kv.num_host_pages)) continue;

        float kv_k[8];
        qwen4::paged_kv::paged_kv_load_vec8_f32(kv, /*is_value=*/false, pid, slot, hkv, lane, kv_k);
        const float dot = fmaf(qf0.x, kv_k[0], fmaf(qf0.y, kv_k[1],
                          fmaf(qf1.x, kv_k[2], fmaf(qf1.y, kv_k[3],
                          fmaf(qf2.x, kv_k[4], fmaf(qf2.y, kv_k[5],
                          fmaf(qf3.x, kv_k[6], qf3.y * kv_k[7])))))));
        const float score = warp_sum_32(dot) * kScale;

        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float p     = __expf(score - m_new);
        l_run = fmaf(l_run, alpha, p);
        m_run = m_new;

        float kv_v[8];
        qwen4::paged_kv::paged_kv_load_vec8_f32(kv, /*is_value=*/true, pid, slot, hkv, lane, kv_v);
        o0 = fmaf(o0, alpha, p * kv_v[0]); o1 = fmaf(o1, alpha, p * kv_v[1]);
        o2 = fmaf(o2, alpha, p * kv_v[2]); o3 = fmaf(o3, alpha, p * kv_v[3]);
        o4 = fmaf(o4, alpha, p * kv_v[4]); o5 = fmaf(o5, alpha, p * kv_v[5]);
        o6 = fmaf(o6, alpha, p * kv_v[6]); o7 = fmaf(o7, alpha, p * kv_v[7]);
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    const __nv_bfloat162 oh0 = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    const __nv_bfloat162 oh1 = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
    const __nv_bfloat162 oh2 = __floats2bfloat162_rn(o4 * inv_l, o5 * inv_l);
    const __nv_bfloat162 oh3 = __floats2bfloat162_rn(o6 * inv_l, o7 * inv_l);
    uint4 out_raw;
    std::memcpy(&out_raw.x, &oh0, sizeof(oh0));
    std::memcpy(&out_raw.y, &oh1, sizeof(oh1));
    std::memcpy(&out_raw.z, &oh2, sizeof(oh2));
    std::memcpy(&out_raw.w, &oh3, sizeof(oh3));
    *reinterpret_cast<uint4*>(out + q_off) = out_raw;
}

// =============================================================================
// Kernel 6: 0-Bit-Diff Speculative Rollback for Multi-Layer Indexer Raw-K Tail
//   Grid: num_qsa_layers, Block: 128 (1 thread per dim d = 0..127, 0 spill!)
// =============================================================================
__global__ void __launch_bounds__(128, 4) qsa_idx_tail_rewind_replay_kernel(
    const __nv_bfloat16* __restrict__ d_snap_tail_k,  // [num_qsa, 3, 128]
    const __nv_bfloat16* __restrict__ d_k_tape_t3,    // [num_qsa, 3, 128]
    __nv_bfloat16* __restrict__ d_live_tail_k,        // [num_qsa, 3, 128]
    int num_qsa_layers,
    int base_pos,
    int n_keep) {
    const int layer = static_cast<int>(blockIdx.x);
    const int d     = static_cast<int>(threadIdx.x);
    if (layer >= num_qsa_layers || d >= kIdxHeadDim) return;

    const std::size_t l_off = static_cast<std::size_t>(layer) * 3u * 128u;
    const __nv_bfloat16* snap = d_snap_tail_k + l_off;
    const __nv_bfloat16* tape = d_k_tape_t3   + l_off;
    __nv_bfloat16*       live = d_live_tail_k + l_off;

    __nv_bfloat16 t0 = snap[0 * 128 + d];
    __nv_bfloat16 t1 = snap[1 * 128 + d];
    __nv_bfloat16 t2 = snap[2 * 128 + d];

    const int end_pos    = base_pos + n_keep;
    const int new_rem    = end_pos & 3;
    const int tail_start = end_pos - new_rem;

    if (new_rem > 0 && (tail_start + 0) >= base_pos) {
        t0 = tape[static_cast<std::size_t>(tail_start + 0 - base_pos) * 128u + d];
    }
    if (new_rem > 1 && (tail_start + 1) >= base_pos) {
        t1 = tape[static_cast<std::size_t>(tail_start + 1 - base_pos) * 128u + d];
    }
    if (new_rem > 2 && (tail_start + 2) >= base_pos) {
        t2 = tape[static_cast<std::size_t>(tail_start + 2 - base_pos) * 128u + d];
    }
    live[0 * 128 + d] = t0;
    live[1 * 128 + d] = t1;
    live[2 * 128 + d] = t2;
}

}  // namespace

// =============================================================================
// IndexerKPool & QsaIndexerWorkspace Implementation
// =============================================================================

cudaError_t IndexerKPool::allocate(int num_layers, int total_kv_pages, IndexerKFormat fmt) {
    release();
    if (num_layers <= 0 || total_kv_pages <= 0) {
        return cudaErrorInvalidValue;
    }
    num_qsa_layers = num_layers;
    total_pages    = total_kv_pages;
    format         = fmt;

    const std::size_t total_blocks = static_cast<std::size_t>(total_pages) * static_cast<std::size_t>(kIdxBlocksPerPage);
    const std::size_t blk_bytes    = (fmt == IndexerKFormat::BF16)
                                         ? (static_cast<std::size_t>(kIdxHeadDim) * sizeof(__nv_bfloat16))
                                         : static_cast<std::size_t>(kIdxHeadDim);
    const std::size_t data_layer_b  = total_blocks * blk_bytes;
    const std::size_t scale_layer_b = (fmt == IndexerKFormat::FP8_E4M3) ? (total_blocks * sizeof(float)) : 0u;

    std::size_t off = 0u;
    for (int l = 0; l < num_qsa_layers; ++l) {
        off = align_up_256(off) + data_layer_b;
        if (scale_layer_b > 0u) off = align_up_256(off) + scale_layer_b;
    }
    gpu_bytes = align_up_256(off);

    cudaError_t err = cudaMalloc(&d_arena, gpu_bytes);
    if (err != cudaSuccess) { release(); return err; }
    err = cudaMemset(d_arena, 0, gpu_bytes);
    if (err != cudaSuccess) { release(); return err; }

    layers.resize(static_cast<std::size_t>(num_qsa_layers));
    off = 0u;
    auto slice = [&](std::size_t b) -> void* {
        if (b == 0u) return nullptr;
        off = align_up_256(off);
        void* p = static_cast<std::uint8_t*>(d_arena) + off;
        off += b;
        return p;
    };
    for (int l = 0; l < num_qsa_layers; ++l) {
        auto& lv = layers[static_cast<std::size_t>(l)];
        lv = IndexerKLayerDeviceView{};
        lv.d_k_data    = static_cast<std::uint8_t*>(slice(data_layer_b));
        lv.d_k_scales  = static_cast<float*>(slice(scale_layer_b));
        lv.total_pages = total_pages;
        lv.format      = format;
    }
    return cudaSuccess;
}

void IndexerKPool::release() {
    if (d_arena != nullptr) {
        cudaFree(d_arena);
        d_arena = nullptr;
    }
    gpu_bytes   = 0u;
    total_pages = 0;
    layers.clear();
}

cudaError_t IndexerKPool::copy_page_all_layers(
    std::int32_t src_pid,
    std::int32_t dst_pid,
    cudaStream_t stream) const {
    if (src_pid < 0 || src_pid >= total_pages || dst_pid < 0 || dst_pid >= total_pages) {
        return cudaErrorInvalidValue;
    }
    if (src_pid == dst_pid) return cudaSuccess;

    const std::size_t page_data_b = static_cast<std::size_t>(kIdxBlocksPerPage) *
                                    ((format == IndexerKFormat::BF16)
                                         ? (static_cast<std::size_t>(kIdxHeadDim) * sizeof(__nv_bfloat16))
                                         : static_cast<std::size_t>(kIdxHeadDim));
    const std::size_t page_scale_b = (format == IndexerKFormat::FP8_E4M3)
                                         ? (static_cast<std::size_t>(kIdxBlocksPerPage) * sizeof(float))
                                         : 0u;
    for (int l = 0; l < num_qsa_layers; ++l) {
        const auto& lv = layers[static_cast<std::size_t>(l)];
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            lv.block_data_ptr(dst_pid, 0), lv.block_data_ptr(src_pid, 0),
            page_data_b, cudaMemcpyDeviceToDevice, stream));
        if (page_scale_b > 0u) {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                lv.block_scale_ptr(dst_pid, 0), lv.block_scale_ptr(src_pid, 0),
                page_scale_b, cudaMemcpyDeviceToDevice, stream));
        }
    }
    return cudaSuccess;
}

cudaError_t QsaIndexerWorkspace::allocate(int max_compressed_blocks, int sub_tokens, int top_k) {
    release();
    if (max_compressed_blocks <= 0 || sub_tokens <= 0 || top_k <= 0) {
        return cudaErrorInvalidValue;
    }
    max_blocks     = max_compressed_blocks;
    max_sub_tokens = sub_tokens;
    top_k_groups   = top_k;

    const std::size_t scores_b = static_cast<std::size_t>(max_sub_tokens) *
                                 static_cast<std::size_t>(max_blocks) * sizeof(float);
    const std::size_t top_b    = static_cast<std::size_t>(max_sub_tokens) *
                                 static_cast<std::size_t>(top_k_groups) * sizeof(std::int32_t);
    const std::size_t cnt_b    = static_cast<std::size_t>(max_sub_tokens) * sizeof(std::int32_t);
    const std::size_t sk_m_b   = 4u * 16u * static_cast<std::size_t>(kQsaSparseSplitK) * sizeof(float);
    const std::size_t sk_o_b   = 4u * 16u * static_cast<std::size_t>(kQsaSparseSplitK) * 256u * sizeof(float);

    std::size_t off = 0u;
    auto add = [&](std::size_t b) { off = align_up_256(off) + b; };
    add(scores_b);
    add(top_b);
    add(cnt_b);
    add(sk_m_b);
    add(sk_m_b);
    add(sk_o_b);
    device_bytes = align_up_256(off);

    cudaError_t err = cudaMalloc(&d_buf, device_bytes);
    if (err != cudaSuccess) { release(); return err; }
    err = cudaMemset(d_buf, 0, device_bytes);
    if (err != cudaSuccess) { release(); return err; }

    off = 0u;
    auto slice = [&](std::size_t b) -> void* {
        off = align_up_256(off);
        void* p = static_cast<std::uint8_t*>(d_buf) + off;
        off += b;
        return p;
    };
    d_scores     = static_cast<float*>(slice(scores_b));
    d_top_groups = static_cast<std::int32_t*>(slice(top_b));
    d_sel_counts = static_cast<std::int32_t*>(slice(cnt_b));
    d_splitk_m   = static_cast<float*>(slice(sk_m_b));
    d_splitk_l   = static_cast<float*>(slice(sk_m_b));
    d_splitk_o   = static_cast<float*>(slice(sk_o_b));
    return cudaSuccess;
}

cudaError_t QsaIndexerWorkspace::ensure_blocks(int required_blocks) {
    if (required_blocks <= max_blocks) return cudaSuccess;
    int new_blocks = (max_blocks > 0) ? max_blocks : 4096;
    while (new_blocks < required_blocks) new_blocks *= 2;
    return allocate(new_blocks, max_sub_tokens, top_k_groups);
}

void QsaIndexerWorkspace::release() {
    if (d_buf != nullptr) {
        cudaFree(d_buf);
        d_buf = nullptr;
    }
    d_scores     = nullptr;
    d_top_groups = nullptr;
    d_sel_counts = nullptr;
    d_splitk_m   = nullptr;
    d_splitk_l   = nullptr;
    d_splitk_o   = nullptr;
    max_blocks   = 0;
    device_bytes = 0u;
}

// =============================================================================
// Public Launch Wrappers
// =============================================================================

cudaError_t qsa_indexer_prepare_and_append(
    const __nv_bfloat16* q_idx_raw,
    const __nv_bfloat16* k_idx_raw,
    const float* q_norm_w,
    const float* k_norm_w,
    __nv_bfloat16* q_idx_out,
    __nv_bfloat16* d_tail_k,
    const IndexerKLayerDeviceView& idx_k,
    const std::int32_t* d_block_table,
    int num_logical_pages,
    int T,
    int pos_offset_fallback,
    const int* d_pos,
    float eps,
    double rope_theta,
    cudaStream_t stream) {
    if (k_idx_raw == nullptr || k_norm_w == nullptr || d_tail_k == nullptr ||
        !idx_k.valid() || d_block_table == nullptr || num_logical_pages <= 0 || T <= 0) {
        return cudaErrorInvalidValue;
    }

    if (q_idx_raw != nullptr && q_norm_w != nullptr && q_idx_out != nullptr) {
        qsa_idx_prepare_q_kernel<<<dim3(T, kIdxHeads, 1), 32, 0, stream>>>(
            q_idx_raw, q_norm_w, q_idx_out, T, pos_offset_fallback, d_pos, eps, rope_theta);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    const int max_cand_blocks = (T + 3) / 4 + 1;
    qsa_idx_compress_append_k_kernel<<<max_cand_blocks, 32, 0, stream>>>(
        k_idx_raw, k_norm_w, d_tail_k, idx_k, d_block_table, num_logical_pages,
        T, pos_offset_fallback, d_pos, eps, rope_theta);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    qsa_idx_update_tail_kernel<<<1, 128, 0, stream>>>(
        k_idx_raw, d_tail_k, T, pos_offset_fallback, d_pos);
    return cudaGetLastError();
}

cudaError_t qsa_indexer_select_top512(
    const __nv_bfloat16* q_idx,
    const IndexerKLayerDeviceView& idx_k,
    const std::int32_t* d_block_table,
    int num_logical_pages,
    int T,
    int pos_offset_fallback,
    const int* d_pos,
    QsaIndexerWorkspace& ws,
    cudaStream_t stream) {
    if (q_idx == nullptr || !idx_k.valid() || d_block_table == nullptr ||
        num_logical_pages <= 0 || T <= 0 || T > ws.max_sub_tokens || ws.d_buf == nullptr) {
        return cudaErrorInvalidValue;
    }

    // Score compressed blocks across fixed 32 CTAs/token (128 warps/token) -> Graph-safe!
    const int score_ctas = 32;
    qsa_idx_score_paged_kernel<<<dim3(score_ctas, T, 1), 128, 0, stream>>>(
        q_idx, idx_k, d_block_table, num_logical_pages,
        ws.d_scores, ws.max_blocks, ws.top_k_groups,
        T, pos_offset_fallback, d_pos);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    qsa_idx_radix_top512_dpos_kernel<<<T, 512, 0, stream>>>(
        ws.d_scores, ws.d_top_groups, ws.d_sel_counts,
        ws.max_blocks, num_logical_pages, ws.top_k_groups,
        T, pos_offset_fallback, d_pos);
    return cudaGetLastError();
}

cudaError_t qsa_sparse_attend_paged_decode(
    const __nv_bfloat16* q,
    const qwen4::paged_kv::PagedKvLayerDeviceView& kv,
    const std::int32_t* d_block_table,
    int num_logical_pages,
    const QsaIndexerWorkspace& ws,
    __nv_bfloat16* out,
    int T,
    int pos_offset_fallback,
    const int* d_pos,
    cudaStream_t stream) {
    if (q == nullptr || out == nullptr || !kv.valid() || d_block_table == nullptr ||
        num_logical_pages <= 0 || T <= 0 || T > 4 || ws.d_buf == nullptr) {
        return cudaErrorInvalidValue;
    }

    const int head_ctas = qwen4::div_up(T * 16, 4);
    qsa_sparse_paged_attend_splitk_kernel<<<dim3(head_ctas, kQsaSparseSplitK, 1), 128, 0, stream>>>(
        q, kv, d_block_table, num_logical_pages,
        ws.d_top_groups, ws.d_sel_counts, ws.top_k_groups,
        ws.d_splitk_m, ws.d_splitk_l, ws.d_splitk_o,
        T, pos_offset_fallback, d_pos);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    qsa_sparse_paged_reduce_splitk_kernel<<<T * 16, 128, 0, stream>>>(
        ws.d_splitk_m, ws.d_splitk_l, ws.d_splitk_o, out, T);
    return cudaGetLastError();
}

cudaError_t qsa_sparse_attend_paged_prefill(
    const __nv_bfloat16* q,
    const __nv_bfloat16* q_idx,
    const qwen4::paged_kv::PagedKvLayerDeviceView& kv,
    const IndexerKLayerDeviceView& idx_k,
    const std::int32_t* d_block_table,
    int num_logical_pages,
    QsaIndexerWorkspace& ws,
    __nv_bfloat16* out,
    int T,
    int pos_offset,
    cudaStream_t stream) {
    if (q == nullptr || q_idx == nullptr || out == nullptr || !kv.valid() || !idx_k.valid() ||
        d_block_table == nullptr || num_logical_pages <= 0 || T <= 0 || pos_offset < 0 ||
        ws.d_buf == nullptr) {
        return cudaErrorInvalidValue;
    }

    const int needed_blocks = (pos_offset + T) >> 2;
    if (needed_blocks > ws.max_blocks) {
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
        CUDA_RETURN_IF_ERROR(ws.ensure_blocks(needed_blocks));
    }

    int done = 0;
    while (done < T) {
        const int cur = std::min(ws.max_sub_tokens, T - done);
        const __nv_bfloat16* q_sub     = q     + static_cast<std::size_t>(done) * 4096u;
        const __nv_bfloat16* q_idx_sub = q_idx + static_cast<std::size_t>(done) * 512u;
        __nv_bfloat16*       out_sub   = out   + static_cast<std::size_t>(done) * 4096u;

        CUDA_RETURN_IF_ERROR(qsa_indexer_select_top512(
            q_idx_sub, idx_k, d_block_table, num_logical_pages,
            cur, pos_offset + done, /*d_pos=*/nullptr, ws, stream));

        const int grid_x = qwen4::div_up(cur * 16, 4);
        qsa_sparse_paged_prefill_kernel<<<grid_x, 128, 0, stream>>>(
            q_sub, kv, d_block_table, num_logical_pages,
            ws.d_top_groups, ws.d_sel_counts, ws.top_k_groups,
            out_sub, cur, pos_offset + done);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());

        done += cur;
    }
    return cudaSuccess;
}

cudaError_t qsa_indexer_tail_rewind_replay(
    const __nv_bfloat16* d_snap_tail_k,
    const __nv_bfloat16* d_k_tape_t3,
    __nv_bfloat16* d_live_tail_k,
    int num_qsa_layers,
    int base_pos,
    int n_keep,
    cudaStream_t stream) {
    if (d_snap_tail_k == nullptr || d_k_tape_t3 == nullptr || d_live_tail_k == nullptr ||
        num_qsa_layers <= 0 || base_pos < 0 || n_keep < 0 || n_keep > 3) {
        return cudaErrorInvalidValue;
    }
    qsa_idx_tail_rewind_replay_kernel<<<num_qsa_layers, 128, 0, stream>>>(
        d_snap_tail_k, d_k_tape_t3, d_live_tail_k, num_qsa_layers, base_pos, n_keep);
    return cudaGetLastError();
}

}  // namespace qwen4::qsa_idx
