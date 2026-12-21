#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/sequence.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace qwen4::seq {
namespace {

constexpr unsigned kFullMask = 0xFFFFFFFFu;
constexpr int kQsaD          = kQsaHeadDim;         // 256
constexpr int kIdxD          = kQsaIndexerHeadDim;  // 128

// ---------------------------------------------------------------------------
// Low-level PTX & Type-Safe Helpers (sm_120a, 0 stack / 0 spill)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float2 unpack_bf16x2_u32(unsigned u) {
    __nv_bfloat162 h2;
    std::memcpy(&h2, &u, sizeof(h2));
    return __bfloat1622float2(h2);
}

__device__ __forceinline__ unsigned pack_bf16x2_u32(float lo, float hi) {
    const __nv_bfloat162 h2 = __floats2bfloat162_rn(lo, hi);
    unsigned u              = 0;
    std::memcpy(&u, &h2, sizeof(u));
    return u;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ unsigned float_to_sortable_u32(float x) {
    // Canonicalize -0.0f -> +0.0f so zero ties compare identically
    if (x == 0.0f) x = 0.0f;
    const unsigned u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ unsigned smem_u32(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16_zfill(void* smem_dst, const void* gmem_src, int src_bytes) {
    const unsigned dst = smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_t(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                              unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16_f32acc(
    float& c0, float& c1, float& c2, float& c3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Bank-conflict-free XOR swizzle for 16-byte (8 BF16) chunks in D = 256 SMEM rows.
__device__ __forceinline__ int swizzle256(int row, int col) {
    return row * kQsaD + (col ^ ((row & 7) << 3));
}

// =============================================================================
// 3.4 QSA Indexer — 4-Token Mean Compress + Multi-Head Scoring + GPU Top-512
// =============================================================================

// 3.4a: 4-token mean pooling (128-bit uint4 = 8 BF16s/thread; 16 threads per D_idx=128 group)
__global__ void __launch_bounds__(128, 4) qsa_indexer_compress_keys_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    __nv_bfloat16* __restrict__ k_pooled,
    int num_groups,
    int D_idx) {
    const int vecs_per_group = D_idx >> 3;  // 16 for D_idx = 128
    const int global_vec     = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int g              = global_vec / vecs_per_group;
    const int col            = (global_vec % vecs_per_group) << 3;
    if (g >= num_groups) return;

    const std::int64_t D64 = static_cast<std::int64_t>(D_idx);
    const std::int64_t b0  = (static_cast<std::int64_t>(g) * 4 + 0) * D64 + col;
    const std::int64_t b1  = (static_cast<std::int64_t>(g) * 4 + 1) * D64 + col;
    const std::int64_t b2  = (static_cast<std::int64_t>(g) * 4 + 2) * D64 + col;
    const std::int64_t b3  = (static_cast<std::int64_t>(g) * 4 + 3) * D64 + col;

    const uint4 u0 = *reinterpret_cast<const uint4*>(k_raw + b0);
    const uint4 u1 = *reinterpret_cast<const uint4*>(k_raw + b1);
    const uint4 u2 = *reinterpret_cast<const uint4*>(k_raw + b2);
    const uint4 u3 = *reinterpret_cast<const uint4*>(k_raw + b3);

    auto avg_pair = [](unsigned a, unsigned b, unsigned c, unsigned d) -> unsigned {
        const float2 f0 = unpack_bf16x2_u32(a);
        const float2 f1 = unpack_bf16x2_u32(b);
        const float2 f2 = unpack_bf16x2_u32(c);
        const float2 f3 = unpack_bf16x2_u32(d);
        return pack_bf16x2_u32(0.25f * (f0.x + f1.x + f2.x + f3.x),
                               0.25f * (f0.y + f1.y + f2.y + f3.y));
    };

    uint4 out_u;
    out_u.x = avg_pair(u0.x, u1.x, u2.x, u3.x);
    out_u.y = avg_pair(u0.y, u1.y, u2.y, u3.y);
    out_u.z = avg_pair(u0.z, u1.z, u2.z, u3.z);
    out_u.w = avg_pair(u0.w, u1.w, u2.w, u3.w);
    *reinterpret_cast<uint4*>(k_pooled + static_cast<std::int64_t>(g) * D64 + col) = out_u;
}

// 3.4b: 4-Head Indexer Scoring (1 warp per group; 4x key bandwidth reuse across H_idx = 4 queries!)
// score[g] = sum_{h=0..3} w[h] * ReLU((q_idx[h] . k_pooled[g]) * scale)
__global__ void __launch_bounds__(128, 4) qsa_indexer_score_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_pooled,
    const float* __restrict__ head_weights,
    float* __restrict__ scores_out,
    int num_groups,
    int H_idx,
    float scale) {
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp_local = static_cast<int>(threadIdx.x) >> 5;
    const int warps_blk  = static_cast<int>(blockDim.x) >> 5;
    const int warp_id    = static_cast<int>(blockIdx.x) * warps_blk + warp_local;
    const int num_warps  = static_cast<int>(gridDim.x) * warps_blk;
    const int col        = lane * 4;

    // Preload all 4 query heads into registers (16 FP32 regs/lane, zero SMEM needed!)
    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;

    auto load_q_head = [&](int h, float (&qr)[4], float& wr) {
        if (h < H_idx) {
            const uint2 qp  = *reinterpret_cast<const uint2*>(q_idx + h * kIdxD + col);
            const float2 lo = unpack_bf16x2_u32(qp.x);
            const float2 hi = unpack_bf16x2_u32(qp.y);
            qr[0] = lo.x * scale;
            qr[1] = lo.y * scale;
            qr[2] = hi.x * scale;
            qr[3] = hi.y * scale;
            wr    = (head_weights != nullptr) ? head_weights[h] : 1.0f;
        } else {
            wr = 0.0f;
        }
    };

    load_q_head(0, q0, w0);
    load_q_head(1, q1, w1);
    load_q_head(2, q2, w2);
    load_q_head(3, q3, w3);

    for (int g = warp_id; g < num_groups; g += num_warps) {
        const uint2 kp  = *reinterpret_cast<const uint2*>(k_pooled + static_cast<std::int64_t>(g) * kIdxD + col);
        const float2 lo = unpack_bf16x2_u32(kp.x);
        const float2 hi = unpack_bf16x2_u32(kp.y);
        const float k0 = lo.x, k1 = lo.y, k2 = hi.x, k3 = hi.y;

        float d0 = fmaf(q0[0], k0, fmaf(q0[1], k1, fmaf(q0[2], k2, q0[3] * k3)));
        float d1 = fmaf(q1[0], k0, fmaf(q1[1], k1, fmaf(q1[2], k2, q1[3] * k3)));
        float d2 = fmaf(q2[0], k0, fmaf(q2[1], k1, fmaf(q2[2], k2, q2[3] * k3)));
        float d3 = fmaf(q3[0], k0, fmaf(q3[1], k1, fmaf(q3[2], k2, q3[3] * k3)));

        d0 = warp_reduce_sum(d0);
        d1 = warp_reduce_sum(d1);
        d2 = warp_reduce_sum(d2);
        d3 = warp_reduce_sum(d3);

        if (lane == 0) {
            const float sc = w0 * fmaxf(0.0f, d0) + w1 * fmaxf(0.0f, d1) +
                             w2 * fmaxf(0.0f, d2) + w3 * fmaxf(0.0f, d3);
            scores_out[g] = sc;
        }
    }
}

// 3.4c: Exact Single-CTA Parallel 4-Pass 8-Bit GPU Radix Select -> Ascending Top-K Group IDs
// Zero host-device transfer, deterministic tie-breaking by lower group ID, 0 spill!
__global__ void __launch_bounds__(512, 1) qsa_indexer_top512_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ top_groups_out,
    int num_groups,
    int top_k) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (num_groups <= top_k) {
        for (int g = tid; g < num_groups; g += 512) {
            top_groups_out[g] = g;
        }
        return;
    }

    __shared__ unsigned hist[256];
    __shared__ unsigned warp_sums[16];
    __shared__ unsigned warp_excl[16];
    __shared__ unsigned sm_prefix;
    __shared__ unsigned sm_mask;
    __shared__ int sm_remaining;
    __shared__ int sm_block_total;

    if (tid == 0) {
        sm_prefix    = 0u;
        sm_mask      = 0u;
        sm_remaining = top_k;
    }
    __syncthreads();

    // 4 passes of 8-bit radix histogram (MSB -> LSB) to isolate exact 32-bit K-th largest key
    for (int pass = 0; pass < 4; ++pass) {
        const int shift       = 24 - pass * 8;
        const unsigned prefix = sm_prefix;
        const unsigned mask   = sm_mask;
        const int rem         = sm_remaining;

        if (tid < 256) {
            hist[tid] = 0u;
        }
        __syncthreads();

        for (int g = tid; g < num_groups; g += 512) {
            const unsigned key = float_to_sortable_u32(scores[g]);
            if ((key & mask) == prefix) {
                const unsigned bucket = (key >> shift) & 0xFFu;
                atomicAdd(&hist[bucket], 1u);
            }
        }
        __syncthreads();

        // Reverse inclusive prefix sum across buckets 255 -> 0 (threads 0..255 = 8 warps)
        unsigned orig = 0u, scan = 0u;
        if (tid < 256) {
            orig = hist[255 - tid];
            scan = orig;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned prev = __shfl_up_sync(kFullMask, scan, off);
                if (lane >= off) scan += prev;
            }
            if (lane == 31) {
                warp_sums[warp] = scan;
            }
        }
        __syncthreads();

        if (tid < 8) {
            const unsigned wo = warp_sums[tid];
            unsigned ws       = wo;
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
                sm_prefix        = prefix | (b << shift);
                sm_mask          = mask | (0xFFu << shift);
                sm_remaining     = rem - static_cast<int>(excl);
            }
        }
        __syncthreads();
    }

    // Parallel ascending-order extraction pass:
    // Emit all g with key > thresh, plus first `need_eq` groups with key == thresh.
    const unsigned thresh = sm_prefix;
    const int need_eq     = sm_remaining;
    int eq_seen           = 0;
    int out_count         = 0;

    for (int base = 0; base < num_groups; base += 512) {
        const int g = base + tid;
        int is_gt   = 0;
        int is_eq   = 0;
        if (g < num_groups) {
            const unsigned key = float_to_sortable_u32(scores[g]);
            is_gt              = (key > thresh) ? 1 : 0;
            is_eq              = (key == thresh) ? 1 : 0;
        }

        // Block-wide scan 1: rank of equal-to-threshold items (16 warps)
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
            unsigned ws       = wo;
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

        // Block-wide scan 2: output index of selected items (preserving ascending g!)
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
            unsigned ws       = wo;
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
        if (take && out_pos < top_k) {
            top_groups_out[out_pos] = g;
        }
        eq_seen += block_eq_total;
        out_count += block_tk_total;
        __syncthreads();

        if (out_count >= top_k) break;
    }
}

// =============================================================================
// 3.5 Partial RoPE (rotary_dim = 64 out of D = 256 -> touches ONLY 25% of DRAM!)
// Zero libdevice stack frame: inline 2^x (Horner + IEEE-754 exponent shift) +
// inline Cody-Waite mod 2*pi + hardware __sincosf (MUFU.SIN/COS, 0 B stack!).
// =============================================================================
__device__ __forceinline__ float fast_exact_exp2_neg(float x) {
    // Accurate to < 1 FP32 ULP for all x in [-120, 0] with 0 B stack frame.
    const float nf = rintf(x);
    const int n    = static_cast<int>(nf);
    const float u  = (x - nf) * 0.6931471805599453f;  // |u| <= 0.3466
    float p        = 1.0f / 720.0f;
    p              = fmaf(p, u, 1.0f / 120.0f);
    p              = fmaf(p, u, 1.0f / 24.0f);
    p              = fmaf(p, u, 1.0f / 6.0f);
    p              = fmaf(p, u, 0.5f);
    p              = fmaf(p, u, 1.0f);
    p              = fmaf(p, u, 1.0f);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &p, sizeof(bits));
    bits = static_cast<std::uint32_t>(static_cast<std::int32_t>(bits) + (n << 23));
    float res = 0.0f;
    std::memcpy(&res, &bits, sizeof(res));
    return res;
}

__global__ void __launch_bounds__(128, 4) qsa_partial_rope_inplace_kernel(
    __nv_bfloat16* __restrict__ x,
    int T,
    int H,
    int D,
    int half_rot,
    int pos_offset,
    float neg_log2_theta_step) {
    // 1 warp (32 lanes) handles 1 (t, h) slice when half_rot == 32 (rotary_dim == 64)!
    const int tid  = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int i    = tid % half_rot;
    const int head = (tid / half_rot) % H;
    const int t    = tid / (half_rot * H);
    if (t >= T) return;

    const float inv_freq = (i == 0) ? 1.0f : fast_exact_exp2_neg(static_cast<float>(i) * neg_log2_theta_step);
    // Inline Cody-Waite reduction mod 2*pi (0 B stack) -> hardware __sincosf on [-pi, pi]
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647692;
    const double ang_d         = static_cast<double>(pos_offset + t) * static_cast<double>(inv_freq);
    const float ang_r          = static_cast<float>(ang_d - rint(ang_d * kInvTwoPi) * kTwoPi);
    float s_val, c_val;
    __sincosf(ang_r, &s_val, &c_val);

    const std::int64_t base = (static_cast<std::int64_t>(t) * H + head) * D;
    const float x0          = __bfloat162float(x[base + i]);
    const float x1          = __bfloat162float(x[base + i + half_rot]);
    x[base + i]             = __float2bfloat16_rn(x0 * c_val - x1 * s_val);
    x[base + i + half_rot]  = __float2bfloat16_rn(x0 * s_val + x1 * c_val);
}

// =============================================================================
// P2-4: Fused QSA Decode Partial RoPE(Q) + Partial RoPE(K) + KV Cache Append
// =============================================================================
// Grid = H_q + 2 * H_kv (20 CTAs for H_q=16, H_kv=2), Block = 32 threads (1 warp/CTA):
//   - CTAs [0 .. H_q-1]              : Partial RoPE on Q head h_q (in-place)
//   - CTAs [H_q .. H_q+H_kv-1]       : Partial RoPE on K head h_kv -> k_buf & k_cache[pos],
//                                      plus 128-bit uint4 copy of unrotated dims [rotary_dim..D-1]
//   - CTAs [H_q+H_kv .. H_q+2*H_kv-1]: 128-bit uint4 copy of V head h_kv -> v_cache[pos]
// Replaces 3 tiny sequential launches (4+1+1 CTAs) with 1 parallel 20-CTA launch, bit-exact!
__global__ void __launch_bounds__(32, 8) qsa_rope_qk_kv_append_fused_kernel(
    __nv_bfloat16* __restrict__ q_buf,
    __nv_bfloat16* __restrict__ k_buf,
    const __nv_bfloat16* __restrict__ v_buf,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int pos,
    int H_q,
    int H_kv,
    int D,
    int half_rot,
    float neg_log2_theta_step) {
    const int lane = static_cast<int>(threadIdx.x);
    const int blk  = static_cast<int>(blockIdx.x);

    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647692;

    if (blk < H_q) {
        const std::int64_t q_base = static_cast<std::int64_t>(blk) * D;
        for (int i = lane; i < half_rot; i += 32) {
            const float inv_freq = (i == 0) ? 1.0f : fast_exact_exp2_neg(static_cast<float>(i) * neg_log2_theta_step);
            const double ang_d   = static_cast<double>(pos) * static_cast<double>(inv_freq);
            const float ang_r    = static_cast<float>(ang_d - rint(ang_d * kInvTwoPi) * kTwoPi);
            float s_val, c_val;
            __sincosf(ang_r, &s_val, &c_val);

            const float x0            = __bfloat162float(q_buf[q_base + i]);
            const float x1            = __bfloat162float(q_buf[q_base + i + half_rot]);
            q_buf[q_base + i]            = __float2bfloat16_rn(x0 * c_val - x1 * s_val);
            q_buf[q_base + i + half_rot] = __float2bfloat16_rn(x0 * s_val + x1 * c_val);
        }
    } else if (blk < H_q + H_kv) {
        const int h_kv              = blk - H_q;
        const std::int64_t k_src    = static_cast<std::int64_t>(h_kv) * D;
        const std::int64_t k_dst    = (static_cast<std::int64_t>(pos) * H_kv + h_kv) * D;
        const int rotary_dim        = half_rot * 2;
        for (int i = lane; i < half_rot; i += 32) {
            const float inv_freq = (i == 0) ? 1.0f : fast_exact_exp2_neg(static_cast<float>(i) * neg_log2_theta_step);
            const double ang_d   = static_cast<double>(pos) * static_cast<double>(inv_freq);
            const float ang_r    = static_cast<float>(ang_d - rint(ang_d * kInvTwoPi) * kTwoPi);
            float s_val, c_val;
            __sincosf(ang_r, &s_val, &c_val);

            const float x0           = __bfloat162float(k_buf[k_src + i]);
            const float x1           = __bfloat162float(k_buf[k_src + i + half_rot]);
            const __nv_bfloat16 y0   = __float2bfloat16_rn(x0 * c_val - x1 * s_val);
            const __nv_bfloat16 y1   = __float2bfloat16_rn(x0 * s_val + x1 * c_val);
            k_buf[k_src + i]            = y0;
            k_buf[k_src + i + half_rot] = y1;
            k_cache[k_dst + i]            = y0;
            k_cache[k_dst + i + half_rot] = y1;
        }
        // Copy unrotated tail [rotary_dim .. D-1] via 128-bit uint4 (8 BF16s/lane)
        const int n_vec = D >> 3;
        for (int v = (rotary_dim >> 3) + lane; v < n_vec; v += 32) {
            const int col = v << 3;
            *reinterpret_cast<uint4*>(k_cache + k_dst + col) =
                *reinterpret_cast<const uint4*>(k_buf + k_src + col);
        }
    } else {
        const int h_kv           = blk - H_q - H_kv;
        const std::int64_t v_src = static_cast<std::int64_t>(h_kv) * D;
        const std::int64_t v_dst = (static_cast<std::int64_t>(pos) * H_kv + h_kv) * D;
        const int n_vec          = D >> 3;
        for (int v = lane; v < n_vec; v += 32) {
            const int col = v << 3;
            *reinterpret_cast<uint4*>(v_cache + v_dst + col) =
                *reinterpret_cast<const uint4*>(v_buf + v_src + col);
        }
    }
}

// =============================================================================
// 3.5A QSA Sparse FlashDecoding (GQA 8:1, D = 256, Online Softmax + Split-K)
// =============================================================================
// Design:
//   - Grid = (H_kv = 2, split_k = 18 or 36) -> 36 or 72 CTAs on 36 SMs (zero tail!)
//   - Block = 256 threads (8 warps = ALL 8 GQA query heads share ONE SMEM load of K & V!)
//   - Each lane owns 8 dims of D = 256 (q_reg[8], o_reg[8] -> ~38 regs/thread, 0 spill!)
//   - Double-buffered 16-token (4-group) cp.async pipeline in 32.1 KB SMEM!
//   - Rescales o_reg ONCE per 4-token group (4x fewer rescaling FMAs)!

inline std::size_t align_up_256(std::size_t n) {
    return (n + 255ULL) & ~255ULL;
}

struct DecodeSplitWorkspace {
    float* partial_o;  // [H_q, split_k, D]
    float* partial_m;  // [H_q, split_k]
    float* partial_l;  // [H_q, split_k]
    std::size_t total_bytes;
};

inline DecodeSplitWorkspace slice_decode_workspace(void* base, int H_q, int D, int split_k) {
    const std::size_t o_bytes  = align_up_256(static_cast<std::size_t>(H_q) * split_k * D * sizeof(float));
    const std::size_t ml_bytes = align_up_256(static_cast<std::size_t>(H_q) * split_k * sizeof(float));
    auto* ptr                  = static_cast<std::uint8_t*>(base);
    DecodeSplitWorkspace ws{};
    std::size_t off = 0;
    ws.partial_o    = reinterpret_cast<float*>(ptr + off);
    off += o_bytes;
    ws.partial_m = reinterpret_cast<float*>(ptr + off);
    off += ml_bytes;
    ws.partial_l = reinterpret_cast<float*>(ptr + off);
    off += ml_bytes;
    ws.total_bytes = off;
    return ws;
}

struct alignas(256) DecodeTcShared {
    __nv_bfloat16 k_buf[2][16 * kQsaD];  // 16 KB (swizzle256; k_buf[0] reused as 8 KB FP32 epilogue)
    __nv_bfloat16 v_buf[2][16 * kQsaD];  // 16 KB (swizzle256)
    float s_part[4][128];                // 2 KB (4 warps x 32 lanes x 4 floats)
    int tok_valid[2][16];                // 128 B
    float inv_l[8];                      // 32 B (DirectOut epilogue)
};

// P6 Stage-1 (Tensor Core HMMA.16816.F32.BF16, GQA=8, D=256, 4 warps = 128 threads/CTA, 2 CTAs/SM):
// Eliminates 160 SHFL.BFLY + 138 BF16-unpack + 34% short_scoreboard stall from SIMT Stage-1!
// When DirectOut=true (eff_split_k == 1), normalizes and writes BF16 directly to `out` (0 Stage-2 launch!).
template <bool DirectOut>
__global__ void __launch_bounds__(128, 2) qsa_sparse_decode_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ top_groups,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out,
    int num_selected_groups,
    int kv_valid_len,
    int H_kv,
    int split_k,
    float scale) {
    extern __shared__ __align__(256) unsigned char smem_raw[];
    DecodeTcShared& sm = *reinterpret_cast<DecodeTcShared*>(smem_raw);

    const int tid      = static_cast<int>(threadIdx.x);
    const int lane     = tid & 31;
    const int warp     = tid >> 5;  // 0..3 (each warp owns 64 contiguous dims of D=256)
    const int g_row    = lane >> 2; // 0..7
    const int t_col    = lane & 3;  // 0..3
    const int h_kv     = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int d_warp   = warp * 64;

    // Preload Q[8 heads, 64 dims] directly into MMA B-fragments (8 regs/lane, 0 SMEM!)
    unsigned q_frag[4][2];
    const __nv_bfloat16* q_head =
        q + static_cast<std::int64_t>(h_kv * 8 + g_row) * kQsaD + d_warp;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const __nv_bfloat16* qp = q_head + ks * 16;
        q_frag[ks][0] = *reinterpret_cast<const unsigned*>(qp + t_col * 2);
        q_frag[ks][1] = *reinterpret_cast<const unsigned*>(qp + 8 + t_col * 2);
    }

    float o_acc[4][4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m_0 = -1.0e30f, m_1 = -1.0e30f;
    float l_0 = 0.0f,     l_1 = 0.0f;

    const int g_begin   = (num_selected_groups * split_id) / split_k;
    const int g_end     = (num_selected_groups * (split_id + 1)) / split_k;
    const int num_tiles = (g_end - g_begin + 3) >> 2;

    auto issue_tile = [&](int tile_idx, int stage) {
        const int g_start = g_begin + tile_idx * 4;
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int vec_id  = tid + iter * 128;   // 0..511
            const int t_local = vec_id >> 5;        // 0..15
            const int v_col   = (vec_id & 31) << 3; // 0, 8, ..., 248
            const int g_idx   = g_start + (t_local >> 2);
            const int sub     = t_local & 3;
            int tok           = kv_valid_len;
            if (g_idx < g_end) {
                const int grp = (top_groups != nullptr) ? top_groups[g_idx] : g_idx;
                tok           = grp * 4 + sub;
            }
            const bool valid  = (tok < kv_valid_len);
            const int safe_t  = valid ? tok : 0;
            const std::int64_t kv_off =
                (static_cast<std::int64_t>(safe_t) * H_kv + h_kv) * kQsaD + v_col;
            const int sw_off = swizzle256(t_local, v_col);
            cp_async_16_zfill(sm.k_buf[stage] + sw_off, k_cache + kv_off, valid ? 16 : 0);
            cp_async_16_zfill(sm.v_buf[stage] + sw_off, v_cache + kv_off, valid ? 16 : 0);
            if (v_col == 0) {
                sm.tok_valid[stage][t_local] = valid ? 1 : 0;
            }
        }
    };

    if (num_tiles > 0) {
        issue_tile(0, 0);
        cp_async_commit();
    }

    const int kr      = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int kc_lane = (lane >> 4) * 8;
    const int vr      = (lane & 7) + (lane >> 4) * 8;
    const int vc_lane = ((lane >> 3) & 1) * 8;
    const int src0    = (t_col * 2) * 4 + (g_row >> 1);
    const int src1    = src0 + 4;

    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        const int st = tile_idx & 1;
        if (tile_idx + 1 < num_tiles) {
            issue_tile(tile_idx + 1, st ^ 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // 1. Tensor Core partial S^T[16 tokens, 8 heads] = K[16, 64] @ Q[8, 64]^T
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned kf[4];
            ldmatrix_x4(kf[0], kf[1], kf[2], kf[3],
                        smem_u32(sm.k_buf[st] + swizzle256(kr, d_warp + ks * 16 + kc_lane)));
            mma_bf16_f32acc(s0, s1, s2, s3,
                            kf[0], kf[1], kf[2], kf[3],
                            q_frag[ks][0], q_frag[ks][1]);
        }

        // Cross-warp 4-way K-reduction (coalesced float4, 0 bank conflict)
        *reinterpret_cast<float4*>(sm.s_part[warp] + lane * 4) = make_float4(s0, s1, s2, s3);
        __syncthreads();

        const float4 sp0 = *reinterpret_cast<const float4*>(sm.s_part[0] + lane * 4);
        const float4 sp1 = *reinterpret_cast<const float4*>(sm.s_part[1] + lane * 4);
        const float4 sp2 = *reinterpret_cast<const float4*>(sm.s_part[2] + lane * 4);
        const float4 sp3 = *reinterpret_cast<const float4*>(sm.s_part[3] + lane * 4);

        const int v_r0 = sm.tok_valid[st][g_row];
        const int v_r1 = sm.tok_valid[st][g_row + 8];
        s0 = v_r0 ? (sp0.x + sp1.x + sp2.x + sp3.x) * scale : -1.0e30f;
        s1 = v_r0 ? (sp0.y + sp1.y + sp2.y + sp3.y) * scale : -1.0e30f;
        s2 = v_r1 ? (sp0.z + sp1.z + sp2.z + sp3.z) * scale : -1.0e30f;
        s3 = v_r1 ? (sp0.w + sp1.w + sp2.w + sp3.w) * scale : -1.0e30f;

        // 2. Online Softmax across 16 tokens for heads (2*t_col, 2*t_col+1) via 3-step butterfly
        float m_t0 = fmaxf(s0, s2);
        float m_t1 = fmaxf(s1, s3);
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(kFullMask, m_t0, 4));
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(kFullMask, m_t0, 8));
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(kFullMask, m_t0, 16));
        m_t1 = fmaxf(m_t1, __shfl_xor_sync(kFullMask, m_t1, 4));
        m_t1 = fmaxf(m_t1, __shfl_xor_sync(kFullMask, m_t1, 8));
        m_t1 = fmaxf(m_t1, __shfl_xor_sync(kFullMask, m_t1, 16));

        const float m_new0 = fmaxf(m_0, m_t0);
        const float m_new1 = fmaxf(m_1, m_t1);
        const float alpha0 = (l_0 == 0.0f) ? 0.0f : __expf(m_0 - m_new0);
        const float alpha1 = (l_1 == 0.0f) ? 0.0f : __expf(m_1 - m_new1);

        const float p0 = v_r0 ? __expf(s0 - m_new0) : 0.0f;
        const float p1 = v_r0 ? __expf(s1 - m_new1) : 0.0f;
        const float p2 = v_r1 ? __expf(s2 - m_new0) : 0.0f;
        const float p3 = v_r1 ? __expf(s3 - m_new1) : 0.0f;

        float l_t0 = p0 + p2;
        float l_t1 = p1 + p3;
        l_t0 += __shfl_xor_sync(kFullMask, l_t0, 4);
        l_t0 += __shfl_xor_sync(kFullMask, l_t0, 8);
        l_t0 += __shfl_xor_sync(kFullMask, l_t0, 16);
        l_t1 += __shfl_xor_sync(kFullMask, l_t1, 4);
        l_t1 += __shfl_xor_sync(kFullMask, l_t1, 8);
        l_t1 += __shfl_xor_sync(kFullMask, l_t1, 16);

        l_0 = l_0 * alpha0 + l_t0;
        l_1 = l_1 * alpha1 + l_t1;
        m_0 = m_new0;
        m_1 = m_new1;

#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha1;
            o_acc[dt][2] *= alpha0;
            o_acc[dt][3] *= alpha1;
        }

        // 3. Register-only transpose P[16, 8]^T -> 2-term BF16 (P_hi + P_lo, 15-bit mantissa!)
        // Zero extra ldmatrix, zero extra SMEM, matches FP32 softmax-weight accuracy (cos >= 0.9999986)!
        const unsigned u01_hi = pack_bf16x2_u32(p0, p1);
        const unsigned u23_hi = pack_bf16x2_u32(p2, p3);
        const float2 f01_hi   = unpack_bf16x2_u32(u01_hi);
        const float2 f23_hi   = unpack_bf16x2_u32(u23_hi);
        const unsigned u01_lo = pack_bf16x2_u32(p0 - f01_hi.x, p1 - f01_hi.y);
        const unsigned u23_lo = pack_bf16x2_u32(p2 - f23_hi.x, p3 - f23_hi.y);

        auto transpose_p_frag = [&](unsigned u01, unsigned u23, unsigned& pb0, unsigned& pb1) {
            const unsigned a0 = __shfl_sync(kFullMask, u01, src0);
            const unsigned a1 = __shfl_sync(kFullMask, u01, src1);
            const unsigned c0 = __shfl_sync(kFullMask, u23, src0);
            const unsigned c1 = __shfl_sync(kFullMask, u23, src1);
            pb0 = (g_row & 1) ? ((a0 >> 16) | (a1 & 0xFFFF0000u)) : ((a0 & 0xFFFFu) | (a1 << 16));
            pb1 = (g_row & 1) ? ((c0 >> 16) | (c1 & 0xFFFF0000u)) : ((c0 & 0xFFFFu) | (c1 << 16));
        };

        unsigned p_b0_hi, p_b1_hi, p_b0_lo, p_b1_lo;
        transpose_p_frag(u01_hi, u23_hi, p_b0_hi, p_b1_hi);
        transpose_p_frag(u01_lo, u23_lo, p_b0_lo, p_b1_lo);

        // 4. Tensor Core O^T[64, 8] += V^T[64, 16] @ (P_hi + P_lo)^T[16, 8]
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            unsigned vf[4];
            ldmatrix_x4_t(vf[0], vf[1], vf[2], vf[3],
                          smem_u32(sm.v_buf[st] + swizzle256(vr, d_warp + dt * 16 + vc_lane)));
            mma_bf16_f32acc(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                            vf[0], vf[1], vf[2], vf[3], p_b0_hi, p_b1_hi);
            mma_bf16_f32acc(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                            vf[0], vf[1], vf[2], vf[3], p_b0_lo, p_b1_lo);
        }
        __syncthreads();
    }

    // Epilogue: stage o_acc into dead k_buf[0] (8 KB) for 100% coalesced 128-bit global stores
    float* o_smem = reinterpret_cast<float*>(sm.k_buf[0]);
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int d0 = d_warp + dt * 16 + g_row;
        const int d1 = d0 + 8;
        o_smem[(t_col * 2 + 0) * kQsaD + d0] = o_acc[dt][0];
        o_smem[(t_col * 2 + 1) * kQsaD + d0] = o_acc[dt][1];
        o_smem[(t_col * 2 + 0) * kQsaD + d1] = o_acc[dt][2];
        o_smem[(t_col * 2 + 1) * kQsaD + d1] = o_acc[dt][3];
    }
    if (warp == 0 && g_row == 0) {
        if constexpr (DirectOut) {
            sm.inv_l[t_col * 2 + 0] = (l_0 > 0.0f) ? (1.0f / l_0) : 0.0f;
            sm.inv_l[t_col * 2 + 1] = (l_1 > 0.0f) ? (1.0f / l_1) : 0.0f;
        } else {
            const std::int64_t ml0 = static_cast<std::int64_t>(h_kv * 8 + t_col * 2 + 0) * split_k + split_id;
            const std::int64_t ml1 = static_cast<std::int64_t>(h_kv * 8 + t_col * 2 + 1) * split_k + split_id;
            partial_m[ml0] = m_0;
            partial_l[ml0] = l_0;
            partial_m[ml1] = m_1;
            partial_l[ml1] = l_1;
        }
    }
    __syncthreads();

    if constexpr (DirectOut) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vec_id = tid + i * 128;      // 0..255
            const int h_loc  = vec_id >> 5;        // 0..7
            const int col    = (vec_id & 31) << 3; // 0, 8, ..., 248
            const float inv  = sm.inv_l[h_loc];
            const float4 f0  = *reinterpret_cast<const float4*>(o_smem + h_loc * kQsaD + col + 0);
            const float4 f1  = *reinterpret_cast<const float4*>(o_smem + h_loc * kQsaD + col + 4);
            uint4 out_u;
            out_u.x = pack_bf16x2_u32(f0.x * inv, f0.y * inv);
            out_u.y = pack_bf16x2_u32(f0.z * inv, f0.w * inv);
            out_u.z = pack_bf16x2_u32(f1.x * inv, f1.y * inv);
            out_u.w = pack_bf16x2_u32(f1.z * inv, f1.w * inv);
            *reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(h_kv * 8 + h_loc) * kQsaD + col) = out_u;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int vec_id = tid + i * 128;      // 0..511
            const int h_loc  = vec_id >> 6;        // 0..7
            const int col    = (vec_id & 63) << 2; // 0, 4, ..., 252
            const float4 v   = *reinterpret_cast<const float4*>(o_smem + h_loc * kQsaD + col);
            const std::int64_t ml_idx = static_cast<std::int64_t>(h_kv * 8 + h_loc) * split_k + split_id;
            *reinterpret_cast<float4*>(partial_o + ml_idx * kQsaD + col) = v;
        }
    }
}

struct alignas(256) DecodeSplitShared {
    __nv_bfloat16 k_buf[2][16 * kQsaD];  // 16 KB
    __nv_bfloat16 v_buf[2][16 * kQsaD];  // 16 KB
    int tok_valid[2][16];                // 128 B
};

template <bool DirectOut = false>
__global__ void __launch_bounds__(256, 2) qsa_sparse_decode_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ top_groups,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out,
    int num_selected_groups,
    int kv_valid_len,
    int H_q,
    int H_kv,
    int split_k,
    float scale) {
    extern __shared__ __align__(256) unsigned char smem_raw[];
    DecodeSplitShared& sm = *reinterpret_cast<DecodeSplitShared*>(smem_raw);

    const int tid      = static_cast<int>(threadIdx.x);
    const int lane     = tid & 31;
    const int warp     = tid >> 5;  // 0..7 (GQA query head within this KV head)
    const int h_kv     = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int gqa_grp  = H_q / H_kv;
    const int h_q      = h_kv * gqa_grp + warp;
    const int col      = lane * 8;

    // Preload this warp's query head into 8 FP32 registers (pre-multiplied by scale)
    float q_reg[8];
    if (warp < gqa_grp) {
        const uint4 q_u = *reinterpret_cast<const uint4*>(q + static_cast<std::int64_t>(h_q) * kQsaD + col);
        const float2 f0 = unpack_bf16x2_u32(q_u.x);
        const float2 f1 = unpack_bf16x2_u32(q_u.y);
        const float2 f2 = unpack_bf16x2_u32(q_u.z);
        const float2 f3 = unpack_bf16x2_u32(q_u.w);
        q_reg[0] = f0.x * scale; q_reg[1] = f0.y * scale;
        q_reg[2] = f1.x * scale; q_reg[3] = f1.y * scale;
        q_reg[4] = f2.x * scale; q_reg[5] = f2.y * scale;
        q_reg[6] = f3.x * scale; q_reg[7] = f3.y * scale;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) q_reg[i] = 0.0f;
    }

    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i      = -1.0e30f;
    float l_i      = 0.0f;

    const int g_begin   = (num_selected_groups * split_id) / split_k;
    const int g_end     = (num_selected_groups * (split_id + 1)) / split_k;
    const int num_tiles = (g_end - g_begin + 3) >> 2;

    auto issue_tile = [&](int tile_idx, int stage) {
        const int g_start = g_begin + tile_idx * 4;
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int vec_id  = tid + iter * 256;       // 0..511
            const int t_local = vec_id >> 5;            // 0..15
            const int v_col   = (vec_id & 31) << 3;     // 0, 8, ..., 248
            const int g_idx   = g_start + (t_local >> 2);
            const int sub     = t_local & 3;
            int tok           = kv_valid_len;
            if (g_idx < g_end) {
                const int grp = (top_groups != nullptr) ? top_groups[g_idx] : g_idx;
                tok           = grp * 4 + sub;
            }
            const bool valid  = (tok < kv_valid_len);
            const int safe_t  = valid ? tok : 0;
            const std::int64_t kv_off =
                (static_cast<std::int64_t>(safe_t) * H_kv + h_kv) * kQsaD + v_col;
            cp_async_16_zfill(sm.k_buf[stage] + t_local * kQsaD + v_col, k_cache + kv_off, valid ? 16 : 0);
            cp_async_16_zfill(sm.v_buf[stage] + t_local * kQsaD + v_col, v_cache + kv_off, valid ? 16 : 0);
            if (v_col == 0) {
                sm.tok_valid[stage][t_local] = valid ? 1 : 0;
            }
        }
    };

    if (num_tiles > 0) {
        issue_tile(0, 0);
        cp_async_commit();
    }

    auto dot_k = [&](const __nv_bfloat16* k_row, int valid) -> float {
        if (!valid) return -1.0e30f;
        const uint4 ku  = *reinterpret_cast<const uint4*>(k_row + col);
        const float2 f0 = unpack_bf16x2_u32(ku.x);
        const float2 f1 = unpack_bf16x2_u32(ku.y);
        const float2 f2 = unpack_bf16x2_u32(ku.z);
        const float2 f3 = unpack_bf16x2_u32(ku.w);
        float d = fmaf(q_reg[0], f0.x, fmaf(q_reg[1], f0.y,
                  fmaf(q_reg[2], f1.x, fmaf(q_reg[3], f1.y,
                  fmaf(q_reg[4], f2.x, fmaf(q_reg[5], f2.y,
                  fmaf(q_reg[6], f3.x, q_reg[7] * f3.y)))))));
        return warp_reduce_sum(d);
    };

    auto acc_v = [&](const __nv_bfloat16* v_row, float p) {
        const uint4 vu  = *reinterpret_cast<const uint4*>(v_row + col);
        const float2 f0 = unpack_bf16x2_u32(vu.x);
        const float2 f1 = unpack_bf16x2_u32(vu.y);
        const float2 f2 = unpack_bf16x2_u32(vu.z);
        const float2 f3 = unpack_bf16x2_u32(vu.w);
        o_reg[0] = fmaf(p, f0.x, o_reg[0]);
        o_reg[1] = fmaf(p, f0.y, o_reg[1]);
        o_reg[2] = fmaf(p, f1.x, o_reg[2]);
        o_reg[3] = fmaf(p, f1.y, o_reg[3]);
        o_reg[4] = fmaf(p, f2.x, o_reg[4]);
        o_reg[5] = fmaf(p, f2.y, o_reg[5]);
        o_reg[6] = fmaf(p, f3.x, o_reg[6]);
        o_reg[7] = fmaf(p, f3.y, o_reg[7]);
    };

    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        const int st = tile_idx & 1;
        if (tile_idx + 1 < num_tiles) {
            issue_tile(tile_idx + 1, st ^ 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (warp < gqa_grp) {
            // Process 4 groups (4 tokens per group) -> rescale o_reg ONCE per 4 tokens!
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const int t0 = grp * 4 + 0;
                const int t1 = grp * 4 + 1;
                const int t2 = grp * 4 + 2;
                const int t3 = grp * 4 + 3;
                const int v0 = sm.tok_valid[st][t0];
                const int v1 = sm.tok_valid[st][t1];
                const int v2 = sm.tok_valid[st][t2];
                const int v3 = sm.tok_valid[st][t3];

                if ((v0 | v1 | v2 | v3) == 0) continue;

                const float s0 = dot_k(sm.k_buf[st] + t0 * kQsaD, v0);
                const float s1 = dot_k(sm.k_buf[st] + t1 * kQsaD, v1);
                const float s2 = dot_k(sm.k_buf[st] + t2 * kQsaD, v2);
                const float s3 = dot_k(sm.k_buf[st] + t3 * kQsaD, v3);

                const float m_blk = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                const float m_new = fmaxf(m_i, m_blk);
                const float alpha = (l_i == 0.0f) ? 0.0f : __expf(m_i - m_new);

                const float p0 = v0 ? __expf(s0 - m_new) : 0.0f;
                const float p1 = v1 ? __expf(s1 - m_new) : 0.0f;
                const float p2 = v2 ? __expf(s2 - m_new) : 0.0f;
                const float p3 = v3 ? __expf(s3 - m_new) : 0.0f;

#pragma unroll
                for (int i = 0; i < 8; ++i) o_reg[i] *= alpha;

                if (v0) acc_v(sm.v_buf[st] + t0 * kQsaD, p0);
                if (v1) acc_v(sm.v_buf[st] + t1 * kQsaD, p1);
                if (v2) acc_v(sm.v_buf[st] + t2 * kQsaD, p2);
                if (v3) acc_v(sm.v_buf[st] + t3 * kQsaD, p3);

                l_i = l_i * alpha + (p0 + p1 + p2 + p3);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    // Store unnormalized partial_o and (m_i, l_i), or normalize directly to out if DirectOut
    if (warp < gqa_grp) {
        if constexpr (DirectOut) {
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            uint4 out_u;
            out_u.x = pack_bf16x2_u32(o_reg[0] * inv_l, o_reg[1] * inv_l);
            out_u.y = pack_bf16x2_u32(o_reg[2] * inv_l, o_reg[3] * inv_l);
            out_u.z = pack_bf16x2_u32(o_reg[4] * inv_l, o_reg[5] * inv_l);
            out_u.w = pack_bf16x2_u32(o_reg[6] * inv_l, o_reg[7] * inv_l);
            *reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(h_q) * kQsaD + col) = out_u;
        } else {
            const std::int64_t ml_idx = static_cast<std::int64_t>(h_q) * split_k + split_id;
            if (lane == 0) {
                partial_m[ml_idx] = m_i;
                partial_l[ml_idx] = l_i;
            }
            float* po_dst = partial_o + ml_idx * kQsaD + col;
            *reinterpret_cast<float4*>(po_dst + 0) = make_float4(o_reg[0], o_reg[1], o_reg[2], o_reg[3]);
            *reinterpret_cast<float4*>(po_dst + 4) = make_float4(o_reg[4], o_reg[5], o_reg[6], o_reg[7]);
        }
    }
}

// P6 Stage-2: Warp-Parallel Vectorized float4 Reduction (Grid = (H_q, 2) = 32 CTAs, 32 threads/CTA)
// Zero SMEM, zero __syncthreads(), zero serial d==0 loop, 100% coalesced LDG.E.128 + __expf!
__global__ void __launch_bounds__(32, 8) qsa_sparse_decode_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out,
    int split_k) {
    const int h_q    = static_cast<int>(blockIdx.x);
    const int d_half = static_cast<int>(blockIdx.y);  // 0 or 1 (each CTA handles 128 dims = 32 float4s)
    const int lane   = static_cast<int>(threadIdx.x); // 0..31
    const int d_col  = d_half * 128 + lane * 4;

    const std::int64_t base_ml = static_cast<std::int64_t>(h_q) * split_k;
    const float l0 = (lane < split_k) ? partial_l[base_ml + lane] : 0.0f;
    const float m0 = (l0 > 0.0f) ? partial_m[base_ml + lane] : -1.0e30f;
    const float l1 = (lane + 32 < split_k) ? partial_l[base_ml + lane + 32] : 0.0f;
    const float m1 = (l1 > 0.0f) ? partial_m[base_ml + lane + 32] : -1.0e30f;

    float m_max = fmaxf(m0, m1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m_max = fmaxf(m_max, __shfl_xor_sync(kFullMask, m_max, off));
    }

    const float w0 = (l0 > 0.0f) ? __expf(m0 - m_max) : 0.0f;
    const float w1 = (l1 > 0.0f) ? __expf(m1 - m_max) : 0.0f;
    float l_sum    = warp_reduce_sum(l0 * w0 + l1 * w1);
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int n0 = (split_k < 32) ? split_k : 32;
    for (int s = 0; s < n0; ++s) {
        const float w = __shfl_sync(kFullMask, w0, s);
        if (w > 0.0f) {
            const float4 po = *reinterpret_cast<const float4*>(partial_o + (base_ml + s) * kQsaD + d_col);
            acc.x = fmaf(w, po.x, acc.x);
            acc.y = fmaf(w, po.y, acc.y);
            acc.z = fmaf(w, po.z, acc.z);
            acc.w = fmaf(w, po.w, acc.w);
        }
    }
    for (int s = 32; s < split_k; ++s) {
        const float w = __shfl_sync(kFullMask, w1, s - 32);
        if (w > 0.0f) {
            const float4 po = *reinterpret_cast<const float4*>(partial_o + (base_ml + s) * kQsaD + d_col);
            acc.x = fmaf(w, po.x, acc.x);
            acc.y = fmaf(w, po.y, acc.y);
            acc.z = fmaf(w, po.z, acc.z);
            acc.w = fmaf(w, po.w, acc.w);
        }
    }

    uint2 out_u;
    out_u.x = pack_bf16x2_u32(acc.x * inv_l, acc.y * inv_l);
    out_u.y = pack_bf16x2_u32(acc.z * inv_l, acc.w * inv_l);
    *reinterpret_cast<uint2*>(out + static_cast<std::int64_t>(h_q) * kQsaD + d_col) = out_u;
}

// Naive non-split-K Decode baseline (1 CTA = 1 warp per query head -> only 16 CTAs, no GQA KV sharing!)
__global__ void __launch_bounds__(32, 4) qsa_sparse_decode_naive_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ top_groups,
    __nv_bfloat16* __restrict__ out,
    int num_selected_groups,
    int kv_valid_len,
    int H_q,
    int H_kv,
    float scale) {
    const int lane = static_cast<int>(threadIdx.x);
    const int h_q  = static_cast<int>(blockIdx.x);
    const int h_kv = h_q / (H_q / H_kv);
    const int col  = lane * 8;

    float q_reg[8];
    const uint4 q_u = *reinterpret_cast<const uint4*>(q + static_cast<std::int64_t>(h_q) * kQsaD + col);
    const float2 q0 = unpack_bf16x2_u32(q_u.x);
    const float2 q1 = unpack_bf16x2_u32(q_u.y);
    const float2 q2 = unpack_bf16x2_u32(q_u.z);
    const float2 q3 = unpack_bf16x2_u32(q_u.w);
    q_reg[0] = q0.x * scale; q_reg[1] = q0.y * scale;
    q_reg[2] = q1.x * scale; q_reg[3] = q1.y * scale;
    q_reg[4] = q2.x * scale; q_reg[5] = q2.y * scale;
    q_reg[6] = q3.x * scale; q_reg[7] = q3.y * scale;

    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i      = -1.0e30f;
    float l_i      = 0.0f;

    for (int g_idx = 0; g_idx < num_selected_groups; ++g_idx) {
        const int grp = (top_groups != nullptr) ? top_groups[g_idx] : g_idx;
        for (int sub = 0; sub < 4; ++sub) {
            const int tok = grp * 4 + sub;
            if (tok >= kv_valid_len) continue;
            const std::int64_t off = (static_cast<std::int64_t>(tok) * H_kv + h_kv) * kQsaD + col;
            const uint4 ku         = *reinterpret_cast<const uint4*>(k_cache + off);
            const float2 k0 = unpack_bf16x2_u32(ku.x);
            const float2 k1 = unpack_bf16x2_u32(ku.y);
            const float2 k2 = unpack_bf16x2_u32(ku.z);
            const float2 k3 = unpack_bf16x2_u32(ku.w);
            float s = fmaf(q_reg[0], k0.x, fmaf(q_reg[1], k0.y,
                      fmaf(q_reg[2], k1.x, fmaf(q_reg[3], k1.y,
                      fmaf(q_reg[4], k2.x, fmaf(q_reg[5], k2.y,
                      fmaf(q_reg[6], k3.x, q_reg[7] * k3.y)))))));
            s = warp_reduce_sum(s);

            const float m_new = fmaxf(m_i, s);
            const float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
            const float p     = expf(s - m_new);

            const uint4 vu  = *reinterpret_cast<const uint4*>(v_cache + off);
            const float2 v0 = unpack_bf16x2_u32(vu.x);
            const float2 v1 = unpack_bf16x2_u32(vu.y);
            const float2 v2 = unpack_bf16x2_u32(vu.z);
            const float2 v3 = unpack_bf16x2_u32(vu.w);

            o_reg[0] = fmaf(p, v0.x, o_reg[0] * alpha);
            o_reg[1] = fmaf(p, v0.y, o_reg[1] * alpha);
            o_reg[2] = fmaf(p, v1.x, o_reg[2] * alpha);
            o_reg[3] = fmaf(p, v1.y, o_reg[3] * alpha);
            o_reg[4] = fmaf(p, v2.x, o_reg[4] * alpha);
            o_reg[5] = fmaf(p, v2.y, o_reg[5] * alpha);
            o_reg[6] = fmaf(p, v3.x, o_reg[6] * alpha);
            o_reg[7] = fmaf(p, v3.y, o_reg[7] * alpha);
            l_i      = l_i * alpha + p;
            m_i      = m_new;
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint4 out_u;
    out_u.x = pack_bf16x2_u32(o_reg[0] * inv_l, o_reg[1] * inv_l);
    out_u.y = pack_bf16x2_u32(o_reg[2] * inv_l, o_reg[3] * inv_l);
    out_u.z = pack_bf16x2_u32(o_reg[4] * inv_l, o_reg[5] * inv_l);
    out_u.w = pack_bf16x2_u32(o_reg[6] * inv_l, o_reg[7] * inv_l);
    *reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(h_q) * kQsaD + col) = out_u;
}

// =============================================================================
// 3.5B QSA Causal FlashAttention Prefill (sm_120a MMA, D = 256, GQA 8:1, 0 spill)
// =============================================================================
// Design:
//   - Br = 64 query tokens/CTA, Bc = 32 KV tokens/tile, 4 warps (128 threads/CTA)
//   - Each warp owns 16 query rows x ALL 256 head dims (o_acc[32][4] = 128 FP32 regs!)
//   - SMEM = Q[64, 256] (32 KB) + KV_shared[32, 256] (16 KB) = 48 KB -> 2 CTAs/SM!
//   - V_tile cp.async overlaps with Online Softmax + P packing!
//   - Longest-first + GQA-clustered Grid(H_q, num_q_blocks) -> 8x L2 hit on K/V & zero tail!
//   - ZERO N x N materialization! 0 B stack / 0 spill!

constexpr int kFaBr = 64;
constexpr int kFaBc = 32;

struct alignas(256) FlashPrefill256Shared {
    __nv_bfloat16 q_smem[kFaBr * kQsaD];   // 32 KB (swizzle256)
    __nv_bfloat16 kv_smem[kFaBc * kQsaD];  // 16 KB (swizzle256, K then V)
};

__global__ void __launch_bounds__(128, 2) qsa_flash_prefill_causal_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int seq_len,
    int H_q,
    int H_kv,
    float scale) {
    extern __shared__ __align__(256) unsigned char smem_raw[];
    FlashPrefill256Shared& sm = *reinterpret_cast<FlashPrefill256Shared*>(smem_raw);

    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int h_q          = static_cast<int>(blockIdx.x);
    const int num_q_blocks = static_cast<int>(gridDim.y);
    // Longest-first scheduling eliminates causal tail wave imbalance across 36 SMs
    const int q_blk        = num_q_blocks - 1 - static_cast<int>(blockIdx.y);
    const int h_kv         = h_q / (H_q / H_kv);
    const int q_start      = q_blk * kFaBr;
    const int g_row        = lane >> 2;  // 0..7
    const int t_col        = lane & 3;   // 0..3

    // Load Q[64, 256] BF16 via cp.async into swizzled SMEM (2048 uint4s -> 16 per thread)
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx      = tid + i * 128;
        const int row      = idx >> 5;         // 0..63
        const int col      = (idx & 31) << 3;  // 0, 8, ..., 248
        const int tok      = q_start + row;
        const int safe_tok = (tok < seq_len) ? tok : 0;
        const __nv_bfloat16* q_src =
            q + (static_cast<std::int64_t>(safe_tok) * H_q + h_q) * kQsaD + col;
        cp_async_16_zfill(sm.q_smem + swizzle256(row, col), q_src, (tok < seq_len) ? 16 : 0);
    }
    cp_async_commit();

    float o_acc[32][4];
#pragma unroll
    for (int d = 0; d < 32; ++d) {
        o_acc[d][0] = 0.0f; o_acc[d][1] = 0.0f; o_acc[d][2] = 0.0f; o_acc[d][3] = 0.0f;
    }
    float m_0 = -1.0e30f, m_1 = -1.0e30f;
    float l_0 = 0.0f,     l_1 = 0.0f;

    const int max_kv = min(seq_len, q_start + kFaBr);
    const int q_row0 = q_start + warp * 16 + g_row;
    const int q_row1 = q_row0 + 8;

    auto issue_kv_tile = [&](const __nv_bfloat16* src_base, int kv_start) {
        // 32 * 256 / 8 = 1024 uint4s -> 8 per thread
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx      = tid + i * 128;
            const int row      = idx >> 5;         // 0..31
            const int col      = (idx & 31) << 3;  // 0, 8, ..., 248
            const int tok      = kv_start + row;
            const int safe_tok = (tok < seq_len) ? tok : 0;
            const __nv_bfloat16* ptr =
                src_base + (static_cast<std::int64_t>(safe_tok) * H_kv + h_kv) * kQsaD + col;
            cp_async_16_zfill(sm.kv_smem + swizzle256(row, col), ptr, (tok < seq_len) ? 16 : 0);
        }
        cp_async_commit();
    };

    cp_async_wait<0>();
    __syncthreads();

    for (int kv_start = 0; kv_start < max_kv; kv_start += kFaBc) {
        // 1. Load K_tile[32, 256] into kv_smem
        issue_kv_tile(k, kv_start);
        cp_async_wait<0>();
        __syncthreads();

        // 2. Tensor Core S[16, 32] = Q[16, 256] @ K[32, 256]^T (16 k-steps x 4 n-tiles)
        float s_acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_acc[n][0] = 0.0f; s_acc[n][1] = 0.0f; s_acc[n][2] = 0.0f; s_acc[n][3] = 0.0f;
        }

        const int q_m_base = warp * 16;
#pragma unroll
        for (int ki = 0; ki < kQsaD; ki += 16) {
            unsigned qf[4];
            const int qr = q_m_base + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int qc = ki + (lane >> 4) * 8;
            ldmatrix_x4(qf[0], qf[1], qf[2], qf[3], smem_u32(sm.q_smem + swizzle256(qr, qc)));
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                unsigned kf[2];
                const int kr = n * 8 + (lane & 7);
                const int kc = ki + ((lane >> 3) & 1) * 8;
                ldmatrix_x2(kf[0], kf[1], smem_u32(sm.kv_smem + swizzle256(kr, kc)));
                mma_bf16_f32acc(s_acc[n][0], s_acc[n][1], s_acc[n][2], s_acc[n][3],
                                qf[0], qf[1], qf[2], qf[3], kf[0], kf[1]);
            }
        }
        __syncthreads();  // K_tile is dead! Immediately launch V_tile cp.async to overlap with softmax!

        // 3. Issue V_tile[32, 256] cp.async while running Online Softmax in registers!
        issue_kv_tile(v, kv_start);

        // Scale + Causal Mask (fast path skips mask on strictly interior tiles!)
        const bool need_mask = (kv_start + kFaBc > q_start + warp * 16) || (kv_start + kFaBc > seq_len);
        float m_tile0 = -1.0e30f;
        float m_tile1 = -1.0e30f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_acc[n][0] *= scale;
            s_acc[n][1] *= scale;
            s_acc[n][2] *= scale;
            s_acc[n][3] *= scale;
            if (need_mask) {
                const int kv0 = kv_start + n * 8 + t_col * 2;
                const int kv1 = kv0 + 1;
                if (kv0 > q_row0 || kv0 >= seq_len) s_acc[n][0] = -1.0e30f;
                if (kv1 > q_row0 || kv1 >= seq_len) s_acc[n][1] = -1.0e30f;
                if (kv0 > q_row1 || kv0 >= seq_len) s_acc[n][2] = -1.0e30f;
                if (kv1 > q_row1 || kv1 >= seq_len) s_acc[n][3] = -1.0e30f;
            }
            m_tile0 = fmaxf(m_tile0, fmaxf(s_acc[n][0], s_acc[n][1]));
            m_tile1 = fmaxf(m_tile1, fmaxf(s_acc[n][2], s_acc[n][3]));
        }

        // 4-lane row max reduction (t_col in 0..3 -> XOR 1 and 2!)
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(kFullMask, m_tile0, 1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(kFullMask, m_tile0, 2));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(kFullMask, m_tile1, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(kFullMask, m_tile1, 2));

        const float m_new0 = fmaxf(m_0, m_tile0);
        const float m_new1 = fmaxf(m_1, m_tile1);
        const float alpha0 = (l_0 == 0.0f) ? 0.0f : expf(m_0 - m_new0);
        const float alpha1 = (l_1 == 0.0f) ? 0.0f : expf(m_1 - m_new1);

        float l_tile0 = 0.0f;
        float l_tile1 = 0.0f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_acc[n][0] = (s_acc[n][0] > -1.0e29f) ? expf(s_acc[n][0] - m_new0) : 0.0f;
            s_acc[n][1] = (s_acc[n][1] > -1.0e29f) ? expf(s_acc[n][1] - m_new0) : 0.0f;
            s_acc[n][2] = (s_acc[n][2] > -1.0e29f) ? expf(s_acc[n][2] - m_new1) : 0.0f;
            s_acc[n][3] = (s_acc[n][3] > -1.0e29f) ? expf(s_acc[n][3] - m_new1) : 0.0f;
            l_tile0 += s_acc[n][0] + s_acc[n][1];
            l_tile1 += s_acc[n][2] + s_acc[n][3];
        }
        l_tile0 += __shfl_xor_sync(kFullMask, l_tile0, 1);
        l_tile0 += __shfl_xor_sync(kFullMask, l_tile0, 2);
        l_tile1 += __shfl_xor_sync(kFullMask, l_tile1, 1);
        l_tile1 += __shfl_xor_sync(kFullMask, l_tile1, 2);

        l_0 = l_0 * alpha0 + l_tile0;
        l_1 = l_1 * alpha1 + l_tile1;
        m_0 = m_new0;
        m_1 = m_new1;

        // Pack P[16, 32] directly from C-fragment layout into MMA A-fragment layout (0 shuffles!)
        unsigned p_a0[4], p_a1[4];
        p_a0[0] = pack_bf16x2_u32(s_acc[0][0], s_acc[0][1]);
        p_a0[1] = pack_bf16x2_u32(s_acc[0][2], s_acc[0][3]);
        p_a0[2] = pack_bf16x2_u32(s_acc[1][0], s_acc[1][1]);
        p_a0[3] = pack_bf16x2_u32(s_acc[1][2], s_acc[1][3]);
        p_a1[0] = pack_bf16x2_u32(s_acc[2][0], s_acc[2][1]);
        p_a1[1] = pack_bf16x2_u32(s_acc[2][2], s_acc[2][3]);
        p_a1[2] = pack_bf16x2_u32(s_acc[3][0], s_acc[3][1]);
        p_a1[3] = pack_bf16x2_u32(s_acc[3][2], s_acc[3][3]);

        // Rescale o_acc[32][4] while V_tile cp.async completes!
#pragma unroll
        for (int d = 0; d < 32; ++d) {
            o_acc[d][0] *= alpha0;
            o_acc[d][1] *= alpha0;
            o_acc[d][2] *= alpha1;
            o_acc[d][3] *= alpha1;
        }

        cp_async_wait<0>();
        __syncthreads();

        // 4. Tensor Core O[16, 256] += P[16, 32] @ V[32, 256] (32 d-tiles x 2 k-steps)
        const int vr0 = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int vr1 = 16 + vr0;
#pragma unroll
        for (int d = 0; d < 32; ++d) {
            unsigned vb0, vb1;
            ldmatrix_x2_t(vb0, vb1, smem_u32(sm.kv_smem + swizzle256(vr0, d * 8)));
            mma_bf16_f32acc(o_acc[d][0], o_acc[d][1], o_acc[d][2], o_acc[d][3],
                            p_a0[0], p_a0[1], p_a0[2], p_a0[3], vb0, vb1);
            ldmatrix_x2_t(vb0, vb1, smem_u32(sm.kv_smem + swizzle256(vr1, d * 8)));
            mma_bf16_f32acc(o_acc[d][0], o_acc[d][1], o_acc[d][2], o_acc[d][3],
                            p_a1[0], p_a1[1], p_a1[2], p_a1[3], vb0, vb1);
        }
        __syncthreads();
    }

    // Final normalization and BF16 store
    const float inv_l0 = (l_0 > 0.0f) ? (1.0f / l_0) : 0.0f;
    const float inv_l1 = (l_1 > 0.0f) ? (1.0f / l_1) : 0.0f;

    if (q_row0 < seq_len) {
        __nv_bfloat16* o0 = out + (static_cast<std::int64_t>(q_row0) * H_q + h_q) * kQsaD;
#pragma unroll
        for (int d = 0; d < 32; ++d) {
            *reinterpret_cast<unsigned*>(o0 + d * 8 + t_col * 2) =
                pack_bf16x2_u32(o_acc[d][0] * inv_l0, o_acc[d][1] * inv_l0);
        }
    }
    if (q_row1 < seq_len) {
        __nv_bfloat16* o1 = out + (static_cast<std::int64_t>(q_row1) * H_q + h_q) * kQsaD;
#pragma unroll
        for (int d = 0; d < 32; ++d) {
            *reinterpret_cast<unsigned*>(o1 + d * 8 + t_col * 2) =
                pack_bf16x2_u32(o_acc[d][2] * inv_l1, o_acc[d][3] * inv_l1);
        }
    }
}

}  // namespace

// =============================================================================
// Public Launchers
// =============================================================================

void qsa_indexer_compress_keys(
    const __nv_bfloat16* k_raw,
    __nv_bfloat16* k_pooled,
    int seq_len,
    int D_idx,
    cudaStream_t stream) {
    const int num_groups = seq_len / kQsaCompressRatio;
    if (num_groups <= 0 || D_idx <= 0) return;
    const int total_vecs = num_groups * (D_idx >> 3);
    constexpr int kThr   = 128;
    const int blocks     = div_up(total_vecs, kThr);
    qsa_indexer_compress_keys_kernel<<<blocks, kThr, 0, stream>>>(k_raw, k_pooled, num_groups, D_idx);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_indexer_workspace_bytes(int num_groups) {
    if (num_groups <= 0) return 0;
    return align_up_256(static_cast<std::size_t>(num_groups) * sizeof(float));
}

void qsa_indexer_select_top_groups(
    const __nv_bfloat16* q_idx,
    const __nv_bfloat16* k_pooled,
    const float* head_weights,
    int32_t* top_groups_out,
    float* scores_workspace,
    int num_groups,
    int top_k_groups,
    int H_idx,
    int D_idx,
    cudaStream_t stream) {
    if (num_groups <= 0 || top_k_groups <= 0) return;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D_idx));

    // Step 1: Parallel 4-head scoring (4 warps/CTA, cap grid to saturate 36 SMs cleanly)
    const int score_blocks = (num_groups / 4 < 144) ? div_up(num_groups, 4) : 144;
    qsa_indexer_score_kernel<<<score_blocks, 128, 0, stream>>>(
        q_idx, k_pooled, head_weights, scores_workspace, num_groups, H_idx, scale);
    CUDA_CHECK(cudaGetLastError());

    // Step 2: Single-CTA exact 4-pass GPU Radix Select -> ascending top-K group IDs
    qsa_indexer_top512_kernel<<<1, 512, 0, stream>>>(
        scores_workspace, top_groups_out, num_groups, top_k_groups);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_apply_partial_rope_inplace(
    __nv_bfloat16* x,
    int T,
    int H,
    int D,
    int rotary_dim,
    int pos_offset,
    float theta,
    cudaStream_t stream) {
    if (T <= 0 || H <= 0 || rotary_dim <= 0) return;
    const int half_rot              = rotary_dim / 2;
    const int total                 = T * H * half_rot;
    constexpr int kThr              = 128;
    const int blocks                = div_up(total, kThr);
    const float neg_log2_theta_step = static_cast<float>(
        -std::log2(static_cast<double>(theta)) / static_cast<double>(half_rot));
    qsa_partial_rope_inplace_kernel<<<blocks, kThr, 0, stream>>>(
        x, T, H, D, half_rot, pos_offset, neg_log2_theta_step);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_rope_qk_kv_append_fused(
    __nv_bfloat16* q_buf,
    __nv_bfloat16* k_buf,
    const __nv_bfloat16* v_buf,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int pos,
    float rope_theta,
    cudaStream_t stream,
    int H_q,
    int H_kv,
    int D,
    int rotary_dim) {
    if (H_q <= 0 || H_kv <= 0 || D <= 0 || rotary_dim <= 0) return;
    const int half_rot              = rotary_dim / 2;
    const float neg_log2_theta_step = static_cast<float>(
        -std::log2(static_cast<double>(rope_theta)) / static_cast<double>(half_rot));
    const unsigned grid = static_cast<unsigned>(H_q + 2 * H_kv);
    qsa_rope_qk_kv_append_fused_kernel<<<grid, 32, 0, stream>>>(
        q_buf, k_buf, v_buf, k_cache, v_cache, pos, H_q, H_kv, D, half_rot, neg_log2_theta_step);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_sparse_decode_workspace_bytes(int H_q, int D, int split_k) {
    if (H_q <= 0 || D <= 0 || split_k <= 0) return 0;
    return slice_decode_workspace(nullptr, H_q, D, split_k).total_bytes;
}

void qsa_sparse_decode(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* top_groups,
    __nv_bfloat16* out,
    void* workspace,
    int num_selected_groups,
    int kv_valid_len,
    int H_q,
    int H_kv,
    int D,
    int split_k,
    float scale,
    cudaStream_t stream) {
    if (num_selected_groups <= 0 || kv_valid_len <= 0 || H_q <= 0 || H_kv <= 0) return;
    int eff_split_k = (split_k < 1) ? 1 : (split_k > 64 ? 64 : split_k);
    if (num_selected_groups <= 4) {
        eff_split_k = 1;  // <= 16 tokens fits in 1 tile -> skip Stage-2 Reduce completely!
    } else if (eff_split_k > num_selected_groups) {
        eff_split_k = num_selected_groups;
    }
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(D)));
    const bool use_tc     = (H_q == H_kv * 8) && (D == kQsaD);

    if (eff_split_k == 1) {
        const dim3 grid1(static_cast<unsigned>(H_kv), 1u);
        if (use_tc) {
            qsa_sparse_decode_tc_kernel<true><<<grid1, 128, sizeof(DecodeTcShared), stream>>>(
                q, k_cache, v_cache, top_groups,
                nullptr, nullptr, nullptr, out,
                num_selected_groups, kv_valid_len, H_kv, 1, eff_scale);
        } else {
            qsa_sparse_decode_splitk_kernel<true><<<grid1, 256, sizeof(DecodeSplitShared), stream>>>(
                q, k_cache, v_cache, top_groups,
                nullptr, nullptr, nullptr, out,
                num_selected_groups, kv_valid_len, H_q, H_kv, 1, eff_scale);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const DecodeSplitWorkspace ws = slice_decode_workspace(workspace, H_q, D, eff_split_k);
    const dim3 grid1(static_cast<unsigned>(H_kv), static_cast<unsigned>(eff_split_k));
    if (use_tc) {
        qsa_sparse_decode_tc_kernel<false><<<grid1, 128, sizeof(DecodeTcShared), stream>>>(
            q, k_cache, v_cache, top_groups,
            ws.partial_o, ws.partial_m, ws.partial_l, nullptr,
            num_selected_groups, kv_valid_len, H_kv, eff_split_k, eff_scale);
    } else {
        qsa_sparse_decode_splitk_kernel<false><<<grid1, 256, sizeof(DecodeSplitShared), stream>>>(
            q, k_cache, v_cache, top_groups,
            ws.partial_o, ws.partial_m, ws.partial_l, nullptr,
            num_selected_groups, kv_valid_len, H_q, H_kv, eff_split_k, eff_scale);
    }
    CUDA_CHECK(cudaGetLastError());

    const dim3 grid2(static_cast<unsigned>(H_q), 2u);
    qsa_sparse_decode_reduce_kernel<<<grid2, 32, 0, stream>>>(
        ws.partial_o, ws.partial_m, ws.partial_l, out, eff_split_k);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_sparse_decode_naive(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* top_groups,
    __nv_bfloat16* out,
    int num_selected_groups,
    int kv_valid_len,
    int H_q,
    int H_kv,
    int D,
    float scale,
    cudaStream_t stream) {
    if (num_selected_groups <= 0 || kv_valid_len <= 0 || H_q <= 0 || H_kv <= 0) return;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(D)));
    qsa_sparse_decode_naive_kernel<<<static_cast<unsigned>(H_q), 32, 0, stream>>>(
        q, k_cache, v_cache, top_groups, out,
        num_selected_groups, kv_valid_len, H_q, H_kv, eff_scale);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_flash_prefill_causal(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int seq_len,
    int H_q,
    int H_kv,
    int D,
    float scale,
    cudaStream_t stream) {
    if (seq_len <= 0 || H_q <= 0 || H_kv <= 0) return;

    static bool smem_configured = false;
    if (!smem_configured) {
        CUDA_CHECK(cudaFuncSetAttribute(
            qsa_flash_prefill_causal_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(FlashPrefill256Shared))));
        smem_configured = true;
    }

    const float eff_scale  = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(D)));
    const int num_q_blocks = div_up(seq_len, kFaBr);
    const dim3 grid(static_cast<unsigned>(H_q), static_cast<unsigned>(num_q_blocks));
    qsa_flash_prefill_causal_kernel<<<grid, 128, sizeof(FlashPrefill256Shared), stream>>>(
        q, k, v, out, seq_len, H_q, H_kv, eff_scale);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwen4::seq
