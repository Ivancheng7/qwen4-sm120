#pragma once

#include "q4sm120_engine.cuh"
#include "qwen4_sm120/common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace qwen4::q4sm_final::detail {

constexpr int kQsaSplitK = 16;

// 1. Device-pos-aware QSA Q/K RMSNorm + NeoX Partial RoPE (64, FP64 freq + angle reduction)
//    + Gate Split + KV Cache Append.
//    Static CUDA Graph capturable for any dynamic *d_pos in [0..max_seq-1] and accurate to 1M+ positions.
__global__ void final_qsa_qkv_norm_rope_cache_dpos_kernel(
    const __nv_bfloat16* __restrict__ q_full,   // [T, 16, 512]
    const __nv_bfloat16* __restrict__ k_raw,    // [T, 2, 256]
    const __nv_bfloat16* __restrict__ v_raw,    // [T, 2, 256]
    const float* __restrict__ q_norm_w,         // [256]
    const float* __restrict__ k_norm_w,         // [256]
    __nv_bfloat16* __restrict__ q_out,          // [T, 16, 256]
    __nv_bfloat16* __restrict__ gate_out,       // [T, 16, 256]
    __nv_bfloat16* __restrict__ k_cache,        // [max_seq, 2, 256]
    __nv_bfloat16* __restrict__ v_cache,        // [max_seq, 2, 256]
    int T,
    int pos_offset_fallback,
    const int* __restrict__ d_pos,
    int max_seq,
    float eps,
    double neg_log_theta_step) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int hid  = static_cast<int>(blockIdx.y);  // 0..15: Q+gate; 16..17: K+V
    const int lane = threadIdx.x;                   // 0..31
    if (tok >= T || lane >= 32) return;

    const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset_fallback;
    const int pos = base_pos + tok;
    float s_th = 0.0f, c_th = 1.0f;
    qwen4::rope_sincos_step_f64(pos, lane, neg_log_theta_step, &s_th, &c_th);

    if (hid < 16) {
        const __nv_bfloat16* q_src = q_full + (static_cast<std::size_t>(tok) * 16u + hid) * 512u;
        const __nv_bfloat16* g_src = q_src + 256;
        __nv_bfloat16* q_dst = q_out    + (static_cast<std::size_t>(tok) * 16u + hid) * 256u;
        __nv_bfloat16* g_dst = gate_out + (static_cast<std::size_t>(tok) * 16u + hid) * 256u;

        float vals[8];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = i * 32 + lane;
            vals[i] = __bfloat162float(q_src[d]);
            ss = fmaf(vals[i], vals[i], ss);
            g_dst[d] = g_src[d];
        }
        ss = qwen4::q4sm::eng_detail::warp_sum_32(ss);
        const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] *= inv * q_norm_w[i * 32 + lane];
        }
        const float q0 = vals[0];
        const float q1 = vals[1];
        vals[0] = q0 * c_th - q1 * s_th;
        vals[1] = q0 * s_th + q1 * c_th;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_dst[i * 32 + lane] = __float2bfloat16_rn(vals[i]);
        }
    } else {
        if (pos < 0 || pos >= max_seq) return;
        const int kh = hid - 16;
        const __nv_bfloat16* k_src = k_raw + (static_cast<std::size_t>(tok) * 2u + kh) * 256u;
        const __nv_bfloat16* v_src = v_raw + (static_cast<std::size_t>(tok) * 2u + kh) * 256u;
        __nv_bfloat16* k_dst = k_cache + (static_cast<std::size_t>(pos) * 2u + kh) * 256u;
        __nv_bfloat16* v_dst = v_cache + (static_cast<std::size_t>(pos) * 2u + kh) * 256u;

        float vals[8];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = i * 32 + lane;
            vals[i] = __bfloat162float(k_src[d]);
            ss = fmaf(vals[i], vals[i], ss);
            v_dst[d] = v_src[d];
        }
        ss = qwen4::q4sm::eng_detail::warp_sum_32(ss);
        const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] *= inv * k_norm_w[i * 32 + lane];
        }
        const float k0 = vals[0];
        const float k1 = vals[1];
        vals[0] = k0 * c_th - k1 * s_th;
        vals[1] = k0 * s_th + k1 * c_th;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            k_dst[i * 32 + lane] = __float2bfloat16_rn(vals[i]);
        }
    }
}

// 1b. KV-Only Device-pos-aware QSA K-RMSNorm + NeoX Partial RoPE (64, FP64 freq + angle reduction)
//     + KV Cache Append for blk.40 MTP KV-only sync and batched deferred KV flush.
__global__ void final_qsa_kv_only_norm_rope_cache_dpos_kernel(
    const __nv_bfloat16* __restrict__ k_raw,    // [T, 2, 256]
    const __nv_bfloat16* __restrict__ v_raw,    // [T, 2, 256]
    const float* __restrict__ k_norm_w,         // [256]
    __nv_bfloat16* __restrict__ k_cache,        // [max_seq, 2, 256]
    __nv_bfloat16* __restrict__ v_cache,        // [max_seq, 2, 256]
    int T,
    int pos_offset_fallback,
    const int* __restrict__ d_pos,
    int max_seq,
    float eps,
    double neg_log_theta_step) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int kh   = static_cast<int>(blockIdx.y);  // 0..1
    const int lane = threadIdx.x;                   // 0..31
    if (tok >= T || kh >= 2 || lane >= 32) return;

    const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset_fallback;
    const int pos = base_pos + tok;
    if (pos < 0 || pos >= max_seq) return;

    float s_th = 0.0f, c_th = 1.0f;
    qwen4::rope_sincos_step_f64(pos, lane, neg_log_theta_step, &s_th, &c_th);

    const __nv_bfloat16* k_src = k_raw + (static_cast<std::size_t>(tok) * 2u + kh) * 256u;
    const __nv_bfloat16* v_src = v_raw + (static_cast<std::size_t>(tok) * 2u + kh) * 256u;
    __nv_bfloat16* k_dst = k_cache + (static_cast<std::size_t>(pos) * 2u + kh) * 256u;
    __nv_bfloat16* v_dst = v_cache + (static_cast<std::size_t>(pos) * 2u + kh) * 256u;

    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        vals[i] = __bfloat162float(k_src[d]);
        ss = fmaf(vals[i], vals[i], ss);
        v_dst[d] = v_src[d];
    }
    ss = qwen4::q4sm::eng_detail::warp_sum_32(ss);
    const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] *= inv * k_norm_w[i * 32 + lane];
    }
    const float k0 = vals[0];
    const float k1 = vals[1];
    vals[0] = k0 * c_th - k1 * s_th;
    vals[1] = k0 * s_th + k1 * c_th;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        k_dst[i * 32 + lane] = __float2bfloat16_rn(vals[i]);
    }
}

// 2a. Full-History Device-Pos-Aware Split-K QSA Causal Attention Stage 1 (T=1 or T=3, 0 spills)
//     Grid: (div_up(T * 16, 4), kQsaSplitK, 1), Block: 128 (4 warps/CTA, 1 warp per (tok, hq, sk)).
__global__ void __launch_bounds__(128, 4) final_qsa_attend_splitk_dpos_kernel(
    const __nv_bfloat16* __restrict__ q,        // [T, 16, 256] BF16
    const __nv_bfloat16* __restrict__ k_cache,  // [max_seq, 2, 256] BF16
    const __nv_bfloat16* __restrict__ v_cache,  // [max_seq, 2, 256] BF16
    float* __restrict__ partial_m,              // [T, 16, kQsaSplitK]
    float* __restrict__ partial_l,              // [T, 16, kQsaSplitK]
    float* __restrict__ partial_o,              // [T, 16, kQsaSplitK, 256]
    int T,
    int pos_offset_fallback,
    const int* __restrict__ d_pos,
    int max_seq) {
    const int warp_g = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane   = threadIdx.x & 31;
    const int sk     = static_cast<int>(blockIdx.y);
    if (warp_g >= T * 16 || sk >= kQsaSplitK) return;

    const int tok      = warp_g >> 4;
    const int hq       = warp_g & 15;
    const int hkv      = hq >> 3;
    const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset_fallback;
    int kv_len         = base_pos + tok + 1;
    if (kv_len > max_seq) kv_len = max_seq;
    if (kv_len < 0) kv_len = 0;

    const int k_start = (kv_len * sk) / kQsaSplitK;
    const int k_end   = (kv_len * (sk + 1)) / kQsaSplitK;
    const std::size_t ml_idx = (static_cast<std::size_t>(tok) * 16u + static_cast<std::size_t>(hq)) * kQsaSplitK +
                               static_cast<std::size_t>(sk);

    if (k_start >= k_end) {
        if (lane == 0) {
            partial_m[ml_idx] = -1.0e30f;
            partial_l[ml_idx] = 0.0f;
        }
        return;
    }

    const std::size_t q_off = (static_cast<std::size_t>(tok) * 16u + static_cast<std::size_t>(hq)) * 256u +
                              static_cast<std::size_t>(lane) * 8u;
    const uint4 qraw = *reinterpret_cast<const uint4*>(q + q_off);
    __nv_bfloat162 q0, q1, q2, q3;
    std::memcpy(&q0, &qraw.x, sizeof(q0)); std::memcpy(&q1, &qraw.y, sizeof(q1));
    std::memcpy(&q2, &qraw.z, sizeof(q2)); std::memcpy(&q3, &qraw.w, sizeof(q3));
    const float2 qf0 = __bfloat1622float2(q0), qf1 = __bfloat1622float2(q1);
    const float2 qf2 = __bfloat1622float2(q2), qf3 = __bfloat1622float2(q3);

    float m_run = -1.0e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)

    for (int kp = k_start; kp < k_end; ++kp) {
        const std::size_t kv_off = (static_cast<std::size_t>(kp) * 2u + static_cast<std::size_t>(hkv)) * 256u +
                                   static_cast<std::size_t>(lane) * 8u;
        const uint4 kraw = *reinterpret_cast<const uint4*>(k_cache + kv_off);
        __nv_bfloat162 k0, k1, k2, k3;
        std::memcpy(&k0, &kraw.x, sizeof(k0)); std::memcpy(&k1, &kraw.y, sizeof(k1));
        std::memcpy(&k2, &kraw.z, sizeof(k2)); std::memcpy(&k3, &kraw.w, sizeof(k3));
        const float2 kf0 = __bfloat1622float2(k0), kf1 = __bfloat1622float2(k1);
        const float2 kf2 = __bfloat1622float2(k2), kf3 = __bfloat1622float2(k3);

        const float dot = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y,
                          fmaf(qf1.x, kf1.x, fmaf(qf1.y, kf1.y,
                          fmaf(qf2.x, kf2.x, fmaf(qf2.y, kf2.y,
                          fmaf(qf3.x, kf3.x, qf3.y * kf3.y)))))));
        const float score = qwen4::q4sm::eng_detail::warp_sum_32(dot) * kScale;

        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float p     = __expf(score - m_new);
        l_run = fmaf(l_run, alpha, p);
        m_run = m_new;

        const uint4 vraw = *reinterpret_cast<const uint4*>(v_cache + kv_off);
        __nv_bfloat162 v0, v1, v2, v3;
        std::memcpy(&v0, &vraw.x, sizeof(v0)); std::memcpy(&v1, &vraw.y, sizeof(v1));
        std::memcpy(&v2, &vraw.z, sizeof(v2)); std::memcpy(&v3, &vraw.w, sizeof(v3));
        const float2 vf0 = __bfloat1622float2(v0), vf1 = __bfloat1622float2(v1);
        const float2 vf2 = __bfloat1622float2(v2), vf3 = __bfloat1622float2(v3);

        o0 = fmaf(o0, alpha, p * vf0.x); o1 = fmaf(o1, alpha, p * vf0.y);
        o2 = fmaf(o2, alpha, p * vf1.x); o3 = fmaf(o3, alpha, p * vf1.y);
        o4 = fmaf(o4, alpha, p * vf2.x); o5 = fmaf(o5, alpha, p * vf2.y);
        o6 = fmaf(o6, alpha, p * vf3.x); o7 = fmaf(o7, alpha, p * vf3.y);
    }

    if (lane == 0) {
        partial_m[ml_idx] = m_run;
        partial_l[ml_idx] = l_run;
    }
    float* po = partial_o + ml_idx * 256u + static_cast<std::size_t>(lane) * 8u;
    *reinterpret_cast<float4*>(po + 0) = make_float4(o0, o1, o2, o3);
    *reinterpret_cast<float4*>(po + 4) = make_float4(o4, o5, o6, o7);
}

// 2b. Full-History Split-K QSA Stage 2 Reduction (1 CTA per (tok, hq), 128 threads = 2 dims/thread, 0 spills)
__global__ void final_qsa_reduce_splitk_kernel(
    const float* __restrict__ partial_m,   // [T, 16, kQsaSplitK]
    const float* __restrict__ partial_l,   // [T, 16, kQsaSplitK]
    const float* __restrict__ partial_o,   // [T, 16, kQsaSplitK, 256]
    __nv_bfloat16* __restrict__ out,       // [T, 16, 256]
    int T) {
    const int head_g = static_cast<int>(blockIdx.x);  // 0..T*16-1
    if (head_g >= T * 16) return;
    const int tid = threadIdx.x;  // 0..127 -> dims tid and tid+128

    __shared__ float sm_alpha[kQsaSplitK];
    __shared__ float sm_inv_l;

    if (tid < kQsaSplitK) {
        const std::size_t base_ml = static_cast<std::size_t>(head_g) * kQsaSplitK;
        float m_val = partial_m[base_ml + tid];
        float l_val = partial_l[base_ml + tid];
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
    const float* po_base = partial_o + static_cast<std::size_t>(head_g) * kQsaSplitK * 256u;
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int s = 0; s < kQsaSplitK; ++s) {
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

// 3. Bit-exact Layer-1 PLE Dilated Conv State Rewind + Accepted-Step Replay (n_keep in {1, 2})
__global__ void final_ple_conv_rewind_replay_kernel(
    const float* __restrict__ snap_conv,   // [9, 8192]
    const float* __restrict__ convin_t3,   // [3, 8192]
    float* __restrict__ live_conv,         // [9, 8192]
    int n_keep) {
    const int ch = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (ch >= 8192) return;
    float h[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = snap_conv[i * 8192 + ch];
    for (int t = 0; t < n_keep; ++t) {
        const float cur = convin_t3[static_cast<std::size_t>(t) * 8192u + static_cast<std::size_t>(ch)];
#pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = cur;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) live_conv[i * 8192 + ch] = h[i];
}

// 4. Batched Argmax over [T, V] BF16 logits -> d_best_ids[T] (T=1..3, 0 spills)
__global__ void final_argmax_bf16_tn_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int V,
    int* __restrict__ best_ids) {
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;  // 0..255
    const __nv_bfloat16* row = logits + static_cast<std::size_t>(tok) * static_cast<std::size_t>(V);

    float best_v = -1.0e30f;
    int   best_i = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = __bfloat162float(row[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }

    __shared__ float s_val[256];
    __shared__ int   s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid] ||
                (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) best_ids[tok] = s_idx[0];
}

// 5. Trained blk.40 MTP Input Fusion Kernel (0 B stack, 0 spills)
__global__ void final_mtp_fuse_input_kernel(
    const __nv_bfloat16* __restrict__ embed_in,     // [T, embed_stride] BF16 (first 2048 used)
    const __nv_bfloat16* __restrict__ h_in,         // [T, 8192] BF16
    const __nv_bfloat16* __restrict__ carry_h_opt,  // optional [8192] BF16 for shifted prefill
    const float* __restrict__ enorm_w,              // [2048] F32 (+1.0 already baked in)
    const float* __restrict__ hnorm_w,              // [8192] F32 (+1.0 already baked in)
    __nv_bfloat16* __restrict__ eh_out,             // [T*4, 4096] if stream_tap else [T, 4096]
    int T,
    int embed_stride,
    int stream_tap,
    float eps) {
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255
    if (tok >= T || tid >= 256) return;

    const __nv_bfloat16* e_src = embed_in + static_cast<std::size_t>(tok) * static_cast<std::size_t>(embed_stride);
    const __nv_bfloat16* h_src = (carry_h_opt != nullptr)
                                     ? ((tok == 0) ? carry_h_opt
                                                   : (h_in + static_cast<std::size_t>(tok - 1) * 8192u))
                                     : (h_in + static_cast<std::size_t>(tok) * 8192u);

    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float e_vals[8];
    float ss_e = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float v = __bfloat162float(e_src[d]);
        e_vals[i] = v;
        ss_e = fmaf(v, v, ss_e);
    }
    ss_e = qwen4::q4sm::eng_detail::warp_sum_32(ss_e);
    if (lane == 0) smem[warp] = ss_e;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = qwen4::q4sm::eng_detail::warp_sum_32(v);
        if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv_e = smem[0];

    __nv_bfloat16 e_hat[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        e_hat[i] = __float2bfloat16_rn(e_vals[i] * inv_e * enorm_w[d]);
    }

    float ss_h = 0.0f;
    for (int c = 0; c < 4; ++c) {
        const __nv_bfloat16* hc = h_src + static_cast<std::size_t>(c) * 2048u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = __bfloat162float(hc[tid + i * 256]);
            ss_h = fmaf(v, v, ss_h);
        }
    }
    ss_h = qwen4::q4sm::eng_detail::warp_sum_32(ss_h);
    if (lane == 0) smem[warp] = ss_h;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = qwen4::q4sm::eng_detail::warp_sum_32(v);
        if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 8192.0f) + eps);
    }
    __syncthreads();
    const float inv_h = smem[0];

    if (stream_tap != 0) {
        for (int c = 0; c < 4; ++c) {
            const std::size_t row = static_cast<std::size_t>(tok) * 4u + static_cast<std::size_t>(c);
            __nv_bfloat16* dst = eh_out + row * 4096u;
            const __nv_bfloat16* hc = h_src + static_cast<std::size_t>(c) * 2048u;
            const float* hw = hnorm_w + static_cast<std::size_t>(c) * 2048u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = tid + i * 256;
                dst[d]        = e_hat[i];
                dst[2048 + d] = __float2bfloat16_rn(__bfloat162float(hc[d]) * inv_h * hw[d]);
            }
        }
    } else {
        __nv_bfloat16* dst = eh_out + static_cast<std::size_t>(tok) * 4096u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = tid + i * 256;
            float avg = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int idx = c * 2048 + d;
                avg = fmaf(__bfloat162float(h_src[idx]) * inv_h, hnorm_w[idx], avg);
            }
            dst[d]        = e_hat[i];
            dst[2048 + d] = __float2bfloat16_rn(avg * 0.25f);
        }
    }
}

// 5b. Broadcast [T, 2048] -> [T, 4, 2048] (used when --mtp-stream-tap 0)
__global__ void final_mtp_broadcast_4streams_kernel(
    const __nv_bfloat16* __restrict__ src_Tx2048,
    __nv_bfloat16* __restrict__ dst_Tx8192,
    int T) {
    const int tok = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (tok >= T || d >= 2048) return;
    const __nv_bfloat16 v = src_Tx2048[static_cast<std::size_t>(tok) * 2048u + d];
    __nv_bfloat16* dst = dst_Tx8192 + static_cast<std::size_t>(tok) * 8192u + d;
    dst[0] = v; dst[2048] = v; dst[4096] = v; dst[6144] = v;
}

// 5c. Extract first 2048-dim embedding vector from [T, 8192] HC-expanded prefill input -> [T, 2048]
__global__ void final_extract_embed_from_hc_kernel(
    const __nv_bfloat16* __restrict__ R_hc_Tx8192,
    __nv_bfloat16* __restrict__ emb_Tx2048,
    int T) {
    const int tok = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (tok >= T || d >= 2048) return;
    emb_Tx2048[static_cast<std::size_t>(tok) * 2048u + d] =
        R_hc_Tx8192[static_cast<std::size_t>(tok) * 8192u + d];
}

// 5d. WHT-64 Activation Hessian Diagonal Collector (imatrix for E8P_G64, 0 B stack / 0 spill)
__global__ void final_accum_wht64_sq_kernel(
    const __nv_bfloat16* __restrict__ x_Tx2048,
    int T,
    float* __restrict__ accum_2048) {
    const int blk  = static_cast<int>(blockIdx.x);  // 0..31 (32 blocks x 64 = 2048)
    const int lane = static_cast<int>(threadIdx.x); // 0..31 (2 elems/lane -> 64)
    if (blk >= 32 || lane >= 32) return;

    float s0 = 0.0f, s1 = 0.0f;
    const int d0 = blk * 64 + lane * 2;
    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = x_Tx2048 + static_cast<std::size_t>(t) * 2048u + d0;
        float v0 = __bfloat162float(row[0]);
        float v1 = __bfloat162float(row[1]);
        const float a = v0 + v1;
        const float b = v0 - v1;
        v0 = a; v1 = b;
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
            const bool hi  = ((lane & mask) != 0);
            v0 = hi ? (o0 - v0) : (o0 + v0);
            v1 = hi ? (o1 - v1) : (o1 + v1);
        }
        v0 *= 0.125f;
        v1 *= 0.125f;
        s0 = fmaf(v0, v0, s0);
        s1 = fmaf(v1, v1, s1);
    }
    accum_2048[d0 + 0] += s0;
    accum_2048[d0 + 1] += s1;
}

}  // namespace qwen4::q4sm_final::detail
