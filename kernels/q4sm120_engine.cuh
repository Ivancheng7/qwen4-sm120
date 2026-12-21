#pragma once

#include "gdn_prefill_wb.cuh"
#include "gemm_nvfp4_wb.cuh"
#include "q4sm120_hadamard_kernels.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/engram_async_opt.cuh"
#include "qwen4_sm120/fusion.cuh"
#include "qwen4_sm120/gemm.cuh"
#include "qwen4_sm120/moe_system.cuh"
#include "qwen4_sm120/q4sm120_format.h"
#include "qwen4_sm120/sequence.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// =============================================================================
// .q4sm120 Unified Zero-cuBLAS Native Engine (RTX 5060 Ti sm_120a)
//
// Unites ALL verified white-box breakthrough kernels in one native engine:
//   - Dense / HC / Shared / LM-Head Prefill : gemm_nvfp4_wb (332.3 TF TMA+OMMA)
//   - Dense / HC / Shared / LM-Head Decode  : gemv_nvfp4_raw_bf16 (0 extra VRAM)
//   - GDN Linear Attention (30/40 layers)   : gdn_prefill_wb_ex (0.824 ms 8K, 0 B WS)
//                                             + gdn_decode_precomputed_gate
//   - QSA Sparse Attention (10/40 layers)   : qsa_flash_prefill_causal
//                                             + qsa_sparse_decode (16.4 us TC Decode)
//   - 256-Expert Routed MoE (HQ2/HQ3_G32)   : LUT-free Hadamard WHT-64/32
//                                             + Fused 8-Expert Batched Decode GEMV
//                                             + Fused Gate+Up+SiLU / Down TC MMA Prefill
//   - Engram / PLE Sidecar                  : EngramAsyncOpt (io_uring QD=16 O_DIRECT)
//
// Core linkage: libcudart ONLY (zero cuBLAS / cuDNN / CUTLASS / FlashInfer).
// Streaming loader keeps Host VmHWM <= 300 MiB and GPU StaticArena <= 13.0 GiB.
// =============================================================================

namespace qwen4::q4sm {

namespace eng_detail {

__host__ __device__ __forceinline__ int div_up(int a, int b) {
    return (a + b - 1) / b;
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return x * sigmoid_f(x);
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float warp_sum_32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// 1. Grouped 4-Stream Hyper-Connection RMSNorm ([T, 4, 2048] BF16 -> BF16)
__global__ void q4sm_hc_grouped_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    __nv_bfloat16* __restrict__ xn_out,
    int T,
    float eps) {
    const int tok = static_cast<int>(blockIdx.x);
    const int c   = static_cast<int>(blockIdx.y);
    if (tok >= T) return;

    const int tid = threadIdx.x;  // 0..255 (8 elems/thread = 2048)
    const std::size_t off = (static_cast<std::size_t>(tok) * 4u + static_cast<std::size_t>(c)) * 2048u;
    const __nv_bfloat16* x = res_hc + off;
    const float*         w = w_norm + static_cast<std::size_t>(c) * 2048u;
    __nv_bfloat16*       y = xn_out + off;

    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float v = __bfloat162float(x[d]);
        vals[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum_32(ss);
    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_sum_32(v);
        if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = smem[0];

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        y[d] = __float2bfloat16_rn(vals[i] * inv * w[d]);
    }
}

// 2. HC SiLU(lo * 0.25) + split inject[4] * 0.25
__global__ void q4sm_hc_silu_split_scale_kernel(
    const __nv_bfloat16* __restrict__ lo_inject,
    __nv_bfloat16* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int T,
    int stride_in) {
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;  // 0..255
    if (tok >= T) return;

    const __nv_bfloat16* src = lo_inject + static_cast<std::size_t>(tok) * static_cast<std::size_t>(stride_in);
    const float v = __bfloat162float(src[tid]) * 0.25f;
    lo_out[static_cast<std::size_t>(tok) * 256u + tid] = __float2bfloat16_rn(silu_f(v));
    if (inject_out != nullptr && tid < 4) {
        inject_out[static_cast<std::size_t>(tok) * 4u + tid] = __bfloat162float(src[256 + tid]) * 0.25f;
    }
}

// 3. HC Pre-Gate Mean: x_branch = 0.25 * sum_{c=0..3} xn[c] * sigmoid(gate[c])
__global__ void q4sm_hc_pre_gate_mean_kernel(
    const __nv_bfloat16* __restrict__ xn,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ x_out,
    int T) {
    const int tok = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (tok >= T || d >= 2048) return;

    const std::size_t base = static_cast<std::size_t>(tok) * 8192u + static_cast<std::size_t>(d);
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const std::size_t idx = base + static_cast<std::size_t>(c) * 2048u;
        sum = fmaf(__bfloat162float(xn[idx]), sigmoid_f(__bfloat162float(gate[idx])), sum);
    }
    x_out[static_cast<std::size_t>(tok) * 2048u + d] = __float2bfloat16_rn(sum * 0.25f);
}

// 3b. HC Pre-Gate Mean (FP32 pre-sigmoided gate -> exact parity with T=1 Decode!)
__global__ void q4sm_hc_pre_gate_mean_f32_kernel(
    const __nv_bfloat16* __restrict__ xn,
    const float* __restrict__ gate_sig_f32,
    __nv_bfloat16* __restrict__ x_out,
    int T) {
    const int tok = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (tok >= T || d >= 2048) return;

    const std::size_t base = static_cast<std::size_t>(tok) * 8192u + static_cast<std::size_t>(d);
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const std::size_t idx = base + static_cast<std::size_t>(c) * 2048u;
        sum = fmaf(__bfloat162float(xn[idx]), gate_sig_f32[idx], sum);
    }
    x_out[static_cast<std::size_t>(tok) * 2048u + d] = __float2bfloat16_rn(sum * 0.25f);
}

// 4. HC Post-Combine: R_hc[c] += 2 * sigmoid(inject[c]) * block_out
__global__ void q4sm_hc_post_combine_kernel(
    __nv_bfloat16* __restrict__ res_hc,
    const __nv_bfloat16* __restrict__ block_out,
    const float* __restrict__ inject,
    int T) {
    const int tok = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (tok >= T || d >= 2048) return;

    const float bo   = __bfloat162float(block_out[static_cast<std::size_t>(tok) * 2048u + d]);
    const float* inj = inject + static_cast<std::size_t>(tok) * 4u;
    __nv_bfloat16* r = res_hc + static_cast<std::size_t>(tok) * 8192u + d;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float w = 2.0f * sigmoid_f(inj[c]);
        r[c * 2048] = __float2bfloat16_rn(fmaf(w, bo, __bfloat162float(r[c * 2048])));
    }
}

// 5. GDN Beta & Log-Decay Gate (ba_f32 [T, 64] = [beta_32 | alpha_32], ssm_a already -exp(A_log))
__global__ void q4sm_gdn_beta_gate_f32_kernel(
    const float* __restrict__ ba,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int T) {
    const int tok = static_cast<int>(blockIdx.x);
    const int h   = threadIdx.x;
    if (tok >= T || h >= 32) return;
    const float* row = ba + static_cast<std::size_t>(tok) * 64u;
    beta_out[static_cast<std::size_t>(tok) * 32u + h] = sigmoid_f(row[h]);
    g_out[static_cast<std::size_t>(tok) * 32u + h]    = softplus_f(row[32 + h] + dt_bias[h]) * ssm_a[h];
}

// 6. Fused GDN Causal Conv1D (k=4, F32 weights [8192, 4]) + SiLU + QKV Split + Z Extract!
//    Bit-identical for T=1 Decode and T>1 Prefill!
//    in_qkvz: [T, 12288] = [QKV(8192) | Z(4096)] per token.
//    conv_state: [3, 8192] FP32 shift register (s0=t-3, s1=t-2, s2=t-1).
__global__ void q4sm_gdn_conv1d_silu_split_kernel(
    const __nv_bfloat16* __restrict__ in_qkvz,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ z_out,
    int T) {
    const int ch = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (ch >= 8192) return;

    const float w0 = conv_w[static_cast<std::size_t>(ch) * 4u + 0u];
    const float w1 = conv_w[static_cast<std::size_t>(ch) * 4u + 1u];
    const float w2 = conv_w[static_cast<std::size_t>(ch) * 4u + 2u];
    const float w3 = conv_w[static_cast<std::size_t>(ch) * 4u + 3u];

    float s0 = conv_state[0 * 8192 + ch];
    float s1 = conv_state[1 * 8192 + ch];
    float s2 = conv_state[2 * 8192 + ch];

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = in_qkvz + static_cast<std::size_t>(t) * 12288u;
        const float x = __bfloat162float(row[ch]);
        const float y = silu_f(fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x))));
        const __nv_bfloat16 yb = __float2bfloat16_rn(y);
        if (ch < 2048) {
            q_out[static_cast<std::size_t>(t) * 2048u + ch] = yb;
        } else if (ch < 4096) {
            k_out[static_cast<std::size_t>(t) * 2048u + (ch - 2048)] = yb;
        } else {
            v_out[static_cast<std::size_t>(t) * 4096u + (ch - 4096)] = yb;
            z_out[static_cast<std::size_t>(t) * 4096u + (ch - 4096)] = row[8192 + (ch - 4096)];
        }
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    conv_state[0 * 8192 + ch] = s0;
    conv_state[1 * 8192 + ch] = s1;
    conv_state[2 * 8192 + ch] = s2;
}

// 7. GDN Head-Wise RMSNorm (D=128) + Sigmoid Output Gate
__global__ void q4sm_gdn_norm_sigmoid_gate_kernel(
    const __nv_bfloat16* __restrict__ attn_out,
    const float* __restrict__ ssm_norm,
    const __nv_bfloat16* __restrict__ z,
    __nv_bfloat16* __restrict__ out_bf16,
    int T,
    float eps) {
    const int warp_g = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warp_g >= T * 32) return;

    const std::size_t off = static_cast<std::size_t>(warp_g) * 128u + static_cast<std::size_t>(lane) * 4u;
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(attn_out[off + i]);
        ss = fmaf(v[i], v[i], ss);
    }
    ss = warp_sum_32(ss);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float nw = ssm_norm[lane * 4 + i];
        const float zv = __bfloat162float(z[off + i]);
        out_bf16[off + i] = __float2bfloat16_rn(v[i] * inv * nw * sigmoid_f(zv));
    }
}

// 8. QSA Head-Wise Q/K RMSNorm (D=256) + NeoX Partial RoPE (64) + Gate Split + KV Cache Append
//    Bit-identical for T=1 Decode and T>1 Prefill!
__global__ void q4sm_qsa_qkv_norm_rope_cache_kernel(
    const __nv_bfloat16* __restrict__ q_full,   // [T, 16, 512] = [q_256 | gate_256]
    const __nv_bfloat16* __restrict__ k_raw,    // [T, 2, 256]
    const __nv_bfloat16* __restrict__ v_raw,    // [T, 2, 256]
    const float* __restrict__ q_norm_w,         // [256]
    const float* __restrict__ k_norm_w,         // [256]
    __nv_bfloat16* __restrict__ q_out,          // [T, 16, 256]
    __nv_bfloat16* __restrict__ gate_out,       // [T, 16, 256]
    __nv_bfloat16* __restrict__ k_cache,        // [max_seq, 2, 256]
    __nv_bfloat16* __restrict__ v_cache,        // [max_seq, 2, 256]
    int T,
    int pos_offset,
    float eps,
    float rope_theta) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int hid  = static_cast<int>(blockIdx.y);  // 0..15: Q+gate; 16..17: K+V
    const int lane = threadIdx.x;                   // 0..31 (8 elems/lane -> 256 dims)
    if (tok >= T || lane >= 32) return;

    const int pos = pos_offset + tok;
    const float freq = powf(rope_theta, -2.0f * static_cast<float>(lane) / 64.0f);
    float s_th, c_th;
    qwen4::rope_sincos_accurate(pos, freq, &s_th, &c_th);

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
        ss = warp_sum_32(ss);
        const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] *= inv * q_norm_w[i * 32 + lane];
        }
        // NeoX partial RoPE on dims [0..63]: pair (lane, lane+32) = (vals[0], vals[1])
        const float q0 = vals[0];
        const float q1 = vals[1];
        vals[0] = q0 * c_th - q1 * s_th;
        vals[1] = q0 * s_th + q1 * c_th;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_dst[i * 32 + lane] = __float2bfloat16_rn(vals[i]);
        }
    } else {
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
        ss = warp_sum_32(ss);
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

__global__ void q4sm_qsa_apply_gate_kernel(
    __nv_bfloat16* __restrict__ qsa_o,
    const __nv_bfloat16* __restrict__ q_gate,
    int n) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < n) {
        qsa_o[idx] = __float2bfloat16_rn(__bfloat162float(qsa_o[idx]) * sigmoid_f(__bfloat162float(q_gate[idx])));
    }
}

// 8b. Exact Cached Causal QSA Attention over Full KV History [0..pos_offset+tok] (0 SMEM, 0 Spills)
//     Used for chunked prefill (pos_offset > 0), exact W4A16 prefill parity, and short-ctx T=1 decode (kv_len <= 128).
__global__ void __launch_bounds__(128, 4) q4sm_qsa_attend_causal_cached_kernel(
    const __nv_bfloat16* __restrict__ q,        // [T, 16, 256] BF16
    const __nv_bfloat16* __restrict__ k_cache,  // [max_seq, 2, 256] BF16
    const __nv_bfloat16* __restrict__ v_cache,  // [max_seq, 2, 256] BF16
    __nv_bfloat16* __restrict__ out,            // [T, 16, 256] BF16
    int T,
    int pos_offset) {
    const int warp_g = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warp_g >= T * 16) return;

    const int tok    = warp_g >> 4;
    const int hq     = warp_g & 15;
    const int hkv    = hq >> 3;
    const int kv_len = pos_offset + tok + 1;

    const std::size_t q_off = (static_cast<std::size_t>(tok) * 16u + static_cast<std::size_t>(hq)) * 256u +
                              static_cast<std::size_t>(lane) * 8u;
    const uint4 qraw = *reinterpret_cast<const uint4*>(q + q_off);
    __nv_bfloat162 q0, q1, q2, q3;
    std::memcpy(&q0, &qraw.x, sizeof(q0));
    std::memcpy(&q1, &qraw.y, sizeof(q1));
    std::memcpy(&q2, &qraw.z, sizeof(q2));
    std::memcpy(&q3, &qraw.w, sizeof(q3));
    const float2 qf0 = __bfloat1622float2(q0);
    const float2 qf1 = __bfloat1622float2(q1);
    const float2 qf2 = __bfloat1622float2(q2);
    const float2 qf3 = __bfloat1622float2(q3);

    float m_run = -1.0e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)

    for (int kp = 0; kp < kv_len; ++kp) {
        const std::size_t kv_off = (static_cast<std::size_t>(kp) * 2u + static_cast<std::size_t>(hkv)) * 256u +
                                   static_cast<std::size_t>(lane) * 8u;
        const uint4 kraw = *reinterpret_cast<const uint4*>(k_cache + kv_off);
        __nv_bfloat162 k0, k1, k2, k3;
        std::memcpy(&k0, &kraw.x, sizeof(k0));
        std::memcpy(&k1, &kraw.y, sizeof(k1));
        std::memcpy(&k2, &kraw.z, sizeof(k2));
        std::memcpy(&k3, &kraw.w, sizeof(k3));
        const float2 kf0 = __bfloat1622float2(k0);
        const float2 kf1 = __bfloat1622float2(k1);
        const float2 kf2 = __bfloat1622float2(k2);
        const float2 kf3 = __bfloat1622float2(k3);

        const float dot = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y,
                          fmaf(qf1.x, kf1.x, fmaf(qf1.y, kf1.y,
                          fmaf(qf2.x, kf2.x, fmaf(qf2.y, kf2.y,
                          fmaf(qf3.x, kf3.x, qf3.y * kf3.y)))))));
        const float score = warp_sum_32(dot) * kScale;

        const float m_new = fmaxf(m_run, score);
        const float alpha = expf(m_run - m_new);
        const float p     = expf(score - m_new);
        l_run = fmaf(l_run, alpha, p);
        m_run = m_new;

        const uint4 vraw = *reinterpret_cast<const uint4*>(v_cache + kv_off);
        __nv_bfloat162 v0, v1, v2, v3;
        std::memcpy(&v0, &vraw.x, sizeof(v0));
        std::memcpy(&v1, &vraw.y, sizeof(v1));
        std::memcpy(&v2, &vraw.z, sizeof(v2));
        std::memcpy(&v3, &vraw.w, sizeof(v3));
        const float2 vf0 = __bfloat1622float2(v0);
        const float2 vf1 = __bfloat1622float2(v1);
        const float2 vf2 = __bfloat1622float2(v2);
        const float2 vf3 = __bfloat1622float2(v3);

        o0 = fmaf(o0, alpha, p * vf0.x);
        o1 = fmaf(o1, alpha, p * vf0.y);
        o2 = fmaf(o2, alpha, p * vf1.x);
        o3 = fmaf(o3, alpha, p * vf1.y);
        o4 = fmaf(o4, alpha, p * vf2.x);
        o5 = fmaf(o5, alpha, p * vf2.y);
        o6 = fmaf(o6, alpha, p * vf3.x);
        o7 = fmaf(o7, alpha, p * vf3.y);
    }

    const float inv_l = 1.0f / l_run;
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(o4 * inv_l, o5 * inv_l);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(o6 * inv_l, o7 * inv_l);
    uint4 out_u4;
    std::memcpy(&out_u4.x, &b0, sizeof(b0));
    std::memcpy(&out_u4.y, &b1, sizeof(b1));
    std::memcpy(&out_u4.z, &b2, sizeof(b2));
    std::memcpy(&out_u4.w, &b3, sizeof(b3));
    *reinterpret_cast<uint4*>(out + q_off) = out_u4;
}

// 8c. Layer-1 PLE / Engram Gate + Grouped RMSNorm (BF16 inputs -> FP32 gated & conv_in)
//     Bit-identical for T=1 Decode and T>1 Prefill!
__global__ void __launch_bounds__(256, 4) q4sm_ple_gate_and_norm_kernel(
    const __nv_bfloat16* __restrict__ key_raw,     // [T, 4, 2048]
    const __nv_bfloat16* __restrict__ value_raw,   // [T, 2048]
    const __nv_bfloat16* __restrict__ hidden_hc,   // [T, 4, 2048]
    const float* __restrict__ norm_key,            // [4, 2048]
    const float* __restrict__ norm_query,          // [4, 2048]
    const float* __restrict__ norm_conv,           // [4, 2048]
    float* __restrict__ gated_out,                 // [T, 4, 2048]
    float* __restrict__ conv_in_out,               // [T, 4, 2048]
    int T,
    float eps) {
    const int tok = static_cast<int>(blockIdx.x);
    const int c   = static_cast<int>(blockIdx.y);
    if (tok >= T) return;

    const int tid  = threadIdx.x;  // 0..255 (8 elems/thread = 2048)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t hc_off = (static_cast<std::size_t>(tok) * 4u + static_cast<std::size_t>(c)) * 2048u;
    const std::size_t v_off  = static_cast<std::size_t>(tok) * 2048u;

    const uint4 kraw = reinterpret_cast<const uint4*>(key_raw + hc_off)[tid];
    const uint4 qraw = reinterpret_cast<const uint4*>(hidden_hc + hc_off)[tid];
    __nv_bfloat162 k0, k1, k2, k3, q0, q1, q2, q3;
    std::memcpy(&k0, &kraw.x, sizeof(k0)); std::memcpy(&k1, &kraw.y, sizeof(k1));
    std::memcpy(&k2, &kraw.z, sizeof(k2)); std::memcpy(&k3, &kraw.w, sizeof(k3));
    std::memcpy(&q0, &qraw.x, sizeof(q0)); std::memcpy(&q1, &qraw.y, sizeof(q1));
    std::memcpy(&q2, &qraw.z, sizeof(q2)); std::memcpy(&q3, &qraw.w, sizeof(q3));
    const float2 kf0 = __bfloat1622float2(k0), kf1 = __bfloat1622float2(k1);
    const float2 kf2 = __bfloat1622float2(k2), kf3 = __bfloat1622float2(k3);
    const float2 qf0 = __bfloat1622float2(q0), qf1 = __bfloat1622float2(q1);
    const float2 qf2 = __bfloat1622float2(q2), qf3 = __bfloat1622float2(q3);

    float k_ss = kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y +
                 kf2.x * kf2.x + kf2.y * kf2.y + kf3.x * kf3.x + kf3.y * kf3.y;
    float q_ss = qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y +
                 qf2.x * qf2.x + qf2.y * qf2.y + qf3.x * qf3.x + qf3.y * qf3.y;

    k_ss = warp_sum_32(k_ss);
    q_ss = warp_sum_32(q_ss);
    __shared__ float sk[8], sq[8], sd[8];
    if (lane == 0) { sk[warp] = k_ss; sq[warp] = q_ss; }
    __syncthreads();
    if (warp == 0) {
        float vk = (lane < 8) ? sk[lane] : 0.0f;
        float vq = (lane < 8) ? sq[lane] : 0.0f;
        vk = warp_sum_32(vk);
        vq = warp_sum_32(vq);
        if (lane == 0) {
            sk[0] = rsqrtf(vk * (1.0f / 2048.0f) + eps);
            sq[0] = rsqrtf(vq * (1.0f / 2048.0f) + eps);
        }
    }
    __syncthreads();
    const float inv_k = sk[0];
    const float inv_q = sq[0];

    const float4 nka = reinterpret_cast<const float4*>(norm_key + static_cast<std::size_t>(c) * 2048u)[tid * 2 + 0];
    const float4 nkb = reinterpret_cast<const float4*>(norm_key + static_cast<std::size_t>(c) * 2048u)[tid * 2 + 1];
    const float4 nqa = reinterpret_cast<const float4*>(norm_query + static_cast<std::size_t>(c) * 2048u)[tid * 2 + 0];
    const float4 nqb = reinterpret_cast<const float4*>(norm_query + static_cast<std::size_t>(c) * 2048u)[tid * 2 + 1];

    float dot = (kf0.x * inv_k * nka.x) * (qf0.x * inv_q * nqa.x) +
                (kf0.y * inv_k * nka.y) * (qf0.y * inv_q * nqa.y) +
                (kf1.x * inv_k * nka.z) * (qf1.x * inv_q * nqa.z) +
                (kf1.y * inv_k * nka.w) * (qf1.y * inv_q * nqa.w) +
                (kf2.x * inv_k * nkb.x) * (qf2.x * inv_q * nqb.x) +
                (kf2.y * inv_k * nkb.y) * (qf2.y * inv_q * nqb.y) +
                (kf3.x * inv_k * nkb.z) * (qf3.x * inv_q * nqb.z) +
                (kf3.y * inv_k * nkb.w) * (qf3.y * inv_q * nqb.w);
    dot = warp_sum_32(dot);
    if (lane == 0) sd[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float vs = (lane < 8) ? sd[lane] : 0.0f;
        vs = warp_sum_32(vs);
        if (lane == 0) {
            const float s   = vs * (1.0f / sqrtf(2048.0f));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            const float mag = sqrtf(fmaxf(fabsf(s), 1.0e-6f));
            sd[0] = sigmoid_f(sgn * mag);
        }
    }
    __syncthreads();
    const float g = sd[0];

    const uint4 vraw = reinterpret_cast<const uint4*>(value_raw + v_off)[tid];
    __nv_bfloat162 v0, v1, v2, v3;
    std::memcpy(&v0, &vraw.x, sizeof(v0)); std::memcpy(&v1, &vraw.y, sizeof(v1));
    std::memcpy(&v2, &vraw.z, sizeof(v2)); std::memcpy(&v3, &vraw.w, sizeof(v3));
    const float2 vf0 = __bfloat1622float2(v0), vf1 = __bfloat1622float2(v1);
    const float2 vf2 = __bfloat1622float2(v2), vf3 = __bfloat1622float2(v3);

    const float4 ga = make_float4(vf0.x * g, vf0.y * g, vf1.x * g, vf1.y * g);
    const float4 gb = make_float4(vf2.x * g, vf2.y * g, vf3.x * g, vf3.y * g);
    reinterpret_cast<float4*>(gated_out + hc_off)[tid * 2 + 0] = ga;
    reinterpret_cast<float4*>(gated_out + hc_off)[tid * 2 + 1] = gb;

    float g_ss = ga.x * ga.x + ga.y * ga.y + ga.z * ga.z + ga.w * ga.w +
                 gb.x * gb.x + gb.y * gb.y + gb.z * gb.z + gb.w * gb.w;
    g_ss = warp_sum_32(g_ss);
    if (lane == 0) sk[warp] = g_ss;
    __syncthreads();
    if (warp == 0) {
        float vg = (lane < 8) ? sk[lane] : 0.0f;
        vg = warp_sum_32(vg);
        if (lane == 0) sk[0] = rsqrtf(vg * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv_g = sk[0];

    const float4 nca = reinterpret_cast<const float4*>(norm_conv + static_cast<std::size_t>(c) * 2048u)[tid * 2 + 0];
    const float4 ncb = reinterpret_cast<const float4*>(norm_conv + static_cast<std::size_t>(c) * 2048u)[tid * 2 + 1];
    reinterpret_cast<float4*>(conv_in_out + hc_off)[tid * 2 + 0] =
        make_float4(ga.x * inv_g * nca.x, ga.y * inv_g * nca.y, ga.z * inv_g * nca.z, ga.w * inv_g * nca.w);
    reinterpret_cast<float4*>(conv_in_out + hc_off)[tid * 2 + 1] =
        make_float4(gb.x * inv_g * ncb.x, gb.y * inv_g * ncb.y, gb.z * inv_g * ncb.z, gb.w * inv_g * ncb.w);
}

// 8d. Layer-1 PLE / Engram Dilated Causal Conv1D (k=4, dilation=3) + Residual Add into BF16 R_hc
//     Bit-identical for T=1 Decode and T>1 Prefill!
__global__ void q4sm_ple_dilated_conv_add_kernel(
    const float* __restrict__ conv_in,     // [T, 8192] FP32
    const float* __restrict__ gated,       // [T, 8192] FP32
    const float* __restrict__ conv_w,      // [8192, 4] FP32
    float* __restrict__ conv_state,        // [9, 8192] FP32
    __nv_bfloat16* __restrict__ res_hc,    // [T, 8192] BF16 (in-place residual add)
    int T) {
    const int ch = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (ch >= 8192) return;

    const float w0 = conv_w[ch * 4 + 0];
    const float w1 = conv_w[ch * 4 + 1];
    const float w2 = conv_w[ch * 4 + 2];
    const float w3 = conv_w[ch * 4 + 3];

    float h0 = conv_state[0 * 8192 + ch];
    float h1 = conv_state[1 * 8192 + ch];
    float h2 = conv_state[2 * 8192 + ch];
    float h3 = conv_state[3 * 8192 + ch];
    float h4 = conv_state[4 * 8192 + ch];
    float h5 = conv_state[5 * 8192 + ch];
    float h6 = conv_state[6 * 8192 + ch];
    float h7 = conv_state[7 * 8192 + ch];
    float h8 = conv_state[8 * 8192 + ch];

    for (int t = 0; t < T; ++t) {
        const std::size_t idx = static_cast<std::size_t>(t) * 8192u + static_cast<std::size_t>(ch);
        const float cur = conv_in[idx];
        const float y   = fmaf(w0, h0, fmaf(w1, h3, fmaf(w2, h6, w3 * cur)));
        const float r   = __bfloat162float(res_hc[idx]) + gated[idx] + silu_f(y);
        res_hc[idx]     = __float2bfloat16_rn(r);
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5;
        h5 = h6; h6 = h7; h7 = h8; h8 = cur;
    }

    conv_state[0 * 8192 + ch] = h0;
    conv_state[1 * 8192 + ch] = h1;
    conv_state[2 * 8192 + ch] = h2;
    conv_state[3 * 8192 + ch] = h3;
    conv_state[4 * 8192 + ch] = h4;
    conv_state[5 * 8192 + ch] = h5;
    conv_state[6 * 8192 + ch] = h6;
    conv_state[7 * 8192 + ch] = h7;
    conv_state[8 * 8192 + ch] = h8;
}

__global__ void q4sm_shared_gate_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int T,
    int H) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= T) return;
    const __nv_bfloat16* xr = x + static_cast<std::size_t>(tok) * H;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        acc = fmaf(__bfloat162float(xr[i]), w[i], acc);
    }
    acc = warp_sum_32(acc);
    __shared__ float smem[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_sum_32(v);
        if (lane == 0) out[tok] = sigmoid_f(v);
    }
}

__global__ void q4sm_silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ out,
    int n) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < n) {
        out[idx] = __float2bfloat16_rn(silu_f(__bfloat162float(g[idx])) * __bfloat162float(u[idx]));
    }
}

__global__ void q4sm_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ in,
    float* __restrict__ out,
    int n) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < n) out[idx] = __bfloat162float(in[idx]);
}

__global__ void q4sm_engram_add_stream0_kernel(
    __nv_bfloat16* __restrict__ R_hc,
    const __nv_bfloat16* __restrict__ engram_vec,
    float scale,
    int H) {
    const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (d < H) {
        const float ev = __bfloat162float(engram_vec[d]) * scale;
        for (int c = 0; c < 4; ++c) {
            R_hc[c * H + d] = __float2bfloat16_rn(__bfloat162float(R_hc[c * H + d]) + ev);
        }
    }
}

// Fast deterministic GPU arena initializer for 40L synthetic benchmark mode (0 MiB host RAM)
__global__ void q4sm_fill_pattern_u32_kernel(std::uint32_t* dst, std::size_t count_u32, std::uint32_t pattern) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count_u32; i += stride) {
        dst[i] = pattern;
    }
}

__global__ void q4sm_fill_f32_kernel(float* dst, std::size_t count, float val) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) dst[idx] = val;
}

__global__ void q4sm_fill_bf16_kernel(__nv_bfloat16* dst, std::size_t count, float val) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) dst[idx] = __float2bfloat16_rn(val);
}

inline void fill_u32_gpu(void* ptr, std::size_t bytes, std::uint32_t pattern, cudaStream_t stream = 0) {
    const std::size_t n = bytes / 4u;
    if (n == 0) return;
    const int blocks = static_cast<int>(std::min<std::size_t>((n + 255u) / 256u, 65535u));
    q4sm_fill_pattern_u32_kernel<<<blocks, 256, 0, stream>>>(static_cast<std::uint32_t*>(ptr), n, pattern);
}

}  // namespace eng_detail

// =============================================================================
// Tensor & Layer Views (pointing into ONE contiguous GPU StaticArena)
// =============================================================================
struct Q4sm120TensorView {
    const void* d_data   = nullptr;
    const void* d_aux    = nullptr;
    const void* d_scales = nullptr;
    std::uint32_t dtype       = 0;
    std::uint32_t flags       = 0;
    std::uint32_t wht_block   = 0;
    std::uint32_t group_size  = 0;
    std::uint32_t ndim        = 0;
    std::uint32_t shape[4]    = {0, 0, 0, 0};
    float         tensor_scale = 1.0f;
    std::uint64_t data_bytes   = 0;
    std::uint64_t aux_bytes    = 0;
    std::uint64_t scale_bytes  = 0;

    bool valid() const { return d_data != nullptr && data_bytes > 0; }

    HqExpertWeights as_hq_experts() const {
        HqExpertWeights w{};
        w.dtype        = dtype;
        w.wht_block    = static_cast<int>(wht_block);
        w.data         = static_cast<const std::uint8_t*>(d_data);
        w.aux          = static_cast<const std::uint8_t*>(d_aux);
        w.scales       = static_cast<const std::uint16_t*>(d_scales);
        w.tensor_scale = tensor_scale;
        const std::uint64_t N = shape[1];
        const std::uint64_t K = shape[2];
        w.data_stride  = qwen4::fmt::q4sm120_expert_data_stride(dtype, N, K);
        w.aux_stride   = qwen4::fmt::q4sm120_expert_aux_stride(dtype, N, K);
        w.scale_stride = qwen4::fmt::q4sm120_expert_scale_stride(dtype, N, K);
        return w;
    }
};

struct Q4sm120LayerView {
    int  layer_id = 0;
    bool is_qsa   = false;
    bool has_ple  = false;

    // Hyper-Connections
    Q4sm120TensorView hc_attn_norm;
    Q4sm120TensorView hc_attn_down_inject;
    Q4sm120TensorView hc_attn_up;
    Q4sm120TensorView hc_ffn_norm;
    Q4sm120TensorView hc_ffn_down_inject;
    Q4sm120TensorView hc_ffn_up;

    // GDN
    Q4sm120TensorView gdn_in_proj_qkvz;
    Q4sm120TensorView gdn_in_proj_ba;
    Q4sm120TensorView gdn_conv1d;
    Q4sm120TensorView gdn_ssm_a;
    Q4sm120TensorView gdn_dt_bias;
    Q4sm120TensorView gdn_norm;
    Q4sm120TensorView gdn_out_proj;

    // QSA
    Q4sm120TensorView qsa_q_proj;
    Q4sm120TensorView qsa_k_proj;
    Q4sm120TensorView qsa_v_proj;
    Q4sm120TensorView qsa_o_proj;
    Q4sm120TensorView qsa_q_norm;
    Q4sm120TensorView qsa_k_norm;
    Q4sm120TensorView qsa_idx_q_proj;
    Q4sm120TensorView qsa_idx_k_proj;
    Q4sm120TensorView qsa_idx_q_norm;
    Q4sm120TensorView qsa_idx_k_norm;

    // PLE (Layer 1)
    Q4sm120TensorView ple_key_proj;
    Q4sm120TensorView ple_value_proj;
    Q4sm120TensorView ple_conv1d;
    Q4sm120TensorView ple_norm_conv;
    Q4sm120TensorView ple_norm_key;
    Q4sm120TensorView ple_norm_query;

    // MoE
    Q4sm120TensorView moe_router;
    Q4sm120TensorView moe_shared_gate_inp;
    Q4sm120TensorView moe_shared_gate;
    Q4sm120TensorView moe_shared_up;
    Q4sm120TensorView moe_shared_down;
    Q4sm120TensorView moe_routed_gate;
    Q4sm120TensorView moe_routed_up;
    Q4sm120TensorView moe_routed_down;
};

// =============================================================================
// Streaming .q4sm120 Model Loader + GPU StaticArena Manager (VmHWM <= 300 MiB)
// =============================================================================
struct Q4sm120Model {
    qwen4::fmt::Q4sm120FileHeader header{};
    std::vector<qwen4::fmt::Q4sm120TensorEntry> entries;
    std::unordered_map<std::string, Q4sm120TensorView> tensor_map;
    std::vector<Q4sm120LayerView> layers;

    Q4sm120TensorView lm_head;
    Q4sm120TensorView output_hc_norm;
    Q4sm120TensorView output_hc_down;
    Q4sm120TensorView output_hc_up;

    // Host/SSD-resident token embedding entry
    bool has_embed_entry = false;
    qwen4::fmt::Q4sm120TensorEntry embed_entry{};
    int fd = -1;

    void* d_arena = nullptr;
    std::size_t arena_bytes = 0;
    double load_seconds = 0.0;
    bool is_synthetic = false;

    ~Q4sm120Model() { release(); }

    void release() {
        if (d_arena != nullptr) {
            cudaFree(d_arena);
            d_arena = nullptr;
        }
        arena_bytes = 0;
#if defined(__linux__)
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
#endif
        entries.clear();
        tensor_map.clear();
        layers.clear();
    }

    static bool pread_exact(int fd_in, void* dst, std::size_t n, std::uint64_t off) {
#if defined(__linux__)
        std::size_t got = 0;
        auto* p = static_cast<std::uint8_t*>(dst);
        while (got < n) {
            const ssize_t r = pread(fd_in, p + got, n - got, static_cast<off_t>(off + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            got += static_cast<std::size_t>(r);
        }
        return true;
#else
        (void)fd_in; (void)dst; (void)n; (void)off;
        return false;
#endif
    }

    static bool stream_plane_to_gpu(
        int fd_in, std::uint64_t file_off, std::uint64_t nbytes,
        void* d_dst, std::vector<std::uint8_t>& stage) {
        std::uint64_t done = 0;
        auto* gpu_p = static_cast<std::uint8_t*>(d_dst);
        while (done < nbytes) {
            const std::size_t chunk = static_cast<std::size_t>(
                std::min<std::uint64_t>(nbytes - done, static_cast<std::uint64_t>(stage.size())));
            if (!pread_exact(fd_in, stage.data(), chunk, file_off + done)) return false;
            CUDA_CHECK(cudaMemcpy(gpu_p + done, stage.data(), chunk, cudaMemcpyHostToDevice));
            done += chunk;
        }
        return true;
    }

    void bind_canonical_views() {
        auto get = [&](const std::string& name) -> Q4sm120TensorView {
            auto it = tensor_map.find(name);
            return (it != tensor_map.end()) ? it->second : Q4sm120TensorView{};
        };

        lm_head        = get("lm_head.weight");
        output_hc_norm = get("output_hc.norm");
        output_hc_down = get("output_hc.down");
        output_hc_up   = get("output_hc.up");

        const int L = static_cast<int>(header.num_layers);
        const int interval = (header.full_attn_interval > 0) ? static_cast<int>(header.full_attn_interval) : 4;
        layers.assign(L, Q4sm120LayerView{});

        for (int il = 0; il < L; ++il) {
            char pfx[16];
            std::snprintf(pfx, sizeof(pfx), "L%02d.", il);
            std::string P(pfx);
            Q4sm120LayerView& lv = layers[il];
            lv.layer_id = il;
            lv.is_qsa   = ((il % interval) == (interval - 1));
            lv.has_ple  = (il == static_cast<int>(header.ple_layer_id));

            lv.hc_attn_norm        = get(P + "hc_attn.norm");
            lv.hc_attn_down_inject = get(P + "hc_attn.down_inject");
            lv.hc_attn_up          = get(P + "hc_attn.up");
            lv.hc_ffn_norm         = get(P + "hc_ffn.norm");
            lv.hc_ffn_down_inject  = get(P + "hc_ffn.down_inject");
            lv.hc_ffn_up           = get(P + "hc_ffn.up");

            if (!lv.is_qsa) {
                lv.gdn_in_proj_qkvz = get(P + "gdn.in_proj_qkvz");
                lv.gdn_in_proj_ba   = get(P + "gdn.in_proj_ba");
                lv.gdn_conv1d       = get(P + "gdn.conv1d");
                lv.gdn_ssm_a        = get(P + "gdn.ssm_a");
                lv.gdn_dt_bias      = get(P + "gdn.dt_bias");
                lv.gdn_norm         = get(P + "gdn.norm");
                lv.gdn_out_proj     = get(P + "gdn.out_proj");
            } else {
                lv.qsa_q_proj     = get(P + "qsa.q_proj");
                lv.qsa_k_proj     = get(P + "qsa.k_proj");
                lv.qsa_v_proj     = get(P + "qsa.v_proj");
                lv.qsa_o_proj     = get(P + "qsa.o_proj");
                lv.qsa_q_norm     = get(P + "qsa.q_norm");
                lv.qsa_k_norm     = get(P + "qsa.k_norm");
                lv.qsa_idx_q_proj = get(P + "qsa.indexer_q_proj");
                lv.qsa_idx_k_proj = get(P + "qsa.indexer_k_proj");
                lv.qsa_idx_q_norm = get(P + "qsa.indexer_q_norm");
                lv.qsa_idx_k_norm = get(P + "qsa.indexer_k_norm");
            }

            if (lv.has_ple) {
                lv.ple_key_proj   = get(P + "ple.key_proj");
                lv.ple_value_proj = get(P + "ple.value_proj");
                lv.ple_conv1d     = get(P + "ple.conv1d");
                lv.ple_norm_conv  = get(P + "ple.norm_conv");
                lv.ple_norm_key   = get(P + "ple.norm_key");
                lv.ple_norm_query = get(P + "ple.norm_query");
            }

            lv.moe_router          = get(P + "moe.router");
            lv.moe_shared_gate_inp = get(P + "moe.shared_gate_inp");
            lv.moe_shared_gate     = get(P + "moe.shared.gate");
            lv.moe_shared_up       = get(P + "moe.shared.up");
            lv.moe_shared_down     = get(P + "moe.shared.down");
            lv.moe_routed_gate     = get(P + "moe.routed.gate");
            lv.moe_routed_up       = get(P + "moe.routed.up");
            lv.moe_routed_down     = get(P + "moe.routed.down");
        }
    }

    bool load_from_file(const std::string& path) {
        release();
#if !defined(__linux__)
        (void)path;
        return false;
#else
        const auto t0 = std::chrono::steady_clock::now();
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr, "[ERROR] Q4sm120Model: cannot open %s\n", path.c_str());
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(header))) {
            std::fprintf(stderr, "[ERROR] Q4sm120Model: file too small or fstat failed on %s\n", path.c_str());
            release();
            return false;
        }
        const std::uint64_t file_size = static_cast<std::uint64_t>(st.st_size);
        if (!pread_exact(fd, &header, sizeof(header), 0)) {
            std::fprintf(stderr, "[ERROR] Q4sm120Model: failed reading header\n");
            release();
            return false;
        }
        constexpr std::uint32_t kMaxTensors = 131072u;
        constexpr std::uint32_t kMaxLayers  = 256u;
        if (std::memcmp(header.magic, qwen4::fmt::Q4SM120_MAGIC, 8) != 0 ||
            header.version != qwen4::fmt::Q4SM120_VERSION ||
            header.header_bytes != sizeof(header) ||
            header.tensor_entry_bytes != sizeof(qwen4::fmt::Q4sm120TensorEntry)) {
            std::fprintf(stderr, "[ERROR] Q4sm120Model: invalid magic/version/header in %s\n", path.c_str());
            release();
            return false;
        }
        if (header.num_tensors == 0u || header.num_tensors > kMaxTensors || header.num_layers > kMaxLayers) {
            std::fprintf(stderr, "[ERROR] Q4sm120Model: invalid num_tensors=%u or num_layers=%u in %s\n",
                         header.num_tensors, header.num_layers, path.c_str());
            release();
            return false;
        }
        const std::uint64_t dir_bytes =
            static_cast<std::uint64_t>(header.num_tensors) * sizeof(qwen4::fmt::Q4sm120TensorEntry);
        if ((header.table_offset % qwen4::fmt::Q4SM120_ALIGNMENT) != 0u ||
            header.table_offset > file_size ||
            dir_bytes > file_size - header.table_offset) {
            std::fprintf(stderr, "[ERROR] Q4sm120Model: tensor directory out of bounds/unaligned in %s\n", path.c_str());
            release();
            return false;
        }

        entries.resize(header.num_tensors);
        if (!pread_exact(fd, entries.data(), static_cast<std::size_t>(dir_bytes), header.table_offset)) {
            std::fprintf(stderr, "[ERROR] Q4sm120Model: failed reading tensor directory\n");
            release();
            return false;
        }

        // Validate every entry (NUL-terminated name, 4096-byte plane alignment, overflow-safe bounds)
        auto check_plane = [&](std::uint64_t poff, std::uint64_t pbytes, const char* label, std::size_t idx) -> bool {
            if (pbytes == 0u) return true;
            if ((poff % qwen4::fmt::Q4SM120_ALIGNMENT) != 0u) {
                std::fprintf(stderr, "[ERROR] Q4sm120Model: entry %zu %s_offset=%llu not 4096-byte aligned\n",
                             idx, label, static_cast<unsigned long long>(poff));
                return false;
            }
            if (poff > file_size || pbytes > file_size - poff) {
                std::fprintf(stderr, "[ERROR] Q4sm120Model: entry %zu %s plane [%llu +%llu] exceeds file_size=%llu\n",
                             idx, label, static_cast<unsigned long long>(poff),
                             static_cast<unsigned long long>(pbytes), static_cast<unsigned long long>(file_size));
                return false;
            }
            return true;
        };

        // Compute exact GPU StaticArena size (4096-aligned per plane)
        std::size_t total_gpu = 0;
        for (std::size_t idx = 0; idx < entries.size(); ++idx) {
            const auto& e = entries[idx];
            if (std::memchr(e.name, '\0', sizeof(e.name)) == nullptr) {
                std::fprintf(stderr, "[ERROR] Q4sm120Model: entry %zu name is not NUL-terminated\n", idx);
                release();
                return false;
            }
            if (e.ndim > 4u) {
                std::fprintf(stderr, "[ERROR] Q4sm120Model: entry %zu (%s) invalid ndim=%u\n", idx, e.name, e.ndim);
                release();
                return false;
            }
            if (!check_plane(e.data_offset, e.data_bytes, "data", idx) ||
                !check_plane(e.aux_offset, e.aux_bytes, "aux", idx) ||
                !check_plane(e.scale_offset, e.scale_bytes, "scale", idx)) {
                release();
                return false;
            }
            const bool host_only = ((e.flags & qwen4::fmt::Q4SM120_TFLAG_HOST_ONLY) != 0u);
            if (host_only) {
                if (std::strcmp(e.name, "embed_tokens.weight") == 0) {
                    embed_entry = e;
                    has_embed_entry = true;
                }
                continue;
            }
            const std::uint64_t aligned_b = qwen4::fmt::q4sm120_entry_aligned_bytes(e);
            if (aligned_b > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() - total_gpu)) {
                std::fprintf(stderr, "[ERROR] Q4sm120Model: GPU arena size overflow\n");
                release();
                return false;
            }
            total_gpu += static_cast<std::size_t>(aligned_b);
        }

        arena_bytes = total_gpu;
        CUDA_CHECK(cudaMalloc(&d_arena, std::max<std::size_t>(arena_bytes, 4096u)));

        // Stream plane-by-plane with fixed 16 MiB host staging buffer -> VmHWM <= 150 MiB!
        std::vector<std::uint8_t> stage(16u * 1024u * 1024u);
        auto* gpu_base = static_cast<std::uint8_t*>(d_arena);
        std::size_t off = 0;

        for (const auto& e : entries) {
            if ((e.flags & qwen4::fmt::Q4SM120_TFLAG_HOST_ONLY) != 0u) continue;
            Q4sm120TensorView v{};
            v.dtype        = e.dtype;
            v.flags        = e.flags;
            v.wht_block    = e.wht_block;
            v.group_size   = e.group_size;
            v.ndim         = e.ndim;
            for (int i = 0; i < 4; ++i) v.shape[i] = e.shape[i];
            v.tensor_scale = e.tensor_scale;
            v.data_bytes   = e.data_bytes;
            v.aux_bytes    = e.aux_bytes;
            v.scale_bytes  = e.scale_bytes;

            if (e.data_bytes > 0) {
                v.d_data = gpu_base + off;
                if (!stream_plane_to_gpu(fd, e.data_offset, e.data_bytes, gpu_base + off, stage)) {
                    std::fprintf(stderr, "[ERROR] Q4sm120Model: failed streaming data for %s\n", e.name);
                    return false;
                }
                off += static_cast<std::size_t>(qwen4::fmt::q4sm120_align_up(e.data_bytes));
            }
            if (e.aux_bytes > 0) {
                v.d_aux = gpu_base + off;
                if (!stream_plane_to_gpu(fd, e.aux_offset, e.aux_bytes, gpu_base + off, stage)) {
                    std::fprintf(stderr, "[ERROR] Q4sm120Model: failed streaming aux for %s\n", e.name);
                    return false;
                }
                off += static_cast<std::size_t>(qwen4::fmt::q4sm120_align_up(e.aux_bytes));
            }
            if (e.scale_bytes > 0) {
                v.d_scales = gpu_base + off;
                if (!stream_plane_to_gpu(fd, e.scale_offset, e.scale_bytes, gpu_base + off, stage)) {
                    std::fprintf(stderr, "[ERROR] Q4sm120Model: failed streaming scales for %s\n", e.name);
                    return false;
                }
                off += static_cast<std::size_t>(qwen4::fmt::q4sm120_align_up(e.scale_bytes));
            }
            tensor_map[std::string(e.name)] = v;
        }

        bind_canonical_views();
        is_synthetic = false;
        const auto t1 = std::chrono::steady_clock::now();
        load_seconds = std::chrono::duration<double>(t1 - t0).count();
        return true;
#endif
    }

    // Pure-CPU SSD-backed single-vector token embedding decode -> h_out_2048 [2048] BF16 (0 CUDA sync, 0 heap alloc!)
    bool read_embed_row_bf16_host(int token_id, __nv_bfloat16* h_out_2048) const {
        if (!has_embed_entry || fd < 0) return false;
        const int vocab = static_cast<int>(embed_entry.shape[0]);
        const int H     = static_cast<int>(embed_entry.shape[1]);
        if (token_id < 0 || token_id >= vocab || H != 2048) return false;
        if (embed_entry.dtype == qwen4::fmt::Q4SM120_DTYPE_BF16) {
            if (!pread_exact(fd, h_out_2048, 2048u * 2u,
                             embed_entry.data_offset + static_cast<std::uint64_t>(token_id) * 2048u * 2u)) return false;
        } else if (embed_entry.dtype == qwen4::fmt::Q4SM120_DTYPE_F32) {
            float tmp[2048];
            if (!pread_exact(fd, tmp, 2048u * 4u,
                             embed_entry.data_offset + static_cast<std::uint64_t>(token_id) * 2048u * 4u)) return false;
            for (int i = 0; i < 2048; ++i) h_out_2048[i] = __float2bfloat16_rn(tmp[i]);
        } else if (embed_entry.dtype == qwen4::fmt::Q4SM120_DTYPE_NVFP4) {
            static constexpr float kE2m1[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            std::uint8_t qrow[1024];
            std::uint8_t srow[128];
            if (!pread_exact(fd, qrow, 1024u, embed_entry.data_offset + static_cast<std::uint64_t>(token_id) * 1024u)) return false;
            if (!pread_exact(fd, srow, 128u,  embed_entry.scale_offset + static_cast<std::uint64_t>(token_id) * 128u)) return false;
            for (int g = 0; g < 128; ++g) {
                const int exp = (srow[g] >> 3) & 0xF;
                const int man = srow[g] & 0x7;
                const float sc = (exp == 0 ? std::ldexp(static_cast<float>(man), -9)
                                           : std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7)) * embed_entry.tensor_scale;
                for (int j = 0; j < 8; ++j) {
                    const std::uint8_t b = qrow[g * 8 + j];
                    h_out_2048[g * 16 + j * 2 + 0] = __float2bfloat16_rn(kE2m1[b & 0xF] * sc);
                    h_out_2048[g * 16 + j * 2 + 1] = __float2bfloat16_rn(kE2m1[b >> 4]  * sc);
                }
            }
        } else {
            return false;
        }
        return true;
    }

    // SSD-backed streaming single-vector token embedding lookup -> d_emb_2048 [2048] BF16 (0 heap allocs!)
    bool lookup_embed_vec_bf16(int token_id, __nv_bfloat16* d_emb_2048, cudaStream_t stream = 0) const {
        __nv_bfloat16 row_bf16[2048];
        if (!read_embed_row_bf16_host(token_id, row_bf16)) return false;
        CUDA_CHECK(cudaMemcpyAsync(d_emb_2048, row_bf16, 2048u * 2u, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    // SSD-backed streaming token embedding lookup (0 VRAM, supports NVFP4 / BF16 / F32)
    bool lookup_embed_token_to_hc(int token_id, __nv_bfloat16* d_R_4x2048, cudaStream_t stream = 0) const {
        if (!has_embed_entry || fd < 0) return false;
        const int vocab = static_cast<int>(embed_entry.shape[0]);
        const int H     = static_cast<int>(embed_entry.shape[1]);
        if (token_id < 0 || token_id >= vocab || H != 2048) return false;
        std::vector<__nv_bfloat16> row_bf16(2048u);
        if (embed_entry.dtype == qwen4::fmt::Q4SM120_DTYPE_BF16) {
            if (!pread_exact(fd, row_bf16.data(), 2048u * 2u,
                             embed_entry.data_offset + static_cast<std::uint64_t>(token_id) * 2048u * 2u)) return false;
        } else if (embed_entry.dtype == qwen4::fmt::Q4SM120_DTYPE_F32) {
            std::vector<float> tmp(2048u);
            if (!pread_exact(fd, tmp.data(), 2048u * 4u,
                             embed_entry.data_offset + static_cast<std::uint64_t>(token_id) * 2048u * 4u)) return false;
            for (int i = 0; i < 2048; ++i) row_bf16[i] = __float2bfloat16_rn(tmp[i]);
        } else if (embed_entry.dtype == qwen4::fmt::Q4SM120_DTYPE_NVFP4) {
            static constexpr float kE2m1[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            std::uint8_t qrow[1024];
            std::uint8_t srow[128];
            if (!pread_exact(fd, qrow, 1024u, embed_entry.data_offset + static_cast<std::uint64_t>(token_id) * 1024u)) return false;
            if (!pread_exact(fd, srow, 128u,  embed_entry.scale_offset + static_cast<std::uint64_t>(token_id) * 128u)) return false;
            for (int g = 0; g < 128; ++g) {
                const int exp = (srow[g] >> 3) & 0xF;
                const int man = srow[g] & 0x7;
                const float sc = (exp == 0 ? std::ldexp(static_cast<float>(man), -9)
                                           : std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7)) * embed_entry.tensor_scale;
                for (int j = 0; j < 8; ++j) {
                    const std::uint8_t b = qrow[g * 8 + j];
                    row_bf16[g * 16 + j * 2 + 0] = __float2bfloat16_rn(kE2m1[b & 0xF] * sc);
                    row_bf16[g * 16 + j * 2 + 1] = __float2bfloat16_rn(kE2m1[b >> 4]  * sc);
                }
            }
        } else {
            return false;
        }
        std::vector<__nv_bfloat16> hc4(8192u);
        for (int c = 0; c < 4; ++c) std::memcpy(hc4.data() + c * 2048, row_bf16.data(), 2048u * 2u);
        CUDA_CHECK(cudaMemcpyAsync(d_R_4x2048, hc4.data(), 8192u * 2u, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    // Batch SSD-backed embedding lookup for prompt [T] -> d_R [T, 4, 2048]
    bool lookup_embed_batch_to_hc(
        const std::vector<int>& token_ids, __nv_bfloat16* d_R_Tx8192, cudaStream_t stream = 0) const {
        if (token_ids.empty()) return false;
        if (!has_embed_entry || fd < 0) {
            // Deterministic fallback if model pack has no embed_tokens (e.g. synthetic)
            std::vector<__nv_bfloat16> buf(token_ids.size() * 8192u);
            for (std::size_t t = 0; t < token_ids.size(); ++t) {
                const std::uint32_t seed = static_cast<std::uint32_t>(token_ids[t]) * 2654435761u + 17u;
                for (int d = 0; d < 2048; ++d) {
                    const std::uint32_t h = (seed ^ (static_cast<std::uint32_t>(d) * 2246822519u)) * 3266489917u;
                    const float v = (static_cast<float>((h >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
                    const __nv_bfloat16 b = __float2bfloat16_rn(v);
                    for (int c = 0; c < 4; ++c) buf[t * 8192u + c * 2048u + d] = b;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_R_Tx8192, buf.data(), buf.size() * sizeof(__nv_bfloat16),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return true;
        }
        for (std::size_t t = 0; t < token_ids.size(); ++t) {
            if (!lookup_embed_token_to_hc(token_ids[t], d_R_Tx8192 + t * 8192u, stream)) return false;
        }
        return true;
    }

    // Build an exact 40-layer .q4sm120 layout directly in GPU StaticArena (0 MiB Host RAM)
    // policy_mode: 0 = pure HQ2_G32 routed (~10.61 GiB), 1 = official mixed HQ3/HQ2 (~12.38 GiB)
    bool init_synthetic_40l(
        int num_layers = 40,
        int policy_mode = 0,
        int wht_block = 64) {
        release();
        const auto t0 = std::chrono::steady_clock::now();
        std::memcpy(header.magic, qwen4::fmt::Q4SM120_MAGIC, 8);
        header.version              = qwen4::fmt::Q4SM120_VERSION;
        header.header_bytes         = 4096;
        header.tensor_entry_bytes   = 256;
        header.num_layers           = static_cast<std::uint32_t>(num_layers);
        header.hidden_size          = 2048;
        header.num_experts          = 256;
        header.top_k                = 8;
        header.moe_intermediate     = 512;
        header.shared_intermediate  = 512;
        header.full_attn_interval   = 4;
        header.hc_count             = 4;
        header.hc_lowrank           = 256;
        header.qsa_hq               = 16;
        header.qsa_hkv              = 2;
        header.qsa_head_dim         = 256;
        header.gdn_hk               = 16;
        header.gdn_hv               = 32;
        header.gdn_head_dim         = 128;
        header.gdn_conv_k           = 4;
        header.ple_layer_id         = 1;
        header.ple_heads            = 16;
        header.vocab_size           = 248320;
        header.default_wht_block    = static_cast<std::uint32_t>(wht_block);
        header.rms_norm_eps         = 1.0e-6f;
        header.rope_theta           = 1.0e7f;
        header.partial_rotary_factor = 0.25f;

        struct Spec {
            std::string name;
            std::uint32_t dtype;
            std::uint32_t wht;
            std::uint32_t ndim;
            std::uint32_t s[4];
            std::uint64_t db, ab, sb;
            float ts;
        };
        std::vector<Spec> specs;
        auto add_f32 = [&](const std::string& n, std::uint32_t d0, std::uint32_t d1 = 1) {
            specs.push_back({n, qwen4::fmt::Q4SM120_DTYPE_F32, 0, (d1 > 1 ? 2u : 1u),
                             {d0, d1, 1, 1}, static_cast<std::uint64_t>(d0) * d1 * 4u, 0, 0, 1.0f});
        };
        auto add_bf16 = [&](const std::string& n, std::uint32_t N, std::uint32_t K) {
            specs.push_back({n, qwen4::fmt::Q4SM120_DTYPE_BF16, 0, 2,
                             {N, K, 1, 1}, static_cast<std::uint64_t>(N) * K * 2u, 0, 0, 1.0f});
        };
        auto add_nvfp4 = [&](const std::string& n, std::uint32_t N, std::uint32_t K) {
            specs.push_back({n, qwen4::fmt::Q4SM120_DTYPE_NVFP4, 0, 2, {N, K, 1, 1},
                             qwen4::fmt::q4sm120_nvfp4_data_bytes(N, K), 0,
                             qwen4::fmt::q4sm120_nvfp4_scale_bytes(N, K), 1.0f / 64.0f});
        };
        auto add_hq_exp = [&](const std::string& n, std::uint32_t dt, std::uint32_t E, std::uint32_t N, std::uint32_t K) {
            specs.push_back({n, dt, static_cast<std::uint32_t>(wht_block), 3, {E, N, K, 1},
                             static_cast<std::uint64_t>(E) * qwen4::fmt::q4sm120_expert_data_stride(dt, N, K),
                             static_cast<std::uint64_t>(E) * qwen4::fmt::q4sm120_expert_aux_stride(dt, N, K),
                             static_cast<std::uint64_t>(E) * qwen4::fmt::q4sm120_expert_scale_stride(dt, N, K),
                             1.0f / 64.0f});
        };

        // Globals
        add_nvfp4("lm_head.weight", 248320, 2048);
        add_f32("output_hc.norm", 8192);
        add_nvfp4("output_hc.down", 256, 8192);
        add_nvfp4("output_hc.up", 8192, 256);

        for (int il = 0; il < num_layers; ++il) {
            char pfx[16];
            std::snprintf(pfx, sizeof(pfx), "L%02d.", il);
            std::string P(pfx);
            const bool is_qsa = ((il % 4) == 3);

            add_f32(P + "hc_attn.norm", 8192);
            add_nvfp4(P + "hc_attn.down_inject", 260, 8192);
            add_nvfp4(P + "hc_attn.up", 8192, 256);
            add_f32(P + "hc_ffn.norm", 8192);
            add_nvfp4(P + "hc_ffn.down_inject", 260, 8192);
            add_nvfp4(P + "hc_ffn.up", 8192, 256);

            if (!is_qsa) {
                add_nvfp4(P + "gdn.in_proj_qkvz", 12288, 2048);
                add_bf16(P + "gdn.in_proj_ba", 64, 2048);
                add_f32(P + "gdn.conv1d", 8192, 4);
                add_f32(P + "gdn.ssm_a", 32);
                add_f32(P + "gdn.dt_bias", 32);
                add_f32(P + "gdn.norm", 128);
                add_nvfp4(P + "gdn.out_proj", 2048, 4096);
            } else {
                add_nvfp4(P + "qsa.q_proj", 8192, 2048);
                add_nvfp4(P + "qsa.k_proj", 512, 2048);
                add_nvfp4(P + "qsa.v_proj", 512, 2048);
                add_nvfp4(P + "qsa.o_proj", 2048, 4096);
                add_f32(P + "qsa.q_norm", 256);
                add_f32(P + "qsa.k_norm", 256);
            }

            add_bf16(P + "moe.router", 256, 2048);
            add_f32(P + "moe.shared_gate_inp", 2048);
            add_nvfp4(P + "moe.shared.gate", 512, 2048);
            add_nvfp4(P + "moe.shared.up", 512, 2048);
            add_nvfp4(P + "moe.shared.down", 2048, 512);
            const bool is_edge_layer = (il < 4 || il >= num_layers - 4);
            const std::uint32_t gu_dt = (policy_mode == 1 && is_edge_layer)
                                            ? qwen4::fmt::Q4SM120_DTYPE_HQ3_G32
                                            : qwen4::fmt::Q4SM120_DTYPE_HQ2_G32;
            const std::uint32_t dn_dt = (policy_mode == 1)
                                            ? qwen4::fmt::Q4SM120_DTYPE_HQ3_G32
                                            : qwen4::fmt::Q4SM120_DTYPE_HQ2_G32;
            add_hq_exp(P + "moe.routed.gate", gu_dt, 256, 512, 2048);
            add_hq_exp(P + "moe.routed.up",   gu_dt, 256, 512, 2048);
            add_hq_exp(P + "moe.routed.down", dn_dt, 256, 2048, 512);
        }

        std::size_t total_gpu = 0;
        for (const auto& sp : specs) {
            if (sp.db) total_gpu += static_cast<std::size_t>(qwen4::fmt::q4sm120_align_up(sp.db));
            if (sp.ab) total_gpu += static_cast<std::size_t>(qwen4::fmt::q4sm120_align_up(sp.ab));
            if (sp.sb) total_gpu += static_cast<std::size_t>(qwen4::fmt::q4sm120_align_up(sp.sb));
        }

        arena_bytes = total_gpu;
        CUDA_CHECK(cudaMalloc(&d_arena, arena_bytes));
        // Fill entire arena with valid non-zero bit pattern (FP8 0x38=1.0, FP16 0x3C00=1.0, valid E2M1/HQ2 nibbles)
        eng_detail::fill_u32_gpu(d_arena, arena_bytes, 0x38383838u);

        auto* base = static_cast<std::uint8_t*>(d_arena);
        std::size_t off = 0;
        for (const auto& sp : specs) {
            Q4sm120TensorView v{};
            v.dtype        = sp.dtype;
            v.wht_block    = sp.wht;
            v.ndim         = sp.ndim;
            for (int i = 0; i < 4; ++i) v.shape[i] = sp.s[i];
            v.tensor_scale = sp.ts;
            v.data_bytes   = sp.db;
            v.aux_bytes    = sp.ab;
            v.scale_bytes  = sp.sb;
            if (sp.db) {
                v.d_data = base + off;
                if (sp.dtype == qwen4::fmt::Q4SM120_DTYPE_F32) {
                    const float fv = (sp.name.find("ssm_a") != std::string::npos) ? -0.5f :
                                     (sp.name.find("norm")  != std::string::npos) ? 1.0f  : 0.05f;
                    const std::size_t cnt = sp.db / 4u;
                    eng_detail::q4sm_fill_f32_kernel<<<eng_detail::div_up(static_cast<int>(cnt), 256), 256>>>(
                        reinterpret_cast<float*>(base + off), cnt, fv);
                } else if (sp.dtype == qwen4::fmt::Q4SM120_DTYPE_BF16) {
                    const std::size_t cnt = sp.db / 2u;
                    eng_detail::q4sm_fill_bf16_kernel<<<eng_detail::div_up(static_cast<int>(cnt), 256), 256>>>(
                        reinterpret_cast<__nv_bfloat16*>(base + off), cnt, 0.02f);
                }
                off += static_cast<std::size_t>(qwen4::fmt::q4sm120_align_up(sp.db));
            }
            if (sp.ab) {
                v.d_aux = base + off;
                off += static_cast<std::size_t>(qwen4::fmt::q4sm120_align_up(sp.ab));
            }
            if (sp.sb) {
                v.d_scales = base + off;
                if (sp.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ2_G32 || sp.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32) {
                    // Valid small fp16 scale = 0x2C00 (~0.0625)
                    eng_detail::fill_u32_gpu(base + off, sp.sb, 0x2C002C00u);
                } else if (sp.dtype == qwen4::fmt::Q4SM120_DTYPE_NVFP4) {
                    // Valid UE4M3 scale = 0x30 (0.5)
                    eng_detail::fill_u32_gpu(base + off, sp.sb, 0x30303030u);
                }
                off += static_cast<std::size_t>(qwen4::fmt::q4sm120_align_up(sp.sb));
            }
            tensor_map[sp.name] = v;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        bind_canonical_views();
        is_synthetic = true;
        const auto t1 = std::chrono::steady_clock::now();
        load_seconds = std::chrono::duration<double>(t1 - t0).count();
        return true;
    }
};

// =============================================================================
// SSD-Backed Real Qwen4 PLE / Engram Table (.engram4k: IQ4_NL or BF16, 0 VRAM)
// =============================================================================
struct Q4sm120EngramTable {
    qwen4::fmt::Q4sm120EngramHeader hdr{};
    int fd = -1;

    static constexpr int kPleNgram       = 3;
    static constexpr int kPleHeads       = 16;
    static constexpr int kPleHeadDim     = 128;
    static constexpr int kPleEosTokenId  = 248044;
    static constexpr std::uint64_t kMultipliers[3] = {
        23703573157769ULL, 20109073645365ULL, 8052911324071ULL
    };
    static constexpr std::uint64_t kHeadOffsets[16] = {
        0ULL, 10000019ULL, 20000098ULL, 30000201ULL,
        40000322ULL, 50000461ULL, 60000602ULL, 70000771ULL,
        80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL,
        120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
    };
    static constexpr std::uint64_t kHeadVocabSizes[16] = {
        10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
        10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
        10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
        10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
    };

    ~Q4sm120EngramTable() { close_table(); }

    bool is_open() const { return fd >= 0 && hdr.row_bytes > 0 && hdr.num_rows > 0; }

    void close_table() {
#if defined(__linux__)
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
#endif
        hdr = qwen4::fmt::Q4sm120EngramHeader{};
    }

    bool open_table(const std::string& path) {
        close_table();
#if defined(__linux__)
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        std::size_t got = 0;
        auto* p = reinterpret_cast<std::uint8_t*>(&hdr);
        while (got < sizeof(hdr)) {
            const ssize_t r = pread(fd, p + got, sizeof(hdr) - got, static_cast<off_t>(got));
            if (r <= 0) { close_table(); return false; }
            got += static_cast<std::size_t>(r);
        }
        if (std::memcmp(hdr.magic, qwen4::fmt::Q4SM120_ENGRAM_MAGIC, 8) != 0 ||
            hdr.header_bytes != sizeof(qwen4::fmt::Q4sm120EngramHeader) ||
            hdr.row_bytes == 0 || hdr.num_rows == 0) {
            close_table();
            return false;
        }
        return true;
#else
        (void)path;
        return false;
#endif
    }

    static inline float fp16_bits_to_f32(std::uint16_t h) {
        const std::uint32_t s = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
        std::uint32_t e       = (static_cast<std::uint32_t>(h) >> 10) & 0x1Fu;
        std::uint32_t m       = static_cast<std::uint32_t>(h) & 0x03FFu;
        std::uint32_t f       = 0;
        if (e == 0) {
            if (m == 0) {
                f = s;
            } else {
                e = 127 - 14;
                while ((m & 0x0400u) == 0) { m <<= 1; --e; }
                m &= 0x03FFu;
                f = s | (e << 23) | (m << 13);
            }
        } else if (e == 31) {
            f = s | 0x7F800000u | (m << 13);
        } else {
            f = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
        float out;
        std::memcpy(&out, &f, sizeof(out));
        return out;
    }

    static inline void dequant_iq4_nl_row_to_bf16(const std::uint8_t* src, __nv_bfloat16* dst, int k) {
        static constexpr std::int8_t kIq4Nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        const int nb = k / 32;
        for (int b = 0; b < nb; ++b) {
            const std::uint8_t* blk = src + static_cast<std::size_t>(b) * 18u;
            std::uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            const float d = fp16_bits_to_f32(d_bits);
            const std::uint8_t* qs = blk + 2;
            __nv_bfloat16* out = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                out[j + 0]  = __float2bfloat16_rn(d * static_cast<float>(kIq4Nl[qs[j] & 0x0F]));
                out[j + 16] = __float2bfloat16_rn(d * static_cast<float>(kIq4Nl[qs[j] >> 4]));
            }
        }
    }

    void lookup_ple_embd_bf16_cpu(const int* all_tokens, int pos, __nv_bfloat16* out_2048) const {
#if defined(__linux__)
        if (!is_open() || all_tokens == nullptr || pos < 0) {
            std::memset(out_2048, 0, 2048u * sizeof(__nv_bfloat16));
            return;
        }
        std::int64_t ctx[kPleNgram];
        ctx[0] = all_tokens[pos];
        bool cut = false;
        for (int s = 1; s < kPleNgram; ++s) {
            const int prev_pos = pos - s;
            const int t = (cut || prev_pos < 0) ? -1 : all_tokens[prev_pos];
            cut = cut || (t < 0) || (t == kPleEosTokenId);
            ctx[s] = cut ? static_cast<std::int64_t>(kPleEosTokenId)
                         : static_cast<std::int64_t>(t);
        }
        const std::size_t row_bytes = static_cast<std::size_t>(hdr.row_bytes);
        std::uint64_t rows[kPleHeads];
        constexpr int kPerGram = kPleHeads / (kPleNgram - 1);  // 8
        for (int n = 2; n <= kPleNgram; ++n) {
            std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * kMultipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= static_cast<std::uint64_t>(ctx[j]) * kMultipliers[j];
            }
            const int base = (n - 2) * kPerGram;
            for (int g = 0; g < kPerGram; ++g) {
                const int h = base + g;
                std::uint64_t r = (mixed % kHeadVocabSizes[h]) + kHeadOffsets[h];
                if (r >= hdr.num_rows) r %= hdr.num_rows;
                rows[h] = r;
                const off_t off = static_cast<off_t>(hdr.data_offset + r * row_bytes);
                posix_fadvise(fd, off, static_cast<off_t>(row_bytes), POSIX_FADV_WILLNEED);
            }
        }
        std::uint8_t buf[256];
        for (int h = 0; h < kPleHeads; ++h) {
            __nv_bfloat16* dst = out_2048 + h * kPleHeadDim;
            if (row_bytes > sizeof(buf)) {
                std::memset(dst, 0, kPleHeadDim * sizeof(__nv_bfloat16));
                continue;
            }
            const off_t off = static_cast<off_t>(hdr.data_offset + rows[h] * row_bytes);
            const ssize_t r = pread(fd, buf, row_bytes, off);
            if (r != static_cast<ssize_t>(row_bytes)) {
                std::memset(dst, 0, kPleHeadDim * sizeof(__nv_bfloat16));
            } else if (hdr.dtype == qwen4::fmt::Q4SM120_DTYPE_IQ4_NL && row_bytes == 72u) {
                dequant_iq4_nl_row_to_bf16(buf, dst, kPleHeadDim);
            } else if (hdr.dtype == qwen4::fmt::Q4SM120_DTYPE_BF16 && row_bytes == 256u) {
                std::memcpy(dst, buf, 256u);
            } else {
                std::memset(dst, 0, kPleHeadDim * sizeof(__nv_bfloat16));
            }
        }
#else
        (void)all_tokens; (void)pos;
        std::memset(out_2048, 0, 2048u * sizeof(__nv_bfloat16));
#endif
    }
};

// =============================================================================
// Runtime State + Unified Prefill/Decode Scratchpad
// =============================================================================
struct Q4sm120Runtime {
    int num_layers     = 0;
    int num_gdn_layers = 0;
    int num_qsa_layers = 0;
    int max_tokens     = 0;
    int max_seq        = 0;

    void* d_state_buf   = nullptr;
    void* d_scratch_buf = nullptr;
    std::size_t state_bytes   = 0;
    std::size_t scratch_bytes = 0;

    // Persistent Recurrent / KV State
    float*         gdn_states      = nullptr;  // [num_gdn, 32, 128, 128]
    float*         gdn_conv_states = nullptr;  // [num_gdn, 3, 8192]
    __nv_bfloat16* qsa_k_cache     = nullptr;  // [num_qsa, max_seq, 2, 256]
    __nv_bfloat16* qsa_v_cache     = nullptr;  // [num_qsa, max_seq, 2, 256]
    float*         ple_conv_state  = nullptr;  // [9, 8192] Layer-1 PLE dilated conv ring buffer

    // Scratch Buffers (sized for max_tokens)
    __nv_bfloat16* hc_xn        = nullptr;  // [T, 8192]
    __nv_bfloat16* hc_lo_inj    = nullptr;  // [T, 260]
    __nv_bfloat16* hc_lo        = nullptr;  // [T, 256]
    float*         hc_inject    = nullptr;  // [T, 4]
    __nv_bfloat16* hc_gate      = nullptr;  // [T, 8192]
    __nv_bfloat16* x_branch     = nullptr;  // [T, 2048]
    __nv_bfloat16* y_branch     = nullptr;  // [T, 2048]
    std::uint8_t*  act_fp4      = nullptr;  // [T, 4096] (covers K up to 8192)
    std::uint8_t*  act_sc       = nullptr;  // [T, 512]
    __nv_bfloat16* gdn_qkvz     = nullptr;  // [T, 12288]
    __nv_bfloat16* gdn_ba       = nullptr;  // [T, 64]
    __nv_bfloat16* gdn_q        = nullptr;  // [T, 2048]
    __nv_bfloat16* gdn_k        = nullptr;  // [T, 2048]
    __nv_bfloat16* gdn_v        = nullptr;  // [T, 4096]
    __nv_bfloat16* gdn_z        = nullptr;  // [T, 4096]
    __nv_bfloat16* gdn_o        = nullptr;  // [T, 4096]
    float*         gdn_g        = nullptr;  // [T, 32]
    float*         gdn_beta     = nullptr;  // [T, 32]
    __nv_bfloat16* qsa_q_full   = nullptr;  // [T, 8192]
    __nv_bfloat16* qsa_k_raw    = nullptr;  // [T, 512]
    __nv_bfloat16* qsa_v_raw    = nullptr;  // [T, 512]
    __nv_bfloat16* qsa_q        = nullptr;  // [T, 4096]
    __nv_bfloat16* qsa_gate     = nullptr;  // [T, 4096]
    __nv_bfloat16* qsa_o        = nullptr;  // [T, 4096]
    void*          qsa_splitk_ws = nullptr;
    __nv_bfloat16* router_bf16  = nullptr;  // [T, 256]
    float*         router_f32   = nullptr;  // [T, 256]
    unsigned int*  router_cnt   = nullptr;  // [1]
    int*           topk_ids     = nullptr;  // [T, 8]
    float*         topk_weights = nullptr;  // [T, 8]
    float*         shared_w     = nullptr;  // [T]
    __nv_bfloat16* shared_gate  = nullptr;  // [T, 512]
    __nv_bfloat16* shared_up    = nullptr;  // [T, 512]
    __nv_bfloat16* shared_down  = nullptr;  // [T, 2048]
    __nv_bfloat16* dec_inter    = nullptr;  // [8, 512]
    __nv_bfloat16* engram_buf   = nullptr;  // [2048]
    __nv_bfloat16* logits_bf16  = nullptr;  // [248320]
    HqMoePrefillWorkspace moe_ws{};

    // Optional io_uring EngramAsyncOpt (Gate 4 benchmark) & real SSD PLE/Engram table (.engram4k)
    qwen4::moe::EngramAsyncOpt* engram_opt   = nullptr;
    const Q4sm120EngramTable*   engram_table = nullptr;

    ~Q4sm120Runtime() { release(); }

    void release() {
        if (d_state_buf)   { cudaFree(d_state_buf);   d_state_buf   = nullptr; }
        if (d_scratch_buf) { cudaFree(d_scratch_buf); d_scratch_buf = nullptr; }
        state_bytes = scratch_bytes = 0;
    }

    void allocate(const Q4sm120Model& m, int max_tok, int max_seq_len) {
        release();
        num_layers = static_cast<int>(m.layers.size());
        num_gdn_layers = 0;
        num_qsa_layers = 0;
        for (const auto& lv : m.layers) {
            if (lv.is_qsa) ++num_qsa_layers;
            else ++num_gdn_layers;
        }
        max_tokens = max_tok;
        max_seq    = max_seq_len;

        auto align256 = [](std::size_t n) { return (n + 255ULL) & ~255ULL; };

        // 1. Persistent State Bank
        std::size_t soff = 0;
        auto sadd = [&](std::size_t b) { soff = align256(soff) + b; };
        const std::size_t gdn_st_bytes   = static_cast<std::size_t>(num_gdn_layers) * 32u * 128u * 128u * sizeof(float);
        const std::size_t gdn_cv_bytes   = static_cast<std::size_t>(num_gdn_layers) * 3u * 8192u * sizeof(float);
        const std::size_t qsa_kv_bytes   = static_cast<std::size_t>(num_qsa_layers) * static_cast<std::size_t>(max_seq) * 512u * sizeof(__nv_bfloat16);
        const std::size_t ple_cv_bytes   = 9u * 8192u * sizeof(float);
        sadd(gdn_st_bytes);
        sadd(gdn_cv_bytes);
        sadd(qsa_kv_bytes);
        sadd(qsa_kv_bytes);
        sadd(ple_cv_bytes);
        state_bytes = align256(soff);
        CUDA_CHECK(cudaMalloc(&d_state_buf, std::max<std::size_t>(state_bytes, 4096u)));
        CUDA_CHECK(cudaMemset(d_state_buf, 0, state_bytes));

        auto* sp = static_cast<std::uint8_t*>(d_state_buf);
        soff = 0;
        auto salloc = [&](std::size_t b) -> void* {
            soff = align256(soff);
            void* ptr = sp + soff;
            soff += b;
            return ptr;
        };
        gdn_states      = static_cast<float*>(salloc(gdn_st_bytes));
        gdn_conv_states = static_cast<float*>(salloc(gdn_cv_bytes));
        qsa_k_cache     = static_cast<__nv_bfloat16*>(salloc(qsa_kv_bytes));
        qsa_v_cache     = static_cast<__nv_bfloat16*>(salloc(qsa_kv_bytes));
        ple_conv_state  = static_cast<float*>(salloc(ple_cv_bytes));

        // 2. Scratchpad (reused across all layers)
        const std::size_t T = static_cast<std::size_t>(max_tokens);
        const std::size_t qsa_sk_bytes = qwen4::seq::qsa_sparse_decode_workspace_bytes(16, 256, 32);
        const std::size_t moe_ws_bytes = hq_moe_prefill_workspace_bytes(max_tokens, 256, 8, 2048, 512);

        std::size_t off = 0;
        auto add = [&](std::size_t b) { off = align256(off) + b; };
        add(T * 8192u * sizeof(__nv_bfloat16));
        add(T * 260u  * sizeof(__nv_bfloat16));
        add(T * 256u  * sizeof(__nv_bfloat16));
        add(T * 4u    * sizeof(float));
        add(T * 8192u * sizeof(__nv_bfloat16));
        add(T * 2048u * sizeof(__nv_bfloat16));
        add(T * 2048u * sizeof(__nv_bfloat16));
        add(T * 4096u);
        add(T * 512u);
        add(T * 12288u * sizeof(__nv_bfloat16));
        add(T * 64u    * sizeof(__nv_bfloat16));
        add(T * 2048u  * sizeof(__nv_bfloat16));
        add(T * 2048u  * sizeof(__nv_bfloat16));
        add(T * 4096u  * sizeof(__nv_bfloat16));
        add(T * 4096u  * sizeof(__nv_bfloat16));
        add(T * 4096u  * sizeof(__nv_bfloat16));
        add(T * 32u    * sizeof(float));
        add(T * 32u    * sizeof(float));
        add(T * 8192u  * sizeof(__nv_bfloat16));
        add(T * 512u   * sizeof(__nv_bfloat16));
        add(T * 512u   * sizeof(__nv_bfloat16));
        add(T * 4096u  * sizeof(__nv_bfloat16));
        add(T * 4096u  * sizeof(__nv_bfloat16));
        add(T * 4096u  * sizeof(__nv_bfloat16));
        add(qsa_sk_bytes);
        add(T * 256u   * sizeof(__nv_bfloat16));
        add(T * 256u   * sizeof(float));
        add(sizeof(unsigned int));
        add(T * 8u     * sizeof(int));
        add(T * 8u     * sizeof(float));
        add(T * sizeof(float));
        add(T * 512u   * sizeof(__nv_bfloat16));
        add(T * 512u   * sizeof(__nv_bfloat16));
        add(T * 2048u  * sizeof(__nv_bfloat16));
        add(8u * 512u  * sizeof(__nv_bfloat16));
        add(2048u      * sizeof(__nv_bfloat16));
        add(248320u    * sizeof(__nv_bfloat16));
        add(moe_ws_bytes);
        scratch_bytes = align256(off);
        CUDA_CHECK(cudaMalloc(&d_scratch_buf, scratch_bytes));
        CUDA_CHECK(cudaMemset(d_scratch_buf, 0, scratch_bytes));

        auto* p = static_cast<std::uint8_t*>(d_scratch_buf);
        off = 0;
        auto alloc = [&](std::size_t b) -> void* {
            off = align256(off);
            void* ptr = p + off;
            off += b;
            return ptr;
        };
        hc_xn        = static_cast<__nv_bfloat16*>(alloc(T * 8192u * sizeof(__nv_bfloat16)));
        hc_lo_inj    = static_cast<__nv_bfloat16*>(alloc(T * 260u  * sizeof(__nv_bfloat16)));
        hc_lo        = static_cast<__nv_bfloat16*>(alloc(T * 256u  * sizeof(__nv_bfloat16)));
        hc_inject    = static_cast<float*>(alloc(T * 4u * sizeof(float)));
        hc_gate      = static_cast<__nv_bfloat16*>(alloc(T * 8192u * sizeof(__nv_bfloat16)));
        x_branch     = static_cast<__nv_bfloat16*>(alloc(T * 2048u * sizeof(__nv_bfloat16)));
        y_branch     = static_cast<__nv_bfloat16*>(alloc(T * 2048u * sizeof(__nv_bfloat16)));
        act_fp4      = static_cast<std::uint8_t*>(alloc(T * 4096u));
        act_sc       = static_cast<std::uint8_t*>(alloc(T * 512u));
        gdn_qkvz     = static_cast<__nv_bfloat16*>(alloc(T * 12288u * sizeof(__nv_bfloat16)));
        gdn_ba       = static_cast<__nv_bfloat16*>(alloc(T * 64u * sizeof(__nv_bfloat16)));
        gdn_q        = static_cast<__nv_bfloat16*>(alloc(T * 2048u * sizeof(__nv_bfloat16)));
        gdn_k        = static_cast<__nv_bfloat16*>(alloc(T * 2048u * sizeof(__nv_bfloat16)));
        gdn_v        = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
        gdn_z        = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
        gdn_o        = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
        gdn_g        = static_cast<float*>(alloc(T * 32u * sizeof(float)));
        gdn_beta     = static_cast<float*>(alloc(T * 32u * sizeof(float)));
        qsa_q_full   = static_cast<__nv_bfloat16*>(alloc(T * 8192u * sizeof(__nv_bfloat16)));
        qsa_k_raw    = static_cast<__nv_bfloat16*>(alloc(T * 512u * sizeof(__nv_bfloat16)));
        qsa_v_raw    = static_cast<__nv_bfloat16*>(alloc(T * 512u * sizeof(__nv_bfloat16)));
        qsa_q        = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
        qsa_gate     = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
        qsa_o        = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
        qsa_splitk_ws = alloc(qsa_sk_bytes);
        router_bf16  = static_cast<__nv_bfloat16*>(alloc(T * 256u * sizeof(__nv_bfloat16)));
        router_f32   = static_cast<float*>(alloc(T * 256u * sizeof(float)));
        router_cnt   = static_cast<unsigned int*>(alloc(sizeof(unsigned int)));
        topk_ids     = static_cast<int*>(alloc(T * 8u * sizeof(int)));
        topk_weights = static_cast<float*>(alloc(T * 8u * sizeof(float)));
        shared_w     = static_cast<float*>(alloc(T * sizeof(float)));
        shared_gate  = static_cast<__nv_bfloat16*>(alloc(T * 512u * sizeof(__nv_bfloat16)));
        shared_up    = static_cast<__nv_bfloat16*>(alloc(T * 512u * sizeof(__nv_bfloat16)));
        shared_down  = static_cast<__nv_bfloat16*>(alloc(T * 2048u * sizeof(__nv_bfloat16)));
        dec_inter    = static_cast<__nv_bfloat16*>(alloc(8u * 512u * sizeof(__nv_bfloat16)));
        engram_buf   = static_cast<__nv_bfloat16*>(alloc(2048u * sizeof(__nv_bfloat16)));
        logits_bf16  = static_cast<__nv_bfloat16*>(alloc(248320u * sizeof(__nv_bfloat16)));
        void* moe_base = alloc(moe_ws_bytes);
        moe_ws = hq_moe_prefill_bind_workspace(moe_base, max_tokens, 256, 8, 2048, 512);
    }

    void reset_states(cudaStream_t stream = 0) {
        if (d_state_buf && state_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(d_state_buf, 0, state_bytes, stream));
        }
    }
};

// =============================================================================
// Unified .q4sm120 Engine Execution (Prefill T > 1 & Decode T = 1)
// =============================================================================
struct Q4sm120Engine {
    const Q4sm120Model* model = nullptr;
    Q4sm120Runtime*     rt    = nullptr;
    bool use_wb_gdn  = true;
    bool use_wb_gemm = true;
    bool prefill_nvfp4_w4a16 = false;  // false: gemm_nvfp4_wb 332 TF (W4A4) | true: exact W4A16 TC MMA
    const int* ple_history_tokens = nullptr;  // Full token history [0..pos_offset+T-1] for real Layer-1 PLE
    static constexpr float kActScale = 1.0f / 8.0f;

    // Unified Linear Projection: automatically dispatches NVFP4 / BF16 / HQ2 / HQ3
    // - T == 1: 128-bit coalesced Decode GEMV
    // - T >  1: gemm_nvfp4_wb (332.3 TF) / gemm_nvfp4_w4a16_mma_bf16 / gemm_bf16_v5_mma / gemm_hq_mma_bf16
    void linear_proj(
        const __nv_bfloat16* x,
        const Q4sm120TensorView& w,
        __nv_bfloat16* y,
        int T,
        bool x_already_quantized_fp4,
        cudaStream_t stream) const {
        const int N = static_cast<int>(w.shape[0]);
        const int K = static_cast<int>(w.shape[1]);
        if (w.dtype == qwen4::fmt::Q4SM120_DTYPE_NVFP4) {
            if (T == 1) {
                gemv_nvfp4_raw_bf16(
                    x, static_cast<const std::uint8_t*>(w.d_data),
                    static_cast<const std::uint8_t*>(w.d_scales),
                    w.tensor_scale, y, N, K, static_cast<int>(w.wht_block), stream);
            } else if (prefill_nvfp4_w4a16) {
                gemm_nvfp4_w4a16_mma_bf16(
                    x, static_cast<const std::uint8_t*>(w.d_data),
                    static_cast<const std::uint8_t*>(w.d_scales),
                    w.tensor_scale, y, T, N, K, static_cast<int>(w.wht_block), stream);
            } else {
                if (!x_already_quantized_fp4) {
                    qwen4::moe::moe_quantize_bf16_to_nvfp4(x, rt->act_fp4, rt->act_sc, kActScale, T, K, stream);
                }
                if (use_wb_gemm) {
                    gemm_nvfp4_wb(
                        rt->act_fp4, rt->act_sc,
                        static_cast<const std::uint8_t*>(w.d_data),
                        static_cast<const std::uint8_t*>(w.d_scales),
                        y, T, N, K, kActScale * w.tensor_scale, stream);
                } else {
                    gemm_nvfp4_v7_mxf4(
                        rt->act_fp4, rt->act_sc,
                        static_cast<const std::uint8_t*>(w.d_data),
                        static_cast<const std::uint8_t*>(w.d_scales),
                        y, T, N, K, kActScale * w.tensor_scale, stream);
                }
            }
        } else if (w.dtype == qwen4::fmt::Q4SM120_DTYPE_BF16) {
            if (T == 1) {
                gemv_bf16_raw(x, static_cast<const __nv_bfloat16*>(w.d_data), y, N, K, stream);
            } else {
                gemm_bf16_v5_mma(x, static_cast<const __nv_bfloat16*>(w.d_data), y, T, N, K, stream);
            }
        } else if (w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ2_G32 || w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32) {
            if (T == 1) {
                if (w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ2_G32) {
                    gemv_hq2_g32_bf16(
                        x, static_cast<const std::uint8_t*>(w.d_data),
                        static_cast<const std::uint16_t*>(w.d_scales),
                        w.tensor_scale, y, N, K, static_cast<int>(w.wht_block), stream);
                } else {
                    gemv_hq3_g32_bf16(
                        x, static_cast<const std::uint8_t*>(w.d_data),
                        static_cast<const std::uint8_t*>(w.d_aux),
                        static_cast<const std::uint16_t*>(w.d_scales),
                        w.tensor_scale, y, N, K, static_cast<int>(w.wht_block), stream);
                }
            } else {
                gemm_hq_mma_bf16(
                    x, static_cast<const std::uint8_t*>(w.d_data),
                    static_cast<const std::uint8_t*>(w.d_aux),
                    static_cast<const std::uint16_t*>(w.d_scales),
                    w.tensor_scale, y, T, N, K, w.dtype, static_cast<int>(w.wht_block), stream);
            }
        }
    }

    void run_hc_pre(
        const __nv_bfloat16* R_in,
        const Q4sm120TensorView& norm_w,
        const Q4sm120TensorView& down_inj_w,
        const Q4sm120TensorView& up_w,
        int T,
        bool has_inject,
        cudaStream_t stream) const {
        const float eps = model->header.rms_norm_eps;
        eng_detail::q4sm_hc_grouped_rmsnorm_kernel<<<dim3(T, 4, 1), 256, 0, stream>>>(
            R_in, static_cast<const float*>(norm_w.d_data), rt->hc_xn, T, eps);
        const int stride_in = static_cast<int>(down_inj_w.shape[0]);  // 260 (or 256 for output_hc)
        if (T > 1 && prefill_nvfp4_w4a16 && down_inj_w.dtype == qwen4::fmt::Q4SM120_DTYPE_NVFP4 &&
            up_w.dtype == qwen4::fmt::Q4SM120_DTYPE_NVFP4) {
            // Exact FP32 SiLU/Inject/Sigmoid parity with T=1 Decode (-1 launch/block too!)
            gemm_nvfp4_w4a16_hc_down_silu_split(
                rt->hc_xn,
                static_cast<const std::uint8_t*>(down_inj_w.d_data),
                static_cast<const std::uint8_t*>(down_inj_w.d_scales),
                down_inj_w.tensor_scale, rt->hc_lo, has_inject ? rt->hc_inject : nullptr,
                T, stride_in, 8192, stream);
            gemm_nvfp4_w4a16_hc_up_sigmoid_f32(
                rt->hc_lo,
                static_cast<const std::uint8_t*>(up_w.d_data),
                static_cast<const std::uint8_t*>(up_w.d_scales),
                up_w.tensor_scale, rt->moe_ws.down_perm, T, 8192, 256, stream);
            eng_detail::q4sm_hc_pre_gate_mean_f32_kernel<<<dim3(eng_detail::div_up(2048, 256), T, 1), 256, 0, stream>>>(
                rt->hc_xn, rt->moe_ws.down_perm, rt->x_branch, T);
        } else {
            linear_proj(rt->hc_xn, down_inj_w, rt->hc_lo_inj, T, false, stream);
            eng_detail::q4sm_hc_silu_split_scale_kernel<<<T, 256, 0, stream>>>(
                rt->hc_lo_inj, rt->hc_lo, has_inject ? rt->hc_inject : nullptr, T, stride_in);
            linear_proj(rt->hc_lo, up_w, rt->hc_gate, T, false, stream);
            eng_detail::q4sm_hc_pre_gate_mean_kernel<<<dim3(eng_detail::div_up(2048, 256), T, 1), 256, 0, stream>>>(
                rt->hc_xn, rt->hc_gate, rt->x_branch, T);
        }
    }

    // Real Layer-1 PLE / Engram Injection (runs BEFORE Layer 1 HC Attn Pre-Mix, 0 extra scratch VRAM!)
    void run_ple_layer(
        const Q4sm120LayerView& lv,
        __nv_bfloat16* R_inout,
        int T,
        int pos_offset,
        cudaStream_t stream) const {
        if (!lv.has_ple || !lv.ple_key_proj.valid() || !lv.ple_value_proj.valid() ||
            !lv.ple_conv1d.valid() || !lv.ple_norm_key.valid() ||
            !lv.ple_norm_query.valid() || !lv.ple_norm_conv.valid()) {
            return;
        }
        if (rt->engram_table == nullptr || !rt->engram_table->is_open() || ple_history_tokens == nullptr) {
            return;
        }

        // 1. Lookup T x 2048 BF16 PLE N-gram embeddings on CPU -> H2D into idle rt->x_branch [T, 2048]
        std::vector<__nv_bfloat16> h_ple(static_cast<std::size_t>(T) * 2048u);
        for (int t = 0; t < T; ++t) {
            rt->engram_table->lookup_ple_embd_bf16_cpu(
                ple_history_tokens, pos_offset + t, h_ple.data() + static_cast<std::size_t>(t) * 2048u);
        }
        CUDA_CHECK(cudaMemcpyAsync(
            rt->x_branch, h_ple.data(), h_ple.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        // Ensure host vector stays alive until H2D finishes
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // 2. Key [8192, 2048] -> rt->hc_xn [T, 8192] & Value [2048, 2048] -> rt->y_branch [T, 2048]
        linear_proj(rt->x_branch, lv.ple_key_proj,   rt->hc_xn,    T, false, stream);
        linear_proj(rt->x_branch, lv.ple_value_proj, rt->y_branch, T, false, stream);

        // 3. Reuse idle rt->moe_ws.down_perm (sized max_tokens * 16384 FP32 = 2 * max_tokens * 8192 FP32!)
        float* ple_gated  = rt->moe_ws.down_perm;
        float* ple_convin = rt->moe_ws.down_perm + static_cast<std::size_t>(T) * 8192u;
        const float eps = model->header.rms_norm_eps;
        eng_detail::q4sm_ple_gate_and_norm_kernel<<<dim3(T, 4, 1), 256, 0, stream>>>(
            rt->hc_xn, rt->y_branch, R_inout,
            static_cast<const float*>(lv.ple_norm_key.d_data),
            static_cast<const float*>(lv.ple_norm_query.d_data),
            static_cast<const float*>(lv.ple_norm_conv.d_data),
            ple_gated, ple_convin, T, eps);

        // 4. Dilated Causal Conv1D (k=4, dilation=3) + Residual Add into R_inout
        eng_detail::q4sm_ple_dilated_conv_add_kernel<<<32, 256, 0, stream>>>(
            ple_convin, ple_gated,
            static_cast<const float*>(lv.ple_conv1d.d_data),
            rt->ple_conv_state, R_inout, T);
    }

    void forward_layer(
        int il,
        __nv_bfloat16* R_inout,
        int T,
        int pos_offset,
        int gdn_idx,
        int qsa_idx,
        cudaStream_t stream,
        int* router_top8_out = nullptr) const {
        const Q4sm120LayerView& lv = model->layers[il];
        const float eps = model->header.rms_norm_eps;
        const float theta = model->header.rope_theta;

        // 0. Real Layer-1 PLE / Engram Injection (BEFORE Layer 1 HC Attn Pre-Mix!)
        if (lv.has_ple) {
            run_ple_layer(lv, R_inout, T, pos_offset, stream);
        }

        // =====================================================================
        // FAST FUSED DECODE PATH (T == 1): Full P2 + P3 + P4 Convergence!
        //   -489 launches/tok vs unfused, zero-I2F lop3.b32 FP16x2 HQ2/HQ3,
        //   L2::256B prefetch, st.global.cg, fused Post-MoE HC inject!
        // =====================================================================
        if (T == 1) {
            // 1. Pre-Attention Fused Low-Rank HC (3 launches instead of 5!)
            hc_post_combine_rmsnorm_fused_t1(
                R_inout, nullptr, nullptr, static_cast<const float*>(lv.hc_attn_norm.d_data),
                rt->hc_xn, eps, stream);
            gemv_nvfp4_hc_down_silu_split_t1(
                rt->hc_xn,
                static_cast<const std::uint8_t*>(lv.hc_attn_down_inject.d_data),
                static_cast<const std::uint8_t*>(lv.hc_attn_down_inject.d_scales),
                lv.hc_attn_down_inject.tensor_scale,
                rt->hc_lo, rt->hc_inject,
                static_cast<int>(lv.hc_attn_down_inject.shape[0]), 8192, stream);
            gemv_nvfp4_hc_up_pre_gate_mean_t1(
                rt->hc_lo,
                static_cast<const std::uint8_t*>(lv.hc_attn_up.d_data),
                static_cast<const std::uint8_t*>(lv.hc_attn_up.d_scales),
                lv.hc_attn_up.tensor_scale,
                rt->hc_xn, rt->x_branch, stream);

            // 2. Sequence Mixer (Fused GDN or Fused QSA)
            if (!lv.is_qsa) {
                float* g_st = rt->gdn_states + static_cast<std::size_t>(gdn_idx) * (32u * 128u * 128u);
                float* g_cv = rt->gdn_conv_states + static_cast<std::size_t>(gdn_idx) * (3u * 8192u);

                gemv_nvfp4_raw_bf16(
                    rt->x_branch,
                    static_cast<const std::uint8_t*>(lv.gdn_in_proj_qkvz.d_data),
                    static_cast<const std::uint8_t*>(lv.gdn_in_proj_qkvz.d_scales),
                    lv.gdn_in_proj_qkvz.tensor_scale, rt->gdn_qkvz, 12288, 2048, 0, stream);
                // P2-2: Fused in_proj_ba + beta/g gate compute (-30L/tok!)
                gdn_in_proj_ba_gate_fused_t1(
                    rt->x_branch,
                    static_cast<const __nv_bfloat16*>(lv.gdn_in_proj_ba.d_data),
                    static_cast<const float*>(lv.gdn_ssm_a.d_data),
                    static_cast<const float*>(lv.gdn_dt_bias.d_data),
                    rt->gdn_g, rt->gdn_beta, stream);
                eng_detail::q4sm_gdn_conv1d_silu_split_kernel<<<eng_detail::div_up(8192, 256), 256, 0, stream>>>(
                    rt->gdn_qkvz, static_cast<const float*>(lv.gdn_conv1d.d_data), g_cv,
                    rt->gdn_q, rt->gdn_k, rt->gdn_v, rt->gdn_z, 1);
                // P2-3: Fused GDN Decode + Head RMSNorm(128) + Sigmoid(z) (-30L/tok!)
                gdn_decode_norm_sigmoid_gate_fused_t1(
                    rt->gdn_q, rt->gdn_k, rt->gdn_v, rt->gdn_g, rt->gdn_beta, rt->gdn_z,
                    static_cast<const float*>(lv.gdn_norm.d_data),
                    g_st, rt->gdn_o, eps, qwen4::seq::kGdnL2NormEps, stream);
                gemv_nvfp4_raw_bf16(
                    rt->gdn_o,
                    static_cast<const std::uint8_t*>(lv.gdn_out_proj.d_data),
                    static_cast<const std::uint8_t*>(lv.gdn_out_proj.d_scales),
                    lv.gdn_out_proj.tensor_scale, rt->y_branch, 2048, 4096, 0, stream);
            } else {
                const std::size_t kv_stride = static_cast<std::size_t>(rt->max_seq) * 512u;
                __nv_bfloat16* k_cache = rt->qsa_k_cache + static_cast<std::size_t>(qsa_idx) * kv_stride;
                __nv_bfloat16* v_cache = rt->qsa_v_cache + static_cast<std::size_t>(qsa_idx) * kv_stride;

                // Fused Q[8192]+K[512]+V[512] single launch (-20L/tok!)
                gemv_nvfp4_qsa_qkv_fused_t1(
                    rt->x_branch,
                    static_cast<const std::uint8_t*>(lv.qsa_q_proj.d_data),
                    static_cast<const std::uint8_t*>(lv.qsa_q_proj.d_scales), lv.qsa_q_proj.tensor_scale,
                    static_cast<const std::uint8_t*>(lv.qsa_k_proj.d_data),
                    static_cast<const std::uint8_t*>(lv.qsa_k_proj.d_scales), lv.qsa_k_proj.tensor_scale,
                    static_cast<const std::uint8_t*>(lv.qsa_v_proj.d_data),
                    static_cast<const std::uint8_t*>(lv.qsa_v_proj.d_scales), lv.qsa_v_proj.tensor_scale,
                    rt->qsa_q_full, rt->qsa_k_raw, rt->qsa_v_raw, stream);

                // P2-4: Fused Q/K Head RMSNorm + NeoX Partial RoPE + Gate Split + KV Cache Append
                eng_detail::q4sm_qsa_qkv_norm_rope_cache_kernel<<<dim3(1, 18, 1), 32, 0, stream>>>(
                    rt->qsa_q_full, rt->qsa_k_raw, rt->qsa_v_raw,
                    static_cast<const float*>(lv.qsa_q_norm.d_data),
                    static_cast<const float*>(lv.qsa_k_norm.d_data),
                    rt->qsa_q, rt->qsa_gate, k_cache, v_cache, 1, pos_offset, eps, theta);

                // Exact short-ctx cached attention (kv_len <= 128: 1 launch + bit-exact parity with Prefill!)
                // or full-context TC QSA Sparse Decode (kv_len > 128: 16.4 us, no truncation!)
                const int kv_len = pos_offset + 1;
                if (kv_len <= 128) {
                    eng_detail::q4sm_qsa_attend_causal_cached_kernel<<<eng_detail::div_up(16, 4), 128, 0, stream>>>(
                        rt->qsa_q, k_cache, v_cache, rt->qsa_o, 1, pos_offset);
                } else {
                    const int num_groups = eng_detail::div_up(kv_len, 4);
                    const int max_sk = (num_groups >= 256) ? 12 : 18;
                    const int split_k = std::min(max_sk, std::max(1, num_groups));
                    qwen4::seq::qsa_sparse_decode(
                        rt->qsa_q, k_cache, v_cache, nullptr, rt->qsa_o, rt->qsa_splitk_ws,
                        num_groups, kv_len, 16, 2, 256, split_k, 0.0f, stream);
                }

                // Fused Sigmoid(qsa_gate) * qsa_o + o_proj NVFP4 GEMV (-10L/tok!)
                gemv_nvfp4_gated_input_t1(
                    rt->qsa_o, rt->qsa_gate,
                    static_cast<const std::uint8_t*>(lv.qsa_o_proj.d_data),
                    static_cast<const std::uint8_t*>(lv.qsa_o_proj.d_scales),
                    lv.qsa_o_proj.tensor_scale, rt->y_branch, 2048, 4096, stream);
            }

            // 3+4. P2-1: Fused Post-Attention HC Residual Combine + Pre-MoE Grouped RMSNorm + Fused Down/Up!
            hc_post_combine_rmsnorm_fused_t1(
                R_inout, rt->y_branch, rt->hc_inject,
                static_cast<const float*>(lv.hc_ffn_norm.d_data), rt->hc_xn, eps, stream);
            gemv_nvfp4_hc_down_silu_split_t1(
                rt->hc_xn,
                static_cast<const std::uint8_t*>(lv.hc_ffn_down_inject.d_data),
                static_cast<const std::uint8_t*>(lv.hc_ffn_down_inject.d_scales),
                lv.hc_ffn_down_inject.tensor_scale,
                rt->hc_lo, rt->hc_inject,
                static_cast<int>(lv.hc_ffn_down_inject.shape[0]), 8192, stream);
            gemv_nvfp4_hc_up_pre_gate_mean_t1(
                rt->hc_lo,
                static_cast<const std::uint8_t*>(lv.hc_ffn_up.d_data),
                static_cast<const std::uint8_t*>(lv.hc_ffn_up.d_scales),
                lv.hc_ffn_up.tensor_scale,
                rt->hc_xn, rt->x_branch, stream);

            // 5. P4: Fused 256-Expert Router + Softmax + Top-8 + Renorm (4.90 us!)
            ::moe_router_gemv_topk8_fused(
                rt->x_branch, static_cast<const __nv_bfloat16*>(lv.moe_router.d_data),
                rt->router_f32, reinterpret_cast<int*>(rt->router_cnt), rt->topk_ids, rt->topk_weights, stream);
            if (router_top8_out != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(router_top8_out, rt->topk_ids, 8u * sizeof(int),
                                           cudaMemcpyDeviceToDevice, stream));
            }

            // 6. Fused Shared Expert Gate+Up+SiLU+SharedGateScalar (-120L/tok!) + Shared Down
            gemv_nvfp4_shared_gate_up_silu_fused_t1(
                rt->x_branch,
                static_cast<const std::uint8_t*>(lv.moe_shared_gate.d_data),
                static_cast<const std::uint8_t*>(lv.moe_shared_gate.d_scales), lv.moe_shared_gate.tensor_scale,
                static_cast<const std::uint8_t*>(lv.moe_shared_up.d_data),
                static_cast<const std::uint8_t*>(lv.moe_shared_up.d_scales), lv.moe_shared_up.tensor_scale,
                static_cast<const float*>(lv.moe_shared_gate_inp.d_data),
                rt->shared_gate, rt->shared_w, stream);
            gemv_nvfp4_raw_bf16(
                rt->shared_gate,
                static_cast<const std::uint8_t*>(lv.moe_shared_down.d_data),
                static_cast<const std::uint8_t*>(lv.moe_shared_down.d_scales),
                lv.moe_shared_down.tensor_scale, rt->shared_down, 2048, 512, 0, stream);

            // 7+8. P3 Zero-I2F lop3.b32 FP16x2 Hadamard MoE + Fused Post-MoE HC Residual Inject (-40L/tok!)
            const HqExpertWeights gw = lv.moe_routed_gate.as_hq_experts();
            const HqExpertWeights uw = lv.moe_routed_up.as_hq_experts();
            const HqExpertWeights dw = lv.moe_routed_down.as_hq_experts();
            moe_decode_hq_gate_up_silu(rt->x_branch, rt->topk_ids, gw, uw, rt->dec_inter, 8, 2048, 512, stream);
            moe_decode_hq_down_reduce(
                rt->dec_inter, rt->topk_ids, rt->topk_weights, dw,
                rt->shared_down, rt->shared_w, nullptr, 8, 2048, 512, stream,
                R_inout, rt->hc_inject);
            return;
        }

        // =====================================================================
        // TENSOR CORE PREFILL PATH (T > 1): gemm_nvfp4_wb + gdn_prefill_wb_ex + HQ TC MMA
        // =====================================================================
        // 1. Pre-Attention Low-Rank 4-Stream Hyper-Connection
        run_hc_pre(R_inout, lv.hc_attn_norm, lv.hc_attn_down_inject, lv.hc_attn_up, T, true, stream);

        // 2. Sequence Mixer (GDN or QSA)
        if (!lv.is_qsa) {
            float* g_st = rt->gdn_states + static_cast<std::size_t>(gdn_idx) * (32u * 128u * 128u);
            float* g_cv = rt->gdn_conv_states + static_cast<std::size_t>(gdn_idx) * (3u * 8192u);

            linear_proj(rt->x_branch, lv.gdn_in_proj_qkvz, rt->gdn_qkvz, T, false, stream);
            gemm_bf16_to_f32_mma(
                rt->x_branch, static_cast<const __nv_bfloat16*>(lv.gdn_in_proj_ba.d_data),
                rt->router_f32, T, 64, 2048, stream);
            eng_detail::q4sm_gdn_beta_gate_f32_kernel<<<T, 32, 0, stream>>>(
                rt->router_f32, static_cast<const float*>(lv.gdn_ssm_a.d_data),
                static_cast<const float*>(lv.gdn_dt_bias.d_data),
                rt->gdn_g, rt->gdn_beta, T);
            eng_detail::q4sm_gdn_conv1d_silu_split_kernel<<<eng_detail::div_up(8192, 256), 256, 0, stream>>>(
                rt->gdn_qkvz, static_cast<const float*>(lv.gdn_conv1d.d_data), g_cv,
                rt->gdn_q, rt->gdn_k, rt->gdn_v, rt->gdn_z, T);

            if (T == 1) {
                gdn_decode_norm_sigmoid_gate_fused_t1(
                    rt->gdn_q, rt->gdn_k, rt->gdn_v, rt->gdn_g, rt->gdn_beta, rt->gdn_z,
                    static_cast<const float*>(lv.gdn_norm.d_data),
                    g_st, rt->gdn_o, eps, qwen4::seq::kGdnL2NormEps, stream);
            } else if (prefill_nvfp4_w4a16 && T <= 128) {
                gdn_prefill_exact_norm_sigmoid_fused(
                    rt->gdn_q, rt->gdn_k, rt->gdn_v, rt->gdn_g, rt->gdn_beta, rt->gdn_z,
                    static_cast<const float*>(lv.gdn_norm.d_data),
                    g_st, rt->gdn_o, T, eps, qwen4::seq::kGdnL2NormEps, stream);
            } else {
                qwen4::seq::gdn_prefill_wb_ex(
                    rt->gdn_q, rt->gdn_k, rt->gdn_v, rt->gdn_g, rt->gdn_beta,
                    g_st, g_st, rt->gdn_o, T, 16, 32,
                    prefill_nvfp4_w4a16 ? qwen4::seq::GdnWbPrecision::Fp32AccExactCtrl
                                        : qwen4::seq::GdnWbPrecision::Fp16CarryTf32,
                    0.0f, qwen4::seq::kGdnL2NormEps, stream);
                eng_detail::q4sm_gdn_norm_sigmoid_gate_kernel<<<eng_detail::div_up(T * 32, 4), 128, 0, stream>>>(
                    rt->gdn_o, static_cast<const float*>(lv.gdn_norm.d_data), rt->gdn_z, rt->gdn_o, T, eps);
            }
            linear_proj(rt->gdn_o, lv.gdn_out_proj, rt->y_branch, T, false, stream);
        } else {
            const std::size_t kv_stride = static_cast<std::size_t>(rt->max_seq) * 512u;
            __nv_bfloat16* k_cache = rt->qsa_k_cache + static_cast<std::size_t>(qsa_idx) * kv_stride;
            __nv_bfloat16* v_cache = rt->qsa_v_cache + static_cast<std::size_t>(qsa_idx) * kv_stride;

            if (T > 1 && !prefill_nvfp4_w4a16) {
                qwen4::moe::moe_quantize_bf16_to_nvfp4(rt->x_branch, rt->act_fp4, rt->act_sc, kActScale, T, 2048, stream);
            }
            linear_proj(rt->x_branch, lv.qsa_q_proj, rt->qsa_q_full, T, (T > 1 && !prefill_nvfp4_w4a16), stream);
            linear_proj(rt->x_branch, lv.qsa_k_proj, rt->qsa_k_raw,  T, (T > 1 && !prefill_nvfp4_w4a16), stream);
            linear_proj(rt->x_branch, lv.qsa_v_proj, rt->qsa_v_raw,  T, (T > 1 && !prefill_nvfp4_w4a16), stream);

            eng_detail::q4sm_qsa_qkv_norm_rope_cache_kernel<<<dim3(T, 18, 1), 32, 0, stream>>>(
                rt->qsa_q_full, rt->qsa_k_raw, rt->qsa_v_raw,
                static_cast<const float*>(lv.qsa_q_norm.d_data),
                static_cast<const float*>(lv.qsa_k_norm.d_data),
                rt->qsa_q, rt->qsa_gate, k_cache, v_cache, T, pos_offset, eps, theta);

            if (T == 1) {
                const int kv_len = pos_offset + 1;
                if (kv_len <= 128) {
                    eng_detail::q4sm_qsa_attend_causal_cached_kernel<<<eng_detail::div_up(16, 4), 128, 0, stream>>>(
                        rt->qsa_q, k_cache, v_cache, rt->qsa_o, 1, pos_offset);
                } else {
                    const int num_groups = eng_detail::div_up(kv_len, 4);
                    const int max_sk = (num_groups >= 256) ? 12 : 18;
                    const int split_k = std::min(max_sk, std::max(1, num_groups));
                    qwen4::seq::qsa_sparse_decode(
                        rt->qsa_q, k_cache, v_cache, nullptr, rt->qsa_o, rt->qsa_splitk_ws,
                        num_groups, kv_len, 16, 2, 256, split_k, 0.0f, stream);
                }
            } else if (pos_offset > 0 || prefill_nvfp4_w4a16) {
                // Full-history causal attention over [0..pos_offset+tok] (fixes chunked prefill & exact parity!)
                eng_detail::q4sm_qsa_attend_causal_cached_kernel<<<eng_detail::div_up(T * 16, 4), 128, 0, stream>>>(
                    rt->qsa_q, k_cache, v_cache, rt->qsa_o, T, pos_offset);
            } else {
                qwen4::seq::qsa_flash_prefill_causal(
                    rt->qsa_q,
                    k_cache,
                    v_cache,
                    rt->qsa_o, T, 16, 2, 256, 0.0f, stream);
            }

            if (prefill_nvfp4_w4a16 && lv.qsa_o_proj.dtype == qwen4::fmt::Q4SM120_DTYPE_NVFP4) {
                gemm_nvfp4_w4a16_gated_input_mma_bf16(
                    rt->qsa_o, rt->qsa_gate,
                    static_cast<const std::uint8_t*>(lv.qsa_o_proj.d_data),
                    static_cast<const std::uint8_t*>(lv.qsa_o_proj.d_scales),
                    lv.qsa_o_proj.tensor_scale, rt->y_branch, T, 2048, 4096, stream);
            } else {
                eng_detail::q4sm_qsa_apply_gate_kernel<<<eng_detail::div_up(T * 4096, 256), 256, 0, stream>>>(
                    rt->qsa_o, rt->qsa_gate, T * 4096);
                linear_proj(rt->qsa_o, lv.qsa_o_proj, rt->y_branch, T, false, stream);
            }
        }

        // 3. Post-Attention HC Residual Combine
        eng_detail::q4sm_hc_post_combine_kernel<<<dim3(eng_detail::div_up(2048, 256), T, 1), 256, 0, stream>>>(
            R_inout, rt->y_branch, rt->hc_inject, T);

        // 4. Pre-MoE HC Mix
        run_hc_pre(R_inout, lv.hc_ffn_norm, lv.hc_ffn_down_inject, lv.hc_ffn_up, T, true, stream);

        // 5. Router (Direct FP32-output BF16 TC MMA -> bit-exact Top-8 parity with T=1 Decode!) + Shared Gate Scalar
        gemm_bf16_to_f32_mma(
            rt->x_branch, static_cast<const __nv_bfloat16*>(lv.moe_router.d_data),
            rt->router_f32, T, 256, 2048, stream);
        ::moe_router_topk8_fused(rt->router_f32, rt->topk_ids, rt->topk_weights, T, stream);
        if (router_top8_out != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(router_top8_out, rt->topk_ids, static_cast<std::size_t>(T) * 8u * sizeof(int),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        eng_detail::q4sm_shared_gate_kernel<<<T, 256, 0, stream>>>(
            rt->x_branch, static_cast<const float*>(lv.moe_shared_gate_inp.d_data), rt->shared_w, T, 2048);

        // 6. Shared Expert (NVFP4 -> fused W4A16 Gate+Up+SiLU or W4A4 gemm_nvfp4_wb)
        if (prefill_nvfp4_w4a16 && lv.moe_shared_gate.dtype == qwen4::fmt::Q4SM120_DTYPE_NVFP4 &&
            lv.moe_shared_up.dtype == qwen4::fmt::Q4SM120_DTYPE_NVFP4) {
            gemm_nvfp4_w4a16_gate_up_silu_mma_bf16(
                rt->x_branch,
                static_cast<const std::uint8_t*>(lv.moe_shared_gate.d_data),
                static_cast<const std::uint8_t*>(lv.moe_shared_gate.d_scales), lv.moe_shared_gate.tensor_scale,
                static_cast<const std::uint8_t*>(lv.moe_shared_up.d_data),
                static_cast<const std::uint8_t*>(lv.moe_shared_up.d_scales), lv.moe_shared_up.tensor_scale,
                rt->shared_gate, T, 512, 2048, stream);
        } else {
            if (T > 1 && !prefill_nvfp4_w4a16) {
                qwen4::moe::moe_quantize_bf16_to_nvfp4(rt->x_branch, rt->act_fp4, rt->act_sc, kActScale, T, 2048, stream);
            }
            linear_proj(rt->x_branch, lv.moe_shared_gate, rt->shared_gate, T, (T > 1 && !prefill_nvfp4_w4a16), stream);
            linear_proj(rt->x_branch, lv.moe_shared_up,   rt->shared_up,   T, (T > 1 && !prefill_nvfp4_w4a16), stream);
            eng_detail::q4sm_silu_mul_bf16_kernel<<<eng_detail::div_up(T * 512, 256), 256, 0, stream>>>(
                rt->shared_gate, rt->shared_up, rt->shared_gate, T * 512);
        }
        linear_proj(rt->shared_gate, lv.moe_shared_down, rt->shared_down, T, false, stream);

        // 7. 256-Expert Routed MoE (LUT-Free Hadamard HQ2_G32 / HQ3_G32!)
        const HqExpertWeights gw = lv.moe_routed_gate.as_hq_experts();
        const HqExpertWeights uw = lv.moe_routed_up.as_hq_experts();
        const HqExpertWeights dw = lv.moe_routed_down.as_hq_experts();
        if (T == 1) {
            moe_decode_hq_gate_up_silu(rt->x_branch, rt->topk_ids, gw, uw, rt->dec_inter, 8, 2048, 512, stream);
            moe_decode_hq_down_reduce(
                rt->dec_inter, rt->topk_ids, rt->topk_weights, dw,
                rt->shared_down, rt->shared_w, rt->y_branch, 8, 2048, 512, stream);
        } else {
            moe_prefill_hq_routed_tc(
                rt->x_branch, rt->topk_ids, rt->topk_weights, gw, uw, dw,
                rt->shared_down, rt->shared_w, rt->y_branch, rt->moe_ws,
                T, 256, 8, 2048, 512, stream);
        }

        // 8. Post-MoE HC Residual Combine
        eng_detail::q4sm_hc_post_combine_kernel<<<dim3(eng_detail::div_up(2048, 256), T, 1), 256, 0, stream>>>(
            R_inout, rt->y_branch, rt->hc_inject, T);
    }

    // Forward a contiguous layer range [l_begin, l_end) — enables Split CUDA Graph + io_uring Engram overlap!
    void forward_layers_range(
        __nv_bfloat16* R_inout,
        int l_begin,
        int l_end,
        int T,
        int pos_offset,
        cudaStream_t stream) const {
        int gdn_idx = 0;
        int qsa_idx = 0;
        for (int il = 0; il < l_begin; ++il) {
            if (model->layers[il].is_qsa) ++qsa_idx;
            else ++gdn_idx;
        }
        for (int il = l_begin; il < l_end; ++il) {
            const bool is_qsa = model->layers[il].is_qsa;
            forward_layer(il, R_inout, T, pos_offset, gdn_idx, qsa_idx, stream);
            if (is_qsa) ++qsa_idx;
            else ++gdn_idx;
        }
    }

    // Forward all layers [0..num_layers) — works for 4L dev pack AND full 40L!
    void forward_layers(
        __nv_bfloat16* R_inout,
        int T,
        int pos_offset,
        cudaStream_t stream,
        bool inject_engram_at_ple = false,
        int engram_tok_m2 = 0,
        int engram_tok_m1 = 0,
        int engram_tok_0  = 0) const {
        const int L = static_cast<int>(model->layers.size());
        const int ple_id = static_cast<int>(model->header.ple_layer_id);

        const bool use_synth_engram_opt =
            inject_engram_at_ple && T == 1 &&
            (rt->engram_table == nullptr || !rt->engram_table->is_open()) &&
            rt->engram_opt != nullptr && rt->engram_opt->is_open();

        if (use_synth_engram_opt) {
            // Overlap io_uring QD=16 O_DIRECT read with Layer 0 GPU compute (Gate 4 benchmark)!
            rt->engram_opt->prefetch_async(engram_tok_m2, engram_tok_m1, engram_tok_0);
        }

        int gdn_idx = 0;
        int qsa_idx = 0;
        for (int il = 0; il < L; ++il) {
            if (use_synth_engram_opt && il == ple_id) {
                rt->engram_opt->wait_and_inject_layer2(R_inout, 0.05f, stream);
            }
            const bool is_qsa = model->layers[il].is_qsa;
            forward_layer(il, R_inout, T, pos_offset, gdn_idx, qsa_idx, stream);
            if (is_qsa) ++qsa_idx;
            else ++gdn_idx;
        }
    }

    // Final Output HC Mix (Fused 3-launch T=1!) + NVFP4 LM Head (248,320 vocab!)
    void forward_lm_head(const __nv_bfloat16* R_last_tok, __nv_bfloat16* logits_out, cudaStream_t stream) const {
        if (!model->lm_head.valid()) return;
        if (model->output_hc_norm.valid() && model->output_hc_down.valid() && model->output_hc_up.valid()) {
            const float eps = model->header.rms_norm_eps;
            hc_post_combine_rmsnorm_fused_t1(
                const_cast<__nv_bfloat16*>(R_last_tok), nullptr, nullptr,
                static_cast<const float*>(model->output_hc_norm.d_data), rt->hc_xn, eps, stream);
            gemv_nvfp4_hc_down_silu_split_t1(
                rt->hc_xn,
                static_cast<const std::uint8_t*>(model->output_hc_down.d_data),
                static_cast<const std::uint8_t*>(model->output_hc_down.d_scales),
                model->output_hc_down.tensor_scale,
                rt->hc_lo, nullptr,
                static_cast<int>(model->output_hc_down.shape[0]), 8192, stream);
            gemv_nvfp4_hc_up_pre_gate_mean_t1(
                rt->hc_lo,
                static_cast<const std::uint8_t*>(model->output_hc_up.d_data),
                static_cast<const std::uint8_t*>(model->output_hc_up.d_scales),
                model->output_hc_up.tensor_scale,
                rt->hc_xn, rt->x_branch, stream);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(rt->x_branch, R_last_tok, 2048u * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        linear_proj(rt->x_branch, model->lm_head, logits_out, 1, false, stream);
    }

    // Exact FP32-output LM Head (for --dump-equiv & --dump-golden, eliminates BF16 logit truncation!)
    void forward_lm_head_f32(const __nv_bfloat16* R_last_tok, float* logits_f32_out, cudaStream_t stream) const {
        if (!model->lm_head.valid()) return;
        if (model->output_hc_norm.valid() && model->output_hc_down.valid() && model->output_hc_up.valid()) {
            const float eps = model->header.rms_norm_eps;
            hc_post_combine_rmsnorm_fused_t1(
                const_cast<__nv_bfloat16*>(R_last_tok), nullptr, nullptr,
                static_cast<const float*>(model->output_hc_norm.d_data), rt->hc_xn, eps, stream);
            gemv_nvfp4_hc_down_silu_split_t1(
                rt->hc_xn,
                static_cast<const std::uint8_t*>(model->output_hc_down.d_data),
                static_cast<const std::uint8_t*>(model->output_hc_down.d_scales),
                model->output_hc_down.tensor_scale,
                rt->hc_lo, nullptr,
                static_cast<int>(model->output_hc_down.shape[0]), 8192, stream);
            gemv_nvfp4_hc_up_pre_gate_mean_t1(
                rt->hc_lo,
                static_cast<const std::uint8_t*>(model->output_hc_up.d_data),
                static_cast<const std::uint8_t*>(model->output_hc_up.d_scales),
                model->output_hc_up.tensor_scale,
                rt->hc_xn, rt->x_branch, stream);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(rt->x_branch, R_last_tok, 2048u * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        if (model->lm_head.dtype == qwen4::fmt::Q4SM120_DTYPE_NVFP4) {
            gemv_nvfp4_raw_f32(
                rt->x_branch,
                static_cast<const std::uint8_t*>(model->lm_head.d_data),
                static_cast<const std::uint8_t*>(model->lm_head.d_scales),
                model->lm_head.tensor_scale, logits_f32_out,
                static_cast<int>(model->lm_head.shape[0]), static_cast<int>(model->lm_head.shape[1]), stream);
        } else {
            linear_proj(rt->x_branch, model->lm_head, rt->logits_bf16, 1, false, stream);
            const int V = static_cast<int>(model->lm_head.shape[0]);
            eng_detail::q4sm_bf16_to_f32_kernel<<<eng_detail::div_up(V, 256), 256, 0, stream>>>(
                rt->logits_bf16, logits_f32_out, V);
        }
    }

    // Forward all layers capturing per-layer router_top8 [num_layers, T, 8] (for --dump-golden)
    void forward_layers_with_router_tap(
        __nv_bfloat16* R_inout,
        int T,
        int pos_offset,
        int* d_router_all_layers,  // [num_layers, T, 8]
        cudaStream_t stream) const {
        const int L = static_cast<int>(model->layers.size());
        int gdn_idx = 0, qsa_idx = 0;
        for (int il = 0; il < L; ++il) {
            int* tap = (d_router_all_layers != nullptr)
                           ? (d_router_all_layers + static_cast<std::size_t>(il) * static_cast<std::size_t>(T) * 8u)
                           : nullptr;
            const bool is_qsa = model->layers[il].is_qsa;
            forward_layer(il, R_inout, T, pos_offset, gdn_idx, qsa_idx, stream, tap);
            if (is_qsa) ++qsa_idx;
            else ++gdn_idx;
        }
    }
};

}  // namespace qwen4::q4sm
