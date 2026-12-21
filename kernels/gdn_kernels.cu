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
constexpr int kStateDim      = 128;

// ---------------------------------------------------------------------------
// Low-level PTX & Type-Safe Conversion Helpers (sm_120a, 0 stack / 0 spill)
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

__device__ __forceinline__ unsigned pack_f16x2_sat(float lo, float hi) {
    // Clamp to FP16 finite range before cvt.rn.f16x2.f32 (PTX 8.7 / CUDA 12.8 does not
    // support .satfinite on .f16x2.f32; __floats2half2_rn puts lo in [15:0], hi in [31:16]).
    const float clo  = fminf(fmaxf(lo, -65504.0f), 65504.0f);
    const float chi  = fminf(fmaxf(hi, -65504.0f), 65504.0f);
    const __half2 h2 = __floats2half2_rn(clo, chi);
    unsigned out     = 0u;
    std::memcpy(&out, &h2, sizeof(out));
    return out;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, offset);
    }
    return v;
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint4 ld_nc_na_u4(const void* ptr) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ unsigned smem_u32(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src) {
    const unsigned dst = smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(dst), "l"(gmem_src)
                 : "memory");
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

__device__ __forceinline__ unsigned movmatrix_trans_b16(unsigned x) {
    unsigned y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ void mma_f16_f32acc(
    float& c0, float& c1, float& c2, float& c3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Bank-conflict-free XOR swizzle for 16-byte (8 FP16) chunks in 128-col and 64-col SMEM tiles.
__device__ __forceinline__ int swizzle128(int row, int col) {
    return row * 128 + (col ^ ((row & 7) << 3));
}

__device__ __forceinline__ int swizzle64(int row, int col) {
    return row * 64 + (col ^ ((row & 7) << 3));
}

// =============================================================================
// 3.1 Gated DeltaNet Decode — State-Resident Fused Recurrence
// =============================================================================
// Geometry for Qwen4-35B-A3B (H_k = 16, H_v = 32, D_k = D_v = 128):
//   - 4 warps/CTA (128 threads), each warp owns 4 rows of D_v (16 rows/CTA)
//   - Each lane owns 4 contiguous dk elements (float4 = 16 B, 100% coalesced)
//   - Grid = (H_v = 32, D_v / 16 = 8, B) = 256 CTAs on 36 SMs (7.1 CTAs/SM)
//   - 0 SMEM, 0 __syncthreads(), 0 stack, 0 spill!

template <bool FuseGate, bool NormalizeQK, bool ApplyZGate = false>
__global__ void __launch_bounds__(128, 4) gdn_decode_fused_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ a_raw,
    const __nv_bfloat16* __restrict__ b_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ g_pre,
    const float* __restrict__ beta_pre,
    const __nv_bfloat16* __restrict__ z_gate,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* __restrict__ out,
    int H_k,
    int H_v,
    float scale,
    float eps) {
    constexpr int kDvPerWarp = 4;
    constexpr int kNumWarps  = 4;
    constexpr int kBlockDv   = kDvPerWarp * kNumWarps;  // 16

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int h_v    = static_cast<int>(blockIdx.x);
    const int dv_blk = static_cast<int>(blockIdx.y) * kBlockDv;
    const int batch  = static_cast<int>(blockIdx.z);
    const int group  = H_v / H_k;
    const int h_k    = h_v / group;
    const int dv0    = dv_blk + warp * kDvPerWarp;
    const int dk0    = lane * 4;

    const std::int64_t state_head_off =
        (static_cast<std::int64_t>(batch) * H_v + h_v) * (kStateDim * kStateDim);
    const float* s_in_base  = state_in + state_head_off;
    float* s_out_base       = state_out + state_head_off;

    // Issue all 4 float4 state loads FIRST to maximize DRAM MLP while ALU runs norm/gate.
    float4 s[kDvPerWarp];
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        s[r] = *reinterpret_cast<const float4*>(s_in_base + (dv0 + r) * kStateDim + dk0);
    }

    // Load k and q (4 BF16s = 8 B per lane via uint2)
    const std::int64_t qk_off = (static_cast<std::int64_t>(batch) * H_k + h_k) * kStateDim + dk0;
    const uint2 k_pack        = *reinterpret_cast<const uint2*>(k + qk_off);
    const uint2 q_pack        = *reinterpret_cast<const uint2*>(q + qk_off);
    const float2 k01          = unpack_bf16x2_u32(k_pack.x);
    const float2 k23          = unpack_bf16x2_u32(k_pack.y);
    const float2 q01          = unpack_bf16x2_u32(q_pack.x);
    const float2 q23          = unpack_bf16x2_u32(q_pack.y);

    float kr0 = k01.x, kr1 = k01.y, kr2 = k23.x, kr3 = k23.y;
    float qr0 = q01.x, qr1 = q01.y, qr2 = q23.x, qr3 = q23.y;

    if constexpr (NormalizeQK) {
        const float k_ss  = warp_reduce_sum(kr0 * kr0 + kr1 * kr1 + kr2 * kr2 + kr3 * kr3);
        const float k_inv = rsqrtf(k_ss + eps);
        kr0 *= k_inv;
        kr1 *= k_inv;
        kr2 *= k_inv;
        kr3 *= k_inv;

        const float q_ss  = warp_reduce_sum(qr0 * qr0 + qr1 * qr1 + qr2 * qr2 + qr3 * qr3);
        const float q_inv = rsqrtf(q_ss + eps) * scale;
        qr0 *= q_inv;
        qr1 *= q_inv;
        qr2 *= q_inv;
        qr3 *= q_inv;
    } else {
        qr0 *= scale;
        qr1 *= scale;
        qr2 *= scale;
        qr3 *= scale;
    }

    // Fused gate computation (or precomputed gate load)
    const std::int64_t gate_off = static_cast<std::int64_t>(batch) * H_v + h_v;
    float g_val, beta_val;
    if constexpr (FuseGate) {
        const float a_f  = __bfloat162float(a_raw[gate_off]);
        const float b_f  = __bfloat162float(b_raw[gate_off]);
        const float sp   = softplus_f32(a_f + dt_bias[h_v]);
        g_val            = -expf(A_log[h_v]) * sp;
        beta_val         = sigmoid_f32(b_f);
    } else {
        g_val    = g_pre[gate_off];
        beta_val = beta_pre[gate_off];
    }
    const float alpha = expf(g_val);

    // Broadcast-load 4 BF16 value elements (single 8B L1 broadcast transaction per warp)
    const std::int64_t v_off = (static_cast<std::int64_t>(batch) * H_v + h_v) * kStateDim + dv0;
    const uint2 v_pack       = *reinterpret_cast<const uint2*>(v + v_off);
    const float2 v01         = unpack_bf16x2_u32(v_pack.x);
    const float2 v23         = unpack_bf16x2_u32(v_pack.y);
    float v_reg[kDvPerWarp]  = {v01.x, v01.y, v23.x, v23.y};

    // State update + fused readout for all 4 rows
    float out_reg[kDvPerWarp];
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        float sk = fmaf(s[r].x, kr0, fmaf(s[r].y, kr1, fmaf(s[r].z, kr2, s[r].w * kr3)));
        sk       = warp_reduce_sum(sk);

        const float delta = beta_val * (v_reg[r] - alpha * sk);

        s[r].x = fmaf(alpha, s[r].x, delta * kr0);
        s[r].y = fmaf(alpha, s[r].y, delta * kr1);
        s[r].z = fmaf(alpha, s[r].z, delta * kr2);
        s[r].w = fmaf(alpha, s[r].w, delta * kr3);

        *reinterpret_cast<float4*>(s_out_base + (dv0 + r) * kStateDim + dk0) = s[r];

        float sq   = fmaf(s[r].x, qr0, fmaf(s[r].y, qr1, fmaf(s[r].z, qr2, s[r].w * qr3)));
        out_reg[r] = warp_reduce_sum(sq);
    }

    if (lane == 0) {
        if constexpr (ApplyZGate) {
            const uint2 z_pack = *reinterpret_cast<const uint2*>(z_gate + v_off);
            const float2 z01   = unpack_bf16x2_u32(z_pack.x);
            const float2 z23   = unpack_bf16x2_u32(z_pack.y);
            out_reg[0] *= fast_sigmoid_f32(z01.x);
            out_reg[1] *= fast_sigmoid_f32(z01.y);
            out_reg[2] *= fast_sigmoid_f32(z23.x);
            out_reg[3] *= fast_sigmoid_f32(z23.y);
        }
        uint2 o_pack;
        o_pack.x = pack_bf16x2_u32(out_reg[0], out_reg[1]);
        o_pack.y = pack_bf16x2_u32(out_reg[2], out_reg[3]);
        *reinterpret_cast<uint2*>(out + v_off) = o_pack;
    }
}

// =============================================================================
// P2-2: High-MBU Fused W_a + W_b BF16 GEMV for GDN Decode (0 stack / 0 spill)
// =============================================================================
// Geometry: 1 CTA per output row across W_a[N_a, K] and W_b[N_b, K] (64 CTAs on 36 SMs).
// In-CTA Split-K across kWarpsPerBlock warps (default 8 warps = 256 threads/CTA):
//   - For K=2048 (k_vec=256 uint4s), every thread loads 1x 16B weight (L1::no_allocate)
//     and 1x 16B x (cached in L1), saturating all 36 SMs with 0 extra kernel launch!
template <int kWarpsPerBlock>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 4) gdn_wa_wb_gemv_fused_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W_a,
    const __nv_bfloat16* __restrict__ W_b,
    __nv_bfloat16* __restrict__ out_a,
    __nv_bfloat16* __restrict__ out_b,
    int N_a,
    int N_b,
    int K) {
    constexpr int kThreads = kWarpsPerBlock * 32;
    const int row_global   = static_cast<int>(blockIdx.x);
    if (row_global >= N_a + N_b) return;

    const bool is_b        = (row_global >= N_a);
    const int local_row    = is_b ? (row_global - N_a) : row_global;
    const __nv_bfloat16* W = is_b ? W_b : W_a;
    __nv_bfloat16* out     = is_b ? out_b : out_a;

    const __nv_bfloat16* w_row = W + static_cast<std::size_t>(local_row) * static_cast<std::size_t>(K);
    const int tid              = static_cast<int>(threadIdx.x);
    const int lane             = tid & 31;
    const int warp             = tid >> 5;

    float acc = 0.0f;
    const bool aligned_16b =
        ((reinterpret_cast<std::uintptr_t>(w_row) | reinterpret_cast<std::uintptr_t>(x)) & 15u) == 0u;

    if (aligned_16b) {
        const int k_vec       = K >> 3;
        const uint4* w_vec    = reinterpret_cast<const uint4*>(w_row);
        const uint4* x_vec    = reinterpret_cast<const uint4*>(x);
        for (int idx = tid; idx < k_vec; idx += kThreads) {
            const uint4 wv = ld_nc_na_u4(w_vec + idx);
            const uint4 xv = x_vec[idx];
            const float2 w0 = unpack_bf16x2_u32(wv.x);
            const float2 x0 = unpack_bf16x2_u32(xv.x);
            const float2 w1 = unpack_bf16x2_u32(wv.y);
            const float2 x1 = unpack_bf16x2_u32(xv.y);
            const float2 w2 = unpack_bf16x2_u32(wv.z);
            const float2 x2 = unpack_bf16x2_u32(xv.z);
            const float2 w3 = unpack_bf16x2_u32(wv.w);
            const float2 x3 = unpack_bf16x2_u32(xv.w);
            acc = fmaf(w0.x, x0.x, acc);
            acc = fmaf(w0.y, x0.y, acc);
            acc = fmaf(w1.x, x1.x, acc);
            acc = fmaf(w1.y, x1.y, acc);
            acc = fmaf(w2.x, x2.x, acc);
            acc = fmaf(w2.y, x2.y, acc);
            acc = fmaf(w3.x, x3.x, acc);
            acc = fmaf(w3.y, x3.y, acc);
        }
        for (int k = (k_vec << 3) + tid; k < K; k += kThreads) {
            acc = fmaf(__bfloat162float(w_row[k]), __bfloat162float(x[k]), acc);
        }
    } else {
        for (int k = tid; k < K; k += kThreads) {
            acc = fmaf(__bfloat162float(w_row[k]), __bfloat162float(x[k]), acc);
        }
    }

    acc = warp_reduce_sum(acc);

    __shared__ float sm_warp[kWarpsPerBlock];
    if (lane == 0) {
        sm_warp[warp] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        float total = (lane < kWarpsPerBlock) ? sm_warp[lane] : 0.0f;
#pragma unroll
        for (int off = kWarpsPerBlock / 2; off > 0; off >>= 1) {
            total += __shfl_xor_sync(kFullMask, total, off);
        }
        if (lane == 0) {
            out[local_row] = __float2bfloat16_rn(total);
        }
    }
}

// Naive scalar decode baseline (1 thread per (h_v, dv) row, uncoalesced scalar sweep across dk=0..127)
__global__ void gdn_decode_naive_v0_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ a_raw,
    const __nv_bfloat16* __restrict__ b_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* __restrict__ out,
    int H_k,
    int H_v,
    float scale,
    float eps) {
    const int dv    = static_cast<int>(threadIdx.x);
    const int h_v   = static_cast<int>(blockIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    if (dv >= kStateDim || h_v >= H_v) return;

    const int h_k = h_v / (H_v / H_k);
    const std::int64_t qk_base = (static_cast<std::int64_t>(batch) * H_k + h_k) * kStateDim;
    const std::int64_t s_base =
        ((static_cast<std::int64_t>(batch) * H_v + h_v) * kStateDim + dv) * kStateDim;
    const std::int64_t gate_off = static_cast<std::int64_t>(batch) * H_v + h_v;

    float k_ss = 0.0f, q_ss = 0.0f;
    for (int dk = 0; dk < kStateDim; ++dk) {
        const float kv = __bfloat162float(k[qk_base + dk]);
        const float qv = __bfloat162float(q[qk_base + dk]);
        k_ss += kv * kv;
        q_ss += qv * qv;
    }
    const float k_inv = rsqrtf(k_ss + eps);
    const float q_inv = rsqrtf(q_ss + eps) * scale;

    const float sp    = softplus_f32(__bfloat162float(a_raw[gate_off]) + dt_bias[h_v]);
    const float alpha = expf(-expf(A_log[h_v]) * sp);
    const float beta  = sigmoid_f32(__bfloat162float(b_raw[gate_off]));

    float sk = 0.0f;
    for (int dk = 0; dk < kStateDim; ++dk) {
        sk += state_in[s_base + dk] * (__bfloat162float(k[qk_base + dk]) * k_inv);
    }
    const std::int64_t v_off = (static_cast<std::int64_t>(batch) * H_v + h_v) * kStateDim + dv;
    const float delta        = beta * (__bfloat162float(v[v_off]) - alpha * sk);

    float sq = 0.0f;
    for (int dk = 0; dk < kStateDim; ++dk) {
        const float kh  = __bfloat162float(k[qk_base + dk]) * k_inv;
        const float qh  = __bfloat162float(q[qk_base + dk]) * q_inv;
        const float ns  = alpha * state_in[s_base + dk] + delta * kh;
        state_out[s_base + dk] = ns;
        sq += ns * qh;
    }
    out[v_off] = __float2bfloat16_rn(sq);
}

// =============================================================================
// 3.2 Gated DeltaNet Causal Short Conv1D (W = 4) + Fused SiLU
// =============================================================================
// 4-slot ring buffer decode: 128-bit uint4 (8 BF16s/thread), 1 state write instead of 3 shifts!
__global__ void __launch_bounds__(64, 8) gdn_conv1d_decode_ring_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ y,
    int C,
    int ring_pos) {
    const int c_vec = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int c     = c_vec * 8;
    if (c >= C) return;

    const int s0 = (ring_pos + 1) & 3;  // x_{t-3}
    const int s1 = (ring_pos + 2) & 3;  // x_{t-2}
    const int s2 = (ring_pos + 3) & 3;  // x_{t-1}
    const int s3 = ring_pos & 3;        // overwrite with x_t

    const std::int64_t C64 = static_cast<std::int64_t>(C);
    const uint4 x0_u = *reinterpret_cast<const uint4*>(conv_state + static_cast<std::int64_t>(s0) * C64 + c);
    const uint4 x1_u = *reinterpret_cast<const uint4*>(conv_state + static_cast<std::int64_t>(s1) * C64 + c);
    const uint4 x2_u = *reinterpret_cast<const uint4*>(conv_state + static_cast<std::int64_t>(s2) * C64 + c);
    const uint4 x3_u = *reinterpret_cast<const uint4*>(x + c);

    // Update ONLY 1 ring slot in-place (zero shifting of x1, x2!)
    *reinterpret_cast<uint4*>(conv_state + static_cast<std::int64_t>(s3) * C64 + c) = x3_u;

    const uint4 w0_u = *reinterpret_cast<const uint4*>(weight + 0 * C64 + c);
    const uint4 w1_u = *reinterpret_cast<const uint4*>(weight + 1 * C64 + c);
    const uint4 w2_u = *reinterpret_cast<const uint4*>(weight + 2 * C64 + c);
    const uint4 w3_u = *reinterpret_cast<const uint4*>(weight + 3 * C64 + c);
    const uint4 b_u  = (bias != nullptr) ? *reinterpret_cast<const uint4*>(bias + c) : make_uint4(0, 0, 0, 0);

    auto eval_pair = [&](unsigned ux0, unsigned ux1, unsigned ux2, unsigned ux3,
                         unsigned uw0, unsigned uw1, unsigned uw2, unsigned uw3,
                         unsigned ub) -> unsigned {
        const float2 fx0 = unpack_bf16x2_u32(ux0);
        const float2 fx1 = unpack_bf16x2_u32(ux1);
        const float2 fx2 = unpack_bf16x2_u32(ux2);
        const float2 fx3 = unpack_bf16x2_u32(ux3);
        const float2 fw0 = unpack_bf16x2_u32(uw0);
        const float2 fw1 = unpack_bf16x2_u32(uw1);
        const float2 fw2 = unpack_bf16x2_u32(uw2);
        const float2 fw3 = unpack_bf16x2_u32(uw3);
        const float2 fb  = (bias != nullptr) ? unpack_bf16x2_u32(ub) : make_float2(0.0f, 0.0f);

        const float a0 = fmaf(fw3.x, fx3.x, fmaf(fw2.x, fx2.x, fmaf(fw1.x, fx1.x, fmaf(fw0.x, fx0.x, fb.x))));
        const float a1 = fmaf(fw3.y, fx3.y, fmaf(fw2.y, fx2.y, fmaf(fw1.y, fx1.y, fmaf(fw0.y, fx0.y, fb.y))));
        return pack_bf16x2_u32(silu_f32(a0), silu_f32(a1));
    };

    uint4 y_u;
    y_u.x = eval_pair(x0_u.x, x1_u.x, x2_u.x, x3_u.x, w0_u.x, w1_u.x, w2_u.x, w3_u.x, b_u.x);
    y_u.y = eval_pair(x0_u.y, x1_u.y, x2_u.y, x3_u.y, w0_u.y, w1_u.y, w2_u.y, w3_u.y, b_u.y);
    y_u.z = eval_pair(x0_u.z, x1_u.z, x2_u.z, x3_u.z, w0_u.z, w1_u.z, w2_u.z, w3_u.z, b_u.z);
    y_u.w = eval_pair(x0_u.w, x1_u.w, x2_u.w, x3_u.w, w0_u.w, w1_u.w, w2_u.w, w3_u.w, b_u.w);
    *reinterpret_cast<uint4*>(y + c) = y_u;
}

// Naive 3-slot shift-buffer decode baseline (scalar loads/stores, shifts all 3 history rows every step)
__global__ void gdn_conv1d_decode_shift_naive_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ conv_state_3,
    __nv_bfloat16* __restrict__ y,
    int C) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c >= C) return;

    const std::int64_t C64 = static_cast<std::int64_t>(C);
    const __nv_bfloat16 x0 = conv_state_3[0 * C64 + c];
    const __nv_bfloat16 x1 = conv_state_3[1 * C64 + c];
    const __nv_bfloat16 x2 = conv_state_3[2 * C64 + c];
    const __nv_bfloat16 x3 = x[c];

    // Naive 3-row shift traffic (3 writes instead of 1)
    conv_state_3[0 * C64 + c] = x1;
    conv_state_3[1 * C64 + c] = x2;
    conv_state_3[2 * C64 + c] = x3;

    float acc = (bias != nullptr) ? __bfloat162float(bias[c]) : 0.0f;
    acc = fmaf(__bfloat162float(weight[0 * C64 + c]), __bfloat162float(x0), acc);
    acc = fmaf(__bfloat162float(weight[1 * C64 + c]), __bfloat162float(x1), acc);
    acc = fmaf(__bfloat162float(weight[2 * C64 + c]), __bfloat162float(x2), acc);
    acc = fmaf(__bfloat162float(weight[3 * C64 + c]), __bfloat162float(x3), acc);
    y[c] = __float2bfloat16_rn(silu_f32(acc));
}

// Prefill causal conv1d + fused SiLU with 128-bit uint4 register sliding window (T_TILE = 32 tokens/CTA).
// Loads weights ONCE per tile (32x reuse) and each x[t] ONCE (zero redundant reads).
constexpr int kConvPrefillTileT = 32;

__global__ void __launch_bounds__(128, 4) gdn_conv1d_prefill_silu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ conv_state_in,
    __nv_bfloat16* __restrict__ y,
    int T,
    int C,
    int in_ring_pos) {
    const int c_vec   = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int c       = c_vec * 8;
    const int t_start = static_cast<int>(blockIdx.y) * kConvPrefillTileT;
    if (c >= C || t_start >= T) return;

    const int t_end        = min(t_start + kConvPrefillTileT, T);
    const std::int64_t C64 = static_cast<std::int64_t>(C);

    // Load 4 weight vectors + bias ONCE for the entire tile of 32 tokens
    const uint4 w0_u = *reinterpret_cast<const uint4*>(weight + 0 * C64 + c);
    const uint4 w1_u = *reinterpret_cast<const uint4*>(weight + 1 * C64 + c);
    const uint4 w2_u = *reinterpret_cast<const uint4*>(weight + 2 * C64 + c);
    const uint4 w3_u = *reinterpret_cast<const uint4*>(weight + 3 * C64 + c);
    const uint4 b_u  = (bias != nullptr) ? *reinterpret_cast<const uint4*>(bias + c) : make_uint4(0, 0, 0, 0);

    auto load_hist = [&](int pos) -> uint4 {
        if (pos >= 0) {
            return *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(pos) * C64 + c);
        }
        if (conv_state_in == nullptr) {
            return make_uint4(0, 0, 0, 0);
        }
        // pos in {-3, -2, -1} -> slot (in_ring_pos + 4 + pos) & 3
        const int slot = (in_ring_pos + 4 + pos) & 3;
        return *reinterpret_cast<const uint4*>(conv_state_in + static_cast<std::int64_t>(slot) * C64 + c);
    };

    // Prime the 3-element register sliding window
    uint4 x0_u = load_hist(t_start - 3);
    uint4 x1_u = load_hist(t_start - 2);
    uint4 x2_u = load_hist(t_start - 1);

    auto eval_pair = [&](unsigned ux0, unsigned ux1, unsigned ux2, unsigned ux3,
                         unsigned uw0, unsigned uw1, unsigned uw2, unsigned uw3,
                         unsigned ub) -> unsigned {
        const float2 fx0 = unpack_bf16x2_u32(ux0);
        const float2 fx1 = unpack_bf16x2_u32(ux1);
        const float2 fx2 = unpack_bf16x2_u32(ux2);
        const float2 fx3 = unpack_bf16x2_u32(ux3);
        const float2 fw0 = unpack_bf16x2_u32(uw0);
        const float2 fw1 = unpack_bf16x2_u32(uw1);
        const float2 fw2 = unpack_bf16x2_u32(uw2);
        const float2 fw3 = unpack_bf16x2_u32(uw3);
        const float2 fb  = (bias != nullptr) ? unpack_bf16x2_u32(ub) : make_float2(0.0f, 0.0f);

        const float a0 = fmaf(fw3.x, fx3.x, fmaf(fw2.x, fx2.x, fmaf(fw1.x, fx1.x, fmaf(fw0.x, fx0.x, fb.x))));
        const float a1 = fmaf(fw3.y, fx3.y, fmaf(fw2.y, fx2.y, fmaf(fw1.y, fx1.y, fmaf(fw0.y, fx0.y, fb.y))));
        return pack_bf16x2_u32(silu_f32(a0), silu_f32(a1));
    };

    for (int t = t_start; t < t_end; ++t) {
        const uint4 x3_u = *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * C64 + c);
        uint4 y_u;
        y_u.x = eval_pair(x0_u.x, x1_u.x, x2_u.x, x3_u.x, w0_u.x, w1_u.x, w2_u.x, w3_u.x, b_u.x);
        y_u.y = eval_pair(x0_u.y, x1_u.y, x2_u.y, x3_u.y, w0_u.y, w1_u.y, w2_u.y, w3_u.y, b_u.y);
        y_u.z = eval_pair(x0_u.z, x1_u.z, x2_u.z, x3_u.z, w0_u.z, w1_u.z, w2_u.z, w3_u.z, b_u.z);
        y_u.w = eval_pair(x0_u.w, x1_u.w, x2_u.w, x3_u.w, w0_u.w, w1_u.w, w2_u.w, w3_u.w, b_u.w);
        *reinterpret_cast<uint4*>(y + static_cast<std::int64_t>(t) * C64 + c) = y_u;

        x0_u = x1_u;
        x1_u = x2_u;
        x2_u = x3_u;
    }
}

// Race-free ring-buffer snapshot epilogue (supports conv_state_out == conv_state_in for any T >= 1)
__global__ void gdn_conv1d_update_ring_tail_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* conv_state_in,
    __nv_bfloat16* conv_state_out,
    int T,
    int C,
    int in_ring_pos) {
    const int c_vec = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int c     = c_vec * 8;
    if (c >= C) return;

    const std::int64_t C64 = static_cast<std::int64_t>(C);
    auto fetch = [&](int pos) -> uint4 {
        if (pos >= 0) {
            return *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(pos) * C64 + c);
        }
        if (conv_state_in == nullptr) {
            return make_uint4(0, 0, 0, 0);
        }
        const int slot = (in_ring_pos + 4 + pos) & 3;
        return *reinterpret_cast<const uint4*>(conv_state_in + static_cast<std::int64_t>(slot) * C64 + c);
    };

    // Read all 3 final history vectors into registers BEFORE writing (in-place safe!)
    const uint4 h0 = fetch(T - 3);
    const uint4 h1 = fetch(T - 2);
    const uint4 h2 = fetch(T - 1);

    const int out_ring_pos = (in_ring_pos + T) & 3;
    *reinterpret_cast<uint4*>(conv_state_out + static_cast<std::int64_t>((out_ring_pos + 1) & 3) * C64 + c) = h0;
    *reinterpret_cast<uint4*>(conv_state_out + static_cast<std::int64_t>((out_ring_pos + 2) & 3) * C64 + c) = h1;
    *reinterpret_cast<uint4*>(conv_state_out + static_cast<std::int64_t>((out_ring_pos + 3) & 3) * C64 + c) = h2;
}

// =============================================================================
// 3.3 Gated DeltaNet Prefill — Chunkwise Parallel (BT = 64 WY + sm_120a MMA)
// =============================================================================
// Workspace layout (contiguous per head for maximum L2 / cp.async efficiency):
//   - Q_norm : [H_k, num_chunks, 64, 128] FP16
//   - K_norm : [H_k, num_chunks, 64, 128] FP16
//   - A_beta : [H_v, num_chunks, 64, 64]  FP16   where A_beta = (I + L)^{-1} diag(beta)
//   - M_qk   : [H_v, num_chunks, 64, 64]  FP16   where M_qk[i,j] = (i>=j) ? exp(G_i - G_j)*(q_i.k_j) : 0
//   - G_cum  : [H_v, num_chunks, 64]      FP32   where G_cum[i] = sum_{t=0..i} g_t

constexpr int kBT = kGdnChunkSize;  // 64

inline std::size_t align_up_256(std::size_t n) {
    return (n + 255ULL) & ~255ULL;
}

struct Chunk64Workspace {
    __half* q_norm;
    __half* k_norm;
    __half* a_beta;
    __half* m_qk;
    float* g_cum;
    std::size_t total_bytes;
};

inline Chunk64Workspace slice_chunk64_workspace(void* base, int T, int H_k, int H_v) {
    const int num_chunks       = div_up(T, kBT);
    const std::size_t qk_bytes = align_up_256(
        static_cast<std::size_t>(H_k) * static_cast<std::size_t>(num_chunks) * kBT * kStateDim * sizeof(__half));
    const std::size_t mat_bytes = align_up_256(
        static_cast<std::size_t>(H_v) * static_cast<std::size_t>(num_chunks) * kBT * kBT * sizeof(__half));
    const std::size_t g_bytes = align_up_256(
        static_cast<std::size_t>(H_v) * static_cast<std::size_t>(num_chunks) * kBT * sizeof(float));

    auto* ptr = static_cast<std::uint8_t*>(base);
    Chunk64Workspace ws{};
    std::size_t off = 0;
    ws.q_norm       = reinterpret_cast<__half*>(ptr + off);
    off += qk_bytes;
    ws.k_norm       = reinterpret_cast<__half*>(ptr + off);
    off += qk_bytes;
    ws.a_beta       = reinterpret_cast<__half*>(ptr + off);
    off += mat_bytes;
    ws.m_qk         = reinterpret_cast<__half*>(ptr + off);
    off += mat_bytes;
    ws.g_cum        = reinterpret_cast<float*>(ptr + off);
    off += g_bytes;
    ws.total_bytes  = off;
    return ws;
}

// Kernel 1: Per-(chunk, h_k) WY Prepare (128 threads = 4 warps, 64.5 KB dynamic SMEM)
//   - Fused Q/K L2 normalization -> FP16 swizzled SMEM + global Q_norm/K_norm
//   - Tensor Core mma.sync.m16n8k16 Gram matrices KK = K @ K^T & QK = Q @ K^T (computed ONCE per h_k!)
//   - For each value head h_v in GVA group:
//       * 64-element inclusive gate cumsum G_i
//       * Strictly lower triangular L_{i,j} = beta_i * exp(G_i - G_j) * KK_{i,j}
//       * Parallel split: Warps 0-1 solve A = (I + L)^{-1} (0 bank conflict, 100% L broadcast)
//                         Warps 2-3 build & store M_qk (128-bit uint4 coalesced)
//       * All 4 warps scale A * beta[c] & store A_beta (128-bit uint4 coalesced)
struct alignas(256) Prepare64Shared {
    union {
        struct {
            __half q_smem[kBT * kStateDim];  // 16 KB (swizzle128)
            __half k_smem[kBT * kStateDim];  // 16 KB (swizzle128)
        } qk;
        struct {
            float L_smem[kBT * kBT];         // 16 KB (row-major)
            float A_smem[kBT * kBT];         // 16 KB (row-major)
        } wy;
    } u;
    float kk_smem[kBT * kBT];                // 16 KB
    float qk_smem[kBT * kBT];                // 16 KB
    float g_cum[kBT];                        // 256 B
    float beta_s[kBT];                       // 256 B
    float warp0_g_sum;
};

__global__ void __launch_bounds__(128, 1) gdn_chunk64_wy_prepare_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    __half* __restrict__ q_norm_out,
    __half* __restrict__ k_norm_out,
    __half* __restrict__ a_beta_out,
    __half* __restrict__ m_qk_out,
    float* __restrict__ g_cum_out,
    int T,
    int H_k,
    int H_v,
    float eps) {
    extern __shared__ __align__(256) unsigned char smem_raw[];
    Prepare64Shared& sm = *reinterpret_cast<Prepare64Shared*>(smem_raw);

    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int warp       = tid >> 5;
    const int chunk      = static_cast<int>(blockIdx.x);
    const int h_k        = static_cast<int>(blockIdx.y);
    const int num_chunks = static_cast<int>(gridDim.x);
    const int group      = H_v / H_k;
    const int tok_base   = chunk * kBT;

    // -------------------------------------------------------------------------
    // Phase 1: Load Q, K -> L2 Norm -> Swizzled SMEM + Contiguous Global Output
    // -------------------------------------------------------------------------
    const std::int64_t qk_chunk_off =
        (static_cast<std::int64_t>(h_k) * num_chunks + chunk) * (kBT * kStateDim);
    __half* q_dst_chunk = q_norm_out + qk_chunk_off;
    __half* k_dst_chunk = k_norm_out + qk_chunk_off;
    const int col       = lane * 4;

    for (int r = 0; r < 16; ++r) {
        const int row = warp * 16 + r;
        const int tok = tok_base + row;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;

        if (tok < T) {
            const std::int64_t in_off =
                (static_cast<std::int64_t>(tok) * H_k + h_k) * kStateDim + col;
            const uint2 qp = *reinterpret_cast<const uint2*>(q + in_off);
            const uint2 kp = *reinterpret_cast<const uint2*>(k + in_off);
            const float2 q01 = unpack_bf16x2_u32(qp.x);
            const float2 q23 = unpack_bf16x2_u32(qp.y);
            const float2 k01 = unpack_bf16x2_u32(kp.x);
            const float2 k23 = unpack_bf16x2_u32(kp.y);

            const float q_ss  = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
            const float k_ss  = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            const float q_inv = rsqrtf(q_ss + eps);
            const float k_inv = rsqrtf(k_ss + eps);
            q0 = q01.x * q_inv; q1 = q01.y * q_inv; q2 = q23.x * q_inv; q3 = q23.y * q_inv;
            k0 = k01.x * k_inv; k1 = k01.y * k_inv; k2 = k23.x * k_inv; k3 = k23.y * k_inv;
        }

        uint2 q_h2, k_h2;
        q_h2.x = pack_f16x2_sat(q0, q1);
        q_h2.y = pack_f16x2_sat(q2, q3);
        k_h2.x = pack_f16x2_sat(k0, k1);
        k_h2.y = pack_f16x2_sat(k2, k3);

        *reinterpret_cast<uint2*>(q_dst_chunk + row * kStateDim + col) = q_h2;
        *reinterpret_cast<uint2*>(k_dst_chunk + row * kStateDim + col) = k_h2;

        // Since col is a multiple of 4 and swizzle flips only bits 3..5, col..col+3 remain contiguous!
        const int sw_idx = swizzle128(row, col);
        *reinterpret_cast<uint2*>(sm.u.qk.q_smem + sw_idx) = q_h2;
        *reinterpret_cast<uint2*>(sm.u.qk.k_smem + sw_idx) = k_h2;
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Phase 2: Tensor Core Gram Matrices KK = K @ K^T & QK = Q @ K^T (64 x 64)
    // Each warp computes a 16 x 64 strip (8 tiles of m16n8k16).
    // -------------------------------------------------------------------------
    const int m_base = warp * 16;
    const int g_row  = lane >> 2;  // 0..7
    const int t_col  = lane & 3;   // 0..3

    // 2a. KK = K @ K^T
    {
        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f;
        }
#pragma unroll
        for (int ki = 0; ki < kStateDim; ki += 16) {
            unsigned af[4];
            const int ar = m_base + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int ac = ki + (lane >> 4) * 8;
            ldmatrix_x4(af[0], af[1], af[2], af[3], smem_u32(sm.u.qk.k_smem + swizzle128(ar, ac)));
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                unsigned bf[2];
                const int br = n * 8 + (lane & 7);
                const int bc = ki + ((lane >> 3) & 1) * 8;
                ldmatrix_x2(bf[0], bf[1], smem_u32(sm.u.qk.k_smem + swizzle128(br, bc)));
                mma_f16_f32acc(acc[n][0], acc[n][1], acc[n][2], acc[n][3],
                               af[0], af[1], af[2], af[3], bf[0], bf[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c0 = n * 8 + t_col * 2;
            sm.kk_smem[(m_base + g_row) * kBT + c0]         = acc[n][0];
            sm.kk_smem[(m_base + g_row) * kBT + c0 + 1]     = acc[n][1];
            sm.kk_smem[(m_base + g_row + 8) * kBT + c0]     = acc[n][2];
            sm.kk_smem[(m_base + g_row + 8) * kBT + c0 + 1] = acc[n][3];
        }
    }

    // 2b. QK = Q @ K^T
    {
        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f;
        }
#pragma unroll
        for (int ki = 0; ki < kStateDim; ki += 16) {
            unsigned af[4];
            const int ar = m_base + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int ac = ki + (lane >> 4) * 8;
            ldmatrix_x4(af[0], af[1], af[2], af[3], smem_u32(sm.u.qk.q_smem + swizzle128(ar, ac)));
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                unsigned bf[2];
                const int br = n * 8 + (lane & 7);
                const int bc = ki + ((lane >> 3) & 1) * 8;
                ldmatrix_x2(bf[0], bf[1], smem_u32(sm.u.qk.k_smem + swizzle128(br, bc)));
                mma_f16_f32acc(acc[n][0], acc[n][1], acc[n][2], acc[n][3],
                               af[0], af[1], af[2], af[3], bf[0], bf[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c0 = n * 8 + t_col * 2;
            sm.qk_smem[(m_base + g_row) * kBT + c0]         = acc[n][0];
            sm.qk_smem[(m_base + g_row) * kBT + c0 + 1]     = acc[n][1];
            sm.qk_smem[(m_base + g_row + 8) * kBT + c0]     = acc[n][2];
            sm.qk_smem[(m_base + g_row + 8) * kBT + c0 + 1] = acc[n][3];
        }
    }
    __syncthreads();  // sm.u.qk is now dead; reuse its 32 KB as sm.u.wy (L_smem + A_smem)

    // -------------------------------------------------------------------------
    // Phase 3: Per-Value-Head WY Triangular Solve A = (I + L)^{-1} & M_qk
    // -------------------------------------------------------------------------
    for (int g_idx = 0; g_idx < group; ++g_idx) {
        const int h_v = h_k * group + g_idx;

        // 3a. 64-token inclusive prefix sum of log-decay g
        if (tid < kBT) {
            const int tok = tok_base + tid;
            float gv      = (tok < T) ? g[static_cast<std::int64_t>(tok) * H_v + h_v] : 0.0f;
            float bv      = (tok < T) ? beta[static_cast<std::int64_t>(tok) * H_v + h_v] : 0.0f;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up_sync(kFullMask, gv, off);
                if (lane >= off) gv += prev;
            }
            if (tid == 31) sm.warp0_g_sum = gv;
            sm.g_cum[tid]  = gv;
            sm.beta_s[tid] = bv;
        }
        __syncthreads();
        if (tid >= 32 && tid < kBT) {
            sm.g_cum[tid] += sm.warp0_g_sum;
        }
        __syncthreads();
        if (tid < kBT) {
            g_cum_out[(static_cast<std::int64_t>(h_v) * num_chunks + chunk) * kBT + tid] = sm.g_cum[tid];
        }

        // 3b. Build strictly lower-triangular L and initialize A = I
        for (int e = tid; e < kBT * kBT; e += 128) {
            const int r = e >> 6;
            const int c = e & 63;
            sm.u.wy.L_smem[e] =
                (r > c) ? (sm.beta_s[r] * expf(sm.g_cum[r] - sm.g_cum[c]) * sm.kk_smem[e]) : 0.0f;
            sm.u.wy.A_smem[e] = (r == c) ? 1.0f : 0.0f;
        }
        __syncthreads();

        // 3c. Parallel split:
        //   - Warps 0-1 (tid < 64): Exact FP32 forward substitution A = (I + L)^{-1}
        //     (warp-uniform r and j_start -> 100% SMEM broadcast on L, 0 bank conflicts on A!)
        //   - Warps 2-3 (tid >= 64): Build & write M_qk (64 x 64 FP16, coalesced uint4)
        if (tid < 64) {
            const int c       = tid;
            const int j_start = (tid >= 32) ? 32 : 0;
            const int r_start = (tid >= 32) ? 33 : 1;
            for (int r = r_start; r < kBT; ++r) {
                if (c < r) {
                    float acc = 0.0f;
                    for (int j = j_start; j < r; ++j) {
                        acc = fmaf(-sm.u.wy.L_smem[r * kBT + j], sm.u.wy.A_smem[j * kBT + c], acc);
                    }
                    sm.u.wy.A_smem[r * kBT + c] = acc;
                }
            }
        } else {
            const int lt      = tid - 64;        // 0..63
            const int sub_row = lt >> 3;         // 0..7
            const int col0    = (lt & 7) << 3;   // 0, 8, ..., 56
            __half* mqk_dst =
                m_qk_out + (static_cast<std::int64_t>(h_v) * num_chunks + chunk) * (kBT * kBT);
            for (int r_blk = 0; r_blk < kBT; r_blk += 8) {
                const int r     = r_blk + sub_row;
                const float g_r = sm.g_cum[r];
                auto eval_m = [&](int c) -> float {
                    return (r >= c) ? (expf(g_r - sm.g_cum[c]) * sm.qk_smem[r * kBT + c]) : 0.0f;
                };
                uint4 out_vec;
                out_vec.x = pack_f16x2_sat(eval_m(col0 + 0), eval_m(col0 + 1));
                out_vec.y = pack_f16x2_sat(eval_m(col0 + 2), eval_m(col0 + 3));
                out_vec.z = pack_f16x2_sat(eval_m(col0 + 4), eval_m(col0 + 5));
                out_vec.w = pack_f16x2_sat(eval_m(col0 + 6), eval_m(col0 + 7));
                *reinterpret_cast<uint4*>(mqk_dst + r * kBT + col0) = out_vec;
            }
        }
        __syncthreads();

        // 3d. All 4 warps scale A_beta = A * diag(beta) and store FP16 (coalesced uint4)
        {
            const int sub_row = tid >> 3;        // 0..15
            const int col0    = (tid & 7) << 3;  // 0, 8, ..., 56
            __half* ab_dst =
                a_beta_out + (static_cast<std::int64_t>(h_v) * num_chunks + chunk) * (kBT * kBT);
            for (int r_blk = 0; r_blk < kBT; r_blk += 16) {
                const int r = r_blk + sub_row;
                auto eval_ab = [&](int c) -> float {
                    return (r >= c) ? (sm.u.wy.A_smem[r * kBT + c] * sm.beta_s[c]) : 0.0f;
                };
                uint4 out_vec;
                out_vec.x = pack_f16x2_sat(eval_ab(col0 + 0), eval_ab(col0 + 1));
                out_vec.y = pack_f16x2_sat(eval_ab(col0 + 2), eval_ab(col0 + 3));
                out_vec.z = pack_f16x2_sat(eval_ab(col0 + 4), eval_ab(col0 + 5));
                out_vec.w = pack_f16x2_sat(eval_ab(col0 + 6), eval_ab(col0 + 7));
                *reinterpret_cast<uint4*>(ab_dst + r * kBT + col0) = out_vec;
            }
        }
        __syncthreads();
    }
}

// Kernel 2: Fused Inter-Chunk State Scan + Output Kernel (BT = 64, sm_120a MMA + movmatrix + cp.async)
//   - Grid = H_v * (128 / 32) = 128 CTAs (ordered h_v*4 + stripe so sibling stripes share L2!)
//   - Block = 128 threads (4 warps), each warp owns 8 V columns x ALL 128 K rows in FP32 registers!
//   - S[128, 8] stays 100% resident in registers (32 FP32 regs/thread) across ALL chunks (ZERO h spill!)
//   - SMEM = 36.25 KB -> 2 CTAs/SM resident simultaneously on 36 SMs!
constexpr int kScanDvTile = 32;

struct alignas(256) Scan64Shared {
    __half k_smem[kBT * kStateDim];             // 16 KB (swizzle128)
    union {
        __half q_smem[kBT * kStateDim];         // 16 KB (swizzle128), Phase A
        struct {
            __half a_beta[kBT * kBT];           // 8 KB  (swizzle64),  Phase B
            __half m_qk[kBT * kBT];             // 8 KB  (swizzle64),  Phase B
        } ctrl;
    } u;
    __nv_bfloat16 v_smem[kBT * kScanDvTile];    // 4 KB (row-major [64, 32])
    float g_cum[kBT];                           // 256 B
};

__global__ void __launch_bounds__(128, 2) gdn_chunk64_fused_scan_output_kernel(
    const __half* __restrict__ q_norm,
    const __half* __restrict__ k_norm,
    const __half* __restrict__ a_beta,
    const __half* __restrict__ m_qk,
    const float* __restrict__ g_cum,
    const __nv_bfloat16* __restrict__ v,
    const float* initial_state,
    float* final_state,
    __nv_bfloat16* __restrict__ out,
    int T,
    int H_k,
    int H_v,
    int num_chunks,
    float scale) {
    extern __shared__ __align__(256) unsigned char smem_raw[];
    Scan64Shared& sm = *reinterpret_cast<Scan64Shared*>(smem_raw);

    constexpr int kStripesPerHead = kStateDim / kScanDvTile;  // 4
    const int tid      = static_cast<int>(threadIdx.x);
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int h_v      = static_cast<int>(blockIdx.x) / kStripesPerHead;
    const int stripe   = static_cast<int>(blockIdx.x) % kStripesPerHead;
    const int h_k      = h_v / (H_v / H_k);
    const int dv_block = stripe * kScanDvTile;
    const int dv_warp  = dv_block + warp * 8;
    const int g_row    = lane >> 2;  // 0..7
    const int t_col    = lane & 3;   // 0..3

    // Load initial state S^T[128, 8] into FP32 MMA C-fragment registers (32 regs/thread)
    float state[8][4];
    if (initial_state != nullptr) {
        const float* s_head = initial_state + static_cast<std::int64_t>(h_v) * (kStateDim * kStateDim);
        const int dv0 = dv_warp + t_col * 2;
        const int dv1 = dv0 + 1;
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const int dk0 = mi * 16 + g_row;
            const int dk1 = dk0 + 8;
            state[mi][0]  = s_head[dv0 * kStateDim + dk0];
            state[mi][1]  = s_head[dv1 * kStateDim + dk0];
            state[mi][2]  = s_head[dv0 * kStateDim + dk1];
            state[mi][3]  = s_head[dv1 * kStateDim + dk1];
        }
    } else {
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            state[mi][0] = 0.0f; state[mi][1] = 0.0f; state[mi][2] = 0.0f; state[mi][3] = 0.0f;
        }
    }

    const std::int64_t qk_head_base   = static_cast<std::int64_t>(h_k) * num_chunks * (kBT * kStateDim);
    const std::int64_t ctrl_head_base = static_cast<std::int64_t>(h_v) * num_chunks * (kBT * kBT);
    const std::int64_t g_head_base    = static_cast<std::int64_t>(h_v) * num_chunks * kBT;

    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        // ---------------------------------------------------------------------
        // Stage Load A: cp.async K_norm (16 KB), Q_norm (16 KB), V_tile (4 KB), G_cum (256 B)
        // ---------------------------------------------------------------------
        const __half* k_src = k_norm + qk_head_base + static_cast<std::int64_t>(chunk) * (kBT * kStateDim);
        const __half* q_src = q_norm + qk_head_base + static_cast<std::int64_t>(chunk) * (kBT * kStateDim);

        // 64 * 128 / 8 = 1024 uint4 vectors -> 8 iterations per thread (128 threads)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 128;
            const int row = idx >> 4;         // 0..63
            const int col = (idx & 15) << 3;  // 0, 8, ..., 120
            const int sw  = swizzle128(row, col);
            cp_async_16(sm.k_smem + sw, k_src + row * kStateDim + col);
            cp_async_16(sm.u.q_smem + sw, q_src + row * kStateDim + col);
        }

        // V_tile[64, 32] BF16 -> 256 uint4 vectors -> 2 iterations per thread
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx       = tid + i * 128;
            const int row       = idx >> 2;        // 0..63
            const int col       = (idx & 3) << 3;  // 0, 8, 16, 24
            const int tok       = chunk * kBT + row;
            const int valid_tok = (tok < T) ? tok : 0;
            const __nv_bfloat16* v_src =
                v + (static_cast<std::int64_t>(valid_tok) * H_v + h_v) * kStateDim + dv_block + col;
            cp_async_16_zfill(sm.v_smem + row * kScanDvTile + col, v_src, (tok < T) ? 16 : 0);
        }

        if (tid < kBT) {
            sm.g_cum[tid] = g_cum[g_head_base + static_cast<std::int64_t>(chunk) * kBT + tid];
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        // ---------------------------------------------------------------------
        // Phase A: pred[64, 8] = K_norm @ S^T  &  o_acc[64, 8] = Q_norm @ S^T
        // S^T stays in registers and is transposed on-the-fly with movmatrix!
        // ---------------------------------------------------------------------
        float pred[4][4];
        float o_acc[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            pred[mi][0]  = 0.0f; pred[mi][1]  = 0.0f; pred[mi][2]  = 0.0f; pred[mi][3]  = 0.0f;
            o_acc[mi][0] = 0.0f; o_acc[mi][1] = 0.0f; o_acc[mi][2] = 0.0f; o_acc[mi][3] = 0.0f;
        }

#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const unsigned s_b0 = movmatrix_trans_b16(pack_f16x2_sat(state[ki][0], state[ki][1]));
            const unsigned s_b1 = movmatrix_trans_b16(pack_f16x2_sat(state[ki][2], state[ki][3]));
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                unsigned ka[4], qa[4];
                const int ar = mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ac = ki * 16 + (lane >> 4) * 8;
                const int sw = swizzle128(ar, ac);
                ldmatrix_x4(ka[0], ka[1], ka[2], ka[3], smem_u32(sm.k_smem + sw));
                mma_f16_f32acc(pred[mi][0], pred[mi][1], pred[mi][2], pred[mi][3],
                               ka[0], ka[1], ka[2], ka[3], s_b0, s_b1);
                ldmatrix_x4(qa[0], qa[1], qa[2], qa[3], smem_u32(sm.u.q_smem + sw));
                mma_f16_f32acc(o_acc[mi][0], o_acc[mi][1], o_acc[mi][2], o_acc[mi][3],
                               qa[0], qa[1], qa[2], qa[3], s_b0, s_b1);
            }
        }
        __syncthreads();  // Ensure all warps finished reading u.q_smem before overwriting u.ctrl

        // ---------------------------------------------------------------------
        // Stage Load B: cp.async A_beta (8 KB) & M_qk (8 KB) into u.ctrl
        // Overlap cp.async latency with computing R = V - diag(exp(G)) * pred!
        // ---------------------------------------------------------------------
        const __half* ab_src = a_beta + ctrl_head_base + static_cast<std::int64_t>(chunk) * (kBT * kBT);
        const __half* mq_src = m_qk + ctrl_head_base + static_cast<std::int64_t>(chunk) * (kBT * kBT);
        // 64 * 64 / 8 = 512 uint4 vectors -> 4 iterations per thread (128 threads)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int row = idx >> 3;        // 0..63
            const int col = (idx & 7) << 3;  // 0, 8, ..., 56
            const int sw  = swizzle64(row, col);
            cp_async_16(sm.u.ctrl.a_beta + sw, ab_src + row * kBT + col);
            cp_async_16(sm.u.ctrl.m_qk + sw, mq_src + row * kBT + col);
        }
        cp_async_commit();

        // While A_beta and M_qk are streaming in, compute R_b[4][2] and scale o_acc by exp(G)
        unsigned rb[4][2];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0      = mi * 16 + g_row;
            const int r1      = r0 + 8;
            const float eg0   = expf(sm.g_cum[r0]);
            const float eg1   = expf(sm.g_cum[r1]);
            const int v_col   = warp * 8 + t_col * 2;
            const unsigned u0 = *reinterpret_cast<const unsigned*>(sm.v_smem + r0 * kScanDvTile + v_col);
            const unsigned u1 = *reinterpret_cast<const unsigned*>(sm.v_smem + r1 * kScanDvTile + v_col);
            const float2 v0   = unpack_bf16x2_u32(u0);
            const float2 v1   = unpack_bf16x2_u32(u1);

            const float res0 = v0.x - eg0 * pred[mi][0];
            const float res1 = v0.y - eg0 * pred[mi][1];
            const float res2 = v1.x - eg1 * pred[mi][2];
            const float res3 = v1.y - eg1 * pred[mi][3];

            rb[mi][0] = movmatrix_trans_b16(pack_f16x2_sat(res0, res1));
            rb[mi][1] = movmatrix_trans_b16(pack_f16x2_sat(res2, res3));

            o_acc[mi][0] *= eg0;
            o_acc[mi][1] *= eg0;
            o_acc[mi][2] *= eg1;
            o_acc[mi][3] *= eg1;
        }

        cp_async_wait<0>();
        __syncthreads();

        // ---------------------------------------------------------------------
        // Phase B1: V_new = A_beta @ R  (lower-triangular: 10 tiles instead of 16!)
        // Reuses pred[4][4] registers in-place to hold vnew[4][4].
        // ---------------------------------------------------------------------
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            pred[mi][0] = 0.0f; pred[mi][1] = 0.0f; pred[mi][2] = 0.0f; pred[mi][3] = 0.0f;
#pragma unroll
            for (int ki = 0; ki <= mi; ++ki) {
                unsigned af[4];
                const int ar = mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ac = ki * 16 + (lane >> 4) * 8;
                ldmatrix_x4(af[0], af[1], af[2], af[3], smem_u32(sm.u.ctrl.a_beta + swizzle64(ar, ac)));
                mma_f16_f32acc(pred[mi][0], pred[mi][1], pred[mi][2], pred[mi][3],
                               af[0], af[1], af[2], af[3], rb[ki][0], rb[ki][1]);
            }
        }

        // Pack V_new into B-fragments for M_qk @ V_new
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            rb[ki][0] = movmatrix_trans_b16(pack_f16x2_sat(pred[ki][0], pred[ki][1]));
            rb[ki][1] = movmatrix_trans_b16(pack_f16x2_sat(pred[ki][2], pred[ki][3]));
        }

        // ---------------------------------------------------------------------
        // Phase B2: O = (diag(exp(G)) * O_inter + M_qk @ V_new) * scale -> Store BF16
        // ---------------------------------------------------------------------
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
            for (int ki = 0; ki <= mi; ++ki) {
                unsigned mf[4];
                const int ar = mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ac = ki * 16 + (lane >> 4) * 8;
                ldmatrix_x4(mf[0], mf[1], mf[2], mf[3], smem_u32(sm.u.ctrl.m_qk + swizzle64(ar, ac)));
                mma_f16_f32acc(o_acc[mi][0], o_acc[mi][1], o_acc[mi][2], o_acc[mi][3],
                               mf[0], mf[1], mf[2], mf[3], rb[ki][0], rb[ki][1]);
            }

            const int tok0 = chunk * kBT + mi * 16 + g_row;
            const int tok1 = tok0 + 8;
            const int dv0  = dv_warp + t_col * 2;
            if (tok0 < T) {
                const std::int64_t off0 =
                    (static_cast<std::int64_t>(tok0) * H_v + h_v) * kStateDim + dv0;
                *reinterpret_cast<unsigned*>(out + off0) =
                    pack_bf16x2_u32(o_acc[mi][0] * scale, o_acc[mi][1] * scale);
            }
            if (tok1 < T) {
                const std::int64_t off1 =
                    (static_cast<std::int64_t>(tok1) * H_v + h_v) * kStateDim + dv0;
                *reinterpret_cast<unsigned*>(out + off1) =
                    pack_bf16x2_u32(o_acc[mi][2] * scale, o_acc[mi][3] * scale);
            }
        }

        // ---------------------------------------------------------------------
        // Phase B3: S^T = exp(G_last) * S^T + K_norm^T @ (diag(exp(G_last - G)) * V_new)
        // ---------------------------------------------------------------------
        const float g_last = sm.g_cum[kBT - 1];
        const float decay  = expf(g_last);
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int r0   = ki * 16 + g_row;
            const int r1   = r0 + 8;
            const float s0 = expf(g_last - sm.g_cum[r0]);
            const float s1 = expf(g_last - sm.g_cum[r1]);
            rb[ki][0] = movmatrix_trans_b16(pack_f16x2_sat(s0 * pred[ki][0], s0 * pred[ki][1]));
            rb[ki][1] = movmatrix_trans_b16(pack_f16x2_sat(s1 * pred[ki][2], s1 * pred[ki][3]));
        }

#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            state[mi][0] *= decay;
            state[mi][1] *= decay;
            state[mi][2] *= decay;
            state[mi][3] *= decay;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                unsigned ktf[4];
                const int kr = ki * 16 + (lane & 7) + (lane >> 4) * 8;
                const int kc = mi * 16 + ((lane >> 3) & 1) * 8;
                ldmatrix_x4_t(ktf[0], ktf[1], ktf[2], ktf[3], smem_u32(sm.k_smem + swizzle128(kr, kc)));
                mma_f16_f32acc(state[mi][0], state[mi][1], state[mi][2], state[mi][3],
                               ktf[0], ktf[1], ktf[2], ktf[3], rb[ki][0], rb[ki][1]);
            }
        }
        __syncthreads();  // Wait for all warps before next chunk overwrites SMEM
    }

    // Store final FP32 state [H_v, 128, 128] (exact match with 3.1 Decode layout!)
    if (final_state != nullptr) {
        float* s_head = final_state + static_cast<std::int64_t>(h_v) * (kStateDim * kStateDim);
        const int dv0 = dv_warp + t_col * 2;
        const int dv1 = dv0 + 1;
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const int dk0 = mi * 16 + g_row;
            const int dk1 = dk0 + 8;
            s_head[dv0 * kStateDim + dk0] = state[mi][0];
            s_head[dv1 * kStateDim + dk0] = state[mi][1];
            s_head[dv0 * kStateDim + dk1] = state[mi][2];
            s_head[dv1 * kStateDim + dk1] = state[mi][3];
        }
    }
}

// Serial step-by-step recurrent prefill baseline (for apples-to-apples comparison vs Chunk-64 WY)
__global__ void __launch_bounds__(128, 4) gdn_prefill_recurrent_naive_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* initial_state,
    float* final_state,
    __nv_bfloat16* __restrict__ out,
    int T,
    int H_k,
    int H_v,
    float scale,
    float eps) {
    constexpr int kDvPerWarp = 4;
    constexpr int kNumWarps  = 4;
    constexpr int kBlockDv   = kDvPerWarp * kNumWarps;

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int h_v    = static_cast<int>(blockIdx.x);
    const int dv_blk = static_cast<int>(blockIdx.y) * kBlockDv;
    const int h_k    = h_v / (H_v / H_k);
    const int dv0    = dv_blk + warp * kDvPerWarp;
    const int dk0    = lane * 4;

    float4 s[kDvPerWarp];
    if (initial_state != nullptr) {
        const float* s_head = initial_state + static_cast<std::int64_t>(h_v) * (kStateDim * kStateDim);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            s[r] = *reinterpret_cast<const float4*>(s_head + (dv0 + r) * kStateDim + dk0);
        }
    } else {
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            s[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    for (int t = 0; t < T; ++t) {
        const std::int64_t qk_off = (static_cast<std::int64_t>(t) * H_k + h_k) * kStateDim + dk0;
        const uint2 k_pack        = *reinterpret_cast<const uint2*>(k + qk_off);
        const uint2 q_pack        = *reinterpret_cast<const uint2*>(q + qk_off);
        const float2 k01          = unpack_bf16x2_u32(k_pack.x);
        const float2 k23          = unpack_bf16x2_u32(k_pack.y);
        const float2 q01          = unpack_bf16x2_u32(q_pack.x);
        const float2 q23          = unpack_bf16x2_u32(q_pack.y);

        const float k_inv = rsqrtf(warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + eps);
        const float q_inv = rsqrtf(warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + eps) * scale;
        const float kr0 = k01.x * k_inv, kr1 = k01.y * k_inv, kr2 = k23.x * k_inv, kr3 = k23.y * k_inv;
        const float qr0 = q01.x * q_inv, qr1 = q01.y * q_inv, qr2 = q23.x * q_inv, qr3 = q23.y * q_inv;

        const std::int64_t g_off = static_cast<std::int64_t>(t) * H_v + h_v;
        const float alpha        = expf(g[g_off]);
        const float beta_val     = beta[g_off];

        const std::int64_t v_off = (static_cast<std::int64_t>(t) * H_v + h_v) * kStateDim + dv0;
        const uint2 v_pack       = *reinterpret_cast<const uint2*>(v + v_off);
        const float2 v01         = unpack_bf16x2_u32(v_pack.x);
        const float2 v23         = unpack_bf16x2_u32(v_pack.y);
        const float v_reg[4]     = {v01.x, v01.y, v23.x, v23.y};

        float out_reg[kDvPerWarp];
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            float sk = warp_reduce_sum(fmaf(s[r].x, kr0, fmaf(s[r].y, kr1, fmaf(s[r].z, kr2, s[r].w * kr3))));
            const float delta = beta_val * (v_reg[r] - alpha * sk);
            s[r].x = fmaf(alpha, s[r].x, delta * kr0);
            s[r].y = fmaf(alpha, s[r].y, delta * kr1);
            s[r].z = fmaf(alpha, s[r].z, delta * kr2);
            s[r].w = fmaf(alpha, s[r].w, delta * kr3);
            out_reg[r] = warp_reduce_sum(fmaf(s[r].x, qr0, fmaf(s[r].y, qr1, fmaf(s[r].z, qr2, s[r].w * qr3))));
        }

        if (lane == 0) {
            uint2 o_pack;
            o_pack.x = pack_bf16x2_u32(out_reg[0], out_reg[1]);
            o_pack.y = pack_bf16x2_u32(out_reg[2], out_reg[3]);
            *reinterpret_cast<uint2*>(out + v_off) = o_pack;
        }
    }

    if (final_state != nullptr) {
        float* s_head = final_state + static_cast<std::int64_t>(h_v) * (kStateDim * kStateDim);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            *reinterpret_cast<float4*>(s_head + (dv0 + r) * kStateDim + dk0) = s[r];
        }
    }
}

}  // namespace

// =============================================================================
// Public Launchers
// =============================================================================

void gdn_decode_fused(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* a_raw,
    const __nv_bfloat16* b_raw,
    const float* A_log,
    const float* dt_bias,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* out,
    int B,
    int H_k,
    int H_v,
    float scale,
    float eps,
    cudaStream_t stream) {
    if (B <= 0 || H_k <= 0 || H_v <= 0) return;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(kStateDim)));
    const dim3 grid(static_cast<unsigned>(H_v), static_cast<unsigned>(kStateDim / 16), static_cast<unsigned>(B));
    gdn_decode_fused_kernel<true, true, false><<<grid, 128, 0, stream>>>(
        q, k, v, a_raw, b_raw, A_log, dt_bias, nullptr, nullptr, nullptr,
        state_in, state_out, out, H_k, H_v, eff_scale, eps);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_decode_fused_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* a_raw,
    const __nv_bfloat16* b_raw,
    const float* A_log,
    const float* dt_bias,
    const __nv_bfloat16* z_gate,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* out,
    int B,
    int H_k,
    int H_v,
    float scale,
    float eps,
    cudaStream_t stream) {
    if (B <= 0 || H_k <= 0 || H_v <= 0) return;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(kStateDim)));
    const dim3 grid(static_cast<unsigned>(H_v), static_cast<unsigned>(kStateDim / 16), static_cast<unsigned>(B));
    if (z_gate != nullptr) {
        gdn_decode_fused_kernel<true, true, true><<<grid, 128, 0, stream>>>(
            q, k, v, a_raw, b_raw, A_log, dt_bias, nullptr, nullptr, z_gate,
            state_in, state_out, out, H_k, H_v, eff_scale, eps);
    } else {
        gdn_decode_fused_kernel<true, true, false><<<grid, 128, 0, stream>>>(
            q, k, v, a_raw, b_raw, A_log, dt_bias, nullptr, nullptr, nullptr,
            state_in, state_out, out, H_k, H_v, eff_scale, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdn_wa_wb_gemv_fused(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W_a,
    const __nv_bfloat16* W_b,
    __nv_bfloat16* out_a,
    __nv_bfloat16* out_b,
    int N_a,
    int N_b,
    int K,
    cudaStream_t stream) {
    const int total_rows = N_a + N_b;
    if (total_rows <= 0 || K <= 0) return;
    constexpr int kWarps = 4;
    gdn_wa_wb_gemv_fused_kernel<kWarps><<<static_cast<unsigned>(total_rows), kWarps * 32, 0, stream>>>(
        x, W_a, W_b, out_a, out_b, N_a, N_b, K);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_decode_precomputed_gate(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* out,
    int B,
    int H_k,
    int H_v,
    bool normalize_qk,
    float scale,
    float eps,
    cudaStream_t stream) {
    if (B <= 0 || H_k <= 0 || H_v <= 0) return;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(kStateDim)));
    const dim3 grid(static_cast<unsigned>(H_v), static_cast<unsigned>(kStateDim / 16), static_cast<unsigned>(B));
    if (normalize_qk) {
        gdn_decode_fused_kernel<false, true, false><<<grid, 128, 0, stream>>>(
            q, k, v, nullptr, nullptr, nullptr, nullptr, g, beta, nullptr,
            state_in, state_out, out, H_k, H_v, eff_scale, eps);
    } else {
        gdn_decode_fused_kernel<false, false, false><<<grid, 128, 0, stream>>>(
            q, k, v, nullptr, nullptr, nullptr, nullptr, g, beta, nullptr,
            state_in, state_out, out, H_k, H_v, eff_scale, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdn_decode_naive_v0(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* a_raw,
    const __nv_bfloat16* b_raw,
    const float* A_log,
    const float* dt_bias,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* out,
    int B,
    int H_k,
    int H_v,
    float scale,
    float eps,
    cudaStream_t stream) {
    if (B <= 0 || H_k <= 0 || H_v <= 0) return;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(kStateDim)));
    const dim3 grid(static_cast<unsigned>(H_v), static_cast<unsigned>(B));
    gdn_decode_naive_v0_kernel<<<grid, kStateDim, 0, stream>>>(
        q, k, v, a_raw, b_raw, A_log, dt_bias,
        state_in, state_out, out, H_k, H_v, eff_scale, eps);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_conv1d_decode_ring(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* y,
    int C,
    int ring_pos,
    cudaStream_t stream) {
    if (C <= 0) return;
    constexpr int kThreads = 64;
    const int n_vec        = div_up(C, 8);
    const int blocks       = div_up(n_vec, kThreads);
    gdn_conv1d_decode_ring_kernel<<<blocks, kThreads, 0, stream>>>(
        x, weight, bias, conv_state, y, C, ring_pos & 3);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_conv1d_decode_shift_naive(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* conv_state_3,
    __nv_bfloat16* y,
    int C,
    cudaStream_t stream) {
    if (C <= 0) return;
    constexpr int kThreads = 256;
    const int blocks       = div_up(C, kThreads);
    gdn_conv1d_decode_shift_naive_kernel<<<blocks, kThreads, 0, stream>>>(
        x, weight, bias, conv_state_3, y, C);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_conv1d_prefill_silu(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* conv_state_in,
    __nv_bfloat16* conv_state_out,
    __nv_bfloat16* y,
    int T,
    int C,
    int in_ring_pos,
    cudaStream_t stream) {
    if (T <= 0 || C <= 0) return;
    constexpr int kThreads = 128;
    const int n_vec        = div_up(C, 8);
    const dim3 grid(static_cast<unsigned>(div_up(n_vec, kThreads)),
                    static_cast<unsigned>(div_up(T, kConvPrefillTileT)));
    gdn_conv1d_prefill_silu_kernel<<<grid, kThreads, 0, stream>>>(
        x, weight, bias, conv_state_in, y, T, C, in_ring_pos & 3);
    CUDA_CHECK(cudaGetLastError());

    if (conv_state_out != nullptr) {
        const int tail_blocks = div_up(n_vec, 64);
        gdn_conv1d_update_ring_tail_kernel<<<tail_blocks, 64, 0, stream>>>(
            x, conv_state_in, conv_state_out, T, C, in_ring_pos & 3);
        CUDA_CHECK(cudaGetLastError());
    }
}

std::size_t gdn_prefill_chunkwise_workspace_bytes(int T, int H_k, int H_v) {
    if (T <= 0 || H_k <= 0 || H_v <= 0) return 0;
    return slice_chunk64_workspace(nullptr, T, H_k, H_v).total_bytes;
}

void gdn_prefill_chunkwise(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const float* initial_state,
    float* final_state,
    __nv_bfloat16* out,
    void* workspace,
    int T,
    int H_k,
    int H_v,
    float scale,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || H_k <= 0 || H_v <= 0) return;

    static bool smem_configured = false;
    if (!smem_configured) {
        CUDA_CHECK(cudaFuncSetAttribute(
            gdn_chunk64_wy_prepare_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Prepare64Shared))));
        CUDA_CHECK(cudaFuncSetAttribute(
            gdn_chunk64_fused_scan_output_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Scan64Shared))));
        smem_configured = true;
    }

    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(kStateDim)));
    const int num_chunks  = div_up(T, kBT);
    const Chunk64Workspace ws = slice_chunk64_workspace(workspace, T, H_k, H_v);

    const dim3 prep_grid(static_cast<unsigned>(num_chunks), static_cast<unsigned>(H_k));
    gdn_chunk64_wy_prepare_kernel<<<prep_grid, 128, sizeof(Prepare64Shared), stream>>>(
        q, k, g, beta,
        ws.q_norm, ws.k_norm, ws.a_beta, ws.m_qk, ws.g_cum,
        T, H_k, H_v, eps);
    CUDA_CHECK(cudaGetLastError());

    const int scan_blocks = H_v * (kStateDim / kScanDvTile);
    gdn_chunk64_fused_scan_output_kernel<<<scan_blocks, 128, sizeof(Scan64Shared), stream>>>(
        ws.q_norm, ws.k_norm, ws.a_beta, ws.m_qk, ws.g_cum,
        v, initial_state, final_state, out,
        T, H_k, H_v, num_chunks, eff_scale);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_prefill_recurrent_naive(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const float* initial_state,
    float* final_state,
    __nv_bfloat16* out,
    int T,
    int H_k,
    int H_v,
    float scale,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || H_k <= 0 || H_v <= 0) return;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(kStateDim)));
    const dim3 grid(static_cast<unsigned>(H_v), static_cast<unsigned>(kStateDim / 16));
    gdn_prefill_recurrent_naive_kernel<<<grid, 128, 0, stream>>>(
        q, k, v, g, beta, initial_state, final_state, out,
        T, H_k, H_v, eff_scale, eps);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwen4::seq
