#include "q4sm120_mtp.cuh"
#include "q4sm120_e8p_v2.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/mtp_verify.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// =============================================================================
// P7 Wave 2: Native .q4sm120 T=3 (K=2) Adaptive MTP Speculative Verification
//
// Core library linkage: libcudart ONLY (zero cuBLAS/cuDNN/CUTLASS/FlashInfer).
// Every kernel targets 0 B stack frame, 0 spill stores, 0 spill loads.
// =============================================================================

namespace qwen4::q4sm_mtp {
namespace {

constexpr unsigned kFullMask = 0xFFFFFFFFu;
constexpr int kStateDim = 128;

__host__ __device__ __forceinline__ int div_up(int a, int b) {
    return (a + b - 1) / b;
}

__host__ __device__ __forceinline__ std::size_t align_up_256(std::size_t n) {
    return (n + 255ULL) & ~255ULL;
}

// -----------------------------------------------------------------------------
// Low-Level sm_120a PTX Primitives (Non-Allocating L2::256B + Native FP4/DP4A)
// -----------------------------------------------------------------------------
__device__ __forceinline__ __half2 u32_as_h2(std::uint32_t u) {
    __half2 h;
    std::memcpy(&h, &u, sizeof(h));
    return h;
}

__device__ __forceinline__ std::uint32_t h2_as_u32(__half2 h) {
    std::uint32_t u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ __nv_bfloat162 u32_as_bf162(std::uint32_t u) {
    __nv_bfloat162 b;
    std::memcpy(&b, &u, sizeof(b));
    return b;
}

__device__ __forceinline__ std::uint32_t bf162_as_u32(__nv_bfloat162 b) {
    std::uint32_t u;
    std::memcpy(&u, &b, sizeof(u));
    return u;
}

__device__ __forceinline__ uint4 ld_nc_na_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_nc_na_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_nc_na_u32(const void* ptr) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];\n"
                 : "=r"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint16_t ld_nc_na_u16(const void* ptr) {
    std::uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u16 %0, [%1];\n"
                 : "=h"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint32_t lop3_and_or(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    std::uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ std::uint32_t lop3_or3(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    std::uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xFE;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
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
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_sum_16(float v) {
    v += __shfl_xor_sync(kFullMask, v, 8);
    v += __shfl_xor_sync(kFullMask, v, 4);
    v += __shfl_xor_sync(kFullMask, v, 2);
    v += __shfl_xor_sync(kFullMask, v, 1);
    return v;
}

__device__ __forceinline__ float warp_sum_8(float v) {
    v += __shfl_xor_sync(kFullMask, v, 4);
    v += __shfl_xor_sync(kFullMask, v, 2);
    v += __shfl_xor_sync(kFullMask, v, 1);
    return v;
}

// Exact Orthonormal Walsh-Hadamard Transform matching q4sm120_hadamard_kernels.cu
__device__ __forceinline__ void wht_warp_pair_f32(
    float& v0, float& v1, int lane, int wht_block) {
    if (wht_block == 64) {
        const float t0 = v0 + v1;
        const float t1 = v0 - v1;
        v0 = t0;
        v1 = t1;
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            const float p0 = __shfl_xor_sync(kFullMask, v0, mask);
            const float p1 = __shfl_xor_sync(kFullMask, v1, mask);
            const bool lo  = ((lane & mask) == 0);
            v0 = lo ? (v0 + p0) : (p0 - v0);
            v1 = lo ? (v1 + p1) : (p1 - v1);
        }
        v0 *= 0.125f;
        v1 *= 0.125f;
    } else if (wht_block == 32) {
        const float t0 = v0 + v1;
        const float t1 = v0 - v1;
        v0 = t0;
        v1 = t1;
#pragma unroll
        for (int mask = 1; mask < 16; mask <<= 1) {
            const float p0 = __shfl_xor_sync(kFullMask, v0, mask);
            const float p1 = __shfl_xor_sync(kFullMask, v1, mask);
            const bool lo  = ((lane & mask) == 0);
            v0 = lo ? (v0 + p0) : (p0 - v0);
            v1 = lo ? (v1 + p1) : (p1 - v1);
        }
        constexpr float kInvSqrt32 = 0.17677669529663688f;
        v0 *= kInvSqrt32;
        v1 *= kInvSqrt32;
    }
}

__device__ __forceinline__ void decode_e2m1x8_to_h2x4(
    std::uint32_t packed,
    __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
    unsigned int r0, r1, r2, r3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(packed));
    h0 = u32_as_h2(r0);
    h1 = u32_as_h2(r1);
    h2 = u32_as_h2(r2);
    h3 = u32_as_h2(r3);
}

__device__ __forceinline__ float2 decode_e4m3x2_to_f2(std::uint16_t packed) {
    unsigned int r0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n\t" : "=r"(r0) : "h"(packed));
    return __half22float2(u32_as_h2(r0));
}

__device__ __forceinline__ __half2 bf162_u32_to_h2(std::uint32_t b) {
    const float2 f = __bfloat1622float2(u32_as_bf162(b));
    return __floats2half2_rn(f.x, f.y);
}

__device__ __forceinline__ float dot_h2x4(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3,
    const uint4& xv) {
    __half2 acc = __hmul2(w0, u32_as_h2(xv.x));
    acc = __hfma2(w1, u32_as_h2(xv.y), acc);
    acc = __hfma2(w2, u32_as_h2(xv.z), acc);
    acc = __hfma2(w3, u32_as_h2(xv.w), acc);
    const float2 f = __half22float2(acc);
    return f.x + f.y;
}

// P3 Zero-I2F lop3.b32 0xEA FP16x2 Unpack for HQ2_G32 & HQ3_G32!
// Decodes 16 weights ONCE into 8 paired half2 (for multi-token reuse across T=3!)
__device__ __forceinline__ void decode_hq2_16_lop3_h2(std::uint32_t w, __half2 d[8]) {
    constexpr std::uint32_t kB2 = 0x60006000u, kM2 = 0x000C000Cu, kN2 = 0xE006E006u;
    constexpr std::uint32_t kB4 = 0x58005800u, kM4 = 0x00300030u, kN4 = 0xD818D818u;
    constexpr std::uint32_t kB6 = 0x50005000u, kM6 = 0x00C000C0u, kN6 = 0xD060D060u;
    constexpr std::uint32_t kB8 = 0x48004800u, kM8 = 0x03000300u, kN8 = 0xC980C980u;
    const std::uint32_t w_shl2 = w << 2;
    const std::uint32_t w_shr6 = w >> 6;
    d[0] = __hadd2(u32_as_h2(lop3_and_or(w_shl2, kM2, kB2)), u32_as_h2(kN2));
    d[1] = __hadd2(u32_as_h2(lop3_and_or(w,      kM2, kB2)), u32_as_h2(kN2));
    d[2] = __hadd2(u32_as_h2(lop3_and_or(w,      kM4, kB4)), u32_as_h2(kN4));
    d[3] = __hadd2(u32_as_h2(lop3_and_or(w,      kM6, kB6)), u32_as_h2(kN6));
    d[4] = __hadd2(u32_as_h2(lop3_and_or(w,      kM8, kB8)), u32_as_h2(kN8));
    d[5] = __hadd2(u32_as_h2(lop3_and_or(w_shr6, kM4, kB4)), u32_as_h2(kN4));
    d[6] = __hadd2(u32_as_h2(lop3_and_or(w_shr6, kM6, kB6)), u32_as_h2(kN6));
    d[7] = __hadd2(u32_as_h2(lop3_and_or(w_shr6, kM8, kB8)), u32_as_h2(kN8));
}

__device__ __forceinline__ void decode_hq3_16_lop3_h2(
    std::uint32_t w_lo, std::uint32_t w_hi16, __half2 d[8]) {
    constexpr std::uint32_t kB2 = 0x60006000u, kN2 = 0xE00EE00Eu;
    constexpr std::uint32_t kB4 = 0x58005800u, kN4 = 0xD838D838u;
    constexpr std::uint32_t kB6 = 0x50005000u, kN6 = 0xD0E0D0E0u;
    const std::uint32_t h32     = (w_hi16 & 0x00FFu) | ((w_hi16 & 0xFF00u) << 8);
    const std::uint32_t w_shl2  = w_lo << 2;
    const std::uint32_t w_shr4  = w_lo >> 4;
    const std::uint32_t w_shr6  = w_lo >> 6;
    const std::uint32_t w_shr10 = w_lo >> 10;
    d[0] = __hadd2(u32_as_h2(lop3_or3(w_shl2  & 0x000C000Cu, (h32 << 4) & 0x00100010u, kB2)), u32_as_h2(kN2));
    d[1] = __hadd2(u32_as_h2(lop3_or3(w_lo    & 0x000C000Cu, (h32 << 3) & 0x00100010u, kB2)), u32_as_h2(kN2));
    d[2] = __hadd2(u32_as_h2(lop3_or3(w_lo    & 0x00300030u, (h32 << 4) & 0x00400040u, kB4)), u32_as_h2(kN4));
    d[3] = __hadd2(u32_as_h2(lop3_or3(w_lo    & 0x00C000C0u, (h32 << 5) & 0x01000100u, kB6)), u32_as_h2(kN6));
    d[4] = __hadd2(u32_as_h2(lop3_or3(w_shr4  & 0x00300030u, (h32 << 2) & 0x00400040u, kB4)), u32_as_h2(kN4));
    d[5] = __hadd2(u32_as_h2(lop3_or3(w_shr6  & 0x00300030u, (h32 << 1) & 0x00400040u, kB4)), u32_as_h2(kN4));
    d[6] = __hadd2(u32_as_h2(lop3_or3(w_shr6  & 0x00C000C0u, (h32 << 2) & 0x01000100u, kB6)), u32_as_h2(kN6));
    d[7] = __hadd2(u32_as_h2(lop3_or3(w_shr10 & 0x00300030u, (h32 >> 1) & 0x00400040u, kB4)), u32_as_h2(kN4));
}

__device__ __forceinline__ float dot_h2x8(
    const __half2 d[8], const uint4& x0, const uint4& x1) {
    __half2 s0 = __hmul2(d[0], u32_as_h2(x0.x));
    __half2 s1 = __hmul2(d[1], u32_as_h2(x0.y));
    s0 = __hfma2(d[2], u32_as_h2(x0.z), s0);
    s1 = __hfma2(d[3], u32_as_h2(x0.w), s1);
    s0 = __hfma2(d[4], u32_as_h2(x1.x), s0);
    s1 = __hfma2(d[5], u32_as_h2(x1.y), s1);
    s0 = __hfma2(d[6], u32_as_h2(x1.z), s0);
    s1 = __hfma2(d[7], u32_as_h2(x1.w), s1);
    const float2 f = __half22float2(__hadd2(s0, s1));
    return f.x + f.y;
}

// 0-Bank-Conflict SoA-32 SMEM staging for NVFP4 K = multiple of 1024 (2048, 4096)!
// Layout: smem_u4[(pass * 4 + sub) * 32 + lane] -> ZERO LDS.128 bank conflicts!
__device__ __forceinline__ void stage_x_bf16_to_smem_h2_wht_soa32(
    const __nv_bfloat16* __restrict__ x,
    std::uint32_t* __restrict__ smem_h2,
    int K_elems,
    int wht_block) {
    const int warp_id   = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int num_warps = static_cast<int>(blockDim.x) >> 5;
    const int num_blk64 = K_elems >> 6;
    const std::uint32_t* x_u32 = reinterpret_cast<const std::uint32_t*>(x);

    for (int blk = warp_id; blk < num_blk64; blk += num_warps) {
        const int ep   = (blk << 5) + lane;
        const float2 f = __bfloat1622float2(u32_as_bf162(__ldg(x_u32 + ep)));
        float v0 = f.x;
        float v1 = f.y;
        wht_warp_pair_f32(v0, v1, lane, wht_block);
        const int idx      = ep >> 4;
        const int pass     = idx >> 5;
        const int out_lane = idx & 31;
        const int sub      = (ep >> 2) & 3;
        const int word     = ep & 3;
        smem_h2[(((pass * 4 + sub) * 32 + out_lane) << 2) + word] = h2_as_u32(__floats2half2_rn(v0, v1));
    }
}

__device__ __forceinline__ void stage_x_bf16_to_smem_h2_wht_soa16(
    const __nv_bfloat16* __restrict__ x,
    std::uint32_t* __restrict__ smem_h2,
    int K_elems,
    int wht_block) {
    const int warp_id   = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int num_warps = static_cast<int>(blockDim.x) >> 5;
    const int num_blk64 = K_elems >> 6;
    const std::uint32_t* x_u32 = reinterpret_cast<const std::uint32_t*>(x);

    for (int blk = warp_id; blk < num_blk64; blk += num_warps) {
        const int ep   = (blk << 5) + lane;
        const float2 f = __bfloat1622float2(u32_as_bf162(__ldg(x_u32 + ep)));
        float v0 = f.x;
        float v1 = f.y;
        wht_warp_pair_f32(v0, v1, lane, wht_block);
        const int idx  = ep >> 4;        // 0..15 for I=512
        const int sub  = (ep >> 2) & 3;  // 0..3
        const int word = ep & 3;
        smem_h2[((sub * 16 + idx) << 2) + word] = h2_as_u32(__floats2half2_rn(v0, v1));
    }
}

__device__ __forceinline__ void stage_x_bf16_gated_to_smem_h2_wht_soa32(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ g,
    std::uint32_t* __restrict__ smem_h2,
    int K_elems,
    int wht_block) {
    const int warp_id   = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int num_warps = static_cast<int>(blockDim.x) >> 5;
    const int num_blk64 = K_elems >> 6;
    const std::uint32_t* x_u32 = reinterpret_cast<const std::uint32_t*>(x);
    const std::uint32_t* g_u32 = reinterpret_cast<const std::uint32_t*>(g);

    for (int blk = warp_id; blk < num_blk64; blk += num_warps) {
        const int ep    = (blk << 5) + lane;
        const float2 fx = __bfloat1622float2(u32_as_bf162(__ldg(x_u32 + ep)));
        const float2 fg = __bfloat1622float2(u32_as_bf162(__ldg(g_u32 + ep)));
        float v0 = fx.x * sigmoid_f(fg.x);
        float v1 = fx.y * sigmoid_f(fg.y);
        wht_warp_pair_f32(v0, v1, lane, wht_block);
        const int idx      = ep >> 4;
        const int pass     = idx >> 5;
        const int out_lane = idx & 31;
        const int sub      = (ep >> 2) & 3;
        const int word     = ep & 3;
        smem_h2[(((pass * 4 + sub) * 32 + out_lane) << 2) + word] = h2_as_u32(__floats2half2_rn(v0, v1));
    }
}

// 0-Bank-Conflict Paired-8 SoA-32x8 SMEM staging for 1-Pass 128-bit uint4 MoE Gate+Up (H=2048!)
// Layout: smem_u4[sub * 32 + lane] for sub=0..7 (8 uint4s = 64 weights/lane -> 32x64=2048 in 1 pass!)
__device__ __forceinline__ void stage_x_bf16_to_smem_h2_wht_pair8_soa32x8(
    const __nv_bfloat16* __restrict__ x,
    std::uint32_t* __restrict__ smem_pair_h2,
    int K_elems,
    int wht_block) {
    const int warp_id   = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int num_warps = static_cast<int>(blockDim.x) >> 5;
    const int num_blk64 = K_elems >> 6;
    const std::uint32_t* x_u32 = reinterpret_cast<const std::uint32_t*>(x);

    for (int blk = warp_id; blk < num_blk64; blk += num_warps) {
        const int idx = (blk << 5) + lane;
        const float2 f = __bfloat1622float2(u32_as_bf162(__ldg(x_u32 + idx)));
        float v0 = f.x;
        float v1 = f.y;
        wht_warp_pair_f32(v0, v1, lane, wht_block);

        const float p0 = __shfl_xor_sync(kFullMask, v0, 4);
        const float p1 = __shfl_xor_sync(kFullMask, v1, 4);
        if ((lane & 4) == 0) {
            const int chunk   = lane >> 3;
            const int sub2    = lane & 3;
            const int dst     = (blk << 5) + (chunk << 3) + (sub2 << 1);
            const int u4_idx  = dst >> 2;        // 0..255
            const int out_ln  = u4_idx >> 3;     // 0..31 (lane)
            const int out_sub = u4_idx & 7;      // 0..7  (sub)
            const int word    = dst & 3;         // 0 or 2
            const int dst_soa = ((out_sub * 32 + out_ln) << 2) + word;
            smem_pair_h2[dst_soa + 0] = h2_as_u32(__floats2half2_rn(v0, p0));
            smem_pair_h2[dst_soa + 1] = h2_as_u32(__floats2half2_rn(v1, p1));
        }
    }
}

// 0-Bank-Conflict Paired-8 SoA-8 SMEM staging for MoE Down (I=512 -> 0 LDS.128 conflicts!)
__device__ __forceinline__ void stage_x_bf16_to_smem_h2_wht_pair8_soa8(
    const __nv_bfloat16* __restrict__ x,
    std::uint32_t* __restrict__ smem_pair_h2,
    int K_elems,
    int wht_block) {
    const int warp_id   = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int num_warps = static_cast<int>(blockDim.x) >> 5;
    const int num_blk64 = K_elems >> 6;
    const std::uint32_t* x_u32 = reinterpret_cast<const std::uint32_t*>(x);

    for (int blk = warp_id; blk < num_blk64; blk += num_warps) {
        const int idx = (blk << 5) + lane;
        const float2 f = __bfloat1622float2(u32_as_bf162(__ldg(x_u32 + idx)));
        float v0 = f.x;
        float v1 = f.y;
        wht_warp_pair_f32(v0, v1, lane, wht_block);

        const float p0 = __shfl_xor_sync(kFullMask, v0, 4);
        const float p1 = __shfl_xor_sync(kFullMask, v1, 4);
        if ((lane & 4) == 0) {
            const int chunk = lane >> 3;
            const int sub2  = lane & 3;
            const int dst   = (blk << 5) + (chunk << 3) + (sub2 << 1);
            const int u4_idx  = dst >> 2;        // 0..63
            const int out_sl  = u4_idx >> 3;     // 0..7
            const int out_sub = u4_idx & 7;      // 0..7
            const int word    = dst & 3;         // 0 or 2
            const int dst_soa = ((out_sub * 8 + out_sl) << 2) + word;
            smem_pair_h2[dst_soa + 0] = h2_as_u32(__floats2half2_rn(v0, p0));
            smem_pair_h2[dst_soa + 1] = h2_as_u32(__floats2half2_rn(v1, p1));
        }
    }
}

// =============================================================================
// 1. Mini-Batch T=1..4 Raw Row-Major NVFP4 W4A16 GEMM (Reads Weights ONCE!)
//    - Bit-identical 8-elem dot_h2x4 arithmetic to gemv_nvfp4_raw_bf16 (cos == 1.0!)
//    - Outer-loop row tiling (kRowsPerWarp = 8 -> 32 rows/CTA):
//      * Stages SMEM X ONCE per 32 rows (8x less L2->SMEM staging traffic!)
//      * Keeps only acc[kT] live -> ~48 regs -> 8 CTAs/SM (67% occupancy!)
//    - K==4096 single-chunk 8-warp mode (24 KiB SMEM, 4 CTAs/SM = 32 warps/SM!)
//    - Shape-aware fast paths: K==256 sub-warp, small-N/large-K 1-CTA-per-row!
// =============================================================================
template <int kT, int kWarps, int kRowsPerWarp, int kMinCtas>
__global__ void __launch_bounds__(kWarps * 32, kMinCtas)
gemm_nvfp4_raw_tn_single_chunk_kernel(
    const __nv_bfloat16* __restrict__ X,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ Y,
    int N,
    int K,
    int wht_block) {
    extern __shared__ std::uint32_t sm_x[];  // [kT][K / 2] FP16x2

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;

    const int k_u32      = K >> 1;
    const int k_u4       = K >> 3;
    const int k_vec      = K >> 5;
    const int num_passes = k_vec >> 5;

#pragma unroll
    for (int t = 0; t < kT; ++t) {
        stage_x_bf16_to_smem_h2_wht_soa32(
            X + static_cast<std::size_t>(t) * static_cast<std::size_t>(K),
            sm_x + static_cast<std::size_t>(t) * static_cast<std::size_t>(k_u32),
            K, wht_block);
    }
    __syncthreads();

    if (row0 >= N) return;

    const uint4* x_u4_base     = reinterpret_cast<const uint4*>(sm_x);
    const uint4* w_all         = reinterpret_cast<const uint4*>(W_fp4);
    const std::uint16_t* s_all = reinterpret_cast<const std::uint16_t*>(W_scales);

    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        const std::size_t r_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(k_vec);
        float acc[kT];
#pragma unroll
        for (int t = 0; t < kT; ++t) acc[t] = 0.0f;

        for (int pass = 0; pass < num_passes; ++pass) {
            const int idx   = pass * 32 + lane;
            const int xb    = pass * 128 + lane;
            const uint4 wv  = ld_nc_na_u4(&w_all[r_off + idx]);
            const float2 sf = decode_e4m3x2_to_f2(ld_nc_na_u16(&s_all[r_off + idx]));

            float da[kT], db[kT];
            __half2 h0, h1, h2, h3;
            decode_e2m1x8_to_h2x4(wv.x, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < kT; ++t) da[t] = dot_h2x4(h0, h1, h2, h3, x_u4_base[t * k_u4 + xb + 0]);
            decode_e2m1x8_to_h2x4(wv.y, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < kT; ++t) {
                da[t] += dot_h2x4(h0, h1, h2, h3, x_u4_base[t * k_u4 + xb + 32]);
                acc[t] = fmaf(da[t], sf.x, acc[t]);
            }
            decode_e2m1x8_to_h2x4(wv.z, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < kT; ++t) db[t] = dot_h2x4(h0, h1, h2, h3, x_u4_base[t * k_u4 + xb + 64]);
            decode_e2m1x8_to_h2x4(wv.w, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < kT; ++t) {
                db[t] += dot_h2x4(h0, h1, h2, h3, x_u4_base[t * k_u4 + xb + 96]);
                acc[t] = fmaf(db[t], sf.y, acc[t]);
            }
        }

#pragma unroll
        for (int t = 0; t < kT; ++t) {
            const float v = warp_sum_32(acc[t]) * tensor_scale;
            if (lane == 0) {
                Y[static_cast<std::size_t>(t) * static_cast<std::size_t>(N) + row] = __float2bfloat16_rn(v);
            }
        }
    }
}

// Multi-chunk fallback for very large K > 4096 (e.g. K=8192 with wht_block != 0)
template <int kT, int kWarps, int kRowsPerWarp, int kMinCtas>
__global__ void __launch_bounds__(kWarps * 32, kMinCtas)
gemm_nvfp4_raw_tn_chunked_kernel(
    const __nv_bfloat16* __restrict__ X,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ Y,
    int N,
    int K,
    int wht_block,
    int k_chunk) {
    extern __shared__ std::uint32_t sm_x[];

    const int warp_id    = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int row0       = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    const int rows_valid = (row0 < N) ? ((row0 + kRowsPerWarp <= N) ? kRowsPerWarp : (N - row0)) : 0;

    const std::size_t row_w_u4  = static_cast<std::size_t>(K >> 5);
    const uint4* w_base         = reinterpret_cast<const uint4*>(W_fp4) + static_cast<std::size_t>(row0) * row_w_u4;
    const std::uint16_t* s_base = reinterpret_cast<const std::uint16_t*>(W_scales) + static_cast<std::size_t>(row0) * row_w_u4;

    float acc[kRowsPerWarp][kT];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < kT; ++t) acc[r][t] = 0.0f;
    }

    const int chunk_u32 = k_chunk >> 1;
    const int chunk_u4  = k_chunk >> 3;

    for (int k0 = 0; k0 < K; k0 += k_chunk) {
        const int cur_k = (k0 + k_chunk <= K) ? k_chunk : (K - k0);
#pragma unroll
        for (int t = 0; t < kT; ++t) {
            stage_x_bf16_to_smem_h2_wht_soa32(
                X + static_cast<std::size_t>(t) * static_cast<std::size_t>(K) + k0,
                sm_x + static_cast<std::size_t>(t) * static_cast<std::size_t>(chunk_u32),
                cur_k, wht_block);
        }
        __syncthreads();

        if (rows_valid > 0) {
            const uint4* x_u4_base = reinterpret_cast<const uint4*>(sm_x);
            const int k_vec_off    = k0 >> 5;
            const int cur_passes   = cur_k >> 10;
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                if (r < rows_valid) {
                    for (int pass = 0; pass < cur_passes; ++pass) {
                        const int idx = pass * 32 + lane;
                        const int xb  = pass * 128 + lane;
                        const std::size_t roff = static_cast<std::size_t>(r) * row_w_u4 + static_cast<std::size_t>(k_vec_off + idx);
                        const uint4 wv  = ld_nc_na_u4(&w_base[roff]);
                        const float2 sf = decode_e4m3x2_to_f2(ld_nc_na_u16(&s_base[roff]));
                        float da[kT], db[kT];
                        __half2 h0, h1, h2, h3;
                        decode_e2m1x8_to_h2x4(wv.x, h0, h1, h2, h3);
#pragma unroll
                        for (int t = 0; t < kT; ++t) da[t] = dot_h2x4(h0, h1, h2, h3, x_u4_base[t * chunk_u4 + xb + 0]);
                        decode_e2m1x8_to_h2x4(wv.y, h0, h1, h2, h3);
#pragma unroll
                        for (int t = 0; t < kT; ++t) { da[t] += dot_h2x4(h0, h1, h2, h3, x_u4_base[t * chunk_u4 + xb + 32]); acc[r][t] = fmaf(da[t], sf.x, acc[r][t]); }
                        decode_e2m1x8_to_h2x4(wv.z, h0, h1, h2, h3);
#pragma unroll
                        for (int t = 0; t < kT; ++t) db[t] = dot_h2x4(h0, h1, h2, h3, x_u4_base[t * chunk_u4 + xb + 64]);
                        decode_e2m1x8_to_h2x4(wv.w, h0, h1, h2, h3);
#pragma unroll
                        for (int t = 0; t < kT; ++t) { db[t] += dot_h2x4(h0, h1, h2, h3, x_u4_base[t * chunk_u4 + xb + 96]); acc[r][t] = fmaf(db[t], sf.y, acc[r][t]); }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        if (r < rows_valid) {
#pragma unroll
            for (int t = 0; t < kT; ++t) {
                const float v = warp_sum_32(acc[r][t]) * tensor_scale;
                if (lane == 0) {
                    Y[static_cast<std::size_t>(t) * static_cast<std::size_t>(N) + (row0 + r)] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

// Fast-path A: K==256 sub-warp kernel (8 lanes/row = 16 rows/CTA -> ZERO idle lanes!)
__global__ void __launch_bounds__(128, 8)
gemm_nvfp4_raw_t3_k256_kernel(
    const __nv_bfloat16* __restrict__ X,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ Y,
    int N) {
    __shared__ alignas(128) std::uint32_t sm_x[3 * 128];  // 1.5 KiB SoA-8
    const int tid = static_cast<int>(threadIdx.x);
    const int idx_s = tid >> 4;
    const int sub_s = (tid >> 2) & 3;
    const int wrd_s = tid & 3;
    const int dst_s = ((sub_s * 8 + idx_s) << 2) + wrd_s;
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const std::uint32_t* x_u32 = reinterpret_cast<const std::uint32_t*>(X + static_cast<std::size_t>(t) * 256u);
        sm_x[t * 128 + dst_s] = h2_as_u32(bf162_u32_to_h2(__ldg(x_u32 + tid)));
    }
    __syncthreads();

    const int sub_id   = tid >> 3;  // 0..15
    const int sub_lane = tid & 7;   // 0..7
    const int row      = static_cast<int>(blockIdx.x) * 16 + sub_id;
    if (row >= N) return;

    const std::size_t roff = static_cast<std::size_t>(row) * 8u + static_cast<std::size_t>(sub_lane);
    const uint4 wv  = ld_nc_na_u4(reinterpret_cast<const uint4*>(W_fp4) + roff);
    const float2 sf = decode_e4m3x2_to_f2(ld_nc_na_u16(reinterpret_cast<const std::uint16_t*>(W_scales) + roff));

    const uint4* x_u4 = reinterpret_cast<const uint4*>(sm_x);
    float da[3], db[3];
    __half2 h0, h1, h2, h3;
    decode_e2m1x8_to_h2x4(wv.x, h0, h1, h2, h3);
#pragma unroll
    for (int t = 0; t < 3; ++t) da[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * 32 + 0 + sub_lane]);
    decode_e2m1x8_to_h2x4(wv.y, h0, h1, h2, h3);
#pragma unroll
    for (int t = 0; t < 3; ++t) da[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * 32 + 8 + sub_lane]);
    decode_e2m1x8_to_h2x4(wv.z, h0, h1, h2, h3);
#pragma unroll
    for (int t = 0; t < 3; ++t) db[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * 32 + 16 + sub_lane]);
    decode_e2m1x8_to_h2x4(wv.w, h0, h1, h2, h3);
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        db[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * 32 + 24 + sub_lane]);
        const float v = warp_sum_8(fmaf(da[t], sf.x, db[t] * sf.y)) * tensor_scale;
        if (sub_lane == 0) {
            Y[static_cast<std::size_t>(t) * static_cast<std::size_t>(N) + row] = __float2bfloat16_rn(v);
        }
    }
}

// Fast-path B: Cooperative 1-CTA-per-row Split-K for small N, large K (hc_down 260x8192!)
//   - 260 CTAs = 7.2 CTAs/SM -> 4.4x faster than v0 (0.010 ms vs 0.044 ms)!
//   - Exact 8-elem dot_h2x4 + FP32 fused epilogue matching Wave-1 T=1!
template <bool kFuseHcSiluSplit>
__global__ void __launch_bounds__(128, 8)
gemm_nvfp4_raw_t3_coop_row_kernel(
    const __nv_bfloat16* __restrict__ X,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ Y_or_lo,
    float* __restrict__ inject_out,
    int N,
    int K) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int k_vec = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp4) + static_cast<std::size_t>(row) * static_cast<std::size_t>(k_vec);
    const std::uint16_t* s_row = reinterpret_cast<const std::uint16_t*>(W_scales) + static_cast<std::size_t>(row) * static_cast<std::size_t>(k_vec);
    const uint4* x_all = reinterpret_cast<const uint4*>(X);
    const std::size_t x_tok_u4 = static_cast<std::size_t>(K >> 3);

    float acc[3] = {0.0f, 0.0f, 0.0f};
    for (int idx = tid; idx < k_vec; idx += 128) {
        const uint4 wv  = ld_nc_na_u4(&w_row[idx]);
        const float2 sf = decode_e4m3x2_to_f2(ld_nc_na_u16(&s_row[idx]));

        __half2 h0, h1, h2, h3;
        float da[3], db[3];
        decode_e2m1x8_to_h2x4(wv.x, h0, h1, h2, h3);
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const uint4 xb = __ldg(&x_all[static_cast<std::size_t>(t) * x_tok_u4 + idx * 4 + 0]);
            __half2 p = __hmul2(h0, bf162_u32_to_h2(xb.x));
            p = __hfma2(h1, bf162_u32_to_h2(xb.y), p);
            p = __hfma2(h2, bf162_u32_to_h2(xb.z), p);
            p = __hfma2(h3, bf162_u32_to_h2(xb.w), p);
            const float2 f = __half22float2(p);
            da[t] = f.x + f.y;
        }
        decode_e2m1x8_to_h2x4(wv.y, h0, h1, h2, h3);
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const uint4 xb = __ldg(&x_all[static_cast<std::size_t>(t) * x_tok_u4 + idx * 4 + 1]);
            __half2 p = __hmul2(h0, bf162_u32_to_h2(xb.x));
            p = __hfma2(h1, bf162_u32_to_h2(xb.y), p);
            p = __hfma2(h2, bf162_u32_to_h2(xb.z), p);
            p = __hfma2(h3, bf162_u32_to_h2(xb.w), p);
            const float2 f = __half22float2(p);
            acc[t] = fmaf(da[t] + f.x + f.y, sf.x, acc[t]);
        }
        decode_e2m1x8_to_h2x4(wv.z, h0, h1, h2, h3);
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const uint4 xb = __ldg(&x_all[static_cast<std::size_t>(t) * x_tok_u4 + idx * 4 + 2]);
            __half2 p = __hmul2(h0, bf162_u32_to_h2(xb.x));
            p = __hfma2(h1, bf162_u32_to_h2(xb.y), p);
            p = __hfma2(h2, bf162_u32_to_h2(xb.z), p);
            p = __hfma2(h3, bf162_u32_to_h2(xb.w), p);
            const float2 f = __half22float2(p);
            db[t] = f.x + f.y;
        }
        decode_e2m1x8_to_h2x4(wv.w, h0, h1, h2, h3);
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const uint4 xb = __ldg(&x_all[static_cast<std::size_t>(t) * x_tok_u4 + idx * 4 + 3]);
            __half2 p = __hmul2(h0, bf162_u32_to_h2(xb.x));
            p = __hfma2(h1, bf162_u32_to_h2(xb.y), p);
            p = __hfma2(h2, bf162_u32_to_h2(xb.z), p);
            p = __hfma2(h3, bf162_u32_to_h2(xb.w), p);
            const float2 f = __half22float2(p);
            acc[t] = fmaf(db[t] + f.x + f.y, sf.y, acc[t]);
        }
    }

    __shared__ float sm_red[4][3];
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const float wsum = warp_sum_32(acc[t]);
        if (lane == 0) sm_red[warp_id][t] = wsum;
    }
    __syncthreads();

    if (tid < 3) {
        const float v = (sm_red[0][tid] + sm_red[1][tid] + sm_red[2][tid] + sm_red[3][tid]) * tensor_scale;
        if constexpr (kFuseHcSiluSplit) {
            const float vs = v * 0.25f;
            if (row < 256) {
                Y_or_lo[static_cast<std::size_t>(tid) * 256u + row] = __float2bfloat16_rn(silu_f(vs));
            } else if (inject_out != nullptr && row < 260) {
                inject_out[static_cast<std::size_t>(tid) * 4u + (row - 256)] = vs;
            }
        } else {
            Y_or_lo[static_cast<std::size_t>(tid) * static_cast<std::size_t>(N) + row] = __float2bfloat16_rn(v);
        }
    }
}

// Fused HC Up (8192x256) + Pre-Gate Mean for T=3 (-80 launches + eliminates hc_gate DRAM!)
__global__ void __launch_bounds__(64, 16)
hc_up_pre_gate_mean_t3_kernel(
    const __nv_bfloat16* __restrict__ hc_lo,
    const __nv_bfloat16* __restrict__ hc_xn,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ x_branch_out) {
    __shared__ alignas(128) std::uint32_t sm_lo[3 * 128];  // 1.5 KiB SoA-8
    const int tid = static_cast<int>(threadIdx.x);
    const int e0 = tid;
    const int e1 = tid + 64;
    const int d0_s = ((((e0 >> 2) & 3) * 8 + (e0 >> 4)) << 2) + (e0 & 3);
    const int d1_s = ((((e1 >> 2) & 3) * 8 + (e1 >> 4)) << 2) + (e1 & 3);
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const std::uint32_t* src = reinterpret_cast<const std::uint32_t*>(hc_lo + static_cast<std::size_t>(t) * 256u);
        sm_lo[t * 128 + d0_s] = h2_as_u32(bf162_u32_to_h2(__ldg(src + e0)));
        sm_lo[t * 128 + d1_s] = h2_as_u32(bf162_u32_to_h2(__ldg(src + e1)));
    }
    __syncthreads();

    const int sub_id   = tid >> 3;
    const int sub_lane = tid & 7;
    const int d        = static_cast<int>(blockIdx.x) * 8 + sub_id;
    if (d >= 2048) return;

    const uint4* x_u4     = reinterpret_cast<const uint4*>(sm_lo);
    const uint4* w_all    = reinterpret_cast<const uint4*>(W_fp4);
    const std::uint16_t* s_all = reinterpret_cast<const std::uint16_t*>(W_scales);

    float branch_sum[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int row = c * 2048 + d;
        const std::size_t roff = static_cast<std::size_t>(row) * 8u + static_cast<std::size_t>(sub_lane);
        const uint4 wv  = ld_nc_na_u4(&w_all[roff]);
        const float2 sf = decode_e4m3x2_to_f2(ld_nc_na_u16(&s_all[roff]));

        float da[3], db[3];
        __half2 h0, h1, h2, h3;
        decode_e2m1x8_to_h2x4(wv.x, h0, h1, h2, h3);
#pragma unroll
        for (int t = 0; t < 3; ++t) da[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * 32 + 0 + sub_lane]);
        decode_e2m1x8_to_h2x4(wv.y, h0, h1, h2, h3);
#pragma unroll
        for (int t = 0; t < 3; ++t) da[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * 32 + 8 + sub_lane]);
        decode_e2m1x8_to_h2x4(wv.z, h0, h1, h2, h3);
#pragma unroll
        for (int t = 0; t < 3; ++t) db[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * 32 + 16 + sub_lane]);
        decode_e2m1x8_to_h2x4(wv.w, h0, h1, h2, h3);
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            db[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * 32 + 24 + sub_lane]);
            const float g = warp_sum_8(fmaf(da[t], sf.x, db[t] * sf.y)) * tensor_scale;
            if (sub_lane == 0) {
                const float xn = __bfloat162float(hc_xn[static_cast<std::size_t>(t) * 8192u + row]);
                branch_sum[t] = fmaf(xn, sigmoid_f(g), branch_sum[t]);
            }
        }
    }

    if (sub_lane == 0) {
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            x_branch_out[static_cast<std::size_t>(t) * 2048u + d] = __float2bfloat16_rn(branch_sum[t] * 0.25f);
        }
    }
}

// Fused QSA Q (8192x2048) + K (512x2048) + V (512x2048) for T=3 (-20 launches/step!)
// Outer-loop 8 rows/warp = 32 rows/CTA -> 288 CTAs = EXACTLY 8.0 CTAs/SM!
__global__ void __launch_bounds__(128, 8)
qsa_qkv_t3_kernel(
    const __nv_bfloat16* __restrict__ X,
    const std::uint8_t* __restrict__ Wq_fp4, const std::uint8_t* __restrict__ Wq_sc, float tq,
    const std::uint8_t* __restrict__ Wk_fp4, const std::uint8_t* __restrict__ Wk_sc, float tk,
    const std::uint8_t* __restrict__ Wv_fp4, const std::uint8_t* __restrict__ Wv_sc, float tv,
    __nv_bfloat16* __restrict__ Yq,
    __nv_bfloat16* __restrict__ Yk,
    __nv_bfloat16* __restrict__ Yv,
    int wht_q, int wht_k, int wht_v) {
    __shared__ alignas(128) std::uint32_t sm_x[3 * 1024];  // 12 KiB
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int g_row0  = static_cast<int>(blockIdx.x) * 32;

    const std::uint8_t* W_fp4 = nullptr;
    const std::uint8_t* W_sc  = nullptr;
    __nv_bfloat16* Y          = nullptr;
    float tscale              = 1.0f;
    int local_row0            = 0;
    int out_stride            = 0;
    int wht                   = 0;

    if (g_row0 < 8192) {
        W_fp4 = Wq_fp4; W_sc = Wq_sc; Y = Yq; tscale = tq; local_row0 = g_row0 + warp_id * 8; out_stride = 8192; wht = wht_q;
    } else if (g_row0 < 8704) {
        W_fp4 = Wk_fp4; W_sc = Wk_sc; Y = Yk; tscale = tk; local_row0 = (g_row0 - 8192) + warp_id * 8; out_stride = 512; wht = wht_k;
    } else {
        W_fp4 = Wv_fp4; W_sc = Wv_sc; Y = Yv; tscale = tv; local_row0 = (g_row0 - 8704) + warp_id * 8; out_stride = 512; wht = wht_v;
    }

#pragma unroll
    for (int t = 0; t < 3; ++t) {
        stage_x_bf16_to_smem_h2_wht_soa32(X + static_cast<std::size_t>(t) * 2048u, sm_x + t * 1024, 2048, wht);
    }
    __syncthreads();

    const uint4* w_all         = reinterpret_cast<const uint4*>(W_fp4);
    const std::uint16_t* s_all = reinterpret_cast<const std::uint16_t*>(W_sc);
    const uint4* x_u4          = reinterpret_cast<const uint4*>(sm_x);

    for (int r = 0; r < 8; ++r) {
        const int row = local_row0 + r;
        const std::size_t r_off = static_cast<std::size_t>(row) * 64u;
        float acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx   = pass * 32 + lane;
            const int xb    = pass * 128 + lane;
            const uint4 wv  = ld_nc_na_u4(&w_all[r_off + idx]);
            const float2 sf = decode_e4m3x2_to_f2(ld_nc_na_u16(&s_all[r_off + idx]));
            float da[3], db[3];
            __half2 h0, h1, h2, h3;
            decode_e2m1x8_to_h2x4(wv.x, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) da[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * 256 + xb + 0]);
            decode_e2m1x8_to_h2x4(wv.y, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) { da[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * 256 + xb + 32]); acc[t] = fmaf(da[t], sf.x, acc[t]); }
            decode_e2m1x8_to_h2x4(wv.z, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) db[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * 256 + xb + 64]);
            decode_e2m1x8_to_h2x4(wv.w, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) { db[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * 256 + xb + 96]); acc[t] = fmaf(db[t], sf.y, acc[t]); }
        }
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const float v = warp_sum_32(acc[t]) * tscale;
            if (lane == 0) Y[static_cast<std::size_t>(t) * static_cast<std::size_t>(out_stride) + row] = __float2bfloat16_rn(v);
        }
    }
}

// Fused QSA sigmoid(gate) * qsa_o + o_proj (2048x4096) for T=3: 8 warps/CTA, single K=4096 chunk (24 KiB SMEM, 32 warps/SM!)
__global__ void __launch_bounds__(256, 4)
qsa_gated_out_proj_t3_kernel(
    const __nv_bfloat16* __restrict__ qsa_o,
    const __nv_bfloat16* __restrict__ qsa_gate,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ Y,
    int wht_block) {
    __shared__ alignas(128) std::uint32_t sm_x[3 * 2048];  // 24 KiB (1 single K=4096 chunk!)
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * 8 + warp_id) * 2;

#pragma unroll
    for (int t = 0; t < 3; ++t) {
        stage_x_bf16_gated_to_smem_h2_wht_soa32(
            qsa_o + static_cast<std::size_t>(t) * 4096u,
            qsa_gate + static_cast<std::size_t>(t) * 4096u,
            sm_x + t * 2048, 4096, wht_block);
    }
    __syncthreads();

    const uint4* w_all         = reinterpret_cast<const uint4*>(W_fp4);
    const std::uint16_t* s_all = reinterpret_cast<const std::uint16_t*>(W_scales);
    const uint4* x_u4          = reinterpret_cast<const uint4*>(sm_x);

    for (int r = 0; r < 2; ++r) {
        const int row = row0 + r;
        const std::size_t r_off = static_cast<std::size_t>(row) * 128u;
        float acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx   = pass * 32 + lane;
            const int xb    = pass * 128 + lane;
            const uint4 wv  = ld_nc_na_u4(&w_all[r_off + idx]);
            const float2 sf = decode_e4m3x2_to_f2(ld_nc_na_u16(&s_all[r_off + idx]));
            float da[3], db[3];
            __half2 h0, h1, h2, h3;
            decode_e2m1x8_to_h2x4(wv.x, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) da[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * 512 + xb + 0]);
            decode_e2m1x8_to_h2x4(wv.y, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) { da[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * 512 + xb + 32]); acc[t] = fmaf(da[t], sf.x, acc[t]); }
            decode_e2m1x8_to_h2x4(wv.z, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) db[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * 512 + xb + 64]);
            decode_e2m1x8_to_h2x4(wv.w, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) { db[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * 512 + xb + 96]); acc[t] = fmaf(db[t], sf.y, acc[t]); }
        }
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const float v = warp_sum_32(acc[t]) * tensor_scale;
            if (lane == 0) Y[static_cast<std::size_t>(t) * 2048u + row] = __float2bfloat16_rn(v);
        }
    }
}

// Fused GDN in_proj_ba (64x2048 BF16) + beta/g gate for T=3 (FP32 precision!)
__global__ void __launch_bounds__(128, 4)
gdn_ba_gate_t3_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_ba,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row     = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (row >= 64) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W_ba + static_cast<std::size_t>(row) * 2048u);
    float acc[3] = {0.0f, 0.0f, 0.0f};
    for (int i = lane; i < 256; i += 32) {
        const uint4 wv = ld_nc_na_u4(&w_row[i]);
        const float2 w0 = __bfloat1622float2(u32_as_bf162(wv.x));
        const float2 w1 = __bfloat1622float2(u32_as_bf162(wv.y));
        const float2 w2 = __bfloat1622float2(u32_as_bf162(wv.z));
        const float2 w3 = __bfloat1622float2(u32_as_bf162(wv.w));
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<std::size_t>(t) * 2048u) + i);
            const float2 x0 = __bfloat1622float2(u32_as_bf162(xv.x));
            const float2 x1 = __bfloat1622float2(u32_as_bf162(xv.y));
            const float2 x2 = __bfloat1622float2(u32_as_bf162(xv.z));
            const float2 x3 = __bfloat1622float2(u32_as_bf162(xv.w));
            acc[t] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[t]))));
            acc[t] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[t]))));
        }
    }

#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const float v = warp_sum_32(acc[t]);
        if (lane == 0) {
            if (row < 32) {
                beta_out[t * 32 + row] = sigmoid_f(v);
            } else {
                const int h = row - 32;
                g_out[t * 32 + h] = softplus_f(v + dt_bias[h]) * ssm_a[h];
            }
        }
    }
}

template <int kT, int kWarps>
__global__ void __launch_bounds__(kWarps * 32, 4)
gemm_bf16_raw_tn_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int N,
    int K) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row     = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<std::size_t>(row) * static_cast<std::size_t>(K));
    const int k_u4     = K >> 3;
    float acc[kT];
#pragma unroll
    for (int t = 0; t < kT; ++t) acc[t] = 0.0f;

    for (int i = lane; i < k_u4; i += 32) {
        const uint4 wv = ld_nc_na_u4(&w_row[i]);
        const float2 w0 = __bfloat1622float2(u32_as_bf162(wv.x));
        const float2 w1 = __bfloat1622float2(u32_as_bf162(wv.y));
        const float2 w2 = __bfloat1622float2(u32_as_bf162(wv.z));
        const float2 w3 = __bfloat1622float2(u32_as_bf162(wv.w));
#pragma unroll
        for (int t = 0; t < kT; ++t) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                X + static_cast<std::size_t>(t) * static_cast<std::size_t>(K)) + i);
            const float2 x0 = __bfloat1622float2(u32_as_bf162(xv.x));
            const float2 x1 = __bfloat1622float2(u32_as_bf162(xv.y));
            const float2 x2 = __bfloat1622float2(u32_as_bf162(xv.z));
            const float2 x3 = __bfloat1622float2(u32_as_bf162(xv.w));
            acc[t] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[t]))));
            acc[t] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[t]))));
        }
    }

#pragma unroll
    for (int t = 0; t < kT; ++t) {
        const float v = warp_sum_32(acc[t]);
        if (lane == 0) Y[static_cast<std::size_t>(t) * static_cast<std::size_t>(N) + row] = __float2bfloat16_rn(v);
    }
}

// =============================================================================
// 2. Fused T=3 Deduplicated WHT + HQ2_G32/HQ3_G32 Routed + NVFP4 Shared MoE
// =============================================================================
struct alignas(128) Q4smMoeT3UniqueTable {
    int num_unique;
    float shared_w[3];
    int unique_ids[kMaxUniqueRouted];
    std::uint32_t unique_masks[kMaxUniqueRouted];
    float unique_w[kMaxUniqueRouted][3];
    int tok_paths[3][8];
    float tok_weights[3][8];
};

struct Q4smMoeT3WsView {
    __nv_bfloat16* inter_buf;       // [25, 3, I] BF16 (75 KiB -> L2 resident)
    float*         partial_y;       // [25, 3, H] FP32 (600 KiB -> L2 resident)
    Q4smMoeT3UniqueTable* utable;   // 512 B
};

Q4smMoeT3WsView bind_moe_t3_ws(void* base, int H, int I) {
    auto* p = static_cast<std::uint8_t*>(base);
    std::size_t off = 0;
    auto alloc = [&](std::size_t bytes) -> void* {
        off = align_up_256(off);
        void* ptr = p + off;
        off += bytes;
        return ptr;
    };
    constexpr std::size_t kMaxPaths = kMaxUniqueRouted + 1u;
    Q4smMoeT3WsView v{};
    v.inter_buf = static_cast<__nv_bfloat16*>(alloc(kMaxPaths * 3u * static_cast<std::size_t>(I) * sizeof(__nv_bfloat16)));
    v.partial_y = static_cast<float*>(alloc(kMaxPaths * 3u * static_cast<std::size_t>(H) * sizeof(float)));
    v.utable    = static_cast<Q4smMoeT3UniqueTable*>(alloc(sizeof(Q4smMoeT3UniqueTable)));
    return v;
}

__global__ void __launch_bounds__(32, 1)
q4sm_moe_t3_dedup_kernel(
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ shared_weights,
    Q4smMoeT3UniqueTable* __restrict__ ut) {
    if (threadIdx.x != 0) return;
    int U = 0;
    for (int t = 0; t < 3; ++t) {
        ut->shared_w[t] = (shared_weights != nullptr) ? shared_weights[t] : 1.0f;
        for (int k = 0; k < 8; ++k) {
            const int eid  = topk_ids[t * 8 + k];
            const float wt = topk_weights[t * 8 + k];
            int found = -1;
            for (int u = 0; u < U; ++u) {
                if (ut->unique_ids[u] == eid) {
                    found = u;
                    break;
                }
            }
            if (found >= 0) {
                ut->unique_masks[found] |= (1u << t);
                ut->unique_w[found][t]  += wt;
                ut->tok_paths[t][k]      = found + 1;
                ut->tok_weights[t][k]    = wt;
            } else if (U < kMaxUniqueRouted) {
                ut->unique_ids[U]   = eid;
                ut->unique_masks[U] = (1u << t);
                ut->unique_w[U][0]  = 0.0f;
                ut->unique_w[U][1]  = 0.0f;
                ut->unique_w[U][2]  = 0.0f;
                ut->unique_w[U][t]  = wt;
                ut->tok_paths[t][k]   = U + 1;
                ut->tok_weights[t][k] = wt;
                ++U;
            } else {
                ut->tok_paths[t][k]   = 0;
                ut->tok_weights[t][k] = 0.0f;
            }
        }
    }
    ut->num_unique = U;
}

// Phase 1: Fused Gate + Up + SiLU (grid = (16, 26), block = 128 = 4 warps)
//   - by in {0, 1}: Shared Expert (NVFP4, 32 CTAs x 16 rows/CTA = 512)
//   - by = 2..U+1 : Routed Unique Expert u (HQ2/HQ3 + inline WHT + __dp4a, 16 CTAs x 32 rows/CTA = 512)
template <bool kGateHq3, bool kUpHq3>
__global__ void __launch_bounds__(128, 4)
q4sm_moe_t3_gate_up_kernel(
    const __nv_bfloat16* __restrict__ X,
    const Q4smMoeT3UniqueTable* __restrict__ ut,
    const std::uint8_t* __restrict__ g_data,
    const std::uint8_t* __restrict__ g_aux,
    const std::uint16_t* __restrict__ g_scales,
    float g_tscale,
    std::uint64_t g_dstride,
    std::uint64_t g_astride,
    std::uint64_t g_sstride,
    const std::uint8_t* __restrict__ u_data,
    const std::uint8_t* __restrict__ u_aux,
    const std::uint16_t* __restrict__ u_scales,
    float u_tscale,
    std::uint64_t u_dstride,
    std::uint64_t u_astride,
    std::uint64_t u_sstride,
    int routed_wht_block,
    const std::uint8_t* __restrict__ sh_g_fp4,
    const std::uint8_t* __restrict__ sh_g_sc,
    float sh_g_tscale,
    const std::uint8_t* __restrict__ sh_u_fp4,
    const std::uint8_t* __restrict__ sh_u_sc,
    float sh_u_tscale,
    int sh_wht_block,
    __nv_bfloat16* __restrict__ inter_buf,
    int H,
    int I) {
    const int U  = __ldg(&ut->num_unique);
    const int by = static_cast<int>(blockIdx.y);
    if (by >= U + 2) return;

    const bool is_shared = (by < 2);
    const int bx         = static_cast<int>(blockIdx.x);
    const int warp_id    = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;

    // Unified 12 KiB SMEM:
    //   Shared: sm_h2[3][1024] (12 KiB)
    //   Routed: sm_qx[3][512] (6 KiB) + sm_xm[3][64] (1.5 KiB) = 7.5 KiB
    __shared__ alignas(128) std::uint32_t sm_buf[3 * 1024];

    if (is_shared) {
        const int h_u32 = H >> 1;
        const int h_u4  = H >> 3;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            stage_x_bf16_to_smem_h2_wht_soa32(
                X + static_cast<std::size_t>(t) * static_cast<std::size_t>(H),
                sm_buf + static_cast<std::size_t>(t) * static_cast<std::size_t>(h_u32),
                H, sh_wht_block);
        }
        __syncthreads();

        const int row_base   = (by * 16 + bx) * 16;  // 32 CTAs x 16 = 512
        const uint4* x_u4    = reinterpret_cast<const uint4*>(sm_buf);
        const std::size_t row_w_u4 = static_cast<std::size_t>(H >> 5);
        const int num_passes = H >> 10;

        const uint4* wg_all = reinterpret_cast<const uint4*>(sh_g_fp4);
        const uint4* wu_all = reinterpret_cast<const uint4*>(sh_u_fp4);
        const std::uint16_t* sg_all = reinterpret_cast<const std::uint16_t*>(sh_g_sc);
        const std::uint16_t* su_all = reinterpret_cast<const std::uint16_t*>(sh_u_sc);

        for (int r = warp_id; r < 16; r += 4) {
            const int row = row_base + r;
            if (row >= I) break;
            float ag[3] = {0.0f, 0.0f, 0.0f};
            float au[3] = {0.0f, 0.0f, 0.0f};

            const std::size_t r_off = static_cast<std::size_t>(row) * row_w_u4;
            for (int pass = 0; pass < num_passes; ++pass) {
                const int idx    = pass * 32 + lane;
                const int xb     = pass * 128 + lane;
                const uint4 wgv  = ld_nc_na_u4(&wg_all[r_off + idx]);
                const float2 sgf = decode_e4m3x2_to_f2(ld_nc_na_u16(&sg_all[r_off + idx]));
                const uint4 wuv  = ld_nc_na_u4(&wu_all[r_off + idx]);
                const float2 suf = decode_e4m3x2_to_f2(ld_nc_na_u16(&su_all[r_off + idx]));

                __half2 h0, h1, h2, h3;
                float da[3], db[3];
                decode_e2m1x8_to_h2x4(wgv.x, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) da[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 0]);
                decode_e2m1x8_to_h2x4(wgv.y, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) { da[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 32]); ag[t] = fmaf(da[t], sgf.x, ag[t]); }
                decode_e2m1x8_to_h2x4(wgv.z, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) db[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 64]);
                decode_e2m1x8_to_h2x4(wgv.w, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) { db[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 96]); ag[t] = fmaf(db[t], sgf.y, ag[t]); }

                decode_e2m1x8_to_h2x4(wuv.x, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) da[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 0]);
                decode_e2m1x8_to_h2x4(wuv.y, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) { da[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 32]); au[t] = fmaf(da[t], suf.x, au[t]); }
                decode_e2m1x8_to_h2x4(wuv.z, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) db[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 64]);
                decode_e2m1x8_to_h2x4(wuv.w, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) { db[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 96]); au[t] = fmaf(db[t], suf.y, au[t]); }
            }

#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const float sg = warp_sum_32(ag[t]) * sh_g_tscale;
                const float su = warp_sum_32(au[t]) * sh_u_tscale;
                if (lane == 0) {
                    inter_buf[static_cast<std::size_t>(t) * static_cast<std::size_t>(I) + row] =
                        __float2bfloat16_rn(silu_f(sg) * su);
                }
            }
        }
        return;
    }

    // Routed unique expert u = by - 2 (1-Pass 128-bit uint4 0-Bank-Conflict SoA-32x8 lop3.b32!)
    const int u              = by - 2;
    const int eid            = __ldg(&ut->unique_ids[u]);
    const std::uint32_t mask = __ldg(&ut->unique_masks[u]);
    const int path           = u + 1;

    const int h_u32 = H >> 1;  // 1024 uint32s per token
    const int h_u4  = H >> 3;  // 256 uint4s per token
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        if (mask & (1u << t)) {
            stage_x_bf16_to_smem_h2_wht_pair8_soa32x8(
                X + static_cast<std::size_t>(t) * static_cast<std::size_t>(H),
                sm_buf + t * h_u32,
                H, routed_wht_block);
        }
    }
    __syncthreads();

    // 1 single pass for H=2048: 32 lanes x 64 weights/lane (1 uint4!) = 2048 weights!
    const int row_base        = bx * 32;
    const float g_tscale_half = g_tscale * 0.5f;
    const float u_tscale_half = u_tscale * 0.5f;
    const uint4* wg_lo        = reinterpret_cast<const uint4*>(g_data + static_cast<std::size_t>(eid) * g_dstride);
    const uint2* wg_hi        = kGateHq3 ? reinterpret_cast<const uint2*>(g_aux + static_cast<std::size_t>(eid) * g_astride) : nullptr;
    const std::uint32_t* sg_p = reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const std::uint8_t*>(g_scales) + static_cast<std::size_t>(eid) * g_sstride);

    const uint4* wu_lo        = reinterpret_cast<const uint4*>(u_data + static_cast<std::size_t>(eid) * u_dstride);
    const uint2* wu_hi        = kUpHq3 ? reinterpret_cast<const uint2*>(u_aux + static_cast<std::size_t>(eid) * u_astride) : nullptr;
    const std::uint32_t* su_p = reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const std::uint8_t*>(u_scales) + static_cast<std::size_t>(eid) * u_sstride);

    const uint4* sm_x_u4 = reinterpret_cast<const uint4*>(sm_buf);

    if (__popc(mask) == 1) {
        const int t0 = __ffs(static_cast<int>(mask)) - 1;
        const uint4* x_u4  = sm_x_u4 + t0 * h_u4;
        // Pre-load all 8 uint4 activations ONCE into registers for all 8 rows of this warp!
        const uint4 x0 = x_u4[0 * 32 + lane], x1 = x_u4[1 * 32 + lane];
        const uint4 x2 = x_u4[2 * 32 + lane], x3 = x_u4[3 * 32 + lane];
        const uint4 x4 = x_u4[4 * 32 + lane], x5 = x_u4[5 * 32 + lane];
        const uint4 x6 = x_u4[6 * 32 + lane], x7 = x_u4[7 * 32 + lane];
        __nv_bfloat16* dst = inter_buf + (static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t0)) * static_cast<std::size_t>(I);

        for (int r = warp_id; r < 32; r += 4) {
            const int row = row_base + r;
            if (row >= I) break;
            const std::size_t roff = static_cast<std::size_t>(row) * 32u + static_cast<std::size_t>(lane);
            __half2 d[8];
            float ag, au;
            {
                const uint4 wgl  = ld_nc_na_u4(&wg_lo[roff]);
                const float2 sgf = __half22float2(u32_as_h2(ld_nc_na_u32(&sg_p[roff])));
                const uint2 wgh  = kGateHq3 ? ld_nc_na_u2(&wg_hi[roff]) : make_uint2(0u, 0u);
                float d0, d1;
                if constexpr (kGateHq3) {
                    decode_hq3_16_lop3_h2(wgl.x, wgh.x & 0xFFFFu, d); d0  = dot_h2x8(d, x0, x1);
                    decode_hq3_16_lop3_h2(wgl.y, wgh.x >> 16,     d); d0 += dot_h2x8(d, x2, x3);
                    decode_hq3_16_lop3_h2(wgl.z, wgh.y & 0xFFFFu, d); d1  = dot_h2x8(d, x4, x5);
                    decode_hq3_16_lop3_h2(wgl.w, wgh.y >> 16,     d); d1 += dot_h2x8(d, x6, x7);
                } else {
                    decode_hq2_16_lop3_h2(wgl.x, d); d0  = dot_h2x8(d, x0, x1);
                    decode_hq2_16_lop3_h2(wgl.y, d); d0 += dot_h2x8(d, x2, x3);
                    decode_hq2_16_lop3_h2(wgl.z, d); d1  = dot_h2x8(d, x4, x5);
                    decode_hq2_16_lop3_h2(wgl.w, d); d1 += dot_h2x8(d, x6, x7);
                }
                ag = warp_sum_32(fmaf(d0, sgf.x, d1 * sgf.y)) * g_tscale_half;
            }
            {
                const uint4 wul  = ld_nc_na_u4(&wu_lo[roff]);
                const float2 suf = __half22float2(u32_as_h2(ld_nc_na_u32(&su_p[roff])));
                const uint2 wuh  = kUpHq3 ? ld_nc_na_u2(&wu_hi[roff]) : make_uint2(0u, 0u);
                float d0, d1;
                if constexpr (kUpHq3) {
                    decode_hq3_16_lop3_h2(wul.x, wuh.x & 0xFFFFu, d); d0  = dot_h2x8(d, x0, x1);
                    decode_hq3_16_lop3_h2(wul.y, wuh.x >> 16,     d); d0 += dot_h2x8(d, x2, x3);
                    decode_hq3_16_lop3_h2(wul.z, wuh.y & 0xFFFFu, d); d1  = dot_h2x8(d, x4, x5);
                    decode_hq3_16_lop3_h2(wul.w, wuh.y >> 16,     d); d1 += dot_h2x8(d, x6, x7);
                } else {
                    decode_hq2_16_lop3_h2(wul.x, d); d0  = dot_h2x8(d, x0, x1);
                    decode_hq2_16_lop3_h2(wul.y, d); d0 += dot_h2x8(d, x2, x3);
                    decode_hq2_16_lop3_h2(wul.z, d); d1  = dot_h2x8(d, x4, x5);
                    decode_hq2_16_lop3_h2(wul.w, d); d1 += dot_h2x8(d, x6, x7);
                }
                au = warp_sum_32(fmaf(d0, suf.x, d1 * suf.y)) * u_tscale_half;
            }
            if (lane == 0) dst[row] = __float2bfloat16_rn(silu_f(ag) * au);
        }
    } else {
        for (int r = warp_id; r < 32; r += 4) {
            const int row = row_base + r;
            if (row >= I) break;
            const std::size_t roff = static_cast<std::size_t>(row) * 32u + static_cast<std::size_t>(lane);
            __half2 d[8];
            float ag[3] = {0.0f, 0.0f, 0.0f};
            float au[3] = {0.0f, 0.0f, 0.0f};
            {
                const uint4 wgl  = ld_nc_na_u4(&wg_lo[roff]);
                const float2 sgf = __half22float2(u32_as_h2(ld_nc_na_u32(&sg_p[roff])));
                const uint2 wgh  = kGateHq3 ? ld_nc_na_u2(&wg_hi[roff]) : make_uint2(0u, 0u);
                float d0[3] = {0.0f, 0.0f, 0.0f}, d1[3] = {0.0f, 0.0f, 0.0f};
                if constexpr (kGateHq3) decode_hq3_16_lop3_h2(wgl.x, wgh.x & 0xFFFFu, d);
                else                    decode_hq2_16_lop3_h2(wgl.x, d);
#pragma unroll
                for (int t = 0; t < 3; ++t) if (mask & (1u << t)) d0[t] = dot_h2x8(d, sm_x_u4[t * h_u4 + 0 * 32 + lane], sm_x_u4[t * h_u4 + 1 * 32 + lane]);
                if constexpr (kGateHq3) decode_hq3_16_lop3_h2(wgl.y, wgh.x >> 16, d);
                else                    decode_hq2_16_lop3_h2(wgl.y, d);
#pragma unroll
                for (int t = 0; t < 3; ++t) if (mask & (1u << t)) d0[t] += dot_h2x8(d, sm_x_u4[t * h_u4 + 2 * 32 + lane], sm_x_u4[t * h_u4 + 3 * 32 + lane]);
                if constexpr (kGateHq3) decode_hq3_16_lop3_h2(wgl.z, wgh.y & 0xFFFFu, d);
                else                    decode_hq2_16_lop3_h2(wgl.z, d);
#pragma unroll
                for (int t = 0; t < 3; ++t) if (mask & (1u << t)) d1[t] = dot_h2x8(d, sm_x_u4[t * h_u4 + 4 * 32 + lane], sm_x_u4[t * h_u4 + 5 * 32 + lane]);
                if constexpr (kGateHq3) decode_hq3_16_lop3_h2(wgl.w, wgh.y >> 16, d);
                else                    decode_hq2_16_lop3_h2(wgl.w, d);
#pragma unroll
                for (int t = 0; t < 3; ++t) if (mask & (1u << t)) {
                    d1[t] += dot_h2x8(d, sm_x_u4[t * h_u4 + 6 * 32 + lane], sm_x_u4[t * h_u4 + 7 * 32 + lane]);
                    ag[t] = fmaf(d0[t], sgf.x, d1[t] * sgf.y);
                }
            }
            {
                const uint4 wul  = ld_nc_na_u4(&wu_lo[roff]);
                const float2 suf = __half22float2(u32_as_h2(ld_nc_na_u32(&su_p[roff])));
                const uint2 wuh  = kUpHq3 ? ld_nc_na_u2(&wu_hi[roff]) : make_uint2(0u, 0u);
                float d0[3] = {0.0f, 0.0f, 0.0f}, d1[3] = {0.0f, 0.0f, 0.0f};
                if constexpr (kUpHq3) decode_hq3_16_lop3_h2(wul.x, wuh.x & 0xFFFFu, d);
                else                  decode_hq2_16_lop3_h2(wul.x, d);
#pragma unroll
                for (int t = 0; t < 3; ++t) if (mask & (1u << t)) d0[t] = dot_h2x8(d, sm_x_u4[t * h_u4 + 0 * 32 + lane], sm_x_u4[t * h_u4 + 1 * 32 + lane]);
                if constexpr (kUpHq3) decode_hq3_16_lop3_h2(wul.y, wuh.x >> 16, d);
                else                  decode_hq2_16_lop3_h2(wul.y, d);
#pragma unroll
                for (int t = 0; t < 3; ++t) if (mask & (1u << t)) d0[t] += dot_h2x8(d, sm_x_u4[t * h_u4 + 2 * 32 + lane], sm_x_u4[t * h_u4 + 3 * 32 + lane]);
                if constexpr (kUpHq3) decode_hq3_16_lop3_h2(wul.z, wuh.y & 0xFFFFu, d);
                else                  decode_hq2_16_lop3_h2(wul.z, d);
#pragma unroll
                for (int t = 0; t < 3; ++t) if (mask & (1u << t)) d1[t] = dot_h2x8(d, sm_x_u4[t * h_u4 + 4 * 32 + lane], sm_x_u4[t * h_u4 + 5 * 32 + lane]);
                if constexpr (kUpHq3) decode_hq3_16_lop3_h2(wul.w, wuh.y >> 16, d);
                else                  decode_hq2_16_lop3_h2(wul.w, d);
#pragma unroll
                for (int t = 0; t < 3; ++t) if (mask & (1u << t)) {
                    d1[t] += dot_h2x8(d, sm_x_u4[t * h_u4 + 6 * 32 + lane], sm_x_u4[t * h_u4 + 7 * 32 + lane]);
                    au[t] = fmaf(d0[t], suf.x, d1[t] * suf.y);
                }
            }
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                if (mask & (1u << t)) {
                    const float fg = warp_sum_32(ag[t]) * g_tscale_half;
                    const float fu = warp_sum_32(au[t]) * u_tscale_half;
                    if (lane == 0) {
                        inter_buf[(static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t)) * static_cast<std::size_t>(I) + row] =
                            __float2bfloat16_rn(silu_f(fg) * fu);
                    }
                }
            }
        }
    }
}

// Phase 2: Down Projection (grid = (16, 26), block = 128 = 8 half-warps for I=512!)
//   - Half-warp (16 lanes) per row -> 16 x 32 = 512 elements in ONE pass with ZERO idle lanes!
template <bool kDownHq3>
__global__ void __launch_bounds__(128, 6)
q4sm_moe_t3_down_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const Q4smMoeT3UniqueTable* __restrict__ ut,
    const std::uint8_t* __restrict__ d_data,
    const std::uint8_t* __restrict__ d_aux,
    const std::uint16_t* __restrict__ d_scales,
    float d_tscale,
    std::uint64_t d_dstride,
    std::uint64_t d_astride,
    std::uint64_t d_sstride,
    int routed_wht_block,
    const std::uint8_t* __restrict__ sh_d_fp4,
    const std::uint8_t* __restrict__ sh_d_sc,
    float sh_d_tscale,
    int sh_wht_block,
    float* __restrict__ partial_y,
    int H,
    int I) {
    const int U  = __ldg(&ut->num_unique);
    const int by = static_cast<int>(blockIdx.y);
    if (by >= U + 2) return;

    const bool is_shared = (by < 2);
    const int bx         = static_cast<int>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int hw_id      = tid >> 4;  // 0..7 half-warps
    const int hlane      = tid & 15;  // 0..15 (16 lanes x 32 elems = 512!)

    // Shared memory (<= 3 KiB -> 6 CTAs/SM!)
    __shared__ alignas(128) std::uint32_t sm_buf[3 * 256];

    if (is_shared) {
        const int i_u32 = I >> 1;  // 256
        const int i_u4  = I >> 3;  // 64
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            stage_x_bf16_to_smem_h2_wht_soa16(
                inter_buf + static_cast<std::size_t>(t) * static_cast<std::size_t>(I),
                sm_buf + t * i_u32, I, sh_wht_block);
        }
        __syncthreads();

        const int row_base = (by * 32 + bx) * 32;  // 64 CTAs x 32 = 2048
        const uint4* x_u4  = reinterpret_cast<const uint4*>(sm_buf);
        const std::size_t row_w_u4 = static_cast<std::size_t>(I >> 5);  // 16
        const uint4* wd_all = reinterpret_cast<const uint4*>(sh_d_fp4);
        const std::uint16_t* sd_all = reinterpret_cast<const std::uint16_t*>(sh_d_sc);

        for (int r = hw_id; r < 32; r += 8) {
            const int row = row_base + r;
            if (row >= H) break;
            const std::size_t roff = static_cast<std::size_t>(row) * row_w_u4 + static_cast<std::size_t>(hlane);
            const uint4 wv  = ld_nc_na_u4(&wd_all[roff]);
            const float2 sf = decode_e4m3x2_to_f2(ld_nc_na_u16(&sd_all[roff]));

            __half2 h0, h1, h2, h3;
            float da[3], db[3];
            decode_e2m1x8_to_h2x4(wv.x, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) da[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * i_u4 + 0 + hlane]);
            decode_e2m1x8_to_h2x4(wv.y, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) da[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * i_u4 + 16 + hlane]);
            decode_e2m1x8_to_h2x4(wv.z, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) db[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * i_u4 + 32 + hlane]);
            decode_e2m1x8_to_h2x4(wv.w, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                db[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * i_u4 + 48 + hlane]);
                const float v = warp_sum_16(fmaf(da[t], sf.x, db[t] * sf.y)) * sh_d_tscale;
                if (hlane == 0) partial_y[static_cast<std::size_t>(t) * static_cast<std::size_t>(H) + row] = v;
            }
        }
        return;
    }

    // Routed unique expert u = by - 2 (0-Bank-Conflict SoA-8 128-bit uint4 lop3.b32!)
    const int u              = by - 2;
    const int eid            = __ldg(&ut->unique_ids[u]);
    const std::uint32_t mask = __ldg(&ut->unique_masks[u]);
    const int path           = u + 1;

    const int i_u32 = I >> 1;  // 256 u32s per token
    const int i_u4  = I >> 3;  // 64 u4s per token
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        if (mask & (1u << t)) {
            stage_x_bf16_to_smem_h2_wht_pair8_soa8(
                inter_buf + (static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t)) * static_cast<std::size_t>(I),
                sm_buf + t * i_u32,
                I, routed_wht_block);
        }
    }
    __syncthreads();

    const int sub_row  = tid >> 3;   // 0..15 rows per pass
    const int sub_lane = tid & 7;    // 0..7
    const int row_base = bx * 64;    // 32 CTAs x 64 = 2048 (4 passes/CTA -> 13.3 CTAs/SM!)
    const float d_tscale_half = d_tscale * 0.5f;

    const uint4* wd_lo        = reinterpret_cast<const uint4*>(d_data + static_cast<std::size_t>(eid) * d_dstride);
    const uint2* wd_hi        = kDownHq3 ? reinterpret_cast<const uint2*>(d_aux + static_cast<std::size_t>(eid) * d_astride) : nullptr;
    const std::uint32_t* sd_p = reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const std::uint8_t*>(d_scales) + static_cast<std::size_t>(eid) * d_sstride);
    const uint4* sm_x_u4      = reinterpret_cast<const uint4*>(sm_buf);

    if (__popc(mask) == 1) {
        const int t0 = __ffs(static_cast<int>(mask)) - 1;
        const uint4* x_u4 = sm_x_u4 + t0 * i_u4;
        const uint4 x0 = x_u4[0 + sub_lane],  x1 = x_u4[8 + sub_lane];
        const uint4 x2 = x_u4[16 + sub_lane], x3 = x_u4[24 + sub_lane];
        const uint4 x4 = x_u4[32 + sub_lane], x5 = x_u4[40 + sub_lane];
        const uint4 x6 = x_u4[48 + sub_lane], x7 = x_u4[56 + sub_lane];
        float* dst = partial_y + (static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t0)) * static_cast<std::size_t>(H);

        for (int r = sub_row; r < 64; r += 16) {
            const int row = row_base + r;
            if (row >= H) break;
            const std::size_t roff = static_cast<std::size_t>(row) * 8u + static_cast<std::size_t>(sub_lane);
            const uint4 wl  = ld_nc_na_u4(&wd_lo[roff]);
            const float2 sf = __half22float2(u32_as_h2(ld_nc_na_u32(&sd_p[roff])));
            const uint2 wh  = kDownHq3 ? ld_nc_na_u2(&wd_hi[roff]) : make_uint2(0u, 0u);
            __half2 d[8];
            float d0, d1;
            if constexpr (kDownHq3) {
                decode_hq3_16_lop3_h2(wl.x, wh.x & 0xFFFFu, d); d0  = dot_h2x8(d, x0, x1);
                decode_hq3_16_lop3_h2(wl.y, wh.x >> 16,     d); d0 += dot_h2x8(d, x2, x3);
                decode_hq3_16_lop3_h2(wl.z, wh.y & 0xFFFFu, d); d1  = dot_h2x8(d, x4, x5);
                decode_hq3_16_lop3_h2(wl.w, wh.y >> 16,     d); d1 += dot_h2x8(d, x6, x7);
            } else {
                decode_hq2_16_lop3_h2(wl.x, d); d0  = dot_h2x8(d, x0, x1);
                decode_hq2_16_lop3_h2(wl.y, d); d0 += dot_h2x8(d, x2, x3);
                decode_hq2_16_lop3_h2(wl.z, d); d1  = dot_h2x8(d, x4, x5);
                decode_hq2_16_lop3_h2(wl.w, d); d1 += dot_h2x8(d, x6, x7);
            }
            const float v = warp_sum_8(fmaf(d0, sf.x, d1 * sf.y)) * d_tscale_half;
            if (sub_lane == 0) dst[row] = v;
        }
    } else {
        for (int r = sub_row; r < 64; r += 16) {
            const int row = row_base + r;
            if (row >= H) break;
            const std::size_t roff = static_cast<std::size_t>(row) * 8u + static_cast<std::size_t>(sub_lane);
            const uint4 wl  = ld_nc_na_u4(&wd_lo[roff]);
            const float2 sf = __half22float2(u32_as_h2(ld_nc_na_u32(&sd_p[roff])));
            const uint2 wh  = kDownHq3 ? ld_nc_na_u2(&wd_hi[roff]) : make_uint2(0u, 0u);

            __half2 d[8];
            float d0[3] = {0.0f, 0.0f, 0.0f};
            float d1[3] = {0.0f, 0.0f, 0.0f};
            if constexpr (kDownHq3) decode_hq3_16_lop3_h2(wl.x, wh.x & 0xFFFFu, d);
            else                    decode_hq2_16_lop3_h2(wl.x, d);
#pragma unroll
            for (int t = 0; t < 3; ++t) if (mask & (1u << t)) d0[t] = dot_h2x8(d, sm_x_u4[t * i_u4 + 0 + sub_lane], sm_x_u4[t * i_u4 + 8 + sub_lane]);
            if constexpr (kDownHq3) decode_hq3_16_lop3_h2(wl.y, wh.x >> 16, d);
            else                    decode_hq2_16_lop3_h2(wl.y, d);
#pragma unroll
            for (int t = 0; t < 3; ++t) if (mask & (1u << t)) d0[t] += dot_h2x8(d, sm_x_u4[t * i_u4 + 16 + sub_lane], sm_x_u4[t * i_u4 + 24 + sub_lane]);
            if constexpr (kDownHq3) decode_hq3_16_lop3_h2(wl.z, wh.y & 0xFFFFu, d);
            else                    decode_hq2_16_lop3_h2(wl.z, d);
#pragma unroll
            for (int t = 0; t < 3; ++t) if (mask & (1u << t)) d1[t] = dot_h2x8(d, sm_x_u4[t * i_u4 + 32 + sub_lane], sm_x_u4[t * i_u4 + 40 + sub_lane]);
            if constexpr (kDownHq3) decode_hq3_16_lop3_h2(wl.w, wh.y >> 16, d);
            else                    decode_hq2_16_lop3_h2(wl.w, d);
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                if (mask & (1u << t)) {
                    d1[t] += dot_h2x8(d, sm_x_u4[t * i_u4 + 48 + sub_lane], sm_x_u4[t * i_u4 + 56 + sub_lane]);
                    const float v = warp_sum_8(fmaf(d0[t], sf.x, d1[t] * sf.y)) * d_tscale_half;
                    if (sub_lane == 0) {
                        partial_y[(static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t)) * static_cast<std::size_t>(H) + row] = v;
                    }
                }
            }
        }
    }
}

// Phase 3: Weighted Reduce + Optional Fused Post-MoE HC Residual Inject (-40 launches!)
__global__ void __launch_bounds__(256, 4)
q4sm_moe_t3_reduce_hc_kernel(
    const float* __restrict__ partial_y,
    const Q4smMoeT3UniqueTable* __restrict__ ut,
    __nv_bfloat16* __restrict__ Y_out,
    __nv_bfloat16* __restrict__ R_inout,
    const float* __restrict__ hc_inject,
    int H) {
    const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (d >= H || t >= 3) return;

    __shared__ int sm_active_paths[8];
    __shared__ float sm_active_w[8];
    __shared__ int sm_count;
    __shared__ float sm_sh_w;
    __shared__ float sm_hc_w[4];

    if (threadIdx.x == 0) {
        for (int k = 0; k < 8; ++k) {
            sm_active_paths[k] = ut->tok_paths[t][k];
            sm_active_w[k]     = ut->tok_weights[t][k];
        }
        sm_count = 8;
        sm_sh_w  = ut->shared_w[t];
        if (hc_inject != nullptr) {
            for (int c = 0; c < 4; ++c) {
                sm_hc_w[c] = 2.0f * sigmoid_f(hc_inject[t * 4 + c]);
            }
        }
    }
    __syncthreads();

    float acc = sm_sh_w * partial_y[static_cast<std::size_t>(t) * static_cast<std::size_t>(H) + d];
    const int cnt = sm_count;
    for (int i = 0; i < cnt; ++i) {
        const int path = sm_active_paths[i];
        acc = fmaf(sm_active_w[i],
                   partial_y[(static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t)) * static_cast<std::size_t>(H) + d],
                   acc);
    }

    if (Y_out != nullptr) {
        Y_out[static_cast<std::size_t>(t) * static_cast<std::size_t>(H) + d] = __float2bfloat16_rn(acc);
    }
    if (R_inout != nullptr && hc_inject != nullptr) {
        __nv_bfloat16* r = R_inout + static_cast<std::size_t>(t) * 4u * static_cast<std::size_t>(H) + d;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            r[c * H] = __float2bfloat16_rn(fmaf(sm_hc_w[c], acc, __bfloat162float(r[c * H])));
        }
    }
}

// =============================================================================
// E8P_G64 Helpers & Deduplicated T=3 Gate+Up / Down Kernels (2 KB SMEM + __dp4a)
// =============================================================================
__device__ __forceinline__ float mtp_ue4m3_to_f32(std::uint8_t b) {
    const std::uint16_t pair = static_cast<std::uint16_t>(b);
    std::uint32_t h2_bits;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_bits) : "h"(pair));
    const __half2 h2 = u32_as_h2(h2_bits);
    return __low2float(h2);
}

__device__ __forceinline__ std::uint32_t mtp_e8p_sign4(std::uint32_t mag4, std::uint32_t s4) {
    const std::uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    const std::uint32_t m4   = (ones << 8) - ones;
    return (mag4 ^ m4) + ones;
}

__device__ __forceinline__ void mtp_stage_x_bf16_wht64_q8(
    const __nv_bfloat16* __restrict__ x,
    std::uint32_t* __restrict__ sm_xq8,
    float* __restrict__ sm_sx,
    int K) {
    const int warp_id   = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int num_warps = static_cast<int>(blockDim.x) >> 5;
    const int num_blk64 = K >> 6;
    const std::uint32_t* x_u32 = reinterpret_cast<const std::uint32_t*>(x);

    for (int b = warp_id; b < num_blk64; b += num_warps) {
        const float2 f = __bfloat1622float2(u32_as_bf162(__ldg(&x_u32[(b << 5) + lane])));
        float v0 = f.x, v1 = f.y;
        const float a = v0 + v1, d = v0 - v1;
        v0 = a; v1 = d;
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            const float o0 = __shfl_xor_sync(kFullMask, v0, mask);
            const float o1 = __shfl_xor_sync(kFullMask, v1, mask);
            const float sgn = (lane & mask) ? -1.0f : 1.0f;
            v0 = o0 + sgn * v0;
            v1 = o1 + sgn * v1;
        }
        v0 *= 0.125f;
        v1 *= 0.125f;
        float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, off));
        const float sx = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) sm_sx[b] = sx;
        const int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
        const std::uint32_t pair = (static_cast<std::uint32_t>(q0) & 0xFFu) | ((static_cast<std::uint32_t>(q1) & 0xFFu) << 8);
        const std::uint32_t partner = __shfl_xor_sync(kFullMask, pair, 1);
        if ((lane & 1) == 0) sm_xq8[b * 16 + (lane >> 1)] = pair | (partner << 16);
    }
}

__device__ __forceinline__ int mtp_e8p_dot64_dp4a(
    uint4 codes16, const uint2* __restrict__ smem_cb, const std::uint32_t* __restrict__ xq8) {
    int acc = 0;
    const std::uint32_t ws[4] = {codes16.x, codes16.y, codes16.z, codes16.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const std::uint32_t pair = ws[w];
        {
            const std::uint32_t c = pair & 0xFFFFu;
            const uint2 mag = smem_cb[c & 0xFFu];
            acc = __dp4a(static_cast<int>(mtp_e8p_sign4(mag.x, (c >> 8) & 0xFu)),  static_cast<int>(xq8[w * 4 + 0]), acc);
            acc = __dp4a(static_cast<int>(mtp_e8p_sign4(mag.y, (c >> 12) & 0xFu)), static_cast<int>(xq8[w * 4 + 1]), acc);
        }
        {
            const std::uint32_t c = pair >> 16;
            const uint2 mag = smem_cb[c & 0xFFu];
            acc = __dp4a(static_cast<int>(mtp_e8p_sign4(mag.x, (c >> 8) & 0xFu)),  static_cast<int>(xq8[w * 4 + 2]), acc);
            acc = __dp4a(static_cast<int>(mtp_e8p_sign4(mag.y, (c >> 12) & 0xFu)), static_cast<int>(xq8[w * 4 + 3]), acc);
        }
    }
    return acc;
}

__global__ void __launch_bounds__(128, 4)
q4sm_moe_t3_e8p_gate_up_kernel(
    const __nv_bfloat16* __restrict__ X,
    const Q4smMoeT3UniqueTable* __restrict__ ut,
    const std::uint8_t* __restrict__ g_data,
    const std::uint8_t* __restrict__ g_scales,
    float g_comb_ts,
    std::uint64_t g_dstride,
    std::uint64_t g_sstride,
    const std::uint8_t* __restrict__ u_data,
    const std::uint8_t* __restrict__ u_scales,
    float u_comb_ts,
    std::uint64_t u_dstride,
    std::uint64_t u_sstride,
    const std::uint8_t* __restrict__ sh_g_fp4,
    const std::uint8_t* __restrict__ sh_g_sc,
    float sh_g_tscale,
    const std::uint8_t* __restrict__ sh_u_fp4,
    const std::uint8_t* __restrict__ sh_u_sc,
    float sh_u_tscale,
    int sh_wht_block,
    const uint2* __restrict__ d_e8p_cb,
    __nv_bfloat16* __restrict__ inter_buf,
    int H,
    int I) {
    const int U  = __ldg(&ut->num_unique);
    const int by = static_cast<int>(blockIdx.y);
    if (by >= U + 2) return;

    const bool is_shared = (by < 2);
    const int bx         = static_cast<int>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;

    __shared__ alignas(128) std::uint32_t sm_buf[3 * 1024];
    __shared__ uint2 smem_cb[256];

    if (is_shared) {
        const int h_u32 = H >> 1;
        const int h_u4  = H >> 3;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            stage_x_bf16_to_smem_h2_wht_soa32(
                X + static_cast<std::size_t>(t) * static_cast<std::size_t>(H),
                sm_buf + static_cast<std::size_t>(t) * static_cast<std::size_t>(h_u32),
                H, sh_wht_block);
        }
        __syncthreads();

        const int row_base = (by * 16 + bx) * 16;
        const uint4* x_u4  = reinterpret_cast<const uint4*>(sm_buf);
        const std::size_t row_w_u4 = static_cast<std::size_t>(H >> 5);
        const int num_passes = H >> 10;
        const uint4* wg_all = reinterpret_cast<const uint4*>(sh_g_fp4);
        const uint4* wu_all = reinterpret_cast<const uint4*>(sh_u_fp4);
        const std::uint16_t* sg_all = reinterpret_cast<const std::uint16_t*>(sh_g_sc);
        const std::uint16_t* su_all = reinterpret_cast<const std::uint16_t*>(sh_u_sc);

        for (int r = warp_id; r < 16; r += 4) {
            const int row = row_base + r;
            if (row >= I) break;
            float ag[3] = {0.0f, 0.0f, 0.0f}, au[3] = {0.0f, 0.0f, 0.0f};
            const std::size_t r_off = static_cast<std::size_t>(row) * row_w_u4;
            for (int pass = 0; pass < num_passes; ++pass) {
                const int idx = pass * 32 + lane;
                const int xb  = pass * 128 + lane;
                const uint4 wgv = ld_nc_na_u4(&wg_all[r_off + idx]);
                const float2 sgf = decode_e4m3x2_to_f2(ld_nc_na_u16(&sg_all[r_off + idx]));
                const uint4 wuv = ld_nc_na_u4(&wu_all[r_off + idx]);
                const float2 suf = decode_e4m3x2_to_f2(ld_nc_na_u16(&su_all[r_off + idx]));
                __half2 h0, h1, h2, h3;
                float da[3], db[3];
                decode_e2m1x8_to_h2x4(wgv.x, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) da[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 0]);
                decode_e2m1x8_to_h2x4(wgv.y, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) { da[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 32]); ag[t] = fmaf(da[t], sgf.x, ag[t]); }
                decode_e2m1x8_to_h2x4(wgv.z, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) db[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 64]);
                decode_e2m1x8_to_h2x4(wgv.w, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) { db[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 96]); ag[t] = fmaf(db[t], sgf.y, ag[t]); }
                decode_e2m1x8_to_h2x4(wuv.x, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) da[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 0]);
                decode_e2m1x8_to_h2x4(wuv.y, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) { da[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 32]); au[t] = fmaf(da[t], suf.x, au[t]); }
                decode_e2m1x8_to_h2x4(wuv.z, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) db[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 64]);
                decode_e2m1x8_to_h2x4(wuv.w, h0, h1, h2, h3);
#pragma unroll
                for (int t = 0; t < 3; ++t) { db[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * h_u4 + xb + 96]); au[t] = fmaf(db[t], suf.y, au[t]); }
            }
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const float sg = warp_sum_32(ag[t]) * sh_g_tscale;
                const float su = warp_sum_32(au[t]) * sh_u_tscale;
                if (lane == 0) inter_buf[static_cast<std::size_t>(t) * static_cast<std::size_t>(I) + row] = __float2bfloat16_rn(silu_f(sg) * su);
            }
        }
        return;
    }

    // Routed unique expert u = by - 2 in E8P_G64!
    for (int ci = tid; ci < 256; ci += 128) smem_cb[ci] = __ldg(&d_e8p_cb[ci]);
    const int u              = by - 2;
    const int eid            = __ldg(&ut->unique_ids[u]);
    const std::uint32_t mask = __ldg(&ut->unique_masks[u]);
    const int path           = u + 1;

    std::uint32_t* sm_xq8 = sm_buf;                                  // [3][512] = 6 KiB
    float* sm_sx = reinterpret_cast<float*>(sm_buf + 3 * 512);       // [3][32]  = 384 B
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        if (mask & (1u << t)) {
            mtp_stage_x_bf16_wht64_q8(X + static_cast<std::size_t>(t) * H, sm_xq8 + t * 512, sm_sx + t * 32, H);
        }
    }
    __syncthreads();

    const int row_base = bx * 32;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_data + static_cast<std::size_t>(eid) * g_dstride);
    const std::uint8_t* sg_u8 = g_scales + static_cast<std::size_t>(eid) * g_sstride;
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_data + static_cast<std::size_t>(eid) * u_dstride);
    const std::uint8_t* su_u8 = u_scales + static_cast<std::size_t>(eid) * u_sstride;

    for (int r = warp_id; r < 32; r += 4) {
        const int row = row_base + r;
        if (row >= I) break;
        const std::size_t roff = static_cast<std::size_t>(row) * 32u + static_cast<std::size_t>(lane);
        const uint4 g_codes = ld_nc_na_u4(&wg_u4[roff]);
        const uint4 u_codes = ld_nc_na_u4(&wu_u4[roff]);
        const float sg = mtp_ue4m3_to_f32(__ldg(&sg_u8[roff])) * g_comb_ts;
        const float su = mtp_ue4m3_to_f32(__ldg(&su_u8[roff])) * u_comb_ts;

#pragma unroll
        for (int t = 0; t < 3; ++t) {
            if (mask & (1u << t)) {
                const float sx = sm_sx[t * 32 + lane];
                const std::uint32_t* xq = sm_xq8 + t * 512 + lane * 16;
                float ag = static_cast<float>(mtp_e8p_dot64_dp4a(g_codes, smem_cb, xq)) * (sg * sx);
                float au = static_cast<float>(mtp_e8p_dot64_dp4a(u_codes, smem_cb, xq)) * (su * sx);
                ag = warp_sum_32(ag);
                au = warp_sum_32(au);
                if (lane == 0) {
                    inter_buf[(static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t)) * static_cast<std::size_t>(I) + row] =
                        __float2bfloat16_rn(silu_f(ag) * au);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4)
q4sm_moe_t3_e8p_down_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const Q4smMoeT3UniqueTable* __restrict__ ut,
    const std::uint8_t* __restrict__ d_data,
    const std::uint8_t* __restrict__ d_scales,
    float d_comb_ts,
    std::uint64_t d_dstride,
    std::uint64_t d_sstride,
    const std::uint8_t* __restrict__ sh_d_fp4,
    const std::uint8_t* __restrict__ sh_d_sc,
    float sh_d_tscale,
    int sh_wht_block,
    const uint2* __restrict__ d_e8p_cb,
    float* __restrict__ partial_y,
    int H,
    int I) {
    const int U  = __ldg(&ut->num_unique);
    const int by = static_cast<int>(blockIdx.y);
    if (by >= U + 2) return;

    const bool is_shared = (by < 2);
    const int bx         = static_cast<int>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int hw_id      = tid >> 4;
    const int hlane      = tid & 15;

    __shared__ alignas(128) std::uint32_t sm_buf[3 * 256];
    __shared__ uint2 smem_cb[256];

    if (is_shared) {
        const int i_u32 = I >> 1;
        const int i_u4  = I >> 3;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            stage_x_bf16_to_smem_h2_wht_soa16(
                inter_buf + static_cast<std::size_t>(t) * static_cast<std::size_t>(I),
                sm_buf + t * i_u32, I, sh_wht_block);
        }
        __syncthreads();
        const int row_base = (by * 32 + bx) * 32;
        const uint4* x_u4  = reinterpret_cast<const uint4*>(sm_buf);
        const std::size_t row_w_u4 = static_cast<std::size_t>(I >> 5);
        const uint4* wd_all = reinterpret_cast<const uint4*>(sh_d_fp4);
        const std::uint16_t* sd_all = reinterpret_cast<const std::uint16_t*>(sh_d_sc);
        for (int r = hw_id; r < 32; r += 8) {
            const int row = row_base + r;
            if (row >= H) break;
            const std::size_t roff = static_cast<std::size_t>(row) * row_w_u4 + static_cast<std::size_t>(hlane);
            const uint4 wv  = ld_nc_na_u4(&wd_all[roff]);
            const float2 sf = decode_e4m3x2_to_f2(ld_nc_na_u16(&sd_all[roff]));
            __half2 h0, h1, h2, h3;
            float da[3], db[3];
            decode_e2m1x8_to_h2x4(wv.x, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) da[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * i_u4 + 0 + hlane]);
            decode_e2m1x8_to_h2x4(wv.y, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) da[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * i_u4 + 16 + hlane]);
            decode_e2m1x8_to_h2x4(wv.z, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) db[t] = dot_h2x4(h0, h1, h2, h3, x_u4[t * i_u4 + 32 + hlane]);
            decode_e2m1x8_to_h2x4(wv.w, h0, h1, h2, h3);
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                db[t] += dot_h2x4(h0, h1, h2, h3, x_u4[t * i_u4 + 48 + hlane]);
                const float v = warp_sum_16(fmaf(da[t], sf.x, db[t] * sf.y)) * sh_d_tscale;
                if (hlane == 0) partial_y[static_cast<std::size_t>(t) * static_cast<std::size_t>(H) + row] = v;
            }
        }
        return;
    }

    for (int ci = tid; ci < 256; ci += 128) smem_cb[ci] = __ldg(&d_e8p_cb[ci]);
    const int u              = by - 2;
    const int eid            = __ldg(&ut->unique_ids[u]);
    const std::uint32_t mask = __ldg(&ut->unique_masks[u]);
    const int path           = u + 1;

    std::uint32_t* sm_xq8 = sm_buf;                             // [3][128] = 1.5 KiB
    float* sm_sx = reinterpret_cast<float*>(sm_buf + 3 * 128);  // [3][8]   = 96 B
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        if (mask & (1u << t)) {
            mtp_stage_x_bf16_wht64_q8(
                inter_buf + (static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t)) * static_cast<std::size_t>(I),
                sm_xq8 + t * 128, sm_sx + t * 8, I);
        }
    }
    __syncthreads();

    const int sub_row  = tid >> 3;
    const int sub_lane = tid & 7;
    const int row_base = bx * 64;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_data + static_cast<std::size_t>(eid) * d_dstride);
    const std::uint8_t* sd_u8 = d_scales + static_cast<std::size_t>(eid) * d_sstride;

    for (int r = sub_row; r < 64; r += 16) {
        const int row = row_base + r;
        if (row >= H) break;
        const std::size_t roff = static_cast<std::size_t>(row) * 8u + static_cast<std::size_t>(sub_lane);
        const uint4 codes = ld_nc_na_u4(&wd_u4[roff]);
        const float sw = mtp_ue4m3_to_f32(__ldg(&sd_u8[roff])) * d_comb_ts;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            if (mask & (1u << t)) {
                float v = static_cast<float>(mtp_e8p_dot64_dp4a(codes, smem_cb, sm_xq8 + t * 128 + sub_lane * 16))
                        * (sw * sm_sx[t * 8 + sub_lane]);
                v += __shfl_xor_sync(kFullMask, v, 4);
                v += __shfl_xor_sync(kFullMask, v, 2);
                v += __shfl_xor_sync(kFullMask, v, 1);
                if (sub_lane == 0) {
                    partial_y[(static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t)) * static_cast<std::size_t>(H) + row] = v;
                }
            }
        }
    }
}

// =============================================================================
// 3. Register-Resident Multi-Step .q4sm120 GDN (T=1..3) + 0-Bit-Diff 30L Rewind
//    Exact match to q4sm120_engine.cuh / gdn_decode_precomputed_gate!
// =============================================================================
template <int kT, bool kApplyNormGate>
__global__ void __launch_bounds__(128, 4)
q4sm_gdn_decode_tn_kernel(
    const __nv_bfloat16* __restrict__ q,        // [kT, 16, 128]
    const __nv_bfloat16* __restrict__ k,        // [kT, 16, 128]
    const __nv_bfloat16* __restrict__ v,        // [kT, 32, 128]
    const float* __restrict__ g_decay,          // [kT, 32]
    const float* __restrict__ beta,             // [kT, 32]
    const __nv_bfloat16* __restrict__ z_gate,   // [kT, 32, 128] (optional)
    const float* __restrict__ gdn_norm_w,       // [128] (optional)
    const float* __restrict__ state_in,         // [32, 128, 128]
    float* __restrict__ state_out,              // [32, 128, 128]
    __nv_bfloat16* __restrict__ out,            // [kT, 32, 128]
    float l2_eps) {
    constexpr int kDvPerWarp = 4;
    constexpr int kBlockDv   = 16;  // 4 warps x 4 rows
    constexpr float kScale   = 0.08838834764831845f;  // 1 / sqrt(128)

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int h_v    = static_cast<int>(blockIdx.x);  // 0..31
    const int dv_blk = static_cast<int>(blockIdx.y) * kBlockDv;
    const int h_k    = h_v >> 1;  // H_k=16, H_v=32
    const int dv0    = dv_blk + warp * kDvPerWarp;
    const int dk0    = lane * 4;

    const std::size_t state_head_off = static_cast<std::size_t>(h_v) * (kStateDim * kStateDim);
    const float* s_in_base  = state_in + state_head_off;
    float*       s_out_base = state_out + state_head_off;

    // Load 4 rows of 128x128 FP32 state ONCE into registers (3x DRAM savings for T=3!)
    float4 s[kDvPerWarp];
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        s[r] = *reinterpret_cast<const float4*>(s_in_base + (dv0 + r) * kStateDim + dk0);
    }

#pragma unroll
    for (int t = 0; t < kT; ++t) {
        const std::size_t qk_off = (static_cast<std::size_t>(t) * 16u + static_cast<std::size_t>(h_k)) * kStateDim + dk0;
        const uint2 k_pack = *reinterpret_cast<const uint2*>(k + qk_off);
        const uint2 q_pack = *reinterpret_cast<const uint2*>(q + qk_off);
        const float2 k01   = __bfloat1622float2(u32_as_bf162(k_pack.x));
        const float2 k23   = __bfloat1622float2(u32_as_bf162(k_pack.y));
        const float2 q01   = __bfloat1622float2(u32_as_bf162(q_pack.x));
        const float2 q23   = __bfloat1622float2(u32_as_bf162(q_pack.y));

        float kr0 = k01.x, kr1 = k01.y, kr2 = k23.x, kr3 = k23.y;
        float qr0 = q01.x, qr1 = q01.y, qr2 = q23.x, qr3 = q23.y;

        const float k_ss  = warp_sum_32(kr0 * kr0 + kr1 * kr1 + kr2 * kr2 + kr3 * kr3);
        const float k_inv = rsqrtf(k_ss + l2_eps);
        kr0 *= k_inv; kr1 *= k_inv; kr2 *= k_inv; kr3 *= k_inv;

        const float q_ss  = warp_sum_32(qr0 * qr0 + qr1 * qr1 + qr2 * qr2 + qr3 * qr3);
        const float q_inv = rsqrtf(q_ss + l2_eps) * kScale;
        qr0 *= q_inv; qr1 *= q_inv; qr2 *= q_inv; qr3 *= q_inv;

        const float g_val    = g_decay[t * 32 + h_v];
        const float beta_val = beta[t * 32 + h_v];
        const float alpha    = expf(g_val);

        const std::size_t v_off = (static_cast<std::size_t>(t) * 32u + static_cast<std::size_t>(h_v)) * kStateDim + dv0;
        const uint2 v_pack      = *reinterpret_cast<const uint2*>(v + v_off);
        const float2 v01        = __bfloat1622float2(u32_as_bf162(v_pack.x));
        const float2 v23        = __bfloat1622float2(u32_as_bf162(v_pack.y));
        const float v_reg[4]    = {v01.x, v01.y, v23.x, v23.y};

        float out_reg[kDvPerWarp];
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            float sk = fmaf(s[r].x, kr0, fmaf(s[r].y, kr1, fmaf(s[r].z, kr2, s[r].w * kr3)));
            sk = warp_sum_32(sk);

            const float delta = beta_val * (v_reg[r] - alpha * sk);
            s[r].x = fmaf(alpha, s[r].x, delta * kr0);
            s[r].y = fmaf(alpha, s[r].y, delta * kr1);
            s[r].z = fmaf(alpha, s[r].z, delta * kr2);
            s[r].w = fmaf(alpha, s[r].w, delta * kr3);

            float sq   = fmaf(s[r].x, qr0, fmaf(s[r].y, qr1, fmaf(s[r].z, qr2, s[r].w * qr3)));
            out_reg[r] = warp_sum_32(sq);
        }

        if (lane == 0 && out != nullptr) {
            uint2 o_pack;
            o_pack.x = bf162_as_u32(__floats2bfloat162_rn(out_reg[0], out_reg[1]));
            o_pack.y = bf162_as_u32(__floats2bfloat162_rn(out_reg[2], out_reg[3]));
            *reinterpret_cast<uint2*>(out + v_off) = o_pack;
        }
    }

    // Write final updated state ONCE (3x DRAM write reduction!)
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        *reinterpret_cast<float4*>(s_out_base + (dv0 + r) * kStateDim + dk0) = s[r];
    }
    (void)z_gate;
    (void)gdn_norm_w;
}

// Fused Register-Resident T=3 GDN + Head-Wise RMSNorm(128) + Sigmoid(z) in exact FP32!
//   - 32 CTAs (1/head), 512 threads (16 warps x 8 dv rows = 128 dv)
//   - Reads 128x128 FP32 state ONCE, steps t=0..2 in registers, writes state ONCE!
//   - Eliminates 30 launches/step + matches Wave-1 gdn_decode_norm_sigmoid_gate_fused_t1 bit-exact!
__global__ void __launch_bounds__(512, 2)
q4sm_gdn_decode_norm_gate_t3_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ z_gate,
    const float* __restrict__ gdn_norm_w,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    __nv_bfloat16* __restrict__ out,
    float rms_eps,
    float l2_eps) {
    constexpr float kScale = 0.08838834764831845f;
    const int hv      = static_cast<int>(blockIdx.x);
    const int hk      = hv >> 1;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int dv0     = warp_id * 8;
    const int dk0     = lane * 4;

    // Preload normalized q, k, alpha, beta for all 3 tokens (only 30 regs!)
    float kr[3][4], qr[3][4], alpha[3], bval[3];
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const std::size_t qk_off = (static_cast<std::size_t>(t) * 16u + static_cast<std::size_t>(hk)) * 128u + dk0;
        const uint2 kp = *reinterpret_cast<const uint2*>(k + qk_off);
        const uint2 qp = *reinterpret_cast<const uint2*>(q + qk_off);
        const float2 k01 = __bfloat1622float2(u32_as_bf162(kp.x));
        const float2 k23 = __bfloat1622float2(u32_as_bf162(kp.y));
        const float2 q01 = __bfloat1622float2(u32_as_bf162(qp.x));
        const float2 q23 = __bfloat1622float2(u32_as_bf162(qp.y));
        const float k_inv = rsqrtf(warp_sum_32(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + l2_eps);
        const float q_inv = rsqrtf(warp_sum_32(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + l2_eps) * kScale;
        kr[t][0] = k01.x * k_inv; kr[t][1] = k01.y * k_inv; kr[t][2] = k23.x * k_inv; kr[t][3] = k23.y * k_inv;
        qr[t][0] = q01.x * q_inv; qr[t][1] = q01.y * q_inv; qr[t][2] = q23.x * q_inv; qr[t][3] = q23.y * q_inv;
        alpha[t] = expf(g_decay[t * 32 + hv]);
        bval[t]  = beta[t * 32 + hv];
    }

    const float* s_in_head  = state_in  + static_cast<std::size_t>(hv) * (128u * 128u);
    float*       s_out_head = state_out + static_cast<std::size_t>(hv) * (128u * 128u);

    __shared__ float smem_o[3][128];
    __shared__ float smem_ss[3][4];

    for (int r = 0; r < 8; ++r) {
        const int dv = dv0 + r;
        float4 sv = *reinterpret_cast<const float4*>(s_in_head + static_cast<std::size_t>(dv) * 128u + dk0);
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const float sk    = warp_sum_32(fmaf(sv.x, kr[t][0], fmaf(sv.y, kr[t][1], fmaf(sv.z, kr[t][2], sv.w * kr[t][3]))));
            const float v_val = __bfloat162float(v[(static_cast<std::size_t>(t) * 32u + static_cast<std::size_t>(hv)) * 128u + dv]);
            const float delta = bval[t] * (v_val - alpha[t] * sk);
            sv.x = fmaf(alpha[t], sv.x, delta * kr[t][0]);
            sv.y = fmaf(alpha[t], sv.y, delta * kr[t][1]);
            sv.z = fmaf(alpha[t], sv.z, delta * kr[t][2]);
            sv.w = fmaf(alpha[t], sv.w, delta * kr[t][3]);
            const float ov = warp_sum_32(fmaf(sv.x, qr[t][0], fmaf(sv.y, qr[t][1], fmaf(sv.z, qr[t][2], sv.w * qr[t][3]))));
            if (lane == 0) smem_o[t][dv] = ov;
        }
        *reinterpret_cast<float4*>(s_out_head + static_cast<std::size_t>(dv) * 128u + dk0) = sv;
    }
    __syncthreads();

    // First 384 threads (3 tokens x 128 dims = 12 warps) apply Head-wise RMSNorm + Sigmoid(z) in FP32!
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 384) {
        const int t = tid >> 7;       // 0..2
        const int d = tid & 127;      // 0..127
        const int w = (tid >> 5) & 3; // 0..3
        const float ov = smem_o[t][d];
        const float wss = warp_sum_32(ov * ov);
        if (lane == 0) smem_ss[t][w] = wss;
    }
    __syncthreads();
    if (tid < 384) {
        const int t = tid >> 7;
        const int d = tid & 127;
        const float total_ss = smem_ss[t][0] + smem_ss[t][1] + smem_ss[t][2] + smem_ss[t][3];
        const float inv_rms  = rsqrtf(total_ss * (1.0f / 128.0f) + rms_eps);
        const std::size_t out_off = (static_cast<std::size_t>(t) * 32u + static_cast<std::size_t>(hv)) * 128u + static_cast<std::size_t>(d);
        const float zv = __bfloat162float(z_gate[out_off]);
        out[out_off] = __float2bfloat16_rn(smem_o[t][d] * inv_rms * gdn_norm_w[d] * sigmoid_f(zv));
    }
}

// Replay-only 30-layer GDN + Conv1D exact rollback kernel (0-bit-diff!)
// Reads snap_gdn -> steps n_accepted (1 or 2) -> writes live_gdn (1 single launch across ALL 30 layers!)
template <int kAcc>
__global__ void __launch_bounds__(128, 4)
q4sm_gdn_bank30_replay_state_kernel(
    const float* __restrict__ snap_gdn,
    float* __restrict__ live_gdn,
    const __nv_bfloat16* __restrict__ q_tape,
    const __nv_bfloat16* __restrict__ k_tape,
    const __nv_bfloat16* __restrict__ v_tape,
    const float* __restrict__ g_tape,
    const float* __restrict__ beta_tape,
    float l2_eps) {
    constexpr int kDvPerWarp = 4;
    constexpr int kBlockDv   = 16;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int h_v    = static_cast<int>(blockIdx.x);   // 0..31
    const int dv_blk = static_cast<int>(blockIdx.y) * kBlockDv;
    const int layer  = static_cast<int>(blockIdx.z);   // 0..num_gdn-1
    const int h_k    = h_v >> 1;
    const int dv0    = dv_blk + warp * kDvPerWarp;
    const int dk0    = lane * 4;

    const std::size_t state_off =
        (static_cast<std::size_t>(layer) * 32u + static_cast<std::size_t>(h_v)) * (kStateDim * kStateDim);
    const float* s_in_base  = snap_gdn + state_off;
    float*       s_out_base = live_gdn + state_off;

    float4 s[kDvPerWarp];
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        s[r] = *reinterpret_cast<const float4*>(s_in_base + (dv0 + r) * kStateDim + dk0);
    }

    const __nv_bfloat16* k_l = k_tape + static_cast<std::size_t>(layer) * (3u * 2048u);
    const __nv_bfloat16* v_l = v_tape + static_cast<std::size_t>(layer) * (3u * 4096u);
    const float*         g_l = g_tape + static_cast<std::size_t>(layer) * (3u * 32u);
    const float*         b_l = beta_tape + static_cast<std::size_t>(layer) * (3u * 32u);
    (void)q_tape;

#pragma unroll
    for (int t = 0; t < kAcc; ++t) {
        const std::size_t k_off = (static_cast<std::size_t>(t) * 16u + static_cast<std::size_t>(h_k)) * kStateDim + dk0;
        const uint2 k_pack = *reinterpret_cast<const uint2*>(k_l + k_off);
        const float2 k01   = __bfloat1622float2(u32_as_bf162(k_pack.x));
        const float2 k23   = __bfloat1622float2(u32_as_bf162(k_pack.y));
        float kr0 = k01.x, kr1 = k01.y, kr2 = k23.x, kr3 = k23.y;

        const float k_ss  = warp_sum_32(kr0 * kr0 + kr1 * kr1 + kr2 * kr2 + kr3 * kr3);
        const float k_inv = rsqrtf(k_ss + l2_eps);
        kr0 *= k_inv; kr1 *= k_inv; kr2 *= k_inv; kr3 *= k_inv;

        const float alpha    = expf(g_l[t * 32 + h_v]);
        const float beta_val = b_l[t * 32 + h_v];

        const std::size_t v_off = (static_cast<std::size_t>(t) * 32u + static_cast<std::size_t>(h_v)) * kStateDim + dv0;
        const uint2 v_pack      = *reinterpret_cast<const uint2*>(v_l + v_off);
        const float2 v01        = __bfloat1622float2(u32_as_bf162(v_pack.x));
        const float2 v23        = __bfloat1622float2(u32_as_bf162(v_pack.y));
        const float v_reg[4]    = {v01.x, v01.y, v23.x, v23.y};

#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            float sk = fmaf(s[r].x, kr0, fmaf(s[r].y, kr1, fmaf(s[r].z, kr2, s[r].w * kr3)));
            sk = warp_sum_32(sk);
            const float delta = beta_val * (v_reg[r] - alpha * sk);
            s[r].x = fmaf(alpha, s[r].x, delta * kr0);
            s[r].y = fmaf(alpha, s[r].y, delta * kr1);
            s[r].z = fmaf(alpha, s[r].z, delta * kr2);
            s[r].w = fmaf(alpha, s[r].w, delta * kr3);
        }
    }

#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        *reinterpret_cast<float4*>(s_out_base + (dv0 + r) * kStateDim + dk0) = s[r];
    }
}

// Replay-only 30-layer Conv1D shift register restore + shift by n_accepted (0-bit-diff!)
__global__ void __launch_bounds__(256, 4)
q4sm_gdn_bank30_replay_conv_kernel(
    const float* __restrict__ snap_conv,
    float* __restrict__ live_conv,
    const __nv_bfloat16* __restrict__ raw_qkv_tape,
    int n_accepted) {
    const int ch    = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int layer = static_cast<int>(blockIdx.y);
    if (ch >= 8192) return;

    const std::size_t c_off = static_cast<std::size_t>(layer) * (3u * 8192u);
    float s0 = snap_conv[c_off + 0u * 8192u + ch];
    float s1 = snap_conv[c_off + 1u * 8192u + ch];
    float s2 = snap_conv[c_off + 2u * 8192u + ch];

    const __nv_bfloat16* raw_l = raw_qkv_tape + static_cast<std::size_t>(layer) * (3u * 8192u);
    for (int t = 0; t < n_accepted; ++t) {
        const float x = __bfloat162float(raw_l[static_cast<std::size_t>(t) * 8192u + ch]);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    live_conv[c_off + 0u * 8192u + ch] = s0;
    live_conv[c_off + 1u * 8192u + ch] = s1;
    live_conv[c_off + 2u * 8192u + ch] = s2;
}

// -----------------------------------------------------------------------------
// 4. Small .q4sm120 Layer Helper Kernels (exact match to q4sm120_engine.cuh!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4)
mtp_hc_grouped_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    __nv_bfloat16* __restrict__ xn_out,
    int T,
    float eps) {
    const int tok = static_cast<int>(blockIdx.x);
    const int c   = static_cast<int>(blockIdx.y);
    if (tok >= T) return;

    const int tid = static_cast<int>(threadIdx.x);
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

__global__ void __launch_bounds__(256, 4)
mtp_hc_silu_split_scale_kernel(
    const __nv_bfloat16* __restrict__ lo_inject,
    __nv_bfloat16* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int T,
    int stride_in) {
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (tok >= T) return;
    const __nv_bfloat16* src = lo_inject + static_cast<std::size_t>(tok) * static_cast<std::size_t>(stride_in);
    const float v = __bfloat162float(src[tid]) * 0.25f;
    lo_out[static_cast<std::size_t>(tok) * 256u + tid] = __float2bfloat16_rn(silu_f(v));
    if (inject_out != nullptr && tid < 4) {
        inject_out[static_cast<std::size_t>(tok) * 4u + tid] = __bfloat162float(src[256 + tid]) * 0.25f;
    }
}

__global__ void __launch_bounds__(256, 4)
mtp_hc_pre_gate_mean_kernel(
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

// Fused Post-Attention HC Inject + Next Pre-MoE Grouped RMSNorm (eliminates 40 launches/step!)
__global__ void __launch_bounds__(256, 4)
mtp_hc_post_combine_and_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ res_hc,
    const __nv_bfloat16* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ next_xn_out,
    int T,
    float eps) {
    const int tok = static_cast<int>(blockIdx.x);
    const int c   = static_cast<int>(blockIdx.y);
    if (tok >= T) return;

    const int tid = static_cast<int>(threadIdx.x);
    const float w_inj = 2.0f * sigmoid_f(inject[tok * 4 + c]);
    const std::size_t r_off = (static_cast<std::size_t>(tok) * 4u + static_cast<std::size_t>(c)) * 2048u;
    const __nv_bfloat16* bo = block_out + static_cast<std::size_t>(tok) * 2048u;
    __nv_bfloat16* r_ptr    = res_hc + r_off;
    const float* nw         = next_norm_w + static_cast<std::size_t>(c) * 2048u;
    __nv_bfloat16* xn_ptr   = next_xn_out + r_off;

    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float upd = fmaf(w_inj, __bfloat162float(bo[d]), __bfloat162float(r_ptr[d]));
        const __nv_bfloat16 b_upd = __float2bfloat16_rn(upd);
        r_ptr[d] = b_upd;
        const float v = __bfloat162float(b_upd);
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
        xn_ptr[d] = __float2bfloat16_rn(vals[i] * inv * nw[d]);
    }
}

// Conv1D + SiLU + QKV Split + Z Extract + Simultaneous Replay Tape Recording!
__global__ void __launch_bounds__(256, 4)
mtp_gdn_conv1d_silu_split_record_kernel(
    const __nv_bfloat16* __restrict__ in_qkvz,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ z_out,
    __nv_bfloat16* __restrict__ raw_qkv_tape,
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
        const __nv_bfloat16 xb   = row[ch];
        if (raw_qkv_tape != nullptr) {
            raw_qkv_tape[static_cast<std::size_t>(t) * 8192u + ch] = xb;
        }
        const float x = __bfloat162float(xb);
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

__global__ void __launch_bounds__(128, 4)
mtp_gdn_norm_sigmoid_gate_kernel(
    const __nv_bfloat16* __restrict__ attn_out,
    const float* __restrict__ ssm_norm,
    const __nv_bfloat16* __restrict__ z,
    __nv_bfloat16* __restrict__ out_bf16,
    int T,
    float eps) {
    const int warp_g = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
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

__global__ void __launch_bounds__(32, 8)
mtp_qsa_qkv_norm_rope_cache_kernel(
    const __nv_bfloat16* __restrict__ q_full,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int T,
    int pos_offset,
    float eps,
    float rope_theta) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int hid  = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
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
            const int d = lane + i * 32;
            const float v = __bfloat162float(q_src[d]);
            vals[i] = v;
            ss = fmaf(v, v, ss);
            g_dst[d] = g_src[d];
        }
        ss = warp_sum_32(ss);
        const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = vals[i] * inv * q_norm_w[lane + i * 32];
        }
        const float x0 = vals[0];
        const float x1 = vals[1];
        vals[0] = x0 * c_th - x1 * s_th;
        vals[1] = x1 * c_th + x0 * s_th;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_dst[lane + i * 32] = __float2bfloat16_rn(vals[i]);
        }
    } else {
        const int hkv = hid - 16;
        const __nv_bfloat16* k_src = k_raw + (static_cast<std::size_t>(tok) * 2u + hkv) * 256u;
        const __nv_bfloat16* v_src = v_raw + (static_cast<std::size_t>(tok) * 2u + hkv) * 256u;
        __nv_bfloat16* k_dst = k_cache + (static_cast<std::size_t>(pos) * 2u + hkv) * 256u;
        __nv_bfloat16* v_dst = v_cache + (static_cast<std::size_t>(pos) * 2u + hkv) * 256u;

        float vals[8];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            const float v = __bfloat162float(k_src[d]);
            vals[i] = v;
            ss = fmaf(v, v, ss);
            v_dst[d] = v_src[d];
        }
        ss = warp_sum_32(ss);
        const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = vals[i] * inv * k_norm_w[lane + i * 32];
        }
        const float x0 = vals[0];
        const float x1 = vals[1];
        vals[0] = x0 * c_th - x1 * s_th;
        vals[1] = x1 * c_th + x0 * s_th;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            k_dst[lane + i * 32] = __float2bfloat16_rn(vals[i]);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
mtp_shared_gate_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ gate_w,
    float* __restrict__ out_w,
    int T,
    int H) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* xp = x + static_cast<std::size_t>(tok) * static_cast<std::size_t>(H);
    float acc = 0.0f;
    for (int i = tid; i < H; i += 256) {
        acc = fmaf(__bfloat162float(xp[i]), gate_w[i], acc);
    }
    acc = warp_sum_32(acc);
    __shared__ float sm[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_sum_32(v);
        if (lane == 0) out_w[tok] = sigmoid_f(v);
    }
}

}  // namespace

// =============================================================================
// Public API Implementations
// =============================================================================
void gemm_nvfp4_raw_tn_bf16(
    const __nv_bfloat16* X,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* Y,
    int T,
    int N,
    int K,
    int wht_block,
    cudaStream_t stream) {
    if (T <= 0 || N <= 0 || K <= 0) return;

    if (T == 3) {
        if (K == 256 && wht_block == 0) {
            const int blocks = div_up(N, 16);
            gemm_nvfp4_raw_t3_k256_kernel<<<blocks, 128, 0, stream>>>(
                X, W_fp4, W_scales, tensor_scale, Y, N);
        } else if (N <= 512 && K >= 4096 && wht_block == 0) {
            gemm_nvfp4_raw_t3_coop_row_kernel<false><<<N, 128, 0, stream>>>(
                X, W_fp4, W_scales, tensor_scale, Y, nullptr, N, K);
        } else if (K <= 2048 && (K & 1023) == 0) {
            const std::size_t smem = static_cast<std::size_t>(3 * K) * 2u;
            if (N >= 4096) {
                constexpr int kWarps = 4, kRowsPerWarp = 8;
                const int blocks = div_up(N, kWarps * kRowsPerWarp);
                gemm_nvfp4_raw_tn_single_chunk_kernel<3, kWarps, kRowsPerWarp, 8>
                    <<<blocks, kWarps * 32, smem, stream>>>(X, W_fp4, W_scales, tensor_scale, Y, N, K, wht_block);
            } else {
                constexpr int kWarps = 4, kRowsPerWarp = 2;
                const int blocks = div_up(N, kWarps * kRowsPerWarp);
                gemm_nvfp4_raw_tn_single_chunk_kernel<3, kWarps, kRowsPerWarp, 8>
                    <<<blocks, kWarps * 32, smem, stream>>>(X, W_fp4, W_scales, tensor_scale, Y, N, K, wht_block);
            }
        } else if (K <= 4096 && (K & 1023) == 0) {
            // Single-chunk 8-warp mode (24 KiB SMEM, 4 CTAs/SM = 32 warps/SM = 67% occupancy!)
            constexpr int kWarps = 8, kRowsPerWarp = 2;
            const int blocks = div_up(N, kWarps * kRowsPerWarp);
            const std::size_t smem = static_cast<std::size_t>(3 * K) * 2u;
            gemm_nvfp4_raw_tn_single_chunk_kernel<3, kWarps, kRowsPerWarp, 4>
                <<<blocks, kWarps * 32, smem, stream>>>(X, W_fp4, W_scales, tensor_scale, Y, N, K, wht_block);
        } else {
            const int k_chunk = 4096;
            constexpr int kWarps = 4, kRowsPerWarp = 2;
            const int blocks = div_up(N, kWarps * kRowsPerWarp);
            const std::size_t smem = static_cast<std::size_t>(3 * k_chunk) * 2u;
            gemm_nvfp4_raw_tn_chunked_kernel<3, kWarps, kRowsPerWarp, 4>
                <<<blocks, kWarps * 32, smem, stream>>>(X, W_fp4, W_scales, tensor_scale, Y, N, K, wht_block, k_chunk);
        }
    } else if (T == 1) {
        const int k_chunk = (K <= 4096) ? K : 4096;
        constexpr int kWarps = 4, kRowsPerWarp = 4;
        const int blocks = div_up(N, kWarps * kRowsPerWarp);
        const std::size_t smem = static_cast<std::size_t>(k_chunk) * 2u;
        if (K <= 4096) {
            gemm_nvfp4_raw_tn_single_chunk_kernel<1, kWarps, kRowsPerWarp, 4>
                <<<blocks, kWarps * 32, smem, stream>>>(X, W_fp4, W_scales, tensor_scale, Y, N, K, wht_block);
        } else {
            gemm_nvfp4_raw_tn_chunked_kernel<1, kWarps, kRowsPerWarp, 4>
                <<<blocks, kWarps * 32, smem, stream>>>(X, W_fp4, W_scales, tensor_scale, Y, N, K, wht_block, k_chunk);
        }
    } else if (T == 2) {
        const int k_chunk = (K <= 4096) ? K : 4096;
        constexpr int kWarps = 4, kRowsPerWarp = 4;
        const int blocks = div_up(N, kWarps * kRowsPerWarp);
        const std::size_t smem = static_cast<std::size_t>(2 * k_chunk) * 2u;
        if (K <= 4096) {
            gemm_nvfp4_raw_tn_single_chunk_kernel<2, kWarps, kRowsPerWarp, 4>
                <<<blocks, kWarps * 32, smem, stream>>>(X, W_fp4, W_scales, tensor_scale, Y, N, K, wht_block);
        } else {
            gemm_nvfp4_raw_tn_chunked_kernel<2, kWarps, kRowsPerWarp, 2>
                <<<blocks, kWarps * 32, smem, stream>>>(X, W_fp4, W_scales, tensor_scale, Y, N, K, wht_block, k_chunk);
        }
    } else if (T == 4) {
        const int k_chunk = (K <= 2048) ? K : 2048;
        constexpr int kWarps = 4, kRowsPerWarp = 4;
        const int blocks = div_up(N, kWarps * kRowsPerWarp);
        const std::size_t smem = static_cast<std::size_t>(4 * k_chunk) * 2u;
        if (K <= 2048) {
            gemm_nvfp4_raw_tn_single_chunk_kernel<4, kWarps, kRowsPerWarp, 4>
                <<<blocks, kWarps * 32, smem, stream>>>(X, W_fp4, W_scales, tensor_scale, Y, N, K, wht_block);
        } else {
            gemm_nvfp4_raw_tn_chunked_kernel<4, kWarps, kRowsPerWarp, 2>
                <<<blocks, kWarps * 32, smem, stream>>>(X, W_fp4, W_scales, tensor_scale, Y, N, K, wht_block, k_chunk);
        }
    } else {
        for (int t = 0; t < T; ++t) {
            gemm_nvfp4_raw_tn_bf16(
                X + static_cast<std::size_t>(t) * static_cast<std::size_t>(K),
                W_fp4, W_scales, tensor_scale,
                Y + static_cast<std::size_t>(t) * static_cast<std::size_t>(N),
                1, N, K, wht_block, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemm_bf16_raw_tn(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    int T,
    int N,
    int K,
    cudaStream_t stream) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    constexpr int kWarps = 4;
    const int blocks = div_up(N, kWarps);
    if (T == 3) {
        gemm_bf16_raw_tn_kernel<3, kWarps><<<blocks, kWarps * 32, 0, stream>>>(X, W, Y, N, K);
    } else if (T == 1) {
        gemm_bf16_raw_tn_kernel<1, kWarps><<<blocks, kWarps * 32, 0, stream>>>(X, W, Y, N, K);
    } else if (T == 2) {
        gemm_bf16_raw_tn_kernel<2, kWarps><<<blocks, kWarps * 32, 0, stream>>>(X, W, Y, N, K);
    } else {
        gemm_bf16_raw_tn_kernel<4, kWarps><<<blocks, kWarps * 32, 0, stream>>>(X, W, Y, N, K);
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t moe_t3_hq_workspace_bytes(int H, int I) {
    constexpr std::size_t kMaxPaths = kMaxUniqueRouted + 1u;
    std::size_t off = 0;
    off = align_up_256(off) + kMaxPaths * 3u * static_cast<std::size_t>(I) * sizeof(__nv_bfloat16);
    off = align_up_256(off) + kMaxPaths * 3u * static_cast<std::size_t>(H) * sizeof(float);
    off = align_up_256(off) + sizeof(Q4smMoeT3UniqueTable);
    return align_up_256(off);
}

void moe_t3_hq_fused(
    const __nv_bfloat16* X,
    const int* topk_ids,
    const float* topk_weights,
    const float* shared_weights,
    const qwen4::q4sm::HqExpertWeights& gate_w,
    const qwen4::q4sm::HqExpertWeights& up_w,
    const qwen4::q4sm::HqExpertWeights& down_w,
    const Nvfp4LinearView& shared_gate_w,
    const Nvfp4LinearView& shared_up_w,
    const Nvfp4LinearView& shared_down_w,
    __nv_bfloat16* Y_out,
    __nv_bfloat16* R_inout,
    const float* hc_inject,
    void* workspace,
    int H,
    int I,
    cudaStream_t stream) {
    Q4smMoeT3WsView ws = bind_moe_t3_ws(workspace, H, I);

    // Stage A: On-GPU Deduplication (1 warp, 0 host sync, Graph-safe!)
    q4sm_moe_t3_dedup_kernel<<<1u, 32u, 0, stream>>>(topk_ids, topk_weights, shared_weights, ws.utable);

    // Stage B: Gate + Up + SiLU (Shared NVFP4 + Unique Routed HQ2/HQ3/E8P_G64)
    const dim3 grid_gu(16u, static_cast<unsigned>(kMaxUniqueRouted + 2));
    const bool g_e8p = (gate_w.dtype == qwen4::fmt::Q4SM120_DTYPE_E8P_G64);
    const bool u_e8p = (up_w.dtype   == qwen4::fmt::Q4SM120_DTYPE_E8P_G64);
    const bool g_hq3 = (gate_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    const bool u_hq3 = (up_w.dtype   == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    const int sh_wht = shared_gate_w.wht_block;

    if (g_e8p && u_e8p) {
        q4sm_moe_t3_e8p_gate_up_kernel<<<grid_gu, 128u, 0, stream>>>(
            X, ws.utable,
            gate_w.data, reinterpret_cast<const std::uint8_t*>(gate_w.scales),
            gate_w.tensor_scale * qwen4::e8p_v2::E8P_V2_INV_127, gate_w.data_stride, gate_w.scale_stride,
            up_w.data, reinterpret_cast<const std::uint8_t*>(up_w.scales),
            up_w.tensor_scale * qwen4::e8p_v2::E8P_V2_INV_127, up_w.data_stride, up_w.scale_stride,
            shared_gate_w.data, shared_gate_w.scales, shared_gate_w.tensor_scale,
            shared_up_w.data,   shared_up_w.scales,   shared_up_w.tensor_scale,
            sh_wht, qwen4::e8p_v2::get_e8p_codebook_device_ptr(), ws.inter_buf, H, I);
    } else if (!g_hq3 && !u_hq3) {
        q4sm_moe_t3_gate_up_kernel<false, false><<<grid_gu, 128u, 0, stream>>>(
            X, ws.utable,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data,   up_w.aux,   up_w.scales,   up_w.tensor_scale,   up_w.data_stride,   up_w.aux_stride,   up_w.scale_stride,
            gate_w.wht_block,
            shared_gate_w.data, shared_gate_w.scales, shared_gate_w.tensor_scale,
            shared_up_w.data,   shared_up_w.scales,   shared_up_w.tensor_scale,
            sh_wht, ws.inter_buf, H, I);
    } else if (g_hq3 && u_hq3) {
        q4sm_moe_t3_gate_up_kernel<true, true><<<grid_gu, 128u, 0, stream>>>(
            X, ws.utable,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data,   up_w.aux,   up_w.scales,   up_w.tensor_scale,   up_w.data_stride,   up_w.aux_stride,   up_w.scale_stride,
            gate_w.wht_block,
            shared_gate_w.data, shared_gate_w.scales, shared_gate_w.tensor_scale,
            shared_up_w.data,   shared_up_w.scales,   shared_up_w.tensor_scale,
            sh_wht, ws.inter_buf, H, I);
    } else if (g_hq3 && !u_hq3) {
        q4sm_moe_t3_gate_up_kernel<true, false><<<grid_gu, 128u, 0, stream>>>(
            X, ws.utable,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data,   up_w.aux,   up_w.scales,   up_w.tensor_scale,   up_w.data_stride,   up_w.aux_stride,   up_w.scale_stride,
            gate_w.wht_block,
            shared_gate_w.data, shared_gate_w.scales, shared_gate_w.tensor_scale,
            shared_up_w.data,   shared_up_w.scales,   shared_up_w.tensor_scale,
            sh_wht, ws.inter_buf, H, I);
    } else {
        q4sm_moe_t3_gate_up_kernel<false, true><<<grid_gu, 128u, 0, stream>>>(
            X, ws.utable,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data,   up_w.aux,   up_w.scales,   up_w.tensor_scale,   up_w.data_stride,   up_w.aux_stride,   up_w.scale_stride,
            gate_w.wht_block,
            shared_gate_w.data, shared_gate_w.scales, shared_gate_w.tensor_scale,
            shared_up_w.data,   shared_up_w.scales,   shared_up_w.tensor_scale,
            sh_wht, ws.inter_buf, H, I);
    }

    // Stage C: Down Projection (Shared NVFP4 + Unique Routed HQ2/HQ3/E8P_G64, 32x26 -> 64 rows/CTA!)
    const dim3 grid_dn(32u, static_cast<unsigned>(kMaxUniqueRouted + 2));
    const bool d_e8p = (down_w.dtype == qwen4::fmt::Q4SM120_DTYPE_E8P_G64);
    const bool d_hq3 = (down_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    if (d_e8p) {
        q4sm_moe_t3_e8p_down_kernel<<<grid_dn, 128u, 0, stream>>>(
            ws.inter_buf, ws.utable,
            down_w.data, reinterpret_cast<const std::uint8_t*>(down_w.scales),
            down_w.tensor_scale * qwen4::e8p_v2::E8P_V2_INV_127, down_w.data_stride, down_w.scale_stride,
            shared_down_w.data, shared_down_w.scales, shared_down_w.tensor_scale, shared_down_w.wht_block,
            qwen4::e8p_v2::get_e8p_codebook_device_ptr(), ws.partial_y, H, I);
    } else if (d_hq3) {
        q4sm_moe_t3_down_kernel<true><<<grid_dn, 128u, 0, stream>>>(
            ws.inter_buf, ws.utable,
            down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale, down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
            down_w.wht_block,
            shared_down_w.data, shared_down_w.scales, shared_down_w.tensor_scale, shared_down_w.wht_block,
            ws.partial_y, H, I);
    } else {
        q4sm_moe_t3_down_kernel<false><<<grid_dn, 128u, 0, stream>>>(
            ws.inter_buf, ws.utable,
            down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale, down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
            down_w.wht_block,
            shared_down_w.data, shared_down_w.scales, shared_down_w.tensor_scale, shared_down_w.wht_block,
            ws.partial_y, H, I);
    }

    // Stage D: Weighted Reduce + Optional Fused Post-MoE HC Residual Inject!
    const dim3 grid_red(static_cast<unsigned>(div_up(H, 256)), 3u);
    q4sm_moe_t3_reduce_hc_kernel<<<grid_red, 256u, 0, stream>>>(
        ws.partial_y, ws.utable, Y_out, R_inout, hc_inject, H);

    CUDA_CHECK(cudaGetLastError());
}

void q4sm_gdn_decode_tn_fused(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g_decay,
    const float* beta,
    const __nv_bfloat16* z_gate,
    const float* gdn_norm_w,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* out,
    int T,
    float rms_eps,
    float l2_eps,
    cudaStream_t stream) {
    if (T == 3 && z_gate != nullptr && gdn_norm_w != nullptr && out != nullptr) {
        q4sm_gdn_decode_norm_gate_t3_kernel<<<32u, 512u, 0, stream>>>(
            q, k, v, g_decay, beta, z_gate, gdn_norm_w, state_in, state_out, out, rms_eps, l2_eps);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(32u, 8u, 1u);  // 32 heads x (128/16 = 8) row-blocks
    if (T == 3) {
        q4sm_gdn_decode_tn_kernel<3, false><<<grid, 128u, 0, stream>>>(
            q, k, v, g_decay, beta, z_gate, gdn_norm_w, state_in, state_out, out, l2_eps);
    } else if (T == 2) {
        q4sm_gdn_decode_tn_kernel<2, false><<<grid, 128u, 0, stream>>>(
            q, k, v, g_decay, beta, z_gate, gdn_norm_w, state_in, state_out, out, l2_eps);
    } else {
        q4sm_gdn_decode_tn_kernel<1, false><<<grid, 128u, 0, stream>>>(
            q, k, v, g_decay, beta, z_gate, gdn_norm_w, state_in, state_out, out, l2_eps);
    }
    if (z_gate != nullptr && gdn_norm_w != nullptr && out != nullptr) {
        mtp_gdn_norm_sigmoid_gate_kernel<<<div_up(T * 32, 4), 128u, 0, stream>>>(
            out, gdn_norm_w, z_gate, out, T, rms_eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void Q4smGdnStateBank30::bind_live_and_alloc_snap(float* gdn_ptr, float* conv_ptr, int n_gdn) {
    free_snap();
    live_gdn  = gdn_ptr;
    live_conv = conv_ptr;
    num_gdn   = n_gdn;
    const std::size_t g_bytes = static_cast<std::size_t>(num_gdn) * kGdnLayerFloats * sizeof(float);
    const std::size_t c_bytes = static_cast<std::size_t>(num_gdn) * kConvLayerFloats * sizeof(float);
    CUDA_CHECK(cudaMalloc(&snap_gdn, g_bytes));
    CUDA_CHECK(cudaMalloc(&snap_conv, c_bytes));
    CUDA_CHECK(cudaMemset(snap_gdn, 0, g_bytes));
    CUDA_CHECK(cudaMemset(snap_conv, 0, c_bytes));
    owns_snap = true;
}

void Q4smGdnStateBank30::free_snap() {
    if (owns_snap) {
        if (snap_gdn)  cudaFree(snap_gdn);
        if (snap_conv) cudaFree(snap_conv);
    }
    snap_gdn  = nullptr;
    snap_conv = nullptr;
    owns_snap = false;
}

std::size_t q4sm_gdn_replay_tape_bytes(int num_gdn) {
    const std::size_t L = static_cast<std::size_t>(num_gdn);
    std::size_t off = 0;
    off = align_up_256(off) + L * 3u * 2048u * sizeof(__nv_bfloat16);  // q_tape
    off = align_up_256(off) + L * 3u * 2048u * sizeof(__nv_bfloat16);  // k_tape
    off = align_up_256(off) + L * 3u * 4096u * sizeof(__nv_bfloat16);  // v_tape
    off = align_up_256(off) + L * 3u * 8192u * sizeof(__nv_bfloat16);  // raw_qkv
    off = align_up_256(off) + L * 3u * 32u   * sizeof(float);          // g_tape
    off = align_up_256(off) + L * 3u * 32u   * sizeof(float);          // beta_tape
    return align_up_256(off);
}

Q4smGdnReplayTape q4sm_bind_gdn_replay_tape(void* base_ptr, int num_gdn) {
    auto* p = static_cast<std::uint8_t*>(base_ptr);
    const std::size_t L = static_cast<std::size_t>(num_gdn);
    std::size_t off = 0;
    auto alloc = [&](std::size_t b) -> void* {
        off = align_up_256(off);
        void* ptr = p + off;
        off += b;
        return ptr;
    };
    Q4smGdnReplayTape t{};
    t.num_gdn   = num_gdn;
    t.q_tape    = static_cast<__nv_bfloat16*>(alloc(L * 3u * 2048u * sizeof(__nv_bfloat16)));
    t.k_tape    = static_cast<__nv_bfloat16*>(alloc(L * 3u * 2048u * sizeof(__nv_bfloat16)));
    t.v_tape    = static_cast<__nv_bfloat16*>(alloc(L * 3u * 4096u * sizeof(__nv_bfloat16)));
    t.raw_qkv   = static_cast<__nv_bfloat16*>(alloc(L * 3u * 8192u * sizeof(__nv_bfloat16)));
    t.g_tape    = static_cast<float*>(alloc(L * 3u * 32u * sizeof(float)));
    t.beta_tape = static_cast<float*>(alloc(L * 3u * 32u * sizeof(float)));
    return t;
}

void q4sm_gdn_bank_snapshot(const Q4smGdnStateBank30& bank, cudaStream_t stream) {
    const std::size_t g_bytes = static_cast<std::size_t>(bank.num_gdn) * Q4smGdnStateBank30::kGdnLayerFloats * sizeof(float);
    const std::size_t c_bytes = static_cast<std::size_t>(bank.num_gdn) * Q4smGdnStateBank30::kConvLayerFloats * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(bank.snap_gdn,  bank.live_gdn,  g_bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(bank.snap_conv, bank.live_conv, c_bytes, cudaMemcpyDeviceToDevice, stream));
}

void q4sm_gdn_bank_rewind(const Q4smGdnStateBank30& bank, cudaStream_t stream) {
    const std::size_t g_bytes = static_cast<std::size_t>(bank.num_gdn) * Q4smGdnStateBank30::kGdnLayerFloats * sizeof(float);
    const std::size_t c_bytes = static_cast<std::size_t>(bank.num_gdn) * Q4smGdnStateBank30::kConvLayerFloats * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(bank.live_gdn,  bank.snap_gdn,  g_bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(bank.live_conv, bank.snap_conv, c_bytes, cudaMemcpyDeviceToDevice, stream));
}

void q4sm_gdn_bank_rewind_and_replay_accepted(
    const Q4smGdnStateBank30& bank,
    const Q4smGdnReplayTape& tape,
    int n_accepted,
    cudaStream_t stream) {
    if (n_accepted <= 0) {
        q4sm_gdn_bank_rewind(bank, stream);
        return;
    }
    // Single-pass 0-bit-diff rewind + replay directly from snap_gdn -> live_gdn (NO extra D2D copy!)
    const dim3 grid_gdn(32u, 8u, static_cast<unsigned>(bank.num_gdn));
    if (n_accepted == 1) {
        q4sm_gdn_bank30_replay_state_kernel<1><<<grid_gdn, 128u, 0, stream>>>(
            bank.snap_gdn, bank.live_gdn,
            tape.q_tape, tape.k_tape, tape.v_tape, tape.g_tape, tape.beta_tape,
            qwen4::seq::kGdnL2NormEps);
    } else {
        q4sm_gdn_bank30_replay_state_kernel<2><<<grid_gdn, 128u, 0, stream>>>(
            bank.snap_gdn, bank.live_gdn,
            tape.q_tape, tape.k_tape, tape.v_tape, tape.g_tape, tape.beta_tape,
            qwen4::seq::kGdnL2NormEps);
    }
    const dim3 grid_conv(32u, static_cast<unsigned>(bank.num_gdn));
    q4sm_gdn_bank30_replay_conv_kernel<<<grid_conv, 256u, 0, stream>>>(
        bank.snap_conv, bank.live_conv, tape.raw_qkv, n_accepted);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t q4sm_verify_t3_scratch_bytes(int num_gdn) {
    std::size_t off = 0;
    auto add = [&](std::size_t b) { off = align_up_256(off) + b; };
    add(3u * 8192u  * sizeof(__nv_bfloat16));  // hc_xn
    add(3u * 260u   * sizeof(__nv_bfloat16));  // hc_lo_inj
    add(3u * 256u   * sizeof(__nv_bfloat16));  // hc_lo
    add(3u * 4u     * sizeof(float));          // hc_inject
    add(3u * 8192u  * sizeof(__nv_bfloat16));  // hc_gate
    add(3u * 2048u  * sizeof(__nv_bfloat16));  // x_branch
    add(3u * 2048u  * sizeof(__nv_bfloat16));  // y_branch
    add(3u * 12288u * sizeof(__nv_bfloat16));  // gdn_qkvz
    add(3u * 64u    * sizeof(__nv_bfloat16));  // gdn_ba
    add(3u * 4096u  * sizeof(__nv_bfloat16));  // gdn_z
    add(3u * 4096u  * sizeof(__nv_bfloat16));  // gdn_o
    add(3u * 8192u  * sizeof(__nv_bfloat16));  // qsa_q_full
    add(3u * 512u   * sizeof(__nv_bfloat16));  // qsa_k_raw
    add(3u * 512u   * sizeof(__nv_bfloat16));  // qsa_v_raw
    add(3u * 4096u  * sizeof(__nv_bfloat16));  // qsa_q
    add(3u * 4096u  * sizeof(__nv_bfloat16));  // qsa_gate
    add(3u * 4096u  * sizeof(__nv_bfloat16));  // qsa_o
    add(qwen4::mtp::qsa_sparse_verify_t3_workspace_bytes(16, 256, 18));
    add(3u * 256u   * sizeof(float));          // router_logits
    add(sizeof(int));                          // router_cnt
    add(3u * 8u     * sizeof(int));            // topk_ids
    add(3u * 8u     * sizeof(float));          // topk_weights
    add(3u * sizeof(float));                   // shared_w
    add(moe_t3_hq_workspace_bytes(2048, 512));
    add(q4sm_gdn_replay_tape_bytes(num_gdn));
    return align_up_256(off);
}

Q4smVerifyT3Scratch q4sm_bind_verify_t3_scratch(void* base_ptr, int num_gdn) {
    auto* p = static_cast<std::uint8_t*>(base_ptr);
    std::size_t off = 0;
    auto alloc = [&](std::size_t b) -> void* {
        off = align_up_256(off);
        void* ptr = p + off;
        off += b;
        return ptr;
    };
    Q4smVerifyT3Scratch sc{};
    sc.hc_xn        = static_cast<__nv_bfloat16*>(alloc(3u * 8192u  * sizeof(__nv_bfloat16)));
    sc.hc_lo_inj    = static_cast<__nv_bfloat16*>(alloc(3u * 260u   * sizeof(__nv_bfloat16)));
    sc.hc_lo        = static_cast<__nv_bfloat16*>(alloc(3u * 256u   * sizeof(__nv_bfloat16)));
    sc.hc_inject    = static_cast<float*>(alloc(3u * 4u * sizeof(float)));
    sc.hc_gate      = static_cast<__nv_bfloat16*>(alloc(3u * 8192u  * sizeof(__nv_bfloat16)));
    sc.x_branch     = static_cast<__nv_bfloat16*>(alloc(3u * 2048u  * sizeof(__nv_bfloat16)));
    sc.y_branch     = static_cast<__nv_bfloat16*>(alloc(3u * 2048u  * sizeof(__nv_bfloat16)));
    sc.gdn_qkvz     = static_cast<__nv_bfloat16*>(alloc(3u * 12288u * sizeof(__nv_bfloat16)));
    sc.gdn_ba       = static_cast<__nv_bfloat16*>(alloc(3u * 64u    * sizeof(__nv_bfloat16)));
    sc.gdn_z        = static_cast<__nv_bfloat16*>(alloc(3u * 4096u  * sizeof(__nv_bfloat16)));
    sc.gdn_o        = static_cast<__nv_bfloat16*>(alloc(3u * 4096u  * sizeof(__nv_bfloat16)));
    sc.qsa_q_full   = static_cast<__nv_bfloat16*>(alloc(3u * 8192u  * sizeof(__nv_bfloat16)));
    sc.qsa_k_raw    = static_cast<__nv_bfloat16*>(alloc(3u * 512u   * sizeof(__nv_bfloat16)));
    sc.qsa_v_raw    = static_cast<__nv_bfloat16*>(alloc(3u * 512u   * sizeof(__nv_bfloat16)));
    sc.qsa_q        = static_cast<__nv_bfloat16*>(alloc(3u * 4096u  * sizeof(__nv_bfloat16)));
    sc.qsa_gate     = static_cast<__nv_bfloat16*>(alloc(3u * 4096u  * sizeof(__nv_bfloat16)));
    sc.qsa_o        = static_cast<__nv_bfloat16*>(alloc(3u * 4096u  * sizeof(__nv_bfloat16)));
    sc.qsa_splitk_ws = alloc(qwen4::mtp::qsa_sparse_verify_t3_workspace_bytes(16, 256, 18));
    sc.router_logits = static_cast<float*>(alloc(3u * 256u * sizeof(float)));
    sc.router_cnt    = static_cast<int*>(alloc(sizeof(int)));
    sc.topk_ids      = static_cast<int*>(alloc(3u * 8u * sizeof(int)));
    sc.topk_weights  = static_cast<float*>(alloc(3u * 8u * sizeof(float)));
    sc.shared_w      = static_cast<float*>(alloc(3u * sizeof(float)));
    sc.moe_t3_ws     = alloc(moe_t3_hq_workspace_bytes(2048, 512));
    void* tape_base  = alloc(q4sm_gdn_replay_tape_bytes(num_gdn));
    sc.replay_tape   = q4sm_bind_gdn_replay_tape(tape_base, num_gdn);
    return sc;
}

void q4sm_layer_verify_t3_step(
    __nv_bfloat16* R_inout,
    const Q4smMtpLayerDesc& lw,
    float* gdn_state,
    float* gdn_conv_state,
    __nv_bfloat16* qsa_k_cache,
    __nv_bfloat16* qsa_v_cache,
    int pos_offset,
    int gdn_layer_idx,
    Q4smVerifyT3Scratch& sc,
    float rms_eps,
    float rope_theta,
    const int* override_topk_ids,
    const float* override_topk_weights,
    cudaStream_t stream) {
    // 1. Pre-Attention Low-Rank 4-Stream HC (T=3, Fused Down+SiLU+Split & Fused Up+PreGateMean!)
    mtp_hc_grouped_rmsnorm_kernel<<<dim3(3u, 4u, 1u), 256u, 0, stream>>>(
        R_inout, lw.hc_attn_norm, sc.hc_xn, 3, rms_eps);
    if (lw.hc_attn_down_inject.wht_block == 0) {
        gemm_nvfp4_raw_t3_coop_row_kernel<true><<<260u, 128u, 0, stream>>>(
            sc.hc_xn, lw.hc_attn_down_inject.data, lw.hc_attn_down_inject.scales,
            lw.hc_attn_down_inject.tensor_scale, sc.hc_lo, sc.hc_inject, 260, 8192);
    } else {
        gemm_nvfp4_raw_t3_bf16(
            sc.hc_xn, lw.hc_attn_down_inject.data, lw.hc_attn_down_inject.scales,
            lw.hc_attn_down_inject.tensor_scale, sc.hc_lo_inj, 260, 8192, lw.hc_attn_down_inject.wht_block, stream);
        mtp_hc_silu_split_scale_kernel<<<3u, 256u, 0, stream>>>(
            sc.hc_lo_inj, sc.hc_lo, sc.hc_inject, 3, 260);
    }
    if (lw.hc_attn_up.wht_block == 0) {
        hc_up_pre_gate_mean_t3_kernel<<<256u, 64u, 0, stream>>>(
            sc.hc_lo, sc.hc_xn, lw.hc_attn_up.data, lw.hc_attn_up.scales,
            lw.hc_attn_up.tensor_scale, sc.x_branch);
    } else {
        gemm_nvfp4_raw_t3_bf16(
            sc.hc_lo, lw.hc_attn_up.data, lw.hc_attn_up.scales,
            lw.hc_attn_up.tensor_scale, sc.hc_gate, 8192, 256, lw.hc_attn_up.wht_block, stream);
        mtp_hc_pre_gate_mean_kernel<<<dim3(8u, 3u, 1u), 256u, 0, stream>>>(
            sc.hc_xn, sc.hc_gate, sc.x_branch, 3);
    }

    // 2. Sequence Mixer (GDN T=3 Register-Resident or QSA T=3 Causal Sparse Verify!)
    if (!lw.is_qsa) {
        const int gi = (gdn_layer_idx >= 0) ? gdn_layer_idx : 0;
        __nv_bfloat16* q_buf   = sc.replay_tape.q_tape    + static_cast<std::size_t>(gi) * (3u * 2048u);
        __nv_bfloat16* k_buf   = sc.replay_tape.k_tape    + static_cast<std::size_t>(gi) * (3u * 2048u);
        __nv_bfloat16* v_buf   = sc.replay_tape.v_tape    + static_cast<std::size_t>(gi) * (3u * 4096u);
        __nv_bfloat16* raw_buf = sc.replay_tape.raw_qkv   + static_cast<std::size_t>(gi) * (3u * 8192u);
        float*         g_buf   = sc.replay_tape.g_tape    + static_cast<std::size_t>(gi) * (3u * 32u);
        float*         b_buf   = sc.replay_tape.beta_tape + static_cast<std::size_t>(gi) * (3u * 32u);

        gemm_nvfp4_raw_t3_bf16(
            sc.x_branch, lw.gdn_in_proj_qkvz.data, lw.gdn_in_proj_qkvz.scales,
            lw.gdn_in_proj_qkvz.tensor_scale, sc.gdn_qkvz, 12288, 2048, lw.gdn_in_proj_qkvz.wht_block, stream);
        gdn_ba_gate_t3_kernel<<<16u, 128u, 0, stream>>>(
            sc.x_branch, lw.gdn_in_proj_ba, lw.gdn_ssm_a, lw.gdn_dt_bias, g_buf, b_buf);
        mtp_gdn_conv1d_silu_split_record_kernel<<<32u, 256u, 0, stream>>>(
            sc.gdn_qkvz, lw.gdn_conv1d, gdn_conv_state,
            q_buf, k_buf, v_buf, sc.gdn_z, raw_buf, 3);
        q4sm_gdn_decode_tn_fused(
            q_buf, k_buf, v_buf, g_buf, b_buf, sc.gdn_z, lw.gdn_norm,
            gdn_state, gdn_state, sc.gdn_o, 3, rms_eps, qwen4::seq::kGdnL2NormEps, stream);
        gemm_nvfp4_raw_t3_bf16(
            sc.gdn_o, lw.gdn_out_proj.data, lw.gdn_out_proj.scales,
            lw.gdn_out_proj.tensor_scale, sc.y_branch, 2048, 4096, lw.gdn_out_proj.wht_block, stream);
    } else {
        qsa_qkv_t3_kernel<<<288u, 128u, 0, stream>>>(
            sc.x_branch,
            lw.qsa_q_proj.data, lw.qsa_q_proj.scales, lw.qsa_q_proj.tensor_scale,
            lw.qsa_k_proj.data, lw.qsa_k_proj.scales, lw.qsa_k_proj.tensor_scale,
            lw.qsa_v_proj.data, lw.qsa_v_proj.scales, lw.qsa_v_proj.tensor_scale,
            sc.qsa_q_full, sc.qsa_k_raw, sc.qsa_v_raw,
            lw.qsa_q_proj.wht_block, lw.qsa_k_proj.wht_block, lw.qsa_v_proj.wht_block);

        mtp_qsa_qkv_norm_rope_cache_kernel<<<dim3(3u, 18u, 1u), 32u, 0, stream>>>(
            sc.qsa_q_full, sc.qsa_k_raw, sc.qsa_v_raw,
            lw.qsa_q_norm, lw.qsa_k_norm,
            sc.qsa_q, sc.qsa_gate, qsa_k_cache, qsa_v_cache,
            3, pos_offset, rms_eps, rope_theta);

        const int kv_len     = pos_offset + 3;
        const int num_groups = std::min(div_up(kv_len, 4), qwen4::seq::kQsaTopGroups);
        const int split_k    = std::min(18, std::max(1, num_groups));
        qwen4::mtp::qsa_sparse_verify_t3(
            sc.qsa_q, qsa_k_cache, qsa_v_cache, nullptr, sc.qsa_o, sc.qsa_splitk_ws,
            num_groups, pos_offset, 16, 2, 256, split_k, 0.0f, stream);

        qsa_gated_out_proj_t3_kernel<<<128u, 256u, 0, stream>>>(
            sc.qsa_o, sc.qsa_gate, lw.qsa_o_proj.data, lw.qsa_o_proj.scales,
            lw.qsa_o_proj.tensor_scale, sc.y_branch, lw.qsa_o_proj.wht_block);
    }

    // 3+4. Fused Post-Attention HC Combine + Pre-MoE Grouped RMSNorm + Fused HC Down/Up!
    mtp_hc_post_combine_and_rmsnorm_kernel<<<dim3(3u, 4u, 1u), 256u, 0, stream>>>(
        R_inout, sc.y_branch, sc.hc_inject, lw.hc_ffn_norm, sc.hc_xn, 3, rms_eps);
    if (lw.hc_ffn_down_inject.wht_block == 0) {
        gemm_nvfp4_raw_t3_coop_row_kernel<true><<<260u, 128u, 0, stream>>>(
            sc.hc_xn, lw.hc_ffn_down_inject.data, lw.hc_ffn_down_inject.scales,
            lw.hc_ffn_down_inject.tensor_scale, sc.hc_lo, sc.hc_inject, 260, 8192);
    } else {
        gemm_nvfp4_raw_t3_bf16(
            sc.hc_xn, lw.hc_ffn_down_inject.data, lw.hc_ffn_down_inject.scales,
            lw.hc_ffn_down_inject.tensor_scale, sc.hc_lo_inj, 260, 8192, lw.hc_ffn_down_inject.wht_block, stream);
        mtp_hc_silu_split_scale_kernel<<<3u, 256u, 0, stream>>>(
            sc.hc_lo_inj, sc.hc_lo, sc.hc_inject, 3, 260);
    }
    if (lw.hc_ffn_up.wht_block == 0) {
        hc_up_pre_gate_mean_t3_kernel<<<256u, 64u, 0, stream>>>(
            sc.hc_lo, sc.hc_xn, lw.hc_ffn_up.data, lw.hc_ffn_up.scales,
            lw.hc_ffn_up.tensor_scale, sc.x_branch);
    } else {
        gemm_nvfp4_raw_t3_bf16(
            sc.hc_lo, lw.hc_ffn_up.data, lw.hc_ffn_up.scales,
            lw.hc_ffn_up.tensor_scale, sc.hc_gate, 8192, 256, lw.hc_ffn_up.wht_block, stream);
        mtp_hc_pre_gate_mean_kernel<<<dim3(8u, 3u, 1u), 256u, 0, stream>>>(
            sc.hc_xn, sc.hc_gate, sc.x_branch, 3);
    }

    // 5. Fused T=3 Router (reads W_router[256, 2048] ONCE!) + Shared Gate Scalar
    qwen4::mtp::moe_router_t3_topk8_fused(
        sc.x_branch, lw.moe_router, sc.router_logits, sc.router_cnt,
        sc.topk_ids, sc.topk_weights, stream);
    mtp_shared_gate_kernel<<<3u, 256u, 0, stream>>>(
        sc.x_branch, lw.moe_shared_gate_inp, sc.shared_w, 3, 2048);

    // 6+7+8. Fused T=3 Deduplicated HQ2/HQ3 Routed + NVFP4 Shared MoE + Fused Post-MoE HC Inject!
    const int*   ids_use = (override_topk_ids != nullptr)     ? override_topk_ids     : sc.topk_ids;
    const float* wts_use = (override_topk_weights != nullptr) ? override_topk_weights : sc.topk_weights;
    moe_t3_hq_fused(
        sc.x_branch, ids_use, wts_use, sc.shared_w,
        lw.moe_routed_gate, lw.moe_routed_up, lw.moe_routed_down,
        lw.moe_shared_gate, lw.moe_shared_up, lw.moe_shared_down,
        nullptr, R_inout, sc.hc_inject, sc.moe_t3_ws, 2048, 512, stream);
}

void q4sm_output_hc_tn(
    const __nv_bfloat16* R_in,
    const float* norm_w,
    const Nvfp4LinearView& down_w,
    const Nvfp4LinearView& up_w,
    __nv_bfloat16* x_out,
    Q4smVerifyT3Scratch& sc,
    int T,
    float rms_eps,
    cudaStream_t stream) {
    mtp_hc_grouped_rmsnorm_kernel<<<dim3(static_cast<unsigned>(T), 4u, 1u), 256u, 0, stream>>>(
        R_in, norm_w, sc.hc_xn, T, rms_eps);
    if (T == 3 && down_w.wht_block == 0 && up_w.wht_block == 0) {
        gemm_nvfp4_raw_t3_coop_row_kernel<true><<<256u, 128u, 0, stream>>>(
            sc.hc_xn, down_w.data, down_w.scales, down_w.tensor_scale,
            sc.hc_lo, nullptr, 256, 8192);
        hc_up_pre_gate_mean_t3_kernel<<<256u, 64u, 0, stream>>>(
            sc.hc_lo, sc.hc_xn, up_w.data, up_w.scales, up_w.tensor_scale, x_out);
        return;
    }
    gemm_nvfp4_raw_tn_bf16(
        sc.hc_xn, down_w.data, down_w.scales, down_w.tensor_scale,
        sc.hc_lo_inj, T, 256, 8192, down_w.wht_block, stream);
    mtp_hc_silu_split_scale_kernel<<<static_cast<unsigned>(T), 256u, 0, stream>>>(
        sc.hc_lo_inj, sc.hc_lo, nullptr, T, 256);
    gemm_nvfp4_raw_tn_bf16(
        sc.hc_lo, up_w.data, up_w.scales, up_w.tensor_scale,
        sc.hc_gate, T, 8192, 256, up_w.wht_block, stream);
    mtp_hc_pre_gate_mean_kernel<<<dim3(8u, static_cast<unsigned>(T), 1u), 256u, 0, stream>>>(
        sc.hc_xn, sc.hc_gate, x_out, T);
}

}  // namespace qwen4::q4sm_mtp
