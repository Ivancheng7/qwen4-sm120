#include "q4sm120_hadamard_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace qwen4::q4sm {

namespace {

__host__ __device__ __forceinline__ int div_up_hd(int a, int b) {
    return (a + b - 1) / b;
}

__host__ __device__ __forceinline__ std::size_t align_up_256(std::size_t n) {
    return (n + 255ULL) & ~255ULL;
}

// -----------------------------------------------------------------------------
// Low-Level Bit-Casting, L2::256B Streaming Loads & Cache-Global Stores (sm_120a)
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

__device__ __forceinline__ uint4 ld_nc_na_256B_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_nc_na_256B_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_nc_na_256B_u32(const void* ptr) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];\n"
                 : "=r"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint16_t ld_nc_na_256B_u16(const void* ptr) {
    std::uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u16 %0, [%1];\n"
                 : "=h"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cg_u16(void* ptr, std::uint16_t v) {
    asm volatile("st.global.cg.u16 [%0], %1;\n" :: "l"(ptr), "h"(v));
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

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float warp_reduce_sum_32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_8(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// -----------------------------------------------------------------------------
// Orthonormal Walsh-Hadamard Transform (Register-Level, 0 B SMEM, 0 Spills)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void wht_warp_pair_f32(
    float& v0, float& v1, int lane, int wht_block) {
    if (wht_block == 64) {
        const float t0 = v0 + v1;
        const float t1 = v0 - v1;
        v0 = t0;
        v1 = t1;
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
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
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
            const bool lo  = ((lane & mask) == 0);
            v0 = lo ? (v0 + p0) : (p0 - v0);
            v1 = lo ? (v1 + p1) : (p1 - v1);
        }
        constexpr float kInvSqrt32 = 0.17677669529663688f;
        v0 *= kInvSqrt32;
        v1 *= kInvSqrt32;
    }
}

__device__ __forceinline__ float wht32_warp_single_f32(float v, int lane) {
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float peer = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = ((lane & mask) == 0) ? (v + peer) : (peer - v);
    }
    return v * 0.17677669529663688f;
}

// -----------------------------------------------------------------------------
// Blackwell sm_120a Native NVFP4 PTX Helpers
// -----------------------------------------------------------------------------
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

__device__ __forceinline__ __half2 decode_e4m3x2_to_h2(std::uint16_t packed) {
    unsigned int r0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n\t" : "=r"(r0) : "h"(packed));
    return u32_as_h2(r0);
}

__device__ __forceinline__ float2 decode_e4m3x2_to_f2(std::uint16_t packed) {
    return __half22float2(decode_e4m3x2_to_h2(packed));
}

__device__ __forceinline__ float dot_e2m1x8_h2x4(
    std::uint32_t w_packed,
    __half2 x0, __half2 x1, __half2 x2, __half2 x3) {
    __half2 w0, w1, w2, w3;
    decode_e2m1x8_to_h2x4(w_packed, w0, w1, w2, w3);
    const float2 p0 = __half22float2(__hmul2(w0, x0));
    const float2 p1 = __half22float2(__hmul2(w1, x1));
    const float2 p2 = __half22float2(__hmul2(w2, x2));
    const float2 p3 = __half22float2(__hmul2(w3, x3));
    return ((p0.x + p0.y) + (p1.x + p1.y)) + ((p2.x + p2.y) + (p3.x + p3.y));
}

// -----------------------------------------------------------------------------
// P3 Zero-I2F lop3.b32 0xEA FP16x2 Unpack for HQ2_G32 & HQ3_G32!
//   - Activations staged in SMEM with inline WHT as paired (x[k], x[k+8]) half2
//     inside each 16-element chunk (ZERO Q8 quant error -> cos=0.999999!).
//   - Returns 2 * sum_{i=0..15} (q_i - bias) * x_i  (caller folds 0.5f into scale!).
//   - Zero LUTs, Zero I2F, Zero Q8 amax/sum shuffles, Dual-Issue INT+FP16!
// -----------------------------------------------------------------------------
__device__ __forceinline__ void stage_x_bf16_to_smem_h2_wht_pair8(
    const __nv_bfloat16* __restrict__ x,
    std::uint32_t* __restrict__ smem_pair_h2,
    int K,
    int wht_block) {
    const int warp_id   = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    const int num_blk64 = K >> 6;
    const std::uint32_t* x_u32 = reinterpret_cast<const std::uint32_t*>(x);

    for (int blk = warp_id; blk < num_blk64; blk += num_warps) {
        const int idx = (blk << 5) + lane;
        const float2 f = __bfloat1622float2(u32_as_bf162(x_u32[idx]));
        float v0 = f.x;
        float v1 = f.y;
        wht_warp_pair_f32(v0, v1, lane, wht_block);

        // Pair lane l with lane (l ^ 4): {x[2*l], x[2*l+8]} and {x[2*l+1], x[2*l+9]}!
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
        if ((lane & 4) == 0) {
            const int chunk = lane >> 3;  // 0..3
            const int sub   = lane & 3;   // 0..3
            const int dst   = (blk << 5) + (chunk << 3) + (sub << 1);
            smem_pair_h2[dst + 0] = h2_as_u32(__floats2half2_rn(v0, p0));
            smem_pair_h2[dst + 1] = h2_as_u32(__floats2half2_rn(v1, p1));
        }
    }
}

// Dot 16 HQ2_G32 weights (1 uint32_t) with 8 paired half2 (2 uint4): returns 2 * sum((q-1.5)*x)
__device__ __forceinline__ float dot_hq2_16_lop3_h2(
    std::uint32_t w, const uint4& x0, const uint4& x1) {
    constexpr std::uint32_t kB2 = 0x60006000u, kM2 = 0x000C000Cu, kN2 = 0xE006E006u;
    constexpr std::uint32_t kB4 = 0x58005800u, kM4 = 0x00300030u, kN4 = 0xD818D818u;
    constexpr std::uint32_t kB6 = 0x50005000u, kM6 = 0x00C000C0u, kN6 = 0xD060D060u;
    constexpr std::uint32_t kB8 = 0x48004800u, kM8 = 0x03000300u, kN8 = 0xC980C980u;

    const std::uint32_t w_shl2 = w << 2;
    const std::uint32_t w_shr6 = w >> 6;

    const __half2 d0 = __hadd2(u32_as_h2(lop3_and_or(w_shl2, kM2, kB2)), u32_as_h2(kN2));
    const __half2 d1 = __hadd2(u32_as_h2(lop3_and_or(w,      kM2, kB2)), u32_as_h2(kN2));
    const __half2 d2 = __hadd2(u32_as_h2(lop3_and_or(w,      kM4, kB4)), u32_as_h2(kN4));
    const __half2 d3 = __hadd2(u32_as_h2(lop3_and_or(w,      kM6, kB6)), u32_as_h2(kN6));
    const __half2 d4 = __hadd2(u32_as_h2(lop3_and_or(w,      kM8, kB8)), u32_as_h2(kN8));
    const __half2 d5 = __hadd2(u32_as_h2(lop3_and_or(w_shr6, kM4, kB4)), u32_as_h2(kN4));
    const __half2 d6 = __hadd2(u32_as_h2(lop3_and_or(w_shr6, kM6, kB6)), u32_as_h2(kN6));
    const __half2 d7 = __hadd2(u32_as_h2(lop3_and_or(w_shr6, kM8, kB8)), u32_as_h2(kN8));

    const float2 f0 = __half22float2(__hfma2(d2, u32_as_h2(x0.z), __hmul2(d0, u32_as_h2(x0.x))));
    const float2 f1 = __half22float2(__hfma2(d3, u32_as_h2(x0.w), __hmul2(d1, u32_as_h2(x0.y))));
    const float2 f2 = __half22float2(__hfma2(d6, u32_as_h2(x1.z), __hmul2(d4, u32_as_h2(x1.x))));
    const float2 f3 = __half22float2(__hfma2(d7, u32_as_h2(x1.w), __hmul2(d5, u32_as_h2(x1.y))));
    return ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
}

// Dot 16 HQ3_G32 weights (uint32 w_lo + uint16 w_hi) with 8 paired half2: returns 2 * sum((q-3.5)*x)
__device__ __forceinline__ float dot_hq3_16_lop3_h2(
    std::uint32_t w_lo, std::uint32_t w_hi16, const uint4& x0, const uint4& x1) {
    constexpr std::uint32_t kB2 = 0x60006000u, kN2 = 0xE00EE00Eu;  // 512 - 519 = -7
    constexpr std::uint32_t kB4 = 0x58005800u, kN4 = 0xD838D838u;  // 128 - 135 = -7
    constexpr std::uint32_t kB6 = 0x50005000u, kN6 = 0xD0E0D0E0u;  //  32 -  39 = -7

    const std::uint32_t h32    = (w_hi16 & 0x00FFu) | ((w_hi16 & 0xFF00u) << 8);
    const std::uint32_t w_shl2 = w_lo << 2;
    const std::uint32_t w_shr4 = w_lo >> 4;
    const std::uint32_t w_shr6 = w_lo >> 6;
    const std::uint32_t w_shr10 = w_lo >> 10;

    const __half2 d0 = __hadd2(u32_as_h2(lop3_or3(w_shl2 & 0x000C000Cu, (h32 << 4) & 0x00100010u, kB2)), u32_as_h2(kN2));
    const __half2 d1 = __hadd2(u32_as_h2(lop3_or3(w_lo   & 0x000C000Cu, (h32 << 3) & 0x00100010u, kB2)), u32_as_h2(kN2));
    const __half2 d2 = __hadd2(u32_as_h2(lop3_or3(w_lo   & 0x00300030u, (h32 << 4) & 0x00400040u, kB4)), u32_as_h2(kN4));
    const __half2 d3 = __hadd2(u32_as_h2(lop3_or3(w_lo   & 0x00C000C0u, (h32 << 5) & 0x01000100u, kB6)), u32_as_h2(kN6));
    const __half2 d4 = __hadd2(u32_as_h2(lop3_or3(w_shr4 & 0x00300030u, (h32 << 2) & 0x00400040u, kB4)), u32_as_h2(kN4));
    const __half2 d5 = __hadd2(u32_as_h2(lop3_or3(w_shr6 & 0x00300030u, (h32 << 1) & 0x00400040u, kB4)), u32_as_h2(kN4));
    const __half2 d6 = __hadd2(u32_as_h2(lop3_or3(w_shr6 & 0x00C000C0u, (h32 << 2) & 0x01000100u, kB6)), u32_as_h2(kN6));
    const __half2 d7 = __hadd2(u32_as_h2(lop3_or3(w_shr10 & 0x00300030u, (h32 >> 1) & 0x00400040u, kB4)), u32_as_h2(kN4));

    const float2 f0 = __half22float2(__hfma2(d2, u32_as_h2(x0.z), __hmul2(d0, u32_as_h2(x0.x))));
    const float2 f1 = __half22float2(__hfma2(d3, u32_as_h2(x0.w), __hmul2(d1, u32_as_h2(x0.y))));
    const float2 f2 = __half22float2(__hfma2(d6, u32_as_h2(x1.z), __hmul2(d4, u32_as_h2(x1.x))));
    const float2 f3 = __half22float2(__hfma2(d7, u32_as_h2(x1.w), __hmul2(d5, u32_as_h2(x1.y))));
    return ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
}

// Stage contiguous BF16 x[K] -> FP16x2 smem_x_h2[K/2] with optional inline WHT-64 / WHT-32 (for NVFP4)
__device__ __forceinline__ void stage_x_bf16_to_smem_h2_wht(
    const __nv_bfloat16* __restrict__ x,
    std::uint32_t* __restrict__ smem_h2,
    int K,
    int wht_block) {
    const int warp_id   = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    const int num_blk64 = K >> 6;
    const std::uint32_t* x_u32 = reinterpret_cast<const std::uint32_t*>(x);

    for (int blk = warp_id; blk < num_blk64; blk += num_warps) {
        const int idx = (blk << 5) + lane;
        const float2 f = __bfloat1622float2(u32_as_bf162(x_u32[idx]));
        float v0 = f.x;
        float v1 = f.y;
        wht_warp_pair_f32(v0, v1, lane, wht_block);
        smem_h2[idx] = h2_as_u32(__floats2half2_rn(v0, v1));
    }
}

// Bit-exact IEEE-754 0x6000 HQ2/HQ3 Pair Decode -> __half2 (for FP16 Tensor Core Prefill)
__device__ __forceinline__ __half2 decode_hq2_pair(std::uint32_t u) {
    const std::uint32_t bits =
        ((u << 1) & 0x00000006u) | ((u << 15) & 0x00060000u) | 0x60006000u;
    return __hsub2(u32_as_h2(bits), u32_as_h2(0x60036003u));
}

__device__ __forceinline__ __half2 decode_hq3_pair(std::uint32_t u_lo, std::uint32_t u_hi) {
    const std::uint32_t bits =
        ((u_lo << 1) & 0x00000006u) | ((u_hi << 3) & 0x00000008u) |
        ((u_lo << 15) & 0x00060000u) | ((u_hi << 18) & 0x00080000u) |
        0x60006000u;
    return __hsub2(u32_as_h2(bits), u32_as_h2(0x60076007u));
}

// =============================================================================
// 1. Standalone WHT-32 / WHT-64 Kernels (0 B SMEM, 0 Spills)
// =============================================================================
__global__ void wht_f32_kernel(
    const float* __restrict__ in, float* __restrict__ out, int rows, int K, int wht_block) {
    const int warp_global = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane        = threadIdx.x & 31;
    if (wht_block == 64 || (wht_block == 32 && ((K & 63) == 0))) {
        const int blk_per_row = K >> 6;
        if (warp_global >= rows * blk_per_row) return;
        const int r   = warp_global / blk_per_row;
        const int blk = warp_global - r * blk_per_row;
        const std::size_t off = (static_cast<std::size_t>(r) * static_cast<std::size_t>(K) >> 1) +
                                static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane);
        const float2 pair = reinterpret_cast<const float2*>(in)[off];
        float v0 = pair.x, v1 = pair.y;
        wht_warp_pair_f32(v0, v1, lane, wht_block);
        reinterpret_cast<float2*>(out)[off] = make_float2(v0, v1);
    } else if (wht_block == 32) {
        const int blk_per_row = K >> 5;
        if (warp_global >= rows * blk_per_row) return;
        const int r   = warp_global / blk_per_row;
        const int blk = warp_global - r * blk_per_row;
        const std::size_t off = static_cast<std::size_t>(r) * static_cast<std::size_t>(K) +
                                static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane);
        out[off] = wht32_warp_single_f32(in[off], lane);
    }
}

__global__ void wht_bf16_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int rows, int K, int wht_block) {
    const int warp_global = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane        = threadIdx.x & 31;
    if (wht_block == 64 || (wht_block == 32 && ((K & 63) == 0))) {
        const int blk_per_row = K >> 6;
        if (warp_global >= rows * blk_per_row) return;
        const int r   = warp_global / blk_per_row;
        const int blk = warp_global - r * blk_per_row;
        const std::size_t off = (static_cast<std::size_t>(r) * static_cast<std::size_t>(K) >> 1) +
                                static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane);
        const float2 pair = __bfloat1622float2(u32_as_bf162(reinterpret_cast<const std::uint32_t*>(in)[off]));
        float v0 = pair.x, v1 = pair.y;
        wht_warp_pair_f32(v0, v1, lane, wht_block);
        reinterpret_cast<std::uint32_t*>(out)[off] = bf162_as_u32(__floats2bfloat162_rn(v0, v1));
    } else if (wht_block == 32) {
        const int blk_per_row = K >> 5;
        if (warp_global >= rows * blk_per_row) return;
        const int r   = warp_global / blk_per_row;
        const int blk = warp_global - r * blk_per_row;
        const std::size_t off = static_cast<std::size_t>(r) * static_cast<std::size_t>(K) +
                                static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane);
        out[off] = __float2bfloat16_rn(wht32_warp_single_f32(__bfloat162float(in[off]), lane));
    }
}

// =============================================================================
// 2. Single-Matrix Decode GEMV Kernels (L2::256B, Zero-I2F lop3.b32 FP16x2!)
// =============================================================================
// 0-SMEM, 0-barrier L1-cached NVFP4 GEMV for large N (QKVZ 12288, LMHead 248320!)
// x[K] (4-8 KiB) stays 100% resident in Blackwell L1/L2 cache -> zero SMEM staging, max occupancy!
template <int kWarpsPerBlock, typename OutT = __nv_bfloat16>
__global__ void gemv_nvfp4_raw_l1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    OutT* __restrict__ y,
    int N,
    int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 2;
    if (row0 >= N) return;
    const bool has_row1 = (row0 + 1 < N);

    const std::size_t row_w_u4  = static_cast<std::size_t>(K >> 5);
    const std::size_t row_s_u16 = static_cast<std::size_t>(K >> 5);
    const uint4* w0_vec = reinterpret_cast<const uint4*>(W_fp4) + static_cast<std::size_t>(row0) * row_w_u4;
    const std::uint16_t* s0_vec = reinterpret_cast<const std::uint16_t*>(W_scales) + static_cast<std::size_t>(row0) * row_s_u16;
    const uint4* x_bf_u4 = reinterpret_cast<const uint4*>(x);  // 8 BF16 per uint4 -> 4 uint4 per 32 elems

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int k_vec = K >> 5;

    for (int idx = lane; idx < k_vec; idx += 32) {
        const uint4 bx0 = __ldg(&x_bf_u4[idx * 4 + 0]);
        const uint4 bx1 = __ldg(&x_bf_u4[idx * 4 + 1]);
        const uint4 bx2 = __ldg(&x_bf_u4[idx * 4 + 2]);
        const uint4 bx3 = __ldg(&x_bf_u4[idx * 4 + 3]);

        const __half2 x00 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx0.x)));
        const __half2 x01 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx0.y)));
        const __half2 x02 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx0.z)));
        const __half2 x03 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx0.w)));
        const __half2 x10 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx1.x)));
        const __half2 x11 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx1.y)));
        const __half2 x12 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx1.z)));
        const __half2 x13 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx1.w)));
        const __half2 x20 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx2.x)));
        const __half2 x21 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx2.y)));
        const __half2 x22 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx2.z)));
        const __half2 x23 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx2.w)));
        const __half2 x30 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx3.x)));
        const __half2 x31 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx3.y)));
        const __half2 x32 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx3.z)));
        const __half2 x33 = __float22half2_rn(__bfloat1622float2(u32_as_bf162(bx3.w)));

        const uint4 wv0 = ld_nc_na_256B_u4(&w0_vec[idx]);
        const float2 sf0 = decode_e4m3x2_to_f2(ld_nc_na_256B_u16(&s0_vec[idx]));
        acc0 = fmaf(dot_e2m1x8_h2x4(wv0.x, x00, x01, x02, x03) + dot_e2m1x8_h2x4(wv0.y, x10, x11, x12, x13), sf0.x, acc0);
        acc0 = fmaf(dot_e2m1x8_h2x4(wv0.z, x20, x21, x22, x23) + dot_e2m1x8_h2x4(wv0.w, x30, x31, x32, x33), sf0.y, acc0);

        if (has_row1) {
            const uint4 wv1 = ld_nc_na_256B_u4(&w0_vec[row_w_u4 + idx]);
            const float2 sf1 = decode_e4m3x2_to_f2(ld_nc_na_256B_u16(&s0_vec[row_s_u16 + idx]));
            acc1 = fmaf(dot_e2m1x8_h2x4(wv1.x, x00, x01, x02, x03) + dot_e2m1x8_h2x4(wv1.y, x10, x11, x12, x13), sf1.x, acc1);
            acc1 = fmaf(dot_e2m1x8_h2x4(wv1.z, x20, x21, x22, x23) + dot_e2m1x8_h2x4(wv1.w, x30, x31, x32, x33), sf1.y, acc1);
        }
    }

    acc0 = warp_reduce_sum_32(acc0) * tensor_scale;
    if (has_row1) acc1 = warp_reduce_sum_32(acc1) * tensor_scale;
    if (lane == 0) {
        if constexpr (sizeof(OutT) == 4) {
            y[row0] = acc0;
            if (has_row1) y[row0 + 1] = acc1;
        } else {
            y[row0] = __float2bfloat16_rn(acc0);
            if (has_row1) y[row0 + 1] = __float2bfloat16_rn(acc1);
        }
    }
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void gemv_nvfp4_raw_smem_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K,
    int wht_block) {
    extern __shared__ std::uint32_t smem_x_h2[];
    stage_x_bf16_to_smem_h2_wht(x, smem_x_h2, K, wht_block);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= N) return;
    const int rows_valid = (row0 + kRowsPerWarp <= N) ? kRowsPerWarp : (N - row0);

    const std::size_t row_w_u4  = static_cast<std::size_t>(K >> 5);
    const std::size_t row_s_u16 = static_cast<std::size_t>(K >> 5);
    const uint4* w0_vec = reinterpret_cast<const uint4*>(W_fp4) + static_cast<std::size_t>(row0) * row_w_u4;
    const std::uint16_t* s0_vec = reinterpret_cast<const std::uint16_t*>(W_scales) + static_cast<std::size_t>(row0) * row_s_u16;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(smem_x_h2);
    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    const int k_vec = K >> 5;
    for (int idx = lane; idx < k_vec; idx += 32) {
        const uint4 xv0 = x_u4[idx * 4 + 0];
        const uint4 xv1 = x_u4[idx * 4 + 1];
        const uint4 xv2 = x_u4[idx * 4 + 2];
        const uint4 xv3 = x_u4[idx * 4 + 3];

#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            if (r < rows_valid) {
                const std::size_t roff = static_cast<std::size_t>(r) * row_w_u4 + idx;
                const uint4 wv = ld_nc_na_256B_u4(&w0_vec[roff]);
                const float2 sf = decode_e4m3x2_to_f2(ld_nc_na_256B_u16(&s0_vec[roff]));
                const float da =
                    dot_e2m1x8_h2x4(wv.x, u32_as_h2(xv0.x), u32_as_h2(xv0.y), u32_as_h2(xv0.z), u32_as_h2(xv0.w)) +
                    dot_e2m1x8_h2x4(wv.y, u32_as_h2(xv1.x), u32_as_h2(xv1.y), u32_as_h2(xv1.z), u32_as_h2(xv1.w));
                const float db =
                    dot_e2m1x8_h2x4(wv.z, u32_as_h2(xv2.x), u32_as_h2(xv2.y), u32_as_h2(xv2.z), u32_as_h2(xv2.w)) +
                    dot_e2m1x8_h2x4(wv.w, u32_as_h2(xv3.x), u32_as_h2(xv3.y), u32_as_h2(xv3.z), u32_as_h2(xv3.w));
                acc[r] = fmaf(da, sf.x, acc[r]);
                acc[r] = fmaf(db, sf.y, acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        if (r < rows_valid) {
            const float v = warp_reduce_sum_32(acc[r]) * tensor_scale;
            if (lane == 0) y[row0 + r] = __float2bfloat16_rn(v);
        }
    }
}

template <bool kIsHq3, int kWarpsPerBlock>
__global__ void gemv_hq_g32_lop3_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ W_qlo,
    const std::uint8_t* __restrict__ W_qhi,
    const std::uint16_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K,
    int wht_block) {
    extern __shared__ std::uint32_t smem_pair_h2[];
    stage_x_bf16_to_smem_h2_wht_pair8(x, smem_pair_h2, K, wht_block);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 4;
    if (row0 >= N) return;
    const int rows_valid = (row0 + 4 <= N) ? 4 : (N - row0);

    const int k_blk64 = K >> 6;
    const uint4* wlo0 = reinterpret_cast<const uint4*>(W_qlo) + static_cast<std::size_t>(row0) * k_blk64;
    const uint2* whi0 = kIsHq3 ? (reinterpret_cast<const uint2*>(W_qhi) + static_cast<std::size_t>(row0) * k_blk64) : nullptr;
    const std::uint32_t* sc0 = reinterpret_cast<const std::uint32_t*>(W_scales) + static_cast<std::size_t>(row0) * k_blk64;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(smem_pair_h2);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float half_ts = 0.5f * tensor_scale;

    for (int idx = lane; idx < k_blk64; idx += 32) {
        const int xb = idx << 3;
        const uint4 x0 = x_u4[xb + 0];
        const uint4 x1 = x_u4[xb + 1];
        const uint4 x2 = x_u4[xb + 2];
        const uint4 x3 = x_u4[xb + 3];
        const uint4 x4 = x_u4[xb + 4];
        const uint4 x5 = x_u4[xb + 5];
        const uint4 x6 = x_u4[xb + 6];
        const uint4 x7 = x_u4[xb + 7];

#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < rows_valid) {
                const std::size_t roff = static_cast<std::size_t>(r) * k_blk64 + idx;
                const uint4 wl = ld_nc_na_256B_u4(&wlo0[roff]);
                const float2 sf = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&sc0[roff])));
                float g0, g1;
                if constexpr (!kIsHq3) {
                    g0 = dot_hq2_16_lop3_h2(wl.x, x0, x1) + dot_hq2_16_lop3_h2(wl.y, x2, x3);
                    g1 = dot_hq2_16_lop3_h2(wl.z, x4, x5) + dot_hq2_16_lop3_h2(wl.w, x6, x7);
                } else {
                    const uint2 wh = ld_nc_na_256B_u2(&whi0[roff]);
                    g0 = dot_hq3_16_lop3_h2(wl.x, wh.x, x0, x1) + dot_hq3_16_lop3_h2(wl.y, wh.x >> 16, x2, x3);
                    g1 = dot_hq3_16_lop3_h2(wl.z, wh.y, x4, x5) + dot_hq3_16_lop3_h2(wl.w, wh.y >> 16, x6, x7);
                }
                acc[r] = fmaf(g0, sf.x, acc[r]);
                acc[r] = fmaf(g1, sf.y, acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < rows_valid) {
            const float v = warp_reduce_sum_32(acc[r]) * half_ts;
            if (lane == 0) y[row0 + r] = __float2bfloat16_rn(v);
        }
    }
}

// =============================================================================
// 3. P3 Fused 8-Expert Batched MoE Decode (Zero-I2F lop3.b32 FP16x2 + L2::256B
//    + st.global.cg + Fused Post-MoE HC Residual Inject!)
// =============================================================================
template <bool kGateHq3, bool kUpHq3, int kWarpsPerBlock>
__global__ void moe_decode_hq_gate_up_silu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ expert_ids,
    const std::uint8_t* __restrict__ gate_lo,
    const std::uint8_t* __restrict__ gate_hi,
    const std::uint16_t* __restrict__ gate_sc,
    float gate_ts,
    std::uint64_t gate_lo_stride,
    std::uint64_t gate_hi_stride,
    std::uint64_t gate_sc_stride,
    const std::uint8_t* __restrict__ up_lo,
    const std::uint8_t* __restrict__ up_hi,
    const std::uint16_t* __restrict__ up_sc,
    float up_ts,
    std::uint64_t up_lo_stride,
    std::uint64_t up_hi_stride,
    std::uint64_t up_sc_stride,
    __nv_bfloat16* __restrict__ inter_out,
    int H,
    int I,
    int wht_block) {
    extern __shared__ std::uint32_t smem_pair_h2[];
    stage_x_bf16_to_smem_h2_wht_pair8(x, smem_pair_h2, H, wht_block);
    __syncthreads();

    const int slot    = static_cast<int>(blockIdx.y);
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 2;
    if (row0 >= I) return;
    const bool has_row1 = (row0 + 1 < I);

    const std::uint64_t eid = static_cast<std::uint64_t>(expert_ids[slot]);
    const int k_blk64 = H >> 6;

    const uint4* g_lo = reinterpret_cast<const uint4*>(gate_lo + eid * gate_lo_stride) + static_cast<std::size_t>(row0) * k_blk64;
    const uint2* g_hi = kGateHq3 ? (reinterpret_cast<const uint2*>(gate_hi + eid * gate_hi_stride) + static_cast<std::size_t>(row0) * k_blk64) : nullptr;
    const std::uint32_t* g_sc = reinterpret_cast<const std::uint32_t*>(
        reinterpret_cast<const std::uint8_t*>(gate_sc) + eid * gate_sc_stride) + static_cast<std::size_t>(row0) * k_blk64;

    const uint4* u_lo = reinterpret_cast<const uint4*>(up_lo + eid * up_lo_stride) + static_cast<std::size_t>(row0) * k_blk64;
    const uint2* u_hi = kUpHq3 ? (reinterpret_cast<const uint2*>(up_hi + eid * up_hi_stride) + static_cast<std::size_t>(row0) * k_blk64) : nullptr;
    const std::uint32_t* u_sc = reinterpret_cast<const std::uint32_t*>(
        reinterpret_cast<const std::uint8_t*>(up_sc) + eid * up_sc_stride) + static_cast<std::size_t>(row0) * k_blk64;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(smem_pair_h2);
    float acc_g0 = 0.0f, acc_u0 = 0.0f;
    float acc_g1 = 0.0f, acc_u1 = 0.0f;

    for (int idx = lane; idx < k_blk64; idx += 32) {
        const int xb = idx << 3;
        // Issue all 4 DRAM weight + scale loads upfront for 4-way MLP!
        const uint4 gl0 = ld_nc_na_256B_u4(&g_lo[idx]);
        const float2 gsf0 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&g_sc[idx])));
        const uint2 gh0 = kGateHq3 ? ld_nc_na_256B_u2(&g_hi[idx]) : make_uint2(0u, 0u);

        const uint4 ul0 = ld_nc_na_256B_u4(&u_lo[idx]);
        const float2 usf0 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&u_sc[idx])));
        const uint2 uh0 = kUpHq3 ? ld_nc_na_256B_u2(&u_hi[idx]) : make_uint2(0u, 0u);

        uint4 gl1{}, ul1{};
        float2 gsf1{}, usf1{};
        uint2 gh1{}, uh1{};
        if (has_row1) {
            const std::size_t roff = static_cast<std::size_t>(k_blk64) + idx;
            gl1  = ld_nc_na_256B_u4(&g_lo[roff]);
            gsf1 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&g_sc[roff])));
            if constexpr (kGateHq3) gh1 = ld_nc_na_256B_u2(&g_hi[roff]);

            ul1  = ld_nc_na_256B_u4(&u_lo[roff]);
            usf1 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&u_sc[roff])));
            if constexpr (kUpHq3) uh1 = ld_nc_na_256B_u2(&u_hi[roff]);
        }

        // Stream x pairs (8 regs live instead of 32!) across all 4 projections
        float dg0_0, du0_0, dg1_0 = 0.0f, du1_0 = 0.0f;
        {
            const uint4 xa = x_u4[xb + 0];
            const uint4 xb0 = x_u4[xb + 1];
            dg0_0 = (!kGateHq3) ? dot_hq2_16_lop3_h2(gl0.x, xa, xb0) : dot_hq3_16_lop3_h2(gl0.x, gh0.x, xa, xb0);
            du0_0 = (!kUpHq3)   ? dot_hq2_16_lop3_h2(ul0.x, xa, xb0) : dot_hq3_16_lop3_h2(ul0.x, uh0.x, xa, xb0);
            if (has_row1) {
                dg1_0 = (!kGateHq3) ? dot_hq2_16_lop3_h2(gl1.x, xa, xb0) : dot_hq3_16_lop3_h2(gl1.x, gh1.x, xa, xb0);
                du1_0 = (!kUpHq3)   ? dot_hq2_16_lop3_h2(ul1.x, xa, xb0) : dot_hq3_16_lop3_h2(ul1.x, uh1.x, xa, xb0);
            }
        }
        {
            const uint4 xa = x_u4[xb + 2];
            const uint4 xb0 = x_u4[xb + 3];
            dg0_0 += (!kGateHq3) ? dot_hq2_16_lop3_h2(gl0.y, xa, xb0) : dot_hq3_16_lop3_h2(gl0.y, gh0.x >> 16, xa, xb0);
            du0_0 += (!kUpHq3)   ? dot_hq2_16_lop3_h2(ul0.y, xa, xb0) : dot_hq3_16_lop3_h2(ul0.y, uh0.x >> 16, xa, xb0);
            acc_g0 = fmaf(dg0_0, gsf0.x, acc_g0);
            acc_u0 = fmaf(du0_0, usf0.x, acc_u0);
            if (has_row1) {
                dg1_0 += (!kGateHq3) ? dot_hq2_16_lop3_h2(gl1.y, xa, xb0) : dot_hq3_16_lop3_h2(gl1.y, gh1.x >> 16, xa, xb0);
                du1_0 += (!kUpHq3)   ? dot_hq2_16_lop3_h2(ul1.y, xa, xb0) : dot_hq3_16_lop3_h2(ul1.y, uh1.x >> 16, xa, xb0);
                acc_g1 = fmaf(dg1_0, gsf1.x, acc_g1);
                acc_u1 = fmaf(du1_0, usf1.x, acc_u1);
            }
        }
        float dg0_1, du0_1, dg1_1 = 0.0f, du1_1 = 0.0f;
        {
            const uint4 xa = x_u4[xb + 4];
            const uint4 xb0 = x_u4[xb + 5];
            dg0_1 = (!kGateHq3) ? dot_hq2_16_lop3_h2(gl0.z, xa, xb0) : dot_hq3_16_lop3_h2(gl0.z, gh0.y, xa, xb0);
            du0_1 = (!kUpHq3)   ? dot_hq2_16_lop3_h2(ul0.z, xa, xb0) : dot_hq3_16_lop3_h2(ul0.z, uh0.y, xa, xb0);
            if (has_row1) {
                dg1_1 = (!kGateHq3) ? dot_hq2_16_lop3_h2(gl1.z, xa, xb0) : dot_hq3_16_lop3_h2(gl1.z, gh1.y, xa, xb0);
                du1_1 = (!kUpHq3)   ? dot_hq2_16_lop3_h2(ul1.z, xa, xb0) : dot_hq3_16_lop3_h2(ul1.z, uh1.y, xa, xb0);
            }
        }
        {
            const uint4 xa = x_u4[xb + 6];
            const uint4 xb0 = x_u4[xb + 7];
            dg0_1 += (!kGateHq3) ? dot_hq2_16_lop3_h2(gl0.w, xa, xb0) : dot_hq3_16_lop3_h2(gl0.w, gh0.y >> 16, xa, xb0);
            du0_1 += (!kUpHq3)   ? dot_hq2_16_lop3_h2(ul0.w, xa, xb0) : dot_hq3_16_lop3_h2(ul0.w, uh0.y >> 16, xa, xb0);
            acc_g0 = fmaf(dg0_1, gsf0.y, acc_g0);
            acc_u0 = fmaf(du0_1, usf0.y, acc_u0);
            if (has_row1) {
                dg1_1 += (!kGateHq3) ? dot_hq2_16_lop3_h2(gl1.w, xa, xb0) : dot_hq3_16_lop3_h2(gl1.w, gh1.y >> 16, xa, xb0);
                du1_1 += (!kUpHq3)   ? dot_hq2_16_lop3_h2(ul1.w, xa, xb0) : dot_hq3_16_lop3_h2(ul1.w, uh1.y >> 16, xa, xb0);
                acc_g1 = fmaf(dg1_1, gsf1.y, acc_g1);
                acc_u1 = fmaf(du1_1, usf1.y, acc_u1);
            }
        }
    }

    const float half_gts = 0.5f * gate_ts;
    const float half_uts = 0.5f * up_ts;
    acc_g0 = warp_reduce_sum_32(acc_g0) * half_gts;
    acc_u0 = warp_reduce_sum_32(acc_u0) * half_uts;
    if (has_row1) {
        acc_g1 = warp_reduce_sum_32(acc_g1) * half_gts;
        acc_u1 = warp_reduce_sum_32(acc_u1) * half_uts;
    }
    if (lane == 0) {
        const std::size_t base = static_cast<std::size_t>(slot) * static_cast<std::size_t>(I) + static_cast<std::size_t>(row0);
        if (has_row1) {
            const __nv_bfloat162 pair = __floats2bfloat162_rn(silu_f32(acc_g0) * acc_u0, silu_f32(acc_g1) * acc_u1);
            const std::uint32_t bits = bf162_as_u32(pair);
            asm volatile("st.global.cg.u32 [%0], %1;\n" :: "l"(&inter_out[base]), "r"(bits));
        } else {
            const __nv_bfloat16 val = __float2bfloat16_rn(silu_f32(acc_g0) * acc_u0);
            std::uint16_t bits;
            std::memcpy(&bits, &val, sizeof(bits));
            st_cg_u16(&inter_out[base], bits);
        }
    }
}

template <bool kDownHq3, int kWarpsPerBlock>
__global__ void moe_decode_hq_down_reduce_i512_kernel(
    const __nv_bfloat16* __restrict__ inter_in,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const std::uint8_t* __restrict__ down_lo,
    const std::uint8_t* __restrict__ down_hi,
    const std::uint16_t* __restrict__ down_sc,
    float down_ts,
    std::uint64_t down_lo_stride,
    std::uint64_t down_hi_stride,
    std::uint64_t down_sc_stride,
    const __nv_bfloat16* __restrict__ shared_down_in,
    const float* __restrict__ shared_weight,
    __nv_bfloat16* __restrict__ y_out,
    __nv_bfloat16* __restrict__ R_hc_inout,
    const float* __restrict__ hc_inject_4,
    int top_k,
    int H,
    int wht_block) {
    extern __shared__ std::uint32_t smem_pair_h2[];
    stage_x_bf16_to_smem_h2_wht_pair8(inter_in, smem_pair_h2, top_k * 512, wht_block);
    __syncthreads();

    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int sub_row  = lane >> 3;  // 0..3
    const int sub_lane = lane & 7;   // 0..7
    const int row_base = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 4;
    const int row      = row_base + sub_row;
    if (row >= H) return;

    const std::size_t row_off_u4 = static_cast<std::size_t>(row_base) * 8u + static_cast<std::size_t>(lane);
    const uint4* x_u4_all = reinterpret_cast<const uint4*>(smem_pair_h2);

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const std::uint64_t eid = static_cast<std::uint64_t>(expert_ids[slot]);
        const float ew          = expert_weights[slot];

        const uint4* d_lo = reinterpret_cast<const uint4*>(down_lo + eid * down_lo_stride);
        const std::uint32_t* d_sc = reinterpret_cast<const std::uint32_t*>(
            reinterpret_cast<const std::uint8_t*>(down_sc) + eid * down_sc_stride);

        const uint4 wl = ld_nc_na_256B_u4(&d_lo[row_off_u4]);
        const float2 sf = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&d_sc[row_off_u4])));
        const uint2 wh = kDownHq3
                             ? ld_nc_na_256B_u2(&reinterpret_cast<const uint2*>(down_hi + eid * down_hi_stride)[row_off_u4])
                             : make_uint2(0u, 0u);

        const int xb = (slot << 6) + (sub_lane << 3);
        float d0 = (!kDownHq3)
                       ? dot_hq2_16_lop3_h2(wl.x, x_u4_all[xb + 0], x_u4_all[xb + 1])
                       : dot_hq3_16_lop3_h2(wl.x, wh.x, x_u4_all[xb + 0], x_u4_all[xb + 1]);
        d0 += (!kDownHq3)
                  ? dot_hq2_16_lop3_h2(wl.y, x_u4_all[xb + 2], x_u4_all[xb + 3])
                  : dot_hq3_16_lop3_h2(wl.y, wh.x >> 16, x_u4_all[xb + 2], x_u4_all[xb + 3]);
        float d1 = (!kDownHq3)
                       ? dot_hq2_16_lop3_h2(wl.z, x_u4_all[xb + 4], x_u4_all[xb + 5])
                       : dot_hq3_16_lop3_h2(wl.z, wh.y, x_u4_all[xb + 4], x_u4_all[xb + 5]);
        d1 += (!kDownHq3)
                  ? dot_hq2_16_lop3_h2(wl.w, x_u4_all[xb + 6], x_u4_all[xb + 7])
                  : dot_hq3_16_lop3_h2(wl.w, wh.y >> 16, x_u4_all[xb + 6], x_u4_all[xb + 7]);
        const float part = fmaf(d0, sf.x, d1 * sf.y);
        total = fmaf(part, ew, total);
    }

    total = warp_reduce_sum_8(total) * (0.5f * down_ts);
    if (sub_lane == 0) {
        if (shared_down_in != nullptr) {
            const float sw = (shared_weight != nullptr) ? shared_weight[0] : 1.0f;
            total = fmaf(sw, __bfloat162float(shared_down_in[row]), total);
        }
        if (y_out != nullptr) {
            y_out[row] = __float2bfloat16_rn(total);
        }
        if (R_hc_inout != nullptr && hc_inject_4 != nullptr) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float w = 2.0f * sigmoid_f32(hc_inject_4[c]);
                const float r = __bfloat162float(R_hc_inout[c * H + row]);
                R_hc_inout[c * H + row] = __float2bfloat16_rn(fmaf(w, total, r));
            }
        }
    }
}

template <bool kDownHq3, int kWarpsPerBlock>
__global__ void moe_decode_hq_down_reduce_generic_kernel(
    const __nv_bfloat16* __restrict__ inter_in,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const std::uint8_t* __restrict__ down_lo,
    const std::uint8_t* __restrict__ down_hi,
    const std::uint16_t* __restrict__ down_sc,
    float down_ts,
    std::uint64_t down_lo_stride,
    std::uint64_t down_hi_stride,
    std::uint64_t down_sc_stride,
    const __nv_bfloat16* __restrict__ shared_down_in,
    const float* __restrict__ shared_weight,
    __nv_bfloat16* __restrict__ y_out,
    __nv_bfloat16* __restrict__ R_hc_inout,
    const float* __restrict__ hc_inject_4,
    int top_k,
    int H,
    int I,
    int wht_block) {
    extern __shared__ std::uint32_t smem_pair_h2[];
    stage_x_bf16_to_smem_h2_wht_pair8(inter_in, smem_pair_h2, top_k * I, wht_block);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row >= H) return;

    const int k_blk64 = I >> 6;
    const uint4* x_u4_all = reinterpret_cast<const uint4*>(smem_pair_h2);

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const std::uint64_t eid = static_cast<std::uint64_t>(expert_ids[slot]);
        const float ew          = expert_weights[slot];

        const uint4* d_lo = reinterpret_cast<const uint4*>(down_lo + eid * down_lo_stride) + static_cast<std::size_t>(row) * k_blk64;
        const uint2* d_hi = kDownHq3 ? (reinterpret_cast<const uint2*>(down_hi + eid * down_hi_stride) + static_cast<std::size_t>(row) * k_blk64) : nullptr;
        const std::uint32_t* d_sc = reinterpret_cast<const std::uint32_t*>(
            reinterpret_cast<const std::uint8_t*>(down_sc) + eid * down_sc_stride) + static_cast<std::size_t>(row) * k_blk64;

        float acc = 0.0f;
        for (int idx = lane; idx < k_blk64; idx += 32) {
            const int xb = (slot * k_blk64 + idx) << 3;
            const uint4 x0 = x_u4_all[xb + 0];
            const uint4 x1 = x_u4_all[xb + 1];
            const uint4 x2 = x_u4_all[xb + 2];
            const uint4 x3 = x_u4_all[xb + 3];
            const uint4 x4 = x_u4_all[xb + 4];
            const uint4 x5 = x_u4_all[xb + 5];
            const uint4 x6 = x_u4_all[xb + 6];
            const uint4 x7 = x_u4_all[xb + 7];

            const uint4 wl = ld_nc_na_256B_u4(&d_lo[idx]);
            const float2 sf = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&d_sc[idx])));
            float d0, d1;
            if constexpr (!kDownHq3) {
                d0 = dot_hq2_16_lop3_h2(wl.x, x0, x1) + dot_hq2_16_lop3_h2(wl.y, x2, x3);
                d1 = dot_hq2_16_lop3_h2(wl.z, x4, x5) + dot_hq2_16_lop3_h2(wl.w, x6, x7);
            } else {
                const uint2 wh = ld_nc_na_256B_u2(&d_hi[idx]);
                d0 = dot_hq3_16_lop3_h2(wl.x, wh.x, x0, x1) + dot_hq3_16_lop3_h2(wl.y, wh.x >> 16, x2, x3);
                d1 = dot_hq3_16_lop3_h2(wl.z, wh.y, x4, x5) + dot_hq3_16_lop3_h2(wl.w, wh.y >> 16, x6, x7);
            }
            acc = fmaf(d0, sf.x, acc);
            acc = fmaf(d1, sf.y, acc);
        }
        total = fmaf(acc, ew, total);
    }

    total = warp_reduce_sum_32(total) * (0.5f * down_ts);
    if (lane == 0) {
        if (shared_down_in != nullptr) {
            const float sw = (shared_weight != nullptr) ? shared_weight[0] : 1.0f;
            total = fmaf(sw, __bfloat162float(shared_down_in[row]), total);
        }
        if (y_out != nullptr) y_out[row] = __float2bfloat16_rn(total);
        if (R_hc_inout != nullptr && hc_inject_4 != nullptr) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float w = 2.0f * sigmoid_f32(hc_inject_4[c]);
                const float r = __bfloat162float(R_hc_inout[c * H + row]);
                R_hc_inout[c * H + row] = __float2bfloat16_rn(fmaf(w, total, r));
            }
        }
    }
}

// =============================================================================
// 4. P2 Format-Agnostic Decode Fusions (T = 1, -449 Launches/tok!)
// =============================================================================

// P2-1: Fused Post-Block HC Residual Combine + Next 4-Stream Grouped RMSNorm
__global__ void hc_post_combine_rmsnorm_fused_t1_kernel(
    __nv_bfloat16* __restrict__ R_inout,
    const __nv_bfloat16* __restrict__ y_prev,
    const float* __restrict__ inject_prev,
    const float* __restrict__ w_norm_next,
    __nv_bfloat16* __restrict__ xn_out,
    float eps) {
    const int c   = static_cast<int>(blockIdx.x);  // 0..3
    const int tid = threadIdx.x;                   // 0..255 (8 elems/thread = 2048)
    const int off = c * 2048;

    const float inj_w = (y_prev != nullptr && inject_prev != nullptr)
                            ? (2.0f * sigmoid_f32(inject_prev[c]))
                            : 0.0f;
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        float r = __bfloat162float(R_inout[off + d]);
        if (y_prev != nullptr) {
            r = fmaf(inj_w, __bfloat162float(y_prev[d]), r);
            const __nv_bfloat16 rb = __float2bfloat16_rn(r);
            R_inout[off + d] = rb;
            r = __bfloat162float(rb);
        }
        vals[i] = r;
        ss = fmaf(r, r, ss);
    }
    ss = warp_reduce_sum_32(ss);
    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum_32(v);
        if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = smem[0];

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        xn_out[off + d] = __float2bfloat16_rn(vals[i] * inv * w_norm_next[off + d]);
    }
}

// Fused HC Down+Inject NVFP4 GEMV [260 or 256, 8192] + SiLU(v*0.25) + Inject*0.25
template <int kWarpsPerBlock>
__global__ void gemv_nvfp4_hc_down_silu_split_t1_kernel(
    const __nv_bfloat16* __restrict__ xn,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int N_total,
    int K) {
    extern __shared__ std::uint32_t smem_x_h2[];
    stage_x_bf16_to_smem_h2_wht(xn, smem_x_h2, K, 0);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row >= N_total) return;

    const int k_vec = K >> 5;
    const uint4* w_vec = reinterpret_cast<const uint4*>(W_fp4) + static_cast<std::size_t>(row) * k_vec;
    const std::uint16_t* s_vec = reinterpret_cast<const std::uint16_t*>(W_scales) + static_cast<std::size_t>(row) * k_vec;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(smem_x_h2);

    float acc = 0.0f;
    for (int idx = lane; idx < k_vec; idx += 32) {
        const uint4 wv = ld_nc_na_256B_u4(&w_vec[idx]);
        const float2 sf = decode_e4m3x2_to_f2(ld_nc_na_256B_u16(&s_vec[idx]));
        const uint4 xv0 = x_u4[idx * 4 + 0];
        const uint4 xv1 = x_u4[idx * 4 + 1];
        const uint4 xv2 = x_u4[idx * 4 + 2];
        const uint4 xv3 = x_u4[idx * 4 + 3];
        const float da =
            dot_e2m1x8_h2x4(wv.x, u32_as_h2(xv0.x), u32_as_h2(xv0.y), u32_as_h2(xv0.z), u32_as_h2(xv0.w)) +
            dot_e2m1x8_h2x4(wv.y, u32_as_h2(xv1.x), u32_as_h2(xv1.y), u32_as_h2(xv1.z), u32_as_h2(xv1.w));
        const float db =
            dot_e2m1x8_h2x4(wv.z, u32_as_h2(xv2.x), u32_as_h2(xv2.y), u32_as_h2(xv2.z), u32_as_h2(xv2.w)) +
            dot_e2m1x8_h2x4(wv.w, u32_as_h2(xv3.x), u32_as_h2(xv3.y), u32_as_h2(xv3.z), u32_as_h2(xv3.w));
        acc = fmaf(da, sf.x, acc);
        acc = fmaf(db, sf.y, acc);
    }

    acc = warp_reduce_sum_32(acc) * (tensor_scale * 0.25f);
    if (lane == 0) {
        if (row < 256) {
            lo_out[row] = __float2bfloat16_rn(silu_f32(acc));
        } else if (inject_out != nullptr) {
            inject_out[row - 256] = acc;
        }
    }
}

// Fused HC Up NVFP4 GEMV [8192, 256] + 4-Stream Pre-Gate Mean -> x_out [2048]
// 8 lanes/col (8 * 32 = 256), 4 cols/warp, 4 warps/CTA = 16 cols/CTA -> 128 CTAs!
__global__ void gemv_nvfp4_hc_up_pre_gate_mean_t1_kernel(
    const __nv_bfloat16* __restrict__ lo,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    const __nv_bfloat16* __restrict__ xn,
    __nv_bfloat16* __restrict__ x_out) {
    __shared__ std::uint32_t smem_lo_h2[128];  // 256 half = 512 B
    if (threadIdx.x < 128) {
        const float2 f = __bfloat1622float2(u32_as_bf162(reinterpret_cast<const std::uint32_t*>(lo)[threadIdx.x]));
        smem_lo_h2[threadIdx.x] = h2_as_u32(__floats2half2_rn(f.x, f.y));
    }
    __syncthreads();

    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int sub_col  = lane >> 3;  // 0..3
    const int sub_lane = lane & 7;   // 0..7 (32 weights/lane -> 256)
    const int d = (static_cast<int>(blockIdx.x) * 4 + warp_id) * 4 + sub_col;
    if (d >= 2048) return;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(smem_lo_h2);
    const uint4 xv0 = x_u4[sub_lane * 4 + 0];
    const uint4 xv1 = x_u4[sub_lane * 4 + 1];
    const uint4 xv2 = x_u4[sub_lane * 4 + 2];
    const uint4 xv3 = x_u4[sub_lane * 4 + 3];

    const uint4* w_all = reinterpret_cast<const uint4*>(W_fp4);
    const std::uint16_t* s_all = reinterpret_cast<const std::uint16_t*>(W_scales);

    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int row = c * 2048 + d;
        const std::size_t off = static_cast<std::size_t>(row) * 8u + static_cast<std::size_t>(sub_lane);
        const uint4 wv = ld_nc_na_256B_u4(&w_all[off]);
        const float2 sf = decode_e4m3x2_to_f2(ld_nc_na_256B_u16(&s_all[off]));
        const float da =
            dot_e2m1x8_h2x4(wv.x, u32_as_h2(xv0.x), u32_as_h2(xv0.y), u32_as_h2(xv0.z), u32_as_h2(xv0.w)) +
            dot_e2m1x8_h2x4(wv.y, u32_as_h2(xv1.x), u32_as_h2(xv1.y), u32_as_h2(xv1.z), u32_as_h2(xv1.w));
        const float db =
            dot_e2m1x8_h2x4(wv.z, u32_as_h2(xv2.x), u32_as_h2(xv2.y), u32_as_h2(xv2.z), u32_as_h2(xv2.w)) +
            dot_e2m1x8_h2x4(wv.w, u32_as_h2(xv3.x), u32_as_h2(xv3.y), u32_as_h2(xv3.z), u32_as_h2(xv3.w));
        const float gate_v = warp_reduce_sum_8(fmaf(da, sf.x, db * sf.y)) * tensor_scale;
        if (sub_lane == 0) {
            sum = fmaf(__bfloat162float(xn[row]), sigmoid_f32(gate_v), sum);
        }
    }
    if (sub_lane == 0) {
        x_out[d] = __float2bfloat16_rn(sum * 0.25f);
    }
}

// P2-2: Fused GDN in_proj_ba [64, 2048] BF16 GEMV + beta/g Gate Compute (32 CTAs, 2 warps/CTA!)
__global__ void gdn_in_proj_ba_gate_fused_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W_ba,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out) {
    const int warp_id = threadIdx.x >> 5;  // 0 = beta (row h), 1 = alpha (row 32+h)
    const int lane    = threadIdx.x & 31;
    const int h       = static_cast<int>(blockIdx.x);  // 0..31
    if (h >= 32) return;

    const int row = warp_id * 32 + h;
    const uint4* w_vec = reinterpret_cast<const uint4*>(W_ba) + static_cast<std::size_t>(row) * 256u;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int i = lane; i < 256; i += 32) {
        const uint4 wv = ld_nc_na_256B_u4(&w_vec[i]);
        const uint4 xv = x_vec[i];
        const float2 w0 = __bfloat1622float2(u32_as_bf162(wv.x));
        const float2 x0 = __bfloat1622float2(u32_as_bf162(xv.x));
        const float2 w1 = __bfloat1622float2(u32_as_bf162(wv.y));
        const float2 x1 = __bfloat1622float2(u32_as_bf162(xv.y));
        const float2 w2 = __bfloat1622float2(u32_as_bf162(wv.z));
        const float2 x2 = __bfloat1622float2(u32_as_bf162(xv.z));
        const float2 w3 = __bfloat1622float2(u32_as_bf162(wv.w));
        const float2 x3 = __bfloat1622float2(u32_as_bf162(xv.w));
        acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc);
        acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc);
        acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc);
    }
    acc = warp_reduce_sum_32(acc);
    if (lane == 0) {
        if (warp_id == 0) {
            beta_out[h] = sigmoid_f32(acc);
        } else {
            g_out[h] = softplus_f32(acc + dt_bias[h]) * ssm_a[h];
        }
    }
}

// P2-3: Fused GDN Decode (32x128x128 FP32 state) + Head RMSNorm(128) + Sigmoid(z)
// 32 CTAs (1/head), 512 threads (16 warps -> 8 rows of dv per warp, float4 coalesced!)
__global__ void gdn_decode_norm_sigmoid_gate_fused_t1_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ ssm_norm,
    float* __restrict__ state_inout,
    __nv_bfloat16* __restrict__ out,
    float rms_eps,
    float l2_eps) {
    const int hv      = static_cast<int>(blockIdx.x);  // 0..31
    const int hk      = hv >> 1;                       // 0..15 (GQA 2:1)
    const int warp_id = threadIdx.x >> 5;              // 0..15
    const int lane    = threadIdx.x & 31;              // 0..31 (4 dk elems/lane = 128)
    const int dv0     = warp_id * 8;
    const int dk0     = lane * 4;

    const std::size_t qk_off = static_cast<std::size_t>(hk) * 128u + static_cast<std::size_t>(dk0);
    const uint2 q_raw = *reinterpret_cast<const uint2*>(q + qk_off);
    const uint2 k_raw = *reinterpret_cast<const uint2*>(k + qk_off);
    const float2 q01 = __bfloat1622float2(u32_as_bf162(q_raw.x));
    const float2 q23 = __bfloat1622float2(u32_as_bf162(q_raw.y));
    const float2 k01 = __bfloat1622float2(u32_as_bf162(k_raw.x));
    const float2 k23 = __bfloat1622float2(u32_as_bf162(k_raw.y));

    const float k_inv = rsqrtf(warp_reduce_sum_32(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + l2_eps);
    const float q_inv = rsqrtf(warp_reduce_sum_32(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + l2_eps) * 0.08838834764831845f;
    const float kr0 = k01.x * k_inv, kr1 = k01.y * k_inv, kr2 = k23.x * k_inv, kr3 = k23.y * k_inv;
    const float qr0 = q01.x * q_inv, qr1 = q01.y * q_inv, qr2 = q23.x * q_inv, qr3 = q23.y * q_inv;

    const float alpha    = __expf(g[hv]);
    const float beta_val = beta[hv];

    float* s_head = state_inout + static_cast<std::size_t>(hv) * (128u * 128u);
    const __nv_bfloat16* v_head = v + static_cast<std::size_t>(hv) * 128u;

    __shared__ float smem_o[128];
    __shared__ float smem_ss[4];

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int dv = dv0 + r;
        float4* s_ptr = reinterpret_cast<float4*>(s_head + static_cast<std::size_t>(dv) * 128u + dk0);
        float4 sv = *s_ptr;
        const float sk = warp_reduce_sum_32(fmaf(sv.x, kr0, fmaf(sv.y, kr1, fmaf(sv.z, kr2, sv.w * kr3))));
        const float v_val = __bfloat162float(v_head[dv]);
        const float delta = beta_val * (v_val - alpha * sk);
        sv.x = fmaf(alpha, sv.x, delta * kr0);
        sv.y = fmaf(alpha, sv.y, delta * kr1);
        sv.z = fmaf(alpha, sv.z, delta * kr2);
        sv.w = fmaf(alpha, sv.w, delta * kr3);
        *s_ptr = sv;
        const float o_val = warp_reduce_sum_32(fmaf(sv.x, qr0, fmaf(sv.y, qr1, fmaf(sv.z, qr2, sv.w * qr3))));
        if (lane == 0) smem_o[dv] = o_val;
    }
    __syncthreads();

    // Head-wise RMSNorm(128) + Sigmoid(z) using first 128 threads (4 warps)
    if (threadIdx.x < 128) {
        const int d = threadIdx.x;
        const float ov = smem_o[d];
        const float wss = warp_reduce_sum_32(ov * ov);
        if (lane == 0) smem_ss[warp_id] = wss;
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        const int d = threadIdx.x;
        const float total_ss = smem_ss[0] + smem_ss[1] + smem_ss[2] + smem_ss[3];
        const float inv_rms  = rsqrtf(total_ss * (1.0f / 128.0f) + rms_eps);
        const std::size_t out_off = static_cast<std::size_t>(hv) * 128u + static_cast<std::size_t>(d);
        const float zv = __bfloat162float(z[out_off]);
        out[out_off] = __float2bfloat16_rn(smem_o[d] * inv_rms * ssm_norm[d] * sigmoid_f32(zv));
    }
}

// Exact Register-Resident Multi-Token GDN + Fused Head RMSNorm(128) + Sigmoid(z)
// 32 CTAs (1/head), 512 threads: keeps all 128x128 FP32 state in 32 regs/thread across t=0..T-1!
// 100% bit-identical to T x gdn_decode_norm_sigmoid_gate_fused_t1 with only 1 DRAM state read+write!
__global__ void gdn_prefill_exact_norm_sigmoid_fused_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ ssm_norm,
    float* __restrict__ state_inout,
    __nv_bfloat16* __restrict__ out,
    int T,
    float rms_eps,
    float l2_eps) {
    const int hv      = static_cast<int>(blockIdx.x);  // 0..31
    const int hk      = hv >> 1;                       // 0..15 (GQA 2:1)
    const int warp_id = threadIdx.x >> 5;              // 0..15
    const int lane    = threadIdx.x & 31;              // 0..31
    const int dv0     = warp_id * 8;
    const int dk0     = lane * 4;

    float* s_head = state_inout + static_cast<std::size_t>(hv) * (128u * 128u);
    float4 sv[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        sv[r] = *reinterpret_cast<const float4*>(s_head + static_cast<std::size_t>(dv0 + r) * 128u + dk0);
    }

    __shared__ float smem_o[128];
    __shared__ float smem_ss[4];
    const float norm_w_d = (threadIdx.x < 128) ? ssm_norm[threadIdx.x] : 0.0f;

    for (int t = 0; t < T; ++t) {
        const std::size_t qk_off =
            static_cast<std::size_t>(t) * 2048u + static_cast<std::size_t>(hk) * 128u + static_cast<std::size_t>(dk0);
        const uint2 q_raw = *reinterpret_cast<const uint2*>(q + qk_off);
        const uint2 k_raw = *reinterpret_cast<const uint2*>(k + qk_off);
        const float2 q01 = __bfloat1622float2(u32_as_bf162(q_raw.x));
        const float2 q23 = __bfloat1622float2(u32_as_bf162(q_raw.y));
        const float2 k01 = __bfloat1622float2(u32_as_bf162(k_raw.x));
        const float2 k23 = __bfloat1622float2(u32_as_bf162(k_raw.y));

        const float k_inv = rsqrtf(warp_reduce_sum_32(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + l2_eps);
        const float q_inv = rsqrtf(warp_reduce_sum_32(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + l2_eps) * 0.08838834764831845f;
        const float kr0 = k01.x * k_inv, kr1 = k01.y * k_inv, kr2 = k23.x * k_inv, kr3 = k23.y * k_inv;
        const float qr0 = q01.x * q_inv, qr1 = q01.y * q_inv, qr2 = q23.x * q_inv, qr3 = q23.y * q_inv;

        const float alpha    = __expf(g[static_cast<std::size_t>(t) * 32u + static_cast<std::size_t>(hv)]);
        const float beta_val = beta[static_cast<std::size_t>(t) * 32u + static_cast<std::size_t>(hv)];
        const __nv_bfloat16* v_head = v + static_cast<std::size_t>(t) * 4096u + static_cast<std::size_t>(hv) * 128u;

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int dv = dv0 + r;
            const float sk = warp_reduce_sum_32(fmaf(sv[r].x, kr0, fmaf(sv[r].y, kr1, fmaf(sv[r].z, kr2, sv[r].w * kr3))));
            const float v_val = __bfloat162float(v_head[dv]);
            const float delta = beta_val * (v_val - alpha * sk);
            sv[r].x = fmaf(alpha, sv[r].x, delta * kr0);
            sv[r].y = fmaf(alpha, sv[r].y, delta * kr1);
            sv[r].z = fmaf(alpha, sv[r].z, delta * kr2);
            sv[r].w = fmaf(alpha, sv[r].w, delta * kr3);
            const float o_val = warp_reduce_sum_32(fmaf(sv[r].x, qr0, fmaf(sv[r].y, qr1, fmaf(sv[r].z, qr2, sv[r].w * qr3))));
            if (lane == 0) smem_o[dv] = o_val;
        }
        __syncthreads();

        if (threadIdx.x < 128) {
            const int d = threadIdx.x;
            const float ov = smem_o[d];
            const float wss = warp_reduce_sum_32(ov * ov);
            if (lane == 0) smem_ss[warp_id] = wss;
        }
        __syncthreads();
        if (threadIdx.x < 128) {
            const int d = threadIdx.x;
            const float total_ss = smem_ss[0] + smem_ss[1] + smem_ss[2] + smem_ss[3];
            const float inv_rms  = rsqrtf(total_ss * (1.0f / 128.0f) + rms_eps);
            const std::size_t out_off =
                static_cast<std::size_t>(t) * 4096u + static_cast<std::size_t>(hv) * 128u + static_cast<std::size_t>(d);
            const float zv = __bfloat162float(z[out_off]);
            out[out_off] = __float2bfloat16_rn(smem_o[d] * inv_rms * norm_w_d * sigmoid_f32(zv));
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        *reinterpret_cast<float4*>(s_head + static_cast<std::size_t>(dv0 + r) * 128u + dk0) = sv[r];
    }
}

// Fused QSA Q[8192]+K[512]+V[512] Single-Launch NVFP4 GEMV (total 9216 rows, 2 rows/warp = 1152 CTAs!)
__global__ void gemv_nvfp4_qsa_qkv_fused_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ Wq_fp4, const std::uint8_t* __restrict__ Wq_sc, float q_ts,
    const std::uint8_t* __restrict__ Wk_fp4, const std::uint8_t* __restrict__ Wk_sc, float k_ts,
    const std::uint8_t* __restrict__ Wv_fp4, const std::uint8_t* __restrict__ Wv_sc, float v_ts,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out) {
    __shared__ std::uint32_t smem_x_h2[1024];  // 2048 half = 4096 B
    stage_x_bf16_to_smem_h2_wht(x, smem_x_h2, 2048, 0);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int grow0   = (static_cast<int>(blockIdx.x) * 4 + warp_id) * 2;
    if (grow0 >= 9216) return;

    const std::uint8_t* W_fp4;
    const std::uint8_t* W_sc;
    float ts;
    __nv_bfloat16* y_dst;
    int lrow0;
    if (grow0 < 8192) {
        W_fp4 = Wq_fp4; W_sc = Wq_sc; ts = q_ts; y_dst = q_out; lrow0 = grow0;
    } else if (grow0 < 8704) {
        W_fp4 = Wk_fp4; W_sc = Wk_sc; ts = k_ts; y_dst = k_out; lrow0 = grow0 - 8192;
    } else {
        W_fp4 = Wv_fp4; W_sc = Wv_sc; ts = v_ts; y_dst = v_out; lrow0 = grow0 - 8704;
    }

    const int k_vec = 64;  // 2048 / 32
    const uint4* w0_vec = reinterpret_cast<const uint4*>(W_fp4) + static_cast<std::size_t>(lrow0) * k_vec;
    const std::uint16_t* s0_vec = reinterpret_cast<const std::uint16_t*>(W_sc) + static_cast<std::size_t>(lrow0) * k_vec;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(smem_x_h2);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = lane; idx < k_vec; idx += 32) {
        const uint4 xv0 = x_u4[idx * 4 + 0];
        const uint4 xv1 = x_u4[idx * 4 + 1];
        const uint4 xv2 = x_u4[idx * 4 + 2];
        const uint4 xv3 = x_u4[idx * 4 + 3];

        const uint4 wv0 = ld_nc_na_256B_u4(&w0_vec[idx]);
        const float2 sf0 = decode_e4m3x2_to_f2(ld_nc_na_256B_u16(&s0_vec[idx]));
        acc0 = fmaf(dot_e2m1x8_h2x4(wv0.x, u32_as_h2(xv0.x), u32_as_h2(xv0.y), u32_as_h2(xv0.z), u32_as_h2(xv0.w)) +
                    dot_e2m1x8_h2x4(wv0.y, u32_as_h2(xv1.x), u32_as_h2(xv1.y), u32_as_h2(xv1.z), u32_as_h2(xv1.w)), sf0.x, acc0);
        acc0 = fmaf(dot_e2m1x8_h2x4(wv0.z, u32_as_h2(xv2.x), u32_as_h2(xv2.y), u32_as_h2(xv2.z), u32_as_h2(xv2.w)) +
                    dot_e2m1x8_h2x4(wv0.w, u32_as_h2(xv3.x), u32_as_h2(xv3.y), u32_as_h2(xv3.z), u32_as_h2(xv3.w)), sf0.y, acc0);

        const uint4 wv1 = ld_nc_na_256B_u4(&w0_vec[k_vec + idx]);
        const float2 sf1 = decode_e4m3x2_to_f2(ld_nc_na_256B_u16(&s0_vec[k_vec + idx]));
        acc1 = fmaf(dot_e2m1x8_h2x4(wv1.x, u32_as_h2(xv0.x), u32_as_h2(xv0.y), u32_as_h2(xv0.z), u32_as_h2(xv0.w)) +
                    dot_e2m1x8_h2x4(wv1.y, u32_as_h2(xv1.x), u32_as_h2(xv1.y), u32_as_h2(xv1.z), u32_as_h2(xv1.w)), sf1.x, acc1);
        acc1 = fmaf(dot_e2m1x8_h2x4(wv1.z, u32_as_h2(xv2.x), u32_as_h2(xv2.y), u32_as_h2(xv2.z), u32_as_h2(xv2.w)) +
                    dot_e2m1x8_h2x4(wv1.w, u32_as_h2(xv3.x), u32_as_h2(xv3.y), u32_as_h2(xv3.z), u32_as_h2(xv3.w)), sf1.y, acc1);
    }

    acc0 = warp_reduce_sum_32(acc0) * ts;
    acc1 = warp_reduce_sum_32(acc1) * ts;
    if (lane == 0) {
        y_dst[lrow0 + 0] = __float2bfloat16_rn(acc0);
        y_dst[lrow0 + 1] = __float2bfloat16_rn(acc1);
    }
}

// Fused Sigmoid-Gate Input + NVFP4 GEMV (for QSA o_proj [2048, 4096], -10L/tok!)
__global__ void gemv_nvfp4_gated_input_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    extern __shared__ std::uint32_t smem_x_h2[];
    const std::uint32_t* x_u32 = reinterpret_cast<const std::uint32_t*>(x);
    const std::uint32_t* g_u32 = reinterpret_cast<const std::uint32_t*>(gate);
    const int k_pairs = K >> 1;
    for (int i = threadIdx.x; i < k_pairs; i += blockDim.x) {
        const float2 xf = __bfloat1622float2(u32_as_bf162(x_u32[i]));
        const float2 gf = __bfloat1622float2(u32_as_bf162(g_u32[i]));
        smem_x_h2[i] = h2_as_u32(__floats2half2_rn(xf.x * sigmoid_f32(gf.x), xf.y * sigmoid_f32(gf.y)));
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * 4 + warp_id) * 2;
    if (row0 >= N) return;
    const bool has_row1 = (row0 + 1 < N);

    const int k_vec = K >> 5;
    const uint4* w0_vec = reinterpret_cast<const uint4*>(W_fp4) + static_cast<std::size_t>(row0) * k_vec;
    const std::uint16_t* s0_vec = reinterpret_cast<const std::uint16_t*>(W_scales) + static_cast<std::size_t>(row0) * k_vec;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(smem_x_h2);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = lane; idx < k_vec; idx += 32) {
        const uint4 xv0 = x_u4[idx * 4 + 0];
        const uint4 xv1 = x_u4[idx * 4 + 1];
        const uint4 xv2 = x_u4[idx * 4 + 2];
        const uint4 xv3 = x_u4[idx * 4 + 3];

        const uint4 wv0 = ld_nc_na_256B_u4(&w0_vec[idx]);
        const float2 sf0 = decode_e4m3x2_to_f2(ld_nc_na_256B_u16(&s0_vec[idx]));
        acc0 = fmaf(dot_e2m1x8_h2x4(wv0.x, u32_as_h2(xv0.x), u32_as_h2(xv0.y), u32_as_h2(xv0.z), u32_as_h2(xv0.w)) +
                    dot_e2m1x8_h2x4(wv0.y, u32_as_h2(xv1.x), u32_as_h2(xv1.y), u32_as_h2(xv1.z), u32_as_h2(xv1.w)), sf0.x, acc0);
        acc0 = fmaf(dot_e2m1x8_h2x4(wv0.z, u32_as_h2(xv2.x), u32_as_h2(xv2.y), u32_as_h2(xv2.z), u32_as_h2(xv2.w)) +
                    dot_e2m1x8_h2x4(wv0.w, u32_as_h2(xv3.x), u32_as_h2(xv3.y), u32_as_h2(xv3.z), u32_as_h2(xv3.w)), sf0.y, acc0);
        if (has_row1) {
            const uint4 wv1 = ld_nc_na_256B_u4(&w0_vec[k_vec + idx]);
            const float2 sf1 = decode_e4m3x2_to_f2(ld_nc_na_256B_u16(&s0_vec[k_vec + idx]));
            acc1 = fmaf(dot_e2m1x8_h2x4(wv1.x, u32_as_h2(xv0.x), u32_as_h2(xv0.y), u32_as_h2(xv0.z), u32_as_h2(xv0.w)) +
                        dot_e2m1x8_h2x4(wv1.y, u32_as_h2(xv1.x), u32_as_h2(xv1.y), u32_as_h2(xv1.z), u32_as_h2(xv1.w)), sf1.x, acc1);
            acc1 = fmaf(dot_e2m1x8_h2x4(wv1.z, u32_as_h2(xv2.x), u32_as_h2(xv2.y), u32_as_h2(xv2.z), u32_as_h2(xv2.w)) +
                        dot_e2m1x8_h2x4(wv1.w, u32_as_h2(xv3.x), u32_as_h2(xv3.y), u32_as_h2(xv3.z), u32_as_h2(xv3.w)), sf1.y, acc1);
        }
    }
    acc0 = warp_reduce_sum_32(acc0) * tensor_scale;
    if (has_row1) acc1 = warp_reduce_sum_32(acc1) * tensor_scale;
    if (lane == 0) {
        y[row0] = __float2bfloat16_rn(acc0);
        if (has_row1) y[row0 + 1] = __float2bfloat16_rn(acc1);
    }
}

// Fused Shared Expert Gate[512,2048] + Up[512,2048] + SiLU + Shared Gate Scalar (-120L/tok!)
// 128 CTAs for Gate+Up (4 rows/CTA) + 1 extra CTA (blockIdx.x == 128) for shared_gate_inp dot!
__global__ void gemv_nvfp4_shared_gate_up_silu_fused_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ Wg_fp4, const std::uint8_t* __restrict__ Wg_sc, float g_ts,
    const std::uint8_t* __restrict__ Wu_fp4, const std::uint8_t* __restrict__ Wu_sc, float u_ts,
    const float* __restrict__ shared_gate_inp,
    __nv_bfloat16* __restrict__ act_out,
    float* __restrict__ shared_w_out) {
    if (blockIdx.x == 128) {
        float acc = 0.0f;
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
            acc = fmaf(__bfloat162float(x[i]), shared_gate_inp[i], acc);
        }
        acc = warp_reduce_sum_32(acc);
        __shared__ float smem_s[4];
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        if (lane == 0) smem_s[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 4) ? smem_s[lane] : 0.0f;
            v = warp_reduce_sum_32(v);
            if (lane == 0) shared_w_out[0] = sigmoid_f32(v);
        }
        return;
    }

    __shared__ std::uint32_t smem_x_h2[1024];
    stage_x_bf16_to_smem_h2_wht(x, smem_x_h2, 2048, 0);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (row >= 512) return;

    const int k_vec = 64;
    const uint4* wg_vec = reinterpret_cast<const uint4*>(Wg_fp4) + static_cast<std::size_t>(row) * k_vec;
    const std::uint16_t* sg_vec = reinterpret_cast<const std::uint16_t*>(Wg_sc) + static_cast<std::size_t>(row) * k_vec;
    const uint4* wu_vec = reinterpret_cast<const uint4*>(Wu_fp4) + static_cast<std::size_t>(row) * k_vec;
    const std::uint16_t* su_vec = reinterpret_cast<const std::uint16_t*>(Wu_sc) + static_cast<std::size_t>(row) * k_vec;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(smem_x_h2);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int idx = lane; idx < k_vec; idx += 32) {
        const uint4 xv0 = x_u4[idx * 4 + 0];
        const uint4 xv1 = x_u4[idx * 4 + 1];
        const uint4 xv2 = x_u4[idx * 4 + 2];
        const uint4 xv3 = x_u4[idx * 4 + 3];

        const uint4 wg = ld_nc_na_256B_u4(&wg_vec[idx]);
        const float2 sg = decode_e4m3x2_to_f2(ld_nc_na_256B_u16(&sg_vec[idx]));
        acc_g = fmaf(dot_e2m1x8_h2x4(wg.x, u32_as_h2(xv0.x), u32_as_h2(xv0.y), u32_as_h2(xv0.z), u32_as_h2(xv0.w)) +
                     dot_e2m1x8_h2x4(wg.y, u32_as_h2(xv1.x), u32_as_h2(xv1.y), u32_as_h2(xv1.z), u32_as_h2(xv1.w)), sg.x, acc_g);
        acc_g = fmaf(dot_e2m1x8_h2x4(wg.z, u32_as_h2(xv2.x), u32_as_h2(xv2.y), u32_as_h2(xv2.z), u32_as_h2(xv2.w)) +
                     dot_e2m1x8_h2x4(wg.w, u32_as_h2(xv3.x), u32_as_h2(xv3.y), u32_as_h2(xv3.z), u32_as_h2(xv3.w)), sg.y, acc_g);

        const uint4 wu = ld_nc_na_256B_u4(&wu_vec[idx]);
        const float2 su = decode_e4m3x2_to_f2(ld_nc_na_256B_u16(&su_vec[idx]));
        acc_u = fmaf(dot_e2m1x8_h2x4(wu.x, u32_as_h2(xv0.x), u32_as_h2(xv0.y), u32_as_h2(xv0.z), u32_as_h2(xv0.w)) +
                     dot_e2m1x8_h2x4(wu.y, u32_as_h2(xv1.x), u32_as_h2(xv1.y), u32_as_h2(xv1.z), u32_as_h2(xv1.w)), su.x, acc_u);
        acc_u = fmaf(dot_e2m1x8_h2x4(wu.z, u32_as_h2(xv2.x), u32_as_h2(xv2.y), u32_as_h2(xv2.z), u32_as_h2(xv2.w)) +
                     dot_e2m1x8_h2x4(wu.w, u32_as_h2(xv3.x), u32_as_h2(xv3.y), u32_as_h2(xv3.z), u32_as_h2(xv3.w)), su.y, acc_u);
    }

    acc_g = warp_reduce_sum_32(acc_g) * g_ts;
    acc_u = warp_reduce_sum_32(acc_u) * u_ts;
    if (lane == 0) {
        act_out[row] = __float2bfloat16_rn(silu_f32(acc_g) * acc_u);
    }
}

__global__ void argmax_bf16_t1_kernel(
    const __nv_bfloat16* __restrict__ logits, int V, int* __restrict__ d_best_idx) {
    float best_v = -1e30f;
    int   best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = __bfloat162float(logits[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float pv = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int   pi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (pv > best_v || (pv == best_v && pi < best_i)) { best_v = pv; best_i = pi; }
    }
    __shared__ float sv[8];
    __shared__ int   si[8];
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? sv[lane] : -1e30f;
        int   bi = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float pv = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   pi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
        }
        if (lane == 0) d_best_idx[0] = bi;
    }
}

// =============================================================================
// 5. Tensor Core MMA Prefill (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32)
// =============================================================================
__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void load_a_tile_wht_smem_f16(
    const __nv_bfloat16* __restrict__ X,
    std::uint32_t a_smem[16][36],
    int m_base, int m_valid, int k_base, int K, int wht_block) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int k_u32_stride = K >> 1;
    const int k_u32_base   = k_base >> 1;
    const std::uint32_t* X_u32 = reinterpret_cast<const std::uint32_t*>(X);

#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int r = warp_id + step * 4;
        if (r < m_valid) {
            const std::uint32_t raw = X_u32[static_cast<std::size_t>(m_base + r) * k_u32_stride + k_u32_base + lane];
            const float2 f = __bfloat1622float2(u32_as_bf162(raw));
            float v0 = f.x, v1 = f.y;
            wht_warp_pair_f32(v0, v1, lane, wht_block);
            a_smem[r][lane] = h2_as_u32(__floats2half2_rn(v0, v1));
        } else {
            a_smem[r][lane] = 0u;
        }
    }
}

template <bool kIsHq3>
__device__ __forceinline__ void load_b_tile_hq_smem_f16(
    const std::uint8_t* __restrict__ W_qlo,
    const std::uint8_t* __restrict__ W_qhi,
    const std::uint16_t* __restrict__ W_scales,
    std::uint32_t b_smem[64][36],
    int n_base, int N, int k_base, int K) {
    const int tid   = threadIdx.x;
    const int b_row = tid >> 1;
    const int b_grp = tid & 1;
    const int n_idx = n_base + b_row;
    const int dst_c = b_grp * 16;

    if (n_idx < N) {
        const int k_grp_total = K >> 5;
        const int g_idx       = (k_base >> 5) + b_grp;
        const std::size_t lin_g = static_cast<std::size_t>(n_idx) * static_cast<std::size_t>(k_grp_total) + static_cast<std::size_t>(g_idx);

        const uint2 wl = ld_nc_na_256B_u2(reinterpret_cast<const uint2*>(W_qlo) + lin_g);
        const __half2 sc_h2 = __half2half2(__ushort_as_half(ld_nc_na_256B_u16(W_scales + lin_g)));

        if constexpr (!kIsHq3) {
            const std::uint32_t w0 = wl.x, w1 = wl.y;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                b_smem[b_row][dst_c + j]     = h2_as_u32(__hmul2(decode_hq2_pair(w0 >> (j * 4)), sc_h2));
                b_smem[b_row][dst_c + 8 + j] = h2_as_u32(__hmul2(decode_hq2_pair(w1 >> (j * 4)), sc_h2));
            }
        } else {
            const std::uint32_t wh = ld_nc_na_256B_u32(reinterpret_cast<const std::uint32_t*>(W_qhi) + lin_g);
            const std::uint32_t w0 = wl.x, w1 = wl.y, h0 = wh, h1 = wh >> 16;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                b_smem[b_row][dst_c + j]     = h2_as_u32(__hmul2(decode_hq3_pair(w0 >> (j * 4), h0 >> (j * 2)), sc_h2));
                b_smem[b_row][dst_c + 8 + j] = h2_as_u32(__hmul2(decode_hq3_pair(w1 >> (j * 4), h1 >> (j * 2)), sc_h2));
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) b_smem[b_row][dst_c + j] = 0u;
    }
}

__device__ __forceinline__ void load_b_tile_nvfp4_smem_f16(
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    std::uint32_t b_smem[64][36],
    int n_base, int N, int k_base, int K) {
    const int tid   = threadIdx.x;
    const int b_row = tid >> 1;
    const int b_grp = tid & 1;
    const int n_idx = n_base + b_row;
    const int dst_c = b_grp * 16;

    if (n_idx < N) {
        const int k_vec_total = K >> 5;
        const int g_idx       = (k_base >> 5) + b_grp;
        const std::size_t lin = static_cast<std::size_t>(n_idx) * static_cast<std::size_t>(k_vec_total) + static_cast<std::size_t>(g_idx);

        const uint4 wv = ld_nc_na_256B_u4(reinterpret_cast<const uint4*>(W_fp4) + lin);
        const __half2 sc01 = decode_e4m3x2_to_h2(ld_nc_na_256B_u16(reinterpret_cast<const std::uint16_t*>(W_scales) + lin));
        const __half2 s0 = __half2half2(__low2half(sc01));
        const __half2 s1 = __half2half2(__high2half(sc01));

        __half2 h0, h1, h2, h3;
        decode_e2m1x8_to_h2x4(wv.x, h0, h1, h2, h3);
        b_smem[b_row][dst_c + 0] = h2_as_u32(__hmul2(h0, s0));
        b_smem[b_row][dst_c + 1] = h2_as_u32(__hmul2(h1, s0));
        b_smem[b_row][dst_c + 2] = h2_as_u32(__hmul2(h2, s0));
        b_smem[b_row][dst_c + 3] = h2_as_u32(__hmul2(h3, s0));

        decode_e2m1x8_to_h2x4(wv.y, h0, h1, h2, h3);
        b_smem[b_row][dst_c + 4] = h2_as_u32(__hmul2(h0, s0));
        b_smem[b_row][dst_c + 5] = h2_as_u32(__hmul2(h1, s0));
        b_smem[b_row][dst_c + 6] = h2_as_u32(__hmul2(h2, s0));
        b_smem[b_row][dst_c + 7] = h2_as_u32(__hmul2(h3, s0));

        decode_e2m1x8_to_h2x4(wv.z, h0, h1, h2, h3);
        b_smem[b_row][dst_c + 8]  = h2_as_u32(__hmul2(h0, s1));
        b_smem[b_row][dst_c + 9]  = h2_as_u32(__hmul2(h1, s1));
        b_smem[b_row][dst_c + 10] = h2_as_u32(__hmul2(h2, s1));
        b_smem[b_row][dst_c + 11] = h2_as_u32(__hmul2(h3, s1));

        decode_e2m1x8_to_h2x4(wv.w, h0, h1, h2, h3);
        b_smem[b_row][dst_c + 12] = h2_as_u32(__hmul2(h0, s1));
        b_smem[b_row][dst_c + 13] = h2_as_u32(__hmul2(h1, s1));
        b_smem[b_row][dst_c + 14] = h2_as_u32(__hmul2(h2, s1));
        b_smem[b_row][dst_c + 15] = h2_as_u32(__hmul2(h3, s1));
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) b_smem[b_row][dst_c + j] = 0u;
    }
}

__device__ __forceinline__ void warp_mma_16x16x64_f16(
    const std::uint32_t a_smem[16][36],
    const std::uint32_t b_smem[64][36],
    int warp_n, int lane,
    float& c00, float& c01, float& c02, float& c03,
    float& c10, float& c11, float& c12, float& c13) {
    const int g = lane >> 2;
    const int t = lane & 3;
#pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
        const std::uint32_t a0 = a_smem[g][kk + t];
        const std::uint32_t a1 = a_smem[g + 8][kk + t];
        const std::uint32_t a2 = a_smem[g][kk + 4 + t];
        const std::uint32_t a3 = a_smem[g + 8][kk + 4 + t];

        const std::uint32_t b00 = b_smem[warp_n + g][kk + t];
        const std::uint32_t b01 = b_smem[warp_n + g][kk + 4 + t];
        mma_m16n8k16_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);

        const std::uint32_t b10 = b_smem[warp_n + 8 + g][kk + t];
        const std::uint32_t b11 = b_smem[warp_n + 8 + g][kk + 4 + t];
        mma_m16n8k16_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
    }
}

__device__ __forceinline__ void store_mma_16x16_bf16(
    __nv_bfloat16* __restrict__ Y,
    int m_base, int m_valid, int n_base, int N, int warp_n, int lane,
    float c00, float c01, float c02, float c03,
    float c10, float c11, float c12, float c13) {
    const int g   = lane >> 2;
    const int t   = lane & 3;
    const int r0  = g;
    const int r1  = g + 8;
    const int c0a = n_base + warp_n + 2 * t;
    const int c1a = n_base + warp_n + 8 + 2 * t;

    if (r0 < m_valid) {
        const std::size_t roff = static_cast<std::size_t>(m_base + r0) * static_cast<std::size_t>(N);
        if (c0a + 1 < N) { Y[roff + c0a] = __float2bfloat16_rn(c00); Y[roff + c0a + 1] = __float2bfloat16_rn(c01); }
        else if (c0a < N) { Y[roff + c0a] = __float2bfloat16_rn(c00); }
        if (c1a + 1 < N) { Y[roff + c1a] = __float2bfloat16_rn(c10); Y[roff + c1a + 1] = __float2bfloat16_rn(c11); }
        else if (c1a < N) { Y[roff + c1a] = __float2bfloat16_rn(c10); }
    }
    if (r1 < m_valid) {
        const std::size_t roff = static_cast<std::size_t>(m_base + r1) * static_cast<std::size_t>(N);
        if (c0a + 1 < N) { Y[roff + c0a] = __float2bfloat16_rn(c02); Y[roff + c0a + 1] = __float2bfloat16_rn(c03); }
        else if (c0a < N) { Y[roff + c0a] = __float2bfloat16_rn(c02); }
        if (c1a + 1 < N) { Y[roff + c1a] = __float2bfloat16_rn(c12); Y[roff + c1a + 1] = __float2bfloat16_rn(c13); }
        else if (c1a < N) { Y[roff + c1a] = __float2bfloat16_rn(c12); }
    }
}

__device__ __forceinline__ void store_mma_16x16_f32(
    float* __restrict__ Y,
    int m_base, int m_valid, int n_base, int N, int warp_n, int lane,
    float c00, float c01, float c02, float c03,
    float c10, float c11, float c12, float c13) {
    const int g   = lane >> 2;
    const int t   = lane & 3;
    const int r0  = g;
    const int r1  = g + 8;
    const int c0a = n_base + warp_n + 2 * t;
    const int c1a = n_base + warp_n + 8 + 2 * t;

    if (r0 < m_valid) {
        const std::size_t roff = static_cast<std::size_t>(m_base + r0) * static_cast<std::size_t>(N);
        if (c0a + 1 < N) { Y[roff + c0a] = c00; Y[roff + c0a + 1] = c01; }
        else if (c0a < N) { Y[roff + c0a] = c00; }
        if (c1a + 1 < N) { Y[roff + c1a] = c10; Y[roff + c1a + 1] = c11; }
        else if (c1a < N) { Y[roff + c1a] = c10; }
    }
    if (r1 < m_valid) {
        const std::size_t roff = static_cast<std::size_t>(m_base + r1) * static_cast<std::size_t>(N);
        if (c0a + 1 < N) { Y[roff + c0a] = c02; Y[roff + c0a + 1] = c03; }
        else if (c0a < N) { Y[roff + c0a] = c02; }
        if (c1a + 1 < N) { Y[roff + c1a] = c12; Y[roff + c1a + 1] = c13; }
        else if (c1a < N) { Y[roff + c1a] = c12; }
    }
}

template <bool kIsHq3>
__global__ __launch_bounds__(128, 4) void gemm_hq_mma_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const std::uint8_t* __restrict__ W_qlo,
    const std::uint8_t* __restrict__ W_qhi,
    const std::uint16_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K, int wht_block) {
    __shared__ std::uint32_t a_smem[16][36];
    __shared__ std::uint32_t b_smem[64][36];

    const int m_base  = static_cast<int>(blockIdx.y) * 16;
    const int n_base  = static_cast<int>(blockIdx.x) * 64;
    const int m_valid = (m_base + 16 <= M) ? 16 : (M - m_base);
    if (m_valid <= 0 || n_base >= N) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int warp_n  = warp_id * 16;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 64) {
        load_a_tile_wht_smem_f16(X, a_smem, m_base, m_valid, k_base, K, wht_block);
        load_b_tile_hq_smem_f16<kIsHq3>(W_qlo, W_qhi, W_scales, b_smem, n_base, N, k_base, K);
        __syncthreads();
        warp_mma_16x16x64_f16(a_smem, b_smem, warp_n, lane, c00, c01, c02, c03, c10, c11, c12, c13);
        __syncthreads();
    }

    c00 *= tensor_scale; c01 *= tensor_scale; c02 *= tensor_scale; c03 *= tensor_scale;
    c10 *= tensor_scale; c11 *= tensor_scale; c12 *= tensor_scale; c13 *= tensor_scale;
    store_mma_16x16_bf16(Y, m_base, m_valid, n_base, N, warp_n, lane, c00, c01, c02, c03, c10, c11, c12, c13);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ __launch_bounds__(128, 4) void gemm_bf16_to_f32_mma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y_f32,
    int M, int N, int K) {
    __shared__ std::uint32_t a_smem[16][36];
    __shared__ std::uint32_t b_smem[64][36];

    const int m_base  = static_cast<int>(blockIdx.y) * 16;
    const int n_base  = static_cast<int>(blockIdx.x) * 64;
    const int m_valid = (m_base + 16 <= M) ? 16 : (M - m_base);
    if (m_valid <= 0 || n_base >= N) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int warp_n  = warp_id * 16;
    const int k_u32_stride = K >> 1;
    const std::uint32_t* X_u32 = reinterpret_cast<const std::uint32_t*>(X);
    const std::uint32_t* W_u32 = reinterpret_cast<const std::uint32_t*>(W);

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    const int g = lane >> 2;
    const int t = lane & 3;

    for (int k_base = 0; k_base < K; k_base += 64) {
        const int k_u32_base = k_base >> 1;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = warp_id + step * 4;
            a_smem[r][lane] = (r < m_valid)
                                  ? X_u32[static_cast<std::size_t>(m_base + r) * k_u32_stride + k_u32_base + lane]
                                  : 0u;
        }
#pragma unroll
        for (int step = 0; step < 16; ++step) {
            const int r = warp_id * 16 + step;
            b_smem[r][lane] = (n_base + r < N)
                                  ? ld_nc_na_256B_u32(&W_u32[static_cast<std::size_t>(n_base + r) * k_u32_stride + k_u32_base + lane])
                                  : 0u;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            const std::uint32_t a0 = a_smem[g][kk + t];
            const std::uint32_t a1 = a_smem[g + 8][kk + t];
            const std::uint32_t a2 = a_smem[g][kk + 4 + t];
            const std::uint32_t a3 = a_smem[g + 8][kk + 4 + t];

            const std::uint32_t b00 = b_smem[warp_n + g][kk + t];
            const std::uint32_t b01 = b_smem[warp_n + g][kk + 4 + t];
            mma_m16n8k16_bf16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);

            const std::uint32_t b10 = b_smem[warp_n + 8 + g][kk + t];
            const std::uint32_t b11 = b_smem[warp_n + 8 + g][kk + 4 + t];
            mma_m16n8k16_bf16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
        }
        __syncthreads();
    }

    const int r0  = g;
    const int r1  = g + 8;
    const int c0a = n_base + warp_n + 2 * t;
    const int c1a = n_base + warp_n + 8 + 2 * t;
    if (r0 < m_valid) {
        const std::size_t roff = static_cast<std::size_t>(m_base + r0) * static_cast<std::size_t>(N);
        if (c0a + 1 < N) { Y_f32[roff + c0a] = c00; Y_f32[roff + c0a + 1] = c01; }
        else if (c0a < N) { Y_f32[roff + c0a] = c00; }
        if (c1a + 1 < N) { Y_f32[roff + c1a] = c10; Y_f32[roff + c1a + 1] = c11; }
        else if (c1a < N) { Y_f32[roff + c1a] = c10; }
    }
    if (r1 < m_valid) {
        const std::size_t roff = static_cast<std::size_t>(m_base + r1) * static_cast<std::size_t>(N);
        if (c0a + 1 < N) { Y_f32[roff + c0a] = c02; Y_f32[roff + c0a + 1] = c03; }
        else if (c0a < N) { Y_f32[roff + c0a] = c02; }
        if (c1a + 1 < N) { Y_f32[roff + c1a] = c12; Y_f32[roff + c1a + 1] = c13; }
        else if (c1a < N) { Y_f32[roff + c1a] = c12; }
    }
}

template <int kEpilogue>
__global__ __launch_bounds__(128, 4) void gemm_nvfp4_w4a16_mma_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ inject_out,
    int M, int N, int K, int wht_block) {
    __shared__ std::uint32_t a_smem[16][36];
    __shared__ std::uint32_t b_smem[64][36];

    const int m_base  = static_cast<int>(blockIdx.y) * 16;
    const int n_base  = static_cast<int>(blockIdx.x) * 64;
    const int m_valid = (m_base + 16 <= M) ? 16 : (M - m_base);
    if (m_valid <= 0 || n_base >= N) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int warp_n  = warp_id * 16;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 64) {
        load_a_tile_wht_smem_f16(X, a_smem, m_base, m_valid, k_base, K, wht_block);
        load_b_tile_nvfp4_smem_f16(W_fp4, W_scales, b_smem, n_base, N, k_base, K);
        __syncthreads();
        warp_mma_16x16x64_f16(a_smem, b_smem, warp_n, lane, c00, c01, c02, c03, c10, c11, c12, c13);
        __syncthreads();
    }

    const float sc = (kEpilogue == 1) ? (tensor_scale * 0.25f) : tensor_scale;
    c00 *= sc; c01 *= sc; c02 *= sc; c03 *= sc;
    c10 *= sc; c11 *= sc; c12 *= sc; c13 *= sc;

    if constexpr (kEpilogue == 0) {
        store_mma_16x16_bf16(Y, m_base, m_valid, n_base, N, warp_n, lane, c00, c01, c02, c03, c10, c11, c12, c13);
    } else if constexpr (kEpilogue == 2) {
        store_mma_16x16_f32(
            inject_out, m_base, m_valid, n_base, N, warp_n, lane,
            sigmoid_f32(c00), sigmoid_f32(c01), sigmoid_f32(c02), sigmoid_f32(c03),
            sigmoid_f32(c10), sigmoid_f32(c11), sigmoid_f32(c12), sigmoid_f32(c13));
    } else {
        // kEpilogue == 1: HC Down+Inject (col < 256 -> silu_f32 -> lo_out[M, 256]; col >= 256 -> inject_out[M, 4])
        const int g   = lane >> 2;
        const int t   = lane & 3;
        const int r0  = g;
        const int r1  = g + 8;
        const int c0a = n_base + warp_n + 2 * t;
        const int c1a = n_base + warp_n + 8 + 2 * t;
        auto emit = [&](int r, int col, float v) {
            if (r < m_valid && col < N) {
                const int tok = m_base + r;
                if (col < 256) {
                    Y[static_cast<std::size_t>(tok) * 256u + static_cast<std::size_t>(col)] = __float2bfloat16_rn(silu_f32(v));
                } else if (inject_out != nullptr && col < 260) {
                    inject_out[static_cast<std::size_t>(tok) * 4u + static_cast<std::size_t>(col - 256)] = v;
                }
            }
        };
        emit(r0, c0a,     c00); emit(r0, c0a + 1, c01);
        emit(r0, c1a,     c10); emit(r0, c1a + 1, c11);
        emit(r1, c0a,     c02); emit(r1, c0a + 1, c03);
        emit(r1, c1a,     c12); emit(r1, c1a + 1, c13);
    }
}

__global__ __launch_bounds__(128, 4) void gemm_nvfp4_w4a16_gated_input_mma_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Gate,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K) {
    __shared__ std::uint32_t a_smem[16][36];
    __shared__ std::uint32_t b_smem[64][36];

    const int m_base  = static_cast<int>(blockIdx.y) * 16;
    const int n_base  = static_cast<int>(blockIdx.x) * 64;
    const int m_valid = (m_base + 16 <= M) ? 16 : (M - m_base);
    if (m_valid <= 0 || n_base >= N) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int warp_n  = warp_id * 16;
    const int k_u32_stride = K >> 1;
    const std::uint32_t* X_u32 = reinterpret_cast<const std::uint32_t*>(X);
    const std::uint32_t* G_u32 = reinterpret_cast<const std::uint32_t*>(Gate);

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 64) {
        const int k_u32_base = k_base >> 1;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = warp_id + step * 4;
            if (r < m_valid) {
                const std::size_t idx = static_cast<std::size_t>(m_base + r) * k_u32_stride + k_u32_base + lane;
                const float2 xf = __bfloat1622float2(u32_as_bf162(X_u32[idx]));
                const float2 gf = __bfloat1622float2(u32_as_bf162(G_u32[idx]));
                a_smem[r][lane] = h2_as_u32(__floats2half2_rn(xf.x * sigmoid_f32(gf.x), xf.y * sigmoid_f32(gf.y)));
            } else {
                a_smem[r][lane] = 0u;
            }
        }
        load_b_tile_nvfp4_smem_f16(W_fp4, W_scales, b_smem, n_base, N, k_base, K);
        __syncthreads();
        warp_mma_16x16x64_f16(a_smem, b_smem, warp_n, lane, c00, c01, c02, c03, c10, c11, c12, c13);
        __syncthreads();
    }

    c00 *= tensor_scale; c01 *= tensor_scale; c02 *= tensor_scale; c03 *= tensor_scale;
    c10 *= tensor_scale; c11 *= tensor_scale; c12 *= tensor_scale; c13 *= tensor_scale;
    store_mma_16x16_bf16(Y, m_base, m_valid, n_base, N, warp_n, lane, c00, c01, c02, c03, c10, c11, c12, c13);
}

__global__ __launch_bounds__(128, 4) void gemm_nvfp4_w4a16_gate_up_silu_mma_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const std::uint8_t* __restrict__ Wg_fp4, const std::uint8_t* __restrict__ Wg_sc, float g_ts,
    const std::uint8_t* __restrict__ Wu_fp4, const std::uint8_t* __restrict__ Wu_sc, float u_ts,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K) {
    __shared__ std::uint32_t a_smem[16][36];
    __shared__ std::uint32_t b_smem[64][36];

    const int m_base  = static_cast<int>(blockIdx.y) * 16;
    const int n_base  = static_cast<int>(blockIdx.x) * 64;
    const int m_valid = (m_base + 16 <= M) ? 16 : (M - m_base);
    if (m_valid <= 0 || n_base >= N) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int warp_n  = warp_id * 16;

    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
    float u00 = 0.0f, u01 = 0.0f, u02 = 0.0f, u03 = 0.0f;
    float u10 = 0.0f, u11 = 0.0f, u12 = 0.0f, u13 = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 64) {
        load_a_tile_wht_smem_f16(X, a_smem, m_base, m_valid, k_base, K, 0);
        load_b_tile_nvfp4_smem_f16(Wg_fp4, Wg_sc, b_smem, n_base, N, k_base, K);
        __syncthreads();
        warp_mma_16x16x64_f16(a_smem, b_smem, warp_n, lane, g00, g01, g02, g03, g10, g11, g12, g13);
        __syncthreads();
        load_b_tile_nvfp4_smem_f16(Wu_fp4, Wu_sc, b_smem, n_base, N, k_base, K);
        __syncthreads();
        warp_mma_16x16x64_f16(a_smem, b_smem, warp_n, lane, u00, u01, u02, u03, u10, u11, u12, u13);
        __syncthreads();
    }

    store_mma_16x16_bf16(
        Y, m_base, m_valid, n_base, N, warp_n, lane,
        silu_f32(g00 * g_ts) * (u00 * u_ts), silu_f32(g01 * g_ts) * (u01 * u_ts),
        silu_f32(g02 * g_ts) * (u02 * u_ts), silu_f32(g03 * g_ts) * (u03 * u_ts),
        silu_f32(g10 * g_ts) * (u10 * u_ts), silu_f32(g11 * g_ts) * (u11 * u_ts),
        silu_f32(g12 * g_ts) * (u12 * u_ts), silu_f32(g13 * g_ts) * (u13 * u_ts));
}

template <bool kGateHq3, bool kUpHq3>
__global__ __launch_bounds__(128, 4) void moe_prefill_hq_gate_up_silu_mma_kernel(
    const __nv_bfloat16* __restrict__ X_perm,
    const std::uint8_t* __restrict__ gate_lo,
    const std::uint8_t* __restrict__ gate_hi,
    const std::uint16_t* __restrict__ gate_sc,
    float gate_ts, std::uint64_t gate_lo_stride, std::uint64_t gate_hi_stride, std::uint64_t gate_sc_stride,
    const std::uint8_t* __restrict__ up_lo,
    const std::uint8_t* __restrict__ up_hi,
    const std::uint16_t* __restrict__ up_sc,
    float up_ts, std::uint64_t up_lo_stride, std::uint64_t up_hi_stride, std::uint64_t up_sc_stride,
    __nv_bfloat16* __restrict__ inter_perm,
    const HqMoePrefillTile* __restrict__ tiles,
    const int* __restrict__ num_m_tiles,
    int N, int K, int wht_block) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_m_tiles[0]) return;

    __shared__ std::uint32_t a_smem[16][36];
    __shared__ std::uint32_t b_smem[64][36];

    const HqMoePrefillTile td = tiles[tile_idx];
    const int m_base  = td.perm_start;
    const int m_valid = td.count;
    const int n_base  = static_cast<int>(blockIdx.x) * 64;
    if (m_valid <= 0 || n_base >= N) return;

    const std::uint64_t eid = static_cast<std::uint64_t>(td.expert_id);
    const std::uint8_t*  g_lo = gate_lo + eid * gate_lo_stride;
    const std::uint8_t*  g_hi = kGateHq3 ? (gate_hi + eid * gate_hi_stride) : nullptr;
    const std::uint16_t* g_sc = reinterpret_cast<const std::uint16_t*>(
        reinterpret_cast<const std::uint8_t*>(gate_sc) + eid * gate_sc_stride);

    const std::uint8_t*  u_lo = up_lo + eid * up_lo_stride;
    const std::uint8_t*  u_hi = kUpHq3 ? (up_hi + eid * up_hi_stride) : nullptr;
    const std::uint16_t* u_sc = reinterpret_cast<const std::uint16_t*>(
        reinterpret_cast<const std::uint8_t*>(up_sc) + eid * up_sc_stride);

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int warp_n  = warp_id * 16;

    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
    float u00 = 0.0f, u01 = 0.0f, u02 = 0.0f, u03 = 0.0f;
    float u10 = 0.0f, u11 = 0.0f, u12 = 0.0f, u13 = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 64) {
        load_a_tile_wht_smem_f16(X_perm, a_smem, m_base, m_valid, k_base, K, wht_block);
        load_b_tile_hq_smem_f16<kGateHq3>(g_lo, g_hi, g_sc, b_smem, n_base, N, k_base, K);
        __syncthreads();
        warp_mma_16x16x64_f16(a_smem, b_smem, warp_n, lane, g00, g01, g02, g03, g10, g11, g12, g13);
        __syncthreads();

        load_b_tile_hq_smem_f16<kUpHq3>(u_lo, u_hi, u_sc, b_smem, n_base, N, k_base, K);
        __syncthreads();
        warp_mma_16x16x64_f16(a_smem, b_smem, warp_n, lane, u00, u01, u02, u03, u10, u11, u12, u13);
        __syncthreads();
    }

    store_mma_16x16_bf16(inter_perm, m_base, m_valid, n_base, N, warp_n, lane,
                         silu_f32(g00 * gate_ts) * (u00 * up_ts), silu_f32(g01 * gate_ts) * (u01 * up_ts),
                         silu_f32(g02 * gate_ts) * (u02 * up_ts), silu_f32(g03 * gate_ts) * (u03 * up_ts),
                         silu_f32(g10 * gate_ts) * (u10 * up_ts), silu_f32(g11 * gate_ts) * (u11 * up_ts),
                         silu_f32(g12 * gate_ts) * (u12 * up_ts), silu_f32(g13 * gate_ts) * (u13 * up_ts));
}

template <bool kDownHq3>
__global__ __launch_bounds__(128, 4) void moe_prefill_hq_down_mma_kernel(
    const __nv_bfloat16* __restrict__ inter_perm,
    const std::uint8_t* __restrict__ down_lo,
    const std::uint8_t* __restrict__ down_hi,
    const std::uint16_t* __restrict__ down_sc,
    float down_ts, std::uint64_t down_lo_stride, std::uint64_t down_hi_stride, std::uint64_t down_sc_stride,
    float* __restrict__ down_perm,
    const HqMoePrefillTile* __restrict__ tiles,
    const int* __restrict__ num_m_tiles,
    int N, int K, int wht_block) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_m_tiles[0]) return;

    __shared__ std::uint32_t a_smem[16][36];
    __shared__ std::uint32_t b_smem[64][36];

    const HqMoePrefillTile td = tiles[tile_idx];
    const int m_base  = td.perm_start;
    const int m_valid = td.count;
    const int n_base  = static_cast<int>(blockIdx.x) * 64;
    if (m_valid <= 0 || n_base >= N) return;

    const std::uint64_t eid = static_cast<std::uint64_t>(td.expert_id);
    const std::uint8_t*  d_lo = down_lo + eid * down_lo_stride;
    const std::uint8_t*  d_hi = kDownHq3 ? (down_hi + eid * down_hi_stride) : nullptr;
    const std::uint16_t* d_sc = reinterpret_cast<const std::uint16_t*>(
        reinterpret_cast<const std::uint8_t*>(down_sc) + eid * down_sc_stride);

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int warp_n  = warp_id * 16;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 64) {
        load_a_tile_wht_smem_f16(inter_perm, a_smem, m_base, m_valid, k_base, K, wht_block);
        load_b_tile_hq_smem_f16<kDownHq3>(d_lo, d_hi, d_sc, b_smem, n_base, N, k_base, K);
        __syncthreads();
        warp_mma_16x16x64_f16(a_smem, b_smem, warp_n, lane, c00, c01, c02, c03, c10, c11, c12, c13);
        __syncthreads();
    }

    c00 *= down_ts; c01 *= down_ts; c02 *= down_ts; c03 *= down_ts;
    c10 *= down_ts; c11 *= down_ts; c12 *= down_ts; c13 *= down_ts;
    store_mma_16x16_f32(down_perm, m_base, m_valid, n_base, N, warp_n, lane, c00, c01, c02, c03, c10, c11, c12, c13);
}

// Bucketing / Permute / Unpermute Kernels
__global__ void hq_moe_histogram_kernel(const int* __restrict__ topk_ids, int* __restrict__ expert_counts, int total_slots) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < total_slots) atomicAdd(&expert_counts[topk_ids[idx]], 1);
}

__global__ void hq_moe_scan_build_tiles_kernel(
    const int* __restrict__ expert_counts, int* __restrict__ expert_offsets,
    int* __restrict__ expert_cursor, HqMoePrefillTile* __restrict__ tiles,
    int* __restrict__ num_m_tiles, int num_experts) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int off = 0, nt = 0;
    for (int e = 0; e < num_experts; ++e) {
        const int cnt = expert_counts[e];
        expert_offsets[e] = off;
        expert_cursor[e]  = off;
        for (int p = 0; p < cnt; p += 16) {
            tiles[nt++] = HqMoePrefillTile{e, off + p, (p + 16 <= cnt) ? 16 : (cnt - p)};
        }
        off += cnt;
    }
    expert_offsets[num_experts] = off;
    num_m_tiles[0] = nt;
}

__global__ void hq_moe_scatter_index_kernel(
    const int* __restrict__ topk_ids, int* __restrict__ expert_cursor,
    int* __restrict__ perm_to_slot, int* __restrict__ slot_to_perm, int total_slots) {
    const int slot = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (slot >= total_slots) return;
    const int pos = atomicAdd(&expert_cursor[topk_ids[slot]], 1);
    perm_to_slot[pos]  = slot;
    slot_to_perm[slot] = pos;
}

__global__ void hq_moe_gather_x_perm_kernel(
    const __nv_bfloat16* __restrict__ x_in, const int* __restrict__ perm_to_slot,
    __nv_bfloat16* __restrict__ x_perm, int total_slots, int top_k, int H) {
    const int h_u4 = H >> 3;
    const int perm_row = static_cast<int>(blockIdx.x);
    if (perm_row >= total_slots) return;
    const int tok = perm_to_slot[perm_row] / top_k;
    const uint4* src = reinterpret_cast<const uint4*>(x_in)   + static_cast<std::size_t>(tok) * h_u4;
    uint4*       dst = reinterpret_cast<uint4*>(x_perm)       + static_cast<std::size_t>(perm_row) * h_u4;
    for (int i = threadIdx.x; i < h_u4; i += blockDim.x) dst[i] = src[i];
}

__global__ void hq_moe_unpermute_weighted_add_kernel(
    const float* __restrict__ down_perm, const int* __restrict__ slot_to_perm,
    const float* __restrict__ topk_weights, const __nv_bfloat16* __restrict__ shared_down_in,
    const float* __restrict__ shared_weights, __nv_bfloat16* __restrict__ y_out,
    int T, int top_k, int H) {
    const int tok = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (tok >= T || col >= H) return;
    float acc = 0.0f;
    const int base_slot = tok * top_k;
    for (int k = 0; k < top_k; ++k) {
        const int perm = slot_to_perm[base_slot + k];
        acc = fmaf(topk_weights[base_slot + k], down_perm[static_cast<std::size_t>(perm) * H + col], acc);
    }
    if (shared_down_in != nullptr) {
        const float sw = (shared_weights != nullptr) ? shared_weights[tok] : 1.0f;
        acc = fmaf(sw, __bfloat162float(shared_down_in[static_cast<std::size_t>(tok) * H + col]), acc);
    }
    y_out[static_cast<std::size_t>(tok) * H + col] = __float2bfloat16_rn(acc);
}

// =============================================================================
// 6. General Helpers & Exact Dequantizers
// =============================================================================
template <int kWarpsPerBlock>
__global__ void gemv_bf16_raw_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ y, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row >= N) return;
    const int k_u4 = K >> 3;
    const uint4* w_vec = reinterpret_cast<const uint4*>(W) + static_cast<std::size_t>(row) * k_u4;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);
    float acc = 0.0f;
    for (int i = lane; i < k_u4; i += 32) {
        const uint4 wv = ld_nc_na_256B_u4(&w_vec[i]);
        const uint4 xv = x_vec[i];
        const float2 w0 = __bfloat1622float2(u32_as_bf162(wv.x)), x0 = __bfloat1622float2(u32_as_bf162(xv.x));
        const float2 w1 = __bfloat1622float2(u32_as_bf162(wv.y)), x1 = __bfloat1622float2(u32_as_bf162(xv.y));
        const float2 w2 = __bfloat1622float2(u32_as_bf162(wv.z)), x2 = __bfloat1622float2(u32_as_bf162(xv.z));
        const float2 w3 = __bfloat1622float2(u32_as_bf162(wv.w)), x3 = __bfloat1622float2(u32_as_bf162(xv.w));
        acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc);
        acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc);
        acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc);
    }
    acc = warp_reduce_sum_32(acc);
    if (lane == 0) y[row] = __float2bfloat16_rn(acc);
}

__global__ void rmsnorm_f32w_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y, int T, int D, float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const __nv_bfloat16* xr = x + static_cast<std::size_t>(t) * D;
    __nv_bfloat16*       yr = y + static_cast<std::size_t>(t) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float v = __bfloat162float(xr[i]); ss = fmaf(v, v, ss); }
    __shared__ float smem[8];
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    ss = warp_reduce_sum_32(ss);
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum_32(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv_rms * w[i]);
}

__global__ void dequant_hq2_g32_to_f32_kernel(
    const std::uint8_t* __restrict__ W_q2, const std::uint16_t* __restrict__ W_scales,
    float tensor_scale, float* __restrict__ out, int N, int K) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
    if (idx >= total) return;
    const std::size_t row = idx / static_cast<std::size_t>(K);
    const std::size_t col = idx - row * static_cast<std::size_t>(K);
    const int q    = (W_q2[row * (K >> 2) + (col >> 2)] >> (2 * (col & 3))) & 3;
    const float sc = __half2float(__ushort_as_half(W_scales[row * (K >> 5) + (col >> 5)]));
    out[idx]       = (static_cast<float>(q) - 1.5f) * sc * tensor_scale;
}

__global__ void dequant_hq3_g32_to_f32_kernel(
    const std::uint8_t* __restrict__ W_qlo, const std::uint8_t* __restrict__ W_qhi,
    const std::uint16_t* __restrict__ W_scales, float tensor_scale, float* __restrict__ out, int N, int K) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
    if (idx >= total) return;
    const std::size_t row = idx / static_cast<std::size_t>(K);
    const std::size_t col = idx - row * static_cast<std::size_t>(K);
    const int q    = ((W_qlo[row * (K >> 2) + (col >> 2)] >> (2 * (col & 3))) & 3) |
                     (((W_qhi[row * (K >> 3) + (col >> 3)] >> (col & 7)) & 1) << 2);
    const float sc = __half2float(__ushort_as_half(W_scales[row * (K >> 5) + (col >> 5)]));
    out[idx]       = (static_cast<float>(q) - 3.5f) * sc * tensor_scale;
}

__global__ void dequant_nvfp4_to_f32_kernel(
    const std::uint8_t* __restrict__ W_fp4, const std::uint8_t* __restrict__ W_scales,
    float tensor_scale, float* __restrict__ out, int N, int K) {
    const std::size_t pair_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total_pairs = static_cast<std::size_t>(N) * static_cast<std::size_t>(K >> 1);
    if (pair_idx >= total_pairs) return;
    const std::size_t row  = pair_idx / static_cast<std::size_t>(K >> 1);
    const std::size_t pcol = pair_idx - row * static_cast<std::size_t>(K >> 1);
    unsigned int r_w, r_s;
    const unsigned short tmp_w = static_cast<unsigned short>(W_fp4[pair_idx]);
    const unsigned short tmp_s = static_cast<unsigned short>(W_scales[row * (K >> 4) + (pcol >> 3)]);
    asm("{ .reg .b8 b0, bz;\n\t"
        "mov.b16 {b0, bz}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t}"
        : "=r"(r_w) : "h"(tmp_w));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n\t" : "=r"(r_s) : "h"(tmp_s));
    const float2 wf = __half22float2(u32_as_h2(r_w));
    const float  sf = __half22float2(u32_as_h2(r_s)).x * tensor_scale;
    out[pair_idx * 2 + 0] = wf.x * sf;
    out[pair_idx * 2 + 1] = wf.y * sf;
}

}  // namespace

// =============================================================================
// Public Host Launch Wrappers
// =============================================================================
void wht_f32(const float* in, float* out, int rows, int K, int wht_block, cudaStream_t stream) {
    if (rows <= 0 || K <= 0) return;
    if (wht_block == 0) {
        if (in != out) cudaMemcpyAsync(out, in, static_cast<std::size_t>(rows) * K * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        return;
    }
    const int warps = (wht_block == 64 || (K & 63) == 0) ? (rows * (K >> 6)) : (rows * (K >> 5));
    wht_f32_kernel<<<div_up_hd(warps, 4), 128, 0, stream>>>(in, out, rows, K, wht_block);
}

void wht_bf16(const __nv_bfloat16* in, __nv_bfloat16* out, int rows, int K, int wht_block, cudaStream_t stream) {
    if (rows <= 0 || K <= 0) return;
    if (wht_block == 0) {
        if (in != out) cudaMemcpyAsync(out, in, static_cast<std::size_t>(rows) * K * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
        return;
    }
    const int warps = (wht_block == 64 || (K & 63) == 0) ? (rows * (K >> 6)) : (rows * (K >> 5));
    wht_bf16_kernel<<<div_up_hd(warps, 4), 128, 0, stream>>>(in, out, rows, K, wht_block);
}

void gemv_nvfp4_raw_bf16(
    const __nv_bfloat16* x, const std::uint8_t* W_fp4, const std::uint8_t* W_scales,
    float tensor_scale, __nv_bfloat16* y, int N, int K, int wht_block, cudaStream_t stream) {
    if (wht_block == 0 && N >= 4096) {
        // 0-SMEM, 0-barrier L1-cached path for large N (QKVZ 12288, LMHead 248320!) -> ~370+ GB/s!
        constexpr int kWarps = 4;
        gemv_nvfp4_raw_l1_kernel<kWarps, __nv_bfloat16><<<div_up_hd(N, kWarps * 2), kWarps * 32, 0, stream>>>(
            x, W_fp4, W_scales, tensor_scale, y, N, K);
        return;
    }
    const std::size_t smem_bytes = static_cast<std::size_t>(K) * sizeof(__half);
    if (N <= 512) {
        constexpr int kWarps = 2;
        gemv_nvfp4_raw_smem_kernel<kWarps, 1><<<div_up_hd(N, kWarps), kWarps * 32, smem_bytes, stream>>>(
            x, W_fp4, W_scales, tensor_scale, y, N, K, wht_block);
    } else {
        constexpr int kWarps = 4;
        gemv_nvfp4_raw_smem_kernel<kWarps, 2><<<div_up_hd(N, kWarps * 2), kWarps * 32, smem_bytes, stream>>>(
            x, W_fp4, W_scales, tensor_scale, y, N, K, wht_block);
    }
}

void gemv_nvfp4_raw_f32(
    const __nv_bfloat16* x, const std::uint8_t* W_fp4, const std::uint8_t* W_scales,
    float tensor_scale, float* y_f32, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    constexpr int kWarps = 4;
    gemv_nvfp4_raw_l1_kernel<kWarps, float><<<div_up_hd(N, kWarps * 2), kWarps * 32, 0, stream>>>(
        x, W_fp4, W_scales, tensor_scale, y_f32, N, K);
}

void gemv_hq2_g32_bf16(
    const __nv_bfloat16* x, const std::uint8_t* W_q2, const std::uint16_t* W_scales,
    float tensor_scale, __nv_bfloat16* y, int N, int K, int wht_block, cudaStream_t stream) {
    constexpr int kWarps = 4;
    const std::size_t smem_bytes = static_cast<std::size_t>(K) * sizeof(__half);
    gemv_hq_g32_lop3_kernel<false, kWarps><<<div_up_hd(N, kWarps * 4), kWarps * 32, smem_bytes, stream>>>(
        x, W_q2, nullptr, W_scales, tensor_scale, y, N, K, wht_block);
}

void gemv_hq3_g32_bf16(
    const __nv_bfloat16* x, const std::uint8_t* W_qlo, const std::uint8_t* W_qhi,
    const std::uint16_t* W_scales, float tensor_scale, __nv_bfloat16* y,
    int N, int K, int wht_block, cudaStream_t stream) {
    constexpr int kWarps = 4;
    const std::size_t smem_bytes = static_cast<std::size_t>(K) * sizeof(__half);
    gemv_hq_g32_lop3_kernel<true, kWarps><<<div_up_hd(N, kWarps * 4), kWarps * 32, smem_bytes, stream>>>(
        x, W_qlo, W_qhi, W_scales, tensor_scale, y, N, K, wht_block);
}

void moe_decode_hq_gate_up_silu(
    const __nv_bfloat16* x, const int* expert_ids,
    const HqExpertWeights& gate_w, const HqExpertWeights& up_w,
    __nv_bfloat16* inter_out, int top_k, int H, int I, cudaStream_t stream) {
    constexpr int kWarps = 8;  // 8 warps/CTA x 2 rows/warp = 16 rows/CTA -> 256 CTAs (2x higher occupancy, 2x faster WHT!)
    const dim3 grid(div_up_hd(I, kWarps * 2), top_k, 1);
    const std::size_t smem_bytes = static_cast<std::size_t>(H) * sizeof(__half);
    const bool g3 = (gate_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    const bool u3 = (up_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    const int wb  = gate_w.wht_block;

    if (!g3 && !u3) {
        moe_decode_hq_gate_up_silu_kernel<false, false, kWarps><<<grid, kWarps * 32, smem_bytes, stream>>>(
            x, expert_ids,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            inter_out, H, I, wb);
    } else if (g3 && u3) {
        moe_decode_hq_gate_up_silu_kernel<true, true, kWarps><<<grid, kWarps * 32, smem_bytes, stream>>>(
            x, expert_ids,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            inter_out, H, I, wb);
    } else if (g3 && !u3) {
        moe_decode_hq_gate_up_silu_kernel<true, false, kWarps><<<grid, kWarps * 32, smem_bytes, stream>>>(
            x, expert_ids,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            inter_out, H, I, wb);
    } else {
        moe_decode_hq_gate_up_silu_kernel<false, true, kWarps><<<grid, kWarps * 32, smem_bytes, stream>>>(
            x, expert_ids,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            inter_out, H, I, wb);
    }
}

void moe_decode_hq_down_reduce(
    const __nv_bfloat16* inter_in, const int* expert_ids, const float* expert_weights,
    const HqExpertWeights& down_w, const __nv_bfloat16* shared_down_in, const float* shared_weight,
    __nv_bfloat16* y_out, int top_k, int H, int I, cudaStream_t stream,
    __nv_bfloat16* R_hc_inout, const float* hc_inject_4) {
    const std::size_t smem_bytes = static_cast<std::size_t>(top_k) * static_cast<std::size_t>(I) * sizeof(__half);
    const bool d3 = (down_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);

    if (I == 512 && ((H & 3) == 0)) {
        constexpr int kWarps = 8;
        const int blocks = div_up_hd(H, kWarps * 4);
        if (!d3) {
            moe_decode_hq_down_reduce_i512_kernel<false, kWarps><<<blocks, kWarps * 32, smem_bytes, stream>>>(
                inter_in, expert_ids, expert_weights,
                down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
                down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
                shared_down_in, shared_weight, y_out, R_hc_inout, hc_inject_4, top_k, H, down_w.wht_block);
        } else {
            moe_decode_hq_down_reduce_i512_kernel<true, kWarps><<<blocks, kWarps * 32, smem_bytes, stream>>>(
                inter_in, expert_ids, expert_weights,
                down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
                down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
                shared_down_in, shared_weight, y_out, R_hc_inout, hc_inject_4, top_k, H, down_w.wht_block);
        }
    } else {
        constexpr int kWarps = 4;
        const int blocks = div_up_hd(H, kWarps);
        if (!d3) {
            moe_decode_hq_down_reduce_generic_kernel<false, kWarps><<<blocks, kWarps * 32, smem_bytes, stream>>>(
                inter_in, expert_ids, expert_weights,
                down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
                down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
                shared_down_in, shared_weight, y_out, R_hc_inout, hc_inject_4, top_k, H, I, down_w.wht_block);
        } else {
            moe_decode_hq_down_reduce_generic_kernel<true, kWarps><<<blocks, kWarps * 32, smem_bytes, stream>>>(
                inter_in, expert_ids, expert_weights,
                down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
                down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
                shared_down_in, shared_weight, y_out, R_hc_inout, hc_inject_4, top_k, H, I, down_w.wht_block);
        }
    }
}

void hc_post_combine_rmsnorm_fused_t1(
    __nv_bfloat16* R_inout, const __nv_bfloat16* y_prev, const float* inject_prev,
    const float* w_norm_next, __nv_bfloat16* xn_out, float eps, cudaStream_t stream) {
    hc_post_combine_rmsnorm_fused_t1_kernel<<<4, 256, 0, stream>>>(
        R_inout, y_prev, inject_prev, w_norm_next, xn_out, eps);
}

void gemv_nvfp4_hc_down_silu_split_t1(
    const __nv_bfloat16* xn, const std::uint8_t* W_fp4, const std::uint8_t* W_scales,
    float tensor_scale, __nv_bfloat16* lo_out, float* inject_out, int N_total, int K, cudaStream_t stream) {
    constexpr int kWarps = 2;
    const std::size_t smem_bytes = static_cast<std::size_t>(K) * sizeof(__half);
    gemv_nvfp4_hc_down_silu_split_t1_kernel<kWarps><<<div_up_hd(N_total, kWarps), kWarps * 32, smem_bytes, stream>>>(
        xn, W_fp4, W_scales, tensor_scale, lo_out, inject_out, N_total, K);
}

void gemv_nvfp4_hc_up_pre_gate_mean_t1(
    const __nv_bfloat16* lo, const std::uint8_t* W_fp4, const std::uint8_t* W_scales,
    float tensor_scale, const __nv_bfloat16* xn, __nv_bfloat16* x_out, cudaStream_t stream) {
    gemv_nvfp4_hc_up_pre_gate_mean_t1_kernel<<<128, 128, 0, stream>>>(
        lo, W_fp4, W_scales, tensor_scale, xn, x_out);
}

void gdn_in_proj_ba_gate_fused_t1(
    const __nv_bfloat16* x, const __nv_bfloat16* W_ba,
    const float* ssm_a, const float* dt_bias, float* g_out, float* beta_out, cudaStream_t stream) {
    gdn_in_proj_ba_gate_fused_t1_kernel<<<32, 64, 0, stream>>>(x, W_ba, ssm_a, dt_bias, g_out, beta_out);
}

void gdn_decode_norm_sigmoid_gate_fused_t1(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const float* g, const float* beta, const __nv_bfloat16* z,
    const float* ssm_norm, float* state_inout, __nv_bfloat16* out,
    float rms_eps, float l2_eps, cudaStream_t stream) {
    gdn_decode_norm_sigmoid_gate_fused_t1_kernel<<<32, 512, 0, stream>>>(
        q, k, v, g, beta, z, ssm_norm, state_inout, out, rms_eps, l2_eps);
}

void gdn_prefill_exact_norm_sigmoid_fused(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const float* g, const float* beta, const __nv_bfloat16* z,
    const float* ssm_norm, float* state_inout, __nv_bfloat16* out,
    int T, float rms_eps, float l2_eps, cudaStream_t stream) {
    if (T <= 0) return;
    gdn_prefill_exact_norm_sigmoid_fused_kernel<<<32, 512, 0, stream>>>(
        q, k, v, g, beta, z, ssm_norm, state_inout, out, T, rms_eps, l2_eps);
}

void gemv_nvfp4_qsa_qkv_fused_t1(
    const __nv_bfloat16* x,
    const std::uint8_t* Wq_fp4, const std::uint8_t* Wq_sc, float q_ts,
    const std::uint8_t* Wk_fp4, const std::uint8_t* Wk_sc, float k_ts,
    const std::uint8_t* Wv_fp4, const std::uint8_t* Wv_sc, float v_ts,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, cudaStream_t stream) {
    gemv_nvfp4_qsa_qkv_fused_t1_kernel<<<9216 / 8, 128, 0, stream>>>(
        x, Wq_fp4, Wq_sc, q_ts, Wk_fp4, Wk_sc, k_ts, Wv_fp4, Wv_sc, v_ts, q_out, k_out, v_out);
}

void gemv_nvfp4_gated_input_t1(
    const __nv_bfloat16* x, const __nv_bfloat16* gate,
    const std::uint8_t* W_fp4, const std::uint8_t* W_scales,
    float tensor_scale, __nv_bfloat16* y, int N, int K, cudaStream_t stream) {
    const std::size_t smem_bytes = static_cast<std::size_t>(K) * sizeof(__half);
    gemv_nvfp4_gated_input_t1_kernel<<<div_up_hd(N, 8), 128, smem_bytes, stream>>>(
        x, gate, W_fp4, W_scales, tensor_scale, y, N, K);
}

void gemv_nvfp4_shared_gate_up_silu_fused_t1(
    const __nv_bfloat16* x,
    const std::uint8_t* Wg_fp4, const std::uint8_t* Wg_sc, float g_ts,
    const std::uint8_t* Wu_fp4, const std::uint8_t* Wu_sc, float u_ts,
    const float* shared_gate_inp, __nv_bfloat16* act_out, float* shared_w_out, cudaStream_t stream) {
    gemv_nvfp4_shared_gate_up_silu_fused_t1_kernel<<<129, 128, 0, stream>>>(
        x, Wg_fp4, Wg_sc, g_ts, Wu_fp4, Wu_sc, u_ts, shared_gate_inp, act_out, shared_w_out);
}

void argmax_bf16_t1(const __nv_bfloat16* logits, int V, int* d_best_idx, cudaStream_t stream) {
    argmax_bf16_t1_kernel<<<1, 256, 0, stream>>>(logits, V, d_best_idx);
}

void gemm_hq_mma_bf16(
    const __nv_bfloat16* X, const std::uint8_t* W_data, const std::uint8_t* W_aux,
    const std::uint16_t* W_scales, float tensor_scale, __nv_bfloat16* Y,
    int M, int N, int K, std::uint32_t dtype, int wht_block, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const dim3 grid(div_up_hd(N, 64), div_up_hd(M, 16), 1);
    if (dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32) {
        gemm_hq_mma_bf16_kernel<true><<<grid, 128, 0, stream>>>(X, W_data, W_aux, W_scales, tensor_scale, Y, M, N, K, wht_block);
    } else {
        gemm_hq_mma_bf16_kernel<false><<<grid, 128, 0, stream>>>(X, W_data, nullptr, W_scales, tensor_scale, Y, M, N, K, wht_block);
    }
}

void gemm_nvfp4_w4a16_mma_bf16(
    const __nv_bfloat16* X, const std::uint8_t* W_fp4, const std::uint8_t* W_scales,
    float tensor_scale, __nv_bfloat16* Y, int M, int N, int K, int wht_block, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_nvfp4_w4a16_mma_bf16_kernel<0><<<dim3(div_up_hd(N, 64), div_up_hd(M, 16), 1), 128, 0, stream>>>(
        X, W_fp4, W_scales, tensor_scale, Y, nullptr, M, N, K, wht_block);
}

void gemm_nvfp4_w4a16_hc_down_silu_split(
    const __nv_bfloat16* xn, const std::uint8_t* W_fp4, const std::uint8_t* W_scales,
    float tensor_scale, __nv_bfloat16* lo_out, float* inject_out, int M, int N_total, int K, cudaStream_t stream) {
    if (M <= 0 || N_total <= 0 || K <= 0) return;
    gemm_nvfp4_w4a16_mma_bf16_kernel<1><<<dim3(div_up_hd(N_total, 64), div_up_hd(M, 16), 1), 128, 0, stream>>>(
        xn, W_fp4, W_scales, tensor_scale, lo_out, inject_out, M, N_total, K, 0);
}

void gemm_nvfp4_w4a16_hc_up_sigmoid_f32(
    const __nv_bfloat16* lo, const std::uint8_t* W_fp4, const std::uint8_t* W_scales,
    float tensor_scale, float* gate_sig_f32, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_nvfp4_w4a16_mma_bf16_kernel<2><<<dim3(div_up_hd(N, 64), div_up_hd(M, 16), 1), 128, 0, stream>>>(
        lo, W_fp4, W_scales, tensor_scale, nullptr, gate_sig_f32, M, N, K, 0);
}

void gemm_nvfp4_w4a16_gated_input_mma_bf16(
    const __nv_bfloat16* X, const __nv_bfloat16* Gate,
    const std::uint8_t* W_fp4, const std::uint8_t* W_scales,
    float tensor_scale, __nv_bfloat16* Y, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_nvfp4_w4a16_gated_input_mma_bf16_kernel<<<dim3(div_up_hd(N, 64), div_up_hd(M, 16), 1), 128, 0, stream>>>(
        X, Gate, W_fp4, W_scales, tensor_scale, Y, M, N, K);
}

void gemm_nvfp4_w4a16_gate_up_silu_mma_bf16(
    const __nv_bfloat16* X,
    const std::uint8_t* Wg_fp4, const std::uint8_t* Wg_sc, float g_ts,
    const std::uint8_t* Wu_fp4, const std::uint8_t* Wu_sc, float u_ts,
    __nv_bfloat16* Y, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_nvfp4_w4a16_gate_up_silu_mma_bf16_kernel<<<dim3(div_up_hd(N, 64), div_up_hd(M, 16), 1), 128, 0, stream>>>(
        X, Wg_fp4, Wg_sc, g_ts, Wu_fp4, Wu_sc, u_ts, Y, M, N, K);
}

void gemm_bf16_to_f32_mma(
    const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y_f32,
    int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_bf16_to_f32_mma_kernel<<<dim3(div_up_hd(N, 64), div_up_hd(M, 16), 1), 128, 0, stream>>>(
        X, W, Y_f32, M, N, K);
}

std::size_t hq_moe_prefill_workspace_bytes(int max_tokens, int num_experts, int top_k, int H, int I) {
    const std::size_t total_slots = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(top_k);
    const std::size_t max_tiles   = static_cast<std::size_t>(div_up_hd(static_cast<int>(total_slots), 16) + num_experts);
    std::size_t off = 0;
    auto add = [&](std::size_t b) { off = align_up_256(off) + b; };
    add(static_cast<std::size_t>(num_experts) * sizeof(int));
    add(static_cast<std::size_t>(num_experts + 1) * sizeof(int));
    add(static_cast<std::size_t>(num_experts) * sizeof(int));
    add(total_slots * sizeof(int));
    add(total_slots * sizeof(int));
    add(sizeof(int));
    add(max_tiles * sizeof(HqMoePrefillTile));
    add(total_slots * static_cast<std::size_t>(H) * sizeof(__nv_bfloat16));
    add(total_slots * static_cast<std::size_t>(I) * sizeof(__nv_bfloat16));
    add(total_slots * static_cast<std::size_t>(H) * sizeof(float));
    return align_up_256(off);
}

HqMoePrefillWorkspace hq_moe_prefill_bind_workspace(
    void* base_ptr, int max_tokens, int num_experts, int top_k, int H, int I) {
    const std::size_t total_slots = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(top_k);
    const int max_tiles = div_up_hd(static_cast<int>(total_slots), 16) + num_experts;
    auto* p = static_cast<std::uint8_t*>(base_ptr);
    std::size_t off = 0;
    auto alloc = [&](std::size_t b) -> void* { off = align_up_256(off); void* ptr = p + off; off += b; return ptr; };
    HqMoePrefillWorkspace ws{};
    ws.expert_counts  = static_cast<int*>(alloc(static_cast<std::size_t>(num_experts) * sizeof(int)));
    ws.expert_offsets = static_cast<int*>(alloc(static_cast<std::size_t>(num_experts + 1) * sizeof(int)));
    ws.expert_cursor  = static_cast<int*>(alloc(static_cast<std::size_t>(num_experts) * sizeof(int)));
    ws.perm_to_slot   = static_cast<int*>(alloc(total_slots * sizeof(int)));
    ws.slot_to_perm   = static_cast<int*>(alloc(total_slots * sizeof(int)));
    ws.num_m_tiles    = static_cast<int*>(alloc(sizeof(int)));
    ws.tiles          = static_cast<HqMoePrefillTile*>(alloc(static_cast<std::size_t>(max_tiles) * sizeof(HqMoePrefillTile)));
    ws.x_perm         = static_cast<__nv_bfloat16*>(alloc(total_slots * static_cast<std::size_t>(H) * sizeof(__nv_bfloat16)));
    ws.inter_perm     = static_cast<__nv_bfloat16*>(alloc(total_slots * static_cast<std::size_t>(I) * sizeof(__nv_bfloat16)));
    ws.down_perm      = static_cast<float*>(alloc(total_slots * static_cast<std::size_t>(H) * sizeof(float)));
    ws.max_tokens = max_tokens; ws.num_experts = num_experts; ws.top_k = top_k; ws.max_m_tiles = max_tiles;
    return ws;
}

void moe_prefill_hq_routed_tc(
    const __nv_bfloat16* x_in, const int* topk_ids, const float* topk_weights,
    const HqExpertWeights& gate_w, const HqExpertWeights& up_w, const HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in, const float* shared_weights,
    __nv_bfloat16* y_out, HqMoePrefillWorkspace& ws,
    int T, int num_experts, int top_k, int H, int I, cudaStream_t stream) {
    if (T <= 0) return;
    const int total_slots = T * top_k;
    const int max_m_tiles = div_up_hd(total_slots, 16) + num_experts;

    cudaMemsetAsync(ws.expert_counts, 0, static_cast<std::size_t>(num_experts) * sizeof(int), stream);
    hq_moe_histogram_kernel<<<div_up_hd(total_slots, 256), 256, 0, stream>>>(topk_ids, ws.expert_counts, total_slots);
    hq_moe_scan_build_tiles_kernel<<<1, 1, 0, stream>>>(
        ws.expert_counts, ws.expert_offsets, ws.expert_cursor, ws.tiles, ws.num_m_tiles, num_experts);
    hq_moe_scatter_index_kernel<<<div_up_hd(total_slots, 256), 256, 0, stream>>>(
        topk_ids, ws.expert_cursor, ws.perm_to_slot, ws.slot_to_perm, total_slots);
    hq_moe_gather_x_perm_kernel<<<total_slots, 128, 0, stream>>>(x_in, ws.perm_to_slot, ws.x_perm, total_slots, top_k, H);

    const dim3 gu_grid(div_up_hd(I, 64), max_m_tiles, 1);
    const bool g3 = (gate_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    const bool u3 = (up_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    if (!g3 && !u3) {
        moe_prefill_hq_gate_up_silu_mma_kernel<false, false><<<gu_grid, 128, 0, stream>>>(
            ws.x_perm, gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            ws.inter_perm, ws.tiles, ws.num_m_tiles, I, H, gate_w.wht_block);
    } else if (g3 && u3) {
        moe_prefill_hq_gate_up_silu_mma_kernel<true, true><<<gu_grid, 128, 0, stream>>>(
            ws.x_perm, gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            ws.inter_perm, ws.tiles, ws.num_m_tiles, I, H, gate_w.wht_block);
    } else if (g3 && !u3) {
        moe_prefill_hq_gate_up_silu_mma_kernel<true, false><<<gu_grid, 128, 0, stream>>>(
            ws.x_perm, gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            ws.inter_perm, ws.tiles, ws.num_m_tiles, I, H, gate_w.wht_block);
    } else {
        moe_prefill_hq_gate_up_silu_mma_kernel<false, true><<<gu_grid, 128, 0, stream>>>(
            ws.x_perm, gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            ws.inter_perm, ws.tiles, ws.num_m_tiles, I, H, gate_w.wht_block);
    }

    const dim3 dn_grid(div_up_hd(H, 64), max_m_tiles, 1);
    const bool d3 = (down_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    if (!d3) {
        moe_prefill_hq_down_mma_kernel<false><<<dn_grid, 128, 0, stream>>>(
            ws.inter_perm, down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
            down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
            ws.down_perm, ws.tiles, ws.num_m_tiles, H, I, down_w.wht_block);
    } else {
        moe_prefill_hq_down_mma_kernel<true><<<dn_grid, 128, 0, stream>>>(
            ws.inter_perm, down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
            down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
            ws.down_perm, ws.tiles, ws.num_m_tiles, H, I, down_w.wht_block);
    }

    hq_moe_unpermute_weighted_add_kernel<<<dim3(div_up_hd(H, 256), T, 1), 256, 0, stream>>>(
        ws.down_perm, ws.slot_to_perm, topk_weights, shared_down_in, shared_weights, y_out, T, top_k, H);
}

void gemv_bf16_raw(const __nv_bfloat16* x, const __nv_bfloat16* W, __nv_bfloat16* y, int N, int K, cudaStream_t stream) {
    gemv_bf16_raw_kernel<4><<<div_up_hd(N, 4), 128, 0, stream>>>(x, W, y, N, K);
}

void rmsnorm_f32w_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* y, int T, int D, float eps, cudaStream_t stream) {
    rmsnorm_f32w_bf16_kernel<<<T, 256, 0, stream>>>(x, w, y, T, D, eps);
}

void dequant_hq2_g32_to_f32(
    const std::uint8_t* W_q2, const std::uint16_t* W_scales, float tensor_scale,
    float* out, int N, int K, cudaStream_t stream) {
    const std::size_t total = static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
    dequant_hq2_g32_to_f32_kernel<<<static_cast<int>((total + 255ULL) / 256ULL), 256, 0, stream>>>(
        W_q2, W_scales, tensor_scale, out, N, K);
}

void dequant_hq3_g32_to_f32(
    const std::uint8_t* W_qlo, const std::uint8_t* W_qhi, const std::uint16_t* W_scales,
    float tensor_scale, float* out, int N, int K, cudaStream_t stream) {
    const std::size_t total = static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
    dequant_hq3_g32_to_f32_kernel<<<static_cast<int>((total + 255ULL) / 256ULL), 256, 0, stream>>>(
        W_qlo, W_qhi, W_scales, tensor_scale, out, N, K);
}

void dequant_nvfp4_to_f32(
    const std::uint8_t* W_fp4, const std::uint8_t* W_scales, float tensor_scale,
    float* out, int N, int K, cudaStream_t stream) {
    const std::size_t total_pairs = static_cast<std::size_t>(N) * static_cast<std::size_t>(K >> 1);
    dequant_nvfp4_to_f32_kernel<<<static_cast<int>((total_pairs + 255ULL) / 256ULL), 256, 0, stream>>>(
        W_fp4, W_scales, tensor_scale, out, N, K);
}

}  // namespace qwen4::q4sm
