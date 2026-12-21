#include "q4sm120_decode_turbo.cuh"
#include "qwen4_sm120/common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace qwen4::q4sm_turbo {

namespace {

// -----------------------------------------------------------------------------
// Low-Level PTX & Bit-Reinterpret Helpers (sm_120a, 0-Spill)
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

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ std::uint32_t lop3_and_or(
    std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    std::uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ std::uint32_t lop3_or3(
    std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    std::uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xFE;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Blackwell sm_120a streaming loads with L2 256B prefetch & L1 bypass (weights)
__device__ __forceinline__ uint4 ld_nc_na_256B_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_nc_na_256B_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_nc_na_256B_u32(const std::uint32_t* ptr) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];\n"
                 : "=r"(v)
                 : "l"(ptr));
    return v;
}

// Non-overfetching streaming loads (no L2::256B prefetch past 64B/128B/576B boundaries)
__device__ __forceinline__ uint4 ld_nc_na_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_nc_na_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_nc_na_u32(const std::uint32_t* ptr) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n"
                 : "=r"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint16_t ld_nc_na_u16(const std::uint16_t* ptr) {
    std::uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n"
                 : "=h"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cg_u32(void* ptr, std::uint32_t v) {
    asm volatile("st.global.cg.u32 [%0], %1;\n" :: "l"(ptr), "r"(v));
}

__device__ __forceinline__ void st_cg_u16(void* ptr, std::uint16_t v) {
    asm volatile("st.global.cg.u16 [%0], %1;\n" :: "l"(ptr), "h"(v));
}

// Warp reductions
__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_sum8(float v) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max16(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int warp_sum16_i32(int v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// -----------------------------------------------------------------------------
// Register-Level Orthonormal WHT-64 / WHT-32 (Pair-per-Lane, Exact 1/8 Scale)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void wht_warp_pair_f32(float& v0, float& v1, int lane, int wht_block) {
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

// -----------------------------------------------------------------------------
// 1. 8-Strided BlockQ8_1 Staging + Hardware DP4A Dot Helpers (HQ2 / HQ3 / Pruned)
//    Layout per 32-element group (40 B, zero bank conflicts):
//      xq[m] = packed int8x4 { q_x[m], q_x[m+8], q_x[m+16], q_x[m+24] } (m=0..7)
//      d     = max_abs / 127.0f
//      s     = d * sum(q_x[0..31])
// -----------------------------------------------------------------------------
struct alignas(8) StridedQ8_32 {
    int   xq[8];
    float d;
    float s;
};
static_assert(sizeof(StridedQ8_32) == 40, "StridedQ8_32 must be 40 bytes");

__device__ __forceinline__ void stage_x_bf16_to_smem_strided_q8_wht(
    const __nv_bfloat16* __restrict__ x,
    StridedQ8_32* __restrict__ smem_q8,
    int K,
    int wht_block) {
    const int warp_id   = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int half      = lane >> 4;   // 0 -> group 0 (0..31), 1 -> group 1 (32..63)
    const int l16       = lane & 15;   // 0..15 (owns elements 2*l16, 2*l16+1)
    const int num_warps = blockDim.x >> 5;
    const int num_blk64 = K >> 6;
    const std::uint32_t* x_u32 = reinterpret_cast<const std::uint32_t*>(x);

    for (int blk = warp_id; blk < num_blk64; blk += num_warps) {
        const int idx = (blk << 5) + lane;
        const float2 f = __bfloat1622float2(u32_as_bf162(__ldg(&x_u32[idx])));
        float v0 = f.x;
        float v1 = f.y;
        wht_warp_pair_f32(v0, v1, lane, wht_block);

        // Quantize each 32-element half-warp group independently
        const float amax = warp_max16(fmaxf(fabsf(v0), fabsf(v1)));
        const float d    = amax * (1.0f / 127.0f);
        const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0     = max(-127, min(127, __float2int_rn(v0 * invd)));
        const int q1     = max(-127, min(127, __float2int_rn(v1 * invd)));
        const int qsum   = warp_sum16_i32(q0 + q1);

        // Pack 8-strided bytes via 3 half-warp shuffles (zero SMEM byte writes!)
        const std::uint32_t a0 = static_cast<std::uint32_t>(q0) & 0xFFu;
        const std::uint32_t a1 = (__shfl_xor_sync(0xFFFFFFFFu, a0, 4)  & 0xFFu) << 8;
        const std::uint32_t a2 = (__shfl_xor_sync(0xFFFFFFFFu, a0, 8)  & 0xFFu) << 16;
        const std::uint32_t a3 = (__shfl_xor_sync(0xFFFFFFFFu, a0, 12) & 0xFFu) << 24;

        const std::uint32_t b0 = static_cast<std::uint32_t>(q1) & 0xFFu;
        const std::uint32_t b1 = (__shfl_xor_sync(0xFFFFFFFFu, b0, 4)  & 0xFFu) << 8;
        const std::uint32_t b2 = (__shfl_xor_sync(0xFFFFFFFFu, b0, 8)  & 0xFFu) << 16;
        const std::uint32_t b3 = (__shfl_xor_sync(0xFFFFFFFFu, b0, 12) & 0xFFu) << 24;

        StridedQ8_32* dst = smem_q8 + (blk << 1) + half;
        if (l16 < 4) {
            dst->xq[l16 * 2 + 0] = static_cast<int>(a0 | a1 | a2 | a3);
            dst->xq[l16 * 2 + 1] = static_cast<int>(b0 | b1 | b2 | b3);
        }
        if (l16 == 0) {
            dst->d = d;
            dst->s = d * static_cast<float>(qsum);
        }
    }
}

// HQ2_G32 32-weight dot via 2 PRMT + 8 hardware IDP.4A.S8.S8 (__dp4a)!
__device__ __forceinline__ float dot_hq2_32_dp4a(
    std::uint32_t lo0, std::uint32_t lo1, const StridedQ8_32& x) {
    const std::uint32_t ev = __byte_perm(lo0, lo1, 0x6420u);
    const std::uint32_t od = __byte_perm(lo0, lo1, 0x7531u);
    int sumi = 0;
    sumi = __dp4a(static_cast<int>( ev       & 0x03030303u), x.xq[0], sumi);
    sumi = __dp4a(static_cast<int>((ev >> 2) & 0x03030303u), x.xq[1], sumi);
    sumi = __dp4a(static_cast<int>((ev >> 4) & 0x03030303u), x.xq[2], sumi);
    sumi = __dp4a(static_cast<int>((ev >> 6) & 0x03030303u), x.xq[3], sumi);
    sumi = __dp4a(static_cast<int>( od       & 0x03030303u), x.xq[4], sumi);
    sumi = __dp4a(static_cast<int>((od >> 2) & 0x03030303u), x.xq[5], sumi);
    sumi = __dp4a(static_cast<int>((od >> 4) & 0x03030303u), x.xq[6], sumi);
    sumi = __dp4a(static_cast<int>((od >> 6) & 0x03030303u), x.xq[7], sumi);
    return fmaf(x.d, static_cast<float>(sumi), -1.5f * x.s);
}

// HQ3_G32 32-weight dot via 2 PRMT + 8 LOP3 + 8 hardware IDP.4A.S8.S8 (__dp4a)!
__device__ __forceinline__ float dot_hq3_32_dp4a(
    std::uint32_t lo0, std::uint32_t lo1, std::uint32_t hi, const StridedQ8_32& x) {
    const std::uint32_t ev = __byte_perm(lo0, lo1, 0x6420u);
    const std::uint32_t od = __byte_perm(lo0, lo1, 0x7531u);
    int sumi = 0;
    sumi = __dp4a(static_cast<int>(( ev       & 0x03030303u) | ((hi << 2) & 0x04040404u)), x.xq[0], sumi);
    sumi = __dp4a(static_cast<int>(((ev >> 2) & 0x03030303u) | ((hi << 1) & 0x04040404u)), x.xq[1], sumi);
    sumi = __dp4a(static_cast<int>(((ev >> 4) & 0x03030303u) | ( hi       & 0x04040404u)), x.xq[2], sumi);
    sumi = __dp4a(static_cast<int>(((ev >> 6) & 0x03030303u) | ((hi >> 1) & 0x04040404u)), x.xq[3], sumi);
    sumi = __dp4a(static_cast<int>(( od       & 0x03030303u) | ((hi >> 2) & 0x04040404u)), x.xq[4], sumi);
    sumi = __dp4a(static_cast<int>(((od >> 2) & 0x03030303u) | ((hi >> 3) & 0x04040404u)), x.xq[5], sumi);
    sumi = __dp4a(static_cast<int>(((od >> 4) & 0x03030303u) | ((hi >> 4) & 0x04040404u)), x.xq[6], sumi);
    sumi = __dp4a(static_cast<int>(((od >> 6) & 0x03030303u) | ((hi >> 5) & 0x04040404u)), x.xq[7], sumi);
    return fmaf(x.d, static_cast<float>(sumi), -3.5f * x.s);
}

// HQ3_G32 Dynamic 1-Bit MSB Sign-Plane Pruned dot (SKIPS q_lo DRAM load completely!)
// Reconstructs w_approx = (2 * q_hi - 1) * prune_alpha * sf * ts!
// Returns sum((2 * q_hi - 1) * x) = 2 * d * sum(q_hi * q_x) - s (caller scales by prune_alpha * sf).
__device__ __forceinline__ float dot_hq3_hi1_32_dp4a(
    std::uint32_t hi, const StridedQ8_32& x) {
    int sumi = 0;
    sumi = __dp4a(static_cast<int>( hi       & 0x01010101u), x.xq[0], sumi);
    sumi = __dp4a(static_cast<int>((hi >> 1) & 0x01010101u), x.xq[1], sumi);
    sumi = __dp4a(static_cast<int>((hi >> 2) & 0x01010101u), x.xq[2], sumi);
    sumi = __dp4a(static_cast<int>((hi >> 3) & 0x01010101u), x.xq[3], sumi);
    sumi = __dp4a(static_cast<int>((hi >> 4) & 0x01010101u), x.xq[4], sumi);
    sumi = __dp4a(static_cast<int>((hi >> 5) & 0x01010101u), x.xq[5], sumi);
    sumi = __dp4a(static_cast<int>((hi >> 6) & 0x01010101u), x.xq[6], sumi);
    sumi = __dp4a(static_cast<int>((hi >> 7) & 0x01010101u), x.xq[7], sumi);
    return fmaf(2.0f * x.d, static_cast<float>(sumi), -x.s);
}

// -----------------------------------------------------------------------------
// 2. Pure FP16x2 Group-Accumulator Helpers (Exact cos >= 0.999998, 8x fewer HADD2.F32!)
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
        const float2 f = __bfloat1622float2(u32_as_bf162(__ldg(&x_u32[idx])));
        float v0 = f.x;
        float v1 = f.y;
        wht_warp_pair_f32(v0, v1, lane, wht_block);

        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
        if ((lane & 4) == 0) {
            const int chunk = lane >> 3;
            const int sub   = lane & 3;
            const int dst   = (blk << 5) + (chunk << 3) + (sub << 1);
            smem_pair_h2[dst + 0] = h2_as_u32(__floats2half2_rn(v0, p0));
            smem_pair_h2[dst + 1] = h2_as_u32(__floats2half2_rn(v1, p1));
        }
    }
}

// Accumulates 16 HQ2 weights directly into __half2 hacc (0 HADD2.F32, 0 FADD!)
__device__ __forceinline__ void accum_hq2_16_h2(
    std::uint32_t w, const uint4& x0, const uint4& x1, __half2& hacc, bool init) {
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

    hacc = init ? __hmul2(d0, u32_as_h2(x0.x)) : __hfma2(d0, u32_as_h2(x0.x), hacc);
    hacc = __hfma2(d1, u32_as_h2(x0.y), hacc);
    hacc = __hfma2(d2, u32_as_h2(x0.z), hacc);
    hacc = __hfma2(d3, u32_as_h2(x0.w), hacc);
    hacc = __hfma2(d4, u32_as_h2(x1.x), hacc);
    hacc = __hfma2(d5, u32_as_h2(x1.y), hacc);
    hacc = __hfma2(d6, u32_as_h2(x1.z), hacc);
    hacc = __hfma2(d7, u32_as_h2(x1.w), hacc);
}

__device__ __forceinline__ void accum_hq3_16_h2(
    std::uint32_t w_lo, std::uint32_t w_hi16, const uint4& x0, const uint4& x1, __half2& hacc, bool init) {
    constexpr std::uint32_t kB2 = 0x60006000u, kN2 = 0xE00EE00Eu;
    constexpr std::uint32_t kB4 = 0x58005800u, kN4 = 0xD838D838u;
    constexpr std::uint32_t kB6 = 0x50005000u, kN6 = 0xD0E0D0E0u;

    const std::uint32_t h32     = (w_hi16 & 0x00FFu) | ((w_hi16 & 0xFF00u) << 8);
    const std::uint32_t w_shl2  = w_lo << 2;
    const std::uint32_t w_shr4  = w_lo >> 4;
    const std::uint32_t w_shr6  = w_lo >> 6;
    const std::uint32_t w_shr10 = w_lo >> 10;

    const __half2 d0 = __hadd2(u32_as_h2(lop3_or3(w_shl2  & 0x000C000Cu, (h32 << 4) & 0x00100010u, kB2)), u32_as_h2(kN2));
    const __half2 d1 = __hadd2(u32_as_h2(lop3_or3(w_lo    & 0x000C000Cu, (h32 << 3) & 0x00100010u, kB2)), u32_as_h2(kN2));
    const __half2 d2 = __hadd2(u32_as_h2(lop3_or3(w_lo    & 0x00300030u, (h32 << 4) & 0x00400040u, kB4)), u32_as_h2(kN4));
    const __half2 d3 = __hadd2(u32_as_h2(lop3_or3(w_lo    & 0x00C000C0u, (h32 << 5) & 0x01000100u, kB6)), u32_as_h2(kN6));
    const __half2 d4 = __hadd2(u32_as_h2(lop3_or3(w_shr4  & 0x00300030u, (h32 << 2) & 0x00400040u, kB4)), u32_as_h2(kN4));
    const __half2 d5 = __hadd2(u32_as_h2(lop3_or3(w_shr6  & 0x00300030u, (h32 << 1) & 0x00400040u, kB4)), u32_as_h2(kN4));
    const __half2 d6 = __hadd2(u32_as_h2(lop3_or3(w_shr6  & 0x00C000C0u, (h32 << 2) & 0x01000100u, kB6)), u32_as_h2(kN6));
    const __half2 d7 = __hadd2(u32_as_h2(lop3_or3(w_shr10 & 0x00300030u, (h32 >> 1) & 0x00400040u, kB4)), u32_as_h2(kN4));

    hacc = init ? __hmul2(d0, u32_as_h2(x0.x)) : __hfma2(d0, u32_as_h2(x0.x), hacc);
    hacc = __hfma2(d1, u32_as_h2(x0.y), hacc);
    hacc = __hfma2(d2, u32_as_h2(x0.z), hacc);
    hacc = __hfma2(d3, u32_as_h2(x0.w), hacc);
    hacc = __hfma2(d4, u32_as_h2(x1.x), hacc);
    hacc = __hfma2(d5, u32_as_h2(x1.y), hacc);
    hacc = __hfma2(d6, u32_as_h2(x1.z), hacc);
    hacc = __hfma2(d7, u32_as_h2(x1.w), hacc);
}

// -----------------------------------------------------------------------------
// 3. Blackwell sm_120a NVFP4 Helpers (Pure Half2 Group Accumulator -> 16x fewer HADD2.F32!)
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

__device__ __forceinline__ float2 decode_e4m3x2_to_f2(std::uint16_t packed) {
    unsigned int r0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n\t" : "=r"(r0) : "h"(packed));
    return __half22float2(u32_as_h2(r0));
}

// Dot 16 E2M1 weights (2 uint32s) with 8 half2s using a SINGLE half2 accumulator!
__device__ __forceinline__ float dot_e2m1x16_h2_acc(
    std::uint32_t w_lo, std::uint32_t w_hi,
    const uint4& xa, const uint4& xb) {
    __half2 w0, w1, w2, w3, w4, w5, w6, w7;
    decode_e2m1x8_to_h2x4(w_lo, w0, w1, w2, w3);
    decode_e2m1x8_to_h2x4(w_hi, w4, w5, w6, w7);
    __half2 hacc = __hmul2(w0, u32_as_h2(xa.x));
    hacc = __hfma2(w1, u32_as_h2(xa.y), hacc);
    hacc = __hfma2(w2, u32_as_h2(xa.z), hacc);
    hacc = __hfma2(w3, u32_as_h2(xa.w), hacc);
    hacc = __hfma2(w4, u32_as_h2(xb.x), hacc);
    hacc = __hfma2(w5, u32_as_h2(xb.y), hacc);
    hacc = __hfma2(w6, u32_as_h2(xb.z), hacc);
    hacc = __hfma2(w7, u32_as_h2(xb.w), hacc);
    const float2 f = __half22float2(hacc);
    return f.x + f.y;
}

// L1-cached __ldg versions of DP4A dots for Zero-SMEM moe_down (reads 5 KiB inter_q8 from L1!)
__device__ __forceinline__ float dot_hq2_32_dp4a_ldg(
    std::uint32_t lo0, std::uint32_t lo1, const StridedQ8_32* __restrict__ xp) {
    const std::uint32_t ev = __byte_perm(lo0, lo1, 0x6420u);
    const std::uint32_t od = __byte_perm(lo0, lo1, 0x7531u);
    int sumi = 0;
    sumi = __dp4a(static_cast<int>( ev       & 0x03030303u), __ldg(&xp->xq[0]), sumi);
    sumi = __dp4a(static_cast<int>((ev >> 2) & 0x03030303u), __ldg(&xp->xq[1]), sumi);
    sumi = __dp4a(static_cast<int>((ev >> 4) & 0x03030303u), __ldg(&xp->xq[2]), sumi);
    sumi = __dp4a(static_cast<int>((ev >> 6) & 0x03030303u), __ldg(&xp->xq[3]), sumi);
    sumi = __dp4a(static_cast<int>( od       & 0x03030303u), __ldg(&xp->xq[4]), sumi);
    sumi = __dp4a(static_cast<int>((od >> 2) & 0x03030303u), __ldg(&xp->xq[5]), sumi);
    sumi = __dp4a(static_cast<int>((od >> 4) & 0x03030303u), __ldg(&xp->xq[6]), sumi);
    sumi = __dp4a(static_cast<int>((od >> 6) & 0x03030303u), __ldg(&xp->xq[7]), sumi);
    return fmaf(__ldg(&xp->d), static_cast<float>(sumi), -1.5f * __ldg(&xp->s));
}

__device__ __forceinline__ float dot_hq3_32_dp4a_ldg(
    std::uint32_t lo0, std::uint32_t lo1, std::uint32_t hi, const StridedQ8_32* __restrict__ xp) {
    const std::uint32_t ev = __byte_perm(lo0, lo1, 0x6420u);
    const std::uint32_t od = __byte_perm(lo0, lo1, 0x7531u);
    int sumi = 0;
    sumi = __dp4a(static_cast<int>(( ev       & 0x03030303u) | ((hi << 2) & 0x04040404u)), __ldg(&xp->xq[0]), sumi);
    sumi = __dp4a(static_cast<int>(((ev >> 2) & 0x03030303u) | ((hi << 1) & 0x04040404u)), __ldg(&xp->xq[1]), sumi);
    sumi = __dp4a(static_cast<int>(((ev >> 4) & 0x03030303u) | ( hi       & 0x04040404u)), __ldg(&xp->xq[2]), sumi);
    sumi = __dp4a(static_cast<int>(((ev >> 6) & 0x03030303u) | ((hi >> 1) & 0x04040404u)), __ldg(&xp->xq[3]), sumi);
    sumi = __dp4a(static_cast<int>(( od       & 0x03030303u) | ((hi >> 2) & 0x04040404u)), __ldg(&xp->xq[4]), sumi);
    sumi = __dp4a(static_cast<int>(((od >> 2) & 0x03030303u) | ((hi >> 3) & 0x04040404u)), __ldg(&xp->xq[5]), sumi);
    sumi = __dp4a(static_cast<int>(((od >> 4) & 0x03030303u) | ((hi >> 4) & 0x04040404u)), __ldg(&xp->xq[6]), sumi);
    sumi = __dp4a(static_cast<int>(((od >> 6) & 0x03030303u) | ((hi >> 5) & 0x04040404u)), __ldg(&xp->xq[7]), sumi);
    return fmaf(__ldg(&xp->d), static_cast<float>(sumi), -3.5f * __ldg(&xp->s));
}

__device__ __forceinline__ float dot_hq3_hi1_32_dp4a_ldg(
    std::uint32_t hi, const StridedQ8_32* __restrict__ xp) {
    int sumi = 0;
    sumi = __dp4a(static_cast<int>( hi       & 0x01010101u), __ldg(&xp->xq[0]), sumi);
    sumi = __dp4a(static_cast<int>((hi >> 1) & 0x01010101u), __ldg(&xp->xq[1]), sumi);
    sumi = __dp4a(static_cast<int>((hi >> 2) & 0x01010101u), __ldg(&xp->xq[2]), sumi);
    sumi = __dp4a(static_cast<int>((hi >> 3) & 0x01010101u), __ldg(&xp->xq[3]), sumi);
    sumi = __dp4a(static_cast<int>((hi >> 4) & 0x01010101u), __ldg(&xp->xq[4]), sumi);
    sumi = __dp4a(static_cast<int>((hi >> 5) & 0x01010101u), __ldg(&xp->xq[5]), sumi);
    sumi = __dp4a(static_cast<int>((hi >> 6) & 0x01010101u), __ldg(&xp->xq[6]), sumi);
    sumi = __dp4a(static_cast<int>((hi >> 7) & 0x01010101u), __ldg(&xp->xq[7]), sumi);
    return fmaf(2.0f * __ldg(&xp->d), static_cast<float>(sumi), -__ldg(&xp->s));
}

// =============================================================================
// TURBO V3: Fused Gate+Up+SiLU + WHT-64->StridedQ8_32 Epilogue (64 CTAs x 512 thr!)
//   - 16 warps/CTA (512 thr, 4 rows/warp) x 64 CTAs = 1,024 warps -> 2x occupancy
//     (ALL 64 CTAs launch simultaneously at 2 CTAs/SM <= 64 regs = 1 single wave!)
//   - X-WHT staging runs across 16 warps (2x faster!)
//   - Split xa/xb dot live ranges cut register pressure by ~10 regs -> 0 spills!
// =============================================================================
template <bool kGateHq3, bool kUpHq3, bool kDynamicPrune>
__global__ void __launch_bounds__(512, 2) moe_turbo_hq_gate_up_wht_q8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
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
    StridedQ8_32* __restrict__ inter_q8_out,
    int H,
    int I,
    int top_k,
    int wht_block,
    float prune_threshold,
    float prune_alpha) {
    extern __shared__ StridedQ8_32 smem_q8[];
    __shared__ float s_inter[64];

    stage_x_bf16_to_smem_strided_q8_wht(x, smem_q8, H, wht_block);
    __syncthreads();

    const int blk64    = static_cast<int>(blockIdx.x);   // 0..7 (64 rows/CTA)
    const int slot     = static_cast<int>(blockIdx.y);   // 0..7
    const int warp_id  = threadIdx.x >> 5;               // 0..15
    const int lane     = threadIdx.x & 31;               // 0..31
    const int cta_row0 = blk64 * 64;
    const int w_row0   = cta_row0 + warp_id * 4;

    bool prune_this_slot = false;
    if constexpr (kDynamicPrune) {
        float w1 = -1.0f, w2 = -1.0f;
        int s1 = 0, s2 = 1;
        for (int s = 0; s < top_k; ++s) {
            const float w = __ldg(expert_weights + s);
            if (w > w1) { w2 = w1; s2 = s1; w1 = w; s1 = s; }
            else if (w > w2) { w2 = w; s2 = s; }
        }
        prune_this_slot = ((w1 + w2) > prune_threshold) && (slot != s1) && (slot != s2);
    }

    const std::uint64_t eid = static_cast<std::uint64_t>(__ldg(expert_ids + slot));
    const int k_blk64 = H >> 6;  // 32 for H=2048

    const uint4* g_lo_base = reinterpret_cast<const uint4*>(gate_lo + eid * gate_lo_stride);
    const uint2* g_hi_base = kGateHq3 ? reinterpret_cast<const uint2*>(gate_hi + eid * gate_hi_stride) : nullptr;
    const std::uint32_t* g_sc_base = reinterpret_cast<const std::uint32_t*>(
        reinterpret_cast<const std::uint8_t*>(gate_sc) + eid * gate_sc_stride);

    const uint4* u_lo_base = reinterpret_cast<const uint4*>(up_lo + eid * up_lo_stride);
    const uint2* u_hi_base = kUpHq3 ? reinterpret_cast<const uint2*>(up_hi + eid * up_hi_stride) : nullptr;
    const std::uint32_t* u_sc_base = reinterpret_cast<const std::uint32_t*>(
        reinterpret_cast<const std::uint8_t*>(up_sc) + eid * up_sc_stride);

    if (prune_this_slot) {
        if constexpr (kDynamicPrune && kGateHq3 && kUpHq3) {
            const float gs = gate_ts * prune_alpha;
            const float us = up_ts   * prune_alpha;
#pragma unroll 1
            for (int r = 0; r < 4; ++r) {
                const int row = w_row0 + r;
                float ag = 0.0f, au = 0.0f;
                for (int idx = lane; idx < k_blk64; idx += 32) {
                    const std::size_t off = static_cast<std::size_t>(row) * k_blk64 + idx;
                    const uint2 gh = ld_nc_na_u2(&g_hi_base[off]);
                    const float2 gsf = __half22float2(u32_as_h2(ld_nc_na_u32(&g_sc_base[off])));
                    const uint2 uh = ld_nc_na_u2(&u_hi_base[off]);
                    const float2 usf = __half22float2(u32_as_h2(ld_nc_na_u32(&u_sc_base[off])));
                    {
                        const StridedQ8_32& xa = smem_q8[idx * 2 + 0];
                        ag = fmaf(dot_hq3_hi1_32_dp4a(gh.x, xa), gsf.x, ag);
                        au = fmaf(dot_hq3_hi1_32_dp4a(uh.x, xa), usf.x, au);
                    }
                    {
                        const StridedQ8_32& xb = smem_q8[idx * 2 + 1];
                        ag = fmaf(dot_hq3_hi1_32_dp4a(gh.y, xb), gsf.y, ag);
                        au = fmaf(dot_hq3_hi1_32_dp4a(uh.y, xb), usf.y, au);
                    }
                }
                ag = warp_sum32(ag) * gs;
                au = warp_sum32(au) * us;
                if (lane == 0) s_inter[warp_id * 4 + r] = silu_f32(ag) * au;
            }
        }
    } else {
#pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const int row = w_row0 + r;
            float ag = 0.0f, au = 0.0f;
            for (int idx = lane; idx < k_blk64; idx += 32) {
                const std::size_t off = static_cast<std::size_t>(row) * k_blk64 + idx;
                const uint4 gl = ld_nc_na_u4(&g_lo_base[off]);
                const float2 gsf = __half22float2(u32_as_h2(ld_nc_na_u32(&g_sc_base[off])));
                const uint2 gh = kGateHq3 ? ld_nc_na_u2(&g_hi_base[off]) : make_uint2(0u, 0u);
                const uint4 ul = ld_nc_na_u4(&u_lo_base[off]);
                const float2 usf = __half22float2(u32_as_h2(ld_nc_na_u32(&u_sc_base[off])));
                const uint2 uh = kUpHq3 ? ld_nc_na_u2(&u_hi_base[off]) : make_uint2(0u, 0u);

                // Split xa / xb dot live ranges -> halves SMEM register pressure!
                {
                    const StridedQ8_32& xa = smem_q8[idx * 2 + 0];
                    if constexpr (!kGateHq3) ag = fmaf(dot_hq2_32_dp4a(gl.x, gl.y, xa), gsf.x, ag);
                    else                     ag = fmaf(dot_hq3_32_dp4a(gl.x, gl.y, gh.x, xa), gsf.x, ag);
                    if constexpr (!kUpHq3)   au = fmaf(dot_hq2_32_dp4a(ul.x, ul.y, xa), usf.x, au);
                    else                     au = fmaf(dot_hq3_32_dp4a(ul.x, ul.y, uh.x, xa), usf.x, au);
                }
                {
                    const StridedQ8_32& xb = smem_q8[idx * 2 + 1];
                    if constexpr (!kGateHq3) ag = fmaf(dot_hq2_32_dp4a(gl.z, gl.w, xb), gsf.y, ag);
                    else                     ag = fmaf(dot_hq3_32_dp4a(gl.z, gl.w, gh.y, xb), gsf.y, ag);
                    if constexpr (!kUpHq3)   au = fmaf(dot_hq2_32_dp4a(ul.z, ul.w, xb), usf.y, au);
                    else                     au = fmaf(dot_hq3_32_dp4a(ul.z, ul.w, uh.y, xb), usf.y, au);
                }
            }
            ag = warp_sum32(ag) * gate_ts;
            au = warp_sum32(au) * up_ts;
            if (lane == 0) {
                s_inter[warp_id * 4 + r] = silu_f32(ag) * au;
            }
        }
    }

    __syncthreads();
    // Warp 0 fuses WHT-64 + 8-Strided Q8_1 quantization directly on s_inter[0..63]!
    if (warp_id == 0) {
        float v0 = s_inter[lane * 2 + 0];
        float v1 = s_inter[lane * 2 + 1];
        wht_warp_pair_f32(v0, v1, lane, wht_block);

        const int half = lane >> 4;  // 0 or 1
        const int l16  = lane & 15;
        const float amax = warp_max16(fmaxf(fabsf(v0), fabsf(v1)));
        const float d    = amax * (1.0f / 127.0f);
        const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0     = max(-127, min(127, __float2int_rn(v0 * invd)));
        const int q1     = max(-127, min(127, __float2int_rn(v1 * invd)));
        const int qsum   = warp_sum16_i32(q0 + q1);

        const std::uint32_t a0 = static_cast<std::uint32_t>(q0) & 0xFFu;
        const std::uint32_t a1 = (__shfl_xor_sync(0xFFFFFFFFu, a0, 4)  & 0xFFu) << 8;
        const std::uint32_t a2 = (__shfl_xor_sync(0xFFFFFFFFu, a0, 8)  & 0xFFu) << 16;
        const std::uint32_t a3 = (__shfl_xor_sync(0xFFFFFFFFu, a0, 12) & 0xFFu) << 24;

        const std::uint32_t b0 = static_cast<std::uint32_t>(q1) & 0xFFu;
        const std::uint32_t b1 = (__shfl_xor_sync(0xFFFFFFFFu, b0, 4)  & 0xFFu) << 8;
        const std::uint32_t b2 = (__shfl_xor_sync(0xFFFFFFFFu, b0, 8)  & 0xFFu) << 16;
        const std::uint32_t b3 = (__shfl_xor_sync(0xFFFFFFFFu, b0, 12) & 0xFFu) << 24;

        StridedQ8_32* dst = inter_q8_out + static_cast<std::size_t>(slot) * static_cast<std::size_t>(I >> 5) + blk64 * 2 + half;
        if (l16 < 4) {
            dst->xq[l16 * 2 + 0] = static_cast<int>(a0 | a1 | a2 | a3);
            dst->xq[l16 * 2 + 1] = static_cast<int>(b0 | b1 | b2 | b3);
        }
        if (l16 == 0) {
            dst->d = d;
            dst->s = d * static_cast<float>(qsum);
        }
    }
}

// =============================================================================
// TURBO V4: ZERO-SMEM, ZERO-BARRIER, 256-CTA, HALF-WARP COALESCED 2-WAY UNROLLED!
//   - 0 B SMEM, 0 __syncthreads(), 0 WHT staging! (inter_q8 is 5 KiB in L1!)
//   - Grid = 256 CTAs (7.11 CTAs/SM -> 59% Occ!), Block = 128 thr (4 warps = 8 rows/CTA)
//   - Half-warp coalescing: lanes 0..15 read 2 CONTIGUOUS rows (256B!) of expert sl_a,
//     lanes 16..31 read 2 CONTIGUOUS rows (256B!) of expert sl_b -> ZERO DRAM over-fetch!
//   - 2-way unroll over slots (slot += 4 -> 2 burst rounds for top_k=8, 4 experts in flight/warp!)
// =============================================================================
template <bool kDownHq3, bool kDynamicPrune>
__global__ void __launch_bounds__(128, 8) moe_turbo_hq_down_from_q8_hc_kernel(
    const StridedQ8_32* __restrict__ inter_q8,  // [top_k * 16] (5,120 B, L1 resident!)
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
    float prune_threshold,
    float prune_alpha) {
    const int warp_id   = threadIdx.x >> 5;   // 0..3
    const int lane      = threadIdx.x & 31;   // 0..31
    const int slot_half = lane >> 4;          // 0 (lanes 0..15) or 1 (lanes 16..31)
    const int row_half  = (lane >> 3) & 1;    // 0 or 1 -> 2 contiguous rows per half-warp!
    const int sub_lane  = lane & 7;           // 0..7 (all 512 dims = 8 x 64!)
    const int row       = (static_cast<int>(blockIdx.x) * 4 + warp_id) * 2 + row_half;
    if (row >= H) return;

    const std::size_t row_off_u4 = static_cast<std::size_t>(row) * 8u + static_cast<std::size_t>(sub_lane);

    bool do_prune = false;
    int s1 = 0, s2 = 1;
    if constexpr (kDynamicPrune) {
        float w1 = -1.0f, w2 = -1.0f;
        for (int s = 0; s < top_k; ++s) {
            const float w = __ldg(expert_weights + s);
            if (w > w1) { w2 = w1; s2 = s1; w1 = w; s1 = s; }
            else if (w > w2) { w2 = w; s2 = s; }
        }
        do_prune = ((w1 + w2) > prune_threshold);
    }

    float total = 0.0f;
#pragma unroll 1
    for (int slot = slot_half; slot < top_k; slot += 4) {
        const int sl0 = slot;
        const int sl1 = slot + 2;
        const bool has_sl1 = (sl1 < top_k);

        const std::uint64_t eid0 = static_cast<std::uint64_t>(__ldg(expert_ids + sl0));
        const float ew0          = __ldg(expert_weights + sl0);
        const std::uint64_t eid1 = has_sl1 ? static_cast<std::uint64_t>(__ldg(expert_ids + sl1)) : 0ull;
        const float ew1          = has_sl1 ? __ldg(expert_weights + sl1) : 0.0f;

        const bool pr0 = kDynamicPrune && do_prune && (sl0 != s1) && (sl0 != s2);
        const bool pr1 = kDynamicPrune && do_prune && has_sl1 && (sl1 != s1) && (sl1 != s2);

        // Issue BOTH slot pairs upfront (4 experts in flight per warp, 256B coalesced half-warps!)
        uint4 wl0{}, wl1{};
        uint2 wh0{}, wh1{};
        const std::uint32_t sf0_u32 = ld_nc_na_u32(
            &reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const std::uint8_t*>(down_sc) + eid0 * down_sc_stride)[row_off_u4]);
        if constexpr (kDownHq3) {
            wh0 = ld_nc_na_u2(&reinterpret_cast<const uint2*>(down_hi + eid0 * down_hi_stride)[row_off_u4]);
        }
        if (!pr0) {
            wl0 = ld_nc_na_u4(&reinterpret_cast<const uint4*>(down_lo + eid0 * down_lo_stride)[row_off_u4]);
        }

        std::uint32_t sf1_u32 = 0u;
        if (has_sl1) {
            sf1_u32 = ld_nc_na_u32(
                &reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const std::uint8_t*>(down_sc) + eid1 * down_sc_stride)[row_off_u4]);
            if constexpr (kDownHq3) {
                wh1 = ld_nc_na_u2(&reinterpret_cast<const uint2*>(down_hi + eid1 * down_hi_stride)[row_off_u4]);
            }
            if (!pr1) {
                wl1 = ld_nc_na_u4(&reinterpret_cast<const uint4*>(down_lo + eid1 * down_lo_stride)[row_off_u4]);
            }
        }

        // Compute slot 0
        {
            const float2 sf0 = __half22float2(u32_as_h2(sf0_u32));
            const StridedQ8_32* xa = inter_q8 + sl0 * 16 + sub_lane * 2 + 0;
            const StridedQ8_32* xb = inter_q8 + sl0 * 16 + sub_lane * 2 + 1;
            float p0;
            if constexpr (!kDownHq3) {
                p0 = fmaf(dot_hq2_32_dp4a_ldg(wl0.x, wl0.y, xa), sf0.x, dot_hq2_32_dp4a_ldg(wl0.z, wl0.w, xb) * sf0.y);
            } else if (pr0) {
                p0 = prune_alpha * fmaf(dot_hq3_hi1_32_dp4a_ldg(wh0.x, xa), sf0.x, dot_hq3_hi1_32_dp4a_ldg(wh0.y, xb) * sf0.y);
            } else {
                p0 = fmaf(dot_hq3_32_dp4a_ldg(wl0.x, wl0.y, wh0.x, xa), sf0.x, dot_hq3_32_dp4a_ldg(wl0.z, wl0.w, wh0.y, xb) * sf0.y);
            }
            total = fmaf(p0, ew0, total);
        }

        // Compute slot 1
        if (has_sl1) {
            const float2 sf1 = __half22float2(u32_as_h2(sf1_u32));
            const StridedQ8_32* xa = inter_q8 + sl1 * 16 + sub_lane * 2 + 0;
            const StridedQ8_32* xb = inter_q8 + sl1 * 16 + sub_lane * 2 + 1;
            float p1;
            if constexpr (!kDownHq3) {
                p1 = fmaf(dot_hq2_32_dp4a_ldg(wl1.x, wl1.y, xa), sf1.x, dot_hq2_32_dp4a_ldg(wl1.z, wl1.w, xb) * sf1.y);
            } else if (pr1) {
                p1 = prune_alpha * fmaf(dot_hq3_hi1_32_dp4a_ldg(wh1.x, xa), sf1.x, dot_hq3_hi1_32_dp4a_ldg(wh1.y, xb) * sf1.y);
            } else {
                p1 = fmaf(dot_hq3_32_dp4a_ldg(wl1.x, wl1.y, wh1.x, xa), sf1.x, dot_hq3_32_dp4a_ldg(wl1.z, wl1.w, wh1.y, xb) * sf1.y);
            }
            total = fmaf(p1, ew1, total);
        }
    }

    // Reduce 8 sub_lanes, then combine slot_half 0 and 1 via 1 shuffle (4 shuffles total!)
    total = warp_sum8(total);
    total = (total + __shfl_xor_sync(0xFFFFFFFFu, total, 16)) * down_ts;
    if (slot_half == 0 && sub_lane == 0) {
        if (shared_down_in != nullptr) {
            const float sw = (shared_weight != nullptr) ? __ldg(shared_weight) : 1.0f;
            total = fmaf(sw, __bfloat162float(__ldg(shared_down_in + row)), total);
        }
        if (y_out != nullptr) {
            y_out[row] = __float2bfloat16_rn(total);
        }
        if (R_hc_inout != nullptr && hc_inject_4 != nullptr) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float w = 2.0f * sigmoid_f32(__ldg(hc_inject_4 + c));
                const float r = __bfloat162float(R_hc_inout[c * H + row]);
                R_hc_inout[c * H + row] = __float2bfloat16_rn(fmaf(w, total, r));
            }
        }
    }
}

// =============================================================================
// PILLAR 1A: Turbo 8-Expert MoE Gate+Up+SiLU (Q8_1 8-Strided DP4A, 100% Occ!)
//   - Grid = (I / (kWarps * 2), top_k) = (32, 8) = 256 CTAs (7.1 CTAs/SM!)
//   - Block = 256 threads (8 warps, 2 rows/warp = 16 rows/CTA)
//   - SMEM = (H/32) * 40 B = 2,560 B (2.5 KiB!) -> fits 6 CTAs/SM = 100% occ!
// =============================================================================
template <bool kGateHq3, bool kUpHq3, bool kDynamicPrune, int kWarpsPerBlock>
__global__ void __launch_bounds__(256, 3) moe_turbo_hq_gate_up_dp4a_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,  // used only if kDynamicPrune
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
    int top_k,
    int wht_block,
    float prune_threshold,
    float prune_alpha) {
    extern __shared__ StridedQ8_32 smem_q8[];
    stage_x_bf16_to_smem_strided_q8_wht(x, smem_q8, H, wht_block);
    __syncthreads();

    const int slot    = static_cast<int>(blockIdx.y);
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 2;
    if (row0 >= I) return;
    const bool has_row1 = (row0 + 1 < I);

    bool prune_this_slot = false;
    if constexpr (kDynamicPrune) {
        float w1 = -1.0f, w2 = -1.0f;
        int s1 = 0, s2 = 1;
        for (int s = 0; s < top_k; ++s) {
            const float w = __ldg(expert_weights + s);
            if (w > w1) { w2 = w1; s2 = s1; w1 = w; s1 = s; }
            else if (w > w2) { w2 = w; s2 = s; }
        }
        prune_this_slot = ((w1 + w2) > prune_threshold) && (slot != s1) && (slot != s2);
    }

    const std::uint64_t eid = static_cast<std::uint64_t>(__ldg(expert_ids + slot));
    const int k_blk64 = H >> 6;

    const uint4* g_lo = reinterpret_cast<const uint4*>(gate_lo + eid * gate_lo_stride) + static_cast<std::size_t>(row0) * k_blk64;
    const uint2* g_hi = kGateHq3 ? (reinterpret_cast<const uint2*>(gate_hi + eid * gate_hi_stride) + static_cast<std::size_t>(row0) * k_blk64) : nullptr;
    const std::uint32_t* g_sc = reinterpret_cast<const std::uint32_t*>(
        reinterpret_cast<const std::uint8_t*>(gate_sc) + eid * gate_sc_stride) + static_cast<std::size_t>(row0) * k_blk64;

    const uint4* u_lo = reinterpret_cast<const uint4*>(up_lo + eid * up_lo_stride) + static_cast<std::size_t>(row0) * k_blk64;
    const uint2* u_hi = kUpHq3 ? (reinterpret_cast<const uint2*>(up_hi + eid * up_hi_stride) + static_cast<std::size_t>(row0) * k_blk64) : nullptr;
    const std::uint32_t* u_sc = reinterpret_cast<const std::uint32_t*>(
        reinterpret_cast<const std::uint8_t*>(up_sc) + eid * up_sc_stride) + static_cast<std::size_t>(row0) * k_blk64;

    float acc_g0 = 0.0f, acc_u0 = 0.0f;
    float acc_g1 = 0.0f, acc_u1 = 0.0f;

    if constexpr (kDynamicPrune && kGateHq3 && kUpHq3) {
        if (prune_this_slot) {
            // 1-BIT MSB SIGN-PLANE PRUNED PATH: SKIPS gate_lo & up_lo DRAM loads completely!
            for (int idx = lane; idx < k_blk64; idx += 32) {
                const StridedQ8_32& xa = smem_q8[idx * 2 + 0];
                const StridedQ8_32& xb = smem_q8[idx * 2 + 1];

                const uint2 gh0 = ld_nc_na_256B_u2(&g_hi[idx]);
                const float2 gsf0 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&g_sc[idx])));
                const uint2 uh0 = ld_nc_na_256B_u2(&u_hi[idx]);
                const float2 usf0 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&u_sc[idx])));

                uint2 gh1{}, uh1{};
                float2 gsf1{}, usf1{};
                if (has_row1) {
                    const std::size_t roff = static_cast<std::size_t>(k_blk64) + idx;
                    gh1  = ld_nc_na_256B_u2(&g_hi[roff]);
                    gsf1 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&g_sc[roff])));
                    uh1  = ld_nc_na_256B_u2(&u_hi[roff]);
                    usf1 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&u_sc[roff])));
                }

                acc_g0 = fmaf(dot_hq3_hi1_32_dp4a(gh0.x, xa), gsf0.x, acc_g0);
                acc_g0 = fmaf(dot_hq3_hi1_32_dp4a(gh0.y, xb), gsf0.y, acc_g0);
                acc_u0 = fmaf(dot_hq3_hi1_32_dp4a(uh0.x, xa), usf0.x, acc_u0);
                acc_u0 = fmaf(dot_hq3_hi1_32_dp4a(uh0.y, xb), usf0.y, acc_u0);
                if (has_row1) {
                    acc_g1 = fmaf(dot_hq3_hi1_32_dp4a(gh1.x, xa), gsf1.x, acc_g1);
                    acc_g1 = fmaf(dot_hq3_hi1_32_dp4a(gh1.y, xb), gsf1.y, acc_g1);
                    acc_u1 = fmaf(dot_hq3_hi1_32_dp4a(uh1.x, xa), usf1.x, acc_u1);
                    acc_u1 = fmaf(dot_hq3_hi1_32_dp4a(uh1.y, xb), usf1.y, acc_u1);
                }
            }
            const float gs = gate_ts * prune_alpha;
            const float us = up_ts   * prune_alpha;
            acc_g0 = warp_sum32(acc_g0) * gs;
            acc_u0 = warp_sum32(acc_u0) * us;
            if (has_row1) {
                acc_g1 = warp_sum32(acc_g1) * gs;
                acc_u1 = warp_sum32(acc_u1) * us;
            }
            if (lane == 0) {
                const std::size_t base = static_cast<std::size_t>(slot) * static_cast<std::size_t>(I) + static_cast<std::size_t>(row0);
                if (has_row1) {
                    st_cg_u32(&inter_out[base], bf162_as_u32(__floats2bfloat162_rn(silu_f32(acc_g0) * acc_u0, silu_f32(acc_g1) * acc_u1)));
                } else {
                    const __nv_bfloat16 v = __float2bfloat16_rn(silu_f32(acc_g0) * acc_u0);
                    std::uint16_t b; std::memcpy(&b, &v, 2);
                    st_cg_u16(&inter_out[base], b);
                }
            }
            return;
        }
    }

    // FULL PRECISION (HQ2_G32 or HQ3_G32) 2-way MLP per row (low regs -> 0 spill, high occ!)
    for (int idx = lane; idx < k_blk64; idx += 32) {
        const StridedQ8_32& xa = smem_q8[idx * 2 + 0];
        const StridedQ8_32& xb = smem_q8[idx * 2 + 1];

        // Row 0: issue Gate + Up loads together
        {
            const uint4 gl0 = ld_nc_na_256B_u4(&g_lo[idx]);
            const float2 gsf0 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&g_sc[idx])));
            const uint2 gh0 = kGateHq3 ? ld_nc_na_256B_u2(&g_hi[idx]) : make_uint2(0u, 0u);

            const uint4 ul0 = ld_nc_na_256B_u4(&u_lo[idx]);
            const float2 usf0 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&u_sc[idx])));
            const uint2 uh0 = kUpHq3 ? ld_nc_na_256B_u2(&u_hi[idx]) : make_uint2(0u, 0u);

            if constexpr (!kGateHq3) {
                acc_g0 = fmaf(dot_hq2_32_dp4a(gl0.x, gl0.y, xa), gsf0.x, acc_g0);
                acc_g0 = fmaf(dot_hq2_32_dp4a(gl0.z, gl0.w, xb), gsf0.y, acc_g0);
            } else {
                acc_g0 = fmaf(dot_hq3_32_dp4a(gl0.x, gl0.y, gh0.x, xa), gsf0.x, acc_g0);
                acc_g0 = fmaf(dot_hq3_32_dp4a(gl0.z, gl0.w, gh0.y, xb), gsf0.y, acc_g0);
            }
            if constexpr (!kUpHq3) {
                acc_u0 = fmaf(dot_hq2_32_dp4a(ul0.x, ul0.y, xa), usf0.x, acc_u0);
                acc_u0 = fmaf(dot_hq2_32_dp4a(ul0.z, ul0.w, xb), usf0.y, acc_u0);
            } else {
                acc_u0 = fmaf(dot_hq3_32_dp4a(ul0.x, ul0.y, uh0.x, xa), usf0.x, acc_u0);
                acc_u0 = fmaf(dot_hq3_32_dp4a(ul0.z, ul0.w, uh0.y, xb), usf0.y, acc_u0);
            }
        }

        // Row 1: issue Gate + Up loads together
        if (has_row1) {
            const std::size_t roff = static_cast<std::size_t>(k_blk64) + idx;
            const uint4 gl1 = ld_nc_na_256B_u4(&g_lo[roff]);
            const float2 gsf1 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&g_sc[roff])));
            const uint2 gh1 = kGateHq3 ? ld_nc_na_256B_u2(&g_hi[roff]) : make_uint2(0u, 0u);

            const uint4 ul1 = ld_nc_na_256B_u4(&u_lo[roff]);
            const float2 usf1 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(&u_sc[roff])));
            const uint2 uh1 = kUpHq3 ? ld_nc_na_256B_u2(&u_hi[roff]) : make_uint2(0u, 0u);

            if constexpr (!kGateHq3) {
                acc_g1 = fmaf(dot_hq2_32_dp4a(gl1.x, gl1.y, xa), gsf1.x, acc_g1);
                acc_g1 = fmaf(dot_hq2_32_dp4a(gl1.z, gl1.w, xb), gsf1.y, acc_g1);
            } else {
                acc_g1 = fmaf(dot_hq3_32_dp4a(gl1.x, gl1.y, gh1.x, xa), gsf1.x, acc_g1);
                acc_g1 = fmaf(dot_hq3_32_dp4a(gl1.z, gl1.w, gh1.y, xb), gsf1.y, acc_g1);
            }
            if constexpr (!kUpHq3) {
                acc_u1 = fmaf(dot_hq2_32_dp4a(ul1.x, ul1.y, xa), usf1.x, acc_u1);
                acc_u1 = fmaf(dot_hq2_32_dp4a(ul1.z, ul1.w, xb), usf1.y, acc_u1);
            } else {
                acc_u1 = fmaf(dot_hq3_32_dp4a(ul1.x, ul1.y, uh1.x, xa), usf1.x, acc_u1);
                acc_u1 = fmaf(dot_hq3_32_dp4a(ul1.z, ul1.w, uh1.y, xb), usf1.y, acc_u1);
            }
        }
    }

    acc_g0 = warp_sum32(acc_g0) * gate_ts;
    acc_u0 = warp_sum32(acc_u0) * up_ts;
    if (has_row1) {
        acc_g1 = warp_sum32(acc_g1) * gate_ts;
        acc_u1 = warp_sum32(acc_u1) * up_ts;
    }
    if (lane == 0) {
        const std::size_t base = static_cast<std::size_t>(slot) * static_cast<std::size_t>(I) + static_cast<std::size_t>(row0);
        if (has_row1) {
            st_cg_u32(&inter_out[base], bf162_as_u32(__floats2bfloat162_rn(silu_f32(acc_g0) * acc_u0, silu_f32(acc_g1) * acc_u1)));
        } else {
            const __nv_bfloat16 v = __float2bfloat16_rn(silu_f32(acc_g0) * acc_u0);
            std::uint16_t b; std::memcpy(&b, &v, 2);
            st_cg_u16(&inter_out[base], b);
        }
    }
}

// =============================================================================
// PILLAR 1B: Turbo 8-Expert MoE Gate+Up+SiLU (Pure FP16x2 Acc, cos >= 0.999998!)
// =============================================================================
template <bool kGateHq3, bool kUpHq3, int kWarpsPerBlock>
__global__ void __launch_bounds__(256, 2) moe_turbo_hq_gate_up_h2acc_kernel(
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

    const std::uint64_t eid = static_cast<std::uint64_t>(__ldg(expert_ids + slot));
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

        // Group 0 (32 weights -> ONE half2 accumulator per projection, 1 HADD2.F32!)
        __half2 hg0, hu0, hg1, hu1;
        {
            const uint4 xa = x_u4[xb + 0], xb0 = x_u4[xb + 1];
            if constexpr (!kGateHq3) { accum_hq2_16_h2(gl0.x, xa, xb0, hg0, true); if (has_row1) accum_hq2_16_h2(gl1.x, xa, xb0, hg1, true); }
            else                     { accum_hq3_16_h2(gl0.x, gh0.x, xa, xb0, hg0, true); if (has_row1) accum_hq3_16_h2(gl1.x, gh1.x, xa, xb0, hg1, true); }
            if constexpr (!kUpHq3)   { accum_hq2_16_h2(ul0.x, xa, xb0, hu0, true); if (has_row1) accum_hq2_16_h2(ul1.x, xa, xb0, hu1, true); }
            else                     { accum_hq3_16_h2(ul0.x, uh0.x, xa, xb0, hu0, true); if (has_row1) accum_hq3_16_h2(ul1.x, uh1.x, xa, xb0, hu1, true); }
        }
        {
            const uint4 xa = x_u4[xb + 2], xb0 = x_u4[xb + 3];
            if constexpr (!kGateHq3) { accum_hq2_16_h2(gl0.y, xa, xb0, hg0, false); if (has_row1) accum_hq2_16_h2(gl1.y, xa, xb0, hg1, false); }
            else                     { accum_hq3_16_h2(gl0.y, gh0.x >> 16, xa, xb0, hg0, false); if (has_row1) accum_hq3_16_h2(gl1.y, gh1.x >> 16, xa, xb0, hg1, false); }
            if constexpr (!kUpHq3)   { accum_hq2_16_h2(ul0.y, xa, xb0, hu0, false); if (has_row1) accum_hq2_16_h2(ul1.y, xa, xb0, hu1, false); }
            else                     { accum_hq3_16_h2(ul0.y, uh0.x >> 16, xa, xb0, hu0, false); if (has_row1) accum_hq3_16_h2(ul1.y, uh1.x >> 16, xa, xb0, hu1, false); }
        }
        {
            const float2 fg0 = __half22float2(hg0), fu0 = __half22float2(hu0);
            acc_g0 = fmaf(fg0.x + fg0.y, gsf0.x, acc_g0);
            acc_u0 = fmaf(fu0.x + fu0.y, usf0.x, acc_u0);
            if (has_row1) {
                const float2 fg1 = __half22float2(hg1), fu1 = __half22float2(hu1);
                acc_g1 = fmaf(fg1.x + fg1.y, gsf1.x, acc_g1);
                acc_u1 = fmaf(fu1.x + fu1.y, usf1.x, acc_u1);
            }
        }

        // Group 1 (32 weights)
        {
            const uint4 xa = x_u4[xb + 4], xb0 = x_u4[xb + 5];
            if constexpr (!kGateHq3) { accum_hq2_16_h2(gl0.z, xa, xb0, hg0, true); if (has_row1) accum_hq2_16_h2(gl1.z, xa, xb0, hg1, true); }
            else                     { accum_hq3_16_h2(gl0.z, gh0.y, xa, xb0, hg0, true); if (has_row1) accum_hq3_16_h2(gl1.z, gh1.y, xa, xb0, hg1, true); }
            if constexpr (!kUpHq3)   { accum_hq2_16_h2(ul0.z, xa, xb0, hu0, true); if (has_row1) accum_hq2_16_h2(ul1.z, xa, xb0, hu1, true); }
            else                     { accum_hq3_16_h2(ul0.z, uh0.y, xa, xb0, hu0, true); if (has_row1) accum_hq3_16_h2(ul1.z, uh1.y, xa, xb0, hu1, true); }
        }
        {
            const uint4 xa = x_u4[xb + 6], xb0 = x_u4[xb + 7];
            if constexpr (!kGateHq3) { accum_hq2_16_h2(gl0.w, xa, xb0, hg0, false); if (has_row1) accum_hq2_16_h2(gl1.w, xa, xb0, hg1, false); }
            else                     { accum_hq3_16_h2(gl0.w, gh0.y >> 16, xa, xb0, hg0, false); if (has_row1) accum_hq3_16_h2(gl1.w, gh1.y >> 16, xa, xb0, hg1, false); }
            if constexpr (!kUpHq3)   { accum_hq2_16_h2(ul0.w, xa, xb0, hu0, false); if (has_row1) accum_hq2_16_h2(ul1.w, xa, xb0, hu1, false); }
            else                     { accum_hq3_16_h2(ul0.w, uh0.y >> 16, xa, xb0, hu0, false); if (has_row1) accum_hq3_16_h2(ul1.w, uh1.y >> 16, xa, xb0, hu1, false); }
        }
        {
            const float2 fg0 = __half22float2(hg0), fu0 = __half22float2(hu0);
            acc_g0 = fmaf(fg0.x + fg0.y, gsf0.y, acc_g0);
            acc_u0 = fmaf(fu0.x + fu0.y, usf0.y, acc_u0);
            if (has_row1) {
                const float2 fg1 = __half22float2(hg1), fu1 = __half22float2(hu1);
                acc_g1 = fmaf(fg1.x + fg1.y, gsf1.y, acc_g1);
                acc_u1 = fmaf(fu1.x + fu1.y, usf1.y, acc_u1);
            }
        }
    }

    const float half_gts = 0.5f * gate_ts;
    const float half_uts = 0.5f * up_ts;
    acc_g0 = warp_sum32(acc_g0) * half_gts;
    acc_u0 = warp_sum32(acc_u0) * half_uts;
    if (has_row1) {
        acc_g1 = warp_sum32(acc_g1) * half_gts;
        acc_u1 = warp_sum32(acc_u1) * half_uts;
    }
    if (lane == 0) {
        const std::size_t base = static_cast<std::size_t>(slot) * static_cast<std::size_t>(I) + static_cast<std::size_t>(row0);
        if (has_row1) {
            st_cg_u32(&inter_out[base], bf162_as_u32(__floats2bfloat162_rn(silu_f32(acc_g0) * acc_u0, silu_f32(acc_g1) * acc_u1)));
        } else {
            const __nv_bfloat16 v = __float2bfloat16_rn(silu_f32(acc_g0) * acc_u0);
            std::uint16_t b; std::memcpy(&b, &v, 2);
            st_cg_u16(&inter_out[base], b);
        }
    }
}

// =============================================================================
// PILLAR 1C: Turbo 8-Expert MoE Down+Reduce+HC (I=512, Q8_1 DP4A, 128 CTAs, 2x MLP!)
//   - Grid = 128 CTAs (3.56 CTAs/SM!), Block = 128 threads (4 warps, 4 rows/warp = 16 rows/CTA)
//   - SMEM = top_k * 16 * 40 B = 5,120 B (5 KiB!) -> fits 12 CTAs/SM = 100% occ!
//   - Software-pipelines 2 experts per loop iteration (2x DRAM MLP!) + Fused HC Inject!
// =============================================================================
template <bool kDownHq3, bool kDynamicPrune, int kWarpsPerBlock>
__global__ void __launch_bounds__(128, 8) moe_turbo_hq_down_i512_dp4a_kernel(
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
    int wht_block,
    float prune_threshold,
    float prune_alpha) {
    extern __shared__ StridedQ8_32 smem_q8[];
    stage_x_bf16_to_smem_strided_q8_wht(inter_in, smem_q8, top_k * 512, wht_block);
    __syncthreads();

    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int sub_row  = lane >> 3;  // 0..3
    const int sub_lane = lane & 7;   // 0..7 (8 blk64 = ALL 512 dims in 1 shot!)
    const int row_base = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 4;
    const int row      = row_base + sub_row;
    if (row >= H) return;

    const std::size_t row_off_u4 = static_cast<std::size_t>(row_base) * 8u + static_cast<std::size_t>(lane);

    bool do_prune = false;
    int s1 = 0, s2 = 1;
    if constexpr (kDynamicPrune) {
        float w1 = -1.0f, w2 = -1.0f;
        for (int s = 0; s < top_k; ++s) {
            const float w = __ldg(expert_weights + s);
            if (w > w1) { w2 = w1; s2 = s1; w1 = w; s1 = s; }
            else if (w > w2) { w2 = w; s2 = s; }
        }
        do_prune = ((w1 + w2) > prune_threshold);
    }

    float total = 0.0f;
    // Software-pipelined 2-slot unroll for 2x DRAM request parallelism across experts!
    for (int slot = 0; slot < top_k; slot += 2) {
        const bool has_s1 = (slot + 1 < top_k);
        const std::uint64_t eid0 = static_cast<std::uint64_t>(__ldg(expert_ids + slot));
        const float ew0          = __ldg(expert_weights + slot);
        const std::uint64_t eid1 = has_s1 ? static_cast<std::uint64_t>(__ldg(expert_ids + slot + 1)) : 0ull;
        const float ew1          = has_s1 ? __ldg(expert_weights + slot + 1) : 0.0f;

        const bool pr0 = kDynamicPrune && do_prune && (slot != s1) && (slot != s2);
        const bool pr1 = kDynamicPrune && do_prune && has_s1 && ((slot + 1) != s1) && ((slot + 1) != s2);

        // Issue BOTH slots' DRAM loads upfront!
        uint4 wl0{}, wl1{};
        uint2 wh0{}, wh1{};
        float2 sf0{}, sf1{};

        if (!pr0) {
            wl0 = ld_nc_na_256B_u4(&reinterpret_cast<const uint4*>(down_lo + eid0 * down_lo_stride)[row_off_u4]);
        }
        sf0 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(
            &reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const std::uint8_t*>(down_sc) + eid0 * down_sc_stride)[row_off_u4])));
        if constexpr (kDownHq3) {
            wh0 = ld_nc_na_256B_u2(&reinterpret_cast<const uint2*>(down_hi + eid0 * down_hi_stride)[row_off_u4]);
        }

        if (has_s1) {
            if (!pr1) {
                wl1 = ld_nc_na_256B_u4(&reinterpret_cast<const uint4*>(down_lo + eid1 * down_lo_stride)[row_off_u4]);
            }
            sf1 = __half22float2(u32_as_h2(ld_nc_na_256B_u32(
                &reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const std::uint8_t*>(down_sc) + eid1 * down_sc_stride)[row_off_u4])));
            if constexpr (kDownHq3) {
                wh1 = ld_nc_na_256B_u2(&reinterpret_cast<const uint2*>(down_hi + eid1 * down_hi_stride)[row_off_u4]);
            }
        }

        // Compute slot 0
        {
            const int g0 = slot * 16 + sub_lane * 2;
            const StridedQ8_32& xa = smem_q8[g0 + 0];
            const StridedQ8_32& xb = smem_q8[g0 + 1];
            float p0;
            if constexpr (!kDownHq3) {
                p0 = fmaf(dot_hq2_32_dp4a(wl0.x, wl0.y, xa), sf0.x, dot_hq2_32_dp4a(wl0.z, wl0.w, xb) * sf0.y);
            } else if (pr0) {
                p0 = prune_alpha * fmaf(dot_hq3_hi1_32_dp4a(wh0.x, xa), sf0.x, dot_hq3_hi1_32_dp4a(wh0.y, xb) * sf0.y);
            } else {
                p0 = fmaf(dot_hq3_32_dp4a(wl0.x, wl0.y, wh0.x, xa), sf0.x, dot_hq3_32_dp4a(wl0.z, wl0.w, wh0.y, xb) * sf0.y);
            }
            total = fmaf(p0, ew0, total);
        }

        // Compute slot 1
        if (has_s1) {
            const int g1 = (slot + 1) * 16 + sub_lane * 2;
            const StridedQ8_32& xa = smem_q8[g1 + 0];
            const StridedQ8_32& xb = smem_q8[g1 + 1];
            float p1;
            if constexpr (!kDownHq3) {
                p1 = fmaf(dot_hq2_32_dp4a(wl1.x, wl1.y, xa), sf1.x, dot_hq2_32_dp4a(wl1.z, wl1.w, xb) * sf1.y);
            } else if (pr1) {
                p1 = prune_alpha * fmaf(dot_hq3_hi1_32_dp4a(wh1.x, xa), sf1.x, dot_hq3_hi1_32_dp4a(wh1.y, xb) * sf1.y);
            } else {
                p1 = fmaf(dot_hq3_32_dp4a(wl1.x, wl1.y, wh1.x, xa), sf1.x, dot_hq3_32_dp4a(wl1.z, wl1.w, wh1.y, xb) * sf1.y);
            }
            total = fmaf(p1, ew1, total);
        }
    }

    total = warp_sum8(total) * down_ts;
    if (sub_lane == 0) {
        if (shared_down_in != nullptr) {
            const float sw = (shared_weight != nullptr) ? __ldg(shared_weight) : 1.0f;
            total = fmaf(sw, __bfloat162float(__ldg(shared_down_in + row)), total);
        }
        if (y_out != nullptr) {
            y_out[row] = __float2bfloat16_rn(total);
        }
        if (R_hc_inout != nullptr && hc_inject_4 != nullptr) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float w = 2.0f * sigmoid_f32(__ldg(hc_inject_4 + c));
                const float r = __bfloat162float(R_hc_inout[c * H + row]);
                R_hc_inout[c * H + row] = __float2bfloat16_rn(fmaf(w, total, r));
            }
        }
    }
}

// =============================================================================
// PILLAR 1D: Turbo 8-Expert MoE Down+Reduce+HC (I=512, Pure FP16x2 Acc, 128 CTAs!)
// =============================================================================
template <bool kDownHq3, int kWarpsPerBlock>
__global__ void __launch_bounds__(128, 6) moe_turbo_hq_down_i512_h2acc_kernel(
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
    const int sub_row  = lane >> 3;
    const int sub_lane = lane & 7;
    const int row_base = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 4;
    const int row      = row_base + sub_row;
    if (row >= H) return;

    const std::size_t row_off_u4 = static_cast<std::size_t>(row_base) * 8u + static_cast<std::size_t>(lane);
    const uint4* x_u4_all = reinterpret_cast<const uint4*>(smem_pair_h2);

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const std::uint64_t eid = static_cast<std::uint64_t>(__ldg(expert_ids + slot));
        const float ew          = __ldg(expert_weights + slot);

        const uint4 wl = ld_nc_na_256B_u4(&reinterpret_cast<const uint4*>(down_lo + eid * down_lo_stride)[row_off_u4]);
        const float2 sf = __half22float2(u32_as_h2(ld_nc_na_256B_u32(
            &reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const std::uint8_t*>(down_sc) + eid * down_sc_stride)[row_off_u4])));
        const uint2 wh = kDownHq3
                             ? ld_nc_na_256B_u2(&reinterpret_cast<const uint2*>(down_hi + eid * down_hi_stride)[row_off_u4])
                             : make_uint2(0u, 0u);

        const int xb = (slot << 6) + (sub_lane << 3);
        __half2 h0, h1;
        if constexpr (!kDownHq3) {
            accum_hq2_16_h2(wl.x, x_u4_all[xb + 0], x_u4_all[xb + 1], h0, true);
            accum_hq2_16_h2(wl.y, x_u4_all[xb + 2], x_u4_all[xb + 3], h0, false);
            accum_hq2_16_h2(wl.z, x_u4_all[xb + 4], x_u4_all[xb + 5], h1, true);
            accum_hq2_16_h2(wl.w, x_u4_all[xb + 6], x_u4_all[xb + 7], h1, false);
        } else {
            accum_hq3_16_h2(wl.x, wh.x,       x_u4_all[xb + 0], x_u4_all[xb + 1], h0, true);
            accum_hq3_16_h2(wl.y, wh.x >> 16, x_u4_all[xb + 2], x_u4_all[xb + 3], h0, false);
            accum_hq3_16_h2(wl.z, wh.y,       x_u4_all[xb + 4], x_u4_all[xb + 5], h1, true);
            accum_hq3_16_h2(wl.w, wh.y >> 16, x_u4_all[xb + 6], x_u4_all[xb + 7], h1, false);
        }
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        total = fmaf(fmaf(f0.x + f0.y, sf.x, (f1.x + f1.y) * sf.y), ew, total);
    }

    total = warp_sum8(total) * (0.5f * down_ts);
    if (sub_lane == 0) {
        if (shared_down_in != nullptr) {
            const float sw = (shared_weight != nullptr) ? __ldg(shared_weight) : 1.0f;
            total = fmaf(sw, __bfloat162float(__ldg(shared_down_in + row)), total);
        }
        if (y_out != nullptr) {
            y_out[row] = __float2bfloat16_rn(total);
        }
        if (R_hc_inout != nullptr && hc_inject_4 != nullptr) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float w = 2.0f * sigmoid_f32(__ldg(hc_inject_4 + c));
                const float r = __bfloat162float(R_hc_inout[c * H + row]);
                R_hc_inout[c * H + row] = __float2bfloat16_rn(fmaf(w, total, r));
            }
        }
    }
}

// =============================================================================
// PILLAR 3A: Turbo Raw Zero-Copy NVFP4 Decode GEMV (337 -> 380-405+ GB/s!)
//   - Stages x[K] ONCE per CTA into SMEM as half2 (4 KiB for K=2048 -> 0 BF16->FP16
//     conversions in inner loop!)
//   - 8 warps/CTA x 4 rows/warp = 32 rows/CTA (4-way DRAM MLP + 4x SMEM reuse!)
//   - Pure half2 group accumulator (cuts HADD2.F32 16x & FADD 12x!)
// =============================================================================
template <int kWarpsPerBlock, int kRowsPerWarp, typename OutT = __nv_bfloat16>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, (kWarpsPerBlock == 4 ? 8 : 4)) gemv_nvfp4_turbo_raw_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    float tensor_scale,
    OutT* __restrict__ y,
    int N,
    int K) {
    extern __shared__ std::uint32_t smem_x_h2[];
    const int tid = threadIdx.x;
    const int k_pairs = K >> 1;
    const std::uint32_t* x_bf2 = reinterpret_cast<const std::uint32_t*>(x);
    for (int i = tid; i < k_pairs; i += kWarpsPerBlock * 32) {
        smem_x_h2[i] = h2_as_u32(__float22half2_rn(__bfloat1622float2(u32_as_bf162(__ldg(&x_bf2[i])))));
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= N) return;
    const bool all_valid = (row0 + kRowsPerWarp <= N);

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
        uint4 wv[kRowsPerWarp];
        float2 sf[kRowsPerWarp];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            if (all_valid || (row0 + r < N)) {
                const std::size_t roff = static_cast<std::size_t>(r) * row_w_u4 + idx;
                wv[r] = ld_nc_na_u4(&w0_vec[roff]);
                sf[r] = decode_e4m3x2_to_f2(ld_nc_na_u16(&s0_vec[roff]));
            }
        }

        const uint4 x0 = x_u4[idx * 4 + 0];
        const uint4 x1 = x_u4[idx * 4 + 1];
        const uint4 x2 = x_u4[idx * 4 + 2];
        const uint4 x3 = x_u4[idx * 4 + 3];

#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            if (all_valid || (row0 + r < N)) {
                acc[r] = fmaf(dot_e2m1x16_h2_acc(wv[r].x, wv[r].y, x0, x1), sf[r].x, acc[r]);
                acc[r] = fmaf(dot_e2m1x16_h2_acc(wv[r].z, wv[r].w, x2, x3), sf[r].y, acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        if (all_valid || (row0 + r < N)) {
            const float v = warp_sum32(acc[r]) * tensor_scale;
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 4) {
                    y[row0 + r] = v;
                } else {
                    y[row0 + r] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

// =============================================================================
// PILLAR 3B: Optional Tile-4x256 Interleaved NVFP4 Repacker & Turbo GEMV!
//   Each [4 rows x 256 cols] tile = 576 B contiguous in DRAM:
//     bytes [0..511]   : 32 x uint4 (row r in 0..3, blk k8 in 0..7 -> idx = r*8 + k8)
//     bytes [512..575] : 32 x uint16 (matching UE4M3 scale pairs for each uint4!)
//   1 warp (32 lanes) reads 512 B fp4 (16 B/lane) + 64 B scales (2 B/lane) from ONE
//   contiguous 576 B region -> 4 rows in 1 coalesced stream, 0 cross-array TLB misses!
// =============================================================================
__global__ void repack_nvfp4_tile4x256_kernel(
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    std::uint8_t* __restrict__ W_tiled_out,
    int N,
    int K) {
    const int kt = K >> 8;
    const int tile_n = static_cast<int>(blockIdx.y);
    const int tile_k = static_cast<int>(blockIdx.x);
    const int lane   = threadIdx.x;  // 0..31 -> r = lane >> 3 (0..3), k8 = lane & 7 (0..7)
    const int r      = lane >> 3;
    const int k8     = lane & 7;
    const int row    = tile_n * 4 + r;

    std::uint8_t* tile_dst = W_tiled_out +
        (static_cast<std::size_t>(tile_n) * static_cast<std::size_t>(kt) + static_cast<std::size_t>(tile_k)) * 576u;
    uint4* dst_w         = reinterpret_cast<uint4*>(tile_dst);
    std::uint16_t* dst_s = reinterpret_cast<std::uint16_t*>(tile_dst + 512u);

    if (row < N) {
        const std::size_t row_w_u4  = static_cast<std::size_t>(K >> 5);
        const std::size_t col_u4    = static_cast<std::size_t>(tile_k) * 8u + static_cast<std::size_t>(k8);
        dst_w[lane] = reinterpret_cast<const uint4*>(W_fp4)[static_cast<std::size_t>(row) * row_w_u4 + col_u4];
        dst_s[lane] = reinterpret_cast<const std::uint16_t*>(W_scales)[static_cast<std::size_t>(row) * row_w_u4 + col_u4];
    } else {
        dst_w[lane] = make_uint4(0u, 0u, 0u, 0u);
        dst_s[lane] = 0u;
    }
}

template <int kWarpsPerBlock>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, (kWarpsPerBlock == 2 ? 12 : 8)) gemv_nvfp4_turbo_tile4x256_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ W_tiled,
    float tensor_scale,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    extern __shared__ std::uint32_t smem_x_h2[];
    const int tid = threadIdx.x;
    const int k_pairs = K >> 1;
    const std::uint32_t* x_bf2 = reinterpret_cast<const std::uint32_t*>(x);
    for (int i = tid; i < k_pairs; i += kWarpsPerBlock * 32) {
        smem_x_h2[i] = h2_as_u32(__float22half2_rn(__bfloat1622float2(u32_as_bf162(__ldg(&x_bf2[i])))));
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int sub_r   = lane >> 3;  // 0..3 (4 rows cooperatively per warp!)
    const int k8      = lane & 7;   // 0..7 (8 x 32 = 256 elems/tile!)
    const int tile_n  = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    const int row     = tile_n * 4 + sub_r;
    if (tile_n * 4 >= N) return;

    const int kt = K >> 8;
    const std::uint8_t* tile_base = W_tiled + static_cast<std::size_t>(tile_n) * static_cast<std::size_t>(kt) * 576u;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(smem_x_h2);

    float acc = 0.0f;
    // Unroll 2x over K-tiles without L2::256B over-prefetch past 576B tile boundaries!
    for (int tk = 0; tk < kt; tk += 2) {
        const std::uint8_t* t0 = tile_base + static_cast<std::size_t>(tk) * 576u;
        const uint4 w0  = ld_nc_na_u4(&reinterpret_cast<const uint4*>(t0)[lane]);
        const float2 s0 = decode_e4m3x2_to_f2(ld_nc_na_u16(&reinterpret_cast<const std::uint16_t*>(t0 + 512u)[lane]));

        uint4 w1{};
        float2 s1{};
        const bool has_t1 = (tk + 1 < kt);
        if (has_t1) {
            const std::uint8_t* t1 = tile_base + static_cast<std::size_t>(tk + 1) * 576u;
            w1 = ld_nc_na_u4(&reinterpret_cast<const uint4*>(t1)[lane]);
            s1 = decode_e4m3x2_to_f2(ld_nc_na_u16(&reinterpret_cast<const std::uint16_t*>(t1 + 512u)[lane]));
        }

        const int xb0 = (tk * 8 + k8) * 4;
        acc = fmaf(dot_e2m1x16_h2_acc(w0.x, w0.y, x_u4[xb0 + 0], x_u4[xb0 + 1]), s0.x, acc);
        acc = fmaf(dot_e2m1x16_h2_acc(w0.z, w0.w, x_u4[xb0 + 2], x_u4[xb0 + 3]), s0.y, acc);

        if (has_t1) {
            const int xb1 = ((tk + 1) * 8 + k8) * 4;
            acc = fmaf(dot_e2m1x16_h2_acc(w1.x, w1.y, x_u4[xb1 + 0], x_u4[xb1 + 1]), s1.x, acc);
            acc = fmaf(dot_e2m1x16_h2_acc(w1.z, w1.w, x_u4[xb1 + 2], x_u4[xb1 + 3]), s1.y, acc);
        }
    }

    acc = warp_sum8(acc) * tensor_scale;
    if (k8 == 0 && row < N) {
        y[row] = __float2bfloat16_rn(acc);
    }
}

}  // namespace

// =============================================================================
// Public Launchers
// =============================================================================
void moe_turbo_hq_gate_up_wht_q8(
    const __nv_bfloat16* x,
    const int* expert_ids,
    const qwen4::q4sm::HqExpertWeights& gate_w,
    const qwen4::q4sm::HqExpertWeights& up_w,
    void* inter_q8_out,
    int top_k,
    int H,
    int I,
    cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(I / 64), static_cast<unsigned>(top_k));  // (8, 8) = 64 CTAs (1 wave!)
    const std::size_t smem = static_cast<std::size_t>(H >> 5) * sizeof(StridedQ8_32);
    const bool g3 = (gate_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    const bool u3 = (up_w.dtype   == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    auto* dst = static_cast<StridedQ8_32*>(inter_q8_out);
    if (!g3 && !u3) {
        moe_turbo_hq_gate_up_wht_q8_kernel<false, false, false><<<grid, 512, smem, stream>>>(
            x, expert_ids, nullptr,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            dst, H, I, top_k, gate_w.wht_block, 2.0f, 1.25f);
    } else if (g3 && u3) {
        moe_turbo_hq_gate_up_wht_q8_kernel<true, true, false><<<grid, 512, smem, stream>>>(
            x, expert_ids, nullptr,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            dst, H, I, top_k, gate_w.wht_block, 2.0f, 1.25f);
    } else if (g3) {
        moe_turbo_hq_gate_up_wht_q8_kernel<true, false, false><<<grid, 512, smem, stream>>>(
            x, expert_ids, nullptr,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            dst, H, I, top_k, gate_w.wht_block, 2.0f, 1.25f);
    } else {
        moe_turbo_hq_gate_up_wht_q8_kernel<false, true, false><<<grid, 512, smem, stream>>>(
            x, expert_ids, nullptr,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            dst, H, I, top_k, gate_w.wht_block, 2.0f, 1.25f);
    }
    CUDA_CHECK(cudaGetLastError());
}

void moe_turbo_hq_down_from_q8_hc(
    const void* inter_q8_in,
    const int* expert_ids,
    const float* expert_weights,
    const qwen4::q4sm::HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,
    const float* shared_weight,
    __nv_bfloat16* y_out,
    int top_k,
    int H,
    int I,
    cudaStream_t stream,
    __nv_bfloat16* R_hc_inout,
    const float* hc_inject_4) {
    (void)I;
    const unsigned grid = static_cast<unsigned>((H + 7) / 8);  // 256 CTAs x 128 thr (7.11 CTAs/SM, 0 B SMEM!)
    const bool d3 = (down_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    const auto* src = static_cast<const StridedQ8_32*>(inter_q8_in);
    if (!d3) {
        moe_turbo_hq_down_from_q8_hc_kernel<false, false><<<grid, 128, 0, stream>>>(
            src, expert_ids, expert_weights,
            down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
            down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
            shared_down_in, shared_weight, y_out, R_hc_inout, hc_inject_4,
            top_k, H, 2.0f, 1.25f);
    } else {
        moe_turbo_hq_down_from_q8_hc_kernel<true, false><<<grid, 128, 0, stream>>>(
            src, expert_ids, expert_weights,
            down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
            down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
            shared_down_in, shared_weight, y_out, R_hc_inout, hc_inject_4,
            top_k, H, 2.0f, 1.25f);
    }
    CUDA_CHECK(cudaGetLastError());
}

void moe_turbo_hq3_gate_up_wht_q8_pruned(
    const __nv_bfloat16* x,
    const int* expert_ids,
    const float* expert_weights,
    const qwen4::q4sm::HqExpertWeights& gate_w,
    const qwen4::q4sm::HqExpertWeights& up_w,
    void* inter_q8_out,
    int top_k,
    int H,
    int I,
    float prune_threshold,
    float prune_alpha,
    cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(I / 64), static_cast<unsigned>(top_k));
    const std::size_t smem = static_cast<std::size_t>(H >> 5) * sizeof(StridedQ8_32);
    auto* dst = static_cast<StridedQ8_32*>(inter_q8_out);
    moe_turbo_hq_gate_up_wht_q8_kernel<true, true, true><<<grid, 512, smem, stream>>>(
        x, expert_ids, expert_weights,
        gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
        up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
        dst, H, I, top_k, gate_w.wht_block, prune_threshold, prune_alpha);
    CUDA_CHECK(cudaGetLastError());
}

void moe_turbo_hq3_down_from_q8_hc_pruned(
    const void* inter_q8_in,
    const int* expert_ids,
    const float* expert_weights,
    const qwen4::q4sm::HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,
    const float* shared_weight,
    __nv_bfloat16* y_out,
    int top_k,
    int H,
    int I,
    float prune_threshold,
    float prune_alpha,
    cudaStream_t stream,
    __nv_bfloat16* R_hc_inout,
    const float* hc_inject_4) {
    (void)I;
    const unsigned grid = static_cast<unsigned>((H + 7) / 8);
    const auto* src = static_cast<const StridedQ8_32*>(inter_q8_in);
    moe_turbo_hq_down_from_q8_hc_kernel<true, true><<<grid, 128, 0, stream>>>(
        src, expert_ids, expert_weights,
        down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
        down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
        shared_down_in, shared_weight, y_out, R_hc_inout, hc_inject_4,
        top_k, H, prune_threshold, prune_alpha);
    CUDA_CHECK(cudaGetLastError());
}

void moe_turbo_hq_gate_up_silu(
    const __nv_bfloat16* x,
    const int* expert_ids,
    const qwen4::q4sm::HqExpertWeights& gate_w,
    const qwen4::q4sm::HqExpertWeights& up_w,
    __nv_bfloat16* inter_out,
    int top_k,
    int H,
    int I,
    HqTurboMode mode,
    cudaStream_t stream) {
    constexpr int kW = 8;
    const dim3 grid(static_cast<unsigned>((I + (kW * 2) - 1) / (kW * 2)), static_cast<unsigned>(top_k));
    const bool g3 = (gate_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    const bool u3 = (up_w.dtype   == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);

    if (mode == HqTurboMode::Q8_DP4A) {
        const std::size_t smem = static_cast<std::size_t>(H >> 5) * sizeof(StridedQ8_32);
        if (!g3 && !u3) {
            moe_turbo_hq_gate_up_dp4a_kernel<false, false, false, kW><<<grid, kW * 32, smem, stream>>>(
                x, expert_ids, nullptr,
                gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
                up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
                inter_out, H, I, top_k, gate_w.wht_block, 2.0f, 1.5f);
        } else if (g3 && u3) {
            moe_turbo_hq_gate_up_dp4a_kernel<true, true, false, kW><<<grid, kW * 32, smem, stream>>>(
                x, expert_ids, nullptr,
                gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
                up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
                inter_out, H, I, top_k, gate_w.wht_block, 2.0f, 1.5f);
        } else if (g3) {
            moe_turbo_hq_gate_up_dp4a_kernel<true, false, false, kW><<<grid, kW * 32, smem, stream>>>(
                x, expert_ids, nullptr,
                gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
                up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
                inter_out, H, I, top_k, gate_w.wht_block, 2.0f, 1.5f);
        } else {
            moe_turbo_hq_gate_up_dp4a_kernel<false, true, false, kW><<<grid, kW * 32, smem, stream>>>(
                x, expert_ids, nullptr,
                gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
                up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
                inter_out, H, I, top_k, gate_w.wht_block, 2.0f, 1.5f);
        }
    } else {
        const std::size_t smem = static_cast<std::size_t>(H) * sizeof(__half);
        if (!g3 && !u3) {
            moe_turbo_hq_gate_up_h2acc_kernel<false, false, kW><<<grid, kW * 32, smem, stream>>>(
                x, expert_ids,
                gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
                up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
                inter_out, H, I, gate_w.wht_block);
        } else if (g3 && u3) {
            moe_turbo_hq_gate_up_h2acc_kernel<true, true, kW><<<grid, kW * 32, smem, stream>>>(
                x, expert_ids,
                gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
                up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
                inter_out, H, I, gate_w.wht_block);
        } else if (g3) {
            moe_turbo_hq_gate_up_h2acc_kernel<true, false, kW><<<grid, kW * 32, smem, stream>>>(
                x, expert_ids,
                gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
                up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
                inter_out, H, I, gate_w.wht_block);
        } else {
            moe_turbo_hq_gate_up_h2acc_kernel<false, true, kW><<<grid, kW * 32, smem, stream>>>(
                x, expert_ids,
                gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
                up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
                inter_out, H, I, gate_w.wht_block);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void moe_turbo_hq_down_reduce(
    const __nv_bfloat16* inter_in,
    const int* expert_ids,
    const float* expert_weights,
    const qwen4::q4sm::HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,
    const float* shared_weight,
    __nv_bfloat16* y_out,
    int top_k,
    int H,
    int I,
    HqTurboMode mode,
    cudaStream_t stream,
    __nv_bfloat16* R_hc_inout,
    const float* hc_inject_4) {
    (void)I;  // Specialized for Qwen4 I = 512 (128 CTAs x 4 warps x 4 rows/warp = 2048!)
    constexpr int kW = 4;
    const unsigned grid = static_cast<unsigned>((H + (kW * 4) - 1) / (kW * 4));
    const bool d3 = (down_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);

    if (mode == HqTurboMode::Q8_DP4A) {
        const std::size_t smem = static_cast<std::size_t>((top_k * 512) >> 5) * sizeof(StridedQ8_32);
        if (!d3) {
            moe_turbo_hq_down_i512_dp4a_kernel<false, false, kW><<<grid, kW * 32, smem, stream>>>(
                inter_in, expert_ids, expert_weights,
                down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
                down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
                shared_down_in, shared_weight, y_out, R_hc_inout, hc_inject_4,
                top_k, H, down_w.wht_block, 2.0f, 1.5f);
        } else {
            moe_turbo_hq_down_i512_dp4a_kernel<true, false, kW><<<grid, kW * 32, smem, stream>>>(
                inter_in, expert_ids, expert_weights,
                down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
                down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
                shared_down_in, shared_weight, y_out, R_hc_inout, hc_inject_4,
                top_k, H, down_w.wht_block, 2.0f, 1.5f);
        }
    } else {
        const std::size_t smem = static_cast<std::size_t>(top_k * 512) * sizeof(__half);
        if (!d3) {
            moe_turbo_hq_down_i512_h2acc_kernel<false, kW><<<grid, kW * 32, smem, stream>>>(
                inter_in, expert_ids, expert_weights,
                down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
                down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
                shared_down_in, shared_weight, y_out, R_hc_inout, hc_inject_4,
                top_k, H, down_w.wht_block);
        } else {
            moe_turbo_hq_down_i512_h2acc_kernel<true, kW><<<grid, kW * 32, smem, stream>>>(
                inter_in, expert_ids, expert_weights,
                down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
                down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
                shared_down_in, shared_weight, y_out, R_hc_inout, hc_inject_4,
                top_k, H, down_w.wht_block);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void moe_turbo_hq3_gate_up_silu_pruned(
    const __nv_bfloat16* x,
    const int* expert_ids,
    const float* expert_weights,
    const qwen4::q4sm::HqExpertWeights& gate_w,
    const qwen4::q4sm::HqExpertWeights& up_w,
    __nv_bfloat16* inter_out,
    int top_k,
    int H,
    int I,
    float prune_threshold,
    float prune_alpha,
    cudaStream_t stream) {
    constexpr int kW = 8;
    const dim3 grid(static_cast<unsigned>((I + (kW * 2) - 1) / (kW * 2)), static_cast<unsigned>(top_k));
    const std::size_t smem = static_cast<std::size_t>(H >> 5) * sizeof(StridedQ8_32);
    moe_turbo_hq_gate_up_dp4a_kernel<true, true, true, kW><<<grid, kW * 32, smem, stream>>>(
        x, expert_ids, expert_weights,
        gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
        up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
        inter_out, H, I, top_k, gate_w.wht_block, prune_threshold, prune_alpha);
    CUDA_CHECK(cudaGetLastError());
}

void moe_turbo_hq3_down_reduce_pruned(
    const __nv_bfloat16* inter_in,
    const int* expert_ids,
    const float* expert_weights,
    const qwen4::q4sm::HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,
    const float* shared_weight,
    __nv_bfloat16* y_out,
    int top_k,
    int H,
    int I,
    float prune_threshold,
    float prune_alpha,
    cudaStream_t stream,
    __nv_bfloat16* R_hc_inout,
    const float* hc_inject_4) {
    (void)I;
    constexpr int kW = 4;
    const unsigned grid = static_cast<unsigned>((H + (kW * 4) - 1) / (kW * 4));
    const std::size_t smem = static_cast<std::size_t>((top_k * 512) >> 5) * sizeof(StridedQ8_32);
    moe_turbo_hq_down_i512_dp4a_kernel<true, true, kW><<<grid, kW * 32, smem, stream>>>(
        inter_in, expert_ids, expert_weights,
        down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
        down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
        shared_down_in, shared_weight, y_out, R_hc_inout, hc_inject_4,
        top_k, H, down_w.wht_block, prune_threshold, prune_alpha);
    CUDA_CHECK(cudaGetLastError());
}

void gemv_nvfp4_turbo_raw_bf16(
    const __nv_bfloat16* x,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream) {
    const std::size_t smem = static_cast<std::size_t>(K) * sizeof(__half);
    if (N <= 4096) {
        constexpr int kW = 4;
        constexpr int kR = 2;
        const unsigned grid = static_cast<unsigned>((N + kW * kR - 1) / (kW * kR));
        gemv_nvfp4_turbo_raw_kernel<kW, kR, __nv_bfloat16><<<grid, kW * 32, smem, stream>>>(
            x, W_fp4, W_scales, tensor_scale, y, N, K);
    } else {
        constexpr int kW = 8;
        constexpr int kR = 4;
        const unsigned grid = static_cast<unsigned>((N + kW * kR - 1) / (kW * kR));
        gemv_nvfp4_turbo_raw_kernel<kW, kR, __nv_bfloat16><<<grid, kW * 32, smem, stream>>>(
            x, W_fp4, W_scales, tensor_scale, y, N, K);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_nvfp4_turbo_raw_f32(
    const __nv_bfloat16* x,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    float* y_f32,
    int N,
    int K,
    cudaStream_t stream) {
    const std::size_t smem = static_cast<std::size_t>(K) * sizeof(__half);
    if (N <= 4096) {
        constexpr int kW = 4;
        constexpr int kR = 2;
        const unsigned grid = static_cast<unsigned>((N + kW * kR - 1) / (kW * kR));
        gemv_nvfp4_turbo_raw_kernel<kW, kR, float><<<grid, kW * 32, smem, stream>>>(
            x, W_fp4, W_scales, tensor_scale, y_f32, N, K);
    } else {
        constexpr int kW = 8;
        constexpr int kR = 4;
        const unsigned grid = static_cast<unsigned>((N + kW * kR - 1) / (kW * kR));
        gemv_nvfp4_turbo_raw_kernel<kW, kR, float><<<grid, kW * 32, smem, stream>>>(
            x, W_fp4, W_scales, tensor_scale, y_f32, N, K);
    }
    CUDA_CHECK(cudaGetLastError());
}

void repack_nvfp4_to_tile4x256(
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    std::uint8_t* W_tiled_out,
    int N,
    int K,
    cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(K >> 8), static_cast<unsigned>((N + 3) / 4));
    repack_nvfp4_tile4x256_kernel<<<grid, 32, 0, stream>>>(W_fp4, W_scales, W_tiled_out, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void gemv_nvfp4_turbo_tile4x256_bf16(
    const __nv_bfloat16* x,
    const std::uint8_t* W_tiled,
    float tensor_scale,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream) {
    const std::size_t smem = static_cast<std::size_t>(K) * sizeof(__half);
    if (N <= 4096) {
        constexpr int kW = 2;
        const unsigned grid = static_cast<unsigned>((N + kW * 4 - 1) / (kW * 4));
        gemv_nvfp4_turbo_tile4x256_kernel<kW><<<grid, kW * 32, smem, stream>>>(
            x, W_tiled, tensor_scale, y, N, K);
    } else {
        constexpr int kW = 4;
        const unsigned grid = static_cast<unsigned>((N + kW * 4 - 1) / (kW * 4));
        gemv_nvfp4_turbo_tile4x256_kernel<kW><<<grid, kW * 32, smem, stream>>>(
            x, W_tiled, tensor_scale, y, N, K);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwen4::q4sm_turbo
