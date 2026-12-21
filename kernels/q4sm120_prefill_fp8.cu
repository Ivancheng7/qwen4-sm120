#include "q4sm120_prefill_fp8.cuh"
#include "q4sm120_e8p_v2.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace qwen4::q4sm {

namespace {

// =============================================================================
// Low-Level sm_120a PTX Primitives (libcudart ONLY — Zero Third-Party Libs)
// =============================================================================

__host__ __device__ __forceinline__ int div_up_fp8(int a, int b) {
    return (a + b - 1) / b;
}

__host__ __device__ __forceinline__ std::size_t align_up_256_fp8(std::size_t n) {
    return (n + 255ULL) & ~255ULL;
}

__device__ __forceinline__ unsigned smem_u32_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ __nv_bfloat162 u32_as_bf162(std::uint32_t u) {
    __nv_bfloat162 b;
    std::memcpy(&b, &u, sizeof(b));
    return b;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool valid) {
    const unsigned dst = smem_u32_addr(smem_ptr);
    const int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(dst), "l"(gmem_ptr), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    unsigned& r0,
    unsigned& r1,
    unsigned& r2,
    unsigned& r3,
    unsigned smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

// Blackwell sm_120a Hardware Block-Scaled 2x FP8 Tensor Core MMA (168.84 TF ceiling):
//   SASS: QMMA.SF.16832.F32.E4M3.E4M3.E8
template <unsigned short ByteA, unsigned short ByteB>
__device__ __forceinline__ void mma_sync_m16n8k32_mxf8(
    float& c0,
    float& c1,
    float& c2,
    float& c3,
    unsigned a0,
    unsigned a1,
    unsigned a2,
    unsigned a3,
    unsigned b0,
    unsigned b1,
    unsigned sfa,
    unsigned sfb) {
    static_assert(ByteA < 4 && ByteB < 4);
    constexpr unsigned short kByteA = ByteA;
    constexpr unsigned short kByteB = ByteB;
    constexpr unsigned short kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kByteA), "h"(kTid),
          "r"(sfb), "h"(kByteB), "h"(kTid));
}

// PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b -> byte[1] = a (hi), byte[0] = b (lo)
__device__ __forceinline__ std::uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
    std::uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// Bank-conflict-free 64-byte row XOR swizzle (4 x 16B segments per row)
__device__ __forceinline__ int swizzle_64b_offset(int row, int col_byte) {
    const int seg = (col_byte >> 4) ^ ((row >> 1) & 3);
    return (row << 6) + (seg << 4);
}

// Orthonormal Walsh-Hadamard Transform (Register-Level, 0 B SMEM, 0 Spills)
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

// =============================================================================
// Vectorized 16-Weight PRMT.B32 Register-LUT HQ2_G32 & HQ3_G32 -> FP8 + UE8M0
// =============================================================================

__device__ __forceinline__ void split_fp16_scale_ue8m0(
    std::uint16_t sc_u16, std::uint8_t& ue8m0_out, float& m_out) {
    const float s = __half2float(__ushort_as_half(sc_u16));
    const std::uint32_t bits = __float_as_uint(s);
    const std::uint32_t exp8 = (bits >> 23) & 0xFFu;
    if (exp8 == 0u) {
        ue8m0_out = 0x7Fu;
        m_out = 0.0f;
    } else {
        ue8m0_out = static_cast<std::uint8_t>(exp8);
        m_out = __uint_as_float((bits & 0x807FFFFFu) | 0x3F800000u);
    }
}

template <bool kIsHq3>
__device__ __forceinline__ void build_hq_fp8_lut(
    float m, std::uint32_t& lut_lo, std::uint32_t& lut_hi) {
    if constexpr (!kIsHq3) {
        const std::uint32_t pos = cvt_f32x2_to_e4m3x2(0.5f * m, 1.5f * m);
        const std::uint32_t neg = pos ^ 0x8080u;
        lut_lo = __byte_perm(neg, pos, 0x5401u);
        lut_hi = 0u;
    } else {
        const std::uint32_t p01 = cvt_f32x2_to_e4m3x2(0.5f * m, 1.5f * m);
        const std::uint32_t p23 = cvt_f32x2_to_e4m3x2(2.5f * m, 3.5f * m);
        lut_hi = p01 | (p23 << 16);
        lut_lo = __byte_perm(lut_hi, 0u, 0x0123u) ^ 0x80808080u;
    }
}

template <bool kIsHq3>
__device__ __forceinline__ uint4 decode_hq_16_to_fp8_u4_fast(
    std::uint32_t wlo,
    std::uint32_t whi16,
    std::uint32_t lut_lo,
    std::uint32_t lut_hi) {
    std::uint32_t s01 = (wlo & 0x03030303u) | ((wlo & 0x0C0C0C0Cu) << 2);
    std::uint32_t s23 = ((wlo >> 4) & 0x03030303u) | ((wlo >> 2) & 0x30303030u);

    if constexpr (kIsHq3) {
        const std::uint32_t h_lo_a = ((whi16 & 0x0101u) << 2) | ((whi16 & 0x0202u) << 5);
        const std::uint32_t h_lo_b = ((whi16 & 0x1010u) >> 2) | ((whi16 & 0x2020u) << 1);
        const std::uint32_t h_hi_a = ((whi16 & 0x0404u))      | ((whi16 & 0x0808u) << 3);
        const std::uint32_t h_hi_b = ((whi16 & 0x4040u) >> 4) | ((whi16 & 0x8080u) >> 1);
        s01 |= __byte_perm(h_lo_a, h_lo_b, 0x5140u);
        s23 |= __byte_perm(h_hi_a, h_hi_b, 0x5140u);
    }

    const std::uint32_t sel0 = __byte_perm(s01, s23, 0x0040u);
    const std::uint32_t sel1 = __byte_perm(s01, s23, 0x0051u);
    const std::uint32_t sel2 = __byte_perm(s01, s23, 0x0062u);
    const std::uint32_t sel3 = __byte_perm(s01, s23, 0x0073u);

    uint4 out;
    out.x = __byte_perm(lut_lo, lut_hi, sel0);
    out.y = __byte_perm(lut_lo, lut_hi, sel1);
    out.z = __byte_perm(lut_lo, lut_hi, sel2);
    out.w = __byte_perm(lut_lo, lut_hi, sel3);
    return out;
}

// Decode ONE 32-weight E8P_G64 group (4 x uint16 codes = uint2) -> 64B-swizzled SMEM FP8 + UE8M0
__device__ __forceinline__ float ue4m3_byte_to_f32_fp8(std::uint8_t b) {
    const std::uint16_t pair = static_cast<std::uint16_t>(b);
    std::uint32_t h2_bits;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_bits) : "h"(pair));
    __half2 h2;
    std::memcpy(&h2, &h2_bits, sizeof(h2));
    return __low2float(h2);
}

__device__ __forceinline__ void split_ue4m3_scale_ue8m0(
    std::uint8_t sc_u8, std::uint8_t& ue8m0_out, float& m_out) {
    const float s = ue4m3_byte_to_f32_fp8(sc_u8);
    const std::uint32_t bits = __float_as_uint(s);
    const std::uint32_t exp8 = (bits >> 23) & 0xFFu;
    if (exp8 == 0u) {
        ue8m0_out = 0x7Fu;
        m_out = 0.0f;
    } else {
        ue8m0_out = static_cast<std::uint8_t>(exp8);
        m_out = __uint_as_float((bits & 0x807FFFFFu) | 0x3F800000u);
    }
}

__device__ __forceinline__ std::uint32_t e8p_apply_sign4_fp8(std::uint32_t mag4, std::uint32_t s4) {
    const std::uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    const std::uint32_t m4   = (ones << 8) - ones;
    return (mag4 ^ m4) + ones;
}

__device__ __forceinline__ std::uint32_t e8p_s8x4_to_e4m3x4(std::uint32_t w4, float m) {
    const float f0 = static_cast<float>(static_cast<std::int8_t>(w4 & 0xFFu)) * m;
    const float f1 = static_cast<float>(static_cast<std::int8_t>((w4 >> 8) & 0xFFu)) * m;
    const float f2 = static_cast<float>(static_cast<std::int8_t>((w4 >> 16) & 0xFFu)) * m;
    const float f3 = static_cast<float>(static_cast<std::int8_t>((w4 >> 24) & 0xFFu)) * m;
    const std::uint32_t p01 = cvt_f32x2_to_e4m3x2(f0, f1);
    const std::uint32_t p23 = cvt_f32x2_to_e4m3x2(f2, f3);
    return p01 | (p23 << 16);
}

__device__ __forceinline__ void decode_e8p_grp32_to_smem_fp8(
    const uint2& wl2,
    std::uint8_t sc_u8,
    bool valid,
    const uint2* __restrict__ smem_cb,
    unsigned char* __restrict__ b_smem_stage,
    std::uint8_t* __restrict__ b_sf_u8_stage,
    int local_row,
    int grp) {
    const int col_base = grp << 5;  // 0 or 32
    if (valid) {
        std::uint8_t e;
        float m;
        split_ue4m3_scale_ue8m0(sc_u8, e, m);
        uint4 q0, q1;
        {
            const std::uint32_t c0 = wl2.x & 0xFFFFu;
            const std::uint32_t c1 = wl2.x >> 16;
            const uint2 m0 = smem_cb[c0 & 0xFFu];
            const uint2 m1 = smem_cb[c1 & 0xFFu];
            q0.x = e8p_s8x4_to_e4m3x4(e8p_apply_sign4_fp8(m0.x, (c0 >> 8) & 0xFu), m);
            q0.y = e8p_s8x4_to_e4m3x4(e8p_apply_sign4_fp8(m0.y, (c0 >> 12) & 0xFu), m);
            q0.z = e8p_s8x4_to_e4m3x4(e8p_apply_sign4_fp8(m1.x, (c1 >> 8) & 0xFu), m);
            q0.w = e8p_s8x4_to_e4m3x4(e8p_apply_sign4_fp8(m1.y, (c1 >> 12) & 0xFu), m);
        }
        {
            const std::uint32_t c2 = wl2.y & 0xFFFFu;
            const std::uint32_t c3 = wl2.y >> 16;
            const uint2 m2 = smem_cb[c2 & 0xFFu];
            const uint2 m3 = smem_cb[c3 & 0xFFu];
            q1.x = e8p_s8x4_to_e4m3x4(e8p_apply_sign4_fp8(m2.x, (c2 >> 8) & 0xFu), m);
            q1.y = e8p_s8x4_to_e4m3x4(e8p_apply_sign4_fp8(m2.y, (c2 >> 12) & 0xFu), m);
            q1.z = e8p_s8x4_to_e4m3x4(e8p_apply_sign4_fp8(m3.x, (c3 >> 8) & 0xFu), m);
            q1.w = e8p_s8x4_to_e4m3x4(e8p_apply_sign4_fp8(m3.y, (c3 >> 12) & 0xFu), m);
        }
        *reinterpret_cast<uint4*>(b_smem_stage + swizzle_64b_offset(local_row, col_base + 0))  = q0;
        *reinterpret_cast<uint4*>(b_smem_stage + swizzle_64b_offset(local_row, col_base + 16)) = q1;
        b_sf_u8_stage[local_row * 2 + grp] = e;
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(b_smem_stage + swizzle_64b_offset(local_row, col_base + 0))  = z;
        *reinterpret_cast<uint4*>(b_smem_stage + swizzle_64b_offset(local_row, col_base + 16)) = z;
        b_sf_u8_stage[local_row * 2 + grp] = 0x7Fu;
    }
}

__device__ __forceinline__ void decode_e8p_row64_to_smem_fp8(
    const uint4& wl,
    std::uint8_t sc_u8,
    bool valid,
    const uint2* __restrict__ smem_cb,
    unsigned char* __restrict__ b_smem_stage,
    std::uint16_t* __restrict__ b_sf_stage,
    int local_row) {
    std::uint8_t* sf_u8 = reinterpret_cast<std::uint8_t*>(b_sf_stage);
    decode_e8p_grp32_to_smem_fp8(make_uint2(wl.x, wl.y), sc_u8, valid, smem_cb, b_smem_stage, sf_u8, local_row, 0);
    decode_e8p_grp32_to_smem_fp8(make_uint2(wl.z, wl.w), sc_u8, valid, smem_cb, b_smem_stage, sf_u8, local_row, 1);
}

// Decode ONE 32-weight group (half of a row64) — used by 256-thread (8-warp) v3 kernels!
// Cuts decode ALU per thread in HALF!
template <bool kIsHq3>
__device__ __forceinline__ void decode_b_grp32_to_smem_fp8(
    const uint2& wl2,
    std::uint32_t wh32,
    std::uint16_t sc16,
    bool valid,
    unsigned char* __restrict__ b_smem_stage,
    std::uint8_t* __restrict__ b_sf_u8_stage,
    int local_row,
    int grp) {
    const int col_base = grp << 5;  // 0 or 32
    if (valid) {
        std::uint8_t e;
        float m;
        split_fp16_scale_ue8m0(sc16, e, m);
        std::uint32_t lut_lo, lut_hi;
        build_hq_fp8_lut<kIsHq3>(m, lut_lo, lut_hi);

        *reinterpret_cast<uint4*>(b_smem_stage + swizzle_64b_offset(local_row, col_base + 0)) =
            decode_hq_16_to_fp8_u4_fast<kIsHq3>(wl2.x, wh32 & 0xFFFFu, lut_lo, lut_hi);
        *reinterpret_cast<uint4*>(b_smem_stage + swizzle_64b_offset(local_row, col_base + 16)) =
            decode_hq_16_to_fp8_u4_fast<kIsHq3>(wl2.y, wh32 >> 16, lut_lo, lut_hi);
        b_sf_u8_stage[local_row * 2 + grp] = e;
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(b_smem_stage + swizzle_64b_offset(local_row, col_base + 0))  = z;
        *reinterpret_cast<uint4*>(b_smem_stage + swizzle_64b_offset(local_row, col_base + 16)) = z;
        b_sf_u8_stage[local_row * 2 + grp] = 0x7Fu;
    }
}

// Decode full row64 (2 groups of 32) — used by 128-thread BM=16 kernel
template <bool kIsHq3>
__device__ __forceinline__ void decode_b_row64_to_smem_fp8(
    const uint4& wl,
    const uint2& wh,
    std::uint32_t sc_u32,
    bool valid,
    unsigned char* __restrict__ b_smem_stage,
    std::uint16_t* __restrict__ b_sf_stage,
    int local_row) {
    auto* sf_u8 = reinterpret_cast<std::uint8_t*>(b_sf_stage);
    decode_b_grp32_to_smem_fp8<kIsHq3>(make_uint2(wl.x, wl.y), wh.x, static_cast<std::uint16_t>(sc_u32 & 0xFFFFu),
                                       valid, b_smem_stage, sf_u8, local_row, 0);
    decode_b_grp32_to_smem_fp8<kIsHq3>(make_uint2(wl.z, wl.w), wh.y, static_cast<std::uint16_t>(sc_u32 >> 16),
                                       valid, b_smem_stage, sf_u8, local_row, 1);
}

__device__ __forceinline__ std::uint32_t get_u4_lane(const uint4& v, int idx) {
    if (idx == 0) return v.x;
    if (idx == 1) return v.y;
    if (idx == 2) return v.z;
    return v.w;
}

__device__ __forceinline__ void quantize_warp64_to_mxfp8(
    float v0,
    float v1,
    int lane,
    std::uint16_t& fp8x2_out,
    std::uint8_t& sf_out) {
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    std::uint8_t ue8m0 = 0x7Fu;
    float inv_s = 0.0f;
    if (amax > 1.0e-30f) {
        const float need = amax * (1.0f / 448.0f);
        const std::uint32_t bits = __float_as_uint(need);
        std::uint32_t exp_u = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
        if (exp_u < 1u) exp_u = 1u;
        if (exp_u > 254u) exp_u = 254u;
        ue8m0 = static_cast<std::uint8_t>(exp_u);
        inv_s = __uint_as_float((254u - exp_u) << 23);
    }
    fp8x2_out = cvt_f32x2_to_e4m3x2(v0 * inv_s, v1 * inv_s);
    sf_out    = ue8m0;
}

// =============================================================================
// Kernel 1: Single-Pass WHT-(0/32/64) + Dynamic Per-32 MXFP8 Quantizer
// =============================================================================
__global__ __launch_bounds__(128, 4) void wht_quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    std::uint8_t* __restrict__ x_fp8_out,
    std::uint8_t* __restrict__ x_sf_out,
    int rows,
    int K,
    int wht_block) {
    const int warp_g = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane   = threadIdx.x & 31;
    const int blk_per_row = K >> 6;
    if (warp_g >= rows * blk_per_row) return;

    const int r   = warp_g / blk_per_row;
    const int blk = warp_g - r * blk_per_row;

    const std::size_t in_off = (static_cast<std::size_t>(r) * static_cast<std::size_t>(K) >> 1) +
                               static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane);
    const std::uint32_t raw = reinterpret_cast<const std::uint32_t*>(x_in)[in_off];
    const float2 f = __bfloat1622float2(u32_as_bf162(raw));
    float v0 = f.x, v1 = f.y;
    wht_warp_pair_f32(v0, v1, lane, wht_block);

    std::uint16_t q2;
    std::uint8_t sf;
    quantize_warp64_to_mxfp8(v0, v1, lane, q2, sf);

    reinterpret_cast<std::uint16_t*>(x_fp8_out)[in_off] = q2;
    const std::uint8_t sf_hi = static_cast<std::uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(sf), 16));
    if (lane == 0) {
        const std::size_t sf_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(blk_per_row) + static_cast<std::size_t>(blk);
        reinterpret_cast<std::uint16_t*>(x_sf_out)[sf_off] =
            static_cast<std::uint16_t>(sf) | (static_cast<std::uint16_t>(sf_hi) << 8);
    }
}

// =============================================================================
// Bucketing / Tile Construction Kernels (Warp-Parallel Prefix Scan -> 3.5 us!)
// =============================================================================
__global__ void fp8_moe_histogram_kernel(
    const int* __restrict__ topk_ids, int* __restrict__ expert_counts, int total_slots) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < total_slots) atomicAdd(&expert_counts[topk_ids[idx]], 1);
}

__global__ void fp8_moe_scan_build_tiles_kernel(
    const int* __restrict__ expert_counts,
    int* __restrict__ expert_offsets,
    int* __restrict__ expert_cursor,
    HqMoePrefillFp8Tile* __restrict__ tiles,
    int* __restrict__ num_m_tiles,
    int num_experts,
    int bm_tile) {
    const int lane = threadIdx.x;
    if (num_experts <= 256) {
        int cnts[8], tcnts[8];
        int local_sum = 0, local_tsum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane * 8 + i;
            const int c = (e < num_experts) ? expert_counts[e] : 0;
            cnts[i]  = c;
            tcnts[i] = (c > 0) ? ((c + bm_tile - 1) / bm_tile) : 0;
            local_sum  += c;
            local_tsum += tcnts[i];
        }
        int incl_sum = local_sum, incl_tsum = local_tsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int ps  = __shfl_up_sync(0xFFFFFFFFu, incl_sum, off);
            const int pts = __shfl_up_sync(0xFFFFFFFFu, incl_tsum, off);
            if (lane >= off) { incl_sum += ps; incl_tsum += pts; }
        }
        int base_off = incl_sum - local_sum;
        int base_t   = incl_tsum - local_tsum;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane * 8 + i;
            if (e < num_experts) {
                expert_offsets[e] = base_off;
                expert_cursor[e]  = base_off;
                const int c = cnts[i];
                for (int p = 0; p < c; p += bm_tile) {
                    tiles[base_t++] = HqMoePrefillFp8Tile{e, base_off + p, (p + bm_tile <= c) ? bm_tile : (c - p)};
                }
                base_off += c;
            }
        }
        if (lane == 31) {
            expert_offsets[num_experts] = incl_sum;
            num_m_tiles[0] = incl_tsum;
        }
    } else if (lane == 0) {
        int off = 0, nt = 0;
        for (int e = 0; e < num_experts; ++e) {
            const int cnt = expert_counts[e];
            expert_offsets[e] = off;
            expert_cursor[e]  = off;
            for (int p = 0; p < cnt; p += bm_tile) {
                tiles[nt++] = HqMoePrefillFp8Tile{e, off + p, (p + bm_tile <= cnt) ? bm_tile : (cnt - p)};
            }
            off += cnt;
        }
        expert_offsets[num_experts] = off;
        num_m_tiles[0] = nt;
    }
}

__global__ void fp8_moe_scatter_index_kernel(
    const int* __restrict__ topk_ids,
    int* __restrict__ expert_cursor,
    int* __restrict__ perm_to_slot,
    int* __restrict__ slot_to_perm,
    int total_slots) {
    const int slot = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (slot >= total_slots) return;
    const int pos = atomicAdd(&expert_cursor[topk_ids[slot]], 1);
    perm_to_slot[pos]  = slot;
    slot_to_perm[slot] = pos;
}

// =============================================================================
// Kernel 2 (v3): 256-Thread (8-Warp) Coalesced BK_OUTER=256 Fused Gate+Up+SiLU
//
// v3 Breakthrough over v2:
//   - BM=32 (2x4 warps) & BM=64 (4x2 warps) run with 256 threads (8 warps/CTA):
//       * Doubles SM occupancy: 16.5% (2 warps/sched) -> 33.3% (4 warps/sched)!
//       * Halves register pressure (~191 -> ~100 regs/thread, 0 spills!)
//       * Halves per-thread weight decode work (1 group of 32/thread vs 2!)
//       * Halves cp.async passes/thread (1 pass As, 2 passes Blo, 1 pass Bhi!)
//   - BM=16 keeps 128 threads (1x4 warps) for tiny batches (T=17).
// =============================================================================
template <bool kGateHq3, bool kUpHq3, int BM, bool kIsE8p = false>
__launch_bounds__((BM == 16 ? 128 : 256), 2)
__global__ void moe_prefill_fp8_gate_up_silu_kernel(
    const std::uint8_t* __restrict__ X_fp8,
    const std::uint8_t* __restrict__ X_sf,
    const int* __restrict__ perm_to_slot,
    const std::uint8_t* __restrict__ gate_lo,
    const std::uint8_t* __restrict__ gate_hi,
    const std::uint16_t* __restrict__ gate_sc,
    float gate_ts, std::uint64_t gate_lo_stride, std::uint64_t gate_hi_stride, std::uint64_t gate_sc_stride,
    const std::uint8_t* __restrict__ up_lo,
    const std::uint8_t* __restrict__ up_hi,
    const std::uint16_t* __restrict__ up_sc,
    float up_ts, std::uint64_t up_lo_stride, std::uint64_t up_hi_stride, std::uint64_t up_sc_stride,
    std::uint8_t* __restrict__ inter_fp8,
    std::uint8_t* __restrict__ inter_sf,
    const HqMoePrefillFp8Tile* __restrict__ tiles,
    const int* __restrict__ num_m_tiles,
    int N, int K, int top_k, int down_wht_block,
    const uint2* __restrict__ d_e8p_cb = nullptr) {
    static_assert(BM == 16 || BM == 32 || BM == 64);
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_m_tiles[0]) return;

    const HqMoePrefillFp8Tile td = tiles[tile_idx];
    const int m_base  = td.perm_start;
    const int m_valid = td.count;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STAGES = 2;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    if (m_valid <= 0 || n_base >= N) return;

    constexpr int NUM_WARPS   = (BM == 16) ? 4 : 8;
    constexpr int WARP_M      = 16;                      // MMA_M == 1 for ALL BM! (Ultra-low regs!)
    constexpr int WARP_N      = (BM == 64) ? 32 : 16;    // BM=64: 4x2 warps; BM=32: 2x4 warps; BM=16: 1x4 warps
    constexpr int MMA_N_PAIRS = WARP_N / 16;             // 2 for BM=64, 1 for BM=16/32

    constexpr unsigned kAStageBytes   = BM * BK;
    constexpr unsigned kBgStageBytes  = BN * BK;
    constexpr unsigned kBuStageBytes  = BN * BK;
    constexpr unsigned kBloStageBytes = 128u * 64u;
    constexpr unsigned kBhiGateBytes  = kGateHq3 ? (64u * 32u) : 0u;
    constexpr unsigned kBhiUpBytes    = kUpHq3   ? (64u * 32u) : 0u;
    constexpr unsigned kBhiStageBytes = kBhiGateBytes + kBhiUpBytes;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    unsigned char* As_raw   = smem_raw;
    unsigned char* Bg_raw   = As_raw   + STAGES * kAStageBytes;
    unsigned char* Bu_raw   = Bg_raw   + STAGES * kBgStageBytes;
    unsigned char* Blo_comp = Bu_raw   + STAGES * kBuStageBytes;
    unsigned char* Bhi_comp = Blo_comp + STAGES * kBloStageBytes;
    std::uint16_t* Asf_smem  = reinterpret_cast<std::uint16_t*>(Bhi_comp + STAGES * kBhiStageBytes);
    std::uint16_t* Bgsf_smem = Asf_smem  + STAGES * BM;
    std::uint16_t* Busf_smem = Bgsf_smem + STAGES * BN;
    int* tok_smem = reinterpret_cast<int*>(Busf_smem + STAGES * BN);
    uint2* smem_cb = reinterpret_cast<uint2*>(tok_smem + BM);

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int warp_m  = (BM == 16) ? 0 : ((BM == 32) ? (warp_id >> 2) : (warp_id >> 1));
    const int warp_n  = (BM == 16) ? warp_id : ((BM == 32) ? (warp_id & 3) : (warp_id & 1));

    if (tid < BM) {
        tok_smem[tid] = (tid < m_valid) ? (perm_to_slot[m_base + tid] / top_k) : -1;
    }
    if constexpr (kIsE8p) {
        const int nthr = (BM == 16) ? 128 : 256;
        for (int ci = tid; ci < 256; ci += nthr) {
            smem_cb[ci] = __ldg(&d_e8p_cb[ci]);
        }
    }
    __syncthreads();

    const std::uint64_t eid = static_cast<std::uint64_t>(td.expert_id);
    const std::uint8_t*  g_lo_base = gate_lo + eid * gate_lo_stride;
    const std::uint8_t*  g_hi_base = kGateHq3 ? (gate_hi + eid * gate_hi_stride) : nullptr;
    const std::uint8_t*  u_lo_base = up_lo + eid * up_lo_stride;
    const std::uint8_t*  u_hi_base = kUpHq3   ? (up_hi + eid * up_hi_stride) : nullptr;

    // Decode owner geometry:
    //   BM==16 (128T): dec_row = tid (0..127), decodes full row64 (2 grps)
    //   BM>=32 (256T): dec_row = tid >> 1 (0..127), dec_grp = tid & 1 (0..1), decodes 1 grp32!
    const int  dec_row      = (BM == 16) ? tid : (tid >> 1);
    const int  dec_grp      = (BM == 16) ? 0   : (tid & 1);
    const bool is_up_dec    = (dec_row >= 64);
    const int  b_local_row  = dec_row & 63;
    const int  b_global_row = n_base + b_local_row;
    const bool b_row_valid  = (b_global_row < N);

    const std::size_t k_lo_stride = static_cast<std::size_t>(K >> 2);
    const std::size_t k_hi_stride = static_cast<std::size_t>(K >> 3);
    const int num_outer = K >> 8;
    const int k_sf_u16_stride = K >> 6;

    const uint4* w_sc_u4_row = reinterpret_cast<const uint4*>(
        is_up_dec ? (reinterpret_cast<const std::uint8_t*>(up_sc)   + eid * up_sc_stride)
                  : (reinterpret_cast<const std::uint8_t*>(gate_sc) + eid * gate_sc_stride)) +
        static_cast<std::size_t>(b_global_row) * num_outer;
    const std::uint32_t* w_sc_u32_row = reinterpret_cast<const std::uint32_t*>(
        is_up_dec ? (reinterpret_cast<const std::uint8_t*>(up_sc)   + eid * up_sc_stride)
                  : (reinterpret_cast<const std::uint8_t*>(gate_sc) + eid * gate_sc_stride)) +
        static_cast<std::size_t>(b_global_row) * num_outer;

    const int blo_r0 = tid >> 2;
    const int blo_c  = (tid & 3) << 4;
    const int bhi_r0 = tid >> 1;
    const int bhi_c  = (tid & 1) << 4;

    const int load_row0     = tid >> 2;
    const int load_col_byte = (tid & 3) << 4;
    const int dst_g2s0      = swizzle_64b_offset(load_row0, load_col_byte);
    const std::size_t k_stride = static_cast<std::size_t>(K);
    const std::uint16_t* X_sf_u16 = reinterpret_cast<const std::uint16_t*>(X_sf);

    auto issue_a = [&](int stage, int kt) {
        const std::size_t k_off = static_cast<std::size_t>(kt) * BK + static_cast<std::size_t>(load_col_byte);
        unsigned char* a_dst = As_raw + static_cast<std::size_t>(stage) * kAStageBytes + dst_g2s0;
        if (load_row0 < BM) {
            const int tok = tok_smem[load_row0];
            const bool valid = (tok >= 0);
            const void* src = valid ? static_cast<const void*>(X_fp8 + static_cast<std::size_t>(tok) * k_stride + k_off)
                                    : static_cast<const void*>(X_fp8);
            cp_async_cg_16(a_dst, src, valid);
        }
        cp_async_commit();
        if (tid < BM) {
            const int tok = tok_smem[tid];
            Asf_smem[stage * BM + tid] = (tok >= 0)
                                             ? X_sf_u16[static_cast<std::size_t>(tok) * k_sf_u16_stride + kt]
                                             : 0x7F7Fu;
        }
    };

    auto issue_b_comp = [&](int c_stage, int ko) {
        unsigned char* lo_dst = Blo_comp + static_cast<std::size_t>(c_stage) * kBloStageBytes;
        const std::size_t lo_k_off = static_cast<std::size_t>(ko) * 64u + static_cast<std::size_t>(blo_c);
        if constexpr (BM == 16) {
            // 128 threads: 2 passes x (Gate + Up)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int lr = blo_r0 + p * 32;
                const int gr = n_base + lr;
                const bool v = (gr < N);
                cp_async_cg_16(lo_dst + static_cast<std::size_t>(lr) * 64u + blo_c,
                               v ? static_cast<const void*>(g_lo_base + static_cast<std::size_t>(gr) * k_lo_stride + lo_k_off)
                                 : static_cast<const void*>(g_lo_base), v);
                cp_async_cg_16(lo_dst + static_cast<std::size_t>(64 + lr) * 64u + blo_c,
                               v ? static_cast<const void*>(u_lo_base + static_cast<std::size_t>(gr) * k_lo_stride + lo_k_off)
                                 : static_cast<const void*>(u_lo_base), v);
            }
            if constexpr (kGateHq3 || kUpHq3) {
                unsigned char* hi_dst = Bhi_comp + static_cast<std::size_t>(c_stage) * kBhiStageBytes;
                const std::size_t hi_k_off = static_cast<std::size_t>(ko) * 32u + static_cast<std::size_t>(bhi_c);
                const int gr = n_base + bhi_r0;
                const bool v = (gr < N);
                if constexpr (kGateHq3) {
                    cp_async_cg_16(hi_dst + static_cast<std::size_t>(bhi_r0) * 32u + bhi_c,
                                   v ? static_cast<const void*>(g_hi_base + static_cast<std::size_t>(gr) * k_hi_stride + hi_k_off)
                                     : static_cast<const void*>(g_hi_base), v);
                }
                if constexpr (kUpHq3) {
                    cp_async_cg_16(hi_dst + kBhiGateBytes + static_cast<std::size_t>(bhi_r0) * 32u + bhi_c,
                                   v ? static_cast<const void*>(u_hi_base + static_cast<std::size_t>(gr) * k_hi_stride + hi_k_off)
                                     : static_cast<const void*>(u_hi_base), v);
                }
            }
        } else {
            // 256 threads: ONLY 2 cp.async for B_lo (blo_r0 = 0..63 -> Gate + Up) & 1 for B_hi!
            const int gr_lo = n_base + blo_r0;
            const bool v_lo = (gr_lo < N);
            cp_async_cg_16(lo_dst + static_cast<std::size_t>(blo_r0) * 64u + blo_c,
                           v_lo ? static_cast<const void*>(g_lo_base + static_cast<std::size_t>(gr_lo) * k_lo_stride + lo_k_off)
                                : static_cast<const void*>(g_lo_base), v_lo);
            cp_async_cg_16(lo_dst + static_cast<std::size_t>(64 + blo_r0) * 64u + blo_c,
                           v_lo ? static_cast<const void*>(u_lo_base + static_cast<std::size_t>(gr_lo) * k_lo_stride + lo_k_off)
                                : static_cast<const void*>(u_lo_base), v_lo);
            if constexpr (kGateHq3 || kUpHq3) {
                unsigned char* hi_dst = Bhi_comp + static_cast<std::size_t>(c_stage) * kBhiStageBytes;
                const std::size_t hi_k_off = static_cast<std::size_t>(ko) * 32u + static_cast<std::size_t>(bhi_c);
                if (bhi_r0 < 64) {
                    if constexpr (kGateHq3) {
                        const int gr = n_base + bhi_r0;
                        const bool v = (gr < N);
                        cp_async_cg_16(hi_dst + static_cast<std::size_t>(bhi_r0) * 32u + bhi_c,
                                       v ? static_cast<const void*>(g_hi_base + static_cast<std::size_t>(gr) * k_hi_stride + hi_k_off)
                                         : static_cast<const void*>(g_hi_base), v);
                    }
                } else {
                    if constexpr (kUpHq3) {
                        const int lr = bhi_r0 - 64;
                        const int gr = n_base + lr;
                        const bool v = (gr < N);
                        cp_async_cg_16(hi_dst + kBhiGateBytes + static_cast<std::size_t>(lr) * 32u + bhi_c,
                                       v ? static_cast<const void*>(u_hi_base + static_cast<std::size_t>(gr) * k_hi_stride + hi_k_off)
                                         : static_cast<const void*>(u_hi_base), v);
                    }
                }
            }
        }
        cp_async_commit();
    };

    auto decode_b_sub = [&](int c_stage, int fp8_stage, int sub, const uint4& sc4) {
        if constexpr (kIsE8p) {
            const std::uint8_t sc_u8 = static_cast<std::uint8_t>((sc4.x >> (sub * 8)) & 0xFFu);
            if constexpr (BM == 16) {
                const unsigned char* lo_src = Blo_comp + static_cast<std::size_t>(c_stage) * kBloStageBytes +
                                              static_cast<std::size_t>(tid) * 64u + static_cast<std::size_t>(sub) * 16u;
                const uint4 wl = *reinterpret_cast<const uint4*>(lo_src);
                if (!is_up_dec) {
                    decode_e8p_row64_to_smem_fp8(wl, sc_u8, b_row_valid, smem_cb,
                                                 Bg_raw + static_cast<std::size_t>(fp8_stage) * kBgStageBytes,
                                                 Bgsf_smem + fp8_stage * BN, b_local_row);
                } else {
                    decode_e8p_row64_to_smem_fp8(wl, sc_u8, b_row_valid, smem_cb,
                                                 Bu_raw + static_cast<std::size_t>(fp8_stage) * kBuStageBytes,
                                                 Busf_smem + fp8_stage * BN, b_local_row);
                }
            } else {
                const unsigned char* lo_src = Blo_comp + static_cast<std::size_t>(c_stage) * kBloStageBytes +
                                              static_cast<std::size_t>(dec_row) * 64u + static_cast<std::size_t>(sub) * 16u +
                                              static_cast<std::size_t>(dec_grp) * 8u;
                const uint2 wl2 = *reinterpret_cast<const uint2*>(lo_src);
                if (!is_up_dec) {
                    decode_e8p_grp32_to_smem_fp8(wl2, sc_u8, b_row_valid, smem_cb,
                                                 Bg_raw + static_cast<std::size_t>(fp8_stage) * kBgStageBytes,
                                                 reinterpret_cast<std::uint8_t*>(Bgsf_smem + fp8_stage * BN), b_local_row, dec_grp);
                } else {
                    decode_e8p_grp32_to_smem_fp8(wl2, sc_u8, b_row_valid, smem_cb,
                                                 Bu_raw + static_cast<std::size_t>(fp8_stage) * kBuStageBytes,
                                                 reinterpret_cast<std::uint8_t*>(Busf_smem + fp8_stage * BN), b_local_row, dec_grp);
                }
            }
            return;
        }
        const std::uint32_t sc32 = get_u4_lane(sc4, sub);
        if constexpr (BM == 16) {
            const unsigned char* lo_src = Blo_comp + static_cast<std::size_t>(c_stage) * kBloStageBytes +
                                          static_cast<std::size_t>(tid) * 64u + static_cast<std::size_t>(sub) * 16u;
            const uint4 wl = *reinterpret_cast<const uint4*>(lo_src);
            if (!is_up_dec) {
                uint2 wh{};
                if constexpr (kGateHq3) {
                    wh = *reinterpret_cast<const uint2*>(Bhi_comp + static_cast<std::size_t>(c_stage) * kBhiStageBytes +
                                                         static_cast<std::size_t>(b_local_row) * 32u + static_cast<std::size_t>(sub) * 8u);
                }
                decode_b_row64_to_smem_fp8<kGateHq3>(wl, wh, sc32, b_row_valid,
                                                     Bg_raw + static_cast<std::size_t>(fp8_stage) * kBgStageBytes,
                                                     Bgsf_smem + fp8_stage * BN, b_local_row);
            } else {
                uint2 wh{};
                if constexpr (kUpHq3) {
                    wh = *reinterpret_cast<const uint2*>(Bhi_comp + static_cast<std::size_t>(c_stage) * kBhiStageBytes + kBhiGateBytes +
                                                         static_cast<std::size_t>(b_local_row) * 32u + static_cast<std::size_t>(sub) * 8u);
                }
                decode_b_row64_to_smem_fp8<kUpHq3>(wl, wh, sc32, b_row_valid,
                                                   Bu_raw + static_cast<std::size_t>(fp8_stage) * kBuStageBytes,
                                                   Busf_smem + fp8_stage * BN, b_local_row);
            }
        } else {
            // 256 threads: EACH thread decodes ONLY 1 group of 32 weights!
            const unsigned char* lo_src = Blo_comp + static_cast<std::size_t>(c_stage) * kBloStageBytes +
                                          static_cast<std::size_t>(dec_row) * 64u + static_cast<std::size_t>(sub) * 16u +
                                          static_cast<std::size_t>(dec_grp) * 8u;
            const uint2 wl2 = *reinterpret_cast<const uint2*>(lo_src);
            const std::uint16_t sc16 = (dec_grp == 0) ? static_cast<std::uint16_t>(sc32 & 0xFFFFu)
                                                      : static_cast<std::uint16_t>(sc32 >> 16);
            if (!is_up_dec) {
                std::uint32_t wh32 = 0u;
                if constexpr (kGateHq3) {
                    wh32 = *reinterpret_cast<const std::uint32_t*>(
                        Bhi_comp + static_cast<std::size_t>(c_stage) * kBhiStageBytes +
                        static_cast<std::size_t>(b_local_row) * 32u + static_cast<std::size_t>(sub) * 8u +
                        static_cast<std::size_t>(dec_grp) * 4u);
                }
                decode_b_grp32_to_smem_fp8<kGateHq3>(
                    wl2, wh32, sc16, b_row_valid,
                    Bg_raw + static_cast<std::size_t>(fp8_stage) * kBgStageBytes,
                    reinterpret_cast<std::uint8_t*>(Bgsf_smem + fp8_stage * BN), b_local_row, dec_grp);
            } else {
                std::uint32_t wh32 = 0u;
                if constexpr (kUpHq3) {
                    wh32 = *reinterpret_cast<const std::uint32_t*>(
                        Bhi_comp + static_cast<std::size_t>(c_stage) * kBhiStageBytes + kBhiGateBytes +
                        static_cast<std::size_t>(b_local_row) * 32u + static_cast<std::size_t>(sub) * 8u +
                        static_cast<std::size_t>(dec_grp) * 4u);
                }
                decode_b_grp32_to_smem_fp8<kUpHq3>(
                    wl2, wh32, sc16, b_row_valid,
                    Bu_raw + static_cast<std::size_t>(fp8_stage) * kBuStageBytes,
                    reinterpret_cast<std::uint8_t*>(Busf_smem + fp8_stage * BN), b_local_row, dec_grp);
            }
        }
    };

    const int mat       = lane >> 3;
    const int a_row_off = (lane & 7) + ((mat & 1) << 3);
    const int a_col_off = (mat >> 1) << 4;
    const int b_row_off = (lane & 7) + ((mat >> 1) << 3);
    const int b_col_off = (mat & 1) << 4;
    const int sfa_row_off = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row_off = lane >> 2;

    const unsigned a_ld_off0 = static_cast<unsigned>(swizzle_64b_offset(warp_m * WARP_M + a_row_off, a_col_off));
    const unsigned b_ld_off0 = static_cast<unsigned>(swizzle_64b_offset(warp_n * WARP_N + b_row_off, b_col_off));
    const unsigned a_stage_base  = smem_u32_addr(As_raw);
    const unsigned bg_stage_base = smem_u32_addr(Bg_raw);
    const unsigned bu_stage_base = smem_u32_addr(Bu_raw);

    // MMA_M == 1 -> ONLY 16 or 32 accumulator regs per thread!!
    float acc_g[MMA_N_PAIRS * 2][4];
    float acc_u[MMA_N_PAIRS * 2][4];
#pragma unroll
    for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni) {
        acc_g[ni][0] = acc_g[ni][1] = acc_g[ni][2] = acc_g[ni][3] = 0.0f;
        acc_u[ni][0] = acc_u[ni][1] = acc_u[ni][2] = acc_u[ni][3] = 0.0f;
    }

    auto run_mma_stage = [&](int cur_s) {
        const unsigned a_cur0  = a_stage_base  + static_cast<unsigned>(cur_s) * kAStageBytes  + a_ld_off0;
        const unsigned a_cur1  = a_stage_base  + static_cast<unsigned>(cur_s) * kAStageBytes  + (a_ld_off0 ^ 32u);
        const unsigned bg_cur0 = bg_stage_base + static_cast<unsigned>(cur_s) * kBgStageBytes + b_ld_off0;
        const unsigned bg_cur1 = bg_stage_base + static_cast<unsigned>(cur_s) * kBgStageBytes + (b_ld_off0 ^ 32u);
        const unsigned bu_cur0 = bu_stage_base + static_cast<unsigned>(cur_s) * kBuStageBytes + b_ld_off0;
        const unsigned bu_cur1 = bu_stage_base + static_cast<unsigned>(cur_s) * kBuStageBytes + (b_ld_off0 ^ 32u);

        const std::uint16_t* a_sf_cur  = Asf_smem  + cur_s * BM;
        const std::uint16_t* bg_sf_cur = Bgsf_smem + cur_s * BN;
        const std::uint16_t* bu_sf_cur = Busf_smem + cur_s * BN;

        const unsigned a_sf = static_cast<unsigned>(a_sf_cur[warp_m * WARP_M + sfa_row_off]);
        unsigned a_reg[4];
        unsigned b_buf[2][4];

        ldmatrix_x4(a_reg[0], a_reg[1], a_reg[2], a_reg[3], a_cur0);
        ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], bg_cur0);

#pragma unroll
        for (int np = 0; np < MMA_N_PAIRS; ++np) {
            ldmatrix_x4(b_buf[1][0], b_buf[1][1], b_buf[1][2], b_buf[1][3], bu_cur0 + static_cast<unsigned>(np) * 1024u);
            const unsigned sf0 = static_cast<unsigned>(bg_sf_cur[warp_n * WARP_N + np * 16 + 0 + sfb_row_off]);
            const unsigned sf1 = static_cast<unsigned>(bg_sf_cur[warp_n * WARP_N + np * 16 + 8 + sfb_row_off]);
            mma_sync_m16n8k32_mxf8<0, 0>(acc_g[np * 2 + 0][0], acc_g[np * 2 + 0][1], acc_g[np * 2 + 0][2], acc_g[np * 2 + 0][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[0][0], b_buf[0][1], a_sf, sf0);
            mma_sync_m16n8k32_mxf8<0, 0>(acc_g[np * 2 + 1][0], acc_g[np * 2 + 1][1], acc_g[np * 2 + 1][2], acc_g[np * 2 + 1][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[0][2], b_buf[0][3], a_sf, sf1);

            if (np + 1 < MMA_N_PAIRS) {
                ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], bg_cur0 + static_cast<unsigned>(np + 1) * 1024u);
            } else {
                ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], bg_cur1);
            }
            const unsigned uf0 = static_cast<unsigned>(bu_sf_cur[warp_n * WARP_N + np * 16 + 0 + sfb_row_off]);
            const unsigned uf1 = static_cast<unsigned>(bu_sf_cur[warp_n * WARP_N + np * 16 + 8 + sfb_row_off]);
            mma_sync_m16n8k32_mxf8<0, 0>(acc_u[np * 2 + 0][0], acc_u[np * 2 + 0][1], acc_u[np * 2 + 0][2], acc_u[np * 2 + 0][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[1][0], b_buf[1][1], a_sf, uf0);
            mma_sync_m16n8k32_mxf8<0, 0>(acc_u[np * 2 + 1][0], acc_u[np * 2 + 1][1], acc_u[np * 2 + 1][2], acc_u[np * 2 + 1][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[1][2], b_buf[1][3], a_sf, uf1);
            if (np == MMA_N_PAIRS - 1) {
                ldmatrix_x4(a_reg[0], a_reg[1], a_reg[2], a_reg[3], a_cur1);
            }
        }

#pragma unroll
        for (int np = 0; np < MMA_N_PAIRS; ++np) {
            ldmatrix_x4(b_buf[1][0], b_buf[1][1], b_buf[1][2], b_buf[1][3], bu_cur1 + static_cast<unsigned>(np) * 1024u);
            const unsigned sf0 = static_cast<unsigned>(bg_sf_cur[warp_n * WARP_N + np * 16 + 0 + sfb_row_off]);
            const unsigned sf1 = static_cast<unsigned>(bg_sf_cur[warp_n * WARP_N + np * 16 + 8 + sfb_row_off]);
            mma_sync_m16n8k32_mxf8<1, 1>(acc_g[np * 2 + 0][0], acc_g[np * 2 + 0][1], acc_g[np * 2 + 0][2], acc_g[np * 2 + 0][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[0][0], b_buf[0][1], a_sf, sf0);
            mma_sync_m16n8k32_mxf8<1, 1>(acc_g[np * 2 + 1][0], acc_g[np * 2 + 1][1], acc_g[np * 2 + 1][2], acc_g[np * 2 + 1][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[0][2], b_buf[0][3], a_sf, sf1);

            if (np + 1 < MMA_N_PAIRS) {
                ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], bg_cur1 + static_cast<unsigned>(np + 1) * 1024u);
            }
            const unsigned uf0 = static_cast<unsigned>(bu_sf_cur[warp_n * WARP_N + np * 16 + 0 + sfb_row_off]);
            const unsigned uf1 = static_cast<unsigned>(bu_sf_cur[warp_n * WARP_N + np * 16 + 8 + sfb_row_off]);
            mma_sync_m16n8k32_mxf8<1, 1>(acc_u[np * 2 + 0][0], acc_u[np * 2 + 0][1], acc_u[np * 2 + 0][2], acc_u[np * 2 + 0][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[1][0], b_buf[1][1], a_sf, uf0);
            mma_sync_m16n8k32_mxf8<1, 1>(acc_u[np * 2 + 1][0], acc_u[np * 2 + 1][1], acc_u[np * 2 + 1][2], acc_u[np * 2 + 1][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[1][2], b_buf[1][3], a_sf, uf1);
        }
    };

    uint4 cur_sc = make_uint4(0u, 0u, 0u, 0u);
    if (b_row_valid) {
        if constexpr (kIsE8p) cur_sc.x = __ldg(&w_sc_u32_row[0]);
        else                  cur_sc   = __ldg(&w_sc_u4_row[0]);
    }
    issue_b_comp(0, 0);
    issue_a(0, 0);
    cp_async_wait_group<0>();
    __syncthreads();
    decode_b_sub(0, 0, 0, cur_sc);
    __syncthreads();

    int cur_c = 0;
    for (int ko = 0; ko < num_outer; ++ko) {
        const int nxt_c = cur_c ^ 1;
        const bool has_nxt_outer = (ko + 1 < num_outer);
        const int kt_base = ko * 4;
        uint4 nxt_sc{};

        issue_a(1, kt_base + 1);
        if (has_nxt_outer) {
            issue_b_comp(nxt_c, ko + 1);
            if (b_row_valid) {
                if constexpr (kIsE8p) nxt_sc.x = __ldg(&w_sc_u32_row[ko + 1]);
                else                  nxt_sc   = __ldg(&w_sc_u4_row[ko + 1]);
            }
        }
        run_mma_stage(0);
        decode_b_sub(cur_c, 1, 1, cur_sc);
        if (has_nxt_outer) cp_async_wait_group<1>();
        else               cp_async_wait_group<0>();
        __syncthreads();

        issue_a(0, kt_base + 2);
        run_mma_stage(1);
        decode_b_sub(cur_c, 0, 2, cur_sc);
        cp_async_wait_group<0>();
        __syncthreads();

        issue_a(1, kt_base + 3);
        run_mma_stage(0);
        decode_b_sub(cur_c, 1, 3, cur_sc);
        cp_async_wait_group<0>();
        __syncthreads();

        if (has_nxt_outer) issue_a(0, kt_base + 4);
        run_mma_stage(1);
        if (has_nxt_outer) {
            decode_b_sub(nxt_c, 0, 0, nxt_sc);
            cp_async_wait_group<0>();
            __syncthreads();
            cur_c = nxt_c;
            cur_sc = nxt_sc;
        }
    }

    __syncthreads();
    constexpr int EPI_STRIDE = 68;
    float* epi_smem = reinterpret_cast<float*>(smem_raw);

    const int group_id   = lane >> 2;
    const int t_in_group = lane & 3;
    const int r0 = warp_m * WARP_M + group_id;
    const int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni) {
        const int c = warp_n * WARP_N + ni * 8 + t_in_group * 2;
        if (r0 < m_valid) {
            epi_smem[r0 * EPI_STRIDE + c + 0] = silu_f32(acc_g[ni][0] * gate_ts) * (acc_u[ni][0] * up_ts);
            epi_smem[r0 * EPI_STRIDE + c + 1] = silu_f32(acc_g[ni][1] * gate_ts) * (acc_u[ni][1] * up_ts);
        }
        if (r1 < m_valid) {
            epi_smem[r1 * EPI_STRIDE + c + 0] = silu_f32(acc_g[ni][2] * gate_ts) * (acc_u[ni][2] * up_ts);
            epi_smem[r1 * EPI_STRIDE + c + 1] = silu_f32(acc_g[ni][3] * gate_ts) * (acc_u[ni][3] * up_ts);
        }
    }
    __syncthreads();

    const int n_blk64 = n_base >> 6;
    const int i_blk64 = N >> 6;
    for (int r = warp_id; r < m_valid; r += NUM_WARPS) {
        float v0 = epi_smem[r * EPI_STRIDE + lane * 2 + 0];
        float v1 = epi_smem[r * EPI_STRIDE + lane * 2 + 1];
        wht_warp_pair_f32(v0, v1, lane, down_wht_block);

        std::uint16_t q2;
        std::uint8_t sf;
        quantize_warp64_to_mxfp8(v0, v1, lane, q2, sf);

        const std::size_t perm_row = static_cast<std::size_t>(m_base + r);
        const std::size_t dst_u16 = (perm_row * static_cast<std::size_t>(N) >> 1) +
                                    static_cast<std::size_t>(n_base >> 1) + static_cast<std::size_t>(lane);
        reinterpret_cast<std::uint16_t*>(inter_fp8)[dst_u16] = q2;

        const std::uint8_t sf_hi = static_cast<std::uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(sf), 16));
        if (lane == 0) {
            const std::size_t sf_u16_off = perm_row * static_cast<std::size_t>(i_blk64) + static_cast<std::size_t>(n_blk64);
            reinterpret_cast<std::uint16_t*>(inter_sf)[sf_u16_off] =
                static_cast<std::uint16_t>(sf) | (static_cast<std::uint16_t>(sf_hi) << 8);
        }
    }
}

// =============================================================================
// Kernel 3 (v3): 256-Thread (8-Warp) Coalesced BK_OUTER=256 N-Stripped Down
//   Paired with 8 MiB L2-resident down_strip_bf16 (strip_n=256 at T=2048)!
// =============================================================================
template <bool kDownHq3, int BM, bool kIsE8p = false>
__launch_bounds__((BM == 16 ? 128 : 256), 2)
__global__ void moe_prefill_fp8_down_strip_kernel(
    const std::uint8_t* __restrict__ inter_fp8,
    const std::uint8_t* __restrict__ inter_sf,
    const std::uint8_t* __restrict__ down_lo,
    const std::uint8_t* __restrict__ down_hi,
    const std::uint16_t* __restrict__ down_sc,
    float down_ts, std::uint64_t down_lo_stride, std::uint64_t down_hi_stride, std::uint64_t down_sc_stride,
    __nv_bfloat16* __restrict__ down_strip_bf16,
    const HqMoePrefillFp8Tile* __restrict__ tiles,
    const int* __restrict__ num_m_tiles,
    int N_total, int n_strip_start, int n_strip_len, int K,
    const uint2* __restrict__ d_e8p_cb = nullptr) {
    static_assert(BM == 16 || BM == 32 || BM == 64);
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_m_tiles[0]) return;

    const HqMoePrefillFp8Tile td = tiles[tile_idx];
    const int m_base  = td.perm_start;
    const int m_valid = td.count;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STAGES = 2;
    const int n_local = static_cast<int>(blockIdx.x) * BN;
    const int n_base  = n_strip_start + n_local;
    if (m_valid <= 0 || n_local >= n_strip_len || n_base >= N_total) return;

    constexpr int WARP_M      = 16;                    // MMA_M == 1!
    constexpr int WARP_N      = (BM == 64) ? 64 : 32;  // BM=64: 4x2; BM=32: 2x4; BM=16: 1x4
    constexpr int MMA_N_PAIRS = WARP_N / 16;           // 4 for BM=64, 2 for BM=16/32

    constexpr unsigned kAStageBytes   = BM * BK;
    constexpr unsigned kBStageBytes   = BN * BK;
    constexpr unsigned kBloStageBytes = BN * 64u;
    constexpr unsigned kBhiStageBytes = kDownHq3 ? (BN * 32u) : 0u;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    unsigned char* As_raw   = smem_raw;
    unsigned char* Bs_raw   = As_raw   + STAGES * kAStageBytes;
    unsigned char* Blo_comp = Bs_raw   + STAGES * kBStageBytes;
    unsigned char* Bhi_comp = Blo_comp + STAGES * kBloStageBytes;
    std::uint16_t* Asf_smem = reinterpret_cast<std::uint16_t*>(Bhi_comp + STAGES * kBhiStageBytes);
    std::uint16_t* Bsf_smem = Asf_smem + STAGES * BM;
    uint2* smem_cb          = reinterpret_cast<uint2*>(Bsf_smem + STAGES * BN);

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int warp_m  = (BM == 16) ? 0 : ((BM == 32) ? (warp_id >> 2) : (warp_id >> 1));
    const int warp_n  = (BM == 16) ? warp_id : ((BM == 32) ? (warp_id & 3) : (warp_id & 1));
    if constexpr (kIsE8p) {
        const int nthr = (BM == 16) ? 128 : 256;
        for (int ci = tid; ci < 256; ci += nthr) {
            smem_cb[ci] = __ldg(&d_e8p_cb[ci]);
        }
        __syncthreads();
    }

    const std::uint64_t eid = static_cast<std::uint64_t>(td.expert_id);
    const std::uint8_t* d_lo_base = down_lo + eid * down_lo_stride;
    const std::uint8_t* d_hi_base = kDownHq3 ? (down_hi + eid * down_hi_stride) : nullptr;
    const int num_outer = K >> 8;
    const int k_blk64   = K >> 6;
    const std::size_t k_lo_stride = static_cast<std::size_t>(K >> 2);
    const std::size_t k_hi_stride = static_cast<std::size_t>(K >> 3);

    const int  dec_row      = (BM == 16) ? tid : (tid >> 1);
    const int  dec_grp      = (BM == 16) ? 0   : (tid & 1);
    const int  b_global_row = n_base + dec_row;
    const bool b_row_valid  = (n_local + dec_row < n_strip_len) && (b_global_row < N_total);
    const uint4* w_sc_u4_row = reinterpret_cast<const uint4*>(
        reinterpret_cast<const std::uint8_t*>(down_sc) + eid * down_sc_stride) +
        static_cast<std::size_t>(b_global_row) * num_outer;
    const std::uint32_t* w_sc_u32_row = reinterpret_cast<const std::uint32_t*>(
        reinterpret_cast<const std::uint8_t*>(down_sc) + eid * down_sc_stride) +
        static_cast<std::size_t>(b_global_row) * num_outer;

    const int blo_r0 = tid >> 2;
    const int blo_c  = (tid & 3) << 4;
    const int bhi_r0 = tid >> 1;
    const int bhi_c  = (tid & 1) << 4;

    const int load_row0     = tid >> 2;
    const int load_col_byte = (tid & 3) << 4;
    const int dst_g2s0      = swizzle_64b_offset(load_row0, load_col_byte);
    const std::size_t k_stride = static_cast<std::size_t>(K);
    const std::uint16_t* A_sf_u16 = reinterpret_cast<const std::uint16_t*>(inter_sf);

    auto issue_a = [&](int stage, int kt) {
        const std::size_t k_off = static_cast<std::size_t>(kt) * BK + static_cast<std::size_t>(load_col_byte);
        unsigned char* a_dst = As_raw + static_cast<std::size_t>(stage) * kAStageBytes + dst_g2s0;
        if (load_row0 < BM) {
            const bool valid = (load_row0 < m_valid);
            const void* src = valid
                                  ? static_cast<const void*>(inter_fp8 + static_cast<std::size_t>(m_base + load_row0) * k_stride + k_off)
                                  : static_cast<const void*>(inter_fp8);
            cp_async_cg_16(a_dst, src, valid);
        }
        cp_async_commit();
        if (tid < BM) {
            Asf_smem[stage * BM + tid] = (tid < m_valid)
                                             ? A_sf_u16[static_cast<std::size_t>(m_base + tid) * k_blk64 + kt]
                                             : 0x7F7Fu;
        }
    };

    auto issue_b_comp = [&](int c_stage, int ko) {
        unsigned char* lo_dst = Blo_comp + static_cast<std::size_t>(c_stage) * kBloStageBytes;
        const std::size_t lo_k_off = static_cast<std::size_t>(ko) * 64u + static_cast<std::size_t>(blo_c);
        if constexpr (BM == 16) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int lr = blo_r0 + p * 32;
                const int gr = n_base + lr;
                const bool v = (n_local + lr < n_strip_len) && (gr < N_total);
                cp_async_cg_16(lo_dst + static_cast<std::size_t>(lr) * 64u + blo_c,
                               v ? static_cast<const void*>(d_lo_base + static_cast<std::size_t>(gr) * k_lo_stride + lo_k_off)
                                 : static_cast<const void*>(d_lo_base), v);
            }
            if constexpr (kDownHq3) {
                unsigned char* hi_dst = Bhi_comp + static_cast<std::size_t>(c_stage) * kBhiStageBytes;
                const std::size_t hi_k_off = static_cast<std::size_t>(ko) * 32u + static_cast<std::size_t>(bhi_c);
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int lr = bhi_r0 + p * 64;
                    const int gr = n_base + lr;
                    const bool v = (n_local + lr < n_strip_len) && (gr < N_total);
                    cp_async_cg_16(hi_dst + static_cast<std::size_t>(lr) * 32u + bhi_c,
                                   v ? static_cast<const void*>(d_hi_base + static_cast<std::size_t>(gr) * k_hi_stride + hi_k_off)
                                     : static_cast<const void*>(d_hi_base), v);
                }
            }
        } else {
            // 256 threads: 2 passes for B_lo, 1 pass for B_hi!
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int lr = blo_r0 + p * 64;
                const int gr = n_base + lr;
                const bool v = (n_local + lr < n_strip_len) && (gr < N_total);
                cp_async_cg_16(lo_dst + static_cast<std::size_t>(lr) * 64u + blo_c,
                               v ? static_cast<const void*>(d_lo_base + static_cast<std::size_t>(gr) * k_lo_stride + lo_k_off)
                                 : static_cast<const void*>(d_lo_base), v);
            }
            if constexpr (kDownHq3) {
                unsigned char* hi_dst = Bhi_comp + static_cast<std::size_t>(c_stage) * kBhiStageBytes;
                const std::size_t hi_k_off = static_cast<std::size_t>(ko) * 32u + static_cast<std::size_t>(bhi_c);
                const int gr = n_base + bhi_r0;
                const bool v = (n_local + bhi_r0 < n_strip_len) && (gr < N_total);
                cp_async_cg_16(hi_dst + static_cast<std::size_t>(bhi_r0) * 32u + bhi_c,
                               v ? static_cast<const void*>(d_hi_base + static_cast<std::size_t>(gr) * k_hi_stride + hi_k_off)
                                 : static_cast<const void*>(d_hi_base), v);
            }
        }
        cp_async_commit();
    };

    auto decode_b_sub = [&](int c_stage, int fp8_stage, int sub, const uint4& sc4) {
        if constexpr (kIsE8p) {
            const std::uint8_t sc_u8 = static_cast<std::uint8_t>((sc4.x >> (sub * 8)) & 0xFFu);
            if constexpr (BM == 16) {
                const uint4 wl = *reinterpret_cast<const uint4*>(
                    Blo_comp + static_cast<std::size_t>(c_stage) * kBloStageBytes + static_cast<std::size_t>(tid) * 64u + static_cast<std::size_t>(sub) * 16u);
                decode_e8p_row64_to_smem_fp8(
                    wl, sc_u8, b_row_valid, smem_cb,
                    Bs_raw + static_cast<std::size_t>(fp8_stage) * kBStageBytes,
                    Bsf_smem + fp8_stage * BN, tid);
            } else {
                const uint2 wl2 = *reinterpret_cast<const uint2*>(
                    Blo_comp + static_cast<std::size_t>(c_stage) * kBloStageBytes +
                    static_cast<std::size_t>(dec_row) * 64u + static_cast<std::size_t>(sub) * 16u +
                    static_cast<std::size_t>(dec_grp) * 8u);
                decode_e8p_grp32_to_smem_fp8(
                    wl2, sc_u8, b_row_valid, smem_cb,
                    Bs_raw + static_cast<std::size_t>(fp8_stage) * kBStageBytes,
                    reinterpret_cast<std::uint8_t*>(Bsf_smem + fp8_stage * BN), dec_row, dec_grp);
            }
            return;
        }
        const std::uint32_t sc32 = get_u4_lane(sc4, sub);
        if constexpr (BM == 16) {
            const uint4 wl = *reinterpret_cast<const uint4*>(
                Blo_comp + static_cast<std::size_t>(c_stage) * kBloStageBytes + static_cast<std::size_t>(tid) * 64u + static_cast<std::size_t>(sub) * 16u);
            uint2 wh{};
            if constexpr (kDownHq3) {
                wh = *reinterpret_cast<const uint2*>(
                    Bhi_comp + static_cast<std::size_t>(c_stage) * kBhiStageBytes + static_cast<std::size_t>(tid) * 32u + static_cast<std::size_t>(sub) * 8u);
            }
            decode_b_row64_to_smem_fp8<kDownHq3>(
                wl, wh, sc32, b_row_valid,
                Bs_raw + static_cast<std::size_t>(fp8_stage) * kBStageBytes,
                Bsf_smem + fp8_stage * BN, tid);
        } else {
            const uint2 wl2 = *reinterpret_cast<const uint2*>(
                Blo_comp + static_cast<std::size_t>(c_stage) * kBloStageBytes +
                static_cast<std::size_t>(dec_row) * 64u + static_cast<std::size_t>(sub) * 16u +
                static_cast<std::size_t>(dec_grp) * 8u);
            std::uint32_t wh32 = 0u;
            if constexpr (kDownHq3) {
                wh32 = *reinterpret_cast<const std::uint32_t*>(
                    Bhi_comp + static_cast<std::size_t>(c_stage) * kBhiStageBytes +
                    static_cast<std::size_t>(dec_row) * 32u + static_cast<std::size_t>(sub) * 8u +
                    static_cast<std::size_t>(dec_grp) * 4u);
            }
            const std::uint16_t sc16 = (dec_grp == 0) ? static_cast<std::uint16_t>(sc32 & 0xFFFFu)
                                                      : static_cast<std::uint16_t>(sc32 >> 16);
            decode_b_grp32_to_smem_fp8<kDownHq3>(
                wl2, wh32, sc16, b_row_valid,
                Bs_raw + static_cast<std::size_t>(fp8_stage) * kBStageBytes,
                reinterpret_cast<std::uint8_t*>(Bsf_smem + fp8_stage * BN), dec_row, dec_grp);
        }
    };

    const int mat       = lane >> 3;
    const int a_row_off = (lane & 7) + ((mat & 1) << 3);
    const int a_col_off = (mat >> 1) << 4;
    const int b_row_off = (lane & 7) + ((mat >> 1) << 3);
    const int b_col_off = (mat & 1) << 4;
    const int sfa_row_off = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row_off = lane >> 2;

    const unsigned a_ld_off0 = static_cast<unsigned>(swizzle_64b_offset(warp_m * WARP_M + a_row_off, a_col_off));
    const unsigned b_ld_off0 = static_cast<unsigned>(swizzle_64b_offset(warp_n * WARP_N + b_row_off, b_col_off));
    const unsigned a_stage_base = smem_u32_addr(As_raw);
    const unsigned b_stage_base = smem_u32_addr(Bs_raw);

    float acc[MMA_N_PAIRS * 2][4];
#pragma unroll
    for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni)
        acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    auto run_mma_stage = [&](int cur_s) {
        const unsigned a_cur0 = a_stage_base + static_cast<unsigned>(cur_s) * kAStageBytes + a_ld_off0;
        const unsigned a_cur1 = a_stage_base + static_cast<unsigned>(cur_s) * kAStageBytes + (a_ld_off0 ^ 32u);
        const unsigned b_cur0 = b_stage_base + static_cast<unsigned>(cur_s) * kBStageBytes + b_ld_off0;
        const unsigned b_cur1 = b_stage_base + static_cast<unsigned>(cur_s) * kBStageBytes + (b_ld_off0 ^ 32u);
        const std::uint16_t* a_sf_cur = Asf_smem + cur_s * BM;
        const std::uint16_t* b_sf_cur = Bsf_smem + cur_s * BN;

        const unsigned a_sf = static_cast<unsigned>(a_sf_cur[warp_m * WARP_M + sfa_row_off]);
        unsigned a_reg[4];
        unsigned b_buf[2][4];

        ldmatrix_x4(a_reg[0], a_reg[1], a_reg[2], a_reg[3], a_cur0);
        ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_cur0);

#pragma unroll
        for (int np = 0; np < MMA_N_PAIRS; ++np) {
            const int cb = np & 1, nb = cb ^ 1;
            if (np + 1 < MMA_N_PAIRS) {
                ldmatrix_x4(b_buf[nb][0], b_buf[nb][1], b_buf[nb][2], b_buf[nb][3],
                            b_cur0 + static_cast<unsigned>(np + 1) * 1024u);
            } else {
                ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_cur1);
            }
            const unsigned sf0 = static_cast<unsigned>(b_sf_cur[warp_n * WARP_N + np * 16 + 0 + sfb_row_off]);
            const unsigned sf1 = static_cast<unsigned>(b_sf_cur[warp_n * WARP_N + np * 16 + 8 + sfb_row_off]);
            mma_sync_m16n8k32_mxf8<0, 0>(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[cb][0], b_buf[cb][1], a_sf, sf0);
            mma_sync_m16n8k32_mxf8<0, 0>(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[cb][2], b_buf[cb][3], a_sf, sf1);
            if (np == MMA_N_PAIRS - 1) {
                ldmatrix_x4(a_reg[0], a_reg[1], a_reg[2], a_reg[3], a_cur1);
            }
        }
#pragma unroll
        for (int np = 0; np < MMA_N_PAIRS; ++np) {
            const int cb = np & 1, nb = cb ^ 1;
            if (np + 1 < MMA_N_PAIRS) {
                ldmatrix_x4(b_buf[nb][0], b_buf[nb][1], b_buf[nb][2], b_buf[nb][3],
                            b_cur1 + static_cast<unsigned>(np + 1) * 1024u);
            }
            const unsigned sf0 = static_cast<unsigned>(b_sf_cur[warp_n * WARP_N + np * 16 + 0 + sfb_row_off]);
            const unsigned sf1 = static_cast<unsigned>(b_sf_cur[warp_n * WARP_N + np * 16 + 8 + sfb_row_off]);
            mma_sync_m16n8k32_mxf8<1, 1>(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[cb][0], b_buf[cb][1], a_sf, sf0);
            mma_sync_m16n8k32_mxf8<1, 1>(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[cb][2], b_buf[cb][3], a_sf, sf1);
        }
    };

    uint4 cur_sc = make_uint4(0u, 0u, 0u, 0u);
    if (b_row_valid) {
        if constexpr (kIsE8p) cur_sc.x = __ldg(&w_sc_u32_row[0]);
        else                  cur_sc   = __ldg(&w_sc_u4_row[0]);
    }
    issue_b_comp(0, 0);
    issue_a(0, 0);
    cp_async_wait_group<0>();
    __syncthreads();
    decode_b_sub(0, 0, 0, cur_sc);
    __syncthreads();

    int cur_c = 0;
    for (int ko = 0; ko < num_outer; ++ko) {
        const int nxt_c = cur_c ^ 1;
        const bool has_nxt_outer = (ko + 1 < num_outer);
        const int kt_base = ko * 4;
        uint4 nxt_sc{};

        issue_a(1, kt_base + 1);
        if (has_nxt_outer) {
            issue_b_comp(nxt_c, ko + 1);
            if (b_row_valid) {
                if constexpr (kIsE8p) nxt_sc.x = __ldg(&w_sc_u32_row[ko + 1]);
                else                  nxt_sc   = __ldg(&w_sc_u4_row[ko + 1]);
            }
        }
        run_mma_stage(0);
        decode_b_sub(cur_c, 1, 1, cur_sc);
        if (has_nxt_outer) cp_async_wait_group<1>();
        else               cp_async_wait_group<0>();
        __syncthreads();

        issue_a(0, kt_base + 2);
        run_mma_stage(1);
        decode_b_sub(cur_c, 0, 2, cur_sc);
        cp_async_wait_group<0>();
        __syncthreads();

        issue_a(1, kt_base + 3);
        run_mma_stage(0);
        decode_b_sub(cur_c, 1, 3, cur_sc);
        cp_async_wait_group<0>();
        __syncthreads();

        if (has_nxt_outer) issue_a(0, kt_base + 4);
        run_mma_stage(1);
        if (has_nxt_outer) {
            decode_b_sub(nxt_c, 0, 0, nxt_sc);
            cp_async_wait_group<0>();
            __syncthreads();
            cur_c = nxt_c;
            cur_sc = nxt_sc;
        }
    }

    const int group_id   = lane >> 2;
    const int t_in_group = lane & 3;
    const bool even_strip = ((n_strip_len & 1) == 0);
    const int r0 = warp_m * WARP_M + group_id;
    const int r1 = r0 + 8;
    __nv_bfloat16* d0 = down_strip_bf16 + static_cast<std::size_t>(m_base + r0) * static_cast<std::size_t>(n_strip_len);
    __nv_bfloat16* d1 = down_strip_bf16 + static_cast<std::size_t>(m_base + r1) * static_cast<std::size_t>(n_strip_len);
#pragma unroll
    for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni) {
        const int lcol = n_local + warp_n * WARP_N + ni * 8 + t_in_group * 2;
        const float c0 = acc[ni][0] * down_ts;
        const float c1 = acc[ni][1] * down_ts;
        const float c2 = acc[ni][2] * down_ts;
        const float c3 = acc[ni][3] * down_ts;
        if (even_strip && (lcol + 1 < n_strip_len)) {
            if (r0 < m_valid) *reinterpret_cast<__nv_bfloat162*>(d0 + lcol) = __floats2bfloat162_rn(c0, c1);
            if (r1 < m_valid) *reinterpret_cast<__nv_bfloat162*>(d1 + lcol) = __floats2bfloat162_rn(c2, c3);
        } else {
            if (r0 < m_valid) {
                if (lcol < n_strip_len) d0[lcol] = __float2bfloat16_rn(c0);
                if (lcol + 1 < n_strip_len) d0[lcol + 1] = __float2bfloat16_rn(c1);
            }
            if (r1 < m_valid) {
                if (lcol < n_strip_len) d1[lcol] = __float2bfloat16_rn(c2);
                if (lcol + 1 < n_strip_len) d1[lcol + 1] = __float2bfloat16_rn(c3);
            }
        }
    }
}

// =============================================================================
// Kernel 4 (v3): 128-bit Vectorized Deterministic Unpermute + Weighted Reduce
// =============================================================================
__global__ __launch_bounds__(128, 4) void fp8_moe_unpermute_strip_u4_kernel(
    const __nv_bfloat16* __restrict__ down_strip_bf16,
    const int* __restrict__ slot_to_perm,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_down_in,
    const float* __restrict__ shared_weights,
    __nv_bfloat16* __restrict__ y_out,
    int T, int top_k, int H, int n_strip_start, int n_strip_len) {
    const int tok   = static_cast<int>(blockIdx.y);
    const int lcol8 = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;
    if (tok >= T || lcol8 >= n_strip_len) return;

    const int gcol8 = n_strip_start + lcol8;
    const int base_slot = tok * top_k;
    const std::size_t strip_u4_stride = static_cast<std::size_t>(n_strip_len >> 3);
    const uint4* ds_u4 = reinterpret_cast<const uint4*>(down_strip_bf16);
    const int lcol_u4 = lcol8 >> 3;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        const int perm = slot_to_perm[base_slot + k];
        const float w  = topk_weights[base_slot + k];
        const uint4 v  = ds_u4[static_cast<std::size_t>(perm) * strip_u4_stride + lcol_u4];
        const float2 p0 = __bfloat1622float2(u32_as_bf162(v.x));
        const float2 p1 = __bfloat1622float2(u32_as_bf162(v.y));
        const float2 p2 = __bfloat1622float2(u32_as_bf162(v.z));
        const float2 p3 = __bfloat1622float2(u32_as_bf162(v.w));
        a0 = fmaf(w, p0.x, a0); a1 = fmaf(w, p0.y, a1);
        a2 = fmaf(w, p1.x, a2); a3 = fmaf(w, p1.y, a3);
        a4 = fmaf(w, p2.x, a4); a5 = fmaf(w, p2.y, a5);
        a6 = fmaf(w, p3.x, a6); a7 = fmaf(w, p3.y, a7);
    }

    if (shared_down_in != nullptr) {
        const float sw = (shared_weights != nullptr) ? shared_weights[tok] : 1.0f;
        const std::size_t sh_off = static_cast<std::size_t>(tok) * static_cast<std::size_t>(H) + static_cast<std::size_t>(gcol8);
        const uint4 sv = *reinterpret_cast<const uint4*>(shared_down_in + sh_off);
        const float2 s0 = __bfloat1622float2(u32_as_bf162(sv.x));
        const float2 s1 = __bfloat1622float2(u32_as_bf162(sv.y));
        const float2 s2 = __bfloat1622float2(u32_as_bf162(sv.z));
        const float2 s3 = __bfloat1622float2(u32_as_bf162(sv.w));
        a0 = fmaf(sw, s0.x, a0); a1 = fmaf(sw, s0.y, a1);
        a2 = fmaf(sw, s1.x, a2); a3 = fmaf(sw, s1.y, a3);
        a4 = fmaf(sw, s2.x, a4); a5 = fmaf(sw, s2.y, a5);
        a6 = fmaf(sw, s3.x, a6); a7 = fmaf(sw, s3.y, a7);
    }

    uint4 out_v;
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(a4, a5);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(a6, a7);
    std::memcpy(&out_v.x, &b0, 4);
    std::memcpy(&out_v.y, &b1, 4);
    std::memcpy(&out_v.z, &b2, 4);
    std::memcpy(&out_v.w, &b3, 4);
    const std::size_t out_off = static_cast<std::size_t>(tok) * static_cast<std::size_t>(H) + static_cast<std::size_t>(gcol8);
    *reinterpret_cast<uint4*>(y_out + out_off) = out_v;
}

// =============================================================================
// Kernel 5: Standalone Single-Matrix HQ2/HQ3 -> 2x FP8 QMMA.SF GEMM (256-Thread)
// =============================================================================
template <bool kIsHq3, int BM>
__launch_bounds__(256, 2)
__global__ void gemm_hq_fp8_tc_kernel(
    const std::uint8_t* __restrict__ X_fp8,
    const std::uint8_t* __restrict__ X_sf,
    const std::uint8_t* __restrict__ W_lo,
    const std::uint8_t* __restrict__ W_hi,
    const std::uint16_t* __restrict__ W_sc,
    float tensor_scale,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K) {
    static_assert(BM == 32 || BM == 64);
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STAGES = 2;
    constexpr int WARP_M = 16;
    constexpr int WARP_N = (BM == 64) ? 64 : 32;
    constexpr int MMA_N_PAIRS = WARP_N / 16;
    constexpr unsigned kAStageBytes   = BM * BK;
    constexpr unsigned kBStageBytes   = BN * BK;
    constexpr unsigned kBloStageBytes = BN * 64u;
    constexpr unsigned kBhiStageBytes = kIsHq3 ? (BN * 32u) : 0u;

    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const int m_valid = (m_base + BM <= M) ? BM : (M - m_base);
    if (m_valid <= 0 || n_base >= N) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    unsigned char* As_raw   = smem_raw;
    unsigned char* Bs_raw   = As_raw   + STAGES * kAStageBytes;
    unsigned char* Blo_comp = Bs_raw   + STAGES * kBStageBytes;
    unsigned char* Bhi_comp = Blo_comp + STAGES * kBloStageBytes;
    std::uint16_t* Asf_smem = reinterpret_cast<std::uint16_t*>(Bhi_comp + STAGES * kBhiStageBytes);
    std::uint16_t* Bsf_smem = Asf_smem + STAGES * BM;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (BM == 32) ? (warp_id >> 2) : (warp_id >> 1);
    const int warp_n = (BM == 32) ? (warp_id & 3)  : (warp_id & 1);

    const int num_outer = K >> 8;
    const int k_blk64   = K >> 6;
    const std::size_t k_lo_stride = static_cast<std::size_t>(K >> 2);
    const std::size_t k_hi_stride = static_cast<std::size_t>(K >> 3);
    const int dec_row = tid >> 1;
    const int dec_grp = tid & 1;
    const int b_row   = n_base + dec_row;
    const bool b_valid = (b_row < N);
    const uint4* w_sc_u4_row = reinterpret_cast<const uint4*>(W_sc) + static_cast<std::size_t>(b_row) * num_outer;

    const int blo_r0 = tid >> 2, blo_c = (tid & 3) << 4;
    const int bhi_r0 = tid >> 1, bhi_c = (tid & 1) << 4;
    const int load_row0 = tid >> 2, load_col_byte = (tid & 3) << 4;
    const int dst_g2s0 = swizzle_64b_offset(load_row0, load_col_byte);
    const std::size_t k_stride = static_cast<std::size_t>(K);
    const std::uint16_t* A_sf_u16 = reinterpret_cast<const std::uint16_t*>(X_sf);

    auto issue_a = [&](int stage, int kt) {
        const std::size_t k_off = static_cast<std::size_t>(kt) * BK + static_cast<std::size_t>(load_col_byte);
        unsigned char* a_dst = As_raw + static_cast<std::size_t>(stage) * kAStageBytes + dst_g2s0;
        if (load_row0 < BM) {
            const bool valid = (load_row0 < m_valid);
            cp_async_cg_16(a_dst,
                           valid ? static_cast<const void*>(X_fp8 + static_cast<std::size_t>(m_base + load_row0) * k_stride + k_off)
                                 : static_cast<const void*>(X_fp8), valid);
        }
        cp_async_commit();
        if (tid < BM) {
            Asf_smem[stage * BM + tid] = (tid < m_valid)
                                             ? A_sf_u16[static_cast<std::size_t>(m_base + tid) * k_blk64 + kt]
                                             : 0x7F7Fu;
        }
    };

    auto issue_b_comp = [&](int c_stage, int ko) {
        unsigned char* lo_dst = Blo_comp + static_cast<std::size_t>(c_stage) * kBloStageBytes;
        const std::size_t lo_k_off = static_cast<std::size_t>(ko) * 64u + static_cast<std::size_t>(blo_c);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int lr = blo_r0 + p * 64;
            const int gr = n_base + lr;
            const bool v = (gr < N);
            cp_async_cg_16(lo_dst + static_cast<std::size_t>(lr) * 64u + blo_c,
                           v ? static_cast<const void*>(W_lo + static_cast<std::size_t>(gr) * k_lo_stride + lo_k_off)
                             : static_cast<const void*>(W_lo), v);
        }
        if constexpr (kIsHq3) {
            unsigned char* hi_dst = Bhi_comp + static_cast<std::size_t>(c_stage) * kBhiStageBytes;
            const std::size_t hi_k_off = static_cast<std::size_t>(ko) * 32u + static_cast<std::size_t>(bhi_c);
            const int gr = n_base + bhi_r0;
            const bool v = (gr < N);
            cp_async_cg_16(hi_dst + static_cast<std::size_t>(bhi_r0) * 32u + bhi_c,
                           v ? static_cast<const void*>(W_hi + static_cast<std::size_t>(gr) * k_hi_stride + hi_k_off)
                             : static_cast<const void*>(W_hi), v);
        }
        cp_async_commit();
    };

    auto decode_b_sub = [&](int c_stage, int fp8_stage, int sub, const uint4& sc4) {
        const uint2 wl2 = *reinterpret_cast<const uint2*>(
            Blo_comp + static_cast<std::size_t>(c_stage) * kBloStageBytes +
            static_cast<std::size_t>(dec_row) * 64u + static_cast<std::size_t>(sub) * 16u + static_cast<std::size_t>(dec_grp) * 8u);
        std::uint32_t wh32 = 0u;
        if constexpr (kIsHq3) {
            wh32 = *reinterpret_cast<const std::uint32_t*>(
                Bhi_comp + static_cast<std::size_t>(c_stage) * kBhiStageBytes +
                static_cast<std::size_t>(dec_row) * 32u + static_cast<std::size_t>(sub) * 8u + static_cast<std::size_t>(dec_grp) * 4u);
        }
        const std::uint32_t sc32 = get_u4_lane(sc4, sub);
        const std::uint16_t sc16 = (dec_grp == 0) ? static_cast<std::uint16_t>(sc32 & 0xFFFFu) : static_cast<std::uint16_t>(sc32 >> 16);
        decode_b_grp32_to_smem_fp8<kIsHq3>(
            wl2, wh32, sc16, b_valid,
            Bs_raw + static_cast<std::size_t>(fp8_stage) * kBStageBytes,
            reinterpret_cast<std::uint8_t*>(Bsf_smem + fp8_stage * BN), dec_row, dec_grp);
    };

    const int mat = lane >> 3;
    const unsigned a_ld_off0 = static_cast<unsigned>(swizzle_64b_offset(warp_m * WARP_M + (lane & 7) + ((mat & 1) << 3), (mat >> 1) << 4));
    const unsigned b_ld_off0 = static_cast<unsigned>(swizzle_64b_offset(warp_n * WARP_N + (lane & 7) + ((mat >> 1) << 3), (mat & 1) << 4));
    const int sfa_row_off = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row_off = lane >> 2;
    const unsigned a_stage_base = smem_u32_addr(As_raw);
    const unsigned b_stage_base = smem_u32_addr(Bs_raw);

    float acc[MMA_N_PAIRS * 2][4];
#pragma unroll
    for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni)
        acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    auto run_mma_stage = [&](int cur_s) {
        const unsigned a_cur0 = a_stage_base + static_cast<unsigned>(cur_s) * kAStageBytes + a_ld_off0;
        const unsigned a_cur1 = a_stage_base + static_cast<unsigned>(cur_s) * kAStageBytes + (a_ld_off0 ^ 32u);
        const unsigned b_cur0 = b_stage_base + static_cast<unsigned>(cur_s) * kBStageBytes + b_ld_off0;
        const unsigned b_cur1 = b_stage_base + static_cast<unsigned>(cur_s) * kBStageBytes + (b_ld_off0 ^ 32u);
        const std::uint16_t* a_sf_cur = Asf_smem + cur_s * BM;
        const std::uint16_t* b_sf_cur = Bsf_smem + cur_s * BN;

        const unsigned a_sf = static_cast<unsigned>(a_sf_cur[warp_m * WARP_M + sfa_row_off]);
        unsigned a_reg[4], b_buf[2][4];
        ldmatrix_x4(a_reg[0], a_reg[1], a_reg[2], a_reg[3], a_cur0);
        ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_cur0);

#pragma unroll
        for (int np = 0; np < MMA_N_PAIRS; ++np) {
            const int cb = np & 1, nb = cb ^ 1;
            if (np + 1 < MMA_N_PAIRS) ldmatrix_x4(b_buf[nb][0], b_buf[nb][1], b_buf[nb][2], b_buf[nb][3], b_cur0 + (np + 1) * 1024u);
            else ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_cur1);
            const unsigned sf0 = static_cast<unsigned>(b_sf_cur[warp_n * WARP_N + np * 16 + 0 + sfb_row_off]);
            const unsigned sf1 = static_cast<unsigned>(b_sf_cur[warp_n * WARP_N + np * 16 + 8 + sfb_row_off]);
            mma_sync_m16n8k32_mxf8<0, 0>(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[cb][0], b_buf[cb][1], a_sf, sf0);
            mma_sync_m16n8k32_mxf8<0, 0>(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[cb][2], b_buf[cb][3], a_sf, sf1);
            if (np == MMA_N_PAIRS - 1) ldmatrix_x4(a_reg[0], a_reg[1], a_reg[2], a_reg[3], a_cur1);
        }
#pragma unroll
        for (int np = 0; np < MMA_N_PAIRS; ++np) {
            const int cb = np & 1, nb = cb ^ 1;
            if (np + 1 < MMA_N_PAIRS) ldmatrix_x4(b_buf[nb][0], b_buf[nb][1], b_buf[nb][2], b_buf[nb][3], b_cur1 + (np + 1) * 1024u);
            const unsigned sf0 = static_cast<unsigned>(b_sf_cur[warp_n * WARP_N + np * 16 + 0 + sfb_row_off]);
            const unsigned sf1 = static_cast<unsigned>(b_sf_cur[warp_n * WARP_N + np * 16 + 8 + sfb_row_off]);
            mma_sync_m16n8k32_mxf8<1, 1>(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[cb][0], b_buf[cb][1], a_sf, sf0);
            mma_sync_m16n8k32_mxf8<1, 1>(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_buf[cb][2], b_buf[cb][3], a_sf, sf1);
        }
    };

    uint4 cur_sc = b_valid ? __ldg(&w_sc_u4_row[0]) : make_uint4(0u, 0u, 0u, 0u);
    issue_b_comp(0, 0);
    issue_a(0, 0);
    cp_async_wait_group<0>();
    __syncthreads();
    decode_b_sub(0, 0, 0, cur_sc);
    __syncthreads();

    int cur_c = 0;
    for (int ko = 0; ko < num_outer; ++ko) {
        const int nxt_c = cur_c ^ 1;
        const bool has_nxt_outer = (ko + 1 < num_outer);
        const int kt_base = ko * 4;
        uint4 nxt_sc{};

        issue_a(1, kt_base + 1);
        if (has_nxt_outer) {
            issue_b_comp(nxt_c, ko + 1);
            if (b_valid) nxt_sc = __ldg(&w_sc_u4_row[ko + 1]);
        }
        run_mma_stage(0);
        decode_b_sub(cur_c, 1, 1, cur_sc);
        if (has_nxt_outer) cp_async_wait_group<1>();
        else               cp_async_wait_group<0>();
        __syncthreads();

        issue_a(0, kt_base + 2);
        run_mma_stage(1);
        decode_b_sub(cur_c, 0, 2, cur_sc);
        cp_async_wait_group<0>();
        __syncthreads();

        issue_a(1, kt_base + 3);
        run_mma_stage(0);
        decode_b_sub(cur_c, 1, 3, cur_sc);
        cp_async_wait_group<0>();
        __syncthreads();

        if (has_nxt_outer) issue_a(0, kt_base + 4);
        run_mma_stage(1);
        if (has_nxt_outer) {
            decode_b_sub(nxt_c, 0, 0, nxt_sc);
            cp_async_wait_group<0>();
            __syncthreads();
            cur_c = nxt_c;
            cur_sc = nxt_sc;
        }
    }

    const int group_id = lane >> 2, t_in_group = lane & 3;
    const bool even_n = ((N & 1) == 0);
    const int r0 = warp_m * WARP_M + group_id, r1 = r0 + 8;
    __nv_bfloat16* d0 = Y + static_cast<std::size_t>(m_base + r0) * static_cast<std::size_t>(N);
    __nv_bfloat16* d1 = Y + static_cast<std::size_t>(m_base + r1) * static_cast<std::size_t>(N);
#pragma unroll
    for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni) {
        const int col = n_base + warp_n * WARP_N + ni * 8 + t_in_group * 2;
        const float c0 = acc[ni][0] * tensor_scale, c1 = acc[ni][1] * tensor_scale;
        const float c2 = acc[ni][2] * tensor_scale, c3 = acc[ni][3] * tensor_scale;
        if (even_n && col + 1 < N) {
            if (r0 < m_valid) *reinterpret_cast<__nv_bfloat162*>(d0 + col) = __floats2bfloat162_rn(c0, c1);
            if (r1 < m_valid) *reinterpret_cast<__nv_bfloat162*>(d1 + col) = __floats2bfloat162_rn(c2, c3);
        } else {
            if (r0 < m_valid) { if (col < N) d0[col] = __float2bfloat16_rn(c0); if (col + 1 < N) d0[col + 1] = __float2bfloat16_rn(c1); }
            if (r1 < m_valid) { if (col < N) d1[col] = __float2bfloat16_rn(c2); if (col + 1 < N) d1[col + 1] = __float2bfloat16_rn(c3); }
        }
    }
}

template <typename KernelT>
void ensure_dynamic_smem(KernelT kernel, std::size_t smem_bytes) {
    if (smem_bytes > 49152u) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    }
}

int choose_down_strip_n(int max_tokens, int top_k, int H) {
    // v3: Cap down_strip_bf16 <= 8 MiB (strip_n=256 at T=2048 -> 8 MiB + 14.7 MB strip weights = 22.7 MB < 32 MiB L2!)
    // Total scratch @ T=2048 drops to 20.52 MiB (<= 32 MiB)!
    constexpr std::size_t kMaxDownStripBytes = 8ULL * 1024ULL * 1024ULL;
    const std::size_t total_slots = static_cast<std::size_t>(std::max(1, max_tokens)) * static_cast<std::size_t>(std::max(1, top_k));
    const std::size_t max_cols = kMaxDownStripBytes / (total_slots * sizeof(__nv_bfloat16));
    int strip_n = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(H), max_cols));
    strip_n = (strip_n / 128) * 128;
    if (strip_n < 128) strip_n = std::min(128, H);
    return strip_n;
}

template <int BM>
void launch_gate_up_bm(
    const HqMoePrefillFp8Workspace& ws,
    const HqExpertWeights& gate_w,
    const HqExpertWeights& up_w,
    int max_m_tiles,
    int I, int H, int top_k, int down_wht_block,
    cudaStream_t stream) {
    constexpr int kThreads = (BM == 16) ? 128 : 256;
    const dim3 grid(div_up_fp8(I, 64), max_m_tiles, 1);
    const bool g3 = (gate_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    const bool u3 = (up_w.dtype   == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    const std::size_t bhi_bytes = (g3 ? 2048u : 0u) + (u3 ? 2048u : 0u);
    const std::size_t smem_pipe =
        static_cast<std::size_t>(2 * (BM * 64 + 64 * 64 + 64 * 64 + 128 * 64 + bhi_bytes + BM * 2 + 64 * 2 + 64 * 2) + BM * 4);
    const std::size_t smem_epi  = static_cast<std::size_t>(BM * 68 * sizeof(float));
    const std::size_t smem_bytes = std::max(smem_pipe, smem_epi);

    const bool g_e8p = (gate_w.dtype == qwen4::fmt::Q4SM120_DTYPE_E8P_G64);
    const bool u_e8p = (up_w.dtype   == qwen4::fmt::Q4SM120_DTYPE_E8P_G64);
    if (g_e8p && u_e8p) {
        const std::size_t smem_pipe_e8p =
            static_cast<std::size_t>(2 * (BM * 64 + 64 * 64 + 64 * 64 + 128 * 64 + BM * 2 + 64 * 2 + 64 * 2) + BM * 4 + 2048);
        const std::size_t smem_e8p = std::max(smem_pipe_e8p, smem_epi);
        ensure_dynamic_smem(moe_prefill_fp8_gate_up_silu_kernel<false, false, BM, true>, smem_e8p);
        moe_prefill_fp8_gate_up_silu_kernel<false, false, BM, true><<<grid, kThreads, smem_e8p, stream>>>(
            ws.x_fp8, ws.x_sf, ws.perm_to_slot,
            gate_w.data, nullptr, gate_w.scales, gate_w.tensor_scale * qwen4::e8p_v2::E8P_V2_INV_127,
            gate_w.data_stride, 0, gate_w.scale_stride,
            up_w.data, nullptr, up_w.scales, up_w.tensor_scale * qwen4::e8p_v2::E8P_V2_INV_127,
            up_w.data_stride, 0, up_w.scale_stride,
            ws.inter_fp8, ws.inter_sf, ws.tiles, ws.num_m_tiles, I, H, top_k, down_wht_block,
            qwen4::e8p_v2::get_e8p_codebook_device_ptr());
        return;
    }

    if (!g3 && !u3) {
        ensure_dynamic_smem(moe_prefill_fp8_gate_up_silu_kernel<false, false, BM>, smem_bytes);
        moe_prefill_fp8_gate_up_silu_kernel<false, false, BM><<<grid, kThreads, smem_bytes, stream>>>(
            ws.x_fp8, ws.x_sf, ws.perm_to_slot,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            ws.inter_fp8, ws.inter_sf, ws.tiles, ws.num_m_tiles, I, H, top_k, down_wht_block);
    } else if (g3 && u3) {
        ensure_dynamic_smem(moe_prefill_fp8_gate_up_silu_kernel<true, true, BM>, smem_bytes);
        moe_prefill_fp8_gate_up_silu_kernel<true, true, BM><<<grid, kThreads, smem_bytes, stream>>>(
            ws.x_fp8, ws.x_sf, ws.perm_to_slot,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            ws.inter_fp8, ws.inter_sf, ws.tiles, ws.num_m_tiles, I, H, top_k, down_wht_block);
    } else if (g3 && !u3) {
        ensure_dynamic_smem(moe_prefill_fp8_gate_up_silu_kernel<true, false, BM>, smem_bytes);
        moe_prefill_fp8_gate_up_silu_kernel<true, false, BM><<<grid, kThreads, smem_bytes, stream>>>(
            ws.x_fp8, ws.x_sf, ws.perm_to_slot,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            ws.inter_fp8, ws.inter_sf, ws.tiles, ws.num_m_tiles, I, H, top_k, down_wht_block);
    } else {
        ensure_dynamic_smem(moe_prefill_fp8_gate_up_silu_kernel<false, true, BM>, smem_bytes);
        moe_prefill_fp8_gate_up_silu_kernel<false, true, BM><<<grid, kThreads, smem_bytes, stream>>>(
            ws.x_fp8, ws.x_sf, ws.perm_to_slot,
            gate_w.data, gate_w.aux, gate_w.scales, gate_w.tensor_scale, gate_w.data_stride, gate_w.aux_stride, gate_w.scale_stride,
            up_w.data, up_w.aux, up_w.scales, up_w.tensor_scale, up_w.data_stride, up_w.aux_stride, up_w.scale_stride,
            ws.inter_fp8, ws.inter_sf, ws.tiles, ws.num_m_tiles, I, H, top_k, down_wht_block);
    }
}

template <int BM>
void launch_down_strip_bm(
    const HqMoePrefillFp8Workspace& ws,
    const HqExpertWeights& down_w,
    int max_m_tiles,
    int H, int n_start, int cur_strip_n, int I,
    cudaStream_t stream) {
    constexpr int kThreads = (BM == 16) ? 128 : 256;
    const dim3 grid(div_up_fp8(cur_strip_n, 128), max_m_tiles, 1);
    const bool d3 = (down_w.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    const std::size_t bhi_bytes = d3 ? (128u * 32u) : 0u;
    const std::size_t smem_bytes =
        static_cast<std::size_t>(2 * (BM * 64 + 128 * 64 + 128 * 64 + bhi_bytes + BM * 2 + 128 * 2));
    const bool d_e8p = (down_w.dtype == qwen4::fmt::Q4SM120_DTYPE_E8P_G64);
    if (d_e8p) {
        const std::size_t smem_e8p =
            static_cast<std::size_t>(2 * (BM * 64 + 128 * 64 + 128 * 64 + BM * 2 + 128 * 2) + 2048);
        ensure_dynamic_smem(moe_prefill_fp8_down_strip_kernel<false, BM, true>, smem_e8p);
        moe_prefill_fp8_down_strip_kernel<false, BM, true><<<grid, kThreads, smem_e8p, stream>>>(
            ws.inter_fp8, ws.inter_sf,
            down_w.data, nullptr, down_w.scales, down_w.tensor_scale * qwen4::e8p_v2::E8P_V2_INV_127,
            down_w.data_stride, 0, down_w.scale_stride,
            ws.down_strip_bf16, ws.tiles, ws.num_m_tiles, H, n_start, cur_strip_n, I,
            qwen4::e8p_v2::get_e8p_codebook_device_ptr());
        return;
    }
    if (!d3) {
        ensure_dynamic_smem(moe_prefill_fp8_down_strip_kernel<false, BM>, smem_bytes);
        moe_prefill_fp8_down_strip_kernel<false, BM><<<grid, kThreads, smem_bytes, stream>>>(
            ws.inter_fp8, ws.inter_sf,
            down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
            down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
            ws.down_strip_bf16, ws.tiles, ws.num_m_tiles, H, n_start, cur_strip_n, I);
    } else {
        ensure_dynamic_smem(moe_prefill_fp8_down_strip_kernel<true, BM>, smem_bytes);
        moe_prefill_fp8_down_strip_kernel<true, BM><<<grid, kThreads, smem_bytes, stream>>>(
            ws.inter_fp8, ws.inter_sf,
            down_w.data, down_w.aux, down_w.scales, down_w.tensor_scale,
            down_w.data_stride, down_w.aux_stride, down_w.scale_stride,
            ws.down_strip_bf16, ws.tiles, ws.num_m_tiles, H, n_start, cur_strip_n, I);
    }
}

}  // namespace

// =============================================================================
// Public API Implementations
// =============================================================================

std::size_t hq_moe_prefill_fp8_workspace_bytes(
    int max_tokens, int num_experts, int top_k, int H, int I) {
    const std::size_t total_slots = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(top_k);
    const std::size_t max_tiles   = static_cast<std::size_t>(div_up_fp8(static_cast<int>(total_slots), 16) + num_experts);
    const int down_strip_n        = choose_down_strip_n(max_tokens, top_k, H);

    std::size_t off = 0;
    auto add = [&](std::size_t b) { off = align_up_256_fp8(off) + b; };
    add(static_cast<std::size_t>(num_experts) * sizeof(int));
    add(static_cast<std::size_t>(num_experts + 1) * sizeof(int));
    add(static_cast<std::size_t>(num_experts) * sizeof(int));
    add(total_slots * sizeof(int));
    add(total_slots * sizeof(int));
    add(sizeof(int));
    add(max_tiles * sizeof(HqMoePrefillFp8Tile));
    add(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(H));
    add(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(H >> 5));
    add(total_slots * static_cast<std::size_t>(I));
    add(total_slots * static_cast<std::size_t>(I >> 5));
    add(total_slots * static_cast<std::size_t>(down_strip_n) * sizeof(__nv_bfloat16));
    return align_up_256_fp8(off);
}

HqMoePrefillFp8Workspace hq_moe_prefill_fp8_bind_workspace(
    void* base_ptr, int max_tokens, int num_experts, int top_k, int H, int I) {
    const std::size_t total_slots = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(top_k);
    const int max_tiles           = div_up_fp8(static_cast<int>(total_slots), 16) + num_experts;
    const int down_strip_n        = choose_down_strip_n(max_tokens, top_k, H);

    auto* p = static_cast<std::uint8_t*>(base_ptr);
    std::size_t off = 0;
    auto alloc = [&](std::size_t b) -> void* {
        off = align_up_256_fp8(off);
        void* ptr = p + off;
        off += b;
        return ptr;
    };

    HqMoePrefillFp8Workspace ws{};
    ws.expert_counts   = static_cast<int*>(alloc(static_cast<std::size_t>(num_experts) * sizeof(int)));
    ws.expert_offsets  = static_cast<int*>(alloc(static_cast<std::size_t>(num_experts + 1) * sizeof(int)));
    ws.expert_cursor   = static_cast<int*>(alloc(static_cast<std::size_t>(num_experts) * sizeof(int)));
    ws.perm_to_slot    = static_cast<int*>(alloc(total_slots * sizeof(int)));
    ws.slot_to_perm    = static_cast<int*>(alloc(total_slots * sizeof(int)));
    ws.num_m_tiles     = static_cast<int*>(alloc(sizeof(int)));
    ws.tiles           = static_cast<HqMoePrefillFp8Tile*>(alloc(static_cast<std::size_t>(max_tiles) * sizeof(HqMoePrefillFp8Tile)));
    ws.x_fp8           = static_cast<std::uint8_t*>(alloc(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(H)));
    ws.x_sf            = static_cast<std::uint8_t*>(alloc(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(H >> 5)));
    ws.inter_fp8       = static_cast<std::uint8_t*>(alloc(total_slots * static_cast<std::size_t>(I)));
    ws.inter_sf        = static_cast<std::uint8_t*>(alloc(total_slots * static_cast<std::size_t>(I >> 5)));
    ws.down_strip_bf16 = static_cast<__nv_bfloat16*>(alloc(total_slots * static_cast<std::size_t>(down_strip_n) * sizeof(__nv_bfloat16)));
    ws.max_tokens      = max_tokens;
    ws.num_experts     = num_experts;
    ws.top_k           = top_k;
    ws.H               = H;
    ws.I               = I;
    ws.max_m_tiles     = max_tiles;
    ws.down_strip_n    = down_strip_n;
    ws.total_bytes     = align_up_256_fp8(off);
    return ws;
}

void wht_quantize_bf16_to_mxfp8(
    const __nv_bfloat16* x_in,
    std::uint8_t* x_fp8_out,
    std::uint8_t* x_sf_out,
    int rows,
    int K,
    int wht_block,
    cudaStream_t stream) {
    if (rows <= 0 || K <= 0) return;
    const int total_warps = rows * (K >> 6);
    wht_quantize_bf16_to_mxfp8_kernel<<<div_up_fp8(total_warps, 4), 128, 0, stream>>>(
        x_in, x_fp8_out, x_sf_out, rows, K, wht_block);
}

void moe_prefill_hq_fp8_tc(
    const __nv_bfloat16* x_in,
    const int* topk_ids,
    const float* topk_weights,
    const HqExpertWeights& gate_w,
    const HqExpertWeights& up_w,
    const HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,
    const float* shared_weights,
    __nv_bfloat16* y_out,
    HqMoePrefillFp8Workspace& ws,
    int T,
    int num_experts,
    int top_k,
    int H,
    int I,
    cudaStream_t stream) {
    if (T <= 0) return;
    const int total_slots = T * top_k;

    const int avg_per_expert = (total_slots + num_experts - 1) / num_experts;
    const int bm_tile = (avg_per_expert >= 32) ? 64 : ((avg_per_expert >= 8) ? 32 : 16);
    const int max_m_tiles = div_up_fp8(total_slots, bm_tile) + num_experts;

    wht_quantize_bf16_to_mxfp8(x_in, ws.x_fp8, ws.x_sf, T, H, gate_w.wht_block, stream);

    cudaMemsetAsync(ws.expert_counts, 0, static_cast<std::size_t>(num_experts) * sizeof(int), stream);
    fp8_moe_histogram_kernel<<<div_up_fp8(total_slots, 256), 256, 0, stream>>>(topk_ids, ws.expert_counts, total_slots);
    fp8_moe_scan_build_tiles_kernel<<<1, 32, 0, stream>>>(
        ws.expert_counts, ws.expert_offsets, ws.expert_cursor, ws.tiles, ws.num_m_tiles, num_experts, bm_tile);
    fp8_moe_scatter_index_kernel<<<div_up_fp8(total_slots, 256), 256, 0, stream>>>(
        topk_ids, ws.expert_cursor, ws.perm_to_slot, ws.slot_to_perm, total_slots);

    if (bm_tile == 64) {
        launch_gate_up_bm<64>(ws, gate_w, up_w, max_m_tiles, I, H, top_k, down_w.wht_block, stream);
    } else if (bm_tile == 32) {
        launch_gate_up_bm<32>(ws, gate_w, up_w, max_m_tiles, I, H, top_k, down_w.wht_block, stream);
    } else {
        launch_gate_up_bm<16>(ws, gate_w, up_w, max_m_tiles, I, H, top_k, down_w.wht_block, stream);
    }

    const int strip_n = std::min(ws.down_strip_n, H);
    for (int n_start = 0; n_start < H; n_start += strip_n) {
        const int cur_strip_n = std::min(strip_n, H - n_start);
        if (bm_tile == 64) {
            launch_down_strip_bm<64>(ws, down_w, max_m_tiles, H, n_start, cur_strip_n, I, stream);
        } else if (bm_tile == 32) {
            launch_down_strip_bm<32>(ws, down_w, max_m_tiles, H, n_start, cur_strip_n, I, stream);
        } else {
            launch_down_strip_bm<16>(ws, down_w, max_m_tiles, H, n_start, cur_strip_n, I, stream);
        }

        const int strip_u4 = cur_strip_n >> 3;
        fp8_moe_unpermute_strip_u4_kernel<<<dim3(div_up_fp8(strip_u4, 128), T, 1), 128, 0, stream>>>(
            ws.down_strip_bf16, ws.slot_to_perm, topk_weights,
            shared_down_in, shared_weights, y_out,
            T, top_k, H, n_start, cur_strip_n);
    }
}

void gemm_hq_fp8_tc_bf16(
    const __nv_bfloat16* X,
    const std::uint8_t* W_data,
    const std::uint8_t* W_aux,
    const std::uint16_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* Y,
    std::uint8_t* scratch_x_fp8,
    std::uint8_t* scratch_x_sf,
    int M,
    int N,
    int K,
    std::uint32_t dtype,
    int wht_block,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    wht_quantize_bf16_to_mxfp8(X, scratch_x_fp8, scratch_x_sf, M, K, wht_block, stream);
    const bool is_hq3 = (dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
    const std::size_t bhi_bytes = is_hq3 ? (128u * 32u) : 0u;
    if (M > 32) {
        const dim3 grid(div_up_fp8(N, 128), div_up_fp8(M, 64), 1);
        const std::size_t smem = static_cast<std::size_t>(2 * (64 * 64 + 128 * 64 + 128 * 64 + bhi_bytes + 64 * 2 + 128 * 2));
        if (!is_hq3) {
            ensure_dynamic_smem(gemm_hq_fp8_tc_kernel<false, 64>, smem);
            gemm_hq_fp8_tc_kernel<false, 64><<<grid, 256, smem, stream>>>(scratch_x_fp8, scratch_x_sf, W_data, nullptr, W_scales, tensor_scale, Y, M, N, K);
        } else {
            ensure_dynamic_smem(gemm_hq_fp8_tc_kernel<true, 64>, smem);
            gemm_hq_fp8_tc_kernel<true, 64><<<grid, 256, smem, stream>>>(scratch_x_fp8, scratch_x_sf, W_data, W_aux, W_scales, tensor_scale, Y, M, N, K);
        }
    } else {
        const dim3 grid(div_up_fp8(N, 128), div_up_fp8(M, 32), 1);
        const std::size_t smem = static_cast<std::size_t>(2 * (32 * 64 + 128 * 64 + 128 * 64 + bhi_bytes + 32 * 2 + 128 * 2));
        if (!is_hq3) {
            ensure_dynamic_smem(gemm_hq_fp8_tc_kernel<false, 32>, smem);
            gemm_hq_fp8_tc_kernel<false, 32><<<grid, 256, smem, stream>>>(scratch_x_fp8, scratch_x_sf, W_data, nullptr, W_scales, tensor_scale, Y, M, N, K);
        } else {
            ensure_dynamic_smem(gemm_hq_fp8_tc_kernel<true, 32>, smem);
            gemm_hq_fp8_tc_kernel<true, 32><<<grid, 256, smem, stream>>>(scratch_x_fp8, scratch_x_sf, W_data, W_aux, W_scales, tensor_scale, Y, M, N, K);
        }
    }
}

}  // namespace qwen4::q4sm
