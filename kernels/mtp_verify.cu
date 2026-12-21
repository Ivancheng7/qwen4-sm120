#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/fusion.cuh"
#include "qwen4_sm120/moe_system.cuh"
#include "qwen4_sm120/mtp_verify.cuh"
#include "qwen4_sm120/sequence.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace qwen4::mtp {
namespace {

// =============================================================================
// Exact Tile Layouts Shared with gemv_lowbit_v5.cu & qwen4_engine.cu
// ZERO weight duplication — 100% P/D layout compatible!
// =============================================================================
constexpr int kTileRows = 4;
constexpr int kTileK    = 256;
constexpr int kStateDim = 128;
constexpr int kQsaD     = qwen4::seq::kQsaHeadDim;  // 256
constexpr unsigned kFullMask = 0xFFFFFFFFu;

struct alignas(16) Nvfp4Tile4x256 {
    uint4 weights[32];
    std::uint32_t scales[16];
};
static_assert(sizeof(Nvfp4Tile4x256) == 576, "Nvfp4Tile4x256 must be 576 bytes");

struct alignas(16) Q2G32Tile4x256 {
    uint2 weights[32];
    std::uint32_t scales[8];
};
static_assert(sizeof(Q2G32Tile4x256) == 288, "Q2G32Tile4x256 must be 288 bytes");

constexpr std::size_t align_up(std::size_t n, std::size_t a) {
    return (n + a - 1u) & ~(a - 1u);
}

// =============================================================================
// sm_120a Native Low-Level PTX Helpers (0 stack / 0 spill / libcudart ONLY)
// =============================================================================
__device__ __forceinline__ float2 bf16x2_u32_to_float2(std::uint32_t bits) {
    __nv_bfloat162 v;
    std::memcpy(&v, &bits, sizeof(v));
    return __bfloat1622float2(v);
}

__device__ __forceinline__ std::uint32_t float2_to_bf16x2_u32(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ uint4 ld_nc_na_u4(const void* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n\t"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return *static_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint2 ld_nc_na_u2(const void* ptr) {
#if defined(__CUDA_ARCH__)
    uint2 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];\n\t"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr));
    return v;
#else
    return *static_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ std::uint32_t ld_nc_na_u32(const void* ptr) {
#if defined(__CUDA_ARCH__)
    std::uint32_t v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];\n\t"
        : "=r"(v)
        : "l"(ptr));
    return v;
#else
    return *static_cast<const std::uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
#if defined(__CUDA_ARCH__)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n\t"
                 : "=f"(v)
                 : "l"(ptr)
                 : "memory");
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void st_cg_f32(float* ptr, float val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cg.f32 [%0], %1;\n\t"
                 :
                 : "l"(ptr), "f"(val)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void decode_e4m3x4_to_half2x2(
    std::uint32_t packed,
    __half2& h0,
    __half2& h1) {
#if defined(__CUDA_ARCH__)
    unsigned int r0, r1;
    asm("{ .reg .b16 lo, hi;\n\t"
        "mov.b32 {lo, hi}, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, lo;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, hi;\n\t}"
        : "=r"(r0), "=r"(r1)
        : "r"(packed));
    std::memcpy(&h0, &r0, sizeof(h0));
    std::memcpy(&h1, &r1, sizeof(h1));
#else
    (void)packed;
    h0 = __float2half2_rn(0.0f);
    h1 = __float2half2_rn(0.0f);
#endif
}

__device__ __forceinline__ void decode_e2m1x8_to_float2x4(
    std::uint32_t packed,
    float2& w0,
    float2& w1,
    float2& w2,
    float2& w3) {
#if defined(__CUDA_ARCH__)
    unsigned int r0, r1, r2, r3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(packed));
    __half2 h0, h1, h2, h3;
    std::memcpy(&h0, &r0, sizeof(h0));
    std::memcpy(&h1, &r1, sizeof(h1));
    std::memcpy(&h2, &r2, sizeof(h2));
    std::memcpy(&h3, &r3, sizeof(h3));
    w0 = __half22float2(h0);
    w1 = __half22float2(h1);
    w2 = __half22float2(h2);
    w3 = __half22float2(h3);
#else
    (void)packed;
    w0 = w1 = w2 = w3 = make_float2(0.0f, 0.0f);
#endif
}

// Zero-I2F IEEE-754 bit-trick decode of 8 x 2-bit symmetric {-3,-1,+1,+3} into {8,10,12,14} = w + 11.0f!
// Exact in FP32 (0x41000000 = 8.0f, bit 21 = 2.0f); dot(w, x) = dot(q_pos, x) - 11.0f * sum(x)!
__device__ __forceinline__ void decode_q2x8_pos_to_float2x4(
    std::uint32_t bits16,
    float2& w0,
    float2& w1,
    float2& w2,
    float2& w3) {
    auto q = [&](int sh) -> float {
        return __uint_as_float(0x41000000u | (((bits16 >> sh) & 3u) << 21));
    };
    w0 = make_float2(q(0),  q(2));
    w1 = make_float2(q(4),  q(6));
    w2 = make_float2(q(8),  q(10));
    w3 = make_float2(q(12), q(14));
}

__device__ __forceinline__ float sum_f2x4(
    const float2& x0, const float2& x1, const float2& x2, const float2& x3) {
    return (x0.x + x0.y) + (x1.x + x1.y) + (x2.x + x2.y) + (x3.x + x3.y);
}

__device__ __forceinline__ float dot_f2x4(
    const float2& w0, const float2& w1, const float2& w2, const float2& w3,
    const float2& x0, const float2& x1, const float2& x2, const float2& x3) {
    float s0 = w0.x * x0.x;
    float s1 = w0.y * x0.y;
    s0 = fmaf(w1.x, x1.x, s0);
    s1 = fmaf(w1.y, x1.y, s1);
    s0 = fmaf(w2.x, x2.x, s0);
    s1 = fmaf(w2.y, x2.y, s1);
    s0 = fmaf(w3.x, x3.x, s0);
    s1 = fmaf(w3.y, x3.y, s1);
    return s0 + s1;
}

__device__ __forceinline__ float dot_f2x4_uint4_bf16(
    const float2& w0, const float2& w1, const float2& w2, const float2& w3,
    uint4 xv) {
    return dot_f2x4(w0, w1, w2, w3,
                    bf16x2_u32_to_float2(xv.x),
                    bf16x2_u32_to_float2(xv.y),
                    bf16x2_u32_to_float2(xv.z),
                    bf16x2_u32_to_float2(xv.w));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, offset));
    }
    return v;
}

__device__ __forceinline__ bool better_pair(float v_a, int id_a, float v_b, int id_b) {
    return (v_a > v_b) || (v_a == v_b && id_a < id_b);
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_xor_sync(kFullMask, val, offset);
        const int other_idx   = __shfl_xor_sync(kFullMask, idx, offset);
        if (better_pair(other_val, other_idx, val, idx)) {
            val = other_val;
            idx = other_idx;
        }
    }
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid_exact_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_fast_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_exact_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_fast_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ unsigned smem_u32(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16_zfill(void* smem_dst, const void* gmem_src, int src_bytes) {
    const unsigned dst = smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n\t"
                 :
                 : "r"(dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n\t" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n\t" : : "n"(N) : "memory");
}

// =============================================================================
// 1. Mini-Batch NVFP4 W4A16 GEMM (Read Nvfp4Tile4x256 ONCE, Compute T=1..4!)
//    - Loads tile.weights[lane] (L1::no_allocate) & tile.scales[lane>>1] ONCE
//    - Decodes each row's E2M1x8 ONCE via cvt.rn.f16x2.e2m1x2
//    - FMAs against x[0..kT-1] into 4*kT FP32 accumulators (12 regs for T=3!)
//    - Zero spills, zero stack frame, 100% P/D compatible with v5c!
// =============================================================================
template <int kT, int kWarpsPerBlock, int kWarpsPerRowGroup>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, (kWarpsPerBlock == 8) ? ((kT <= 3) ? 3 : 2) : ((kWarpsPerBlock == 4) ? 5 : 8))
gemm_nvfp4_w4a16_tn_repacked_kernel(
    const __nv_bfloat16* __restrict__ X,
    const Nvfp4Tile4x256* __restrict__ tiles,
    float tensor_scale,
    __nv_bfloat16* __restrict__ Y,
    int N,
    int K) {
    static_assert(kT >= 1 && kT <= 4, "kT must be in [1, 4]");
    static_assert(kWarpsPerBlock % kWarpsPerRowGroup == 0,
                  "kWarpsPerBlock must be a multiple of kWarpsPerRowGroup");
    constexpr int kRowGroupsPerBlock = kWarpsPerBlock / kWarpsPerRowGroup;

    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int local_rg = warp_id / kWarpsPerRowGroup;
    const int k_warp   = warp_id % kWarpsPerRowGroup;
    const int rg       = static_cast<int>(blockIdx.x) * kRowGroupsPerBlock + local_rg;
    const int row_base = rg * kTileRows;

    if (row_base >= N) {
        return;
    }

    const int num_k_tiles = (K + kTileK - 1) / kTileK;
    const Nvfp4Tile4x256* rg_tiles =
        tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_k_tiles);
    const int scale_idx = lane >> 1;

    float acc[kT][4];
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        acc[t][0] = 0.0f;
        acc[t][1] = 0.0f;
        acc[t][2] = 0.0f;
        acc[t][3] = 0.0f;
    }

    const std::size_t k_stride_u4 = static_cast<std::size_t>(K >> 3);
    const bool k_aligned_256 =
        ((K & 255) == 0) && ((reinterpret_cast<std::uintptr_t>(X) & 15u) == 0u);

    if (k_aligned_256) {
        const uint4* x_vec = reinterpret_cast<const uint4*>(X);

        for (int kt = k_warp; kt < num_k_tiles; kt += kWarpsPerRowGroup) {
            const Nvfp4Tile4x256& tile = rg_tiles[kt];
            // Read weights & scales ONCE per tile (bypass L1 so X[0..kT-1] stay hot in L1!)
            const uint4 w          = ld_nc_na_u4(&tile.weights[lane]);
            const std::uint32_t s4 = ld_nc_na_u32(&tile.scales[scale_idx]);

            // Load & unpack X[0..kT-1] ONCE per tile (4x fewer BF16->FP32 unpacks across 4 rows!)
            float2 xf0[kT], xf1[kT], xf2[kT], xf3[kT];
            const std::size_t x_off = static_cast<std::size_t>(kt) * 32u + static_cast<std::size_t>(lane);
            #pragma unroll
            for (int t = 0; t < kT; ++t) {
                const uint4 xv = x_vec[static_cast<std::size_t>(t) * k_stride_u4 + x_off];
                xf0[t] = bf16x2_u32_to_float2(xv.x);
                xf1[t] = bf16x2_u32_to_float2(xv.y);
                xf2[t] = bf16x2_u32_to_float2(xv.z);
                xf3[t] = bf16x2_u32_to_float2(xv.w);
            }

            // Decode 4 row scales ONCE
            __half2 sh0, sh1;
            decode_e4m3x4_to_half2x2(s4, sh0, sh1);
            const float2 s01 = __half22float2(sh0);
            const float2 s23 = __half22float2(sh1);

            // Row 0: decode E2M1x8 ONCE, FMA across all kT tokens!
            {
                float2 w0, w1, w2, w3;
                decode_e2m1x8_to_float2x4(w.x, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < kT; ++t) {
                    acc[t][0] = fmaf(dot_f2x4(w0, w1, w2, w3, xf0[t], xf1[t], xf2[t], xf3[t]), s01.x, acc[t][0]);
                }
            }
            // Row 1
            {
                float2 w0, w1, w2, w3;
                decode_e2m1x8_to_float2x4(w.y, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < kT; ++t) {
                    acc[t][1] = fmaf(dot_f2x4(w0, w1, w2, w3, xf0[t], xf1[t], xf2[t], xf3[t]), s01.y, acc[t][1]);
                }
            }
            // Row 2
            {
                float2 w0, w1, w2, w3;
                decode_e2m1x8_to_float2x4(w.z, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < kT; ++t) {
                    acc[t][2] = fmaf(dot_f2x4(w0, w1, w2, w3, xf0[t], xf1[t], xf2[t], xf3[t]), s23.x, acc[t][2]);
                }
            }
            // Row 3
            {
                float2 w0, w1, w2, w3;
                decode_e2m1x8_to_float2x4(w.w, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < kT; ++t) {
                    acc[t][3] = fmaf(dot_f2x4(w0, w1, w2, w3, xf0[t], xf1[t], xf2[t], xf3[t]), s23.y, acc[t][3]);
                }
            }
        }
    } else {
        // Tail-safe fallback when K % 256 != 0
        for (int kt = k_warp; kt < num_k_tiles; kt += kWarpsPerRowGroup) {
            const Nvfp4Tile4x256& tile = rg_tiles[kt];
            const uint4 w              = ld_nc_na_u4(&tile.weights[lane]);
            const std::uint32_t s4     = ld_nc_na_u32(&tile.scales[scale_idx]);

            __half2 sh0, sh1;
            decode_e4m3x4_to_half2x2(s4, sh0, sh1);
            const float2 s01 = __half22float2(sh0);
            const float2 s23 = __half22float2(sh1);

            const int k0 = kt * kTileK + lane * 8;
            auto dot_row_tail = [&](std::uint32_t w_word, float sc, int r_idx) {
                float2 w0, w1, w2, w3;
                decode_e2m1x8_to_float2x4(w_word, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < kT; ++t) {
                    const __nv_bfloat16* xt = X + static_cast<std::size_t>(t) * static_cast<std::size_t>(K);
                    auto lx = [&](int idx) -> float {
                        return (idx < K) ? __bfloat162float(xt[idx]) : 0.0f;
                    };
                    const float d = dot_f2x4(
                        w0, w1, w2, w3,
                        make_float2(lx(k0 + 0), lx(k0 + 1)),
                        make_float2(lx(k0 + 2), lx(k0 + 3)),
                        make_float2(lx(k0 + 4), lx(k0 + 5)),
                        make_float2(lx(k0 + 6), lx(k0 + 7)));
                    if (r_idx == 0)      acc[t][0] = fmaf(d, sc, acc[t][0]);
                    else if (r_idx == 1) acc[t][1] = fmaf(d, sc, acc[t][1]);
                    else if (r_idx == 2) acc[t][2] = fmaf(d, sc, acc[t][2]);
                    else                 acc[t][3] = fmaf(d, sc, acc[t][3]);
                }
            };
            dot_row_tail(w.x, s01.x, 0);
            dot_row_tail(w.y, s01.y, 1);
            dot_row_tail(w.z, s23.x, 2);
            dot_row_tail(w.w, s23.y, 3);
        }
    }

    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        acc[t][0] = warp_reduce_sum(acc[t][0]);
        acc[t][1] = warp_reduce_sum(acc[t][1]);
        acc[t][2] = warp_reduce_sum(acc[t][2]);
        acc[t][3] = warp_reduce_sum(acc[t][3]);
    }

    if constexpr (kWarpsPerRowGroup == 1) {
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < kT; ++t) {
                __nv_bfloat16* yt = Y + static_cast<std::size_t>(t) * static_cast<std::size_t>(N) + row_base;
                const float y0 = acc[t][0] * tensor_scale;
                const float y1 = acc[t][1] * tensor_scale;
                const float y2 = acc[t][2] * tensor_scale;
                const float y3 = acc[t][3] * tensor_scale;
                if (row_base + 3 < N && ((reinterpret_cast<std::uintptr_t>(yt) & 7u) == 0u)) {
                    uint2 packed;
                    packed.x = float2_to_bf16x2_u32(y0, y1);
                    packed.y = float2_to_bf16x2_u32(y2, y3);
                    *reinterpret_cast<uint2*>(yt) = packed;
                } else {
                    if (row_base + 0 < N) yt[0] = __float2bfloat16(y0);
                    if (row_base + 1 < N) yt[1] = __float2bfloat16(y1);
                    if (row_base + 2 < N) yt[2] = __float2bfloat16(y2);
                    if (row_base + 3 < N) yt[3] = __float2bfloat16(y3);
                }
            }
        }
    } else {
        __shared__ float smem[kRowGroupsPerBlock][kWarpsPerRowGroup][kT][4];
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < kT; ++t) {
                smem[local_rg][k_warp][t][0] = acc[t][0];
                smem[local_rg][k_warp][t][1] = acc[t][1];
                smem[local_rg][k_warp][t][2] = acc[t][2];
                smem[local_rg][k_warp][t][3] = acc[t][3];
            }
        }
        __syncthreads();

        if (k_warp == 0 && lane < kT * 4) {
            const int t = lane >> 2;
            const int r = lane & 3;
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarpsPerRowGroup; ++w) {
                total += smem[local_rg][w][t][r];
            }
            const int row = row_base + r;
            if (row < N) {
                Y[static_cast<std::size_t>(t) * static_cast<std::size_t>(N) + static_cast<std::size_t>(row)] =
                    __float2bfloat16(total * tensor_scale);
            }
        }
    }
}

template <int kT>
void dispatch_gemm_nvfp4_tn(
    const __nv_bfloat16* X,
    const std::uint8_t* repacked,
    float tensor_scale,
    __nv_bfloat16* Y,
    int N,
    int K,
    cudaStream_t stream) {
    const auto* tiles = reinterpret_cast<const Nvfp4Tile4x256*>(repacked);
    const int num_rg  = qwen4::div_up(N, kTileRows);
    const int num_kt  = qwen4::div_up(K, kTileK);

    // Exact same optimal CTA/warp geometry as v5c (identical FP32 reduction tree -> near 0 diff!)
    if (num_kt >= 16) {
        constexpr int kWarpsPerBlock = 8;
        constexpr int kWarpsPerRG    = 8;
        gemm_nvfp4_w4a16_tn_repacked_kernel<kT, kWarpsPerBlock, kWarpsPerRG>
            <<<num_rg, kWarpsPerBlock * 32, 0, stream>>>(X, tiles, tensor_scale, Y, N, K);
    } else if (num_kt >= 4) {
        constexpr int kWarpsPerBlock = 4;
        constexpr int kWarpsPerRG    = 4;
        gemm_nvfp4_w4a16_tn_repacked_kernel<kT, kWarpsPerBlock, kWarpsPerRG>
            <<<num_rg, kWarpsPerBlock * 32, 0, stream>>>(X, tiles, tensor_scale, Y, N, K);
    } else {
        constexpr int kWarpsPerBlock = 2;
        constexpr int kWarpsPerRG    = 1;
        const int blocks = qwen4::div_up(num_rg, kWarpsPerBlock);
        gemm_nvfp4_w4a16_tn_repacked_kernel<kT, kWarpsPerBlock, kWarpsPerRG>
            <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(X, tiles, tensor_scale, Y, N, K);
    }
    CUDA_CHECK(cudaGetLastError());
}

// =============================================================================
// 2. Register-Resident Multi-Step GDN Decode (Reads 128x128 State ONCE!)
//    - Grid = (H_v=32, D_v/16=8) = 256 CTAs across 36 SMs (7.1 CTAs/SM)
//    - Each lane loads float4 s[4] ONCE, steps t=0..kT-1 strictly in registers,
//      applies optional fused z_gate sigmoid in registers, writes s[4] ONCE!
//    - 3.0x state DRAM bandwidth reduction for T=3!
//    - 0 SMEM, 0 __syncthreads(), 0 spills!
// =============================================================================
template <int kT, bool HasZGate>
__global__ void __launch_bounds__(128, 4)
gdn_decode_tn_fused_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ a_raw,
    const __nv_bfloat16* __restrict__ b_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ z_gate,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* __restrict__ out,
    int H_k,
    int H_v,
    int q_stride,
    int k_stride,
    int v_stride,
    float scale,
    float eps) {
    constexpr int kDvPerWarp = 4;
    constexpr int kNumWarps  = 4;
    constexpr int kBlockDv   = kDvPerWarp * kNumWarps;  // 16

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int h_v    = static_cast<int>(blockIdx.x);
    const int dv_blk = static_cast<int>(blockIdx.y) * kBlockDv;
    const int group  = H_v / H_k;
    const int h_k    = h_v / group;
    const int dv0    = dv_blk + warp * kDvPerWarp;
    const int dk0    = lane * 4;

    const std::int64_t state_head_off = static_cast<std::int64_t>(h_v) * (kStateDim * kStateDim);
    const float* s_in_base            = state_in + state_head_off;
    float* s_out_base                 = state_out + state_head_off;

    // 1. Read 4 rows x 4 dk = 16 FP32 state elements ONCE into registers!
    float4 s[kDvPerWarp];
    #pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        s[r] = *reinterpret_cast<const float4*>(s_in_base + (dv0 + r) * kStateDim + dk0);
    }

    // Hoist per-head constants out of the token loop
    const float neg_exp_A = -expf(A_log[h_v]);
    const float dt_b      = dt_bias[h_v];

    // 2. Sequential register-resident scan over t = 0 .. kT - 1 (ZERO DRAM state I/O!)
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        const std::int64_t q_off = static_cast<std::int64_t>(t) * q_stride + static_cast<std::int64_t>(h_k) * kStateDim + dk0;
        const std::int64_t k_off = static_cast<std::int64_t>(t) * k_stride + static_cast<std::int64_t>(h_k) * kStateDim + dk0;

        const uint2 k_pack = *reinterpret_cast<const uint2*>(k + k_off);
        const uint2 q_pack = *reinterpret_cast<const uint2*>(q + q_off);
        const float2 k01   = bf16x2_u32_to_float2(k_pack.x);
        const float2 k23   = bf16x2_u32_to_float2(k_pack.y);
        const float2 q01   = bf16x2_u32_to_float2(q_pack.x);
        const float2 q23   = bf16x2_u32_to_float2(q_pack.y);

        float kr0 = k01.x, kr1 = k01.y, kr2 = k23.x, kr3 = k23.y;
        float qr0 = q01.x, qr1 = q01.y, qr2 = q23.x, qr3 = q23.y;

        const float k_ss  = warp_reduce_sum(kr0 * kr0 + kr1 * kr1 + kr2 * kr2 + kr3 * kr3);
        const float k_inv = rsqrtf(k_ss + eps);
        kr0 *= k_inv; kr1 *= k_inv; kr2 *= k_inv; kr3 *= k_inv;

        const float q_ss  = warp_reduce_sum(qr0 * qr0 + qr1 * qr1 + qr2 * qr2 + qr3 * qr3);
        const float q_inv = rsqrtf(q_ss + eps) * scale;
        qr0 *= q_inv; qr1 *= q_inv; qr2 *= q_inv; qr3 *= q_inv;

        const std::int64_t gate_off = static_cast<std::int64_t>(t) * H_v + h_v;
        const float a_f             = __bfloat162float(a_raw[gate_off]);
        const float b_f             = __bfloat162float(b_raw[gate_off]);
        const float g_val           = neg_exp_A * softplus_f32(a_f + dt_b);
        const float alpha           = expf(g_val);
        const float beta_val        = sigmoid_exact_f32(b_f);

        const std::int64_t v_off = static_cast<std::int64_t>(t) * v_stride + static_cast<std::int64_t>(h_v) * kStateDim + dv0;
        const uint2 v_pack       = *reinterpret_cast<const uint2*>(v + v_off);
        const float2 v01         = bf16x2_u32_to_float2(v_pack.x);
        const float2 v23         = bf16x2_u32_to_float2(v_pack.y);
        const float v_reg[4]     = {v01.x, v01.y, v23.x, v23.y};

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

            float sq   = fmaf(s[r].x, qr0, fmaf(s[r].y, qr1, fmaf(s[r].z, qr2, s[r].w * qr3)));
            out_reg[r] = warp_reduce_sum(sq);
        }

        if (lane == 0) {
            const std::int64_t out_off =
                (static_cast<std::int64_t>(t) * H_v + h_v) * kStateDim + dv0;
            if constexpr (HasZGate) {
                const uint2 z_pack = *reinterpret_cast<const uint2*>(z_gate + out_off);
                const float2 z01   = bf16x2_u32_to_float2(z_pack.x);
                const float2 z23   = bf16x2_u32_to_float2(z_pack.y);
                // Match engine_sigmoid_gate_bf16 exact rounding: BF16(out) * sigmoid(BF16(z))
                out_reg[0] = __bfloat162float(__float2bfloat16_rn(out_reg[0])) * sigmoid_fast_f32(z01.x);
                out_reg[1] = __bfloat162float(__float2bfloat16_rn(out_reg[1])) * sigmoid_fast_f32(z01.y);
                out_reg[2] = __bfloat162float(__float2bfloat16_rn(out_reg[2])) * sigmoid_fast_f32(z23.x);
                out_reg[3] = __bfloat162float(__float2bfloat16_rn(out_reg[3])) * sigmoid_fast_f32(z23.y);
            }
            uint2 o_pack;
            o_pack.x = float2_to_bf16x2_u32(out_reg[0], out_reg[1]);
            o_pack.y = float2_to_bf16x2_u32(out_reg[2], out_reg[3]);
            *reinterpret_cast<uint2*>(out + out_off) = o_pack;
        }
    }

    // 3. Write final state ONCE back to global memory!
    #pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        *reinterpret_cast<float4*>(s_out_base + (dv0 + r) * kStateDim + dk0) = s[r];
    }
}

// Multi-step Causal Short Conv1D (W = 4) + SiLU on 4-slot ring buffer
template <int kT>
__global__ void __launch_bounds__(128, 4)
gdn_conv1d_tn_ring_kernel(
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

    const std::int64_t C64 = static_cast<std::int64_t>(C);
    uint4 x0_u = *reinterpret_cast<const uint4*>(conv_state + static_cast<std::int64_t>((ring_pos + 1) & 3) * C64 + c);
    uint4 x1_u = *reinterpret_cast<const uint4*>(conv_state + static_cast<std::int64_t>((ring_pos + 2) & 3) * C64 + c);
    uint4 x2_u = *reinterpret_cast<const uint4*>(conv_state + static_cast<std::int64_t>((ring_pos + 3) & 3) * C64 + c);

    const uint4 w0_u = *reinterpret_cast<const uint4*>(weight + 0 * C64 + c);
    const uint4 w1_u = *reinterpret_cast<const uint4*>(weight + 1 * C64 + c);
    const uint4 w2_u = *reinterpret_cast<const uint4*>(weight + 2 * C64 + c);
    const uint4 w3_u = *reinterpret_cast<const uint4*>(weight + 3 * C64 + c);
    const uint4 b_u  = (bias != nullptr) ? *reinterpret_cast<const uint4*>(bias + c) : make_uint4(0, 0, 0, 0);

    auto eval_pair = [&](unsigned ux0, unsigned ux1, unsigned ux2, unsigned ux3,
                         unsigned uw0, unsigned uw1, unsigned uw2, unsigned uw3,
                         unsigned ub) -> unsigned {
        const float2 fx0 = bf16x2_u32_to_float2(ux0);
        const float2 fx1 = bf16x2_u32_to_float2(ux1);
        const float2 fx2 = bf16x2_u32_to_float2(ux2);
        const float2 fx3 = bf16x2_u32_to_float2(ux3);
        const float2 fw0 = bf16x2_u32_to_float2(uw0);
        const float2 fw1 = bf16x2_u32_to_float2(uw1);
        const float2 fw2 = bf16x2_u32_to_float2(uw2);
        const float2 fw3 = bf16x2_u32_to_float2(uw3);
        const float2 fb  = (bias != nullptr) ? bf16x2_u32_to_float2(ub) : make_float2(0.0f, 0.0f);

        const float a0 = fmaf(fw3.x, fx3.x, fmaf(fw2.x, fx2.x, fmaf(fw1.x, fx1.x, fmaf(fw0.x, fx0.x, fb.x))));
        const float a1 = fmaf(fw3.y, fx3.y, fmaf(fw2.y, fx2.y, fmaf(fw1.y, fx1.y, fmaf(fw0.y, fx0.y, fb.y))));
        return float2_to_bf16x2_u32(silu_exact_f32(a0), silu_exact_f32(a1));
    };

    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        const uint4 x3_u = *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * C64 + c);
        const int slot   = (ring_pos + t) & 3;
        *reinterpret_cast<uint4*>(conv_state + static_cast<std::int64_t>(slot) * C64 + c) = x3_u;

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

// Fused W_a + W_b BF16 projection for T tokens (64 CTAs x 4 warps in-CTA Split-K)
// Feeds all 36 SMs and reads W_a[32,2048] & W_b[32,2048] ONCE for all kT tokens!
template <int kT>
__global__ void __launch_bounds__(128, 4)
gdn_wa_wb_tn_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_a,
    const __nv_bfloat16* __restrict__ W_b,
    __nv_bfloat16* __restrict__ out_a,
    __nv_bfloat16* __restrict__ out_b) {
    constexpr int kWarps = 4;
    constexpr int kVecK  = 2048 / 8;  // 256 uint4s

    const int row_id  = static_cast<int>(blockIdx.x);  // 0..31 -> W_a, 32..63 -> W_b
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const bool is_b   = (row_id >= 32);
    const int local_r = is_b ? (row_id - 32) : row_id;

    const uint4* w_row = reinterpret_cast<const uint4*>(
        (is_b ? W_b : W_a) + static_cast<std::size_t>(local_r) * 2048u);
    const uint4* x_vec = reinterpret_cast<const uint4*>(X);

    float acc[kT];
    #pragma unroll
    for (int t = 0; t < kT; ++t) acc[t] = 0.0f;

    const int k_begin = warp_id * (kVecK / kWarps);
    const int k_end   = k_begin + (kVecK / kWarps);
    for (int idx = k_begin + lane; idx < k_end; idx += 32) {
        const uint4 wv  = ld_nc_na_u4(&w_row[idx]);
        const float2 w0 = bf16x2_u32_to_float2(wv.x);
        const float2 w1 = bf16x2_u32_to_float2(wv.y);
        const float2 w2 = bf16x2_u32_to_float2(wv.z);
        const float2 w3 = bf16x2_u32_to_float2(wv.w);
        #pragma unroll
        for (int t = 0; t < kT; ++t) {
            const uint4 xv = x_vec[static_cast<std::size_t>(t) * kVecK + static_cast<std::size_t>(idx)];
            acc[t] += dot_f2x4_uint4_bf16(w0, w1, w2, w3, xv);
        }
    }

    __shared__ float smem[kWarps][kT];
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0) smem[warp_id][t] = s;
    }
    __syncthreads();

    if (warp_id == 0 && lane < kT) {
        const int t = lane;
        const float tot = smem[0][t] + smem[1][t] + smem[2][t] + smem[3][t];
        __nv_bfloat16* dst = is_b ? out_b : out_a;
        dst[static_cast<std::size_t>(t) * 32u + static_cast<std::size_t>(local_r)] = __float2bfloat16(tot);
    }
}

// =============================================================================
// 3. Fused T=3 QSA Causal KV Append & Sparse Attention Verification
//    Reads KV cache ONCE for all 3 speculative query tokens with exact causal mask!
// =============================================================================
__global__ void __launch_bounds__(128, 4)
qsa_kv_append_tn_kernel(
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int T,
    int pos,
    int vecs_per_tok) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int total = T * vecs_per_tok;
    if (idx >= total) return;

    const int t = idx / vecs_per_tok;
    const int v = idx - t * vecs_per_tok;
    const std::size_t dst_off = static_cast<std::size_t>(pos + t) * static_cast<std::size_t>(vecs_per_tok) + static_cast<std::size_t>(v);
    reinterpret_cast<uint4*>(k_cache)[dst_off] = reinterpret_cast<const uint4*>(k_new)[idx];
    reinterpret_cast<uint4*>(v_cache)[dst_off] = reinterpret_cast<const uint4*>(v_new)[idx];
}

struct QsaVerifyT3Workspace {
    float* partial_o;  // [3, H_q, split_k, D]
    float* partial_m;  // [3, H_q, split_k]
    float* partial_l;  // [3, H_q, split_k]
    std::size_t total_bytes;
};

inline QsaVerifyT3Workspace slice_qsa_verify_ws(void* base, int H_q, int D, int split_k) {
    const std::size_t o_bytes  = align_up(3u * static_cast<std::size_t>(H_q) * split_k * D * sizeof(float), 256u);
    const std::size_t ml_bytes = align_up(3u * static_cast<std::size_t>(H_q) * split_k * sizeof(float), 256u);
    auto* ptr = static_cast<std::uint8_t*>(base);
    QsaVerifyT3Workspace ws{};
    std::size_t off = 0;
    ws.partial_o = reinterpret_cast<float*>(ptr + off); off += o_bytes;
    ws.partial_m = reinterpret_cast<float*>(ptr + off); off += ml_bytes;
    ws.partial_l = reinterpret_cast<float*>(ptr + off); off += ml_bytes;
    ws.total_bytes = off;
    return ws;
}

struct alignas(256) QsaVerifyT3Shared {
    __nv_bfloat16 k_buf[2][16 * kQsaD];  // 16 KB
    __nv_bfloat16 v_buf[2][16 * kQsaD];  // 16 KB
    int tok_pos[2][16];                  // 128 B (-1 if invalid, else actual KV token pos)
};

template <bool DirectOut>
__global__ void __launch_bounds__(256, 2)
qsa_sparse_verify_t3_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ top_groups,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ direct_out,
    int num_selected_groups,
    int seq_pos,
    int H_q,
    int H_kv,
    int split_k,
    float scale) {
    extern __shared__ __align__(256) unsigned char smem_raw[];
    QsaVerifyT3Shared& sm = *reinterpret_cast<QsaVerifyT3Shared*>(smem_raw);

    const int tid      = static_cast<int>(threadIdx.x);
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int h_kv     = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int gqa_grp  = H_q / H_kv;
    const int h_q      = h_kv * gqa_grp + warp;
    const int col      = lane * 8;
    const int kv_max   = seq_pos + 3;  // max valid len for t=2 is seq_pos + 3

    // Load all 3 query tokens for this warp's query head into registers (24 FP32 regs)
    float q_reg[3][8];
    if (warp < gqa_grp) {
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            const std::int64_t q_off = (static_cast<std::int64_t>(t) * H_q + h_q) * kQsaD + col;
            const uint4 q_u = *reinterpret_cast<const uint4*>(q + q_off);
            const float2 f0 = bf16x2_u32_to_float2(q_u.x);
            const float2 f1 = bf16x2_u32_to_float2(q_u.y);
            const float2 f2 = bf16x2_u32_to_float2(q_u.z);
            const float2 f3 = bf16x2_u32_to_float2(q_u.w);
            q_reg[t][0] = f0.x * scale; q_reg[t][1] = f0.y * scale;
            q_reg[t][2] = f1.x * scale; q_reg[t][3] = f1.y * scale;
            q_reg[t][4] = f2.x * scale; q_reg[t][5] = f2.y * scale;
            q_reg[t][6] = f3.x * scale; q_reg[t][7] = f3.y * scale;
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) q_reg[t][i] = 0.0f;
        }
    }

    float o_reg[3][8];
    float m_i[3];
    float l_i[3];
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_reg[t][i] = 0.0f;
        m_i[t] = -1.0e30f;
        l_i[t] = 0.0f;
    }

    const int g_begin   = (num_selected_groups * split_id) / split_k;
    const int g_end     = (num_selected_groups * (split_id + 1)) / split_k;
    const int num_tiles = (g_end - g_begin + 3) >> 2;

    auto issue_tile = [&](int tile_idx, int stage) {
        const int g_start = g_begin + tile_idx * 4;
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int vec_id  = tid + iter * 256;
            const int t_local = vec_id >> 5;
            const int v_col   = (vec_id & 31) << 3;
            const int g_idx   = g_start + (t_local >> 2);
            const int sub     = t_local & 3;
            int tok           = kv_max;
            if (g_idx < g_end) {
                const int grp = (top_groups != nullptr) ? top_groups[g_idx] : g_idx;
                tok           = grp * 4 + sub;
            }
            const bool valid  = (tok < kv_max);
            const int safe_t  = valid ? tok : 0;
            const std::int64_t kv_off =
                (static_cast<std::int64_t>(safe_t) * H_kv + h_kv) * kQsaD + v_col;
            cp_async_16_zfill(sm.k_buf[stage] + t_local * kQsaD + v_col, k_cache + kv_off, valid ? 16 : 0);
            cp_async_16_zfill(sm.v_buf[stage] + t_local * kQsaD + v_col, v_cache + kv_off, valid ? 16 : 0);
            if (v_col == 0) {
                sm.tok_pos[stage][t_local] = valid ? tok : -1;
            }
        }
    };

    if (num_tiles > 0) {
        issue_tile(0, 0);
        cp_async_commit();
    }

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
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const int j0 = grp * 4 + 0;
                const int j1 = grp * 4 + 1;
                const int j2 = grp * 4 + 2;
                const int j3 = grp * 4 + 3;
                const int pos0 = sm.tok_pos[st][j0];
                const int pos1 = sm.tok_pos[st][j1];
                const int pos2 = sm.tok_pos[st][j2];
                const int pos3 = sm.tok_pos[st][j3];
                if ((pos0 < 0) && (pos1 < 0) && (pos2 < 0) && (pos3 < 0)) continue;

                // Load K[j0..j3] ONCE from SMEM and score ALL 3 query tokens!
                float s_val[3][4];
                auto score_k_row = [&](int j_local, int kv_pos, int slot) {
                    if (kv_pos < 0) {
                        #pragma unroll
                        for (int t = 0; t < 3; ++t) s_val[t][slot] = -1.0e30f;
                        return;
                    }
                    const uint4 ku  = *reinterpret_cast<const uint4*>(sm.k_buf[st] + j_local * kQsaD + col);
                    const float2 f0 = bf16x2_u32_to_float2(ku.x);
                    const float2 f1 = bf16x2_u32_to_float2(ku.y);
                    const float2 f2 = bf16x2_u32_to_float2(ku.z);
                    const float2 f3 = bf16x2_u32_to_float2(ku.w);
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        if (kv_pos <= seq_pos + t) {
                            float d = fmaf(q_reg[t][0], f0.x, fmaf(q_reg[t][1], f0.y,
                                      fmaf(q_reg[t][2], f1.x, fmaf(q_reg[t][3], f1.y,
                                      fmaf(q_reg[t][4], f2.x, fmaf(q_reg[t][5], f2.y,
                                      fmaf(q_reg[t][6], f3.x, q_reg[t][7] * f3.y)))))));
                            s_val[t][slot] = warp_reduce_sum(d);
                        } else {
                            s_val[t][slot] = -1.0e30f;
                        }
                    }
                };
                score_k_row(j0, pos0, 0);
                score_k_row(j1, pos1, 1);
                score_k_row(j2, pos2, 2);
                score_k_row(j3, pos3, 3);

                float p_val[3][4];
                #pragma unroll
                for (int t = 0; t < 3; ++t) {
                    const int v0 = (pos0 >= 0 && pos0 <= seq_pos + t);
                    const int v1 = (pos1 >= 0 && pos1 <= seq_pos + t);
                    const int v2 = (pos2 >= 0 && pos2 <= seq_pos + t);
                    const int v3 = (pos3 >= 0 && pos3 <= seq_pos + t);
                    if ((v0 | v1 | v2 | v3) == 0) {
                        p_val[t][0] = p_val[t][1] = p_val[t][2] = p_val[t][3] = 0.0f;
                        continue;
                    }
                    const float m_blk = fmaxf(fmaxf(s_val[t][0], s_val[t][1]), fmaxf(s_val[t][2], s_val[t][3]));
                    const float m_new = fmaxf(m_i[t], m_blk);
                    const float alpha = (l_i[t] == 0.0f) ? 0.0f : expf(m_i[t] - m_new);
                    p_val[t][0] = v0 ? expf(s_val[t][0] - m_new) : 0.0f;
                    p_val[t][1] = v1 ? expf(s_val[t][1] - m_new) : 0.0f;
                    p_val[t][2] = v2 ? expf(s_val[t][2] - m_new) : 0.0f;
                    p_val[t][3] = v3 ? expf(s_val[t][3] - m_new) : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_reg[t][i] *= alpha;
                    l_i[t] = l_i[t] * alpha + (p_val[t][0] + p_val[t][1] + p_val[t][2] + p_val[t][3]);
                    m_i[t] = m_new;
                }

                // Load V[j0..j3] ONCE from SMEM and accumulate into ALL 3 query tokens!
                auto acc_v_row = [&](int j_local, int kv_pos, int slot) {
                    if (kv_pos < 0) return;
                    const uint4 vu  = *reinterpret_cast<const uint4*>(sm.v_buf[st] + j_local * kQsaD + col);
                    const float2 f0 = bf16x2_u32_to_float2(vu.x);
                    const float2 f1 = bf16x2_u32_to_float2(vu.y);
                    const float2 f2 = bf16x2_u32_to_float2(vu.z);
                    const float2 f3 = bf16x2_u32_to_float2(vu.w);
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        const float p = p_val[t][slot];
                        o_reg[t][0] = fmaf(p, f0.x, o_reg[t][0]);
                        o_reg[t][1] = fmaf(p, f0.y, o_reg[t][1]);
                        o_reg[t][2] = fmaf(p, f1.x, o_reg[t][2]);
                        o_reg[t][3] = fmaf(p, f1.y, o_reg[t][3]);
                        o_reg[t][4] = fmaf(p, f2.x, o_reg[t][4]);
                        o_reg[t][5] = fmaf(p, f2.y, o_reg[t][5]);
                        o_reg[t][6] = fmaf(p, f3.x, o_reg[t][6]);
                        o_reg[t][7] = fmaf(p, f3.y, o_reg[t][7]);
                    }
                };
                acc_v_row(j0, pos0, 0);
                acc_v_row(j1, pos1, 1);
                acc_v_row(j2, pos2, 2);
                acc_v_row(j3, pos3, 3);
            }
        }
        __syncthreads();
    }

    if (warp < gqa_grp) {
        if constexpr (DirectOut) {
            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                const float inv_l = (l_i[t] > 0.0f) ? (1.0f / l_i[t]) : 0.0f;
                uint4 o_u;
                o_u.x = float2_to_bf16x2_u32(o_reg[t][0] * inv_l, o_reg[t][1] * inv_l);
                o_u.y = float2_to_bf16x2_u32(o_reg[t][2] * inv_l, o_reg[t][3] * inv_l);
                o_u.z = float2_to_bf16x2_u32(o_reg[t][4] * inv_l, o_reg[t][5] * inv_l);
                o_u.w = float2_to_bf16x2_u32(o_reg[t][6] * inv_l, o_reg[t][7] * inv_l);
                const std::int64_t out_off = (static_cast<std::int64_t>(t) * H_q + h_q) * kQsaD + col;
                *reinterpret_cast<uint4*>(direct_out + out_off) = o_u;
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                const std::int64_t ml_idx = (static_cast<std::int64_t>(t) * H_q + h_q) * split_k + split_id;
                if (lane == 0) {
                    partial_m[ml_idx] = m_i[t];
                    partial_l[ml_idx] = l_i[t];
                }
                float* po_dst = partial_o + ml_idx * kQsaD + col;
                *reinterpret_cast<float4*>(po_dst + 0) = make_float4(o_reg[t][0], o_reg[t][1], o_reg[t][2], o_reg[t][3]);
                *reinterpret_cast<float4*>(po_dst + 4) = make_float4(o_reg[t][4], o_reg[t][5], o_reg[t][6], o_reg[t][7]);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
qsa_sparse_verify_t3_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out,
    int H_q,
    int split_k) {
    constexpr int kMaxSplits = 64;
    __shared__ float sm_m[kMaxSplits];
    __shared__ float sm_l[kMaxSplits];
    __shared__ float sm_w[kMaxSplits];
    __shared__ float sm_inv_l;

    const int h_q = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(threadIdx.x);

    const std::int64_t base_ml = (static_cast<std::int64_t>(t) * H_q + h_q) * split_k;
    if (d < split_k) {
        sm_m[d] = partial_m[base_ml + d];
        sm_l[d] = partial_l[base_ml + d];
    }
    __syncthreads();

    if (d == 0) {
        float m_max = -1.0e30f;
        for (int s = 0; s < split_k; ++s) {
            if (sm_l[s] > 0.0f) m_max = fmaxf(m_max, sm_m[s]);
        }
        float l_sum = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            const float w = (sm_l[s] > 0.0f) ? expf(sm_m[s] - m_max) : 0.0f;
            sm_w[s]       = w;
            l_sum += sm_l[s] * w;
        }
        sm_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        const float w = sm_w[s];
        if (w > 0.0f) {
            acc = fmaf(w, partial_o[(base_ml + s) * kQsaD + d], acc);
        }
    }
    out[(static_cast<std::int64_t>(t) * H_q + h_q) * kQsaD + d] = __float2bfloat16_rn(acc * sm_inv_l);
}

// =============================================================================
// 4. Fused T=3 HC + RMSNorm & Post-Attn Inject + Pre-MoE Mix (Shared H_res/H_pre)
//    3 CTAs (1 CTA per token, 256 threads) — ZERO broadcast launch, bit-exact!
// =============================================================================
__global__ void __launch_bounds__(256, 2)
hc_rmsnorm_mix_t3_shared_h_kernel(
    const __nv_bfloat16* __restrict__ R_in,   // [3, 4, 2048]
    const __nv_bfloat16* __restrict__ gamma,  // [4, 2048]
    const float* __restrict__ H_res,          // [4, 4]
    const float* __restrict__ H_pre,          // [4]
    __nv_bfloat16* __restrict__ R_out,        // [3, 4, 2048]
    __nv_bfloat16* __restrict__ x_out,        // [3, 2048]
    float eps) {
    constexpr int kH = 2048;
    constexpr int kVecH = kH / 8;  // 256 uint4s = 1 uint4 per thread!

    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_hres[16];
    __shared__ float sm_hpre[4];
    __shared__ float sm_ss[4][8];
    __shared__ float sm_inv[4];

    if (tid < 16) sm_hres[tid] = H_res[tid];
    if (tid < 4)  sm_hpre[tid] = H_pre[tid];

    const uint4* R_in_t  = reinterpret_cast<const uint4*>(R_in  + static_cast<std::size_t>(t) * 4u * kH);
    const uint4* gamma_v = reinterpret_cast<const uint4*>(gamma);

    uint4 rv[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        rv[s] = R_in_t[s * kVecH + tid];
        const float2 f0 = bf16x2_u32_to_float2(rv[s].x);
        const float2 f1 = bf16x2_u32_to_float2(rv[s].y);
        const float2 f2 = bf16x2_u32_to_float2(rv[s].z);
        const float2 f3 = bf16x2_u32_to_float2(rv[s].w);
        float ss = f0.x * f0.x;
        ss = fmaf(f0.y, f0.y, ss);
        ss = fmaf(f1.x, f1.x, ss);
        ss = fmaf(f1.y, f1.y, ss);
        ss = fmaf(f2.x, f2.x, ss);
        ss = fmaf(f2.y, f2.y, ss);
        ss = fmaf(f3.x, f3.x, ss);
        ss = fmaf(f3.y, f3.y, ss);
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm_ss[s][warp] = ss;
    }
    __syncthreads();

    if (tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_ss[tid][w];
        sm_inv[tid] = rsqrtf(tot * (1.0f / static_cast<float>(kH)) + eps);
    }
    __syncthreads();

    uint4 gv[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) gv[s] = gamma_v[s * kVecH + tid];

    const float inv0 = sm_inv[0], inv1 = sm_inv[1], inv2 = sm_inv[2], inv3 = sm_inv[3];
    const float hp0 = sm_hpre[0], hp1 = sm_hpre[1], hp2 = sm_hpre[2], hp3 = sm_hpre[3];

    auto mix_pair = [&](std::uint32_t r0, std::uint32_t r1, std::uint32_t r2, std::uint32_t r3,
                        std::uint32_t g0, std::uint32_t g1, std::uint32_t g2, std::uint32_t g3,
                        std::uint32_t& o0, std::uint32_t& o1, std::uint32_t& o2, std::uint32_t& o3,
                        std::uint32_t& ox) {
        const float2 rf0 = bf16x2_u32_to_float2(r0), gf0 = bf16x2_u32_to_float2(g0);
        const float2 rf1 = bf16x2_u32_to_float2(r1), gf1 = bf16x2_u32_to_float2(g1);
        const float2 rf2 = bf16x2_u32_to_float2(r2), gf2 = bf16x2_u32_to_float2(g2);
        const float2 rf3 = bf16x2_u32_to_float2(r3), gf3 = bf16x2_u32_to_float2(g3);
        const float n0x = (rf0.x * inv0) * gf0.x, n0y = (rf0.y * inv0) * gf0.y;
        const float n1x = (rf1.x * inv1) * gf1.x, n1y = (rf1.y * inv1) * gf1.y;
        const float n2x = (rf2.x * inv2) * gf2.x, n2y = (rf2.y * inv2) * gf2.y;
        const float n3x = (rf3.x * inv3) * gf3.x, n3y = (rf3.y * inv3) * gf3.y;

        ox = float2_to_bf16x2_u32(
            fmaf(hp3, n3x, fmaf(hp2, n2x, fmaf(hp1, n1x, hp0 * n0x))),
            fmaf(hp3, n3y, fmaf(hp2, n2y, fmaf(hp1, n1y, hp0 * n0y))));

        auto row_mix = [&](int sp) -> std::uint32_t {
            const float a = sm_hres[sp * 4 + 0], b = sm_hres[sp * 4 + 1];
            const float c = sm_hres[sp * 4 + 2], d = sm_hres[sp * 4 + 3];
            return float2_to_bf16x2_u32(
                fmaf(d, n3x, fmaf(c, n2x, fmaf(b, n1x, a * n0x))),
                fmaf(d, n3y, fmaf(c, n2y, fmaf(b, n1y, a * n0y))));
        };
        o0 = row_mix(0); o1 = row_mix(1); o2 = row_mix(2); o3 = row_mix(3);
    };

    uint4 ro0, ro1, ro2, ro3, xo;
    mix_pair(rv[0].x, rv[1].x, rv[2].x, rv[3].x, gv[0].x, gv[1].x, gv[2].x, gv[3].x, ro0.x, ro1.x, ro2.x, ro3.x, xo.x);
    mix_pair(rv[0].y, rv[1].y, rv[2].y, rv[3].y, gv[0].y, gv[1].y, gv[2].y, gv[3].y, ro0.y, ro1.y, ro2.y, ro3.y, xo.y);
    mix_pair(rv[0].z, rv[1].z, rv[2].z, rv[3].z, gv[0].z, gv[1].z, gv[2].z, gv[3].z, ro0.z, ro1.z, ro2.z, ro3.z, xo.z);
    mix_pair(rv[0].w, rv[1].w, rv[2].w, rv[3].w, gv[0].w, gv[1].w, gv[2].w, gv[3].w, ro0.w, ro1.w, ro2.w, ro3.w, xo.w);

    uint4* R_out_t = reinterpret_cast<uint4*>(R_out + static_cast<std::size_t>(t) * 4u * kH);
    uint4* x_out_t = reinterpret_cast<uint4*>(x_out + static_cast<std::size_t>(t) * kH);
    R_out_t[0 * kVecH + tid] = ro0;
    R_out_t[1 * kVecH + tid] = ro1;
    R_out_t[2 * kVecH + tid] = ro2;
    R_out_t[3 * kVecH + tid] = ro3;
    x_out_t[tid]             = xo;
}

__global__ void __launch_bounds__(256, 2)
hc_inject_rmsnorm_mix_t3_shared_h_kernel(
    const __nv_bfloat16* __restrict__ R_in,        // [3, 4, 2048]
    const __nv_bfloat16* __restrict__ branch_out,  // [3, 2048]
    const float* __restrict__ H_post_prev,         // [4]
    const __nv_bfloat16* __restrict__ gamma_next,  // [4, 2048]
    const float* __restrict__ H_res_next,          // [4, 4]
    const float* __restrict__ H_pre_next,          // [4]
    __nv_bfloat16* __restrict__ R_out,             // [3, 4, 2048]
    __nv_bfloat16* __restrict__ x_out,             // [3, 2048]
    float eps) {
    constexpr int kH    = 2048;
    constexpr int kVecH = kH / 8;

    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_hres[16];
    __shared__ float sm_hpre[4];
    __shared__ float sm_ss[4][8];
    __shared__ float sm_inv[4];

    if (tid < 16) sm_hres[tid] = H_res_next[tid];
    if (tid < 4)  sm_hpre[tid] = H_pre_next[tid];

    const float ps[4] = {H_post_prev[0], H_post_prev[1], H_post_prev[2], H_post_prev[3]};
    const uint4 yv    = reinterpret_cast<const uint4*>(branch_out + static_cast<std::size_t>(t) * kH)[tid];
    const float2 yf0  = bf16x2_u32_to_float2(yv.x);
    const float2 yf1  = bf16x2_u32_to_float2(yv.y);
    const float2 yf2  = bf16x2_u32_to_float2(yv.z);
    const float2 yf3  = bf16x2_u32_to_float2(yv.w);

    const uint4* R_in_t  = reinterpret_cast<const uint4*>(R_in + static_cast<std::size_t>(t) * 4u * kH);
    const uint4* gamma_v = reinterpret_cast<const uint4*>(gamma_next);

    uint4 rv[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint4 r_orig = R_in_t[s * kVecH + tid];
        const float2 r0 = bf16x2_u32_to_float2(r_orig.x);
        const float2 r1 = bf16x2_u32_to_float2(r_orig.y);
        const float2 r2 = bf16x2_u32_to_float2(r_orig.z);
        const float2 r3 = bf16x2_u32_to_float2(r_orig.w);
        const float sc  = ps[s];

        uint4 inj;
        inj.x = float2_to_bf16x2_u32(fmaf(sc, yf0.x, r0.x), fmaf(sc, yf0.y, r0.y));
        inj.y = float2_to_bf16x2_u32(fmaf(sc, yf1.x, r1.x), fmaf(sc, yf1.y, r1.y));
        inj.z = float2_to_bf16x2_u32(fmaf(sc, yf2.x, r2.x), fmaf(sc, yf2.y, r2.y));
        inj.w = float2_to_bf16x2_u32(fmaf(sc, yf3.x, r3.x), fmaf(sc, yf3.y, r3.y));
        rv[s] = inj;

        const float2 f0 = bf16x2_u32_to_float2(inj.x);
        const float2 f1 = bf16x2_u32_to_float2(inj.y);
        const float2 f2 = bf16x2_u32_to_float2(inj.z);
        const float2 f3 = bf16x2_u32_to_float2(inj.w);
        float ss = f0.x * f0.x;
        ss = fmaf(f0.y, f0.y, ss);
        ss = fmaf(f1.x, f1.x, ss);
        ss = fmaf(f1.y, f1.y, ss);
        ss = fmaf(f2.x, f2.x, ss);
        ss = fmaf(f2.y, f2.y, ss);
        ss = fmaf(f3.x, f3.x, ss);
        ss = fmaf(f3.y, f3.y, ss);
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm_ss[s][warp] = ss;
    }
    __syncthreads();

    if (tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_ss[tid][w];
        sm_inv[tid] = rsqrtf(tot * (1.0f / static_cast<float>(kH)) + eps);
    }
    __syncthreads();

    uint4 gv[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) gv[s] = gamma_v[s * kVecH + tid];

    const float inv0 = sm_inv[0], inv1 = sm_inv[1], inv2 = sm_inv[2], inv3 = sm_inv[3];
    const float hp0 = sm_hpre[0], hp1 = sm_hpre[1], hp2 = sm_hpre[2], hp3 = sm_hpre[3];

    auto mix_pair = [&](std::uint32_t r0, std::uint32_t r1, std::uint32_t r2, std::uint32_t r3,
                        std::uint32_t g0, std::uint32_t g1, std::uint32_t g2, std::uint32_t g3,
                        std::uint32_t& o0, std::uint32_t& o1, std::uint32_t& o2, std::uint32_t& o3,
                        std::uint32_t& ox) {
        const float2 rf0 = bf16x2_u32_to_float2(r0), gf0 = bf16x2_u32_to_float2(g0);
        const float2 rf1 = bf16x2_u32_to_float2(r1), gf1 = bf16x2_u32_to_float2(g1);
        const float2 rf2 = bf16x2_u32_to_float2(r2), gf2 = bf16x2_u32_to_float2(g2);
        const float2 rf3 = bf16x2_u32_to_float2(r3), gf3 = bf16x2_u32_to_float2(g3);
        const float n0x = (rf0.x * inv0) * gf0.x, n0y = (rf0.y * inv0) * gf0.y;
        const float n1x = (rf1.x * inv1) * gf1.x, n1y = (rf1.y * inv1) * gf1.y;
        const float n2x = (rf2.x * inv2) * gf2.x, n2y = (rf2.y * inv2) * gf2.y;
        const float n3x = (rf3.x * inv3) * gf3.x, n3y = (rf3.y * inv3) * gf3.y;

        ox = float2_to_bf16x2_u32(
            fmaf(hp3, n3x, fmaf(hp2, n2x, fmaf(hp1, n1x, hp0 * n0x))),
            fmaf(hp3, n3y, fmaf(hp2, n2y, fmaf(hp1, n1y, hp0 * n0y))));

        auto row_mix = [&](int sp) -> std::uint32_t {
            const float a = sm_hres[sp * 4 + 0], b = sm_hres[sp * 4 + 1];
            const float c = sm_hres[sp * 4 + 2], d = sm_hres[sp * 4 + 3];
            return float2_to_bf16x2_u32(
                fmaf(d, n3x, fmaf(c, n2x, fmaf(b, n1x, a * n0x))),
                fmaf(d, n3y, fmaf(c, n2y, fmaf(b, n1y, a * n0y))));
        };
        o0 = row_mix(0); o1 = row_mix(1); o2 = row_mix(2); o3 = row_mix(3);
    };

    uint4 ro0, ro1, ro2, ro3, xo;
    mix_pair(rv[0].x, rv[1].x, rv[2].x, rv[3].x, gv[0].x, gv[1].x, gv[2].x, gv[3].x, ro0.x, ro1.x, ro2.x, ro3.x, xo.x);
    mix_pair(rv[0].y, rv[1].y, rv[2].y, rv[3].y, gv[0].y, gv[1].y, gv[2].y, gv[3].y, ro0.y, ro1.y, ro2.y, ro3.y, xo.y);
    mix_pair(rv[0].z, rv[1].z, rv[2].z, rv[3].z, gv[0].z, gv[1].z, gv[2].z, gv[3].z, ro0.z, ro1.z, ro2.z, ro3.z, xo.z);
    mix_pair(rv[0].w, rv[1].w, rv[2].w, rv[3].w, gv[0].w, gv[1].w, gv[2].w, gv[3].w, ro0.w, ro1.w, ro2.w, ro3.w, xo.w);

    uint4* R_out_t = reinterpret_cast<uint4*>(R_out + static_cast<std::size_t>(t) * 4u * kH);
    uint4* x_out_t = reinterpret_cast<uint4*>(x_out + static_cast<std::size_t>(t) * kH);
    R_out_t[0 * kVecH + tid] = ro0;
    R_out_t[1 * kVecH + tid] = ro1;
    R_out_t[2 * kVecH + tid] = ro2;
    R_out_t[3 * kVecH + tid] = ro3;
    x_out_t[tid]             = xo;
}

__global__ void __launch_bounds__(256, 4)
hc_residual_inject_t3_shared_h_kernel(
    __nv_bfloat16* __restrict__ R,          // [3, 4, 2048]
    const __nv_bfloat16* __restrict__ y,    // [3, 2048]
    const float* __restrict__ H_post) {     // [4]
    constexpr int kH    = 2048;
    constexpr int kVecH = kH / 8;

    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const float p0 = H_post[0], p1 = H_post[1], p2 = H_post[2], p3 = H_post[3];
    const uint4 yv = reinterpret_cast<const uint4*>(y + static_cast<std::size_t>(t) * kH)[tid];
    const float2 yf0 = bf16x2_u32_to_float2(yv.x);
    const float2 yf1 = bf16x2_u32_to_float2(yv.y);
    const float2 yf2 = bf16x2_u32_to_float2(yv.z);
    const float2 yf3 = bf16x2_u32_to_float2(yv.w);

    uint4* Rt = reinterpret_cast<uint4*>(R + static_cast<std::size_t>(t) * 4u * kH);
    const float ps[4] = {p0, p1, p2, p3};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint4 rv = Rt[s * kVecH + tid];
        const float2 r0 = bf16x2_u32_to_float2(rv.x);
        const float2 r1 = bf16x2_u32_to_float2(rv.y);
        const float2 r2 = bf16x2_u32_to_float2(rv.z);
        const float2 r3 = bf16x2_u32_to_float2(rv.w);
        const float sc  = ps[s];
        uint4 out_v;
        out_v.x = float2_to_bf16x2_u32(fmaf(sc, yf0.x, r0.x), fmaf(sc, yf0.y, r0.y));
        out_v.y = float2_to_bf16x2_u32(fmaf(sc, yf1.x, r1.x), fmaf(sc, yf1.y, r1.y));
        out_v.z = float2_to_bf16x2_u32(fmaf(sc, yf2.x, r2.x), fmaf(sc, yf2.y, r2.y));
        out_v.w = float2_to_bf16x2_u32(fmaf(sc, yf3.x, r3.x), fmaf(sc, yf3.y, r3.y));
        Rt[s * kVecH + tid] = out_v;
    }
}

// =============================================================================
// 5. Fused T=3 MoE Router (64 CTAs x 4 warps, reads W_router[256, 2048] ONCE!)
//    Computes logits[3, 256] -> last CTA runs 3 warps in parallel for Softmax
//    + Top-8 + Renorm + counter self-reset (100% CUDA Graph safe!).
// =============================================================================
__global__ void __launch_bounds__(128, 4)
moe_router_t3_topk8_fused_kernel(
    const __nv_bfloat16* __restrict__ X,        // [3, 2048]
    const __nv_bfloat16* __restrict__ W_router, // [256, 2048]
    float* __restrict__ workspace_logits,       // [3, 256]
    int* __restrict__ workspace_counter,        // [1]
    int* __restrict__ topk_ids,                 // [3, 8]
    float* __restrict__ topk_weights) {         // [3, 8]
    constexpr int kRowsPerCta = 4;
    constexpr int kNumCtas    = 256 / kRowsPerCta;  // 64 CTAs across 36 SMs
    constexpr int kVecK       = 2048 / 8;           // 256 uint4s

    const int cta     = static_cast<int>(blockIdx.x);
    const int warp_id = threadIdx.x >> 5;  // 1 warp per row (4 rows/CTA)
    const int lane    = threadIdx.x & 31;
    const int row     = cta * kRowsPerCta + warp_id;

    const uint4* w_row = reinterpret_cast<const uint4*>(W_router + static_cast<std::size_t>(row) * 2048u);
    const uint4* x_vec = reinterpret_cast<const uint4*>(X);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    for (int idx = lane; idx < kVecK; idx += 32) {
        const uint4 wv  = ld_nc_na_u4(&w_row[idx]);
        const float2 w0 = bf16x2_u32_to_float2(wv.x);
        const float2 w1 = bf16x2_u32_to_float2(wv.y);
        const float2 w2 = bf16x2_u32_to_float2(wv.z);
        const float2 w3 = bf16x2_u32_to_float2(wv.w);

        acc0 += dot_f2x4_uint4_bf16(w0, w1, w2, w3, x_vec[0 * kVecK + idx]);
        acc1 += dot_f2x4_uint4_bf16(w0, w1, w2, w3, x_vec[1 * kVecK + idx]);
        acc2 += dot_f2x4_uint4_bf16(w0, w1, w2, w3, x_vec[2 * kVecK + idx]);
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    acc2 = warp_reduce_sum(acc2);

    if (lane == 0) {
        st_cg_f32(&workspace_logits[0 * 256 + row], acc0);
        st_cg_f32(&workspace_logits[1 * 256 + row], acc1);
        st_cg_f32(&workspace_logits[2 * 256 + row], acc2);
    }

    __syncthreads();
    __shared__ int is_last_cta;
    if (threadIdx.x == 0) {
        int old = 0;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n\t"
                     : "=r"(old) : "l"(workspace_counter) : "memory");
        if (old + 1 == kNumCtas) {
            asm volatile("st.global.s32 [%0], 0;\n\t" :: "l"(workspace_counter) : "memory");
            is_last_cta = 1;
        } else {
            is_last_cta = 0;
        }
    }
    __syncthreads();

    if (!is_last_cta) return;

    // Warps 0, 1, 2 independently compute Softmax + Top-8 + Renorm for tokens 0, 1, 2!
    if (warp_id < 3) {
        const int t = warp_id;
        const float* logits_t = workspace_logits + t * 256;

        float vals[8];
        float local_max = -1.0e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = ld_cg_f32(&logits_t[lane + i * 32]);
            vals[i] = v;
            local_max = fmaxf(local_max, v);
        }
        const float row_max = warp_reduce_max(local_max);

        float local_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float e = expf(vals[i] - row_max);
            vals[i] = e;
            local_sum += e;
        }
        const float inv_sum = 1.0f / warp_reduce_sum(local_sum);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] *= inv_sum;
        }

        int top_id[8];
        float top_w[8];
        float top_sum = 0.0f;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best_v = -1.0f;
            int best_id  = 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int eid = lane + i * 32;
                if (better_pair(vals[i], eid, best_v, best_id)) {
                    best_v  = vals[i];
                    best_id = eid;
                }
            }
            warp_reduce_argmax(best_v, best_id);

            if (lane == 0) {
                top_id[k] = best_id;
                top_w[k]  = best_v;
                top_sum  += best_v;
            }
            // Mask out the winning element in its owning lane
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == best_id) {
                    vals[i] = -2.0f;
                }
            }
        }

        if (lane == 0) {
            const float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                topk_ids[t * 8 + k]     = top_id[k];
                topk_weights[t * 8 + k] = top_w[k] * inv_top;
            }
        }
    }
}

// =============================================================================
// 6. Real T=3 Deduplicated Q2_G32 + NVFP4 Shared MoE Verification Engine
//    High-MBU 4-stage zero-barrier pipeline (100% CUDA Graph safe for ANY U in [8..24]!):
//      (A) moe_t3_dedup_kernel   : 1 warp builds UniqueTable in L2 (< 1.5 us)
//      (B) moe_t3_gate_up_kernel : 2:1 Shared:Routed CTA balance, contiguous RGs per CTA,
//                                  X[3,2048] in SMEM, hoist BF16->FP32 ONCE, zero-I2F Q2!
//      (C) moe_t3_down_kernel    : 2:1 Shared:Routed CTA balance, caches act_buf[path] in
//                                  SMEM ONCE per CTA (16x less L2 traffic!), zero-I2F Q2!
//      (D) moe_t3_reduce_kernel  : sums ONLY 8 active routed + 1 shared expert per token!
// =============================================================================
struct alignas(128) MoeT3UniqueTable {
    int num_unique;
    float shared_w;
    int unique_ids[kMaxUniqueRouted];
    std::uint32_t unique_masks[kMaxUniqueRouted];
    float unique_w[kMaxUniqueRouted][3];
};

struct MoeT3WsView {
    float* act_buf;              // [25, 3, I] FP32 (150 KiB -> L2 resident)
    float* partial_y;            // [25, 3, H] FP32 (600 KiB -> L2 resident)
    MoeT3UniqueTable* utable;    // ~512 B in L2
};

MoeT3WsView bind_moe_t3_ws(void* base, int H, int I) {
    auto* p = static_cast<std::uint8_t*>(base);
    std::size_t off = 0;
    auto alloc = [&](std::size_t bytes) -> void* {
        off = align_up(off, 128u);
        void* ptr = p + off;
        off += bytes;
        return ptr;
    };
    constexpr int kMaxPaths = kMaxUniqueRouted + 1;  // 24 routed + 1 shared = 25
    MoeT3WsView v{};
    v.act_buf   = static_cast<float*>(alloc(static_cast<std::size_t>(kMaxPaths) * 3u * static_cast<std::size_t>(I) * sizeof(float)));
    v.partial_y = static_cast<float*>(alloc(static_cast<std::size_t>(kMaxPaths) * 3u * static_cast<std::size_t>(H) * sizeof(float)));
    v.utable    = static_cast<MoeT3UniqueTable*>(alloc(sizeof(MoeT3UniqueTable)));
    return v;
}

__global__ void __launch_bounds__(32, 1)
moe_t3_dedup_kernel(
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ shared_weight,
    MoeT3UniqueTable* __restrict__ ut) {
    if (threadIdx.x != 0) return;
    int U = 0;
    for (int t = 0; t < 3; ++t) {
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
            } else if (U < kMaxUniqueRouted) {
                ut->unique_ids[U]   = eid;
                ut->unique_masks[U] = (1u << t);
                ut->unique_w[U][0]  = 0.0f;
                ut->unique_w[U][1]  = 0.0f;
                ut->unique_w[U][2]  = 0.0f;
                ut->unique_w[U][t]  = wt;
                ++U;
            }
        }
    }
    ut->num_unique = U;
    ut->shared_w   = *shared_weight;
}

// Phase 1: Gate + Up + SwiGLU (grid = (12, 26), block = 128 = 4 warps)
//   - 2:1 Shared:Routed CTA balance (by in {0,1} = 24 CTAs Shared NVFP4; by = 2..U+1 = 12 CTAs/Routed)
//   - Active CTAs at U=14: 12 * 16 = 192 <= 216 (6 CTAs/SM) -> 1 SINGLE WAVE (zero wave-2 cliff!)
//   - Branchless 1-token fast path (__popc(mask) == 1) cuts ALU 3x on non-overlapping experts (U=14..24)!
__global__ void __launch_bounds__(128, 6)
moe_t3_gate_up_kernel(
    const __nv_bfloat16* __restrict__ X,
    const MoeT3UniqueTable* __restrict__ ut,
    const std::uint8_t* __restrict__ routed_gu_bank,
    const float* __restrict__ routed_gu_scales,
    std::size_t routed_gu_stride,
    const std::uint8_t* __restrict__ shared_gu,
    float shared_gu_scale,
    float* __restrict__ act_buf,
    int H,
    int I) {
    const int U  = ut->num_unique;
    const int by = static_cast<int>(blockIdx.y);
    if (by >= U + 2) return;

    const bool is_shared     = (by < 2);
    const int u              = by - 2;
    const std::uint32_t mask = is_shared ? 7u : ut->unique_masks[u];

    __shared__ uint4 sm_x[3][256];  // 12 KiB (only active tokens loaded!)
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int h_u4    = H >> 3;
    const uint4* x_gmem = reinterpret_cast<const uint4*>(X);

    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        if (mask & (1u << t)) {
            const uint4* xt = x_gmem + static_cast<std::size_t>(t) * static_cast<std::size_t>(h_u4);
            for (int i = tid; i < h_u4; i += 128) {
                sm_x[t][i] = xt[i];
            }
        }
    }
    __syncthreads();

    const int num_gu_rg = I >> 1;      // 256
    const int num_kt_h  = H / kTileK;  // 8
    const int bx        = static_cast<int>(blockIdx.x);
    const int gx        = static_cast<int>(gridDim.x);

    if (is_shared) {
        // 32 CTAs cover 256 RGs -> 8 contiguous RGs/CTA -> 2 contiguous RGs/warp (100% sequential GDDR7 bursts!)
        const int rg_base    = (by * 16 + bx) * 8;
        const auto* gu_tiles = reinterpret_cast<const Nvfp4Tile4x256*>(shared_gu);
        const int s_idx      = lane >> 1;

        for (int r_off = warp_id; r_off < 8; r_off += 4) {
            const int rg = rg_base + r_off;
            if (rg >= num_gu_rg) break;
            const Nvfp4Tile4x256* rg_tiles =
                gu_tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt_h);

            float g0[3] = {0.0f, 0.0f, 0.0f}, u0[3] = {0.0f, 0.0f, 0.0f};
            float g1[3] = {0.0f, 0.0f, 0.0f}, u1[3] = {0.0f, 0.0f, 0.0f};

            for (int kt = 0; kt < num_kt_h; ++kt) {
                const Nvfp4Tile4x256& tile = rg_tiles[kt];
                const uint4 w              = ld_nc_na_u4(&tile.weights[lane]);
                const std::uint32_t s4     = ld_nc_na_u32(&tile.scales[s_idx]);
                const int x_idx            = kt * 32 + lane;

                __half2 sh0, sh1;
                decode_e4m3x4_to_half2x2(s4, sh0, sh1);
                const float2 s01 = __half22float2(sh0);
                const float2 s23 = __half22float2(sh1);

                float2 x0[3], x1[3], x2[3], x3[3];
                #pragma unroll
                for (int t = 0; t < 3; ++t) {
                    const uint4 xv = sm_x[t][x_idx];
                    x0[t] = bf16x2_u32_to_float2(xv.x);
                    x1[t] = bf16x2_u32_to_float2(xv.y);
                    x2[t] = bf16x2_u32_to_float2(xv.z);
                    x3[t] = bf16x2_u32_to_float2(xv.w);
                }

                float2 w0, w1, w2, w3;
                decode_e2m1x8_to_float2x4(w.x, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < 3; ++t) g0[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]), s01.x, g0[t]);

                decode_e2m1x8_to_float2x4(w.y, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < 3; ++t) u0[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]), s01.y, u0[t]);

                decode_e2m1x8_to_float2x4(w.z, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < 3; ++t) g1[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]), s23.x, g1[t]);

                decode_e2m1x8_to_float2x4(w.w, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < 3; ++t) u1[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]), s23.y, u1[t]);
            }

            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                const float sg0 = warp_reduce_sum(g0[t]) * shared_gu_scale;
                const float su0 = warp_reduce_sum(u0[t]) * shared_gu_scale;
                const float sg1 = warp_reduce_sum(g1[t]) * shared_gu_scale;
                const float su1 = warp_reduce_sum(u1[t]) * shared_gu_scale;
                if (lane == 0) {
                    float* dst = act_buf + static_cast<std::size_t>(t) * static_cast<std::size_t>(I);
                    dst[rg * 2 + 0] = silu_fast_f32(sg0) * su0;
                    dst[rg * 2 + 1] = silu_fast_f32(sg1) * su1;
                }
            }
        }
    } else {
        // 16 CTAs cover 256 RGs -> 16 contiguous RGs/CTA -> 4 contiguous RGs/warp
        const int eid        = ut->unique_ids[u];
        const float gu_scale = routed_gu_scales[eid];
        const int rg_base    = bx * 16;
        const auto* gu_tiles = reinterpret_cast<const Q2G32Tile4x256*>(
            routed_gu_bank + static_cast<std::size_t>(eid) * routed_gu_stride);
        const int s_idx = lane >> 2;
        const int path  = u + 1;
        (void)gx;

        if (__popc(mask) == 1) {
            // Branchless 1-token fast path (zero inner branches, 3x less ALU!)
            const int t_only = __ffs(static_cast<int>(mask)) - 1;
            float* dst = act_buf + (static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t_only)) *
                         static_cast<std::size_t>(I);

            for (int r_off = warp_id; r_off < 16; r_off += 4) {
                const int rg = rg_base + r_off;
                if (rg >= num_gu_rg) break;
                const Q2G32Tile4x256* rg_tiles =
                    gu_tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt_h);
                float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

                for (int kt = 0; kt < num_kt_h; ++kt) {
                    const Q2G32Tile4x256& tile = rg_tiles[kt];
                    const uint2 w              = ld_nc_na_u2(&tile.weights[lane]);
                    const std::uint32_t s4     = ld_nc_na_u32(&tile.scales[s_idx]);
                    const uint4 xv             = sm_x[t_only][kt * 32 + lane];

                    __half2 sh0, sh1;
                    decode_e4m3x4_to_half2x2(s4, sh0, sh1);
                    const float2 s01 = __half22float2(sh0);
                    const float2 s23 = __half22float2(sh1);

                    const float2 x0 = bf16x2_u32_to_float2(xv.x);
                    const float2 x1 = bf16x2_u32_to_float2(xv.y);
                    const float2 x2 = bf16x2_u32_to_float2(xv.z);
                    const float2 x3 = bf16x2_u32_to_float2(xv.w);
                    const float sx11 = sum_f2x4(x0, x1, x2, x3) * 11.0f;

                    float2 w0, w1, w2, w3;
                    decode_q2x8_pos_to_float2x4(w.x & 0xFFFFu, w0, w1, w2, w3);
                    g0 = fmaf(dot_f2x4(w0, w1, w2, w3, x0, x1, x2, x3) - sx11, s01.x, g0);
                    decode_q2x8_pos_to_float2x4(w.x >> 16, w0, w1, w2, w3);
                    u0 = fmaf(dot_f2x4(w0, w1, w2, w3, x0, x1, x2, x3) - sx11, s01.y, u0);
                    decode_q2x8_pos_to_float2x4(w.y & 0xFFFFu, w0, w1, w2, w3);
                    g1 = fmaf(dot_f2x4(w0, w1, w2, w3, x0, x1, x2, x3) - sx11, s23.x, g1);
                    decode_q2x8_pos_to_float2x4(w.y >> 16, w0, w1, w2, w3);
                    u1 = fmaf(dot_f2x4(w0, w1, w2, w3, x0, x1, x2, x3) - sx11, s23.y, u1);
                }

                const float sg0 = warp_reduce_sum(g0) * gu_scale;
                const float su0 = warp_reduce_sum(u0) * gu_scale;
                const float sg1 = warp_reduce_sum(g1) * gu_scale;
                const float su1 = warp_reduce_sum(u1) * gu_scale;
                if (lane == 0) {
                    dst[rg * 2 + 0] = silu_fast_f32(sg0) * su0;
                    dst[rg * 2 + 1] = silu_fast_f32(sg1) * su1;
                }
            }
        } else {
            // Multi-token (2 or 3 active tokens): read Q2_G32 weight ONCE, compute all active tokens!
            for (int r_off = warp_id; r_off < 16; r_off += 4) {
                const int rg = rg_base + r_off;
                if (rg >= num_gu_rg) break;
                const Q2G32Tile4x256* rg_tiles =
                    gu_tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt_h);

                float g0[3] = {0.0f, 0.0f, 0.0f}, u0[3] = {0.0f, 0.0f, 0.0f};
                float g1[3] = {0.0f, 0.0f, 0.0f}, u1[3] = {0.0f, 0.0f, 0.0f};

                for (int kt = 0; kt < num_kt_h; ++kt) {
                    const Q2G32Tile4x256& tile = rg_tiles[kt];
                    const uint2 w              = ld_nc_na_u2(&tile.weights[lane]);
                    const std::uint32_t s4     = ld_nc_na_u32(&tile.scales[s_idx]);
                    const int x_idx            = kt * 32 + lane;

                    __half2 sh0, sh1;
                    decode_e4m3x4_to_half2x2(s4, sh0, sh1);
                    const float2 s01 = __half22float2(sh0);
                    const float2 s23 = __half22float2(sh1);

                    float2 x0[3], x1[3], x2[3], x3[3];
                    float sx11[3] = {0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        if (mask & (1u << t)) {
                            const uint4 xv = sm_x[t][x_idx];
                            x0[t]   = bf16x2_u32_to_float2(xv.x);
                            x1[t]   = bf16x2_u32_to_float2(xv.y);
                            x2[t]   = bf16x2_u32_to_float2(xv.z);
                            x3[t]   = bf16x2_u32_to_float2(xv.w);
                            sx11[t] = sum_f2x4(x0[t], x1[t], x2[t], x3[t]) * 11.0f;
                        }
                    }

                    float2 w0, w1, w2, w3;
                    decode_q2x8_pos_to_float2x4(w.x & 0xFFFFu, w0, w1, w2, w3);
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        if (mask & (1u << t)) g0[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]) - sx11[t], s01.x, g0[t]);
                    }
                    decode_q2x8_pos_to_float2x4(w.x >> 16, w0, w1, w2, w3);
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        if (mask & (1u << t)) u0[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]) - sx11[t], s01.y, u0[t]);
                    }
                    decode_q2x8_pos_to_float2x4(w.y & 0xFFFFu, w0, w1, w2, w3);
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        if (mask & (1u << t)) g1[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]) - sx11[t], s23.x, g1[t]);
                    }
                    decode_q2x8_pos_to_float2x4(w.y >> 16, w0, w1, w2, w3);
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        if (mask & (1u << t)) u1[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]) - sx11[t], s23.y, u1[t]);
                    }
                }

                #pragma unroll
                for (int t = 0; t < 3; ++t) {
                    if (mask & (1u << t)) {
                        const float sg0 = warp_reduce_sum(g0[t]) * gu_scale;
                        const float su0 = warp_reduce_sum(u0[t]) * gu_scale;
                        const float sg1 = warp_reduce_sum(g1[t]) * gu_scale;
                        const float su1 = warp_reduce_sum(u1[t]) * gu_scale;
                        if (lane == 0) {
                            float* dst = act_buf + (static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t)) *
                                         static_cast<std::size_t>(I);
                            dst[rg * 2 + 0] = silu_fast_f32(sg0) * su0;
                            dst[rg * 2 + 1] = silu_fast_f32(sg1) * su1;
                        }
                    }
                }
            }
        }
    }
}

// Phase 2: Down Projection (grid = (12, 26), block = 128 = 4 warps)
//   - Active CTAs at U=14: 12 * 16 = 192 <= 216 -> 1 SINGLE WAVE!
//   - Caches act_buf[path][0..2] (<= 6 KiB) in SMEM ONCE per CTA + 1-token fast path!
__global__ void __launch_bounds__(128, 6)
moe_t3_down_kernel(
    const MoeT3UniqueTable* __restrict__ ut,
    const std::uint8_t* __restrict__ routed_down_bank,
    const float* __restrict__ routed_down_scales,
    std::size_t routed_down_stride,
    const std::uint8_t* __restrict__ shared_down,
    float shared_down_scale,
    const float* __restrict__ act_buf,
    float* __restrict__ partial_y,
    int H,
    int I) {
    const int U  = ut->num_unique;
    const int by = static_cast<int>(blockIdx.y);
    if (by >= U + 2) return;

    const bool is_shared     = (by < 2);
    const int u              = by - 2;
    const int path           = is_shared ? 0 : (u + 1);
    const std::uint32_t mask = is_shared ? 7u : ut->unique_masks[u];

    __shared__ float4 sm_act[3][128];  // 3 * 512 floats = 6 KiB!
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int i_f4    = I >> 2;  // 128 float4s

    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        if (mask & (1u << t)) {
            const float4* src = reinterpret_cast<const float4*>(
                act_buf + (static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t)) *
                static_cast<std::size_t>(I));
            if (tid < i_f4) sm_act[t][tid] = src[tid];
        }
    }
    __syncthreads();

    const int num_down_rg = H >> 2;      // 512
    const int num_kt_i    = I / kTileK;  // 2
    const int bx          = static_cast<int>(blockIdx.x);
    const int gx          = static_cast<int>(gridDim.x);

    if (is_shared) {
        // 32 CTAs cover 512 RGs -> 16 contiguous RGs/CTA -> 4 contiguous RGs/warp
        const int rg_base      = (by * 16 + bx) * 16;
        const auto* down_tiles = reinterpret_cast<const Nvfp4Tile4x256*>(shared_down);
        const int s_idx        = lane >> 1;
        const float eff        = shared_down_scale * ut->shared_w;

        for (int r_off = warp_id; r_off < 16; r_off += 4) {
            const int rg = rg_base + r_off;
            if (rg >= num_down_rg) break;
            const Nvfp4Tile4x256* rg_tiles =
                down_tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt_i);

            float a0[3] = {0.0f, 0.0f, 0.0f}, a1[3] = {0.0f, 0.0f, 0.0f};
            float a2[3] = {0.0f, 0.0f, 0.0f}, a3[3] = {0.0f, 0.0f, 0.0f};

            #pragma unroll
            for (int kt = 0; kt < num_kt_i; ++kt) {
                const Nvfp4Tile4x256& tile = rg_tiles[kt];
                const uint4 w              = ld_nc_na_u4(&tile.weights[lane]);
                const std::uint32_t s4     = ld_nc_na_u32(&tile.scales[s_idx]);

                __half2 sh0, sh1;
                decode_e4m3x4_to_half2x2(s4, sh0, sh1);
                const float2 s01 = __half22float2(sh0);
                const float2 s23 = __half22float2(sh1);

                const int base_f4 = kt * 64 + lane * 2;
                float2 x0[3], x1[3], x2[3], x3[3];
                #pragma unroll
                for (int t = 0; t < 3; ++t) {
                    const float4 xa = sm_act[t][base_f4 + 0];
                    const float4 xb = sm_act[t][base_f4 + 1];
                    x0[t] = make_float2(xa.x, xa.y);
                    x1[t] = make_float2(xa.z, xa.w);
                    x2[t] = make_float2(xb.x, xb.y);
                    x3[t] = make_float2(xb.z, xb.w);
                }

                float2 w0, w1, w2, w3;
                decode_e2m1x8_to_float2x4(w.x, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < 3; ++t) a0[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]), s01.x, a0[t]);

                decode_e2m1x8_to_float2x4(w.y, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < 3; ++t) a1[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]), s01.y, a1[t]);

                decode_e2m1x8_to_float2x4(w.z, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < 3; ++t) a2[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]), s23.x, a2[t]);

                decode_e2m1x8_to_float2x4(w.w, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < 3; ++t) a3[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]), s23.y, a3[t]);
            }

            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                const float r0 = warp_reduce_sum(a0[t]) * eff;
                const float r1 = warp_reduce_sum(a1[t]) * eff;
                const float r2 = warp_reduce_sum(a2[t]) * eff;
                const float r3 = warp_reduce_sum(a3[t]) * eff;
                if (lane == 0) {
                    float* dst = partial_y + static_cast<std::size_t>(t) * static_cast<std::size_t>(H);
                    reinterpret_cast<float4*>(dst)[rg] = make_float4(r0, r1, r2, r3);
                }
            }
        }
    } else {
        // 16 CTAs cover 512 RGs -> 32 contiguous RGs/CTA -> 8 contiguous RGs/warp
        const int eid          = ut->unique_ids[u];
        const float d_scale    = routed_down_scales[eid];
        const int rg_base      = bx * 32;
        const auto* down_tiles = reinterpret_cast<const Q2G32Tile4x256*>(
            routed_down_bank + static_cast<std::size_t>(eid) * routed_down_stride);
        const int s_idx = lane >> 2;
        (void)gx;

        if (__popc(mask) == 1) {
            const int t_only = __ffs(static_cast<int>(mask)) - 1;
            const float eff  = d_scale * ut->unique_w[u][t_only];
            float* dst = partial_y + (static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t_only)) *
                         static_cast<std::size_t>(H);

            for (int r_off = warp_id; r_off < 32; r_off += 4) {
                const int rg = rg_base + r_off;
                if (rg >= num_down_rg) break;
                const Q2G32Tile4x256* rg_tiles =
                    down_tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt_i);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

                #pragma unroll
                for (int kt = 0; kt < num_kt_i; ++kt) {
                    const Q2G32Tile4x256& tile = rg_tiles[kt];
                    const uint2 w              = ld_nc_na_u2(&tile.weights[lane]);
                    const std::uint32_t s4     = ld_nc_na_u32(&tile.scales[s_idx]);

                    __half2 sh0, sh1;
                    decode_e4m3x4_to_half2x2(s4, sh0, sh1);
                    const float2 s01 = __half22float2(sh0);
                    const float2 s23 = __half22float2(sh1);

                    const int base_f4 = kt * 64 + lane * 2;
                    const float4 xa   = sm_act[t_only][base_f4 + 0];
                    const float4 xb   = sm_act[t_only][base_f4 + 1];
                    const float2 x0   = make_float2(xa.x, xa.y);
                    const float2 x1   = make_float2(xa.z, xa.w);
                    const float2 x2   = make_float2(xb.x, xb.y);
                    const float2 x3   = make_float2(xb.z, xb.w);
                    const float sx11  = sum_f2x4(x0, x1, x2, x3) * 11.0f;

                    float2 w0, w1, w2, w3;
                    decode_q2x8_pos_to_float2x4(w.x & 0xFFFFu, w0, w1, w2, w3);
                    a0 = fmaf(dot_f2x4(w0, w1, w2, w3, x0, x1, x2, x3) - sx11, s01.x, a0);
                    decode_q2x8_pos_to_float2x4(w.x >> 16, w0, w1, w2, w3);
                    a1 = fmaf(dot_f2x4(w0, w1, w2, w3, x0, x1, x2, x3) - sx11, s01.y, a1);
                    decode_q2x8_pos_to_float2x4(w.y & 0xFFFFu, w0, w1, w2, w3);
                    a2 = fmaf(dot_f2x4(w0, w1, w2, w3, x0, x1, x2, x3) - sx11, s23.x, a2);
                    decode_q2x8_pos_to_float2x4(w.y >> 16, w0, w1, w2, w3);
                    a3 = fmaf(dot_f2x4(w0, w1, w2, w3, x0, x1, x2, x3) - sx11, s23.y, a3);
                }

                const float r0 = warp_reduce_sum(a0) * eff;
                const float r1 = warp_reduce_sum(a1) * eff;
                const float r2 = warp_reduce_sum(a2) * eff;
                const float r3 = warp_reduce_sum(a3) * eff;
                if (lane == 0) {
                    reinterpret_cast<float4*>(dst)[rg] = make_float4(r0, r1, r2, r3);
                }
            }
        } else {
            for (int r_off = warp_id; r_off < 32; r_off += 4) {
                const int rg = rg_base + r_off;
                if (rg >= num_down_rg) break;
                const Q2G32Tile4x256* rg_tiles =
                    down_tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt_i);

                float a0[3] = {0.0f, 0.0f, 0.0f}, a1[3] = {0.0f, 0.0f, 0.0f};
                float a2[3] = {0.0f, 0.0f, 0.0f}, a3[3] = {0.0f, 0.0f, 0.0f};

                #pragma unroll
                for (int kt = 0; kt < num_kt_i; ++kt) {
                    const Q2G32Tile4x256& tile = rg_tiles[kt];
                    const uint2 w              = ld_nc_na_u2(&tile.weights[lane]);
                    const std::uint32_t s4     = ld_nc_na_u32(&tile.scales[s_idx]);

                    __half2 sh0, sh1;
                    decode_e4m3x4_to_half2x2(s4, sh0, sh1);
                    const float2 s01 = __half22float2(sh0);
                    const float2 s23 = __half22float2(sh1);

                    const int base_f4 = kt * 64 + lane * 2;
                    float2 x0[3], x1[3], x2[3], x3[3];
                    float sx11[3] = {0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        if (mask & (1u << t)) {
                            const float4 xa = sm_act[t][base_f4 + 0];
                            const float4 xb = sm_act[t][base_f4 + 1];
                            x0[t]   = make_float2(xa.x, xa.y);
                            x1[t]   = make_float2(xa.z, xa.w);
                            x2[t]   = make_float2(xb.x, xb.y);
                            x3[t]   = make_float2(xb.z, xb.w);
                            sx11[t] = sum_f2x4(x0[t], x1[t], x2[t], x3[t]) * 11.0f;
                        }
                    }

                    float2 w0, w1, w2, w3;
                    decode_q2x8_pos_to_float2x4(w.x & 0xFFFFu, w0, w1, w2, w3);
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        if (mask & (1u << t)) a0[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]) - sx11[t], s01.x, a0[t]);
                    }
                    decode_q2x8_pos_to_float2x4(w.x >> 16, w0, w1, w2, w3);
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        if (mask & (1u << t)) a1[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]) - sx11[t], s01.y, a1[t]);
                    }
                    decode_q2x8_pos_to_float2x4(w.y & 0xFFFFu, w0, w1, w2, w3);
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        if (mask & (1u << t)) a2[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]) - sx11[t], s23.x, a2[t]);
                    }
                    decode_q2x8_pos_to_float2x4(w.y >> 16, w0, w1, w2, w3);
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        if (mask & (1u << t)) a3[t] = fmaf(dot_f2x4(w0, w1, w2, w3, x0[t], x1[t], x2[t], x3[t]) - sx11[t], s23.y, a3[t]);
                    }
                }

                #pragma unroll
                for (int t = 0; t < 3; ++t) {
                    if (mask & (1u << t)) {
                        const float eff = d_scale * ut->unique_w[u][t];
                        const float r0 = warp_reduce_sum(a0[t]) * eff;
                        const float r1 = warp_reduce_sum(a1[t]) * eff;
                        const float r2 = warp_reduce_sum(a2[t]) * eff;
                        const float r3 = warp_reduce_sum(a3[t]) * eff;
                        if (lane == 0) {
                            float* dst = partial_y + (static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t)) *
                                         static_cast<std::size_t>(H);
                            reinterpret_cast<float4*>(dst)[rg] = make_float4(r0, r1, r2, r3);
                        }
                    }
                }
            }
        }
    }
}

// Phase 3: Vectorized Parallel Reduction (12 CTAs x 128 = 1536 threads = 3 * 512 float4s)
__global__ void __launch_bounds__(128, 4)
moe_t3_reduce_kernel(
    const MoeT3UniqueTable* __restrict__ ut,
    const float* __restrict__ partial_y,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ Y_out,
    int H) {
    const int global_tid = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    const int h_f4       = H >> 2;
    if (global_tid >= 3 * h_f4) return;

    const int t   = global_tid / h_f4;
    const int vec = global_tid - t * h_f4;
    const std::uint32_t tbit = 1u << t;
    const int U   = ut->num_unique;

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (residual != nullptr) {
        const uint2 rv = reinterpret_cast<const uint2*>(residual + static_cast<std::size_t>(t) * static_cast<std::size_t>(H))[vec];
        const float2 r01 = bf16x2_u32_to_float2(rv.x);
        const float2 r23 = bf16x2_u32_to_float2(rv.y);
        sum = make_float4(r01.x, r01.y, r23.x, r23.y);
    }

    // Shared Expert (path 0)
    {
        const float4* pf4 = reinterpret_cast<const float4*>(
            partial_y + static_cast<std::size_t>(t) * static_cast<std::size_t>(H));
        const float4 pv = pf4[vec];
        sum.x += pv.x; sum.y += pv.y; sum.z += pv.z; sum.w += pv.w;
    }

    // Only the 8 active routed experts for token t!
    for (int u = 0; u < U; ++u) {
        if (ut->unique_masks[u] & tbit) {
            const int path = u + 1;
            const float4* pf4 = reinterpret_cast<const float4*>(
                partial_y + (static_cast<std::size_t>(path) * 3u + static_cast<std::size_t>(t)) *
                static_cast<std::size_t>(H));
            const float4 pv = pf4[vec];
            sum.x += pv.x; sum.y += pv.y; sum.z += pv.z; sum.w += pv.w;
        }
    }

    uint2 out_u;
    out_u.x = float2_to_bf16x2_u32(sum.x, sum.y);
    out_u.y = float2_to_bf16x2_u32(sum.z, sum.w);
    reinterpret_cast<uint2*>(Y_out + static_cast<std::size_t>(t) * static_cast<std::size_t>(H))[vec] = out_u;
}

}  // namespace

// =============================================================================
// Public Launch Wrappers
// =============================================================================

void gemm_nvfp4_w4a16_tn_repacked(
    const __nv_bfloat16* X,
    const std::uint8_t* repacked,
    float tensor_scale,
    __nv_bfloat16* Y,
    int T,
    int N,
    int K,
    cudaStream_t stream) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    switch (T) {
        case 1: dispatch_gemm_nvfp4_tn<1>(X, repacked, tensor_scale, Y, N, K, stream); break;
        case 2: dispatch_gemm_nvfp4_tn<2>(X, repacked, tensor_scale, Y, N, K, stream); break;
        case 3: dispatch_gemm_nvfp4_tn<3>(X, repacked, tensor_scale, Y, N, K, stream); break;
        case 4: dispatch_gemm_nvfp4_tn<4>(X, repacked, tensor_scale, Y, N, K, stream); break;
        default: {
            for (int t = 0; t < T; t += 4) {
                const int chunk = std::min(4, T - t);
                gemm_nvfp4_w4a16_tn_repacked(
                    X + static_cast<std::size_t>(t) * static_cast<std::size_t>(K),
                    repacked, tensor_scale,
                    Y + static_cast<std::size_t>(t) * static_cast<std::size_t>(N),
                    chunk, N, K, stream);
            }
            break;
        }
    }
}

void gdn_decode_tn_fused(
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
    int T,
    int H_k,
    int H_v,
    int qkv_tok_stride_elems,
    float scale,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || H_k <= 0 || H_v <= 0) return;
    if (scale <= 0.0f) scale = 1.0f / std::sqrt(static_cast<float>(kStateDim));

    const int q_stride = (qkv_tok_stride_elems > 0) ? qkv_tok_stride_elems : (H_k * kStateDim);
    const int k_stride = (qkv_tok_stride_elems > 0) ? qkv_tok_stride_elems : (H_k * kStateDim);
    const int v_stride = (qkv_tok_stride_elems > 0) ? qkv_tok_stride_elems : (H_v * kStateDim);

    const dim3 grid(static_cast<unsigned>(H_v), static_cast<unsigned>(kStateDim / 16), 1u);
    const dim3 block(128u);

    auto launch = [&](auto tag_t) {
        constexpr int kT = decltype(tag_t)::value;
        if (z_gate != nullptr) {
            gdn_decode_tn_fused_kernel<kT, true><<<grid, block, 0, stream>>>(
                q, k, v, a_raw, b_raw, A_log, dt_bias, z_gate,
                state_in, state_out, out, H_k, H_v, q_stride, k_stride, v_stride, scale, eps);
        } else {
            gdn_decode_tn_fused_kernel<kT, false><<<grid, block, 0, stream>>>(
                q, k, v, a_raw, b_raw, A_log, dt_bias, nullptr,
                state_in, state_out, out, H_k, H_v, q_stride, k_stride, v_stride, scale, eps);
        }
    };

    switch (T) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        default:
            std::fprintf(stderr, "[ERROR] gdn_decode_tn_fused: unsupported T=%d (supported 1..4)\n", T);
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return;
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdn_conv1d_tn_ring(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* y,
    int T,
    int C,
    int ring_pos,
    cudaStream_t stream) {
    if (T <= 0 || C <= 0) return;
    const int blocks = qwen4::div_up(C >> 3, 128);
    switch (T) {
        case 1: gdn_conv1d_tn_ring_kernel<1><<<blocks, 128, 0, stream>>>(x, weight, bias, conv_state, y, C, ring_pos); break;
        case 2: gdn_conv1d_tn_ring_kernel<2><<<blocks, 128, 0, stream>>>(x, weight, bias, conv_state, y, C, ring_pos); break;
        case 3: gdn_conv1d_tn_ring_kernel<3><<<blocks, 128, 0, stream>>>(x, weight, bias, conv_state, y, C, ring_pos); break;
        case 4: gdn_conv1d_tn_ring_kernel<4><<<blocks, 128, 0, stream>>>(x, weight, bias, conv_state, y, C, ring_pos); break;
        default:
            std::fprintf(stderr, "[ERROR] gdn_conv1d_tn_ring: unsupported T=%d (supported 1..4)\n", T);
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return;
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdn_wa_wb_tn_bf16(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_a,
    const __nv_bfloat16* W_b,
    __nv_bfloat16* out_a,
    __nv_bfloat16* out_b,
    int T,
    cudaStream_t stream) {
    if (T <= 0) return;
    switch (T) {
        case 1: gdn_wa_wb_tn_bf16_kernel<1><<<64, 128, 0, stream>>>(X, W_a, W_b, out_a, out_b); break;
        case 2: gdn_wa_wb_tn_bf16_kernel<2><<<64, 128, 0, stream>>>(X, W_a, W_b, out_a, out_b); break;
        case 3: gdn_wa_wb_tn_bf16_kernel<3><<<64, 128, 0, stream>>>(X, W_a, W_b, out_a, out_b); break;
        case 4: gdn_wa_wb_tn_bf16_kernel<4><<<64, 128, 0, stream>>>(X, W_a, W_b, out_a, out_b); break;
        default:
            std::fprintf(stderr, "[ERROR] gdn_wa_wb_tn_bf16: unsupported T=%d\n", T);
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return;
    }
    CUDA_CHECK(cudaGetLastError());
}

void qsa_kv_append_tn(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int T,
    int pos,
    int H_kv,
    int D,
    cudaStream_t stream) {
    if (T <= 0) return;
    const int vecs_per_tok = (H_kv * D) >> 3;
    const int total        = T * vecs_per_tok;
    qsa_kv_append_tn_kernel<<<qwen4::div_up(total, 128), 128, 0, stream>>>(
        k_new, v_new, k_cache, v_cache, T, pos, vecs_per_tok);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_sparse_verify_t3_workspace_bytes(int H_q, int D, int split_k) {
    return slice_qsa_verify_ws(nullptr, H_q, D, split_k).total_bytes;
}

void qsa_sparse_verify_t3(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* top_groups,
    __nv_bfloat16* out,
    void* workspace,
    int num_selected_groups,
    int seq_pos,
    int H_q,
    int H_kv,
    int D,
    int split_k,
    float scale,
    cudaStream_t stream) {
    if (scale <= 0.0f) scale = 1.0f / std::sqrt(static_cast<float>(D));
    split_k = std::min(64, std::max(1, std::min(split_k, num_selected_groups)));

    const std::size_t smem_bytes = sizeof(QsaVerifyT3Shared);
    const dim3 grid1(static_cast<unsigned>(H_kv), static_cast<unsigned>(split_k), 1u);

    if (split_k == 1) {
        qsa_sparse_verify_t3_splitk_kernel<true><<<grid1, 256, smem_bytes, stream>>>(
            q, k_cache, v_cache, top_groups,
            nullptr, nullptr, nullptr, out,
            num_selected_groups, seq_pos, H_q, H_kv, 1, scale);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const QsaVerifyT3Workspace ws = slice_qsa_verify_ws(workspace, H_q, D, split_k);
    qsa_sparse_verify_t3_splitk_kernel<false><<<grid1, 256, smem_bytes, stream>>>(
        q, k_cache, v_cache, top_groups,
        ws.partial_o, ws.partial_m, ws.partial_l, nullptr,
        num_selected_groups, seq_pos, H_q, H_kv, split_k, scale);
    CUDA_CHECK(cudaGetLastError());

    const dim3 grid2(static_cast<unsigned>(H_q), 3u, 1u);
    qsa_sparse_verify_t3_reduce_kernel<<<grid2, 256, 0, stream>>>(
        ws.partial_o, ws.partial_m, ws.partial_l, out, H_q, split_k);
    CUDA_CHECK(cudaGetLastError());
}

void moe_router_t3_topk8_fused(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_router,
    float* workspace_logits,
    int* workspace_counter,
    int* topk_ids,
    float* topk_weights,
    cudaStream_t stream) {
    moe_router_t3_topk8_fused_kernel<<<64, 128, 0, stream>>>(
        X, W_router, workspace_logits, workspace_counter, topk_ids, topk_weights);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t moe_decode_q2g32_t3_workspace_bytes(int hidden_size, int intermediate_size) {
    constexpr int kMaxPaths = kMaxUniqueRouted + 1;
    std::size_t off = 0;
    auto add = [&](std::size_t bytes) { off = align_up(off, 128u) + bytes; };
    add(static_cast<std::size_t>(kMaxPaths) * 3u * static_cast<std::size_t>(intermediate_size) * sizeof(float));
    add(static_cast<std::size_t>(kMaxPaths) * 3u * static_cast<std::size_t>(hidden_size) * sizeof(float));
    add(sizeof(MoeT3UniqueTable));
    return align_up(off, 256u);
}

void moe_decode_q2g32_t3_fused(
    const __nv_bfloat16* X,
    const int* topk_ids,
    const float* topk_weights,
    const float* shared_weight,
    const qwen4::moe::MoeDecodeQ2G32Weights& weights,
    const __nv_bfloat16* residual,
    __nv_bfloat16* Y_out,
    void* workspace,
    int hidden_size,
    int intermediate_size,
    cudaStream_t stream) {
    const MoeT3WsView ws = bind_moe_t3_ws(workspace, hidden_size, intermediate_size);

    moe_t3_dedup_kernel<<<1, 32, 0, stream>>>(topk_ids, topk_weights, shared_weight, ws.utable);
    CUDA_CHECK(cudaGetLastError());

    const dim3 grid_ex(16u, static_cast<unsigned>(kMaxUniqueRouted + 2), 1u);
    moe_t3_gate_up_kernel<<<grid_ex, 128, 0, stream>>>(
        X, ws.utable,
        weights.routed_gate_up_q2, weights.routed_gate_up_scale, weights.routed_gate_up_stride_bytes,
        weights.shared_gate_up_nvfp4, weights.shared_gate_up_scale,
        ws.act_buf, hidden_size, intermediate_size);
    CUDA_CHECK(cudaGetLastError());

    moe_t3_down_kernel<<<grid_ex, 128, 0, stream>>>(
        ws.utable,
        weights.routed_down_q2, weights.routed_down_scale, weights.routed_down_stride_bytes,
        weights.shared_down_nvfp4, weights.shared_down_scale,
        ws.act_buf, ws.partial_y, hidden_size, intermediate_size);
    CUDA_CHECK(cudaGetLastError());

    const int reduce_blocks = qwen4::div_up(3 * (hidden_size >> 2), 128);
    moe_t3_reduce_kernel<<<reduce_blocks, 128, 0, stream>>>(
        ws.utable, ws.partial_y, residual, Y_out, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

// =============================================================================
// Complete T=3 Layer Verification Step & Exact 30-Layer Rejection Replay
// =============================================================================
std::size_t qwen4_verify_t3_scratch_bytes() {
    std::size_t off = 0;
    auto add = [&](std::size_t bytes) { off = align_up(off, 256u) + bytes; };
    add(3u * 4u * 2048u * sizeof(__nv_bfloat16));                                 // R_mid
    add(3u * 2048u * sizeof(__nv_bfloat16));                                      // x_branch
    add(3u * 2048u * sizeof(__nv_bfloat16));                                      // y_branch
    add(3u * 8192u * sizeof(__nv_bfloat16));                                      // gdn_qkv_raw
    add(3u * 8192u * sizeof(__nv_bfloat16));                                      // gdn_qkv_conv
    add(3u * 4096u * sizeof(__nv_bfloat16));                                      // gdn_z
    add(3u * 32u * sizeof(__nv_bfloat16));                                        // gdn_a
    add(3u * 32u * sizeof(__nv_bfloat16));                                        // gdn_b
    add(3u * 4096u * sizeof(__nv_bfloat16));                                      // gdn_o
    add(3u * 4096u * sizeof(__nv_bfloat16));                                      // qsa_q
    add(3u * 512u * sizeof(__nv_bfloat16));                                       // qsa_k
    add(3u * 512u * sizeof(__nv_bfloat16));                                       // qsa_v
    add(3u * 4096u * sizeof(__nv_bfloat16));                                      // qsa_o
    add(qsa_sparse_verify_t3_workspace_bytes(16, 256, 18));                       // qsa_splitk_ws
    add(3u * 256u * sizeof(float));                                               // router_logits
    add(sizeof(int));                                                             // router_counter
    add(3u * 8u * sizeof(int));                                                   // topk_ids
    add(3u * 8u * sizeof(float));                                                 // topk_weights
    add(moe_decode_q2g32_t3_workspace_bytes(2048, 512));                          // moe_t3_ws
    add(3u * 16u * sizeof(float));                                                // H_res_bcast
    add(3u * 4u * sizeof(float));                                                 // H_pre_bcast
    add(3u * 4u * sizeof(float));                                                 // H_post_bcast
    add(30u * 3u * 8192u * sizeof(__nv_bfloat16));                                // replay_gdn_qkv_raw
    add(30u * 3u * 32u * sizeof(__nv_bfloat16));                                  // replay_gdn_a
    add(30u * 3u * 32u * sizeof(__nv_bfloat16));                                  // replay_gdn_b
    return align_up(off, 256u);
}

Qwen4VerifyT3Scratch qwen4_bind_verify_t3_scratch(void* base_ptr) {
    auto* p = static_cast<std::uint8_t*>(base_ptr);
    std::size_t off = 0;
    auto alloc = [&](std::size_t bytes) -> void* {
        off = align_up(off, 256u);
        void* ptr = p + off;
        off += bytes;
        return ptr;
    };
    Qwen4VerifyT3Scratch s{};
    s.R_mid              = static_cast<__nv_bfloat16*>(alloc(3u * 4u * 2048u * sizeof(__nv_bfloat16)));
    s.x_branch           = static_cast<__nv_bfloat16*>(alloc(3u * 2048u * sizeof(__nv_bfloat16)));
    s.y_branch           = static_cast<__nv_bfloat16*>(alloc(3u * 2048u * sizeof(__nv_bfloat16)));
    s.gdn_qkv_raw        = static_cast<__nv_bfloat16*>(alloc(3u * 8192u * sizeof(__nv_bfloat16)));
    s.gdn_qkv_conv       = static_cast<__nv_bfloat16*>(alloc(3u * 8192u * sizeof(__nv_bfloat16)));
    s.gdn_z              = static_cast<__nv_bfloat16*>(alloc(3u * 4096u * sizeof(__nv_bfloat16)));
    s.gdn_a              = static_cast<__nv_bfloat16*>(alloc(3u * 32u * sizeof(__nv_bfloat16)));
    s.gdn_b              = static_cast<__nv_bfloat16*>(alloc(3u * 32u * sizeof(__nv_bfloat16)));
    s.gdn_o              = static_cast<__nv_bfloat16*>(alloc(3u * 4096u * sizeof(__nv_bfloat16)));
    s.qsa_q              = static_cast<__nv_bfloat16*>(alloc(3u * 4096u * sizeof(__nv_bfloat16)));
    s.qsa_k              = static_cast<__nv_bfloat16*>(alloc(3u * 512u * sizeof(__nv_bfloat16)));
    s.qsa_v              = static_cast<__nv_bfloat16*>(alloc(3u * 512u * sizeof(__nv_bfloat16)));
    s.qsa_o              = static_cast<__nv_bfloat16*>(alloc(3u * 4096u * sizeof(__nv_bfloat16)));
    s.qsa_splitk_ws      = alloc(qsa_sparse_verify_t3_workspace_bytes(16, 256, 18));
    s.router_logits      = static_cast<float*>(alloc(3u * 256u * sizeof(float)));
    s.router_counter     = static_cast<int*>(alloc(sizeof(int)));
    s.topk_ids           = static_cast<int*>(alloc(3u * 8u * sizeof(int)));
    s.topk_weights       = static_cast<float*>(alloc(3u * 8u * sizeof(float)));
    s.moe_t3_ws          = alloc(moe_decode_q2g32_t3_workspace_bytes(2048, 512));
    s.H_res_bcast        = static_cast<float*>(alloc(3u * 16u * sizeof(float)));
    s.H_pre_bcast        = static_cast<float*>(alloc(3u * 4u * sizeof(float)));
    s.H_post_bcast       = static_cast<float*>(alloc(3u * 4u * sizeof(float)));
    s.replay_gdn_qkv_raw = static_cast<__nv_bfloat16*>(alloc(30u * 3u * 8192u * sizeof(__nv_bfloat16)));
    s.replay_gdn_a       = static_cast<__nv_bfloat16*>(alloc(30u * 3u * 32u * sizeof(__nv_bfloat16)));
    s.replay_gdn_b       = static_cast<__nv_bfloat16*>(alloc(30u * 3u * 32u * sizeof(__nv_bfloat16)));
    return s;
}

void qwen4_layer_verify_t3_step(
    const __nv_bfloat16* R_in,
    __nv_bfloat16* R_out,
    const qwen4::moe::Qwen4LayerWeights& w,
    float* gdn_state,
    __nv_bfloat16* gdn_conv_state,
    __nv_bfloat16* qsa_k_cache,
    __nv_bfloat16* qsa_v_cache,
    const int32_t* qsa_top_groups,
    int ring_pos,
    int seq_pos,
    int qsa_num_selected_groups,
    int gdn_layer_idx,
    Qwen4VerifyT3Scratch& sc,
    const int* override_topk_ids,
    const float* override_topk_weights,
    cudaStream_t stream) {
    // 1. Pre-Attention 4-Stream HC + RMSNorm for all 3 tokens (1 launch, shared H)
    hc_rmsnorm_mix_t3_shared_h_kernel<<<3, 256, 0, stream>>>(
        R_in, w.gamma_attn, w.H_res_attn, w.H_pre_attn,
        sc.R_mid, sc.x_branch, qwen4::cfg::kRmsNormEps);
    CUDA_CHECK(cudaGetLastError());

    // 2. Sequence Mixer (GDN or QSA)
    if (!w.is_qsa) {
        // Write directly into per-layer replay tape if gdn_layer_idx >= 0 (ZERO extra copy!)
        __nv_bfloat16* qkv_raw_dst = (gdn_layer_idx >= 0)
            ? (sc.replay_gdn_qkv_raw + static_cast<std::size_t>(gdn_layer_idx) * (3u * 8192u))
            : sc.gdn_qkv_raw;
        __nv_bfloat16* a_dst = (gdn_layer_idx >= 0)
            ? (sc.replay_gdn_a + static_cast<std::size_t>(gdn_layer_idx) * (3u * 32u))
            : sc.gdn_a;
        __nv_bfloat16* b_dst = (gdn_layer_idx >= 0)
            ? (sc.replay_gdn_b + static_cast<std::size_t>(gdn_layer_idx) * (3u * 32u))
            : sc.gdn_b;

        gemm_nvfp4_w4a16_t3_repacked(sc.x_branch, w.gdn_W_qkv_repacked, w.gdn_W_qkv_ts, qkv_raw_dst, 8192, 2048, stream);
        gemm_nvfp4_w4a16_t3_repacked(sc.x_branch, w.gdn_W_z_repacked,   w.gdn_W_z_ts,   sc.gdn_z,    4096, 2048, stream);
        gdn_wa_wb_tn_bf16(sc.x_branch, w.gdn_W_a, w.gdn_W_b, a_dst, b_dst, 3, stream);

        gdn_conv1d_tn_ring(qkv_raw_dst, w.gdn_conv_w, w.gdn_conv_b, gdn_conv_state, sc.gdn_qkv_conv, 3, 8192, ring_pos, stream);

        // Register-resident 3-step GDN scan + fused z_gate sigmoid (reads 2 MiB state ONCE!)
        gdn_decode_t3_fused(
            sc.gdn_qkv_conv,
            sc.gdn_qkv_conv + 2048,
            sc.gdn_qkv_conv + 4096,
            a_dst, b_dst, w.gdn_A_log, w.gdn_dt_bias,
            sc.gdn_z,
            gdn_state, gdn_state, sc.gdn_o,
            16, 32, /*qkv_tok_stride_elems=*/8192,
            0.0f, qwen4::seq::kGdnL2NormEps, stream);

        gemm_nvfp4_w4a16_t3_repacked(sc.gdn_o, w.gdn_W_o_repacked, w.gdn_W_o_ts, sc.y_branch, 2048, 4096, stream);
    } else {
        gemm_nvfp4_w4a16_t3_repacked(sc.x_branch, w.qsa_W_q_repacked, w.qsa_W_q_ts, sc.qsa_q, 4096, 2048, stream);
        gemm_nvfp4_w4a16_t3_repacked(sc.x_branch, w.qsa_W_k_repacked, w.qsa_W_k_ts, sc.qsa_k,  512, 2048, stream);
        gemm_nvfp4_w4a16_t3_repacked(sc.x_branch, w.qsa_W_v_repacked, w.qsa_W_v_ts, sc.qsa_v,  512, 2048, stream);

        qwen4::seq::qsa_apply_partial_rope_inplace(sc.qsa_q, 3, 16, 256, 64, seq_pos, 10000000.0f, stream);
        qwen4::seq::qsa_apply_partial_rope_inplace(sc.qsa_k, 3,  2, 256, 64, seq_pos, 10000000.0f, stream);

        qsa_kv_append_tn(sc.qsa_k, sc.qsa_v, qsa_k_cache, qsa_v_cache, 3, seq_pos, 2, 256, stream);

        const int split_k = std::min(18, std::max(1, qsa_num_selected_groups));
        qsa_sparse_verify_t3(
            sc.qsa_q, qsa_k_cache, qsa_v_cache, qsa_top_groups, sc.qsa_o, sc.qsa_splitk_ws,
            qsa_num_selected_groups, seq_pos, 16, 2, 256, split_k, 0.0f, stream);

        gemm_nvfp4_w4a16_t3_repacked(sc.qsa_o, w.qsa_W_o_repacked, w.qsa_W_o_ts, sc.y_branch, 2048, 4096, stream);
    }

    // 3+4. Fused Post-Attention HC Residual Inject + Pre-MoE 4-Stream HC + RMSNorm (-40 launches across 40L!)
    hc_inject_rmsnorm_mix_t3_shared_h_kernel<<<3, 256, 0, stream>>>(
        sc.R_mid, sc.y_branch, w.H_post_attn,
        w.gamma_moe, w.H_res_moe, w.H_pre_moe,
        R_out, sc.x_branch, qwen4::cfg::kRmsNormEps);
    CUDA_CHECK(cudaGetLastError());

    // 5. Fused T=3 256-Expert Router (reads W_router ONCE for all 3 tokens!)
    moe_router_t3_topk8_fused(
        sc.x_branch, w.W_router, sc.router_logits, sc.router_counter,
        sc.topk_ids, sc.topk_weights, stream);

    // 6. Real T=3 Deduplicated Q2_G32 + NVFP4 Shared MoE
    const int* use_ids     = (override_topk_ids != nullptr) ? override_topk_ids : sc.topk_ids;
    const float* use_wts   = (override_topk_weights != nullptr) ? override_topk_weights : sc.topk_weights;
    moe_decode_q2g32_t3_fused(
        sc.x_branch, use_ids, use_wts, w.d_shared_weight,
        w.moe_q2g32, nullptr, sc.y_branch, sc.moe_t3_ws,
        qwen4::moe::kQwen4Hidden, qwen4::moe::kQwen4Intermediate, stream);

    // 7. Post-MoE HC Residual Inject
    hc_residual_inject_t3_shared_h_kernel<<<3, 256, 0, stream>>>(R_out, sc.y_branch, w.H_post_moe);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_bank30_rewind_and_replay_accepted(
    qwen4::moe::GdnStateBank30& bank,
    const qwen4::moe::Qwen4LayerWeights* all_40_layers,
    const Qwen4VerifyT3Scratch& sc,
    int n_accepted,
    cudaStream_t stream) {
    // 1. Exact 5.4 0-bit-diff rewind of all 30 GDN FP32 states + 30 Conv1D ring buffers + ring_pos
    qwen4::moe::gdn_bank30_rewind(bank, stream);
    if (n_accepted <= 0) return;

    // 2. Replay ONLY the n_accepted (1 or 2) steps through all 30 GDN layers using the replay tape
    //    (ZERO GEMVs, ZERO MoE, ZERO QSA, ZERO LM Head -> ~0.31 ms total, 0-bit-diff state!)
    const int start_ring = bank.ring_pos;
    int gdn_idx = 0;
    for (int l = 0; l < qwen4::moe::kQwen4TotalLayers; ++l) {
        const auto& w = all_40_layers[l];
        if (w.is_qsa) continue;

        float* s_l = bank.gdn_states + static_cast<std::size_t>(gdn_idx) * (32u * 128u * 128u);
        __nv_bfloat16* c_l = bank.conv_states + static_cast<std::size_t>(gdn_idx) * (4u * 8192u);
        const __nv_bfloat16* qkv_raw = sc.replay_gdn_qkv_raw + static_cast<std::size_t>(gdn_idx) * (3u * 8192u);
        const __nv_bfloat16* a_raw   = sc.replay_gdn_a       + static_cast<std::size_t>(gdn_idx) * (3u * 32u);
        const __nv_bfloat16* b_raw   = sc.replay_gdn_b       + static_cast<std::size_t>(gdn_idx) * (3u * 32u);

        gdn_conv1d_tn_ring(qkv_raw, w.gdn_conv_w, w.gdn_conv_b, c_l, sc.gdn_qkv_conv, n_accepted, 8192, start_ring, stream);
        gdn_decode_tn_fused(
            sc.gdn_qkv_conv,
            sc.gdn_qkv_conv + 2048,
            sc.gdn_qkv_conv + 4096,
            a_raw, b_raw, w.gdn_A_log, w.gdn_dt_bias,
            nullptr,
            s_l, s_l, sc.gdn_o,
            n_accepted, 16, 32, /*qkv_tok_stride_elems=*/8192,
            0.0f, qwen4::seq::kGdnL2NormEps, stream);
        ++gdn_idx;
    }
    bank.ring_pos = (start_ring + n_accepted) & 3;
}

}  // namespace qwen4::mtp
