#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemv.cuh"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

// =============================================================================
// Blackwell sm_120a Native PTX Dequantization Helpers
//   - FP8 E4M3x2 -> FP16x2: cvt.rn.f16x2.e4m3x2 (exact, hardware native)
//   - FP4 E2M1x2 -> FP16x2: cvt.rn.f16x2.e2m1x2 (exact, Blackwell sm_120a native)
// =============================================================================

__device__ __forceinline__ float2 bf16x2_u32_to_float2(std::uint32_t bits) {
    __nv_bfloat162 v;
    std::memcpy(&v, &bits, sizeof(v));
    return __bfloat1622float2(v);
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
    h0 = __float2half2_rn(0.0f);
    h1 = __float2half2_rn(0.0f);
#endif
}

__device__ __forceinline__ float2 decode_e4m3x2_to_float2(std::uint16_t packed) {
#if defined(__CUDA_ARCH__)
    unsigned int r0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n\t" : "=r"(r0) : "h"(packed));
    __half2 h0;
    std::memcpy(&h0, &r0, sizeof(h0));
    return __half22float2(h0);
#else
    return make_float2(0.0f, 0.0f);
#endif
}

__device__ __forceinline__ float decode_e4m3_to_float(std::uint8_t byte) {
    return decode_e4m3x2_to_float2(static_cast<std::uint16_t>(byte)).x;
}

__device__ __forceinline__ void decode_e2m1x8_to_half2x4(
    std::uint32_t packed,
    __half2& h0,
    __half2& h1,
    __half2& h2,
    __half2& h3) {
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
    std::memcpy(&h0, &r0, sizeof(h0));
    std::memcpy(&h1, &r1, sizeof(h1));
    std::memcpy(&h2, &r2, sizeof(h2));
    std::memcpy(&h3, &r3, sizeof(h3));
#else
    h0 = h1 = h2 = h3 = __float2half2_rn(0.0f);
#endif
}

__device__ __forceinline__ float2 decode_e2m1x2_to_float2(std::uint8_t byte) {
#if defined(__CUDA_ARCH__)
    unsigned int r0;
    unsigned short tmp = static_cast<unsigned short>(byte);
    asm("{ .reg .b8 b0, bz;\n\t"
        "mov.b16 {b0, bz}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t}"
        : "=r"(r0)
        : "h"(tmp));
    __half2 h0;
    std::memcpy(&h0, &r0, sizeof(h0));
    return __half22float2(h0);
#else
    return make_float2(0.0f, 0.0f);
#endif
}

__device__ __forceinline__ float fma_e4m3x4_f2x2(
    std::uint32_t w_packed,
    const float2& x0,
    const float2& x1,
    float acc) {
    __half2 h0, h1;
    decode_e4m3x4_to_half2x2(w_packed, h0, h1);
    const float2 w0 = __half22float2(h0);
    const float2 w1 = __half22float2(h1);
    acc = fmaf(w0.x, x0.x, acc);
    acc = fmaf(w0.y, x0.y, acc);
    acc = fmaf(w1.x, x1.x, acc);
    acc = fmaf(w1.y, x1.y, acc);
    return acc;
}

__device__ __forceinline__ float dot_e2m1x8_f2x4(
    std::uint32_t w_packed,
    const float2& x0,
    const float2& x1,
    const float2& x2,
    const float2& x3) {
    __half2 h0, h1, h2, h3;
    decode_e2m1x8_to_half2x4(w_packed, h0, h1, h2, h3);
    const float2 w0 = __half22float2(h0);
    const float2 w1 = __half22float2(h1);
    const float2 w2 = __half22float2(h2);
    const float2 w3 = __half22float2(h3);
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

__device__ __forceinline__ float dot_e2m1x8_uint4x(std::uint32_t w_packed, uint4 xv) {
    const float2 x0 = bf16x2_u32_to_float2(xv.x);
    const float2 x1 = bf16x2_u32_to_float2(xv.y);
    const float2 x2 = bf16x2_u32_to_float2(xv.z);
    const float2 x3 = bf16x2_u32_to_float2(xv.w);
    return dot_e2m1x8_f2x4(w_packed, x0, x1, x2, x3);
}

__device__ __forceinline__ uint4 ldg_nc_no_alloc_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n\t"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ std::uint32_t ldg_nc_no_alloc_u32(const std::uint32_t* ptr) {
#if defined(__CUDA_ARCH__)
    std::uint32_t v;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n\t"
        : "=r"(v)
        : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    constexpr unsigned kFullMask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, offset);
    }
    return v;
}

// =============================================================================
// Repacked NVFP4 Layout Definition (v5c): Fused Tile-4x256
//
// Each 576-byte tile stores 4 rows x 256 K-elements of NVFP4 weights + scales:
//   - weights[32] (512 B = 32 * uint4):
//       lane l loads weights[l] with a single 100% coalesced LDG.E.128:
//         .x = row+0, k in [l*8 .. l*8+7] (8 E2M1 nibbles = 4 B)
//         .y = row+1, k in [l*8 .. l*8+7]
//         .z = row+2, k in [l*8 .. l*8+7]
//         .w = row+3, k in [l*8 .. l*8+7]
//   - scales[16] (64 B = 16 * uint32_t):
//       group g = l >> 1 (shared by lanes 2g and 2g+1, covering 16 elements):
//       scales[g] packs 4 FP8 E4M3 scales in bytes [0..3] for rows [0..3].
//       All 32 lanes read scales[l >> 1] = 64 contiguous bytes (2 full 32B sectors).
//
// Zero padding bytes when N % 4 == 0 and K % 256 == 0 (576 B == 512 B + 64 B).
// Alignment: 576 B is a multiple of 64 B, 32 B, and 16 B.
// =============================================================================
constexpr int kRepackTileRows = 4;
constexpr int kRepackTileK = 256;

struct alignas(16) Nvfp4Tile4x256 {
    uint4 weights[32];
    std::uint32_t scales[16];
};
static_assert(sizeof(Nvfp4Tile4x256) == 576, "Nvfp4Tile4x256 must be exactly 576 bytes (0% padding)");

}  // namespace

// =============================================================================
// v5a: FP8 E4M3 W8A16 GEMV Kernel
//   - 1 LDG.E.128 (uint4) loads 16 FP8 weights per lane.
//   - Register-level dequant via native sm_120a cvt.rn.f16x2.e4m3x2 -> FP32 FMA.
//   - Multi-row x register reuse (R = 1, 2, 4) + SmallBlk (W = 2, 4).
//   - Zero SMEM, zero barriers, zero spills.
// =============================================================================
template <int kRowsPerWarp, int kWarpsPerBlock>
__global__ void gemv_fp8_w8a16_v5_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ W_fp8,
    const float* __restrict__ scale_row,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    constexpr int kWarpSize = 32;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;

    if (row_base >= N) {
        return;
    }

    float acc[kRowsPerWarp];
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        acc[r] = 0.0f;
    }

    const bool full_rows = (row_base + kRowsPerWarp <= N);
    const std::uint8_t* w_row0 =
        W_fp8 + static_cast<std::size_t>(row_base) * static_cast<std::size_t>(K);

    const bool aligned_16b =
        (((reinterpret_cast<std::uintptr_t>(w_row0) | reinterpret_cast<std::uintptr_t>(x)) & 15u) == 0u) &&
        ((kRowsPerWarp == 1) || ((K & 15) == 0));

    if (full_rows && aligned_16b) {
        const int k_vec = K >> 4;  // 16 FP8 (16 B) per uint4
        const uint4* x_vec = reinterpret_cast<const uint4*>(x);
        const uint4* w_vec0 = reinterpret_cast<const uint4*>(w_row0);
        const std::size_t stride_vec = static_cast<std::size_t>(k_vec);

        for (int idx = lane; idx < k_vec; idx += kWarpSize) {
            const uint4 x_lo = x_vec[static_cast<std::size_t>(idx) * 2u];
            const uint4 x_hi = x_vec[static_cast<std::size_t>(idx) * 2u + 1u];

            uint4 wv[kRowsPerWarp];
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                wv[r] = w_vec0[static_cast<std::size_t>(r) * stride_vec + static_cast<std::size_t>(idx)];
            }

            // Process 4 elements at a time across all R rows to keep live x regs minimal (4 floats)
            {
                const float2 xf0 = bf16x2_u32_to_float2(x_lo.x);
                const float2 xf1 = bf16x2_u32_to_float2(x_lo.y);
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    acc[r] = fma_e4m3x4_f2x2(wv[r].x, xf0, xf1, acc[r]);
                }
            }
            {
                const float2 xf0 = bf16x2_u32_to_float2(x_lo.z);
                const float2 xf1 = bf16x2_u32_to_float2(x_lo.w);
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    acc[r] = fma_e4m3x4_f2x2(wv[r].y, xf0, xf1, acc[r]);
                }
            }
            {
                const float2 xf0 = bf16x2_u32_to_float2(x_hi.x);
                const float2 xf1 = bf16x2_u32_to_float2(x_hi.y);
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    acc[r] = fma_e4m3x4_f2x2(wv[r].z, xf0, xf1, acc[r]);
                }
            }
            {
                const float2 xf0 = bf16x2_u32_to_float2(x_hi.z);
                const float2 xf1 = bf16x2_u32_to_float2(x_hi.w);
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    acc[r] = fma_e4m3x4_f2x2(wv[r].w, xf0, xf1, acc[r]);
                }
            }
        }

        if constexpr (kRowsPerWarp == 1) {
            for (int k = (k_vec << 4) + lane; k < K; k += kWarpSize) {
                acc[0] = fmaf(decode_e4m3_to_float(w_row0[k]), __bfloat162float(x[k]), acc[0]);
            }
        }
    } else {
        for (int k = lane; k < K; k += kWarpSize) {
            const float xf = __bfloat162float(x[k]);
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row_base + r;
                if (row < N) {
                    const std::size_t off =
                        static_cast<std::size_t>(row) * static_cast<std::size_t>(K) +
                        static_cast<std::size_t>(k);
                    acc[r] = fmaf(decode_e4m3_to_float(W_fp8[off]), xf, acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        acc[r] = warp_reduce_sum(acc[r]);
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row_base + r;
            if (row < N) {
                y[row] = __float2bfloat16(acc[r] * scale_row[row]);
            }
        }
    }
}

// =============================================================================
// v5b: NVFP4 E2M1 W4A16 GEMV Kernel — Naive Separate Row-Major Layout
//   - W_fp4: [N, K/2] row-major, scales: separate [N, K/16] row-major.
//   - Main loop: 1 LDG.E.128 (uint4 = 32 NVFP4) + 1 separate LDG.E.U16 (2 scales)
//     + 4 stride-64B LDG.E.128 loads of x.
//   - Same Blackwell sm_120a native cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2 PTX
//     as v5c so the v5b vs v5c delta isolates pure memory-layout impact.
//   - Zero SMEM, zero barriers, zero spills.
// =============================================================================
template <int kWarpsPerBlock>
__global__ void gemv_nvfp4_w4a16_v5_naive_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    constexpr int kWarpSize = 32;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;

    if (row >= N) {
        return;
    }

    const std::size_t row_w_bytes = static_cast<std::size_t>(K >> 1);
    const std::size_t row_s_bytes = static_cast<std::size_t>(K >> 4);
    const std::uint8_t* w_row = W_fp4 + static_cast<std::size_t>(row) * row_w_bytes;
    const std::uint8_t* s_row = scales + static_cast<std::size_t>(row) * row_s_bytes;

    float acc = 0.0f;

    const bool aligned_16b =
        (((reinterpret_cast<std::uintptr_t>(w_row) | reinterpret_cast<std::uintptr_t>(x)) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(s_row) & 1u) == 0u) &&
        ((K & 31) == 0);

    if (aligned_16b) {
        const int k_vec = K >> 5;  // 32 NVFP4 (16 B) per uint4, 2 scale bytes per uint16_t
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        const std::uint16_t* s_u16 = reinterpret_cast<const std::uint16_t*>(s_row);
        const uint4* x_vec = reinterpret_cast<const uint4*>(x);

        for (int idx = lane; idx < k_vec; idx += kWarpSize) {
            const uint4 wv = w_vec[idx];
            const std::uint16_t s_pair = s_u16[idx];
            const float2 sf = decode_e4m3x2_to_float2(s_pair);

            const std::size_t x_base = static_cast<std::size_t>(idx) * 4u;
            const uint4 xv0 = x_vec[x_base + 0u];
            const uint4 xv1 = x_vec[x_base + 1u];
            const uint4 xv2 = x_vec[x_base + 2u];
            const uint4 xv3 = x_vec[x_base + 3u];

            // Group 0: elements [idx*32 + 0 .. 15]
            const float d0 = dot_e2m1x8_uint4x(wv.x, xv0) + dot_e2m1x8_uint4x(wv.y, xv1);
            acc = fmaf(d0, sf.x, acc);

            // Group 1: elements [idx*32 + 16 .. 31]
            const float d1 = dot_e2m1x8_uint4x(wv.z, xv2) + dot_e2m1x8_uint4x(wv.w, xv3);
            acc = fmaf(d1, sf.y, acc);
        }
    } else {
        // Fallback for K % 32 != 0 (requires K % 16 == 0)
        const int num_groups = K >> 4;
        for (int g = lane; g < num_groups; g += kWarpSize) {
            const float sc = decode_e4m3_to_float(s_row[g]);
            float d = 0.0f;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int k0 = (g << 4) + (b << 1);
                const float2 wf = decode_e2m1x2_to_float2(w_row[(g << 3) + b]);
                d = fmaf(wf.x, __bfloat162float(x[k0]), d);
                d = fmaf(wf.y, __bfloat162float(x[k0 + 1]), d);
            }
            acc = fmaf(d, sc, acc);
        }
    }

    acc = warp_reduce_sum(acc);

    if (lane == 0) {
        y[row] = __float2bfloat16(acc * tensor_scale);
    }
}

// =============================================================================
// v5c: NVFP4 E2M1 W4A16 GEMV Kernel — Weight Repack Fused Tile-4x256 Layout
//
// Layout wins over v5b (with identical PTX dequant & FP32 FMA math):
//   1. Weights + scales fused in one contiguous 576-byte tile (single linear stream).
//   2. 32 lanes read weights[lane] (512 B = 4 cache lines, 100% coalesced LDG.E.128)
//      and scales[lane >> 1] (64 B = 2 full 32B sectors, 100% coalesced LDG.E.U32).
//   3. 32 lanes read x_vec[kt*32 + lane] (512 B, 100% coalesced LDG.E.128 — eliminates
//      v5b's stride-64B x traffic) and reuse those 8 x floats across 4 rows (16x less
//      L1TEX x sector traffic).
//   4. All 32 lanes stay 100% active even on short K = 512 (2 tiles x 256).
//   5. Optional in-CTA multi-warp K-splitting (kWarpsPerRowGroup > 1) feeds all 36 SMs
//      on small N = 512 without a second Split-K kernel launch!
// =============================================================================
template <int kWarpsPerBlock, int kWarpsPerRowGroup>
__global__ void gemv_nvfp4_w4a16_v5_repacked_kernel(
    const __nv_bfloat16* __restrict__ x,
    const Nvfp4Tile4x256* __restrict__ tiles,
    float tensor_scale,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    static_assert(kWarpsPerBlock % kWarpsPerRowGroup == 0,
                  "kWarpsPerBlock must be a multiple of kWarpsPerRowGroup");
    constexpr int kRowGroupsPerBlock = kWarpsPerBlock / kWarpsPerRowGroup;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_rg = warp_id / kWarpsPerRowGroup;
    const int k_warp = warp_id % kWarpsPerRowGroup;
    const int rg = blockIdx.x * kRowGroupsPerBlock + local_rg;
    const int row_base = rg * kRepackTileRows;

    if (row_base >= N) {
        return;
    }

    const int num_k_tiles = (K + kRepackTileK - 1) / kRepackTileK;
    const Nvfp4Tile4x256* rg_tiles = tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_k_tiles);
    const int scale_idx = lane >> 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const bool k_aligned_256 =
        ((K & 255) == 0) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);

    if (k_aligned_256) {
        const uint4* x_vec = reinterpret_cast<const uint4*>(x);

        #pragma unroll 2
        for (int kt = k_warp; kt < num_k_tiles; kt += kWarpsPerRowGroup) {
            const Nvfp4Tile4x256& tile = rg_tiles[kt];
            const uint4 w = ldg_nc_no_alloc_u4(&tile.weights[lane]);
            const std::uint32_t s4 = ldg_nc_no_alloc_u32(&tile.scales[scale_idx]);
            const uint4 xv = x_vec[static_cast<std::size_t>(kt) * 32u + static_cast<std::size_t>(lane)];

            // Decode 4 rows' FP8 scales with 2 native cvt.rn.f16x2.e4m3x2 instructions
            __half2 sh0, sh1;
            decode_e4m3x4_to_half2x2(s4, sh0, sh1);
            const float2 s01 = __half22float2(sh0);
            const float2 s23 = __half22float2(sh1);

            // Convert 8 BF16 activations ONCE and reuse across all 4 rows
            const float2 x0 = bf16x2_u32_to_float2(xv.x);
            const float2 x1 = bf16x2_u32_to_float2(xv.y);
            const float2 x2 = bf16x2_u32_to_float2(xv.z);
            const float2 x3 = bf16x2_u32_to_float2(xv.w);

            acc0 = fmaf(dot_e2m1x8_f2x4(w.x, x0, x1, x2, x3), s01.x, acc0);
            acc1 = fmaf(dot_e2m1x8_f2x4(w.y, x0, x1, x2, x3), s01.y, acc1);
            acc2 = fmaf(dot_e2m1x8_f2x4(w.z, x0, x1, x2, x3), s23.x, acc2);
            acc3 = fmaf(dot_e2m1x8_f2x4(w.w, x0, x1, x2, x3), s23.y, acc3);
        }
    } else {
        // Tail-safe path for K not divisible by 256 (padded tile weights & scales are 0)
        for (int kt = k_warp; kt < num_k_tiles; kt += kWarpsPerRowGroup) {
            const Nvfp4Tile4x256& tile = rg_tiles[kt];
            const uint4 w = ldg_nc_no_alloc_u4(&tile.weights[lane]);
            const std::uint32_t s4 = ldg_nc_no_alloc_u32(&tile.scales[scale_idx]);

            __half2 sh0, sh1;
            decode_e4m3x4_to_half2x2(s4, sh0, sh1);
            const float2 s01 = __half22float2(sh0);
            const float2 s23 = __half22float2(sh1);

            const int k0 = kt * kRepackTileK + lane * 8;
            auto load_x = [&](int idx) -> float {
                return (idx < K) ? __bfloat162float(x[idx]) : 0.0f;
            };
            const float2 x0 = make_float2(load_x(k0 + 0), load_x(k0 + 1));
            const float2 x1 = make_float2(load_x(k0 + 2), load_x(k0 + 3));
            const float2 x2 = make_float2(load_x(k0 + 4), load_x(k0 + 5));
            const float2 x3 = make_float2(load_x(k0 + 6), load_x(k0 + 7));

            acc0 = fmaf(dot_e2m1x8_f2x4(w.x, x0, x1, x2, x3), s01.x, acc0);
            acc1 = fmaf(dot_e2m1x8_f2x4(w.y, x0, x1, x2, x3), s01.y, acc1);
            acc2 = fmaf(dot_e2m1x8_f2x4(w.z, x0, x1, x2, x3), s23.x, acc2);
            acc3 = fmaf(dot_e2m1x8_f2x4(w.w, x0, x1, x2, x3), s23.y, acc3);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    acc2 = warp_reduce_sum(acc2);
    acc3 = warp_reduce_sum(acc3);

    if constexpr (kWarpsPerRowGroup == 1) {
        if (lane == 0) {
            const float y0 = acc0 * tensor_scale;
            const float y1 = acc1 * tensor_scale;
            const float y2 = acc2 * tensor_scale;
            const float y3 = acc3 * tensor_scale;
            if (row_base + 3 < N && ((reinterpret_cast<std::uintptr_t>(y + row_base) & 7u) == 0u)) {
                const __nv_bfloat162 b01 = __floats2bfloat162_rn(y0, y1);
                const __nv_bfloat162 b23 = __floats2bfloat162_rn(y2, y3);
                uint2 packed;
                std::memcpy(&packed.x, &b01, sizeof(packed.x));
                std::memcpy(&packed.y, &b23, sizeof(packed.y));
                *reinterpret_cast<uint2*>(y + row_base) = packed;
            } else {
                if (row_base + 0 < N) y[row_base + 0] = __float2bfloat16(y0);
                if (row_base + 1 < N) y[row_base + 1] = __float2bfloat16(y1);
                if (row_base + 2 < N) y[row_base + 2] = __float2bfloat16(y2);
                if (row_base + 3 < N) y[row_base + 3] = __float2bfloat16(y3);
            }
        }
    } else {
        // Tiny in-CTA cross-warp reduction (no Stage-2 kernel launch!)
        __shared__ float smem[kRowGroupsPerBlock][kWarpsPerRowGroup][kRepackTileRows];
        if (lane == 0) {
            smem[local_rg][k_warp][0] = acc0;
            smem[local_rg][k_warp][1] = acc1;
            smem[local_rg][k_warp][2] = acc2;
            smem[local_rg][k_warp][3] = acc3;
        }
        __syncthreads();

        if (k_warp == 0 && lane < kRepackTileRows) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarpsPerRowGroup; ++w) {
                total += smem[local_rg][w][lane];
            }
            const int row = row_base + lane;
            if (row < N) {
                y[row] = __float2bfloat16(total * tensor_scale);
            }
        }
    }
}

// =============================================================================
// Host Repack / Unpack Utilities (100% Lossless)
// =============================================================================
std::size_t gemv_nvfp4_v5_repacked_bytes(int N, int K) {
    if (N <= 0 || K <= 0) {
        return 0;
    }
    const std::size_t num_rg = static_cast<std::size_t>(qwen4::div_up(N, kRepackTileRows));
    const std::size_t num_kt = static_cast<std::size_t>(qwen4::div_up(K, kRepackTileK));
    return num_rg * num_kt * sizeof(Nvfp4Tile4x256);
}

void repack_nvfp4_weights_host(
    const std::uint8_t* W_fp4,
    const std::uint8_t* scales,
    std::uint8_t* repacked_out,
    int N,
    int K) {
    if (N <= 0 || K <= 0) {
        return;
    }
    if ((K & 15) != 0) {
        std::fprintf(stderr, "[ERROR] repack_nvfp4_weights_host: K=%d must be divisible by 16\n", K);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }

    const int num_rg = qwen4::div_up(N, kRepackTileRows);
    const int num_kt = qwen4::div_up(K, kRepackTileK);
    const std::size_t row_w_bytes = static_cast<std::size_t>(K >> 1);
    const std::size_t row_s_bytes = static_cast<std::size_t>(K >> 4);

    auto* tiles = reinterpret_cast<Nvfp4Tile4x256*>(repacked_out);
    std::memset(tiles, 0, static_cast<std::size_t>(num_rg) * static_cast<std::size_t>(num_kt) * sizeof(Nvfp4Tile4x256));

    for (int rg = 0; rg < num_rg; ++rg) {
        for (int kt = 0; kt < num_kt; ++kt) {
            Nvfp4Tile4x256& tile = tiles[static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt) + static_cast<std::size_t>(kt)];

            // Pack 32 lanes x 4 rows x 4 bytes (8 E2M1 nibbles) = 512 bytes
            for (int lane = 0; lane < 32; ++lane) {
                const std::size_t byte_col = static_cast<std::size_t>(kt) * 128u + static_cast<std::size_t>(lane) * 4u;
                std::uint32_t words[4] = {0u, 0u, 0u, 0u};
                for (int r = 0; r < kRepackTileRows; ++r) {
                    const int row = rg * kRepackTileRows + r;
                    if (row < N && byte_col < row_w_bytes) {
                        std::uint32_t w_u32 = 0u;
                        const std::size_t avail = row_w_bytes - byte_col;
                        const std::size_t to_copy = avail < 4u ? avail : 4u;
                        std::memcpy(&w_u32, W_fp4 + static_cast<std::size_t>(row) * row_w_bytes + byte_col, to_copy);
                        words[r] = w_u32;
                    }
                }
                tile.weights[lane] = make_uint4(words[0], words[1], words[2], words[3]);
            }

            // Pack 16 scale groups x 4 rows x 1 byte = 64 bytes
            for (int g = 0; g < 16; ++g) {
                const std::size_t s_col = static_cast<std::size_t>(kt) * 16u + static_cast<std::size_t>(g);
                std::uint32_t s4 = 0u;
                for (int r = 0; r < kRepackTileRows; ++r) {
                    const int row = rg * kRepackTileRows + r;
                    if (row < N && s_col < row_s_bytes) {
                        const std::uint8_t sc = scales[static_cast<std::size_t>(row) * row_s_bytes + s_col];
                        s4 |= (static_cast<std::uint32_t>(sc) << (8 * r));
                    }
                }
                tile.scales[g] = s4;
            }
        }
    }
}

void unpack_nvfp4_weights_host(
    const std::uint8_t* repacked_in,
    std::uint8_t* W_fp4_out,
    std::uint8_t* scales_out,
    int N,
    int K) {
    if (N <= 0 || K <= 0) {
        return;
    }
    if ((K & 15) != 0) {
        std::fprintf(stderr, "[ERROR] unpack_nvfp4_weights_host: K=%d must be divisible by 16\n", K);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }

    const int num_rg = qwen4::div_up(N, kRepackTileRows);
    const int num_kt = qwen4::div_up(K, kRepackTileK);
    const std::size_t row_w_bytes = static_cast<std::size_t>(K >> 1);
    const std::size_t row_s_bytes = static_cast<std::size_t>(K >> 4);

    const auto* tiles = reinterpret_cast<const Nvfp4Tile4x256*>(repacked_in);

    for (int rg = 0; rg < num_rg; ++rg) {
        for (int kt = 0; kt < num_kt; ++kt) {
            const Nvfp4Tile4x256& tile = tiles[static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt) + static_cast<std::size_t>(kt)];

            for (int lane = 0; lane < 32; ++lane) {
                const std::size_t byte_col = static_cast<std::size_t>(kt) * 128u + static_cast<std::size_t>(lane) * 4u;
                const std::uint32_t words[4] = {
                    tile.weights[lane].x,
                    tile.weights[lane].y,
                    tile.weights[lane].z,
                    tile.weights[lane].w,
                };
                for (int r = 0; r < kRepackTileRows; ++r) {
                    const int row = rg * kRepackTileRows + r;
                    if (row < N && byte_col < row_w_bytes) {
                        const std::size_t avail = row_w_bytes - byte_col;
                        const std::size_t to_copy = avail < 4u ? avail : 4u;
                        std::memcpy(W_fp4_out + static_cast<std::size_t>(row) * row_w_bytes + byte_col, &words[r], to_copy);
                    }
                }
            }

            for (int g = 0; g < 16; ++g) {
                const std::size_t s_col = static_cast<std::size_t>(kt) * 16u + static_cast<std::size_t>(g);
                const std::uint32_t s4 = tile.scales[g];
                for (int r = 0; r < kRepackTileRows; ++r) {
                    const int row = rg * kRepackTileRows + r;
                    if (row < N && s_col < row_s_bytes) {
                        scales_out[static_cast<std::size_t>(row) * row_s_bytes + s_col] =
                            static_cast<std::uint8_t>((s4 >> (8 * r)) & 0xFFu);
                    }
                }
            }
        }
    }
}

// =============================================================================
// Host Launch Wrappers (strictly zero dynamic allocation!)
// =============================================================================
void gemv_fp8_w8a16_v5(
    const __nv_bfloat16* x,
    const std::uint8_t* W_fp8,
    const float* scale_row,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) {
        return;
    }
    // Empirically tuned on 36-SM RTX 5060 Ti (both variants: 40 regs, 0 SMEM, 0 barriers, 0 spill):
    //   - Large N (>= 4096): SmallBlk R=1, W=2 maximizes occupancy & streaming GDDR7 throughput (>410 GB/s)
    //   - Medium/Small N (< 4096, aligned): Multi-Row R=2, W=4 cuts x loads 2x with balanced CTA count
    if (N < 4096 && (K & 15) == 0 && (N & 1) == 0) {
        constexpr int kRows = 2;
        constexpr int kWarps = 4;
        const int blocks = qwen4::div_up(N, kRows * kWarps);
        gemv_fp8_w8a16_v5_kernel<kRows, kWarps><<<blocks, kWarps * 32, 0, stream>>>(
            x, W_fp8, scale_row, y, N, K);
    } else {
        constexpr int kRows = 1;
        constexpr int kWarps = 2;
        const int blocks = qwen4::div_up(N, kRows * kWarps);
        gemv_fp8_w8a16_v5_kernel<kRows, kWarps><<<blocks, kWarps * 32, 0, stream>>>(
            x, W_fp8, scale_row, y, N, K);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_nvfp4_w4a16_v5_naive(
    const __nv_bfloat16* x,
    const std::uint8_t* W_fp4,
    const std::uint8_t* scales,
    float tensor_scale,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) {
        return;
    }
    if ((K & 15) != 0) {
        std::fprintf(stderr, "[ERROR] gemv_nvfp4_w4a16_v5_naive: K=%d must be divisible by 16\n", K);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }
    // SmallBlk W=2 keeps all 36 SMs evenly loaded even at N=512
    constexpr int kWarps = 2;
    const int blocks = qwen4::div_up(N, kWarps);
    gemv_nvfp4_w4a16_v5_naive_kernel<kWarps><<<blocks, kWarps * 32, 0, stream>>>(
        x, W_fp4, scales, tensor_scale, y, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void gemv_nvfp4_w4a16_v5_repacked(
    const __nv_bfloat16* x,
    const std::uint8_t* repacked,
    float tensor_scale,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) {
        return;
    }
    const auto* tiles = reinterpret_cast<const Nvfp4Tile4x256*>(repacked);
    const int num_rg = qwen4::div_up(N, kRepackTileRows);
    const int num_kt = qwen4::div_up(K, kRepackTileK);

    // Empirically verified optimal dispatch on 36-SM RTX 5060 Ti (all 0 spill):
    //   - Long K >= 4096 (num_kt >= 16, e.g., 2048x4096 GDN/QSA O-proj):
    //     8 warps/CTA collaborate on 1 row-group (128 B SMEM, 4,608 B contiguous burst)
    //   - Medium K >= 1024 (num_kt >= 4, e.g., 512..248320 x 2048):
    //     4 warps/CTA collaborate on 1 row-group (64 B SMEM, 2,304 B contiguous burst;
    //     empirically beats 0-SMEM <4,1>/<8,1> even on 248320x2048 LM Head!)
    //   - Short K < 1024 (e.g., 2048x512): SmallBlk W=2, 1 warp/row-group (0 SMEM, 0 barriers, uint2 store)
    if (num_kt >= 16) {
        constexpr int kWarpsPerBlock = 8;
        constexpr int kWarpsPerRG = 8;
        const int blocks = num_rg;
        gemv_nvfp4_w4a16_v5_repacked_kernel<kWarpsPerBlock, kWarpsPerRG>
            <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, tiles, tensor_scale, y, N, K);
    } else if (num_kt >= 4) {
        constexpr int kWarpsPerBlock = 4;
        constexpr int kWarpsPerRG = 4;
        const int blocks = num_rg;
        gemv_nvfp4_w4a16_v5_repacked_kernel<kWarpsPerBlock, kWarpsPerRG>
            <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, tiles, tensor_scale, y, N, K);
    } else {
        constexpr int kWarpsPerBlock = 2;
        constexpr int kWarpsPerRG = 1;
        const int blocks = qwen4::div_up(num_rg, kWarpsPerBlock);
        gemv_nvfp4_w4a16_v5_repacked_kernel<kWarpsPerBlock, kWarpsPerRG>
            <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, tiles, tensor_scale, y, N, K);
    }
    CUDA_CHECK(cudaGetLastError());
}
