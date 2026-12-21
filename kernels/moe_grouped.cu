#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/moe_system.cuh"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

// =============================================================================
// Blackwell sm_120a Native PTX Primitives (ZERO cuBLAS/cuDNN/CUTLASS)
// =============================================================================

__device__ __forceinline__ float2 bf16x2_u32_to_float2(std::uint32_t bits) {
    __nv_bfloat162 v;
    std::memcpy(&v, &bits, sizeof(v));
    return __bfloat1622float2(v);
}

__device__ __forceinline__ uint4 ld_nc_na_u4(const void* ptr) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_nc_na_u32(const void* ptr) {
    std::uint32_t v;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n"
        : "=r"(v)
        : "l"(ptr));
    return v;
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    constexpr unsigned kFullMask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, offset);
    }
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ std::uint8_t quantize_ue4m3_device(float v) {
    const float clamped = fminf(fmaxf(v, 0.0f), 448.0f);
    const __nv_fp8_storage_t bits = __nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3);
    return static_cast<std::uint8_t>(bits & 0x7Fu);
}

__device__ __forceinline__ float decode_ue4m3_device(std::uint8_t b) {
#if defined(__CUDA_ARCH__)
    unsigned int r0;
    const unsigned short pair = static_cast<unsigned short>(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n\t" : "=r"(r0) : "h"(pair));
    __half2 h0;
    std::memcpy(&h0, &r0, sizeof(h0));
    return __half22float2(h0).x;
#else
    (void)b;
    return 0.0f;
#endif
}

__device__ __forceinline__ uint2 quantize_16_f32_to_e2m1x16(
    const float (&vals)[16],
    float inv_scale) {
#if defined(__CUDA_ARCH__)
    float q[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        q[i] = vals[i] * inv_scale;
    }
    std::uint32_t lo = 0u;
    std::uint32_t hi = 0u;
    asm("{ .reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %7, %6;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %9, %8;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b4, %11, %10;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b5, %13, %12;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b6, %15, %14;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b7, %17, %16;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "mov.b32 %1, {b4, b5, b6, b7};\n\t}"
        : "=r"(lo), "=r"(hi)
        : "f"(q[0]),  "f"(q[1]),  "f"(q[2]),  "f"(q[3]),
          "f"(q[4]),  "f"(q[5]),  "f"(q[6]),  "f"(q[7]),
          "f"(q[8]),  "f"(q[9]),  "f"(q[10]), "f"(q[11]),
          "f"(q[12]), "f"(q[13]), "f"(q[14]), "f"(q[15]));
    return make_uint2(lo, hi);
#else
    (void)vals;
    (void)inv_scale;
    return make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ float4 ld_cg_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n"
                 : "=f"(v)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_zfill_16(void* smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async_zfill_8(void* smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kGroups>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kGroups) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& c0, float& c1, float& c2, float& c3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    unsigned sfa, unsigned sfb) {
    constexpr unsigned short kBlockId = 0;
    constexpr unsigned short kThreadId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBlockId), "h"(kThreadId),
          "r"(sfb), "h"(kBlockId), "h"(kThreadId));
}

// Lock-free generation-counted GPU grid barrier (0 divisions, 0 cudaMemset, CUDA Graph safe)
// Explicit __threadfence() before CTA arrival guarantees all prior global writes by threads 0..127
// are visible in L2 across all SMs before any CTA proceeds past the barrier.
__device__ __forceinline__ void grid_barrier_gen(
    std::uint32_t* arrived,
    std::uint32_t* gen,
    std::uint32_t grid_size) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        std::uint32_t expected_gen;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
                     : "=r"(expected_gen) : "l"(gen) : "memory");
        std::uint32_t old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                     : "=r"(old) : "l"(arrived) : "memory");
        const std::uint32_t next_gen = expected_gen + 1u;
        if (old + 1u == grid_size) {
            asm volatile("st.global.u32 [%0], 0;\n" :: "l"(arrived) : "memory");
            asm volatile("st.release.gpu.global.u32 [%0], %1;\n"
                         :: "l"(gen), "r"(next_gen) : "memory");
        } else {
            while (true) {
                std::uint32_t cur_gen;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
                             : "=r"(cur_gen) : "l"(gen) : "memory");
                if (cur_gen == next_gen) {
                    break;
                }
            }
        }
    }
    __syncthreads();
}

// =============================================================================
// Fused Tile-4x256 NVFP4 Struct (576 B, 0% padding — matches Lesson 1.6)
// =============================================================================
constexpr int kTileRows = 4;
constexpr int kTileK = 256;

struct alignas(16) Nvfp4Tile4x256 {
    uint4 weights[32];
    std::uint32_t scales[16];
};
static_assert(sizeof(Nvfp4Tile4x256) == 576, "Nvfp4Tile4x256 must be 576 bytes");

constexpr std::size_t align_up(std::size_t n, std::size_t a) {
    return (n + a - 1u) & ~(a - 1u);
}

// =============================================================================
// Decode Workspace Layout (zero dynamic alloc, initialized once)
// =============================================================================
struct DecodeWsView {
    float* act_buf;            // [9 * I] (used by fused & serial)
    float* partial_y;          // [9 * H] (used by fused & serial)
    __nv_bfloat16* serial_g;   // [I] (serial baseline only)
    __nv_bfloat16* serial_u;   // [I] (serial baseline only)
    __nv_bfloat16* serial_a;   // [I] (serial baseline only)
    __nv_bfloat16* serial_d;   // [H] (serial baseline only)
    std::uint32_t* bar1_arr;   // [1]
    std::uint32_t* bar1_gen;   // [1]
    std::uint32_t* bar2_arr;   // [1]
    std::uint32_t* bar2_gen;   // [1]
};

DecodeWsView bind_decode_ws(void* base, int H, int I) {
    auto* p = static_cast<std::uint8_t*>(base);
    std::size_t off = 0;
    auto alloc = [&](std::size_t bytes) -> void* {
        off = align_up(off, 128u);
        void* ptr = p + off;
        off += bytes;
        return ptr;
    };
    DecodeWsView v{};
    v.act_buf   = static_cast<float*>(alloc(static_cast<std::size_t>(qwen4::moe::kQwen4ActivePaths) * static_cast<std::size_t>(I) * sizeof(float)));
    v.partial_y = static_cast<float*>(alloc(static_cast<std::size_t>(qwen4::moe::kQwen4ActivePaths) * static_cast<std::size_t>(H) * sizeof(float)));
    v.serial_g  = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(I) * sizeof(__nv_bfloat16)));
    v.serial_u  = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(I) * sizeof(__nv_bfloat16)));
    v.serial_a  = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(I) * sizeof(__nv_bfloat16)));
    v.serial_d  = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(H) * sizeof(__nv_bfloat16)));
    auto* bars  = static_cast<std::uint32_t*>(alloc(4u * sizeof(std::uint32_t)));
    v.bar1_arr  = bars + 0;
    v.bar1_gen  = bars + 1;
    v.bar2_arr  = bars + 2;
    v.bar2_gen  = bars + 3;
    return v;
}

// =============================================================================
// Serial Baseline Kernels (1 expert per kernel launch — exposes launch bubble!)
// =============================================================================
template <int kWarpsPerBlock, int kWarpsPerRG>
__global__ void serial_nvfp4_expert_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ routed_bank,
    std::size_t routed_stride_bytes,
    const float* __restrict__ routed_scales,
    const std::uint8_t* __restrict__ shared_tiles,
    float shared_scale,
    const int* __restrict__ expert_ids,
    int path_idx,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    constexpr int kRGsPerBlock = kWarpsPerBlock / kWarpsPerRG;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_rg = warp_id / kWarpsPerRG;
    const int k_warp = warp_id % kWarpsPerRG;
    const int rg = blockIdx.x * kRGsPerBlock + local_rg;
    const int row_base = rg * kTileRows;
    if (row_base >= N) {
        return;
    }

    const Nvfp4Tile4x256* tiles = nullptr;
    float tensor_scale = shared_scale;
    if (path_idx < qwen4::moe::kQwen4TopK) {
        const int e = expert_ids[path_idx];
        tiles = reinterpret_cast<const Nvfp4Tile4x256*>(
            routed_bank + static_cast<std::size_t>(e) * routed_stride_bytes);
        tensor_scale = routed_scales[e];
    } else {
        tiles = reinterpret_cast<const Nvfp4Tile4x256*>(shared_tiles);
    }

    const int num_kt = K / kTileK;
    const Nvfp4Tile4x256* rg_tiles = tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);
    const int scale_idx = lane >> 1;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll 2
    for (int kt = k_warp; kt < num_kt; kt += kWarpsPerRG) {
        const Nvfp4Tile4x256& tile = rg_tiles[kt];
        const uint4 w = ld_nc_na_u4(&tile.weights[lane]);
        const std::uint32_t s4 = ld_nc_na_u32(&tile.scales[scale_idx]);
        const uint4 xv = x_vec[static_cast<std::size_t>(kt) * 32u + static_cast<std::size_t>(lane)];

        __half2 sh0, sh1;
        decode_e4m3x4_to_half2x2(s4, sh0, sh1);
        const float2 s01 = __half22float2(sh0);
        const float2 s23 = __half22float2(sh1);

        const float2 x0 = bf16x2_u32_to_float2(xv.x);
        const float2 x1 = bf16x2_u32_to_float2(xv.y);
        const float2 x2 = bf16x2_u32_to_float2(xv.z);
        const float2 x3 = bf16x2_u32_to_float2(xv.w);

        acc0 = fmaf(dot_e2m1x8_f2x4(w.x, x0, x1, x2, x3), s01.x, acc0);
        acc1 = fmaf(dot_e2m1x8_f2x4(w.y, x0, x1, x2, x3), s01.y, acc1);
        acc2 = fmaf(dot_e2m1x8_f2x4(w.z, x0, x1, x2, x3), s23.x, acc2);
        acc3 = fmaf(dot_e2m1x8_f2x4(w.w, x0, x1, x2, x3), s23.y, acc3);
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    acc2 = warp_reduce_sum(acc2);
    acc3 = warp_reduce_sum(acc3);

    if constexpr (kWarpsPerRG == 1) {
        if (lane == 0) {
            if (row_base + 0 < N) y[row_base + 0] = __float2bfloat16(acc0 * tensor_scale);
            if (row_base + 1 < N) y[row_base + 1] = __float2bfloat16(acc1 * tensor_scale);
            if (row_base + 2 < N) y[row_base + 2] = __float2bfloat16(acc2 * tensor_scale);
            if (row_base + 3 < N) y[row_base + 3] = __float2bfloat16(acc3 * tensor_scale);
        }
    } else {
        __shared__ float smem[kRGsPerBlock][kWarpsPerRG][4];
        if (lane == 0) {
            smem[local_rg][k_warp][0] = acc0;
            smem[local_rg][k_warp][1] = acc1;
            smem[local_rg][k_warp][2] = acc2;
            smem[local_rg][k_warp][3] = acc3;
        }
        __syncthreads();
        if (k_warp == 0 && lane < 4) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarpsPerRG; ++w) {
                total += smem[local_rg][w][lane];
            }
            const int row = row_base + lane;
            if (row < N) {
                y[row] = __float2bfloat16(total * tensor_scale);
            }
        }
    }
}

__global__ void serial_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int I) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < I) {
        const float g = __bfloat162float(gate[i]);
        const float u = __bfloat162float(up[i]);
        out[i] = __float2bfloat16(silu_f32(g) * u);
    }
}

__global__ void serial_store_weighted_path_kernel(
    const __nv_bfloat16* __restrict__ down_y,
    const float* __restrict__ weights,
    int path_idx,
    float* __restrict__ partial_y,
    int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        const float w = (path_idx < qwen4::moe::kQwen4TopK) ? weights[path_idx] : weights[0];
        partial_y[static_cast<std::size_t>(path_idx) * static_cast<std::size_t>(H) + static_cast<std::size_t>(i)] =
            __bfloat162float(down_y[i]) * w;
    }
}

__global__ void serial_reduce_paths_kernel(
    const float* __restrict__ partial_y,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ y_out,
    int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        float acc = (residual != nullptr) ? __bfloat162float(residual[i]) : 0.0f;
        #pragma unroll
        for (int p = 0; p < qwen4::moe::kQwen4ActivePaths; ++p) {
            acc += partial_y[static_cast<std::size_t>(p) * static_cast<std::size_t>(H) + static_cast<std::size_t>(i)];
        }
        y_out[i] = __float2bfloat16(acc);
    }
}

// =============================================================================
// Milestone 5.1 — Single-Launch Fused 8+1 Expert NVFP4 Grouped MoE (Decode M=1)
//
// Geometry tuned for 36-SM RTX 5060 Ti:
//   - Grid = 144 CTAs (4 CTAs/SM = 9 active paths x 16 CTAs/path, launched cooperatively
//     with generous occupancy margin & <= 128 regs/thread budget to guarantee 0 spill & 0 deadlock)
//   - 4 KiB SMEM union: Phase 1 holds x_bf16[2048] (zero global x reads inside K loop),
//                       Phase 2 holds act_f32[512] for path p (L2-coherent ld.global.cg!)
//   - Phase 1: Interleaved Gate+Up Tile-4x256 -> register SwiGLU -> act_buf[9, I] (18 KiB L2)
//   - Grid Barrier 1 (threadfence + lock-free gen counter, 0 cudaMemset, CUDA Graph safe)
//   - Phase 2: Down Tile-4x256 -> weighted partial_y[9, H] (72 KiB L2)
//   - Grid Barrier 2
//   - Phase 3: Deterministic rank-order 0..8 Unpermute sum via ld.global.cg (+ optional residual)
// =============================================================================
__global__ __launch_bounds__(128, 4) void moe_decode_nvfp4_grouped_fused_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ shared_weight,
    const std::uint8_t* __restrict__ routed_gu_bank,
    const std::uint8_t* __restrict__ routed_down_bank,
    const float* __restrict__ routed_gu_scales,
    const float* __restrict__ routed_down_scales,
    std::size_t routed_gu_stride,
    std::size_t routed_down_stride,
    const std::uint8_t* __restrict__ shared_gu,
    const std::uint8_t* __restrict__ shared_down,
    float shared_gu_scale,
    float shared_down_scale,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ y_out,
    float* act_buf,
    float* partial_y,
    std::uint32_t* bar1_arr,
    std::uint32_t* bar1_gen,
    std::uint32_t* bar2_arr,
    std::uint32_t* bar2_gen,
    int H,
    int I) {
    constexpr int kWarpsPerBlock = 4;
    constexpr int kPaths = qwen4::moe::kQwen4ActivePaths;  // 9

    union alignas(16) SharedBuf {
        uint4 x_u4[256];     // up to H = 2048 BF16 (4096 B)
        float act_f32[512];  // up to I = 512 FP32 (2048 B)
    };
    __shared__ SharedBuf smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int ctas_per_path = static_cast<int>(gridDim.x) / kPaths;
    const int path = static_cast<int>(blockIdx.x) / ctas_per_path;
    const int local_cta = static_cast<int>(blockIdx.x) - path * ctas_per_path;
    const int local_warp = local_cta * kWarpsPerBlock + warp_id;
    const int warps_per_path = ctas_per_path * kWarpsPerBlock;

    // Load x[0..H-1] once into 4 KiB SMEM (2 uint4 per thread for H=2048)
    const int h_u4 = H >> 3;
    const uint4* x_gmem = reinterpret_cast<const uint4*>(x);
    for (int i = tid; i < h_u4; i += blockDim.x) {
        smem.x_u4[i] = x_gmem[i];
    }
    __syncthreads();

    // Resolve this path's expert bank pointers & scales
    const bool is_shared = (path == qwen4::moe::kQwen4TopK);
    const int expert_id = is_shared ? 0 : expert_ids[path];
    const Nvfp4Tile4x256* gu_tiles = is_shared
        ? reinterpret_cast<const Nvfp4Tile4x256*>(shared_gu)
        : reinterpret_cast<const Nvfp4Tile4x256*>(
              routed_gu_bank + static_cast<std::size_t>(expert_id) * routed_gu_stride);
    const float gu_scale = is_shared ? shared_gu_scale : routed_gu_scales[expert_id];

    // -------------------------------------------------------------------------
    // Phase 1: Fused Gate + Up + SwiGLU for path p -> act_buf[p * I + 0..I-1]
    // Each tile computes 2 intermediate outputs: (gate0, up0, gate1, up1)
    // -------------------------------------------------------------------------
    const int num_gu_rg = I >> 1;  // I / 2 row-pairs
    const int num_kt_h = H / kTileK;
    const int scale_idx = lane >> 1;
    float* path_act = act_buf + static_cast<std::size_t>(path) * static_cast<std::size_t>(I);

    for (int rg = local_warp; rg < num_gu_rg; rg += warps_per_path) {
        const Nvfp4Tile4x256* rg_tiles =
            gu_tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt_h);

        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

        for (int kt = 0; kt < num_kt_h; ++kt) {
            const Nvfp4Tile4x256& tile = rg_tiles[kt];
            const uint4 w = ld_nc_na_u4(&tile.weights[lane]);
            const std::uint32_t s4 = ld_nc_na_u32(&tile.scales[scale_idx]);
            const uint4 xv = smem.x_u4[kt * 32 + lane];

            __half2 sh0, sh1;
            decode_e4m3x4_to_half2x2(s4, sh0, sh1);
            const float2 s01 = __half22float2(sh0);
            const float2 s23 = __half22float2(sh1);

            const float2 x0 = bf16x2_u32_to_float2(xv.x);
            const float2 x1 = bf16x2_u32_to_float2(xv.y);
            const float2 x2 = bf16x2_u32_to_float2(xv.z);
            const float2 x3 = bf16x2_u32_to_float2(xv.w);

            g0 = fmaf(dot_e2m1x8_f2x4(w.x, x0, x1, x2, x3), s01.x, g0);
            u0 = fmaf(dot_e2m1x8_f2x4(w.y, x0, x1, x2, x3), s01.y, u0);
            g1 = fmaf(dot_e2m1x8_f2x4(w.z, x0, x1, x2, x3), s23.x, g1);
            u1 = fmaf(dot_e2m1x8_f2x4(w.w, x0, x1, x2, x3), s23.y, u1);
        }

        g0 = warp_reduce_sum(g0) * gu_scale;
        u0 = warp_reduce_sum(u0) * gu_scale;
        g1 = warp_reduce_sum(g1) * gu_scale;
        u1 = warp_reduce_sum(u1) * gu_scale;

        if (lane == 0) {
            const int out_idx = rg * 2;
            path_act[out_idx + 0] = silu_f32(g0) * u0;
            path_act[out_idx + 1] = silu_f32(g1) * u1;
        }
    }

    // -------------------------------------------------------------------------
    // Grid Barrier 1: all 9 paths' SwiGLU activations ready in L2
    // -------------------------------------------------------------------------
    grid_barrier_gen(bar1_arr, bar1_gen, gridDim.x);

    // Stage path p's activation vector act_buf[p][0..I-1] via L2-coherent ld.global.cg (immune to stale L1!)
    const int i_f4 = I >> 2;
    const float4* act_gmem_f4 = reinterpret_cast<const float4*>(path_act);
    float4* act_smem_f4 = reinterpret_cast<float4*>(smem.act_f32);
    for (int i = tid; i < i_f4; i += blockDim.x) {
        act_smem_f4[i] = ld_cg_f4(act_gmem_f4 + i);
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Phase 2: Down Projection + Routing Weight Scaling -> partial_y[p, 0..H-1]
    // -------------------------------------------------------------------------
    const Nvfp4Tile4x256* down_tiles = is_shared
        ? reinterpret_cast<const Nvfp4Tile4x256*>(shared_down)
        : reinterpret_cast<const Nvfp4Tile4x256*>(
              routed_down_bank + static_cast<std::size_t>(expert_id) * routed_down_stride);
    const float route_w = is_shared ? (*shared_weight) : expert_weights[path];
    const float down_eff_scale = (is_shared ? shared_down_scale : routed_down_scales[expert_id]) * route_w;

    const int num_down_rg = H >> 2;  // H / 4 row-groups
    const int num_kt_i = I / kTileK;
    float* path_out = partial_y + static_cast<std::size_t>(path) * static_cast<std::size_t>(H);

    for (int rg = local_warp; rg < num_down_rg; rg += warps_per_path) {
        const Nvfp4Tile4x256* rg_tiles =
            down_tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt_i);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        #pragma unroll
        for (int kt = 0; kt < num_kt_i; ++kt) {
            const Nvfp4Tile4x256& tile = rg_tiles[kt];
            const uint4 w = ld_nc_na_u4(&tile.weights[lane]);
            const std::uint32_t s4 = ld_nc_na_u32(&tile.scales[scale_idx]);

            const int base_f4 = kt * 64 + lane * 2;
            const float4 xa = act_smem_f4[base_f4 + 0];
            const float4 xb = act_smem_f4[base_f4 + 1];
            const float2 x0 = make_float2(xa.x, xa.y);
            const float2 x1 = make_float2(xa.z, xa.w);
            const float2 x2 = make_float2(xb.x, xb.y);
            const float2 x3 = make_float2(xb.z, xb.w);

            __half2 sh0, sh1;
            decode_e4m3x4_to_half2x2(s4, sh0, sh1);
            const float2 s01 = __half22float2(sh0);
            const float2 s23 = __half22float2(sh1);

            acc0 = fmaf(dot_e2m1x8_f2x4(w.x, x0, x1, x2, x3), s01.x, acc0);
            acc1 = fmaf(dot_e2m1x8_f2x4(w.y, x0, x1, x2, x3), s01.y, acc1);
            acc2 = fmaf(dot_e2m1x8_f2x4(w.z, x0, x1, x2, x3), s23.x, acc2);
            acc3 = fmaf(dot_e2m1x8_f2x4(w.w, x0, x1, x2, x3), s23.y, acc3);
        }

        acc0 = warp_reduce_sum(acc0) * down_eff_scale;
        acc1 = warp_reduce_sum(acc1) * down_eff_scale;
        acc2 = warp_reduce_sum(acc2) * down_eff_scale;
        acc3 = warp_reduce_sum(acc3) * down_eff_scale;

        if (lane == 0) {
            reinterpret_cast<float4*>(path_out)[rg] = make_float4(acc0, acc1, acc2, acc3);
        }
    }

    // -------------------------------------------------------------------------
    // Grid Barrier 2: all 9 paths' weighted down outputs ready in L2
    // -------------------------------------------------------------------------
    grid_barrier_gen(bar2_arr, bar2_gen, gridDim.x);

    // -------------------------------------------------------------------------
    // Phase 3: Deterministic Rank-Order Weighted Unpermute Sum via ld.global.cg
    // -------------------------------------------------------------------------
    const int global_tid = static_cast<int>(blockIdx.x) * blockDim.x + tid;
    if (global_tid < H) {
        float sum = (residual != nullptr) ? __bfloat162float(residual[global_tid]) : 0.0f;
        #pragma unroll
        for (int p = 0; p < kPaths; ++p) {
            sum += ld_cg_f32(partial_y + static_cast<std::size_t>(p) * static_cast<std::size_t>(H) +
                             static_cast<std::size_t>(global_tid));
        }
        y_out[global_tid] = __float2bfloat16(sum);
    }
}

// =============================================================================
// Milestone 5.1 — Batch/Prefill Native sm_120a NVFP4 W4A4 Tensor Core Grouped GEMM
//
// Tile: BM = 128, BN = 64, BK = 128 (2 x k64), kStages = 3, 256 threads (8 warps: 4x2)
// Swizzle: physical_seg = logical_seg ^ ((row >> 1) & 3) -> ZERO bank conflicts!
// Registers: ~72-80 regs/thread, 0 B stack frame, 0 spills, 2 CTAs/SM (81 KiB <= 101 KiB).
// =============================================================================
constexpr int kBM = qwen4::moe::kGroupedGemmBM;  // 128
constexpr int kBN = qwen4::moe::kGroupedGemmBN;  // 64
constexpr int kBK = qwen4::moe::kGroupedGemmBK;  // 128
constexpr int kCodeRowBytes = kBK / 2;           // 64 B = 4 x 16B segments
constexpr int kScaleRowU32 = kBK / 64;           // 2 x uint32 (8 B)
constexpr int kStages = 3;
constexpr int kEpilogueStride = kBN + 8;         // 72 BF16 (padded to kill bank conflicts)

__device__ __forceinline__ int swizzle_seg4(int row, int seg) {
    return seg ^ ((row >> 1) & 3);
}

__global__ __launch_bounds__(256, 2) void moe_grouped_gemm_nvfp4_w4a4_kernel(
    const std::uint8_t* __restrict__ A_fp4,
    const std::uint8_t* __restrict__ A_scales,
    const std::uint8_t* __restrict__ W_fp4,
    const std::uint8_t* __restrict__ W_scales,
    const float* __restrict__ w_tensor_scales,
    float x_tensor_scale,
    __nv_bfloat16* __restrict__ Y_out,
    const qwen4::moe::MoeTileDesc* __restrict__ tile_table,
    const int* __restrict__ d_num_m_tiles,
    int N,
    int K) {
    const int m_tile_idx = static_cast<int>(blockIdx.y);
    if (m_tile_idx >= *d_num_m_tiles) {
        return;
    }

    const qwen4::moe::MoeTileDesc td = tile_table[m_tile_idx];
    const int expert_id = td.expert_id;
    const int m_start = td.row_start;
    const int m_valid = td.row_count;
    const int n_start = static_cast<int>(blockIdx.x) * kBN;
    if (n_start >= N) {
        return;
    }

    union alignas(128) GroupedSmem {
        struct {
            std::uint8_t a_codes[kStages][kBM * kCodeRowBytes];
            std::uint8_t b_codes[kStages][kBN * kCodeRowBytes];
            std::uint32_t a_scales[kStages][kBM * kScaleRowU32];
            std::uint32_t b_scales[kStages][kBN * kScaleRowU32];
        } pipe;
        __nv_bfloat16 epilogue[kBM * kEpilogueStride];
    };
    __shared__ GroupedSmem smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 1;  // 0..3 (each covers 32 rows = 2 x 16)
    const int warp_n = warp & 1;   // 0..1 (each covers 32 cols = 4 x 8)

    const std::size_t row_code_stride = static_cast<std::size_t>(K >> 1);
    const std::size_t row_scale_stride = static_cast<std::size_t>(K >> 4);
    const std::size_t expert_code_stride = static_cast<std::size_t>(N) * row_code_stride;
    const std::size_t expert_scale_stride = static_cast<std::size_t>(N) * row_scale_stride;

    const std::uint8_t* W_codes_e = W_fp4 + static_cast<std::size_t>(expert_id) * expert_code_stride;
    const std::uint8_t* W_scales_e = W_scales + static_cast<std::size_t>(expert_id) * expert_scale_stride;

    const int k_tiles = K / kBK;

    auto stage_tile = [&](int stage, int kt) {
        const std::size_t k_code_off = static_cast<std::size_t>(kt) * kCodeRowBytes;
        const std::size_t k_scale_off = static_cast<std::size_t>(kt) * (kScaleRowU32 * 4);

        // Stage A codes: 128 rows x 4 segments = 512 x 16B (2 per thread)
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = iter * 256 + tid;
            const int row = idx >> 2;
            const int seg = idx & 3;
            const bool valid = (row < m_valid);
            const int src_row = valid ? (m_start + row) : m_start;
            const int pseg = swizzle_seg4(row, seg);
            void* dst = &smem.pipe.a_codes[stage][row * kCodeRowBytes + pseg * 16];
            const void* src = A_fp4 + static_cast<std::size_t>(src_row) * row_code_stride +
                              k_code_off + static_cast<std::size_t>(seg) * 16u;
            cp_async_zfill_16(dst, src, valid ? 16 : 0);
        }

        // Stage B codes: 64 rows x 4 segments = 256 x 16B (1 per thread)
        {
            const int row = tid >> 2;
            const int seg = tid & 3;
            const int gn = n_start + row;
            const bool valid = (gn < N);
            const int src_n = valid ? gn : 0;
            const int pseg = swizzle_seg4(row, seg);
            void* dst = &smem.pipe.b_codes[stage][row * kCodeRowBytes + pseg * 16];
            const void* src = W_codes_e + static_cast<std::size_t>(src_n) * row_code_stride +
                              k_code_off + static_cast<std::size_t>(seg) * 16u;
            cp_async_zfill_16(dst, src, valid ? 16 : 0);
        }

        // Stage A scales (threads 0..127: 8 B/row) & B scales (threads 128..191: 8 B/row)
        if (tid < kBM) {
            const int row = tid;
            const bool valid = (row < m_valid);
            const int src_row = valid ? (m_start + row) : m_start;
            void* dst = &smem.pipe.a_scales[stage][row * kScaleRowU32];
            const void* src = A_scales + static_cast<std::size_t>(src_row) * row_scale_stride + k_scale_off;
            cp_async_zfill_8(dst, src, valid ? 8 : 0);
        } else if (tid < kBM + kBN) {
            const int row = tid - kBM;
            const int gn = n_start + row;
            const bool valid = (gn < N);
            const int src_n = valid ? gn : 0;
            void* dst = &smem.pipe.b_scales[stage][row * kScaleRowU32];
            const void* src = W_scales_e + static_cast<std::size_t>(src_n) * row_scale_stride + k_scale_off;
            cp_async_zfill_8(dst, src, valid ? 8 : 0);
        }
    };

    // Prologue: prefetch first (kStages - 1) K-tiles
    #pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < k_tiles) {
            stage_tile(s, s);
        }
        cp_commit();
    }

    float acc[2][4][4];
    #pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        #pragma unroll
        for (int mn = 0; mn < 4; ++mn) {
            acc[mm][mn][0] = 0.0f;
            acc[mm][mn][1] = 0.0f;
            acc[mm][mn][2] = 0.0f;
            acc[mm][mn][3] = 0.0f;
        }
    }

    // Precompute warp-lane ldmatrix & scale indices (matches Blackwell mxf4nvf4 m16n8k64 ISA)
    const int a_mat = lane >> 3;
    const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
    const int a_col_seg = (a_mat >> 1);
    const int b_row_off = lane & 7;
    const int b_col_seg = (lane >> 3) & 1;
    const int sfa_row_off = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row_off = lane >> 2;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int cur_stage = kt % kStages;
        const int next_kt = kt + (kStages - 1);
        const int next_stage = next_kt % kStages;
        if (next_kt < k_tiles) {
            stage_tile(next_stage, next_kt);
        }
        cp_commit();

        cp_wait<kStages - 1>();
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            unsigned a_frag[2][4];
            unsigned b_frag[4][2];
            unsigned a_sc[2];
            unsigned b_sc[4];

            #pragma unroll
            for (int mm = 0; mm < 2; ++mm) {
                const int r_base = warp_m * 32 + mm * 16;
                const int r = r_base + a_row_off;
                const int seg = ks * 2 + a_col_seg;
                const int pseg = swizzle_seg4(r, seg);
                ldmatrix_x4(
                    a_frag[mm][0], a_frag[mm][1], a_frag[mm][2], a_frag[mm][3],
                    smem_addr(&smem.pipe.a_codes[cur_stage][r * kCodeRowBytes + pseg * 16]));
                a_sc[mm] = smem.pipe.a_scales[cur_stage][(r_base + sfa_row_off) * kScaleRowU32 + ks];
            }

            #pragma unroll
            for (int mn = 0; mn < 4; ++mn) {
                const int r_base = warp_n * 32 + mn * 8;
                const int r = r_base + b_row_off;
                const int seg = ks * 2 + b_col_seg;
                const int pseg = swizzle_seg4(r, seg);
                ldmatrix_x2(
                    b_frag[mn][0], b_frag[mn][1],
                    smem_addr(&smem.pipe.b_codes[cur_stage][r * kCodeRowBytes + pseg * 16]));
                b_sc[mn] = smem.pipe.b_scales[cur_stage][(r_base + sfb_row_off) * kScaleRowU32 + ks];
            }

            #pragma unroll
            for (int mm = 0; mm < 2; ++mm) {
                #pragma unroll
                for (int mn = 0; mn < 4; ++mn) {
                    mma_nvfp4_m16n8k64(
                        acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                        a_frag[mm][0], a_frag[mm][1], a_frag[mm][2], a_frag[mm][3],
                        b_frag[mn][0], b_frag[mn][1],
                        a_sc[mm], b_sc[mn]);
                }
            }
        }

        __syncthreads();
    }

    cp_wait<0>();
    __syncthreads();

    // Epilogue: scale by alpha = x_tensor_scale * w_tensor_scales[expert_id],
    // stage to SMEM union, then 100% coalesced 128-bit STG.E.128 to Y_out.
    const float alpha = x_tensor_scale * w_tensor_scales[expert_id];
    const int ar = lane >> 2;
    const int ac = (lane & 3) * 2;

    #pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        const int r0 = warp_m * 32 + mm * 16 + ar;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int mn = 0; mn < 4; ++mn) {
            const int c = warp_n * 32 + mn * 8 + ac;
            const __nv_bfloat162 v01 = __floats2bfloat162_rn(
                __fmul_rn(acc[mm][mn][0], alpha), __fmul_rn(acc[mm][mn][1], alpha));
            const __nv_bfloat162 v23 = __floats2bfloat162_rn(
                __fmul_rn(acc[mm][mn][2], alpha), __fmul_rn(acc[mm][mn][3], alpha));
            *reinterpret_cast<__nv_bfloat162*>(&smem.epilogue[r0 * kEpilogueStride + c]) = v01;
            *reinterpret_cast<__nv_bfloat162*>(&smem.epilogue[r1 * kEpilogueStride + c]) = v23;
        }
    }
    __syncthreads();

    // 128 rows x 8 uint4 (64 BF16 = 128 B) = 1024 coalesced 16B stores (4 per thread)
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int idx = iter * 256 + tid;
        const int row = idx >> 3;
        const int vec = idx & 7;
        if (row < m_valid) {
            const uint4 val = *reinterpret_cast<const uint4*>(
                &smem.epilogue[row * kEpilogueStride + vec * 8]);
            __nv_bfloat16* dst =
                Y_out + static_cast<std::size_t>(m_start + row) * static_cast<std::size_t>(N) +
                static_cast<std::size_t>(n_start + vec * 8);
            *reinterpret_cast<uint4*>(dst) = val;
        }
    }
}

// =============================================================================
// Uniform Tile Table & Dynamic Routing Dispatch / Permute / SwiGLU / Unpermute
// =============================================================================
__global__ void build_uniform_tile_table_kernel(
    qwen4::moe::MoeTileDesc* __restrict__ tile_table,
    int* __restrict__ num_tiles_out,
    int num_groups,
    int m_per_group) {
    const int tiles_per_group = (m_per_group + kBM - 1) / kBM;
    const int total = num_groups * tiles_per_group;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const int g = idx / tiles_per_group;
        const int t = idx - g * tiles_per_group;
        const int local_start = t * kBM;
        const int rem = m_per_group - local_start;
        tile_table[idx] = {g, g * m_per_group + local_start, rem < kBM ? rem : kBM};
    }
    if (idx == 0) {
        *num_tiles_out = total;
    }
}

__global__ void moe_dispatch_plan_kernel(
    const int* __restrict__ topk_ids,
    int total_slots,
    int num_experts,
    int* __restrict__ expert_counts,
    int* __restrict__ expert_offsets,
    int* __restrict__ expert_cursors,
    qwen4::moe::MoeTileDesc* __restrict__ tile_table,
    int* __restrict__ num_m_tiles) {
    __shared__ int s_counts[256];
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_tile[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_counts[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        const int e = topk_ids[i];
        if (e >= 0 && e < num_experts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    const int cnt = (tid < num_experts) ? s_counts[tid] : 0;
    const int tiles = (cnt + kBM - 1) / kBM;

    int inc_cnt = cnt;
    int inc_tile = tiles;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int c = __shfl_up_sync(0xffffffffu, inc_cnt, off);
        const int t = __shfl_up_sync(0xffffffffu, inc_tile, off);
        if (lane >= off) {
            inc_cnt += c;
            inc_tile += t;
        }
    }
    if (lane == 31) {
        s_warp_cnt[warp] = inc_cnt;
        s_warp_tile[warp] = inc_tile;
    }
    __syncthreads();

    int base_cnt = 0;
    int base_tile = 0;
    for (int w = 0; w < warp; ++w) {
        base_cnt += s_warp_cnt[w];
        base_tile += s_warp_tile[w];
    }

    const int exc_cnt = base_cnt + inc_cnt - cnt;
    const int exc_tile = base_tile + inc_tile - tiles;

    if (tid < num_experts) {
        expert_counts[tid] = cnt;
        expert_offsets[tid] = exc_cnt;
        expert_cursors[tid] = exc_cnt;
        for (int t = 0; t < tiles; ++t) {
            const int local_start = t * kBM;
            const int rem = cnt - local_start;
            tile_table[exc_tile + t] = {tid, exc_cnt + local_start, rem < kBM ? rem : kBM};
        }
    }
    if (tid == 255) {
        expert_offsets[num_experts] = base_cnt + inc_cnt;
        *num_m_tiles = base_tile + inc_tile;
    }
}

__global__ void moe_scatter_slot_indices_kernel(
    const int* __restrict__ topk_ids,
    int total_slots,
    int* __restrict__ expert_cursors,
    int* __restrict__ perm_src_slot,
    int* __restrict__ slot_to_perm_row) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < total_slots) {
        const int e = topk_ids[slot];
        const int dst = atomicAdd(&expert_cursors[e], 1);
        perm_src_slot[dst] = slot;
        slot_to_perm_row[slot] = dst;
    }
}

// 1 thread per 16-element NVFP4 block, zero SMEM, zero barriers, zero spills
__global__ void moe_permute_quantize_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int* __restrict__ perm_src_slot,
    std::uint8_t* __restrict__ X_perm_fp4,
    std::uint8_t* __restrict__ X_perm_scales,
    float inv_6_tensor_scale,
    float x_tensor_scale,
    int total_slots,
    int top_k,
    int K) {
    const int groups_per_row = K >> 4;
    const int total_groups = total_slots * groups_per_row;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_groups) {
        return;
    }

    const int perm_row = idx / groups_per_row;
    const int g = idx - perm_row * groups_per_row;
    const int src_token = perm_src_slot[perm_row] / top_k;

    const __nv_bfloat16* src_ptr =
        X + static_cast<std::size_t>(src_token) * static_cast<std::size_t>(K) +
        static_cast<std::size_t>(g) * 16u;
    const uint4 v0 = reinterpret_cast<const uint4*>(src_ptr)[0];
    const uint4 v1 = reinterpret_cast<const uint4*>(src_ptr)[1];

    float vals[16];
    const std::uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 f = bf16x2_u32_to_float2(words[i]);
        vals[2 * i + 0] = f.x;
        vals[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    const std::uint8_t sc_byte = quantize_ue4m3_device(amax * inv_6_tensor_scale);
    const float s_eff = decode_ue4m3_device(sc_byte) * x_tensor_scale;
    const float inv_s_eff = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
    const uint2 packed = quantize_16_f32_to_e2m1x16(vals, inv_s_eff);

    reinterpret_cast<uint2*>(X_perm_fp4)[static_cast<std::size_t>(perm_row) * static_cast<std::size_t>(groups_per_row) + static_cast<std::size_t>(g)] = packed;
    X_perm_scales[static_cast<std::size_t>(perm_row) * static_cast<std::size_t>(groups_per_row) + static_cast<std::size_t>(g)] = sc_byte;
}

__global__ void moe_quantize_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ X,
    std::uint8_t* __restrict__ X_fp4,
    std::uint8_t* __restrict__ X_scales,
    float inv_6_tensor_scale,
    float x_tensor_scale,
    int num_rows,
    int K) {
    const int groups_per_row = K >> 4;
    const int total_groups = num_rows * groups_per_row;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_groups) {
        return;
    }

    const __nv_bfloat16* src_ptr = X + static_cast<std::size_t>(idx) * 16u;
    const uint4 v0 = reinterpret_cast<const uint4*>(src_ptr)[0];
    const uint4 v1 = reinterpret_cast<const uint4*>(src_ptr)[1];

    float vals[16];
    const std::uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 f = bf16x2_u32_to_float2(words[i]);
        vals[2 * i + 0] = f.x;
        vals[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    const std::uint8_t sc_byte = quantize_ue4m3_device(amax * inv_6_tensor_scale);
    const float s_eff = decode_ue4m3_device(sc_byte) * x_tensor_scale;
    const float inv_s_eff = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
    const uint2 packed = quantize_16_f32_to_e2m1x16(vals, inv_s_eff);

    reinterpret_cast<uint2*>(X_fp4)[idx] = packed;
    X_scales[idx] = sc_byte;
}

__global__ void moe_swiglu_quantize_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    std::uint8_t* __restrict__ act_fp4,
    std::uint8_t* __restrict__ act_scales,
    float inv_6_tensor_scale,
    float act_tensor_scale,
    int num_rows,
    int I) {
    const int groups_per_row = I >> 4;
    const int total_groups = num_rows * groups_per_row;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_groups) {
        return;
    }

    const int row = idx / groups_per_row;
    const int g = idx - row * groups_per_row;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * I);
    const __nv_bfloat16* g_ptr = gate_up + row_off + static_cast<std::size_t>(g) * 16u;
    const __nv_bfloat16* u_ptr = gate_up + row_off + static_cast<std::size_t>(I) + static_cast<std::size_t>(g) * 16u;

    const uint4 g0 = reinterpret_cast<const uint4*>(g_ptr)[0];
    const uint4 g1 = reinterpret_cast<const uint4*>(g_ptr)[1];
    const uint4 u0 = reinterpret_cast<const uint4*>(u_ptr)[0];
    const uint4 u1 = reinterpret_cast<const uint4*>(u_ptr)[1];

    const std::uint32_t gw[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const std::uint32_t uw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};

    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 gf = bf16x2_u32_to_float2(gw[i]);
        const float2 uf = bf16x2_u32_to_float2(uw[i]);
        const float a0 = silu_f32(gf.x) * uf.x;
        const float a1 = silu_f32(gf.y) * uf.y;
        vals[2 * i + 0] = a0;
        vals[2 * i + 1] = a1;
        amax = fmaxf(amax, fmaxf(fabsf(a0), fabsf(a1)));
    }

    const std::uint8_t sc_byte = quantize_ue4m3_device(amax * inv_6_tensor_scale);
    const float s_eff = decode_ue4m3_device(sc_byte) * act_tensor_scale;
    const float inv_s_eff = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
    const uint2 packed = quantize_16_f32_to_e2m1x16(vals, inv_s_eff);

    reinterpret_cast<uint2*>(act_fp4)[idx] = packed;
    act_scales[idx] = sc_byte;
}

__global__ void moe_unpermute_weighted_add_kernel(
    const __nv_bfloat16* __restrict__ down_perm,
    const int* __restrict__ slot_to_perm_row,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_down,
    const float* __restrict__ shared_weights,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ Y_out,
    int num_tokens,
    int top_k,
    int H) {
    const int vec_per_row = H >> 3;  // 8 BF16 per uint4
    const int total_vecs = num_tokens * vec_per_row;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) {
        return;
    }

    const int token = idx / vec_per_row;
    const int vec = idx - token * vec_per_row;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (residual != nullptr) {
        const uint4 rv = reinterpret_cast<const uint4*>(residual)[idx];
        const std::uint32_t rw[4] = {rv.x, rv.y, rv.z, rv.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = bf16x2_u32_to_float2(rw[i]);
            acc[2 * i + 0] = f.x;
            acc[2 * i + 1] = f.y;
        }
    }

    const int slot_base = token * top_k;
    for (int k = 0; k < top_k; ++k) {
        const int perm_row = slot_to_perm_row[slot_base + k];
        const float w = topk_weights[slot_base + k];
        const uint4 dv = reinterpret_cast<const uint4*>(
            down_perm + static_cast<std::size_t>(perm_row) * static_cast<std::size_t>(H))[vec];
        const std::uint32_t dw[4] = {dv.x, dv.y, dv.z, dv.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = bf16x2_u32_to_float2(dw[i]);
            acc[2 * i + 0] = fmaf(f.x, w, acc[2 * i + 0]);
            acc[2 * i + 1] = fmaf(f.y, w, acc[2 * i + 1]);
        }
    }

    if (shared_down != nullptr) {
        const float sw = (shared_weights != nullptr) ? shared_weights[token] : 1.0f;
        const uint4 sv = reinterpret_cast<const uint4*>(shared_down)[idx];
        const std::uint32_t swv[4] = {sv.x, sv.y, sv.z, sv.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = bf16x2_u32_to_float2(swv[i]);
            acc[2 * i + 0] = fmaf(f.x, sw, acc[2 * i + 0]);
            acc[2 * i + 1] = fmaf(f.y, sw, acc[2 * i + 1]);
        }
    }

    uint4 out_v;
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[0], acc[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[2], acc[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[4], acc[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[6], acc[7]);
    std::memcpy(&out_v.x, &b0, sizeof(b0));
    std::memcpy(&out_v.y, &b1, sizeof(b1));
    std::memcpy(&out_v.z, &b2, sizeof(b2));
    std::memcpy(&out_v.w, &b3, sizeof(b3));
    reinterpret_cast<uint4*>(Y_out)[idx] = out_v;
}

}  // namespace

namespace qwen4::moe {

// =============================================================================
// Host Repack Utilities (100% Lossless)
// =============================================================================
std::size_t moe_nvfp4_gate_up_repacked_bytes(int intermediate_size, int hidden_size) {
    if (intermediate_size <= 0 || hidden_size <= 0) {
        return 0;
    }
    const std::size_t num_rg = static_cast<std::size_t>(qwen4::div_up(intermediate_size * 2, kTileRows));
    const std::size_t num_kt = static_cast<std::size_t>(qwen4::div_up(hidden_size, kTileK));
    return num_rg * num_kt * sizeof(Nvfp4Tile4x256);
}

std::size_t moe_nvfp4_down_repacked_bytes(int hidden_size, int intermediate_size) {
    if (hidden_size <= 0 || intermediate_size <= 0) {
        return 0;
    }
    const std::size_t num_rg = static_cast<std::size_t>(qwen4::div_up(hidden_size, kTileRows));
    const std::size_t num_kt = static_cast<std::size_t>(qwen4::div_up(intermediate_size, kTileK));
    return num_rg * num_kt * sizeof(Nvfp4Tile4x256);
}

void repack_nvfp4_gate_up_host(
    const std::uint8_t* W_gate_fp4,
    const std::uint8_t* S_gate,
    const std::uint8_t* W_up_fp4,
    const std::uint8_t* S_up,
    std::uint8_t* repacked_gate_up_out,
    int intermediate_size,
    int hidden_size) {
    if ((intermediate_size & 1) != 0 || (hidden_size & 15) != 0) {
        std::fprintf(stderr, "[ERROR] repack_nvfp4_gate_up_host: I=%d must be even, H=%d divisible by 16\n",
                     intermediate_size, hidden_size);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }
    const int num_rg = intermediate_size / 2;  // each tile packs (gate[r0], up[r0], gate[r1], up[r1])
    const int num_kt = qwen4::div_up(hidden_size, kTileK);
    const std::size_t row_w_bytes = static_cast<std::size_t>(hidden_size >> 1);
    const std::size_t row_s_bytes = static_cast<std::size_t>(hidden_size >> 4);

    auto* tiles = reinterpret_cast<Nvfp4Tile4x256*>(repacked_gate_up_out);
    std::memset(tiles, 0, static_cast<std::size_t>(num_rg) * static_cast<std::size_t>(num_kt) * sizeof(Nvfp4Tile4x256));

    for (int rg = 0; rg < num_rg; ++rg) {
        const int r0 = rg * 2 + 0;
        const int r1 = rg * 2 + 1;
        const std::uint8_t* w_ptrs[4] = {
            W_gate_fp4 + static_cast<std::size_t>(r0) * row_w_bytes,
            W_up_fp4   + static_cast<std::size_t>(r0) * row_w_bytes,
            W_gate_fp4 + static_cast<std::size_t>(r1) * row_w_bytes,
            W_up_fp4   + static_cast<std::size_t>(r1) * row_w_bytes,
        };
        const std::uint8_t* s_ptrs[4] = {
            S_gate + static_cast<std::size_t>(r0) * row_s_bytes,
            S_up   + static_cast<std::size_t>(r0) * row_s_bytes,
            S_gate + static_cast<std::size_t>(r1) * row_s_bytes,
            S_up   + static_cast<std::size_t>(r1) * row_s_bytes,
        };

        for (int kt = 0; kt < num_kt; ++kt) {
            Nvfp4Tile4x256& tile = tiles[static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt) + static_cast<std::size_t>(kt)];
            for (int lane = 0; lane < 32; ++lane) {
                const std::size_t byte_col = static_cast<std::size_t>(kt) * 128u + static_cast<std::size_t>(lane) * 4u;
                std::uint32_t words[4] = {0u, 0u, 0u, 0u};
                if (byte_col < row_w_bytes) {
                    const std::size_t to_copy = (row_w_bytes - byte_col) < 4u ? (row_w_bytes - byte_col) : 4u;
                    for (int r = 0; r < 4; ++r) {
                        std::memcpy(&words[r], w_ptrs[r] + byte_col, to_copy);
                    }
                }
                tile.weights[lane] = make_uint4(words[0], words[1], words[2], words[3]);
            }
            for (int g = 0; g < 16; ++g) {
                const std::size_t s_col = static_cast<std::size_t>(kt) * 16u + static_cast<std::size_t>(g);
                std::uint32_t s4 = 0u;
                if (s_col < row_s_bytes) {
                    for (int r = 0; r < 4; ++r) {
                        s4 |= (static_cast<std::uint32_t>(s_ptrs[r][s_col]) << (8 * r));
                    }
                }
                tile.scales[g] = s4;
            }
        }
    }
}

void repack_nvfp4_down_host(
    const std::uint8_t* W_down_fp4,
    const std::uint8_t* S_down,
    std::uint8_t* repacked_down_out,
    int hidden_size,
    int intermediate_size) {
    if ((intermediate_size & 15) != 0) {
        std::fprintf(stderr, "[ERROR] repack_nvfp4_down_host: K=%d must be divisible by 16\n", intermediate_size);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }
    const int num_rg = qwen4::div_up(hidden_size, kTileRows);
    const int num_kt = qwen4::div_up(intermediate_size, kTileK);
    const std::size_t row_w_bytes = static_cast<std::size_t>(intermediate_size >> 1);
    const std::size_t row_s_bytes = static_cast<std::size_t>(intermediate_size >> 4);

    auto* tiles = reinterpret_cast<Nvfp4Tile4x256*>(repacked_down_out);
    std::memset(tiles, 0, static_cast<std::size_t>(num_rg) * static_cast<std::size_t>(num_kt) * sizeof(Nvfp4Tile4x256));

    for (int rg = 0; rg < num_rg; ++rg) {
        for (int kt = 0; kt < num_kt; ++kt) {
            Nvfp4Tile4x256& tile = tiles[static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt) + static_cast<std::size_t>(kt)];
            for (int lane = 0; lane < 32; ++lane) {
                const std::size_t byte_col = static_cast<std::size_t>(kt) * 128u + static_cast<std::size_t>(lane) * 4u;
                std::uint32_t words[4] = {0u, 0u, 0u, 0u};
                for (int r = 0; r < 4; ++r) {
                    const int row = rg * 4 + r;
                    if (row < hidden_size && byte_col < row_w_bytes) {
                        const std::size_t to_copy = (row_w_bytes - byte_col) < 4u ? (row_w_bytes - byte_col) : 4u;
                        std::memcpy(&words[r], W_down_fp4 + static_cast<std::size_t>(row) * row_w_bytes + byte_col, to_copy);
                    }
                }
                tile.weights[lane] = make_uint4(words[0], words[1], words[2], words[3]);
            }
            for (int g = 0; g < 16; ++g) {
                const std::size_t s_col = static_cast<std::size_t>(kt) * 16u + static_cast<std::size_t>(g);
                std::uint32_t s4 = 0u;
                for (int r = 0; r < 4; ++r) {
                    const int row = rg * 4 + r;
                    if (row < hidden_size && s_col < row_s_bytes) {
                        s4 |= (static_cast<std::uint32_t>(S_down[static_cast<std::size_t>(row) * row_s_bytes + s_col]) << (8 * r));
                    }
                }
                tile.scales[g] = s4;
            }
        }
    }
}

// =============================================================================
// Decode Launch Wrappers (ZERO dynamic allocation!)
// =============================================================================
std::size_t moe_decode_workspace_bytes(int hidden_size, int intermediate_size) {
    std::size_t off = 0;
    auto add = [&](std::size_t bytes) {
        off = align_up(off, 128u) + bytes;
    };
    add(static_cast<std::size_t>(kQwen4ActivePaths) * static_cast<std::size_t>(intermediate_size) * sizeof(float));
    add(static_cast<std::size_t>(kQwen4ActivePaths) * static_cast<std::size_t>(hidden_size) * sizeof(float));
    add(static_cast<std::size_t>(intermediate_size) * sizeof(__nv_bfloat16));
    add(static_cast<std::size_t>(intermediate_size) * sizeof(__nv_bfloat16));
    add(static_cast<std::size_t>(intermediate_size) * sizeof(__nv_bfloat16));
    add(static_cast<std::size_t>(hidden_size) * sizeof(__nv_bfloat16));
    add(4u * sizeof(std::uint32_t));
    return align_up(off, 128u);
}

void moe_decode_nvfp4_serial(
    const __nv_bfloat16* x,
    const int* expert_ids,
    const float* expert_weights,
    const float* shared_weight,
    const MoeDecodeNvfp4Weights& weights,
    const __nv_bfloat16* residual,
    __nv_bfloat16* y_out,
    void* workspace,
    int hidden_size,
    int intermediate_size,
    cudaStream_t stream) {
    const DecodeWsView ws = bind_decode_ws(workspace, hidden_size, intermediate_size);
    const int gu_rgs = qwen4::div_up(intermediate_size, kTileRows);
    const int down_rgs = qwen4::div_up(hidden_size, kTileRows);

    for (int p = 0; p < kQwen4ActivePaths; ++p) {
        // 1. Gate GEMV (K = H = 2048 -> 4 warps/RG in-CTA split-K, exact Lesson 1.6 dispatch)
        serial_nvfp4_expert_gemv_kernel<4, 4><<<gu_rgs, 128, 0, stream>>>(
            x,
            weights.routed_gate_repacked, weights.routed_single_gu_stride_bytes,
            weights.routed_gate_up_scale,
            weights.shared_gate_repacked, weights.shared_gate_up_scale,
            expert_ids, p, ws.serial_g, intermediate_size, hidden_size);
        // 2. Up GEMV
        serial_nvfp4_expert_gemv_kernel<4, 4><<<gu_rgs, 128, 0, stream>>>(
            x,
            weights.routed_up_repacked, weights.routed_single_gu_stride_bytes,
            weights.routed_gate_up_scale,
            weights.shared_up_repacked, weights.shared_gate_up_scale,
            expert_ids, p, ws.serial_u, intermediate_size, hidden_size);
        // 3. SwiGLU
        serial_swiglu_kernel<<<qwen4::div_up(intermediate_size, 128), 128, 0, stream>>>(
            ws.serial_g, ws.serial_u, ws.serial_a, intermediate_size);
        // 4. Down GEMV (K = I = 512 -> 2 warps/CTA, 1 warp/RG, exact Lesson 1.6 dispatch)
        serial_nvfp4_expert_gemv_kernel<2, 1><<<qwen4::div_up(down_rgs, 2), 64, 0, stream>>>(
            ws.serial_a,
            weights.routed_down_repacked, weights.routed_down_stride_bytes,
            weights.routed_down_scale,
            weights.shared_down_repacked, weights.shared_down_scale,
            expert_ids, p, ws.serial_d, hidden_size, intermediate_size);
        // 5. Weight scale & store path partial
        const float* w_ptr = (p < kQwen4TopK) ? expert_weights : shared_weight;
        serial_store_weighted_path_kernel<<<qwen4::div_up(hidden_size, 128), 128, 0, stream>>>(
            ws.serial_d, w_ptr, p, ws.partial_y, hidden_size);
    }

    serial_reduce_paths_kernel<<<qwen4::div_up(hidden_size, 128), 128, 0, stream>>>(
        ws.partial_y, residual, y_out, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

void moe_decode_nvfp4_grouped_fused(
    const __nv_bfloat16* x,
    const int* expert_ids,
    const float* expert_weights,
    const float* shared_weight,
    const MoeDecodeNvfp4Weights& weights,
    const __nv_bfloat16* residual,
    __nv_bfloat16* y_out,
    void* workspace,
    int hidden_size,
    int intermediate_size,
    cudaStream_t stream) {
    if (hidden_size > 2048 || intermediate_size > 512 || (hidden_size % 256) != 0 || (intermediate_size % 256) != 0) {
        std::fprintf(stderr, "[ERROR] moe_decode_nvfp4_grouped_fused: unsupported H=%d, I=%d\n",
                     hidden_size, intermediate_size);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }

    // Query resident persistent CTA cap & cooperative launch ONCE (zero runtime overhead & CUDA Graph safe!)
    // Cap at 144 CTAs (4 CTAs/SM = 9 paths x 16 CTAs/path) leaving occupancy margin for WDDM forward progress.
    static int s_persistent_grid = 0;
    static bool s_use_coop = false;
    if (s_persistent_grid == 0) {
        int dev = 0;
        int sm_count = qwen4::hw::kSmCount;
        int max_blocks_per_sm = 0;
        int coop_attr = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&coop_attr, cudaDevAttrCooperativeLaunch, dev));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm, moe_decode_nvfp4_grouped_fused_kernel, 128, 0));
        s_use_coop = (coop_attr != 0);
        // Leave >=1 CTA/SM headroom if non-cooperative; cap at 16 CTAs/path (144 CTAs = 4 CTAs/SM on 36 SMs)
        const int safe_per_sm = s_use_coop
            ? max_blocks_per_sm
            : ((max_blocks_per_sm > 1) ? (max_blocks_per_sm - 1) : 1);
        int ctas_per_path = (safe_per_sm * sm_count) / kQwen4ActivePaths;
        if (ctas_per_path > 16) {
            ctas_per_path = 16;  // 9 * 16 = 144 CTAs = exact 4 CTAs/SM on 36-SM RTX 5060 Ti (4x128 >= H=2048)
        }
        if (ctas_per_path < 1) {
            ctas_per_path = 1;
        }
        s_persistent_grid = ctas_per_path * kQwen4ActivePaths;
    }

    const DecodeWsView ws = bind_decode_ws(workspace, hidden_size, intermediate_size);
    if (s_use_coop) {
        const __nv_bfloat16* a_x = x;
        const int* a_ids = expert_ids;
        const float* a_ew = expert_weights;
        const float* a_sw = shared_weight;
        const std::uint8_t* a_rgu = weights.routed_gate_up_repacked;
        const std::uint8_t* a_rd = weights.routed_down_repacked;
        const float* a_rgus = weights.routed_gate_up_scale;
        const float* a_rds = weights.routed_down_scale;
        std::size_t a_rgust = weights.routed_gate_up_stride_bytes;
        std::size_t a_rdst = weights.routed_down_stride_bytes;
        const std::uint8_t* a_sgu = weights.shared_gate_up_repacked;
        const std::uint8_t* a_sd = weights.shared_down_repacked;
        float a_sgus = weights.shared_gate_up_scale;
        float a_sds = weights.shared_down_scale;
        const __nv_bfloat16* a_res = residual;
        __nv_bfloat16* a_y = y_out;
        float* a_act = ws.act_buf;
        float* a_py = ws.partial_y;
        std::uint32_t* a_b1a = ws.bar1_arr;
        std::uint32_t* a_b1g = ws.bar1_gen;
        std::uint32_t* a_b2a = ws.bar2_arr;
        std::uint32_t* a_b2g = ws.bar2_gen;
        int a_H = hidden_size;
        int a_I = intermediate_size;
        void* args[] = {
            &a_x, &a_ids, &a_ew, &a_sw,
            &a_rgu, &a_rd, &a_rgus, &a_rds, &a_rgust, &a_rdst,
            &a_sgu, &a_sd, &a_sgus, &a_sds,
            &a_res, &a_y, &a_act, &a_py,
            &a_b1a, &a_b1g, &a_b2a, &a_b2g,
            &a_H, &a_I
        };
        CUDA_CHECK(cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(moe_decode_nvfp4_grouped_fused_kernel),
            dim3(static_cast<unsigned>(s_persistent_grid)), dim3(128), args, 0, stream));
    } else {
        moe_decode_nvfp4_grouped_fused_kernel<<<s_persistent_grid, 128, 0, stream>>>(
            x,
            expert_ids,
            expert_weights,
            shared_weight,
            weights.routed_gate_up_repacked,
            weights.routed_down_repacked,
            weights.routed_gate_up_scale,
            weights.routed_down_scale,
            weights.routed_gate_up_stride_bytes,
            weights.routed_down_stride_bytes,
            weights.shared_gate_up_repacked,
            weights.shared_down_repacked,
            weights.shared_gate_up_scale,
            weights.shared_down_scale,
            residual,
            y_out,
            ws.act_buf,
            ws.partial_y,
            ws.bar1_arr,
            ws.bar1_gen,
            ws.bar2_arr,
            ws.bar2_gen,
            hidden_size,
            intermediate_size);
        CUDA_CHECK(cudaGetLastError());
    }
}

// =============================================================================
// Batch / Prefill Launch Wrappers (ZERO dynamic allocation!)
// =============================================================================
void moe_build_uniform_tile_table(
    MoeTileDesc* tile_table_out,
    int* num_tiles_out,
    int num_groups,
    int m_per_group,
    cudaStream_t stream) {
    const int total = num_groups * qwen4::div_up(m_per_group, kBM);
    build_uniform_tile_table_kernel<<<qwen4::div_up(total, 128), 128, 0, stream>>>(
        tile_table_out, num_tiles_out, num_groups, m_per_group);
    CUDA_CHECK(cudaGetLastError());
}

void moe_grouped_gemm_nvfp4_w4a4(
    const std::uint8_t* A_fp4,
    const std::uint8_t* A_scales,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    const float* w_tensor_scales,
    float x_tensor_scale,
    __nv_bfloat16* Y_out,
    const MoeTileDesc* tile_table,
    const int* d_num_m_tiles,
    int max_m_tiles,
    int N,
    int K,
    cudaStream_t stream) {
    if (max_m_tiles <= 0 || N <= 0 || K <= 0) {
        return;
    }
    if ((N % kBN) != 0 || (K % kBK) != 0) {
        std::fprintf(stderr, "[ERROR] moe_grouped_gemm_nvfp4_w4a4: N=%d (mod 64) K=%d (mod 128)\n", N, K);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }
    const dim3 grid(static_cast<unsigned>(N / kBN), static_cast<unsigned>(max_m_tiles));
    moe_grouped_gemm_nvfp4_w4a4_kernel<<<grid, 256, 0, stream>>>(
        A_fp4, A_scales, W_fp4, W_scales, w_tensor_scales, x_tensor_scale,
        Y_out, tile_table, d_num_m_tiles, N, K);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t moe_prefill_workspace_bytes(
    int max_tokens,
    int num_experts,
    int top_k,
    int hidden_size,
    int intermediate_size) {
    const std::size_t total_slots = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(top_k);
    const std::size_t max_m_tiles = static_cast<std::size_t>(qwen4::div_up(static_cast<int>(total_slots), kBM) + num_experts);
    const std::size_t shared_tiles = static_cast<std::size_t>(qwen4::div_up(max_tokens, kBM));
    std::size_t off = 0;
    auto add = [&](std::size_t bytes) {
        off = align_up(off, 128u) + bytes;
    };
    add(static_cast<std::size_t>(num_experts) * sizeof(int));
    add(static_cast<std::size_t>(num_experts + 1) * sizeof(int));
    add(static_cast<std::size_t>(num_experts) * sizeof(int));
    add(max_m_tiles * sizeof(MoeTileDesc));
    add(sizeof(int));
    add(total_slots * sizeof(int));
    add(total_slots * sizeof(int));
    add(total_slots * static_cast<std::size_t>(hidden_size >> 1));
    add(total_slots * static_cast<std::size_t>(hidden_size >> 4));
    add(total_slots * static_cast<std::size_t>(2 * intermediate_size) * sizeof(__nv_bfloat16));
    add(total_slots * static_cast<std::size_t>(intermediate_size >> 1));
    add(total_slots * static_cast<std::size_t>(intermediate_size >> 4));
    add(total_slots * static_cast<std::size_t>(hidden_size) * sizeof(__nv_bfloat16));
    add(shared_tiles * sizeof(MoeTileDesc));
    add(sizeof(int));
    add(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(hidden_size >> 1));
    add(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(hidden_size >> 4));
    add(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(2 * intermediate_size) * sizeof(__nv_bfloat16));
    add(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(intermediate_size >> 1));
    add(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(intermediate_size >> 4));
    add(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(hidden_size) * sizeof(__nv_bfloat16));
    return align_up(off, 128u);
}

MoePrefillWorkspace moe_prefill_bind_workspace(
    void* base_ptr,
    int max_tokens,
    int num_experts,
    int top_k,
    int hidden_size,
    int intermediate_size) {
    const std::size_t total_slots = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(top_k);
    const std::size_t max_m_tiles = static_cast<std::size_t>(qwen4::div_up(static_cast<int>(total_slots), kBM) + num_experts);
    const std::size_t shared_tiles = static_cast<std::size_t>(qwen4::div_up(max_tokens, kBM));
    auto* p = static_cast<std::uint8_t*>(base_ptr);
    std::size_t off = 0;
    auto alloc = [&](std::size_t bytes) -> void* {
        off = align_up(off, 128u);
        void* ptr = p + off;
        off += bytes;
        return ptr;
    };
    MoePrefillWorkspace ws{};
    ws.expert_counts     = static_cast<int*>(alloc(static_cast<std::size_t>(num_experts) * sizeof(int)));
    ws.expert_offsets    = static_cast<int*>(alloc(static_cast<std::size_t>(num_experts + 1) * sizeof(int)));
    ws.expert_cursors    = static_cast<int*>(alloc(static_cast<std::size_t>(num_experts) * sizeof(int)));
    ws.tile_table        = static_cast<MoeTileDesc*>(alloc(max_m_tiles * sizeof(MoeTileDesc)));
    ws.num_m_tiles       = static_cast<int*>(alloc(sizeof(int)));
    ws.perm_src_slot     = static_cast<int*>(alloc(total_slots * sizeof(int)));
    ws.slot_to_perm_row  = static_cast<int*>(alloc(total_slots * sizeof(int)));
    ws.x_perm_fp4        = static_cast<std::uint8_t*>(alloc(total_slots * static_cast<std::size_t>(hidden_size >> 1)));
    ws.x_perm_scales     = static_cast<std::uint8_t*>(alloc(total_slots * static_cast<std::size_t>(hidden_size >> 4)));
    ws.gate_up_buf       = static_cast<__nv_bfloat16*>(alloc(total_slots * static_cast<std::size_t>(2 * intermediate_size) * sizeof(__nv_bfloat16)));
    ws.act_perm_fp4      = static_cast<std::uint8_t*>(alloc(total_slots * static_cast<std::size_t>(intermediate_size >> 1)));
    ws.act_perm_scales   = static_cast<std::uint8_t*>(alloc(total_slots * static_cast<std::size_t>(intermediate_size >> 4)));
    ws.down_perm_buf     = static_cast<__nv_bfloat16*>(alloc(total_slots * static_cast<std::size_t>(hidden_size) * sizeof(__nv_bfloat16)));
    ws.shared_tile_table = static_cast<MoeTileDesc*>(alloc(shared_tiles * sizeof(MoeTileDesc)));
    ws.shared_num_m_tiles = static_cast<int*>(alloc(sizeof(int)));
    ws.x_shared_fp4      = static_cast<std::uint8_t*>(alloc(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(hidden_size >> 1)));
    ws.x_shared_scales   = static_cast<std::uint8_t*>(alloc(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(hidden_size >> 4)));
    ws.shared_gu_buf     = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(2 * intermediate_size) * sizeof(__nv_bfloat16)));
    ws.shared_act_fp4    = static_cast<std::uint8_t*>(alloc(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(intermediate_size >> 1)));
    ws.shared_act_scales = static_cast<std::uint8_t*>(alloc(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(intermediate_size >> 4)));
    ws.shared_down_buf   = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(hidden_size) * sizeof(__nv_bfloat16)));
    return ws;
}

void moe_dispatch_permute_quantize_nvfp4(
    const __nv_bfloat16* X,
    const int* topk_ids,
    MoePrefillWorkspace& ws,
    float x_tensor_scale,
    int num_tokens,
    int num_experts,
    int top_k,
    int K,
    cudaStream_t stream) {
    if (num_experts <= 0 || num_experts > 256) {
        std::fprintf(stderr, "[ERROR] moe_dispatch_permute_quantize_nvfp4: num_experts=%d must be in [1, 256]\n",
                     num_experts);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }
    const int total_slots = num_tokens * top_k;
    moe_dispatch_plan_kernel<<<1, 256, 0, stream>>>(
        topk_ids, total_slots, num_experts,
        ws.expert_counts, ws.expert_offsets, ws.expert_cursors,
        ws.tile_table, ws.num_m_tiles);

    moe_scatter_slot_indices_kernel<<<qwen4::div_up(total_slots, 256), 256, 0, stream>>>(
        topk_ids, total_slots, ws.expert_cursors, ws.perm_src_slot, ws.slot_to_perm_row);

    const int total_groups = total_slots * (K >> 4);
    const float inv_6_ts = 1.0f / (6.0f * x_tensor_scale);
    moe_permute_quantize_nvfp4_kernel<<<qwen4::div_up(total_groups, 256), 256, 0, stream>>>(
        X, ws.perm_src_slot, ws.x_perm_fp4, ws.x_perm_scales,
        inv_6_ts, x_tensor_scale, total_slots, top_k, K);
    CUDA_CHECK(cudaGetLastError());
}

void moe_quantize_bf16_to_nvfp4(
    const __nv_bfloat16* X,
    std::uint8_t* X_fp4,
    std::uint8_t* X_scales,
    float x_tensor_scale,
    int num_rows,
    int K,
    cudaStream_t stream) {
    const int total_groups = num_rows * (K >> 4);
    const float inv_6_ts = 1.0f / (6.0f * x_tensor_scale);
    moe_quantize_bf16_to_nvfp4_kernel<<<qwen4::div_up(total_groups, 256), 256, 0, stream>>>(
        X, X_fp4, X_scales, inv_6_ts, x_tensor_scale, num_rows, K);
    CUDA_CHECK(cudaGetLastError());
}

void moe_swiglu_quantize_nvfp4(
    const __nv_bfloat16* gate_up,
    std::uint8_t* act_fp4,
    std::uint8_t* act_scales,
    float act_tensor_scale,
    int num_rows,
    int intermediate_size,
    cudaStream_t stream) {
    const int total_groups = num_rows * (intermediate_size >> 4);
    const float inv_6_ts = 1.0f / (6.0f * act_tensor_scale);
    moe_swiglu_quantize_nvfp4_kernel<<<qwen4::div_up(total_groups, 256), 256, 0, stream>>>(
        gate_up, act_fp4, act_scales, inv_6_ts, act_tensor_scale, num_rows, intermediate_size);
    CUDA_CHECK(cudaGetLastError());
}

void moe_unpermute_weighted_add(
    const __nv_bfloat16* down_perm,
    const int* slot_to_perm_row,
    const float* topk_weights,
    const __nv_bfloat16* shared_down,
    const float* shared_weights,
    const __nv_bfloat16* residual,
    __nv_bfloat16* Y_out,
    int num_tokens,
    int top_k,
    int hidden_size,
    cudaStream_t stream) {
    const int total_vecs = num_tokens * (hidden_size >> 3);
    moe_unpermute_weighted_add_kernel<<<qwen4::div_up(total_vecs, 256), 256, 0, stream>>>(
        down_perm, slot_to_perm_row, topk_weights, shared_down, shared_weights,
        residual, Y_out, num_tokens, top_k, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

void moe_prefill_nvfp4_grouped(
    const __nv_bfloat16* X,
    const int* topk_ids,
    const float* topk_weights,
    const float* shared_weights,
    const MoePrefillNvfp4Weights& weights,
    const __nv_bfloat16* residual,
    __nv_bfloat16* Y_out,
    MoePrefillWorkspace& ws,
    float x_tensor_scale,
    float act_tensor_scale,
    int num_tokens,
    int num_experts,
    int top_k,
    int hidden_size,
    int intermediate_size,
    cudaStream_t stream) {
    if (num_experts <= 0 || num_experts > 256) {
        std::fprintf(stderr, "[ERROR] moe_dispatch_permute_quantize_nvfp4: num_experts=%d must be in [1, 256]\n",
                     num_experts);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }
    const int total_slots = num_tokens * top_k;
    const int max_m_tiles = qwen4::div_up(total_slots, kBM) + num_experts;

    // 1. Token Routing Dispatch + Permute + Online NVFP4 Activation Quantization
    moe_dispatch_permute_quantize_nvfp4(
        X, topk_ids, ws, x_tensor_scale, num_tokens, num_experts, top_k, hidden_size, stream);

    // 2. Routed Grouped Gate+Up NVFP4 W4A4 Tensor Core GEMM ([total_slots, 2*I])
    moe_grouped_gemm_nvfp4_w4a4(
        ws.x_perm_fp4, ws.x_perm_scales,
        weights.routed_gate_up_fp4, weights.routed_gate_up_scales,
        weights.routed_gate_up_tensor_scales, x_tensor_scale,
        ws.gate_up_buf, ws.tile_table, ws.num_m_tiles, max_m_tiles,
        2 * intermediate_size, hidden_size, stream);

    // 3. Fused SwiGLU + Online NVFP4 Re-Quantization
    moe_swiglu_quantize_nvfp4(
        ws.gate_up_buf, ws.act_perm_fp4, ws.act_perm_scales,
        act_tensor_scale, total_slots, intermediate_size, stream);

    // 4. Routed Grouped Down NVFP4 W4A4 Tensor Core GEMM ([total_slots, H])
    moe_grouped_gemm_nvfp4_w4a4(
        ws.act_perm_fp4, ws.act_perm_scales,
        weights.routed_down_fp4, weights.routed_down_scales,
        weights.routed_down_tensor_scales, act_tensor_scale,
        ws.down_perm_buf, ws.tile_table, ws.num_m_tiles, max_m_tiles,
        hidden_size, intermediate_size, stream);

    // 5. Shared Expert NVFP4 W4A4 Path (if provided)
    const __nv_bfloat16* shared_down_ptr = nullptr;
    if (weights.shared_gate_up_fp4 != nullptr && weights.shared_down_fp4 != nullptr) {
        const int shared_tiles = qwen4::div_up(num_tokens, kBM);
        moe_build_uniform_tile_table(ws.shared_tile_table, ws.shared_num_m_tiles, 1, num_tokens, stream);
        moe_quantize_bf16_to_nvfp4(X, ws.x_shared_fp4, ws.x_shared_scales, x_tensor_scale, num_tokens, hidden_size, stream);
        moe_grouped_gemm_nvfp4_w4a4(
            ws.x_shared_fp4, ws.x_shared_scales,
            weights.shared_gate_up_fp4, weights.shared_gate_up_scales,
            weights.shared_gate_up_tensor_scale, x_tensor_scale,
            ws.shared_gu_buf, ws.shared_tile_table, ws.shared_num_m_tiles, shared_tiles,
            2 * intermediate_size, hidden_size, stream);
        moe_swiglu_quantize_nvfp4(
            ws.shared_gu_buf, ws.shared_act_fp4, ws.shared_act_scales,
            act_tensor_scale, num_tokens, intermediate_size, stream);
        moe_grouped_gemm_nvfp4_w4a4(
            ws.shared_act_fp4, ws.shared_act_scales,
            weights.shared_down_fp4, weights.shared_down_scales,
            weights.shared_down_tensor_scale, act_tensor_scale,
            ws.shared_down_buf, ws.shared_tile_table, ws.shared_num_m_tiles, shared_tiles,
            hidden_size, intermediate_size, stream);
        shared_down_ptr = ws.shared_down_buf;
    }

    // 6. Weighted Unpermute + Shared Expert + Optional Residual
    moe_unpermute_weighted_add(
        ws.down_perm_buf, ws.slot_to_perm_row, topk_weights,
        shared_down_ptr, shared_weights, residual, Y_out,
        num_tokens, top_k, hidden_size, stream);
}

}  // namespace qwen4::moe
