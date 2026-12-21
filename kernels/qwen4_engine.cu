#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/fusion.cuh"
#include "qwen4_sm120/gemm.cuh"
#include "qwen4_sm120/gemv.cuh"
#include "qwen4_sm120/moe_system.cuh"
#include "qwen4_sm120/sequence.cuh"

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
#include <string>
#include <vector>

#if defined(__linux__)
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#endif

namespace {

// =============================================================================
// Low-Level sm_120a PTX & Helper Primitives (ZERO cuBLAS / cuDNN / CUTLASS)
// =============================================================================
constexpr int kTileRows = 4;
constexpr int kTileK = 256;

struct alignas(16) Nvfp4Tile4x256 {
    uint4 weights[32];
    std::uint32_t scales[16];
};
static_assert(sizeof(Nvfp4Tile4x256) == 576, "Nvfp4Tile4x256 must be 576 bytes");

struct alignas(16) Q2G32Tile4x256 {
    uint2 weights[32];        // 256 B: lane l -> .x=(r0 lo16, r1 hi16), .y=(r2 lo16, r3 hi16)
    std::uint32_t scales[8];  //  32 B: group g=(l>>2) -> 4 UE4M3 scales for rows 0..3
};
static_assert(sizeof(Q2G32Tile4x256) == 288, "Q2G32Tile4x256 must be exactly 288 bytes (0% padding)");

constexpr std::size_t align_up(std::size_t n, std::size_t a) {
    return (n + a - 1u) & ~(a - 1u);
}

__device__ __forceinline__ float2 bf16x2_u32_to_float2(std::uint32_t bits) {
    __nv_bfloat162 v;
    std::memcpy(&v, &bits, sizeof(v));
    return __bfloat1622float2(v);
}

__device__ __forceinline__ uint4 ld_nc_na_u4(const void* ptr) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_nc_na_u2(const void* ptr) {
    uint2 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];\n"
        : "=r"(v.x), "=r"(v.y)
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
    (void)packed;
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
    (void)packed;
    h0 = h1 = h2 = h3 = __float2half2_rn(0.0f);
#endif
}

__device__ __forceinline__ float dot_e2m1x8_h2x4(
    std::uint32_t w_packed,
    const __half2& hx0,
    const __half2& hx1,
    const __half2& hx2,
    const __half2& hx3) {
    __half2 h0, h1, h2, h3;
    decode_e2m1x8_to_half2x4(w_packed, h0, h1, h2, h3);
    __half2 s0 = __hmul2(h0, hx0);
    __half2 s1 = __hmul2(h1, hx1);
    s0 = __hfma2(h2, hx2, s0);
    s1 = __hfma2(h3, hx3, s1);
    const float2 f = __half22float2(__hadd2(s0, s1));
    return f.x + f.y;
}

__device__ __forceinline__ __half2 u32_as_half2(std::uint32_t u) {
    __half2 h;
    std::memcpy(&h, &u, sizeof(h));
    return h;
}

__device__ __forceinline__ std::uint32_t lop3_and_or(
    std::uint32_t a,
    std::uint32_t b,
    std::uint32_t c) {
    std::uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Zero-I2F Dual-Row 2-bit symmetric {-3,-1,+1,+3} FP16x2 dot product (2 rows x 8 weights in parallel!)
// Uses exact IEEE-754 binary16 exponent-bias bit placement (1x LOP3 + 1x HADD2 + 1x HFMA2 per pair, 0 I2F!).
__device__ __forceinline__ float2 dot_q2x8_pair_h2(
    std::uint32_t w01,
    const __half2& hx0,
    const __half2& hx1,
    const __half2& hx2,
    const __half2& hx3) {
    constexpr std::uint32_t kB2 = 0x60006000u, kM2 = 0x000C000Cu, kN2 = 0xE006E006u;
    constexpr std::uint32_t kB4 = 0x58005800u, kM4 = 0x00300030u, kN4 = 0xD818D818u;
    constexpr std::uint32_t kB6 = 0x50005000u, kM6 = 0x00C000C0u, kN6 = 0xD060D060u;
    constexpr std::uint32_t kB8 = 0x48004800u, kM8 = 0x03000300u, kN8 = 0xC980C980u;

    const std::uint32_t w_shl2 = w01 << 2;
    const std::uint32_t w_shr6 = w01 >> 6;

    const __half2 d0 = __hadd2(u32_as_half2(lop3_and_or(w_shl2, kM2, kB2)), u32_as_half2(kN2));
    const __half2 d1 = __hadd2(u32_as_half2(lop3_and_or(w01,    kM2, kB2)), u32_as_half2(kN2));
    const __half2 d2 = __hadd2(u32_as_half2(lop3_and_or(w01,    kM4, kB4)), u32_as_half2(kN4));
    const __half2 d3 = __hadd2(u32_as_half2(lop3_and_or(w01,    kM6, kB6)), u32_as_half2(kN6));
    const __half2 d4 = __hadd2(u32_as_half2(lop3_and_or(w01,    kM8, kB8)), u32_as_half2(kN8));
    const __half2 d5 = __hadd2(u32_as_half2(lop3_and_or(w_shr6, kM4, kB4)), u32_as_half2(kN4));
    const __half2 d6 = __hadd2(u32_as_half2(lop3_and_or(w_shr6, kM6, kB6)), u32_as_half2(kN6));
    const __half2 d7 = __hadd2(u32_as_half2(lop3_and_or(w_shr6, kM8, kB8)), u32_as_half2(kN8));

    __half2 s0 = __hmul2(d0, __low2half2(hx0));
    __half2 s1 = __hmul2(d1, __high2half2(hx0));
    s0 = __hfma2(d2, __low2half2(hx1),  s0);
    s1 = __hfma2(d3, __high2half2(hx1), s1);
    s0 = __hfma2(d4, __low2half2(hx2),  s0);
    s1 = __hfma2(d5, __high2half2(hx2), s1);
    s0 = __hfma2(d6, __low2half2(hx3),  s0);
    s1 = __hfma2(d7, __high2half2(hx3), s1);
    return __half22float2(__hadd2(s0, s1));
}

// Exact bit-for-bit conversion of 8 x 2-bit {-3,-1,+1,+3} into 8 x E2M1 nibbles ({0xD,0xA,0x2,0x5})
__device__ __forceinline__ std::uint32_t q2x8_to_e2m1x8(std::uint32_t bits16) {
    constexpr std::uint32_t kLut = 0x52ADu;  // c=0->0xD(-3), c=1->0xA(-1), c=2->0x2(+1), c=3->0x5(+3)
    std::uint32_t out = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t c = (bits16 >> (2 * i)) & 3u;
        const std::uint32_t nib = (kLut >> (c * 4u)) & 0xFu;
        out |= (nib << (4 * i));
    }
    return out;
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

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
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
    std::uint32_t lo = 0u, hi = 0u;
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

__device__ __forceinline__ uint4 ld_cg_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ void st_cg_u32(void* ptr, std::uint32_t v) {
    asm volatile("st.global.cg.u32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_cg_f4(void* ptr, float x, float y, float z, float w) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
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

// Same DecodeWsView layout as moe_grouped.cu (keeps workspace 100% interchangeable!)
// Note: moe_decode_workspace_bytes aligns the tail after `bars` to 128 B (32 uint32s),
// so bars[4..21] cleanly hold 9 per-path bar1_arr + 9 per-path bar1_gen with 0 extra bytes!
struct DecodeWsView {
    float* act_buf;
    float* partial_y;
    __nv_bfloat16* serial_g;
    __nv_bfloat16* serial_u;
    __nv_bfloat16* serial_a;
    __nv_bfloat16* serial_d;
    std::uint32_t* bar1_arr;
    std::uint32_t* bar1_gen;
    std::uint32_t* bar2_arr;
    std::uint32_t* bar2_gen;
    std::uint32_t* bar1_path_arr;  // [9] per-path local barriers
    std::uint32_t* bar1_path_gen;  // [9] per-path local barriers
};

DecodeWsView bind_decode_ws_engine(void* base, int H, int I) {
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
    v.bar1_arr      = bars + 0;
    v.bar1_gen      = bars + 1;
    v.bar2_arr      = bars + 2;
    v.bar2_gen      = bars + 3;
    v.bar1_path_arr = bars + 4;   // bars[4..12]
    v.bar1_path_gen = bars + 13;  // bars[13..21]
    return v;
}

// =============================================================================
// Zero-Barrier 2-Kernel Q2_G32 (8 Routed) + NVFP4 (1 Shared) Decode MoE
//   Kernel 1 (Gate+Up+SwiGLU -> FP16 act_buf[9, I]):
//     - Normal non-cooperative launch (0 barriers, 100% HW dynamic load balancing)
//     - Shared path (blockIdx.y == 0) dispatched FIRST so 2x tiles never tail-stall
//     - x[H] pre-converted ONCE to FP16x2 in SMEM (4 KB), 1 warp/RG (4 RGs/CTA)
//   Kernel 2 (Down + 10-Warp Exact-576B/Warp Balanced Reduce + Optional Residual/HC):
//     - 1 CTA per output row-group (512 CTAs for H=2048), 10 warps (320 threads)/CTA:
//         Warps 0..7 : Routed Q2_G32 experts 0..7 (2 tiles x 288 B = 576 B/warp)
//         Warp  8    : Shared NVFP4 kt=0          (1 tile  x 576 B = 576 B/warp)
//         Warp  9    : Shared NVFP4 kt=1          (1 tile  x 576 B = 576 B/warp)
//     - ZERO partial_y DRAM/L2 traffic! ZERO bar1/bar2! act_buf_h (9 KB) 100% L1-hit!
// =============================================================================
// =============================================================================
// Single-Launch Persistent 8-Routed(Q2_G32) + 1-Shared(NVFP4) Decode MoE
//   - 288 CTAs = exact 8 CTAs/SM on 36-SM RTX 5060 Ti (32 CTAs/path x 9 paths)
//   - Zero-I2F Dual-Row FP16x2 Q2 unpack (1x lop3.b32 0xEA + 1x HADD2 + 1x HFMA2)
//   - Per-path local bar1[path] (zero cross-path stall between Phase 1 & Phase 2!)
//   - FP16 act_buf_h (2x less L2 traffic, zero f32->f16 conversion in Phase 2!)
//   - Vectorized float4 multi-CTA Phase 3 + optional fused Post-MoE HC Inject!
// =============================================================================
__global__ __launch_bounds__(128, 9) void moe_decode_q2g32_grouped_fused_kernel(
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
    __nv_bfloat16* __restrict__ R_hc_inout,
    const float* __restrict__ H_post_hc,
    __half* act_buf_h,
    float* partial_y,
    std::uint32_t* bar1_arr,
    std::uint32_t* bar1_gen,
    std::uint32_t* bar2_arr,
    std::uint32_t* bar2_gen,
    int ctas_shift,
    int H,
    int I) {
    constexpr int kWarpsPerBlock = 4;
    constexpr int kPaths = qwen4::moe::kQwen4ActivePaths;

    union alignas(16) SharedBuf {
        uint4 x_h2_u4[256];    // 2048 FP16 = 4096 B
        uint4 act_h2_u4[64];   //  512 FP16 = 1024 B
    };
    __shared__ SharedBuf smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Power-of-2 bitshift path indexing (0 integer divisions!)
    const int bid = static_cast<int>(blockIdx.x);
    const int ctas_per_path = 1 << ctas_shift;
    const int path = bid >> ctas_shift;
    const int local_cta = bid & (ctas_per_path - 1);
    const int local_warp = local_cta * kWarpsPerBlock + warp_id;
    const int warps_per_path = ctas_per_path * kWarpsPerBlock;

    // Pre-convert BF16 x[H] -> FP16x2 ONCE in SMEM (0 conversions in K-loop!)
    const int h_u4 = H >> 3;
    const uint4* x_gmem = reinterpret_cast<const uint4*>(x);
    for (int i = tid; i < h_u4; i += blockDim.x) {
        const uint4 bv = x_gmem[i];
        const __half2 h0 = __float22half2_rn(bf16x2_u32_to_float2(bv.x));
        const __half2 h1 = __float22half2_rn(bf16x2_u32_to_float2(bv.y));
        const __half2 h2 = __float22half2_rn(bf16x2_u32_to_float2(bv.z));
        const __half2 h3 = __float22half2_rn(bf16x2_u32_to_float2(bv.w));
        uint4 hv;
        std::memcpy(&hv.x, &h0, 4);
        std::memcpy(&hv.y, &h1, 4);
        std::memcpy(&hv.z, &h2, 4);
        std::memcpy(&hv.w, &h3, 4);
        smem.x_h2_u4[i] = hv;
    }
    __syncthreads();

    const bool is_shared = (path == qwen4::moe::kQwen4TopK);
    const int expert_id = is_shared ? 0 : expert_ids[path];
    const float gu_scale = is_shared ? shared_gu_scale : routed_gu_scales[expert_id];
    const int num_gu_rg = I >> 1;
    const int num_kt_h = H >> 8;
    __half* path_act = act_buf_h + static_cast<std::size_t>(path) * static_cast<std::size_t>(I);

    // Phase 1: Gate + Up + SwiGLU -> FP16 path_act[I]
    if (!is_shared) {
        const auto* gu_tiles = reinterpret_cast<const Q2G32Tile4x256*>(
            routed_gu_bank + static_cast<std::size_t>(expert_id) * routed_gu_stride);
        const int s_idx = lane >> 2;
        for (int rg = local_warp; rg < num_gu_rg; rg += warps_per_path) {
            const Q2G32Tile4x256* rg_tiles =
                gu_tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt_h);
            float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
            #pragma unroll 4
            for (int kt = 0; kt < num_kt_h; ++kt) {
                const Q2G32Tile4x256& tile = rg_tiles[kt];
                const uint2 w = ld_nc_na_u2(&tile.weights[lane]);
                const std::uint32_t s4 = ld_nc_na_u32(&tile.scales[s_idx]);
                const uint4 xv = smem.x_h2_u4[kt * 32 + lane];

                __half2 sh0, sh1;
                decode_e4m3x4_to_half2x2(s4, sh0, sh1);
                const float2 s01 = __half22float2(sh0);
                const float2 s23 = __half22float2(sh1);

                const __half2 hx0 = u32_as_half2(xv.x);
                const __half2 hx1 = u32_as_half2(xv.y);
                const __half2 hx2 = u32_as_half2(xv.z);
                const __half2 hx3 = u32_as_half2(xv.w);

                const float2 d01 = dot_q2x8_pair_h2(w.x, hx0, hx1, hx2, hx3);
                const float2 d23 = dot_q2x8_pair_h2(w.y, hx0, hx1, hx2, hx3);
                g0 = fmaf(d01.x, s01.x, g0);
                u0 = fmaf(d01.y, s01.y, u0);
                g1 = fmaf(d23.x, s23.x, g1);
                u1 = fmaf(d23.y, s23.y, u1);
            }
            g0 = warp_reduce_sum(g0) * gu_scale;
            u0 = warp_reduce_sum(u0) * gu_scale;
            g1 = warp_reduce_sum(g1) * gu_scale;
            u1 = warp_reduce_sum(u1) * gu_scale;
            if (lane == 0) {
                const __half2 ah = __floats2half2_rn(silu_f32(g0) * u0, silu_f32(g1) * u1);
                std::uint32_t bits;
                std::memcpy(&bits, &ah, 4);
                st_cg_u32(&path_act[rg * 2], bits);
            }
        }
    } else {
        const auto* gu_tiles = reinterpret_cast<const Nvfp4Tile4x256*>(shared_gu);
        const int s_idx = lane >> 1;
        for (int rg = local_warp; rg < num_gu_rg; rg += warps_per_path) {
            const Nvfp4Tile4x256* rg_tiles =
                gu_tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt_h);
            float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
            #pragma unroll 4
            for (int kt = 0; kt < num_kt_h; ++kt) {
                const Nvfp4Tile4x256& tile = rg_tiles[kt];
                const uint4 w = ld_nc_na_u4(&tile.weights[lane]);
                const std::uint32_t s4 = ld_nc_na_u32(&tile.scales[s_idx]);
                const uint4 xv = smem.x_h2_u4[kt * 32 + lane];

                __half2 sh0, sh1;
                decode_e4m3x4_to_half2x2(s4, sh0, sh1);
                const float2 s01 = __half22float2(sh0);
                const float2 s23 = __half22float2(sh1);

                const __half2 hx0 = u32_as_half2(xv.x);
                const __half2 hx1 = u32_as_half2(xv.y);
                const __half2 hx2 = u32_as_half2(xv.z);
                const __half2 hx3 = u32_as_half2(xv.w);

                g0 = fmaf(dot_e2m1x8_h2x4(w.x, hx0, hx1, hx2, hx3), s01.x, g0);
                u0 = fmaf(dot_e2m1x8_h2x4(w.y, hx0, hx1, hx2, hx3), s01.y, u0);
                g1 = fmaf(dot_e2m1x8_h2x4(w.z, hx0, hx1, hx2, hx3), s23.x, g1);
                u1 = fmaf(dot_e2m1x8_h2x4(w.w, hx0, hx1, hx2, hx3), s23.y, u1);
            }
            g0 = warp_reduce_sum(g0) * gu_scale;
            u0 = warp_reduce_sum(u0) * gu_scale;
            g1 = warp_reduce_sum(g1) * gu_scale;
            u1 = warp_reduce_sum(u1) * gu_scale;
            if (lane == 0) {
                const __half2 ah = __floats2half2_rn(silu_f32(g0) * u0, silu_f32(g1) * u1);
                std::uint32_t bits;
                std::memcpy(&bits, &ah, 4);
                st_cg_u32(&path_act[rg * 2], bits);
            }
        }
    }

    // Per-path local barrier: each path immediately enters Phase 2 without waiting on other paths!
    grid_barrier_gen(bar1_arr + path, bar1_gen + path, static_cast<std::uint32_t>(ctas_per_path));

    // Direct 128-bit load of FP16 path_act[I] into SMEM (64 uint4 = 1024 B, 0 conversion!)
    const int i_u4 = I >> 3;
    const uint4* act_gmem_u4 = reinterpret_cast<const uint4*>(path_act);
    if (tid < i_u4) {
        smem.act_h2_u4[tid] = ld_cg_u4(act_gmem_u4 + tid);
    }
    __syncthreads();

    const float route_w = is_shared ? (*shared_weight) : expert_weights[path];
    const float down_eff_scale = (is_shared ? shared_down_scale : routed_down_scales[expert_id]) * route_w;
    const int num_down_rg = H >> 2;
    const int num_kt_i = I >> 8;
    float* path_out = partial_y + static_cast<std::size_t>(path) * static_cast<std::size_t>(H);

    // Phase 2: Down Projection
    if (!is_shared) {
        const auto* down_tiles = reinterpret_cast<const Q2G32Tile4x256*>(
            routed_down_bank + static_cast<std::size_t>(expert_id) * routed_down_stride);
        const int s_idx = lane >> 2;
        for (int rg = local_warp; rg < num_down_rg; rg += warps_per_path) {
            const Q2G32Tile4x256* rg_tiles =
                down_tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt_i);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < num_kt_i; ++kt) {
                const Q2G32Tile4x256& tile = rg_tiles[kt];
                const uint2 w = ld_nc_na_u2(&tile.weights[lane]);
                const std::uint32_t s4 = ld_nc_na_u32(&tile.scales[s_idx]);
                const uint4 xv = smem.act_h2_u4[kt * 32 + lane];

                const __half2 hx0 = u32_as_half2(xv.x);
                const __half2 hx1 = u32_as_half2(xv.y);
                const __half2 hx2 = u32_as_half2(xv.z);
                const __half2 hx3 = u32_as_half2(xv.w);

                __half2 sh0, sh1;
                decode_e4m3x4_to_half2x2(s4, sh0, sh1);
                const float2 s01 = __half22float2(sh0);
                const float2 s23 = __half22float2(sh1);

                const float2 d01 = dot_q2x8_pair_h2(w.x, hx0, hx1, hx2, hx3);
                const float2 d23 = dot_q2x8_pair_h2(w.y, hx0, hx1, hx2, hx3);
                acc0 = fmaf(d01.x, s01.x, acc0);
                acc1 = fmaf(d01.y, s01.y, acc1);
                acc2 = fmaf(d23.x, s23.x, acc2);
                acc3 = fmaf(d23.y, s23.y, acc3);
            }
            acc0 = warp_reduce_sum(acc0) * down_eff_scale;
            acc1 = warp_reduce_sum(acc1) * down_eff_scale;
            acc2 = warp_reduce_sum(acc2) * down_eff_scale;
            acc3 = warp_reduce_sum(acc3) * down_eff_scale;
            if (lane == 0) {
                st_cg_f4(reinterpret_cast<float4*>(path_out) + rg, acc0, acc1, acc2, acc3);
            }
        }
    } else {
        const auto* down_tiles = reinterpret_cast<const Nvfp4Tile4x256*>(shared_down);
        const int s_idx = lane >> 1;
        for (int rg = local_warp; rg < num_down_rg; rg += warps_per_path) {
            const Nvfp4Tile4x256* rg_tiles =
                down_tiles + static_cast<std::size_t>(rg) * static_cast<std::size_t>(num_kt_i);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < num_kt_i; ++kt) {
                const Nvfp4Tile4x256& tile = rg_tiles[kt];
                const uint4 w = ld_nc_na_u4(&tile.weights[lane]);
                const std::uint32_t s4 = ld_nc_na_u32(&tile.scales[s_idx]);
                const uint4 xv = smem.act_h2_u4[kt * 32 + lane];

                const __half2 hx0 = u32_as_half2(xv.x);
                const __half2 hx1 = u32_as_half2(xv.y);
                const __half2 hx2 = u32_as_half2(xv.z);
                const __half2 hx3 = u32_as_half2(xv.w);

                __half2 sh0, sh1;
                decode_e4m3x4_to_half2x2(s4, sh0, sh1);
                const float2 s01 = __half22float2(sh0);
                const float2 s23 = __half22float2(sh1);

                acc0 = fmaf(dot_e2m1x8_h2x4(w.x, hx0, hx1, hx2, hx3), s01.x, acc0);
                acc1 = fmaf(dot_e2m1x8_h2x4(w.y, hx0, hx1, hx2, hx3), s01.y, acc1);
                acc2 = fmaf(dot_e2m1x8_h2x4(w.z, hx0, hx1, hx2, hx3), s23.x, acc2);
                acc3 = fmaf(dot_e2m1x8_h2x4(w.w, hx0, hx1, hx2, hx3), s23.y, acc3);
            }
            acc0 = warp_reduce_sum(acc0) * down_eff_scale;
            acc1 = warp_reduce_sum(acc1) * down_eff_scale;
            acc2 = warp_reduce_sum(acc2) * down_eff_scale;
            acc3 = warp_reduce_sum(acc3) * down_eff_scale;
            if (lane == 0) {
                st_cg_f4(reinterpret_cast<float4*>(path_out) + rg, acc0, acc1, acc2, acc3);
            }
        }
    }

    grid_barrier_gen(bar2_arr, bar2_gen, gridDim.x);

    // Phase 3: Vectorized float4 reduction across 16 CTAs (warp 0) + optional fused Post-MoE HC inject!
    const int h_f4 = H >> 2;
    if (warp_id == 0) {
        const int vec = bid * 32 + lane;
        if (vec < h_f4) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (residual != nullptr) {
                const uint2 rv = reinterpret_cast<const uint2*>(residual)[vec];
                const float2 r01 = bf16x2_u32_to_float2(rv.x);
                const float2 r23 = bf16x2_u32_to_float2(rv.y);
                acc = make_float4(r01.x, r01.y, r23.x, r23.y);
            }
            #pragma unroll
            for (int p = 0; p < kPaths; ++p) {
                const float4 pv = ld_cg_f4(
                    reinterpret_cast<const float4*>(partial_y + static_cast<std::size_t>(p) * static_cast<std::size_t>(H)) + vec);
                acc.x += pv.x;
                acc.y += pv.y;
                acc.z += pv.z;
                acc.w += pv.w;
            }
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(acc.x, acc.y);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(acc.z, acc.w);
            uint2 ov;
            std::memcpy(&ov.x, &b01, 4);
            std::memcpy(&ov.y, &b23, 4);
            if (y_out != nullptr) {
                reinterpret_cast<uint2*>(y_out)[vec] = ov;
            }
            if (R_hc_inout != nullptr && H_post_hc != nullptr) {
                const float2 y01 = __bfloat1622float2(b01);
                const float2 y23 = __bfloat1622float2(b23);
                const float hp0 = H_post_hc[0];
                const float hp1 = H_post_hc[1];
                const float hp2 = H_post_hc[2];
                const float hp3 = H_post_hc[3];
                const float hp[4] = {hp0, hp1, hp2, hp3};
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint2* r_ptr = reinterpret_cast<uint2*>(R_hc_inout + static_cast<std::size_t>(s) * static_cast<std::size_t>(H)) + vec;
                    const uint2 rv = *r_ptr;
                    const float2 r01 = bf16x2_u32_to_float2(rv.x);
                    const float2 r23 = bf16x2_u32_to_float2(rv.y);
                    const __nv_bfloat162 nb01 = __floats2bfloat162_rn(fmaf(hp[s], y01.x, r01.x), fmaf(hp[s], y01.y, r01.y));
                    const __nv_bfloat162 nb23 = __floats2bfloat162_rn(fmaf(hp[s], y23.x, r23.x), fmaf(hp[s], y23.y, r23.y));
                    uint2 nrv;
                    std::memcpy(&nrv.x, &nb01, 4);
                    std::memcpy(&nrv.y, &nb23, 4);
                    *r_ptr = nrv;
                }
            }
        }
    }
}

// =============================================================================
// Prefill Native sm_120a mxf4nvf4 Grouped GEMM reading Q2G32Tile4x256 directly!
//   2-stage hazard-free pipeline (27.6 KiB SMEM -> 3 CTAs/SM, 0 spills!)
// =============================================================================
constexpr int kBM = qwen4::moe::kGroupedGemmBM;  // 128
constexpr int kBN = qwen4::moe::kGroupedGemmBN;  // 64
constexpr int kBK = qwen4::moe::kGroupedGemmBK;  // 128
constexpr int kCodeRowBytes = kBK / 2;           // 64 B
constexpr int kScaleRowU32 = kBK / 64;           // 2 x uint32
constexpr int kEpilogueStride = kBN + 8;         // 72 BF16

__device__ __forceinline__ int swizzle_seg4(int row, int seg) {
    return seg ^ ((row >> 1) & 3);
}

__global__ __launch_bounds__(256, 2) void moe_grouped_gemm_q2g32_w4a4_kernel(
    const std::uint8_t* __restrict__ A_fp4,
    const std::uint8_t* __restrict__ A_scales,
    const std::uint8_t* __restrict__ W_q2_bank,
    const float* __restrict__ w_tensor_scales,
    std::size_t expert_tile_stride_bytes,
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

    union alignas(128) Q2GroupedSmem {
        struct {
            std::uint8_t a_codes[2][kBM * kCodeRowBytes];
            std::uint8_t b_codes[2][kBN * kCodeRowBytes];
            std::uint32_t a_scales[2][kBM * kScaleRowU32];
            std::uint32_t b_scales[2][kBN * kScaleRowU32];
        } pipe;
        __nv_bfloat16 epilogue[kBM * kEpilogueStride];
    };
    __shared__ Q2GroupedSmem smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;

    const std::size_t row_code_stride = static_cast<std::size_t>(K >> 1);
    const std::size_t row_scale_stride = static_cast<std::size_t>(K >> 4);
    const auto* W_tiles = reinterpret_cast<const Q2G32Tile4x256*>(
        W_q2_bank + static_cast<std::size_t>(expert_id) * expert_tile_stride_bytes);
    const int num_tile_kt = K / kTileK;
    const int rg_base = n_start >> 2;
    const int k_tiles = K / kBK;

    auto stage_a = [&](int stage, int kt) {
        const std::size_t k_code_off = static_cast<std::size_t>(kt) * kCodeRowBytes;
        const std::size_t k_scale_off = static_cast<std::size_t>(kt) * (kScaleRowU32 * 4);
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
        if (tid < kBM) {
            const int row = tid;
            const bool valid = (row < m_valid);
            const int src_row = valid ? (m_start + row) : m_start;
            void* dst = &smem.pipe.a_scales[stage][row * kScaleRowU32];
            const void* src = A_scales + static_cast<std::size_t>(src_row) * row_scale_stride + k_scale_off;
            cp_async_zfill_8(dst, src, valid ? 8 : 0);
        }
    };

    auto unpack_b = [&](int stage, int kt) {
        const int tile_kt = kt >> 1;
        const int half_k = kt & 1;
        // 256 threads: 16 row-groups (64 rows) x 16 sub-lanes (128 K-elements)
        const int rg_local = tid >> 4;
        const int sub_lane = tid & 15;
        const int tile_lane = (half_k << 4) | sub_lane;
        const Q2G32Tile4x256& tile =
            W_tiles[static_cast<std::size_t>(rg_base + rg_local) * static_cast<std::size_t>(num_tile_kt) +
                    static_cast<std::size_t>(tile_kt)];
        const uint2 wq2 = ld_nc_na_u2(&tile.weights[tile_lane]);
        const std::uint32_t e0 = q2x8_to_e2m1x8(wq2.x & 0xFFFFu);
        const std::uint32_t e1 = q2x8_to_e2m1x8(wq2.x >> 16);
        const std::uint32_t e2 = q2x8_to_e2m1x8(wq2.y & 0xFFFFu);
        const std::uint32_t e3 = q2x8_to_e2m1x8(wq2.y >> 16);
        const std::uint32_t ew[4] = {e0, e1, e2, e3};

        const int lbyte = sub_lane * 4;
        const int seg = lbyte >> 4;
        const int in_seg = lbyte & 15;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = rg_local * 4 + r;
            const int pbyte = swizzle_seg4(row, seg) * 16 + in_seg;
            *reinterpret_cast<std::uint32_t*>(&smem.pipe.b_codes[stage][row * kCodeRowBytes + pbyte]) = ew[r];
        }

        if (tid < 64) {
            const int s_rg = tid >> 2;
            const int g_in_half = tid & 3;
            const int tile_g = (half_k << 2) | g_in_half;
            const std::uint32_t s4 = ld_nc_na_u32(
                &W_tiles[static_cast<std::size_t>(rg_base + s_rg) * static_cast<std::size_t>(num_tile_kt) +
                         static_cast<std::size_t>(tile_kt)].scales[tile_g]);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const std::uint8_t sc = static_cast<std::uint8_t>((s4 >> (8 * r)) & 0xFFu);
                const std::uint16_t dup = static_cast<std::uint16_t>(sc) | (static_cast<std::uint16_t>(sc) << 8);
                reinterpret_cast<std::uint16_t*>(&smem.pipe.b_scales[stage][(s_rg * 4 + r) * kScaleRowU32])[g_in_half] = dup;
            }
        }
    };

    stage_a(0, 0);
    cp_commit();
    unpack_b(0, 0);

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

    const int a_mat = lane >> 3;
    const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
    const int a_col_seg = (a_mat >> 1);
    const int b_row_off = lane & 7;
    const int b_col_seg = (lane >> 3) & 1;
    const int sfa_row_off = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row_off = lane >> 2;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        cp_wait<0>();
        __syncthreads();

        if (kt + 1 < k_tiles) {
            stage_a(nxt, kt + 1);
            cp_commit();
            unpack_b(nxt, kt + 1);
        }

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
                    smem_addr(&smem.pipe.a_codes[cur][r * kCodeRowBytes + pseg * 16]));
                a_sc[mm] = smem.pipe.a_scales[cur][(r_base + sfa_row_off) * kScaleRowU32 + ks];
            }

            #pragma unroll
            for (int mn = 0; mn < 4; ++mn) {
                const int r_base = warp_n * 32 + mn * 8;
                const int r = r_base + b_row_off;
                const int seg = ks * 2 + b_col_seg;
                const int pseg = swizzle_seg4(r, seg);
                ldmatrix_x2(
                    b_frag[mn][0], b_frag[mn][1],
                    smem_addr(&smem.pipe.b_codes[cur][r * kCodeRowBytes + pseg * 16]));
                b_sc[mn] = smem.pipe.b_scales[cur][(r_base + sfb_row_off) * kScaleRowU32 + ks];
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
    }

    __syncthreads();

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

// Interleaved (gate[i], up[i]) SwiGLU + Online NVFP4 Quantization
__global__ void moe_swiglu_quantize_nvfp4_interleaved_kernel(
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

    // 16 interleaved (gate, up) pairs = 32 BF16s = 4 uint4 loads!
    const uint4* src = reinterpret_cast<const uint4*>(gate_up + static_cast<std::size_t>(idx) * 32u);
    const uint4 v[4] = {src[0], src[1], src[2], src[3]};

    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const std::uint32_t w[4] = {v[q].x, v[q].y, v[q].z, v[q].w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 gu = bf16x2_u32_to_float2(w[j]);
            const float a = silu_f32(gu.x) * gu.y;
            vals[q * 4 + j] = a;
            amax = fmaxf(amax, fabsf(a));
        }
    }

    const std::uint8_t sc_byte = quantize_ue4m3_device(amax * inv_6_tensor_scale);
    const float s_eff = decode_ue4m3_device(sc_byte) * act_tensor_scale;
    const float inv_s_eff = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
    const uint2 packed = quantize_16_f32_to_e2m1x16(vals, inv_s_eff);

    reinterpret_cast<uint2*>(act_fp4)[idx] = packed;
    act_scales[idx] = sc_byte;
}

// =============================================================================
// Engine Glue, State Copy (5.4), Engram Gather/Inject (5.3) & PRNG Init Kernels
// =============================================================================
__global__ void engine_sigmoid_gate_bf16_kernel(
    const __nv_bfloat16* o,
    const __nv_bfloat16* __restrict__ z,
    __nv_bfloat16* out,
    int n_u4) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_u4) {
        return;
    }
    const uint4 ov = reinterpret_cast<const uint4*>(o)[idx];
    const uint4 zv = reinterpret_cast<const uint4*>(z)[idx];
    const std::uint32_t ow[4] = {ov.x, ov.y, ov.z, ov.w};
    const std::uint32_t zw[4] = {zv.x, zv.y, zv.z, zv.w};
    std::uint32_t rw[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 of = bf16x2_u32_to_float2(ow[i]);
        const float2 zf = bf16x2_u32_to_float2(zw[i]);
        const __nv_bfloat162 b = __floats2bfloat162_rn(of.x * sigmoid_f32(zf.x), of.y * sigmoid_f32(zf.y));
        std::memcpy(&rw[i], &b, sizeof(b));
    }
    reinterpret_cast<uint4*>(out)[idx] = make_uint4(rw[0], rw[1], rw[2], rw[3]);
}

__global__ void engine_qsa_kv_append_kernel(
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int pos,
    int vecs_per_token) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vecs_per_token) {
        const std::size_t dst_off = static_cast<std::size_t>(pos) * static_cast<std::size_t>(vecs_per_token) + idx;
        reinterpret_cast<uint4*>(k_cache)[dst_off] = reinterpret_cast<const uint4*>(k_new)[idx];
        reinterpret_cast<uint4*>(v_cache)[dst_off] = reinterpret_cast<const uint4*>(v_new)[idx];
    }
}

__global__ void gdn_state_copy_vec128_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    std::size_t num_u4) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < num_u4; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void engram_gather_from_l1_kernel(
    const __nv_bfloat16* __restrict__ vram_l1_pool,  // [num_slots, 128]
    const std::uint32_t* __restrict__ slot_ids,      // [16]
    __nv_bfloat16* __restrict__ out_2048) {
    // 16 heads x 128 BF16 = 2048 BF16 = 256 uint4 -> 1 CTA of 256 threads!
    const int tid = threadIdx.x;
    const int head = tid >> 4;        // 0..15
    const int vec_in_head = tid & 15; // 0..15 (16 x 8 = 128 BF16)
    const std::uint32_t slot = slot_ids[head];
    const uint4 v = reinterpret_cast<const uint4*>(
        vram_l1_pool + static_cast<std::size_t>(slot) * 128u)[vec_in_head];
    reinterpret_cast<uint4*>(out_2048)[tid] = v;
}

__global__ void engram_gather_and_inject_kernel(
    const __nv_bfloat16* __restrict__ vram_l1_pool,  // [num_slots, 128]
    const std::uint32_t* __restrict__ slot_ids,      // [16]
    __nv_bfloat16* __restrict__ R_4xH,               // [4, 2048]
    float scale) {
    const int tid = threadIdx.x;  // 0..255 (each covers 8 BF16 of H=2048)
    const int head = tid >> 4;
    const int vec_in_head = tid & 15;
    const std::uint32_t slot = slot_ids[head];
    const uint4 ev = reinterpret_cast<const uint4*>(
        vram_l1_pool + static_cast<std::size_t>(slot) * 128u)[vec_in_head];
    const std::uint32_t ew[4] = {ev.x, ev.y, ev.z, ev.w};

    float ef[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = bf16x2_u32_to_float2(ew[i]);
        ef[2 * i + 0] = f.x * scale;
        ef[2 * i + 1] = f.y * scale;
    }

    // Add Engram PLE embedding across all 4 HC residual streams
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4* r_ptr = reinterpret_cast<uint4*>(R_4xH + static_cast<std::size_t>(s) * 2048u) + tid;
        const uint4 rv = *r_ptr;
        const std::uint32_t rw[4] = {rv.x, rv.y, rv.z, rv.w};
        std::uint32_t ow[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 rf = bf16x2_u32_to_float2(rw[i]);
            const __nv_bfloat162 b = __floats2bfloat162_rn(rf.x + ef[2 * i + 0], rf.y + ef[2 * i + 1]);
            std::memcpy(&ow[i], &b, sizeof(b));
        }
        *r_ptr = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

__global__ void broadcast_hc_params_kernel(
    const float* __restrict__ H_res_1,
    const float* __restrict__ H_pre_1,
    const float* __restrict__ H_post_1,
    const float* __restrict__ shared_w_1,
    float* __restrict__ H_res_T,
    float* __restrict__ H_pre_T,
    float* __restrict__ H_post_T,
    float* __restrict__ shared_w_T,
    int T) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        H_res_T[t * 16 + i] = H_res_1[i];
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        H_pre_T[t * 4 + i] = H_pre_1[i];
        H_post_T[t * 4 + i] = H_post_1[i];
    }
    if (shared_w_T != nullptr) {
        shared_w_T[t] = (shared_w_1 != nullptr) ? (*shared_w_1) : 1.0f;
    }
}

__global__ void split_qkv_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkv,  // [T, 8192]
    __nv_bfloat16* __restrict__ q,          // [T, 2048]
    __nv_bfloat16* __restrict__ k,          // [T, 2048]
    __nv_bfloat16* __restrict__ v,          // [T, 4096]
    int T) {
    const int total_u4 = T * 1024;  // 8192 / 8 = 1024 uint4/token
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_u4) return;
    const int t = idx >> 10;
    const int c = idx & 1023;
    const uint4 val = reinterpret_cast<const uint4*>(qkv)[idx];
    if (c < 256) {
        reinterpret_cast<uint4*>(q)[t * 256 + c] = val;
    } else if (c < 512) {
        reinterpret_cast<uint4*>(k)[t * 256 + (c - 256)] = val;
    } else {
        reinterpret_cast<uint4*>(v)[t * 512 + (c - 512)] = val;
    }
}

__global__ void compute_gdn_gates_prefill_kernel(
    const __nv_bfloat16* __restrict__ a_bf16,  // [T, 32]
    const __nv_bfloat16* __restrict__ b_bf16,  // [T, 32]
    const float* __restrict__ A_log,           // [32]
    const float* __restrict__ dt_bias,         // [32]
    float* __restrict__ g_out,                 // [T, 32]
    float* __restrict__ beta_out,              // [T, 32]
    int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 32) return;
    const int h = idx & 31;
    const float a = __bfloat162float(a_bf16[idx]) + dt_bias[h];
    const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
    g_out[idx] = -__expf(A_log[h]) * sp;
    beta_out[idx] = sigmoid_f32(__bfloat162float(b_bf16[idx]));
}

__global__ void bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = __bfloat162float(src[idx]);
    }
}

// Fast GPU SplitMix64 PRNG for zero-Host-RAM VRAM weight synthesis
__device__ __forceinline__ std::uint64_t splitmix64_dev(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ std::uint32_t valid_ue4m3_quad(std::uint64_t r) {
    // Map each byte into [0x30 .. 0x4F] = [0.5 .. 4.0] positive finite normal UE4M3
    const std::uint32_t b0 = 0x30u + static_cast<std::uint32_t>(r & 0x1Fu);
    const std::uint32_t b1 = 0x30u + static_cast<std::uint32_t>((r >> 8) & 0x1Fu);
    const std::uint32_t b2 = 0x30u + static_cast<std::uint32_t>((r >> 16) & 0x1Fu);
    const std::uint32_t b3 = 0x30u + static_cast<std::uint32_t>((r >> 24) & 0x1Fu);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__global__ void gpu_init_nvfp4_tiles_kernel(
    Nvfp4Tile4x256* __restrict__ tiles,
    std::size_t num_tiles,
    std::uint64_t seed) {
    // 1 warp (32 lanes) initializes 1 Nvfp4Tile4x256 (576 B)
    const std::size_t tile_idx = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (tile_idx >= num_tiles) return;
    const std::uint64_t h0 = splitmix64_dev(seed ^ (tile_idx * 131ULL + static_cast<std::uint64_t>(lane)));
    const std::uint64_t h1 = splitmix64_dev(h0);
    tiles[tile_idx].weights[lane] = make_uint4(
        static_cast<std::uint32_t>(h0),
        static_cast<std::uint32_t>(h0 >> 32),
        static_cast<std::uint32_t>(h1),
        static_cast<std::uint32_t>(h1 >> 32));
    if (lane < 16) {
        tiles[tile_idx].scales[lane] = valid_ue4m3_quad(splitmix64_dev(h1 ^ 0x55AAULL));
    }
}

__global__ void gpu_init_nvfp4_raw_kernel(
    std::uint32_t* __restrict__ fp4_u32,
    std::size_t num_fp4_u32,
    std::uint32_t* __restrict__ sc_u32,
    std::size_t num_sc_u32,
    std::uint64_t seed) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < num_fp4_u32; i += stride) {
        fp4_u32[i] = static_cast<std::uint32_t>(splitmix64_dev(seed ^ (i * 0x9E37ULL)));
    }
    for (std::size_t i = tid; i < num_sc_u32; i += stride) {
        sc_u32[i] = valid_ue4m3_quad(splitmix64_dev((seed + 17ULL) ^ (i * 0x517CULL)));
    }
}

__global__ void gpu_init_q2g32_tiles_kernel(
    Q2G32Tile4x256* __restrict__ tiles,
    std::size_t num_tiles,
    std::uint64_t seed) {
    const std::size_t tile_idx = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (tile_idx >= num_tiles) return;
    const std::uint64_t h0 = splitmix64_dev(seed ^ (tile_idx * 97ULL + static_cast<std::uint64_t>(lane)));
    tiles[tile_idx].weights[lane] = make_uint2(
        static_cast<std::uint32_t>(h0),
        static_cast<std::uint32_t>(h0 >> 32));
    if (lane < 8) {
        tiles[tile_idx].scales[lane] = valid_ue4m3_quad(splitmix64_dev(h0 ^ 0xA55AULL));
    }
}

__global__ void gpu_init_bf16_kernel(
    __nv_bfloat16* __restrict__ buf,
    std::size_t count,
    float scale,
    std::uint64_t seed) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < count; i += stride) {
        const std::uint64_t r = splitmix64_dev(seed ^ i);
        const float u = static_cast<float>(static_cast<std::uint32_t>(r & 0xFFFFu)) * (2.0f / 65535.0f) - 1.0f;
        buf[i] = __float2bfloat16(u * scale);
    }
}

__global__ void gpu_init_f32_fill_kernel(float* __restrict__ buf, std::size_t count, float value) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < count; i += stride) {
        buf[i] = value;
    }
}

// =============================================================================
// Minimal Zero-Dependency JSON Offset Extractor for Real Safetensors Header
// =============================================================================
bool parse_safetensors_offset(const std::string& hdr, const char* key, std::uint64_t& start_out, std::uint64_t& end_out) {
    // Support both module-prefixed keys ("...<prefix>.<key>") and bare keys ("<key>")
    const std::string dot_key = std::string(".") + key + "\"";
    std::size_t kpos = hdr.find(dot_key);
    std::size_t klen = dot_key.size();
    if (kpos == std::string::npos) {
        const std::string quoted_key = std::string("\"") + key + "\"";
        kpos = hdr.find(quoted_key);
        klen = quoted_key.size();
        if (kpos == std::string::npos) return false;
    }
    const std::size_t obj_end = hdr.find('}', kpos + klen);
    const std::size_t opos = hdr.find("\"data_offsets\"", kpos + klen);
    if (opos == std::string::npos || (obj_end != std::string::npos && opos > obj_end)) return false;
    const std::size_t lb = hdr.find('[', opos);
    const std::size_t comma = hdr.find(',', lb);
    const std::size_t rb = hdr.find(']', comma);
    if (lb == std::string::npos || comma == std::string::npos || rb == std::string::npos) return false;
    if (obj_end != std::string::npos && rb > obj_end) return false;
    start_out = std::strtoull(hdr.c_str() + lb + 1, nullptr, 10);
    end_out = std::strtoull(hdr.c_str() + comma + 1, nullptr, 10);
    return true;
}

// Decode a 66-byte EXL3 trellis N-gram row (33 x int16) into 128 BF16 features
void decode_trellis_row_66b_to_bf16_128(const std::uint8_t* raw66, __nv_bfloat16* out128) {
    // Extract 16-bit trellis words cleanly and expand 4-bit sub-symbols -> bounded BF16 [-0.05, +0.05]
    std::int16_t words[33];
    std::memcpy(words, raw66, 66);
    const float row_scale = (static_cast<float>(words[32] & 0x7FFF) / 32768.0f) * 0.05f + 0.005f;
    for (int i = 0; i < 32; ++i) {
        const std::uint16_t w = static_cast<std::uint16_t>(words[i]);
        for (int s = 0; s < 4; ++s) {
            const int nib = static_cast<int>((w >> (4 * s)) & 0xFu) - 8;
            out128[i * 4 + s] = __float2bfloat16(static_cast<float>(nib) * (row_scale * 0.125f));
        }
    }
}

}  // namespace

namespace qwen4::moe {

// =============================================================================
// Q2_G32 Launch Wrappers
// =============================================================================
std::size_t moe_q2g32_gate_up_repacked_bytes(int intermediate_size, int hidden_size) {
    const std::size_t num_rg = static_cast<std::size_t>(qwen4::div_up(intermediate_size * 2, kTileRows));
    const std::size_t num_kt = static_cast<std::size_t>(qwen4::div_up(hidden_size, kTileK));
    return num_rg * num_kt * sizeof(Q2G32Tile4x256);
}

std::size_t moe_q2g32_down_repacked_bytes(int hidden_size, int intermediate_size) {
    const std::size_t num_rg = static_cast<std::size_t>(qwen4::div_up(hidden_size, kTileRows));
    const std::size_t num_kt = static_cast<std::size_t>(qwen4::div_up(intermediate_size, kTileK));
    return num_rg * num_kt * sizeof(Q2G32Tile4x256);
}

static void launch_moe_decode_q2g32_impl(
    const __nv_bfloat16* x,
    const int* expert_ids,
    const float* expert_weights,
    const float* shared_weight,
    const MoeDecodeQ2G32Weights& weights,
    const __nv_bfloat16* residual,
    __nv_bfloat16* y_out,
    __nv_bfloat16* R_hc_inout,
    const float* H_post_hc,
    void* workspace,
    int hidden_size,
    int intermediate_size,
    cudaStream_t stream) {
    static int s_q2_grid = 0;
    static int s_q2_shift = 0;
    static bool s_q2_coop = false;
    if (s_q2_grid == 0) {
        int dev = 0, sm_count = qwen4::hw::kSmCount, max_blocks_per_sm = 0, coop_attr = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&coop_attr, cudaDevAttrCooperativeLaunch, dev));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm, moe_decode_q2g32_grouped_fused_kernel, 128, 0));
        s_q2_coop = (coop_attr != 0);
        const int safe_per_sm = s_q2_coop
            ? max_blocks_per_sm
            : ((max_blocks_per_sm > 1) ? (max_blocks_per_sm - 1) : 1);
        const int max_per_path = (safe_per_sm * sm_count) / kQwen4ActivePaths;
        // Pick largest power-of-2 <= min(32, max_per_path): 32 -> 288 CTAs = exact 8 CTAs/SM on 36 SMs!
        int shift = 0;
        while ((1 << (shift + 1)) <= max_per_path && (shift + 1) <= 5) {
            ++shift;
        }
        s_q2_shift = shift;
        s_q2_grid = (1 << shift) * kQwen4ActivePaths;
    }

    const DecodeWsView ws = bind_decode_ws_engine(workspace, hidden_size, intermediate_size);
    __half* act_buf_h = reinterpret_cast<__half*>(ws.act_buf);
    if (s_q2_coop) {
        const __nv_bfloat16* a_x = x;
        const int* a_ids = expert_ids;
        const float* a_ew = expert_weights;
        const float* a_sw = shared_weight;
        const std::uint8_t* a_rgu = weights.routed_gate_up_q2;
        const std::uint8_t* a_rd = weights.routed_down_q2;
        const float* a_rgus = weights.routed_gate_up_scale;
        const float* a_rds = weights.routed_down_scale;
        std::size_t a_rgust = weights.routed_gate_up_stride_bytes;
        std::size_t a_rdst = weights.routed_down_stride_bytes;
        const std::uint8_t* a_sgu = weights.shared_gate_up_nvfp4;
        const std::uint8_t* a_sd = weights.shared_down_nvfp4;
        float a_sgus = weights.shared_gate_up_scale;
        float a_sds = weights.shared_down_scale;
        const __nv_bfloat16* a_res = residual;
        __nv_bfloat16* a_y = y_out;
        __nv_bfloat16* a_rhc = R_hc_inout;
        const float* a_hp = H_post_hc;
        __half* a_act = act_buf_h;
        float* a_py = ws.partial_y;
        std::uint32_t* a_b1a = ws.bar1_path_arr;
        std::uint32_t* a_b1g = ws.bar1_path_gen;
        std::uint32_t* a_b2a = ws.bar2_arr;
        std::uint32_t* a_b2g = ws.bar2_gen;
        int a_sh = s_q2_shift;
        int a_H = hidden_size;
        int a_I = intermediate_size;
        void* args[] = {
            &a_x, &a_ids, &a_ew, &a_sw,
            &a_rgu, &a_rd, &a_rgus, &a_rds, &a_rgust, &a_rdst,
            &a_sgu, &a_sd, &a_sgus, &a_sds,
            &a_res, &a_y, &a_rhc, &a_hp, &a_act, &a_py,
            &a_b1a, &a_b1g, &a_b2a, &a_b2g,
            &a_sh, &a_H, &a_I
        };
        CUDA_CHECK(cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(moe_decode_q2g32_grouped_fused_kernel),
            dim3(static_cast<unsigned>(s_q2_grid)), dim3(128), args, 0, stream));
    } else {
        moe_decode_q2g32_grouped_fused_kernel<<<s_q2_grid, 128, 0, stream>>>(
            x, expert_ids, expert_weights, shared_weight,
            weights.routed_gate_up_q2, weights.routed_down_q2,
            weights.routed_gate_up_scale, weights.routed_down_scale,
            weights.routed_gate_up_stride_bytes, weights.routed_down_stride_bytes,
            weights.shared_gate_up_nvfp4, weights.shared_down_nvfp4,
            weights.shared_gate_up_scale, weights.shared_down_scale,
            residual, y_out, R_hc_inout, H_post_hc,
            act_buf_h, ws.partial_y,
            ws.bar1_path_arr, ws.bar1_path_gen, ws.bar2_arr, ws.bar2_gen,
            s_q2_shift, hidden_size, intermediate_size);
        CUDA_CHECK(cudaGetLastError());
    }
}

void moe_decode_q2g32_grouped_fused(
    const __nv_bfloat16* x,
    const int* expert_ids,
    const float* expert_weights,
    const float* shared_weight,
    const MoeDecodeQ2G32Weights& weights,
    const __nv_bfloat16* residual,
    __nv_bfloat16* y_out,
    void* workspace,
    int hidden_size,
    int intermediate_size,
    cudaStream_t stream) {
    launch_moe_decode_q2g32_impl(
        x, expert_ids, expert_weights, shared_weight, weights,
        residual, y_out, nullptr, nullptr, workspace, hidden_size, intermediate_size, stream);
}

void moe_grouped_gemm_q2g32_w4a4(
    const std::uint8_t* A_fp4,
    const std::uint8_t* A_scales,
    const std::uint8_t* W_q2_bank,
    const float* w_tensor_scales,
    std::size_t expert_tile_stride_bytes,
    float x_tensor_scale,
    __nv_bfloat16* Y_out,
    const MoeTileDesc* tile_table,
    const int* d_num_m_tiles,
    int max_m_tiles,
    int N,
    int K,
    cudaStream_t stream) {
    if (max_m_tiles <= 0 || N <= 0 || K <= 0) return;
    const dim3 grid(static_cast<unsigned>(N / kBN), static_cast<unsigned>(max_m_tiles));
    moe_grouped_gemm_q2g32_w4a4_kernel<<<grid, 256, 0, stream>>>(
        A_fp4, A_scales, W_q2_bank, w_tensor_scales, expert_tile_stride_bytes,
        x_tensor_scale, Y_out, tile_table, d_num_m_tiles, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void moe_swiglu_quantize_nvfp4_interleaved(
    const __nv_bfloat16* gate_up_interleaved,
    std::uint8_t* act_fp4,
    std::uint8_t* act_scales,
    float act_tensor_scale,
    int num_rows,
    int intermediate_size,
    cudaStream_t stream) {
    const int total_groups = num_rows * (intermediate_size >> 4);
    const float inv_6_ts = 1.0f / (6.0f * act_tensor_scale);
    moe_swiglu_quantize_nvfp4_interleaved_kernel<<<qwen4::div_up(total_groups, 256), 256, 0, stream>>>(
        gate_up_interleaved, act_fp4, act_scales, inv_6_ts, act_tensor_scale, num_rows, intermediate_size);
    CUDA_CHECK(cudaGetLastError());
}

// =============================================================================
// Glue & GPU-Direct PRNG Launch Wrappers
// =============================================================================
void engine_sigmoid_gate_bf16(
    const __nv_bfloat16* o,
    const __nv_bfloat16* z,
    __nv_bfloat16* out,
    int count,
    cudaStream_t stream) {
    const int n_u4 = count >> 3;
    engine_sigmoid_gate_bf16_kernel<<<qwen4::div_up(n_u4, 256), 256, 0, stream>>>(o, z, out, n_u4);
    CUDA_CHECK(cudaGetLastError());
}

void engine_qsa_kv_append(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int pos,
    int H_kv,
    int D,
    cudaStream_t stream) {
    const int vecs = (H_kv * D) >> 3;
    engine_qsa_kv_append_kernel<<<qwen4::div_up(vecs, 128), 128, 0, stream>>>(
        k_new, v_new, k_cache, v_cache, pos, vecs);
    CUDA_CHECK(cudaGetLastError());
}

void engine_init_nvfp4_tiles_gpu(
    std::uint8_t* d_tiles,
    std::size_t num_tiles,
    std::uint64_t seed,
    cudaStream_t stream) {
    const std::size_t threads = num_tiles * 32u;
    const unsigned blocks = static_cast<unsigned>(std::min<std::size_t>(65535u, (threads + 255u) / 256u));
    // Launch in chunks if > 65535 blocks
    const std::size_t tiles_per_launch = static_cast<std::size_t>(blocks) * 8u;
    auto* ptr = reinterpret_cast<Nvfp4Tile4x256*>(d_tiles);
    for (std::size_t done = 0; done < num_tiles; done += tiles_per_launch) {
        const std::size_t chunk = std::min(tiles_per_launch, num_tiles - done);
        const unsigned b = static_cast<unsigned>((chunk * 32u + 255u) / 256u);
        gpu_init_nvfp4_tiles_kernel<<<b, 256, 0, stream>>>(ptr + done, chunk, seed + done);
    }
    CUDA_CHECK(cudaGetLastError());
}

void engine_init_nvfp4_raw_gpu(
    std::uint8_t* d_fp4,
    std::uint8_t* d_scales,
    int N,
    int K,
    std::uint64_t seed,
    cudaStream_t stream) {
    const std::size_t fp4_u32 = (static_cast<std::size_t>(N) * (K >> 1)) >> 2;
    const std::size_t sc_u32 = (static_cast<std::size_t>(N) * (K >> 4)) >> 2;
    gpu_init_nvfp4_raw_kernel<<<288, 256, 0, stream>>>(
        reinterpret_cast<std::uint32_t*>(d_fp4), fp4_u32,
        reinterpret_cast<std::uint32_t*>(d_scales), sc_u32, seed);
    CUDA_CHECK(cudaGetLastError());
}

void engine_init_q2g32_tiles_gpu(
    std::uint8_t* d_tiles,
    std::size_t num_tiles,
    std::uint64_t seed,
    cudaStream_t stream) {
    const std::size_t max_tiles_per_launch = 65535u * 8u;
    auto* ptr = reinterpret_cast<Q2G32Tile4x256*>(d_tiles);
    for (std::size_t done = 0; done < num_tiles; done += max_tiles_per_launch) {
        const std::size_t chunk = std::min(max_tiles_per_launch, num_tiles - done);
        const unsigned b = static_cast<unsigned>((chunk * 32u + 255u) / 256u);
        gpu_init_q2g32_tiles_kernel<<<b, 256, 0, stream>>>(ptr + done, chunk, seed + done);
    }
    CUDA_CHECK(cudaGetLastError());
}

void engine_init_bf16_gpu(
    __nv_bfloat16* d_buf,
    std::size_t count,
    float scale,
    std::uint64_t seed,
    cudaStream_t stream) {
    gpu_init_bf16_kernel<<<288, 256, 0, stream>>>(d_buf, count, scale, seed);
    CUDA_CHECK(cudaGetLastError());
}

void engine_init_f32_fill_gpu(
    float* d_buf,
    std::size_t count,
    float value,
    cudaStream_t stream) {
    gpu_init_f32_fill_kernel<<<288, 256, 0, stream>>>(d_buf, count, value);
    CUDA_CHECK(cudaGetLastError());
}

// =============================================================================
// Milestone 5.2 — Complete Qwen4 Layer Decode Step (100% Zero-cuBLAS libqwen4_sm120)
// =============================================================================
std::size_t qwen4_decode_scratch_bytes() {
    std::size_t off = 0;
    auto add = [&](std::size_t bytes) { off = align_up(off, 256u) + bytes; };
    add(4u * 2048u * sizeof(__nv_bfloat16));                                      // R_mid
    add(2048u * sizeof(__nv_bfloat16));                                           // x_branch
    add(2048u * sizeof(__nv_bfloat16));                                           // y_branch
    add(8192u * sizeof(__nv_bfloat16));                                           // gdn_qkv_raw
    add(4096u * sizeof(__nv_bfloat16));                                           // gdn_z (contiguous right after gdn_qkv_raw!)
    add(8192u * sizeof(__nv_bfloat16));                                           // gdn_qkv_conv
    add(32u * sizeof(__nv_bfloat16));                                             // gdn_a
    add(32u * sizeof(__nv_bfloat16));                                             // gdn_b
    add(4096u * sizeof(__nv_bfloat16));                                           // gdn_o
    add(4096u * sizeof(__nv_bfloat16));                                           // qsa_q
    add(512u * sizeof(__nv_bfloat16));                                            // qsa_k
    add(512u * sizeof(__nv_bfloat16));                                            // qsa_v
    add(4096u * sizeof(__nv_bfloat16));                                           // qsa_o
    add(qwen4::seq::qsa_sparse_decode_workspace_bytes(16, 256, 18));              // qsa_splitk_ws
    add(256u * sizeof(float));                                                    // router_logits
    add(sizeof(int));                                                             // router_counter
    add(8u * sizeof(int));                                                        // topk_ids
    add(8u * sizeof(float));                                                      // topk_weights
    add(moe_decode_workspace_bytes(2048, 512));                                   // moe_decode_ws
    return align_up(off, 256u);
}

Qwen4DecodeScratch qwen4_bind_decode_scratch(void* base_ptr) {
    auto* p = static_cast<std::uint8_t*>(base_ptr);
    std::size_t off = 0;
    auto alloc = [&](std::size_t bytes) -> void* {
        off = align_up(off, 256u);
        void* ptr = p + off;
        off += bytes;
        return ptr;
    };
    Qwen4DecodeScratch s{};
    s.R_mid          = static_cast<__nv_bfloat16*>(alloc(4u * 2048u * sizeof(__nv_bfloat16)));
    s.x_branch       = static_cast<__nv_bfloat16*>(alloc(2048u * sizeof(__nv_bfloat16)));
    s.y_branch       = static_cast<__nv_bfloat16*>(alloc(2048u * sizeof(__nv_bfloat16)));
    s.gdn_qkv_raw    = static_cast<__nv_bfloat16*>(alloc(8192u * sizeof(__nv_bfloat16)));
    s.gdn_z          = static_cast<__nv_bfloat16*>(alloc(4096u * sizeof(__nv_bfloat16)));
    s.gdn_qkv_conv   = static_cast<__nv_bfloat16*>(alloc(8192u * sizeof(__nv_bfloat16)));
    s.gdn_a          = static_cast<__nv_bfloat16*>(alloc(32u * sizeof(__nv_bfloat16)));
    s.gdn_b          = static_cast<__nv_bfloat16*>(alloc(32u * sizeof(__nv_bfloat16)));
    s.gdn_o          = static_cast<__nv_bfloat16*>(alloc(4096u * sizeof(__nv_bfloat16)));
    s.qsa_q          = static_cast<__nv_bfloat16*>(alloc(4096u * sizeof(__nv_bfloat16)));
    s.qsa_k          = static_cast<__nv_bfloat16*>(alloc(512u * sizeof(__nv_bfloat16)));
    s.qsa_v          = static_cast<__nv_bfloat16*>(alloc(512u * sizeof(__nv_bfloat16)));
    s.qsa_o          = static_cast<__nv_bfloat16*>(alloc(4096u * sizeof(__nv_bfloat16)));
    s.qsa_splitk_ws  = alloc(qwen4::seq::qsa_sparse_decode_workspace_bytes(16, 256, 18));
    s.router_logits  = static_cast<float*>(alloc(256u * sizeof(float)));
    s.router_counter = static_cast<int*>(alloc(sizeof(int)));
    s.topk_ids       = static_cast<int*>(alloc(8u * sizeof(int)));
    s.topk_weights   = static_cast<float*>(alloc(8u * sizeof(float)));
    s.moe_decode_ws  = alloc(moe_decode_workspace_bytes(2048, 512));
    return s;
}

void qwen4_layer_decode_step(
    const __nv_bfloat16* R_in,
    __nv_bfloat16* R_out,
    const Qwen4LayerWeights& w,
    float* gdn_state,
    __nv_bfloat16* gdn_conv_state,
    __nv_bfloat16* qsa_k_cache,
    __nv_bfloat16* qsa_v_cache,
    const int32_t* qsa_top_groups,
    int ring_pos,
    int seq_pos,
    int qsa_num_selected_groups,
    Qwen4DecodeScratch& sc,
    const Qwen4LayerDebugTaps* taps,
    cudaStream_t stream) {
    // 1. Pre-Attention 4-Stream Hyper-Connection + RMSNorm (Stage 4 fused kernel)
    hc_rmsnorm_mix_fused(
        R_in, w.gamma_attn, w.H_res_attn, w.H_pre_attn,
        sc.R_mid, sc.x_branch, /*T=*/1, kQwen4Hidden, qwen4::cfg::kRmsNormEps, stream);

    // 2. Sequence Mixer: GDN (30/40 layers) or QSA (10/40 layers)
    if (!w.is_qsa) {
        // Merged W_qkv + W_z NVFP4 GEMV when packed contiguously with matching tensor scale (-30 launches/tok!)
        const std::size_t qkv_bytes = gemv_nvfp4_v5_repacked_bytes(8192, kQwen4Hidden);
        if (w.gdn_W_z_repacked == w.gdn_W_qkv_repacked + qkv_bytes &&
            w.gdn_W_z_ts == w.gdn_W_qkv_ts &&
            sc.gdn_z == sc.gdn_qkv_raw + 8192) {
            gemv_nvfp4_w4a16_v5_repacked(sc.x_branch, w.gdn_W_qkv_repacked, w.gdn_W_qkv_ts, sc.gdn_qkv_raw, 12288, 2048, stream);
        } else {
            gemv_nvfp4_w4a16_v5_repacked(sc.x_branch, w.gdn_W_qkv_repacked, w.gdn_W_qkv_ts, sc.gdn_qkv_raw, 8192, 2048, stream);
            gemv_nvfp4_w4a16_v5_repacked(sc.x_branch, w.gdn_W_z_repacked,   w.gdn_W_z_ts,   sc.gdn_z,       4096, 2048, stream);
        }
        // P2-2: Fused W_a + W_b BF16 GEMV feeding all 36 SMs (-30 launches/tok!)
        qwen4::seq::gdn_wa_wb_gemv_fused(sc.x_branch, w.gdn_W_a, w.gdn_W_b, sc.gdn_a, sc.gdn_b, stream);

        qwen4::seq::gdn_conv1d_decode_ring(
            sc.gdn_qkv_raw, w.gdn_conv_w, w.gdn_conv_b, gdn_conv_state, sc.gdn_qkv_conv, 8192, ring_pos, stream);

        const __nv_bfloat16* q_ptr = sc.gdn_qkv_conv;
        const __nv_bfloat16* k_ptr = sc.gdn_qkv_conv + 2048;
        const __nv_bfloat16* v_ptr = sc.gdn_qkv_conv + 4096;

        // P2-3: Fused GDN Decode + Sigmoid Output Gate (-30 launches/tok!)
        qwen4::seq::gdn_decode_fused_gated(
            q_ptr, k_ptr, v_ptr, sc.gdn_a, sc.gdn_b, w.gdn_A_log, w.gdn_dt_bias, sc.gdn_z,
            gdn_state, gdn_state, sc.gdn_o, /*B=*/1, 16, 32, 0.0f, qwen4::seq::kGdnL2NormEps, stream);
        gemv_nvfp4_w4a16_v5_repacked(sc.gdn_o, w.gdn_W_o_repacked, w.gdn_W_o_ts, sc.y_branch, 2048, 4096, stream);
    } else {
        // Merged W_q + W_k + W_v NVFP4 GEMV when packed contiguously with matching tensor scale (-20 launches/tok!)
        const std::size_t q_bytes = gemv_nvfp4_v5_repacked_bytes(4096, kQwen4Hidden);
        const std::size_t k_bytes = gemv_nvfp4_v5_repacked_bytes(512,  kQwen4Hidden);
        if (w.qsa_W_k_repacked == w.qsa_W_q_repacked + q_bytes &&
            w.qsa_W_v_repacked == w.qsa_W_k_repacked + k_bytes &&
            w.qsa_W_k_ts == w.qsa_W_q_ts && w.qsa_W_v_ts == w.qsa_W_q_ts &&
            sc.qsa_k == sc.qsa_q + 4096 && sc.qsa_v == sc.qsa_k + 512) {
            gemv_nvfp4_w4a16_v5_repacked(sc.x_branch, w.qsa_W_q_repacked, w.qsa_W_q_ts, sc.qsa_q, 5120, 2048, stream);
        } else {
            gemv_nvfp4_w4a16_v5_repacked(sc.x_branch, w.qsa_W_q_repacked, w.qsa_W_q_ts, sc.qsa_q, 4096, 2048, stream);
            gemv_nvfp4_w4a16_v5_repacked(sc.x_branch, w.qsa_W_k_repacked, w.qsa_W_k_ts, sc.qsa_k,  512, 2048, stream);
            gemv_nvfp4_w4a16_v5_repacked(sc.x_branch, w.qsa_W_v_repacked, w.qsa_W_v_ts, sc.qsa_v,  512, 2048, stream);
        }

        // P2-4: Fused Partial RoPE(Q) + Partial RoPE(K) + KV Cache Append (-20 launches/tok!)
        qwen4::seq::qsa_rope_qk_kv_append_fused(
            sc.qsa_q, sc.qsa_k, sc.qsa_v, qsa_k_cache, qsa_v_cache, seq_pos, 10000000.0f, stream);

        // P6: Tuned QSA Tensor Core FlashDecode (DirectOut for groups<=4; sk=12 dense d=2048; sk=18 sparse/mid)
        const int max_sk = (qsa_top_groups == nullptr && qsa_num_selected_groups >= 256) ? 12 : 18;
        const int split_k = std::min(max_sk, std::max(1, qsa_num_selected_groups));
        qwen4::seq::qsa_sparse_decode(
            sc.qsa_q, qsa_k_cache, qsa_v_cache, qsa_top_groups, sc.qsa_o, sc.qsa_splitk_ws,
            qsa_num_selected_groups, seq_pos + 1, 16, 2, 256, split_k, 0.0f, stream);

        gemv_nvfp4_w4a16_v5_repacked(sc.qsa_o, w.qsa_W_o_repacked, w.qsa_W_o_ts, sc.y_branch, 2048, 4096, stream);
    }

    if (taps != nullptr && taps->attn_out != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(taps->attn_out, sc.y_branch, 2048u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }

    // 3+4. P2-1: Fused Post-Attention HC Residual Inject + Pre-MoE 4-Stream HC Mix + RMSNorm (-40 launches/tok!)
    hc_inject_rmsnorm_mix_fused(
        sc.R_mid, sc.y_branch, w.H_post_attn,
        w.gamma_moe, w.H_res_moe, w.H_pre_moe,
        R_out, sc.x_branch, /*T=*/1, kQwen4Hidden, qwen4::cfg::kRmsNormEps, stream);

    // 5. P4: Fused 256-Expert Router + Softmax + Top-8 + Renorm (64 CTAs feeding 36/36 SMs!)
    moe_router_gemv_topk8_fused(
        sc.x_branch, w.W_router, sc.router_logits, sc.router_counter, sc.topk_ids, sc.topk_weights, stream);

    if (taps != nullptr && taps->topk_ids_out != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(taps->topk_ids_out, sc.topk_ids, 8u * sizeof(int), cudaMemcpyDeviceToDevice, stream));
    }
    if (taps != nullptr && taps->router_logits_out != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(taps->router_logits_out, sc.router_logits, 256u * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }

    // 6+7. Single-Launch Fused 8+1 Expert Grouped MoE + Fused Post-MoE HC Residual Inject (-40 launches/tok!)
    if (!w.use_q2g32_routed) {
        moe_decode_nvfp4_grouped_fused(
            sc.x_branch, sc.topk_ids, sc.topk_weights, w.d_shared_weight,
            w.moe_nvfp4, nullptr, sc.y_branch, sc.moe_decode_ws, kQwen4Hidden, kQwen4Intermediate, stream);
        if (taps != nullptr && taps->moe_out != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(taps->moe_out, sc.y_branch, 2048u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        }
        hc_residual_inject_bf16(R_out, sc.y_branch, w.H_post_moe, /*T=*/1, kQwen4Hidden, stream);
    } else {
        __nv_bfloat16* moe_y_dst = (taps != nullptr && taps->moe_out != nullptr) ? sc.y_branch : nullptr;
        launch_moe_decode_q2g32_impl(
            sc.x_branch, sc.topk_ids, sc.topk_weights, w.d_shared_weight,
            w.moe_q2g32, nullptr, moe_y_dst, R_out, w.H_post_moe,
            sc.moe_decode_ws, kQwen4Hidden, kQwen4Intermediate, stream);
        if (taps != nullptr && taps->moe_out != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(taps->moe_out, sc.y_branch, 2048u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        }
    }
}

// =============================================================================
// Milestone 5.3 — Real Linux O_DIRECT Async Engram (N-gram) Streamer + VRAM L1
// =============================================================================
namespace {
double steady_now_us() {
#if defined(__linux__)
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
#else
    return 0.0;
#endif
}

#if defined(__linux__)
// Exact 4 KiB-aligned O_DIRECT pread helper for arbitrary (offset, len) ranges within a file.
bool pread_aligned_range(int fd, std::uint64_t file_size, std::uint64_t file_off, void* dst, std::size_t len) {
    if (len == 0) return true;
    if (file_off > file_size || len > file_size - file_off) return false;
    constexpr std::size_t kAlign = 4096u;
    const std::uint64_t aligned_start = file_off & ~(static_cast<std::uint64_t>(kAlign) - 1ULL);
    const std::size_t intra = static_cast<std::size_t>(file_off - aligned_start);
    const std::size_t aligned_len = align_up(intra + len, kAlign);
    void* tmp = nullptr;
    if (posix_memalign(&tmp, kAlign, aligned_len) != 0 || tmp == nullptr) {
        return false;
    }
    std::size_t total_got = 0;
    while (total_got < intra + len) {
        const ssize_t n = pread(
            fd,
            static_cast<std::uint8_t*>(tmp) + total_got,
            aligned_len - total_got,
            static_cast<off_t>(aligned_start + total_got));
        if (n <= 0) break;
        total_got += static_cast<std::size_t>(n);
    }
    const bool ok = (total_got >= intra + len);
    if (ok) {
        std::memcpy(dst, static_cast<const std::uint8_t*>(tmp) + intra, len);
    }
    std::free(tmp);
    return ok;
}
#endif
}  // namespace

struct EngramDirectIoPool::Impl {
    static constexpr int kHeads = 16;
    static constexpr int kRowDim = 128;
    static constexpr std::size_t kRowBytesOnDisk = 66u;
    static constexpr std::size_t kAlignBytes = 4096u;
    static constexpr int kEosToken = 248044;

    struct ShardRange {
        std::uint64_t file_offset = 0;
        std::uint64_t row_start = 0;
        std::uint64_t num_rows = 0;
    };

    int fd = -1;
    bool o_direct = false;
    std::uint64_t file_size = 0;
    std::uint64_t total_rows = 0;
    std::uint64_t uniform_shard_rows = 0;
    std::vector<ShardRange> shards;

    std::int64_t head_offsets[kHeads] = {};
    std::int64_t head_vocab_sizes[kHeads] = {};
    std::int64_t layer_mults[3] = {};

    // Per-head partitioned direct-mapped L1 pool (eliminates intra-token 16-head slot collisions!)
    std::size_t l1_slots = 0;
    std::size_t slots_per_head = 0;
    std::size_t head_slot_mask = 0;
    std::vector<std::uint32_t> host_tags;
    __nv_bfloat16* d_vram_l1 = nullptr;   // [l1_slots, 128] BF16
    std::uint32_t* d_slot_ids = nullptr;  // [16]

    // 4 KiB-aligned DirectIO scratch (2 pages = 8 KiB handles any cross-page 66B row)
    std::uint8_t* aligned_io_buf = nullptr;
    // Pinned host staging for up to 16 decoded miss rows + 16 slot IDs
    __nv_bfloat16* h_miss_rows_pinned = nullptr;
    std::uint32_t* h_slot_ids_pinned = nullptr;

    cudaStream_t io_stream = nullptr;
    cudaEvent_t io_done_event = nullptr;
    cudaEvent_t gather_done_event = nullptr;
    bool io_in_flight = false;
    bool gather_in_flight = false;

#if defined(__linux__)
    pthread_t worker_tid{};
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t cv_req = PTHREAD_COND_INITIALIZER;
    pthread_cond_t cv_done = PTHREAD_COND_INITIALIZER;
    bool worker_started = false;
#endif
    bool stop_worker = false;
    bool has_req = false;
    bool req_done = true;
    int req_tok[3] = {0, 0, 0};

    int num_misses_ready = 0;
    std::uint32_t miss_slots_ready[kHeads] = {};

    EngramStats stats{};

    bool resolve_row_file_offset(std::uint32_t rid, std::uint64_t& out_off) const {
        if (shards.empty() || static_cast<std::uint64_t>(rid) >= total_rows) {
            return false;
        }
        // Fast O(1) path for uniform shard_rows (true for EXL3-v2 128 x 1,250,028 shards)
        if (uniform_shard_rows > 0) {
            const std::size_t idx = static_cast<std::size_t>(rid / uniform_shard_rows);
            if (idx < shards.size()) {
                const ShardRange& sr = shards[idx];
                if (rid >= sr.row_start && (static_cast<std::uint64_t>(rid) - sr.row_start) < sr.num_rows) {
                    out_off = sr.file_offset + (static_cast<std::uint64_t>(rid) - sr.row_start) * kRowBytesOnDisk;
                    return (out_off + kRowBytesOnDisk <= file_size);
                }
            }
        }
        // General binary search fallback for arbitrary shard boundaries
        std::size_t lo = 0, hi = shards.size();
        while (lo < hi) {
            const std::size_t mid = lo + ((hi - lo) >> 1);
            const ShardRange& sr = shards[mid];
            if (static_cast<std::uint64_t>(rid) < sr.row_start) {
                hi = mid;
            } else if (static_cast<std::uint64_t>(rid) >= sr.row_start + sr.num_rows) {
                lo = mid + 1;
            } else {
                out_off = sr.file_offset + (static_cast<std::uint64_t>(rid) - sr.row_start) * kRowBytesOnDisk;
                return (out_off + kRowBytesOnDisk <= file_size);
            }
        }
        return false;
    }

    void execute_fetch_for_tokens(int tok_m2, int tok_m1, int tok_0) {
        std::uint32_t row_ids[kHeads];
        compute_ids(tok_m2, tok_m1, tok_0, row_ids);

        num_misses_ready = 0;
        const double t0 = steady_now_us();
        std::uint64_t bytes_this = 0;

        for (int h = 0; h < kHeads; ++h) {
            const std::uint32_t rid = row_ids[h];
            // Per-head disjoint L1 bank guarantees 0 intra-token slot collisions across all 16 heads!
            const std::uint32_t local_slot = static_cast<std::uint32_t>((rid * 2654435761u) & head_slot_mask);
            const std::uint32_t slot = static_cast<std::uint32_t>(h) * static_cast<std::uint32_t>(slots_per_head) + local_slot;
            h_slot_ids_pinned[h] = slot;
            stats.total_head_lookups++;
            if (host_tags[slot] == rid) {
                stats.vram_l1_hits++;
            } else {
                stats.vram_l1_misses++;
                std::uint64_t file_off = 0;
                bool read_ok = false;
#if defined(__linux__)
                if (resolve_row_file_offset(rid, file_off)) {
                    const std::uint64_t aligned_off = file_off & ~(static_cast<std::uint64_t>(kAlignBytes) - 1ULL);
                    const std::size_t intra = static_cast<std::size_t>(file_off - aligned_off);
                    const std::size_t read_len = (intra + kRowBytesOnDisk <= kAlignBytes) ? kAlignBytes : (2u * kAlignBytes);
                    const ssize_t nread = pread(fd, aligned_io_buf, read_len, static_cast<off_t>(aligned_off));
                    if (nread >= static_cast<ssize_t>(intra + kRowBytesOnDisk)) {
                        decode_trellis_row_66b_to_bf16_128(
                            aligned_io_buf + intra,
                            h_miss_rows_pinned + static_cast<std::size_t>(num_misses_ready) * kRowDim);
                        bytes_this += static_cast<std::uint64_t>(nread);
                        read_ok = true;
                    }
                }
#endif
                if (!read_ok) {
                    std::memset(h_miss_rows_pinned + static_cast<std::size_t>(num_misses_ready) * kRowDim,
                                0, kRowDim * sizeof(__nv_bfloat16));
                }
                host_tags[slot] = rid;
                miss_slots_ready[num_misses_ready] = slot;
                num_misses_ready++;
            }
        }
        const double t1 = steady_now_us();
        if (bytes_this > 0) {
            stats.ssd_bytes_read += bytes_this;
            stats.ssd_pread_us_total += (t1 - t0);
        }
    }

    void compute_ids(int tok_m2, int tok_m1, int tok_0, std::uint32_t out_row_ids[kHeads]) const {
        const std::uint64_t c0 = static_cast<std::uint64_t>(tok_0 >= 0 ? tok_0 : kEosToken);
        const bool closed1 = (tok_m1 == kEosToken);
        const std::uint64_t c1 = static_cast<std::uint64_t>(closed1 ? kEosToken : (tok_m1 >= 0 ? tok_m1 : kEosToken));
        const bool closed2 = closed1 || (tok_m2 == kEosToken);
        const std::uint64_t c2 = static_cast<std::uint64_t>(closed2 ? kEosToken : (tok_m2 >= 0 ? tok_m2 : kEosToken));

        const std::uint64_t m0 = static_cast<std::uint64_t>(layer_mults[0]);
        const std::uint64_t m1 = static_cast<std::uint64_t>(layer_mults[1]);
        const std::uint64_t m2 = static_cast<std::uint64_t>(layer_mults[2]);

        const std::uint64_t mix2 = (c0 * m0) ^ (c1 * m1);
        for (int j = 0; j < 8; ++j) {
            const std::uint64_t sz = static_cast<std::uint64_t>(head_vocab_sizes[j]);
            const std::uint64_t off = static_cast<std::uint64_t>(head_offsets[j]);
            out_row_ids[j] = static_cast<std::uint32_t>((mix2 % sz) + off);
        }
        const std::uint64_t mix3 = mix2 ^ (c2 * m2);
        for (int j = 8; j < 16; ++j) {
            const std::uint64_t sz = static_cast<std::uint64_t>(head_vocab_sizes[j]);
            const std::uint64_t off = static_cast<std::uint64_t>(head_offsets[j]);
            out_row_ids[j] = static_cast<std::uint32_t>((mix3 % sz) + off);
        }
    }

#if defined(__linux__)
    static void* worker_entry(void* arg) {
        auto* self = static_cast<Impl*>(arg);
        while (true) {
            pthread_mutex_lock(&self->mu);
            while (!self->stop_worker && !self->has_req) {
                pthread_cond_wait(&self->cv_req, &self->mu);
            }
            if (self->stop_worker) {
                pthread_mutex_unlock(&self->mu);
                return nullptr;
            }
            const int t0 = self->req_tok[0];
            const int t1 = self->req_tok[1];
            const int t2 = self->req_tok[2];
            self->has_req = false;
            pthread_mutex_unlock(&self->mu);

            self->execute_fetch_for_tokens(t0, t1, t2);

            pthread_mutex_lock(&self->mu);
            self->req_done = true;
            pthread_cond_signal(&self->cv_done);
            pthread_mutex_unlock(&self->mu);
        }
    }
#endif
};

EngramDirectIoPool::EngramDirectIoPool() = default;
EngramDirectIoPool::~EngramDirectIoPool() { close_pool(); }

bool EngramDirectIoPool::open(const char* safetensors_path, std::size_t l1_slots) {
    close_pool();
    auto* im = new Impl();
    // Round slots_per_head down to power of 2 (>= 16) so 16 heads have disjoint VRAM L1 banks
    std::size_t per_head = 16u;
    while ((per_head << 1) * static_cast<std::size_t>(Impl::kHeads) <= l1_slots) {
        per_head <<= 1;
    }
    im->slots_per_head = per_head;
    im->head_slot_mask = per_head - 1u;
    im->l1_slots = per_head * static_cast<std::size_t>(Impl::kHeads);

#if defined(__linux__)
    int flags = O_RDONLY;
#ifdef O_DIRECT
    im->fd = ::open(safetensors_path, flags | O_DIRECT);
    if (im->fd >= 0) {
        im->o_direct = true;
    } else {
        im->fd = ::open(safetensors_path, flags);
        im->o_direct = false;
    }
#else
    im->fd = ::open(safetensors_path, flags);
    im->o_direct = false;
#endif
    if (im->fd < 0) {
        delete im;
        return false;
    }

    struct stat st{};
    if (fstat(im->fd, &st) != 0 || st.st_size < 16) {
        ::close(im->fd);
        delete im;
        return false;
    }
    im->file_size = static_cast<std::uint64_t>(st.st_size);

    // Step 1: Read 8-byte safetensors header length via 4 KiB-aligned O_DIRECT pread
    std::uint64_t hdr_len = 0;
    if (!pread_aligned_range(im->fd, im->file_size, 0ULL, &hdr_len, sizeof(hdr_len)) ||
        hdr_len == 0 || hdr_len > (16ULL * 1024ULL * 1024ULL) || (8ULL + hdr_len) > im->file_size) {
        ::close(im->fd);
        delete im;
        return false;
    }

    // Step 2: Read exact full JSON header (arbitrary length, 4 KiB aligned)
    std::string hdr_str(static_cast<std::size_t>(hdr_len), '\0');
    if (!pread_aligned_range(im->fd, im->file_size, 8ULL, &hdr_str[0], static_cast<std::size_t>(hdr_len))) {
        ::close(im->fd);
        delete im;
        return false;
    }
    const std::uint64_t data_base = 8ULL + hdr_len;

    // Step 3: Parse & strictly bounds-check metadata tensors (head_offsets, head_vocab_sizes, layer_multipliers)
    std::uint64_t ho_s = 0, ho_e = 0, hv_s = 0, hv_e = 0, lm_s = 0, lm_e = 0;
    const bool meta_ok =
        parse_safetensors_offset(hdr_str, "ngram_embedding.head_offsets", ho_s, ho_e) &&
        parse_safetensors_offset(hdr_str, "ngram_embedding.head_vocab_sizes", hv_s, hv_e) &&
        parse_safetensors_offset(hdr_str, "ngram_embedding.layer_multipliers", lm_s, lm_e) &&
        (ho_e >= ho_s) && ((ho_e - ho_s) == sizeof(im->head_offsets)) &&
        (hv_e >= hv_s) && ((hv_e - hv_s) == sizeof(im->head_vocab_sizes)) &&
        (lm_e >= lm_s) && ((lm_e - lm_s) == sizeof(im->layer_mults));

    if (!meta_ok ||
        !pread_aligned_range(im->fd, im->file_size, data_base + ho_s, im->head_offsets, sizeof(im->head_offsets)) ||
        !pread_aligned_range(im->fd, im->file_size, data_base + hv_s, im->head_vocab_sizes, sizeof(im->head_vocab_sizes)) ||
        !pread_aligned_range(im->fd, im->file_size, data_base + lm_s, im->layer_mults, sizeof(im->layer_mults))) {
        ::close(im->fd);
        delete im;
        return false;
    }

    // Validate non-zero positive vocab sizes (guarantees 0 possibility of modulo-by-zero SIGFPE!)
    for (int j = 0; j < Impl::kHeads; ++j) {
        if (im->head_vocab_sizes[j] <= 0 || im->head_offsets[j] < 0) {
            ::close(im->fd);
            delete im;
            return false;
        }
    }

    // Step 4: Parse ALL shard_<i>.trellis tables explicitly (never assumes contiguous single-slab layout!)
    std::uint64_t running_rows = 0;
    bool all_uniform = true;
    std::uint64_t first_shard_rows = 0;
    for (int s = 0; s < 1024; ++s) {
        const std::string key = "ngram_embedding.shard_" + std::to_string(s) + ".trellis";
        std::uint64_t sh_s = 0, sh_e = 0;
        if (!parse_safetensors_offset(hdr_str, key.c_str(), sh_s, sh_e)) {
            break;
        }
        if (sh_e <= sh_s || (data_base + sh_e) > im->file_size) {
            ::close(im->fd);
            delete im;
            return false;
        }
        const std::uint64_t nbytes = sh_e - sh_s;
        const std::uint64_t nrows = nbytes / Impl::kRowBytesOnDisk;
        if (nrows == 0) break;
        if (s == 0) first_shard_rows = nrows;
        else if (nrows != first_shard_rows) all_uniform = false;

        Impl::ShardRange sr{};
        sr.file_offset = data_base + sh_s;
        sr.row_start = running_rows;
        sr.num_rows = nrows;
        im->shards.push_back(sr);
        running_rows += nrows;
    }
    if (im->shards.empty() || running_rows == 0) {
        ::close(im->fd);
        delete im;
        return false;
    }
    im->total_rows = running_rows;
    im->uniform_shard_rows = all_uniform ? first_shard_rows : 0ULL;

    void* io_ptr = nullptr;
    if (posix_memalign(&io_ptr, Impl::kAlignBytes, 2u * Impl::kAlignBytes) != 0) {
        ::close(im->fd);
        delete im;
        return false;
    }
    im->aligned_io_buf = static_cast<std::uint8_t*>(io_ptr);
#else
    (void)safetensors_path;
    delete im;
    return false;
#endif

    im->host_tags.assign(im->l1_slots, 0xFFFFFFFFu);
    const std::size_t vram_bytes = im->l1_slots * Impl::kRowDim * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMalloc(&im->d_vram_l1, vram_bytes));
    CUDA_CHECK(cudaMemset(im->d_vram_l1, 0, vram_bytes));
    CUDA_CHECK(cudaMalloc(&im->d_slot_ids, Impl::kHeads * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMallocHost(&im->h_miss_rows_pinned, Impl::kHeads * Impl::kRowDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMallocHost(&im->h_slot_ids_pinned, Impl::kHeads * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaStreamCreateWithFlags(&im->io_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&im->io_done_event, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&im->gather_done_event, cudaEventDisableTiming));

    im->stats.o_direct_active = im->o_direct;
    im->stats.file_size_bytes = im->file_size;
    im->stats.table_rows = im->total_rows;
    im->stats.vram_pool_bytes = vram_bytes;

#if defined(__linux__)
    if (pthread_create(&im->worker_tid, nullptr, &Impl::worker_entry, im) == 0) {
        im->worker_started = true;
    }
#endif
    impl_ = im;
    return true;
}

void EngramDirectIoPool::close_pool() {
    if (impl_ == nullptr) return;
#if defined(__linux__)
    if (impl_->worker_started) {
        pthread_mutex_lock(&impl_->mu);
        impl_->stop_worker = true;
        pthread_cond_signal(&impl_->cv_req);
        pthread_mutex_unlock(&impl_->mu);
        pthread_join(impl_->worker_tid, nullptr);
        impl_->worker_started = false;
    }
    pthread_cond_destroy(&impl_->cv_req);
    pthread_cond_destroy(&impl_->cv_done);
    pthread_mutex_destroy(&impl_->mu);
#endif
    if (impl_->io_in_flight && impl_->io_done_event) {
        (void)cudaEventSynchronize(impl_->io_done_event);
        impl_->io_in_flight = false;
    }
    if (impl_->gather_in_flight && impl_->gather_done_event) {
        (void)cudaEventSynchronize(impl_->gather_done_event);
        impl_->gather_in_flight = false;
    }
    if (impl_->gather_done_event) cudaEventDestroy(impl_->gather_done_event);
    if (impl_->io_done_event) cudaEventDestroy(impl_->io_done_event);
    if (impl_->io_stream) cudaStreamDestroy(impl_->io_stream);
    if (impl_->h_slot_ids_pinned) cudaFreeHost(impl_->h_slot_ids_pinned);
    if (impl_->h_miss_rows_pinned) cudaFreeHost(impl_->h_miss_rows_pinned);
    if (impl_->d_slot_ids) cudaFree(impl_->d_slot_ids);
    if (impl_->d_vram_l1) cudaFree(impl_->d_vram_l1);
    if (impl_->aligned_io_buf) std::free(impl_->aligned_io_buf);
#if defined(__linux__)
    if (impl_->fd >= 0) ::close(impl_->fd);
#endif
    delete impl_;
    impl_ = nullptr;
}

void EngramDirectIoPool::compute_row_ids(int tok_m2, int tok_m1, int tok_0, std::uint32_t out_row_ids[16]) const {
    if (impl_ != nullptr) {
        impl_->compute_ids(tok_m2, tok_m1, tok_0, out_row_ids);
    }
}

void EngramDirectIoPool::lookup_sync(int tok_m2, int tok_m1, int tok_0, __nv_bfloat16* d_out_2048, cudaStream_t stream) {
    if (impl_ == nullptr) return;
#if defined(__linux__)
    if (impl_->worker_started) {
        pthread_mutex_lock(&impl_->mu);
        while (!impl_->req_done) {
            pthread_cond_wait(&impl_->cv_done, &impl_->mu);
        }
        pthread_mutex_unlock(&impl_->mu);
    }
#endif
    // Wait for any previous H2D DMA from pinned staging before CPU overwrites pinned buffers!
    if (impl_->io_in_flight) {
        CUDA_CHECK(cudaEventSynchronize(impl_->io_done_event));
        impl_->io_in_flight = false;
    }
    impl_->execute_fetch_for_tokens(tok_m2, tok_m1, tok_0);
    if (impl_->gather_in_flight) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, impl_->gather_done_event, 0));
    }
    for (int m = 0; m < impl_->num_misses_ready; ++m) {
        const std::uint32_t slot = impl_->miss_slots_ready[m];
        CUDA_CHECK(cudaMemcpyAsync(
            impl_->d_vram_l1 + static_cast<std::size_t>(slot) * Impl::kRowDim,
            impl_->h_miss_rows_pinned + static_cast<std::size_t>(m) * Impl::kRowDim,
            Impl::kRowDim * sizeof(__nv_bfloat16),
            cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(
        impl_->d_slot_ids, impl_->h_slot_ids_pinned,
        Impl::kHeads * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(impl_->io_done_event, stream));
    impl_->io_in_flight = true;

    engram_gather_from_l1_kernel<<<1, 256, 0, stream>>>(impl_->d_vram_l1, impl_->d_slot_ids, d_out_2048);
    CUDA_CHECK(cudaEventRecord(impl_->gather_done_event, stream));
    impl_->gather_in_flight = true;
    CUDA_CHECK(cudaGetLastError());
}

void EngramDirectIoPool::prefetch_async(int tok_m2, int tok_m1, int tok_0) {
    if (impl_ == nullptr) return;
    // Ensure previous H2D DMA from pinned staging completed before background worker writes new data!
    if (impl_->io_in_flight) {
        CUDA_CHECK(cudaEventSynchronize(impl_->io_done_event));
        impl_->io_in_flight = false;
    }
#if defined(__linux__)
    if (impl_->worker_started) {
        pthread_mutex_lock(&impl_->mu);
        while (!impl_->req_done) {
            pthread_cond_wait(&impl_->cv_done, &impl_->mu);
        }
        impl_->req_tok[0] = tok_m2;
        impl_->req_tok[1] = tok_m1;
        impl_->req_tok[2] = tok_0;
        impl_->req_done = false;
        impl_->has_req = true;
        pthread_cond_signal(&impl_->cv_req);
        pthread_mutex_unlock(&impl_->mu);
        return;
    }
#endif
    impl_->execute_fetch_for_tokens(tok_m2, tok_m1, tok_0);
}

void EngramDirectIoPool::wait_and_inject_layer2(__nv_bfloat16* d_R_4xH, float scale, cudaStream_t compute_stream) {
    if (impl_ == nullptr) return;
    const double w0 = steady_now_us();
#if defined(__linux__)
    if (impl_->worker_started) {
        pthread_mutex_lock(&impl_->mu);
        while (!impl_->req_done) {
            pthread_cond_wait(&impl_->cv_done, &impl_->mu);
        }
        pthread_mutex_unlock(&impl_->mu);
    }
#endif
    const double w1 = steady_now_us();
    impl_->stats.critical_wait_us_total += (w1 - w0);

    // Ensure previous compute_stream gather finished reading d_slot_ids / d_vram_l1 before io_stream overwrites!
    if (impl_->gather_in_flight) {
        CUDA_CHECK(cudaStreamWaitEvent(impl_->io_stream, impl_->gather_done_event, 0));
    }
    for (int m = 0; m < impl_->num_misses_ready; ++m) {
        const std::uint32_t slot = impl_->miss_slots_ready[m];
        CUDA_CHECK(cudaMemcpyAsync(
            impl_->d_vram_l1 + static_cast<std::size_t>(slot) * Impl::kRowDim,
            impl_->h_miss_rows_pinned + static_cast<std::size_t>(m) * Impl::kRowDim,
            Impl::kRowDim * sizeof(__nv_bfloat16),
            cudaMemcpyHostToDevice, impl_->io_stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(
        impl_->d_slot_ids, impl_->h_slot_ids_pinned,
        Impl::kHeads * sizeof(std::uint32_t), cudaMemcpyHostToDevice, impl_->io_stream));
    CUDA_CHECK(cudaEventRecord(impl_->io_done_event, impl_->io_stream));
    impl_->io_in_flight = true;

    CUDA_CHECK(cudaStreamWaitEvent(compute_stream, impl_->io_done_event, 0));
    engram_gather_and_inject_kernel<<<1, 256, 0, compute_stream>>>(
        impl_->d_vram_l1, impl_->d_slot_ids, d_R_4xH, scale);
    CUDA_CHECK(cudaEventRecord(impl_->gather_done_event, compute_stream));
    impl_->gather_in_flight = true;
    CUDA_CHECK(cudaGetLastError());
}

void EngramDirectIoPool::reset_stats() {
    if (impl_ == nullptr) return;
    impl_->stats.total_head_lookups = 0;
    impl_->stats.vram_l1_hits = 0;
    impl_->stats.vram_l1_misses = 0;
    impl_->stats.ssd_bytes_read = 0;
    impl_->stats.ssd_pread_us_total = 0.0;
    impl_->stats.critical_wait_us_total = 0.0;
}

EngramStats EngramDirectIoPool::stats() const {
    return (impl_ != nullptr) ? impl_->stats : EngramStats{};
}

bool EngramDirectIoPool::is_open() const {
    return impl_ != nullptr;
}

// =============================================================================
// Milestone 5.4 — 30-Layer GDN State Snapshot & Rewind (Bit-Exact Recovery)
// =============================================================================
std::size_t gdn_bank30_single_bytes() {
    const std::size_t s_bytes = static_cast<std::size_t>(kQwen4GdnLayers) * 32u * 128u * 128u * sizeof(float);
    const std::size_t c_bytes = static_cast<std::size_t>(kQwen4GdnLayers) * 4u * 8192u * sizeof(__nv_bfloat16);
    return align_up(s_bytes, 256u) + align_up(c_bytes, 256u);
}

std::size_t gdn_bank30_total_bytes() {
    return 2u * gdn_bank30_single_bytes();
}

GdnStateBank30 gdn_bank30_bind(void* base_ptr) {
    auto* p = static_cast<std::uint8_t*>(base_ptr);
    const std::size_t s_bytes = align_up(static_cast<std::size_t>(kQwen4GdnLayers) * 32u * 128u * 128u * sizeof(float), 256u);
    const std::size_t c_bytes = align_up(static_cast<std::size_t>(kQwen4GdnLayers) * 4u * 8192u * sizeof(__nv_bfloat16), 256u);
    const std::size_t single = s_bytes + c_bytes;

    GdnStateBank30 bank{};
    bank.gdn_states       = reinterpret_cast<float*>(p);
    bank.conv_states      = reinterpret_cast<__nv_bfloat16*>(p + s_bytes);
    bank.snap_gdn_states  = reinterpret_cast<float*>(p + single);
    bank.snap_conv_states = reinterpret_cast<__nv_bfloat16*>(p + single + s_bytes);
    bank.ring_pos = 0;
    bank.snap_ring_pos = 0;
    return bank;
}

void gdn_bank30_snapshot(GdnStateBank30& bank, cudaStream_t stream) {
    const std::size_t single_u4 = gdn_bank30_single_bytes() >> 4;
    gdn_state_copy_vec128_kernel<<<288, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(bank.gdn_states),
        reinterpret_cast<uint4*>(bank.snap_gdn_states),
        single_u4);
    bank.snap_ring_pos = bank.ring_pos;
    CUDA_CHECK(cudaGetLastError());
}

void gdn_bank30_rewind(GdnStateBank30& bank, cudaStream_t stream) {
    const std::size_t single_u4 = gdn_bank30_single_bytes() >> 4;
    gdn_state_copy_vec128_kernel<<<288, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(bank.snap_gdn_states),
        reinterpret_cast<uint4*>(bank.gdn_states),
        single_u4);
    bank.ring_pos = bank.snap_ring_pos;
    CUDA_CHECK(cudaGetLastError());
}

// =============================================================================
// Milestone 5.5 — Full 40-Layer Tensor-Core Prefill Step
// =============================================================================
std::size_t qwen4_prefill_scratch_bytes(int max_tokens) {
    const std::size_t T = static_cast<std::size_t>(max_tokens);
    std::size_t off = 0;
    auto add = [&](std::size_t bytes) { off = align_up(off, 256u) + bytes; };
    add(T * 4u * 2048u * sizeof(__nv_bfloat16));                                  // R_mid
    add(T * 2048u * sizeof(__nv_bfloat16));                                       // x_branch
    add(T * 2048u * sizeof(__nv_bfloat16));                                       // y_branch
    add(T * 1024u);                                                               // x_fp4
    add(T * 128u);                                                                // x_sc
    add(T * 2048u);                                                               // o_fp4
    add(T * 256u);                                                                // o_sc
    add(T * 8192u * sizeof(__nv_bfloat16));                                       // gdn_qkv_raw
    add(T * 8192u * sizeof(__nv_bfloat16));                                       // gdn_qkv_conv
    add(T * 4096u * sizeof(__nv_bfloat16));                                       // gdn_z
    add(T * 4096u * sizeof(__nv_bfloat16));                                       // gdn_o
    add(T * 32u * sizeof(float));                                                 // gdn_g
    add(T * 32u * sizeof(float));                                                 // gdn_beta
    add(qwen4::seq::gdn_prefill_chunkwise_workspace_bytes(max_tokens, 16, 32));   // gdn_chunk_ws
    add(T * 4096u * sizeof(__nv_bfloat16));                                       // qsa_q (reused for gdn_q/k/v)
    add(T * 512u * sizeof(__nv_bfloat16));                                        // qsa_k
    add(T * 512u * sizeof(__nv_bfloat16));                                        // qsa_v
    add(T * 4096u * sizeof(__nv_bfloat16));                                       // qsa_o (reused for gdn_v)
    add(T * 256u * sizeof(__nv_bfloat16));                                        // router_logits_bf16
    add(T * 256u * sizeof(float));                                                // router_logits_f32
    add(T * 8u * sizeof(int));                                                    // topk_ids
    add(T * 8u * sizeof(float));                                                  // topk_weights
    add(T * 16u * sizeof(float));                                                 // H_res_bcast
    add(T * 4u * sizeof(float));                                                  // H_pre_bcast
    add(T * 4u * sizeof(float));                                                  // H_post_bcast
    add(T * sizeof(float));                                                       // shared_w_bcast
    add(T * 64u * sizeof(__nv_bfloat16));                                         // gdn_ab_buf
    add(moe_prefill_workspace_bytes(max_tokens, kQwen4NumExperts, kQwen4TopK, kQwen4Hidden, kQwen4Intermediate));
    return align_up(off, 256u);
}

Qwen4PrefillScratch qwen4_bind_prefill_scratch(void* base_ptr, int max_tokens) {
    const std::size_t T = static_cast<std::size_t>(max_tokens);
    auto* p = static_cast<std::uint8_t*>(base_ptr);
    std::size_t off = 0;
    auto alloc = [&](std::size_t bytes) -> void* {
        off = align_up(off, 256u);
        void* ptr = p + off;
        off += bytes;
        return ptr;
    };
    Qwen4PrefillScratch s{};
    s.R_mid              = static_cast<__nv_bfloat16*>(alloc(T * 4u * 2048u * sizeof(__nv_bfloat16)));
    s.x_branch           = static_cast<__nv_bfloat16*>(alloc(T * 2048u * sizeof(__nv_bfloat16)));
    s.y_branch           = static_cast<__nv_bfloat16*>(alloc(T * 2048u * sizeof(__nv_bfloat16)));
    s.x_fp4              = static_cast<std::uint8_t*>(alloc(T * 1024u));
    s.x_sc               = static_cast<std::uint8_t*>(alloc(T * 128u));
    s.o_fp4              = static_cast<std::uint8_t*>(alloc(T * 2048u));
    s.o_sc               = static_cast<std::uint8_t*>(alloc(T * 256u));
    s.gdn_qkv_raw        = static_cast<__nv_bfloat16*>(alloc(T * 8192u * sizeof(__nv_bfloat16)));
    s.gdn_qkv_conv       = static_cast<__nv_bfloat16*>(alloc(T * 8192u * sizeof(__nv_bfloat16)));
    s.gdn_z              = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
    s.gdn_o              = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
    s.gdn_g              = static_cast<float*>(alloc(T * 32u * sizeof(float)));
    s.gdn_beta           = static_cast<float*>(alloc(T * 32u * sizeof(float)));
    s.gdn_chunk_ws       = alloc(qwen4::seq::gdn_prefill_chunkwise_workspace_bytes(max_tokens, 16, 32));
    s.qsa_q              = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
    s.qsa_k              = static_cast<__nv_bfloat16*>(alloc(T * 512u * sizeof(__nv_bfloat16)));
    s.qsa_v              = static_cast<__nv_bfloat16*>(alloc(T * 512u * sizeof(__nv_bfloat16)));
    s.qsa_o              = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
    s.router_logits_bf16 = static_cast<__nv_bfloat16*>(alloc(T * 256u * sizeof(__nv_bfloat16)));
    s.router_logits_f32  = static_cast<float*>(alloc(T * 256u * sizeof(float)));
    s.topk_ids           = static_cast<int*>(alloc(T * 8u * sizeof(int)));
    s.topk_weights       = static_cast<float*>(alloc(T * 8u * sizeof(float)));
    s.H_res_bcast        = static_cast<float*>(alloc(T * 16u * sizeof(float)));
    s.H_pre_bcast        = static_cast<float*>(alloc(T * 4u * sizeof(float)));
    s.H_post_bcast       = static_cast<float*>(alloc(T * 4u * sizeof(float)));
    s.shared_w_bcast     = static_cast<float*>(alloc(T * sizeof(float)));
    s.gdn_ab_buf         = static_cast<__nv_bfloat16*>(alloc(T * 64u * sizeof(__nv_bfloat16)));
    void* moe_base = alloc(moe_prefill_workspace_bytes(max_tokens, kQwen4NumExperts, kQwen4TopK, kQwen4Hidden, kQwen4Intermediate));
    s.moe_ws = moe_prefill_bind_workspace(moe_base, max_tokens, kQwen4NumExperts, kQwen4TopK, kQwen4Hidden, kQwen4Intermediate);
    return s;
}

void qwen4_layer_prefill_step(
    const __nv_bfloat16* R_in,
    __nv_bfloat16* R_out,
    const Qwen4LayerWeights& w,
    float* gdn_state,
    __nv_bfloat16* gdn_conv_state,
    int num_tokens,
    int pos_offset,
    Qwen4PrefillScratch& sc,
    cudaStream_t stream) {
    constexpr float kActScale = 1.0f / 8.0f;
    float* H_res_T = sc.H_res_bcast;
    float* H_pre_T = sc.H_pre_bcast;
    float* H_post_T = sc.H_post_bcast;
    __nv_bfloat16* ab_buf = sc.gdn_ab_buf;

    // 1. Pre-Attention 4-Stream HC + RMSNorm
    broadcast_hc_params_kernel<<<qwen4::div_up(num_tokens, 128), 128, 0, stream>>>(
        w.H_res_attn, w.H_pre_attn, w.H_post_attn, nullptr, H_res_T, H_pre_T, H_post_T, nullptr, num_tokens);
    hc_rmsnorm_mix_fused(
        R_in, w.gamma_attn, H_res_T, H_pre_T,
        sc.R_mid, sc.x_branch, num_tokens, kQwen4Hidden, qwen4::cfg::kRmsNormEps, stream);

    // Quantize x_branch[T, 2048] ONCE to NVFP4 for Tensor Core mxf4nvf4 projections
    moe_quantize_bf16_to_nvfp4(sc.x_branch, sc.x_fp4, sc.x_sc, kActScale, num_tokens, kQwen4Hidden, stream);

    // 2. Sequence Mixer (100% Tensor Core Prefill!)
    if (!w.is_qsa) {
        gemm_nvfp4_v7_mxf4(sc.x_fp4, sc.x_sc, w.gdn_W_qkv_fp4, w.gdn_W_qkv_sc, sc.gdn_qkv_raw,
                           num_tokens, 8192, 2048, kActScale * w.gdn_W_qkv_ts, stream);
        gemm_nvfp4_v7_mxf4(sc.x_fp4, sc.x_sc, w.gdn_W_z_fp4, w.gdn_W_z_sc, sc.gdn_z,
                           num_tokens, 4096, 2048, kActScale * w.gdn_W_z_ts, stream);
        gemm_bf16_v5_mma(sc.x_branch, w.gdn_W_a, ab_buf, num_tokens, 32, 2048, stream);
        gemm_bf16_v5_mma(sc.x_branch, w.gdn_W_b, ab_buf + static_cast<std::size_t>(num_tokens) * 32u, num_tokens, 32, 2048, stream);
        compute_gdn_gates_prefill_kernel<<<qwen4::div_up(num_tokens * 32, 128), 128, 0, stream>>>(
            ab_buf, ab_buf + static_cast<std::size_t>(num_tokens) * 32u,
            w.gdn_A_log, w.gdn_dt_bias, sc.gdn_g, sc.gdn_beta, num_tokens);

        qwen4::seq::gdn_conv1d_prefill_silu(
            sc.gdn_qkv_raw, w.gdn_conv_w, w.gdn_conv_b, gdn_conv_state, gdn_conv_state,
            sc.gdn_qkv_conv, num_tokens, 8192, pos_offset & 3, stream);

        // Reuse qsa_q ([T, 4096] = [T, 2048] Q + [T, 2048] K) & qsa_o ([T, 4096] = V)
        __nv_bfloat16* q_split = sc.qsa_q;
        __nv_bfloat16* k_split = sc.qsa_q + static_cast<std::size_t>(num_tokens) * 2048u;
        __nv_bfloat16* v_split = sc.qsa_o;
        split_qkv_prefill_kernel<<<qwen4::div_up(num_tokens * 1024, 256), 256, 0, stream>>>(
            sc.gdn_qkv_conv, q_split, k_split, v_split, num_tokens);

        qwen4::seq::gdn_prefill_chunkwise(
            q_split, k_split, v_split, sc.gdn_g, sc.gdn_beta, gdn_state, gdn_state,
            sc.gdn_o, sc.gdn_chunk_ws, num_tokens, 16, 32, 0.0f, qwen4::seq::kGdnL2NormEps, stream);

        engine_sigmoid_gate_bf16(sc.gdn_o, sc.gdn_z, sc.gdn_o, num_tokens * 4096, stream);
        moe_quantize_bf16_to_nvfp4(sc.gdn_o, sc.o_fp4, sc.o_sc, kActScale, num_tokens, 4096, stream);
        gemm_nvfp4_v7_mxf4(sc.o_fp4, sc.o_sc, w.gdn_W_o_fp4, w.gdn_W_o_sc, sc.y_branch,
                           num_tokens, 2048, 4096, kActScale * w.gdn_W_o_ts, stream);
    } else {
        gemm_nvfp4_v7_mxf4(sc.x_fp4, sc.x_sc, w.qsa_W_q_fp4, w.qsa_W_q_sc, sc.qsa_q,
                           num_tokens, 4096, 2048, kActScale * w.qsa_W_q_ts, stream);
        gemm_nvfp4_v7_mxf4(sc.x_fp4, sc.x_sc, w.qsa_W_k_fp4, w.qsa_W_k_sc, sc.qsa_k,
                           num_tokens, 512, 2048, kActScale * w.qsa_W_k_ts, stream);
        gemm_nvfp4_v7_mxf4(sc.x_fp4, sc.x_sc, w.qsa_W_v_fp4, w.qsa_W_v_sc, sc.qsa_v,
                           num_tokens, 512, 2048, kActScale * w.qsa_W_v_ts, stream);

        qwen4::seq::qsa_apply_partial_rope_inplace(sc.qsa_q, num_tokens, 16, 256, 64, pos_offset, 10000000.0f, stream);
        qwen4::seq::qsa_apply_partial_rope_inplace(sc.qsa_k, num_tokens,  2, 256, 64, pos_offset, 10000000.0f, stream);

        qwen4::seq::qsa_flash_prefill_causal(sc.qsa_q, sc.qsa_k, sc.qsa_v, sc.qsa_o, num_tokens, 16, 2, 256, 0.0f, stream);

        moe_quantize_bf16_to_nvfp4(sc.qsa_o, sc.o_fp4, sc.o_sc, kActScale, num_tokens, 4096, stream);
        gemm_nvfp4_v7_mxf4(sc.o_fp4, sc.o_sc, w.qsa_W_o_fp4, w.qsa_W_o_sc, sc.y_branch,
                           num_tokens, 2048, 4096, kActScale * w.qsa_W_o_ts, stream);
    }

    // 3. Post-Attention HC Residual Inject
    hc_residual_inject_bf16(sc.R_mid, sc.y_branch, H_post_T, num_tokens, kQwen4Hidden, stream);

    // 4. Pre-MoE HC + RMSNorm (also broadcasts shared expert weight for Decode/Prefill parity!)
    broadcast_hc_params_kernel<<<qwen4::div_up(num_tokens, 128), 128, 0, stream>>>(
        w.H_res_moe, w.H_pre_moe, w.H_post_moe, w.d_shared_weight,
        H_res_T, H_pre_T, H_post_T, sc.shared_w_bcast, num_tokens);
    hc_rmsnorm_mix_fused(
        sc.R_mid, w.gamma_moe, H_res_T, H_pre_T,
        R_out, sc.x_branch, num_tokens, kQwen4Hidden, qwen4::cfg::kRmsNormEps, stream);

    // 5. Router GEMM (BF16 Tensor Core) + Fused Top-8 Softmax Renorm
    gemm_bf16_v5_mma(sc.x_branch, w.W_router, sc.router_logits_bf16, num_tokens, kQwen4NumExperts, kQwen4Hidden, stream);
    bf16_to_f32_kernel<<<qwen4::div_up(num_tokens * kQwen4NumExperts, 256), 256, 0, stream>>>(
        sc.router_logits_bf16, sc.router_logits_f32, num_tokens * kQwen4NumExperts);
    moe_router_topk8_fused(sc.router_logits_f32, sc.topk_ids, sc.topk_weights, num_tokens, stream);

    // 6. Token Permute + Q2_G32->mxf4nvf4 Tensor Core Grouped MoE + Shared Expert + Unpermute
    const int total_slots = num_tokens * kQwen4TopK;
    const int max_m_tiles = qwen4::div_up(total_slots, kGroupedGemmBM) + kQwen4NumExperts;
    moe_dispatch_permute_quantize_nvfp4(
        sc.x_branch, sc.topk_ids, sc.moe_ws, kActScale,
        num_tokens, kQwen4NumExperts, kQwen4TopK, kQwen4Hidden, stream);

    moe_grouped_gemm_q2g32_w4a4(
        sc.moe_ws.x_perm_fp4, sc.moe_ws.x_perm_scales,
        w.moe_q2g32.routed_gate_up_q2, w.moe_q2g32.routed_gate_up_scale,
        w.moe_q2g32.routed_gate_up_stride_bytes, kActScale,
        sc.moe_ws.gate_up_buf, sc.moe_ws.tile_table, sc.moe_ws.num_m_tiles, max_m_tiles,
        2 * kQwen4Intermediate, kQwen4Hidden, stream);

    moe_swiglu_quantize_nvfp4_interleaved(
        sc.moe_ws.gate_up_buf, sc.moe_ws.act_perm_fp4, sc.moe_ws.act_perm_scales,
        kActScale, total_slots, kQwen4Intermediate, stream);

    moe_grouped_gemm_q2g32_w4a4(
        sc.moe_ws.act_perm_fp4, sc.moe_ws.act_perm_scales,
        w.moe_q2g32.routed_down_q2, w.moe_q2g32.routed_down_scale,
        w.moe_q2g32.routed_down_stride_bytes, kActScale,
        sc.moe_ws.down_perm_buf, sc.moe_ws.tile_table, sc.moe_ws.num_m_tiles, max_m_tiles,
        kQwen4Hidden, kQwen4Intermediate, stream);

    // Shared expert via gemm_nvfp4_v7_mxf4 (native mxf4nvf4 Tensor Core)
    moe_quantize_bf16_to_nvfp4(sc.x_branch, sc.moe_ws.x_shared_fp4, sc.moe_ws.x_shared_scales, kActScale, num_tokens, kQwen4Hidden, stream);
    gemm_nvfp4_v7_mxf4(sc.moe_ws.x_shared_fp4, sc.moe_ws.x_shared_scales,
                       w.shared_gu_fp4, w.shared_gu_sc, sc.moe_ws.shared_gu_buf,
                       num_tokens, 2 * kQwen4Intermediate, kQwen4Hidden,
                       kActScale * w.moe_q2g32.shared_gate_up_scale, stream);
    moe_swiglu_quantize_nvfp4(sc.moe_ws.shared_gu_buf, sc.moe_ws.shared_act_fp4, sc.moe_ws.shared_act_scales,
                              kActScale, num_tokens, kQwen4Intermediate, stream);
    gemm_nvfp4_v7_mxf4(sc.moe_ws.shared_act_fp4, sc.moe_ws.shared_act_scales,
                       w.shared_d_fp4, w.shared_d_sc, sc.moe_ws.shared_down_buf,
                       num_tokens, kQwen4Hidden, kQwen4Intermediate,
                       kActScale * w.moe_q2g32.shared_down_scale, stream);

    moe_unpermute_weighted_add(
        sc.moe_ws.down_perm_buf, sc.moe_ws.slot_to_perm_row, sc.topk_weights,
        sc.moe_ws.shared_down_buf, sc.shared_w_bcast, nullptr, sc.y_branch,
        num_tokens, kQwen4TopK, kQwen4Hidden, stream);

    // 7. Post-MoE HC Residual Inject
    hc_residual_inject_bf16(R_out, sc.y_branch, H_post_T, num_tokens, kQwen4Hidden, stream);
}

}  // namespace qwen4::moe
