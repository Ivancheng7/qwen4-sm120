#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/fusion.cuh"

#include <cooperative_groups.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cg = cooperative_groups;

namespace {

// =============================================================================
// Device Primitives (sm_120a, zero stack / zero spill, zero third-party libs)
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

__device__ __forceinline__ float fma_bf16x2(std::uint32_t w_bits, std::uint32_t x_bits, float acc) {
    const float2 wf = bf16x2_u32_to_float2(w_bits);
    const float2 xf = bf16x2_u32_to_float2(x_bits);
    acc = fmaf(wf.x, xf.x, acc);
    acc = fmaf(wf.y, xf.y, acc);
    return acc;
}

__device__ __forceinline__ float fma_bf16x8(uint4 wv, uint4 xv, float acc) {
    acc = fma_bf16x2(wv.x, xv.x, acc);
    acc = fma_bf16x2(wv.y, xv.y, acc);
    acc = fma_bf16x2(wv.z, xv.z, acc);
    acc = fma_bf16x2(wv.w, xv.w, acc);
    return acc;
}

__device__ __forceinline__ float fma_bf16x8_dual(uint4 wv, uint4 xv, float acc0, float& acc1) {
    const float2 w0 = bf16x2_u32_to_float2(wv.x);
    const float2 x0 = bf16x2_u32_to_float2(xv.x);
    const float2 w1 = bf16x2_u32_to_float2(wv.y);
    const float2 x1 = bf16x2_u32_to_float2(xv.y);
    const float2 w2 = bf16x2_u32_to_float2(wv.z);
    const float2 x2 = bf16x2_u32_to_float2(xv.z);
    const float2 w3 = bf16x2_u32_to_float2(wv.w);
    const float2 x3 = bf16x2_u32_to_float2(xv.w);
    acc0 = fmaf(w0.x, x0.x, acc0);
    acc1 = fmaf(w0.y, x0.y, acc1);
    acc0 = fmaf(w1.x, x1.x, acc0);
    acc1 = fmaf(w1.y, x1.y, acc1);
    acc0 = fmaf(w2.x, x2.x, acc0);
    acc1 = fmaf(w2.y, x2.y, acc1);
    acc0 = fmaf(w3.x, x3.x, acc0);
    acc1 = fmaf(w3.y, x3.y, acc1);
    return acc0;
}

__device__ __forceinline__ uint4 add_scaled_bf16x8(uint4 rv, uint4 yv, float alpha) {
    const float2 r0 = bf16x2_u32_to_float2(rv.x);
    const float2 y0 = bf16x2_u32_to_float2(yv.x);
    const float2 r1 = bf16x2_u32_to_float2(rv.y);
    const float2 y1 = bf16x2_u32_to_float2(yv.y);
    const float2 r2 = bf16x2_u32_to_float2(rv.z);
    const float2 y2 = bf16x2_u32_to_float2(yv.z);
    const float2 r3 = bf16x2_u32_to_float2(rv.w);
    const float2 y3 = bf16x2_u32_to_float2(yv.w);
    return make_uint4(
        float2_to_bf16x2_u32(fmaf(alpha, y0.x, r0.x), fmaf(alpha, y0.y, r0.y)),
        float2_to_bf16x2_u32(fmaf(alpha, y1.x, r1.x), fmaf(alpha, y1.y, r1.y)),
        float2_to_bf16x2_u32(fmaf(alpha, y2.x, r2.x), fmaf(alpha, y2.y, r2.y)),
        float2_to_bf16x2_u32(fmaf(alpha, y3.x, r3.x), fmaf(alpha, y3.y, r3.y)));
}

__device__ __forceinline__ float sum_sq_bf16x8(uint4 v) {
    const float2 f0 = bf16x2_u32_to_float2(v.x);
    const float2 f1 = bf16x2_u32_to_float2(v.y);
    const float2 f2 = bf16x2_u32_to_float2(v.z);
    const float2 f3 = bf16x2_u32_to_float2(v.w);
    float s = f0.x * f0.x;
    s = fmaf(f0.y, f0.y, s);
    s = fmaf(f1.x, f1.x, s);
    s = fmaf(f1.y, f1.y, s);
    s = fmaf(f2.x, f2.x, s);
    s = fmaf(f2.y, f2.y, s);
    s = fmaf(f3.x, f3.x, s);
    s = fmaf(f3.y, f3.y, s);
    return s;
}

__device__ __forceinline__ uint4 scale_bf16x8(uint4 v, uint4 g, float inv_rms) {
    const float2 f0 = bf16x2_u32_to_float2(v.x);
    const float2 g0 = bf16x2_u32_to_float2(g.x);
    const float2 f1 = bf16x2_u32_to_float2(v.y);
    const float2 g1 = bf16x2_u32_to_float2(g.y);
    const float2 f2 = bf16x2_u32_to_float2(v.z);
    const float2 g2 = bf16x2_u32_to_float2(g.z);
    const float2 f3 = bf16x2_u32_to_float2(v.w);
    const float2 g3 = bf16x2_u32_to_float2(g.w);
    return make_uint4(
        float2_to_bf16x2_u32((f0.x * inv_rms) * g0.x, (f0.y * inv_rms) * g0.y),
        float2_to_bf16x2_u32((f1.x * inv_rms) * g1.x, (f1.y * inv_rms) * g1.y),
        float2_to_bf16x2_u32((f2.x * inv_rms) * g2.x, (f2.y * inv_rms) * g2.y),
        float2_to_bf16x2_u32((f3.x * inv_rms) * g3.x, (f3.y * inv_rms) * g3.y));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    constexpr unsigned kMask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(kMask, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    constexpr unsigned kMask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kMask, v, offset));
    }
    return v;
}

__device__ __forceinline__ bool better_pair(float v_a, int id_a, float v_b, int id_b) {
    return (v_a > v_b) || (v_a == v_b && id_a < id_b);
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int& idx) {
    constexpr unsigned kMask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_xor_sync(kMask, val, offset);
        const int other_idx = __shfl_xor_sync(kMask, idx, offset);
        if (better_pair(other_val, other_idx, val, idx)) {
            val = other_val;
            idx = other_idx;
        }
    }
}

// L2-coherent (bypass L1) loads: guarantees cross-CTA & PDL post-wait memory visibility
// and prevents ptxas from hoisting dependent reads as LDG.E.CONSTANT above ACQBULK.
__device__ __forceinline__ float ld_global_f32_cg(const float* ptr) {
#if defined(__CUDA_ARCH__)
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];"
                 : "=f"(val)
                 : "l"(reinterpret_cast<std::uintptr_t>(ptr))
                 : "memory");
    return val;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 ld_global_u128_cg(const uint4* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(reinterpret_cast<std::uintptr_t>(ptr))
                 : "memory");
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ __nv_bfloat16 ld_global_bf16_cg(const __nv_bfloat16* ptr) {
#if defined(__CUDA_ARCH__)
    unsigned short raw;
    asm volatile("ld.global.cg.u16 %0, [%1];"
                 : "=h"(raw)
                 : "l"(reinterpret_cast<std::uintptr_t>(ptr))
                 : "memory");
    __nv_bfloat16 out;
    std::memcpy(&out, &raw, sizeof(out));
    return out;
#else
    return *ptr;
#endif
}

// Read-only cached 128-bit load (keeps hot activation x in L1)
__device__ __forceinline__ uint4 ld_global_nc_u128(const void* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(reinterpret_cast<std::uintptr_t>(ptr)));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

// Streaming weight 128-bit load bypassing L1 allocation + 256B L2 sector prefetch
__device__ __forceinline__ uint4 ld_global_nc_na_256b_u128(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(reinterpret_cast<std::uintptr_t>(ptr)));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

// L2-coherent store & GPU-scope release/acquire primitives (replaces heavy __threadfence())
__device__ __forceinline__ void st_global_cg_f32(float* ptr, float val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cg.f32 [%0], %1;"
                 :: "l"(reinterpret_cast<std::uintptr_t>(ptr)), "f"(val)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void st_global_cg_s32(int* ptr, int val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cg.s32 [%0], %1;"
                 :: "l"(reinterpret_cast<std::uintptr_t>(ptr)), "r"(val)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ int atom_add_release_gpu_s32(int* ptr, int inc) {
#if defined(__CUDA_ARCH__)
    int old;
    asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(reinterpret_cast<std::uintptr_t>(ptr)), "r"(inc)
                 : "memory");
    return old;
#else
    const int old = *ptr;
    *ptr = old + inc;
    return old;
#endif
}

__device__ __forceinline__ int ld_acquire_gpu_s32(const int* ptr) {
#if defined(__CUDA_ARCH__)
    int val;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];"
                 : "=r"(val)
                 : "l"(reinterpret_cast<std::uintptr_t>(ptr))
                 : "memory");
    return val;
#else
    return *ptr;
#endif
}

// Exact IEEE-754 order-preserving float <-> uint32 bijection for tie-exact Bitonic Top-8
__device__ __forceinline__ std::uint32_t float_to_ord_u32(float f) {
    const std::uint32_t u = __float_as_uint(f);
    const std::uint32_t mask = static_cast<std::uint32_t>(-static_cast<std::int32_t>(u >> 31)) | 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float ord_u32_to_float(std::uint32_t k) {
    const std::uint32_t mask = ((k >> 31) - 1u) | 0x80000000u;
    return __uint_as_float(k ^ mask);
}

__device__ __forceinline__ std::uint64_t warp_bitonic_sort32_desc(std::uint64_t v, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc_block = ((lane & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const std::uint64_t other = __shfl_xor_sync(0xffffffffu, v, j);
            const bool is_lo = ((lane & j) == 0);
            v = (asc_block == is_lo) ? max(v, other) : min(v, other);
        }
    }
    return v;
}

// 8-warp (256-thread) parallel FastBitonic Top-8 + 8-lane expf Renorm (28-step serial depth):
//   Stage 1 (8 warps parallel): bitonic sort 32 experts -> 8 sorted top-8 lists (64 elems in SMEM)
//   Stage 2 (2 warps parallel): merge 4 sorted-8 lists each (9 steps) -> 16 elems in SMEM
//   Stage 3 (1 warp, lanes 0..15): 4-step bitonic merge -> exact Top-8 (tie-break low expert ID)
//   Stage 4 (lanes 0..7): exact expf(z_k - max_top8) / sum(expf(z_r - max_top8)) (cancels Z exactly!)
__device__ __forceinline__ void block8w_fast_bitonic_topk8_256(
    const float* logits_256,
    int* out_ids_8,
    float* out_w_8,
    int warp_id,
    int lane,
    std::uint64_t* s_top64) {
    if (warp_id < 8) {
        const int idx = warp_id * 32 + lane;
        const std::uint32_t key = float_to_ord_u32(ld_global_f32_cg(logits_256 + idx));
        std::uint64_t packed = (static_cast<std::uint64_t>(key) << 8) | static_cast<std::uint64_t>(255 - idx);
        packed = warp_bitonic_sort32_desc(packed, lane);
        if (lane < 8) {
            const int dst = (warp_id & 1) ? (warp_id * 8 + (7 - lane)) : (warp_id * 8 + lane);
            s_top64[dst] = packed;
        }
    }
    __syncthreads();

    if (warp_id < 2) {
        std::uint64_t v = s_top64[warp_id * 32 + lane];
        const bool keep_desc_16 = ((lane & 16) == 0);
        #pragma unroll
        for (int j = 8; j > 0; j >>= 1) {
            const std::uint64_t other = __shfl_xor_sync(0xffffffffu, v, j);
            const bool is_lo = ((lane & j) == 0);
            v = (keep_desc_16 == is_lo) ? max(v, other) : min(v, other);
        }
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const std::uint64_t other = __shfl_xor_sync(0xffffffffu, v, j);
            const bool is_lo = ((lane & j) == 0);
            v = is_lo ? max(v, other) : min(v, other);
        }
        if (lane < 8) {
            const int dst = (warp_id == 0) ? lane : (15 - lane);
            s_top64[dst] = v;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        std::uint64_t v = (lane < 16) ? s_top64[lane] : 0ull;
        #pragma unroll
        for (int j = 8; j > 0; j >>= 1) {
            const std::uint64_t other = __shfl_xor_sync(0xffffffffu, v, j);
            const bool is_lo = ((lane & j) == 0);
            v = is_lo ? max(v, other) : min(v, other);
        }
        const float my_z = ord_u32_to_float(static_cast<std::uint32_t>(v >> 8));
        const int my_id = 255 - static_cast<int>(v & 0xffu);
        const float max_z = __shfl_sync(0xffffffffu, my_z, 0);
        const float w = (lane < 8) ? expf(my_z - max_z) : 0.0f;
        float top8_sum = w;
        top8_sum += __shfl_xor_sync(0xffffffffu, top8_sum, 4);
        top8_sum += __shfl_xor_sync(0xffffffffu, top8_sum, 2);
        top8_sum += __shfl_xor_sync(0xffffffffu, top8_sum, 1);
        if (lane < 8) {
            out_ids_8[lane] = my_id;
            out_w_8[lane] = (top8_sum > 0.0f) ? (w / top8_sum) : 0.125f;
        }
    }
}

// Blackwell / Hopper Programmatic Dependent Launch (PDL) PTX intrinsics
__device__ __forceinline__ void pdl_trigger_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Helper for 4.1: mix one BF16x2 pair across 4 streams entirely in registers
__device__ __forceinline__ void hc_mix_bf16x2_pair(
    std::uint32_t r0_w,
    std::uint32_t r1_w,
    std::uint32_t r2_w,
    std::uint32_t r3_w,
    std::uint32_t g0_w,
    std::uint32_t g1_w,
    std::uint32_t g2_w,
    std::uint32_t g3_w,
    float inv0,
    float inv1,
    float inv2,
    float inv3,
    const float* s_hres,
    const float* s_hpre,
    std::uint32_t& ro0_w,
    std::uint32_t& ro1_w,
    std::uint32_t& ro2_w,
    std::uint32_t& ro3_w,
    std::uint32_t& xo_w) {
    const float2 rf0 = bf16x2_u32_to_float2(r0_w);
    const float2 gf0 = bf16x2_u32_to_float2(g0_w);
    const float2 rf1 = bf16x2_u32_to_float2(r1_w);
    const float2 gf1 = bf16x2_u32_to_float2(g1_w);
    const float2 rf2 = bf16x2_u32_to_float2(r2_w);
    const float2 gf2 = bf16x2_u32_to_float2(g2_w);
    const float2 rf3 = bf16x2_u32_to_float2(r3_w);
    const float2 gf3 = bf16x2_u32_to_float2(g3_w);

    const float n0x = (rf0.x * inv0) * gf0.x;
    const float n0y = (rf0.y * inv0) * gf0.y;
    const float n1x = (rf1.x * inv1) * gf1.x;
    const float n1y = (rf1.y * inv1) * gf1.y;
    const float n2x = (rf2.x * inv2) * gf2.x;
    const float n2y = (rf2.y * inv2) * gf2.y;
    const float n3x = (rf3.x * inv3) * gf3.x;
    const float n3y = (rf3.y * inv3) * gf3.y;

    const float hp0 = s_hpre[0];
    const float hp1 = s_hpre[1];
    const float hp2 = s_hpre[2];
    const float hp3 = s_hpre[3];
    const float xx = fmaf(hp3, n3x, fmaf(hp2, n2x, fmaf(hp1, n1x, hp0 * n0x)));
    const float xy = fmaf(hp3, n3y, fmaf(hp2, n2y, fmaf(hp1, n1y, hp0 * n0y)));
    xo_w = float2_to_bf16x2_u32(xx, xy);

    {
        const float h0 = s_hres[0], h1 = s_hres[1], h2 = s_hres[2], h3 = s_hres[3];
        ro0_w = float2_to_bf16x2_u32(
            fmaf(h3, n3x, fmaf(h2, n2x, fmaf(h1, n1x, h0 * n0x))),
            fmaf(h3, n3y, fmaf(h2, n2y, fmaf(h1, n1y, h0 * n0y))));
    }
    {
        const float h0 = s_hres[4], h1 = s_hres[5], h2 = s_hres[6], h3 = s_hres[7];
        ro1_w = float2_to_bf16x2_u32(
            fmaf(h3, n3x, fmaf(h2, n2x, fmaf(h1, n1x, h0 * n0x))),
            fmaf(h3, n3y, fmaf(h2, n2y, fmaf(h1, n1y, h0 * n0y))));
    }
    {
        const float h0 = s_hres[8], h1 = s_hres[9], h2 = s_hres[10], h3 = s_hres[11];
        ro2_w = float2_to_bf16x2_u32(
            fmaf(h3, n3x, fmaf(h2, n2x, fmaf(h1, n1x, h0 * n0x))),
            fmaf(h3, n3y, fmaf(h2, n2y, fmaf(h1, n1y, h0 * n0y))));
    }
    {
        const float h0 = s_hres[12], h1 = s_hres[13], h2 = s_hres[14], h3 = s_hres[15];
        ro3_w = float2_to_bf16x2_u32(
            fmaf(h3, n3x, fmaf(h2, n2x, fmaf(h1, n1x, h0 * n0x))),
            fmaf(h3, n3y, fmaf(h2, n2y, fmaf(h1, n1y, h0 * n0y))));
    }
}

// Helper for 4.3: 1-warp (32 lanes x 8 scalar regs = 256 experts) Softmax + Top-8 + Renorm
// Strictly zero SMEM, zero barriers, zero stack frame, zero spills!
template <bool kCoherentLoad>
__device__ __forceinline__ void warp_softmax_topk8_renorm_256(
    const float* logits_256,
    int* out_ids_8,
    float* out_w_8,
    int lane) {
    auto load_f32 = [&](int idx) -> float {
        if constexpr (kCoherentLoad) {
            return ld_global_f32_cg(logits_256 + idx);
        } else {
            return logits_256[idx];
        }
    };

    float v0 = load_f32(lane + 0);
    float v1 = load_f32(lane + 32);
    float v2 = load_f32(lane + 64);
    float v3 = load_f32(lane + 96);
    float v4 = load_f32(lane + 128);
    float v5 = load_f32(lane + 160);
    float v6 = load_f32(lane + 192);
    float v7 = load_f32(lane + 224);

    // 1. Numerically stable Softmax in registers + warp shuffle
    float local_max = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                            fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    const float max_val = warp_reduce_max(local_max);

    v0 = expf(v0 - max_val);
    v1 = expf(v1 - max_val);
    v2 = expf(v2 - max_val);
    v3 = expf(v3 - max_val);
    v4 = expf(v4 - max_val);
    v5 = expf(v5 - max_val);
    v6 = expf(v6 - max_val);
    v7 = expf(v7 - max_val);

    const float local_sum = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
    const float inv_sum = 1.0f / warp_reduce_sum(local_sum);

    v0 *= inv_sum;
    v1 *= inv_sum;
    v2 *= inv_sum;
    v3 *= inv_sum;
    v4 *= inv_sum;
    v5 *= inv_sum;
    v6 *= inv_sum;
    v7 *= inv_sum;

    // 2. Register-level iterative Warp-Argmax Top-8 (lane k captures rank k)
    int my_top_id = 0;
    float my_top_w = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = v0;
        int bi = lane + 0;
        if (better_pair(v1, lane + 32, bv, bi))  { bv = v1; bi = lane + 32; }
        if (better_pair(v2, lane + 64, bv, bi))  { bv = v2; bi = lane + 64; }
        if (better_pair(v3, lane + 96, bv, bi))  { bv = v3; bi = lane + 96; }
        if (better_pair(v4, lane + 128, bv, bi)) { bv = v4; bi = lane + 128; }
        if (better_pair(v5, lane + 160, bv, bi)) { bv = v5; bi = lane + 160; }
        if (better_pair(v6, lane + 192, bv, bi)) { bv = v6; bi = lane + 192; }
        if (better_pair(v7, lane + 224, bv, bi)) { bv = v7; bi = lane + 224; }

        warp_reduce_argmax(bv, bi);

        if (lane == k) {
            my_top_id = bi;
            my_top_w = bv;
        }

        // Mask out selected expert (probabilities are >= 0.0f, so -1.0f is strictly excluded)
        if (bi == lane + 0)   v0 = -1.0f;
        if (bi == lane + 32)  v1 = -1.0f;
        if (bi == lane + 64)  v2 = -1.0f;
        if (bi == lane + 96)  v3 = -1.0f;
        if (bi == lane + 128) v4 = -1.0f;
        if (bi == lane + 160) v5 = -1.0f;
        if (bi == lane + 192) v6 = -1.0f;
        if (bi == lane + 224) v7 = -1.0f;
    }

    // 3. Top-8 weight renormalization across lanes 0..7
    constexpr unsigned kMask = 0xffffffffu;
    float top8_sum = (lane < 8) ? my_top_w : 0.0f;
    top8_sum += __shfl_xor_sync(kMask, top8_sum, 4);
    top8_sum += __shfl_xor_sync(kMask, top8_sum, 2);
    top8_sum += __shfl_xor_sync(kMask, top8_sum, 1);

    if (lane < 8) {
        out_ids_8[lane] = my_top_id;
        out_w_8[lane] = (top8_sum > 0.0f) ? (my_top_w / top8_sum) : 0.125f;
    }
}

}  // namespace

// =============================================================================
// General Building Block Kernels
// =============================================================================

__global__ void rmsnorm_bf16_2048_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ y,
    float eps) {
    constexpr int kHidden = 2048;
    constexpr int kWarps = 8;

    const int t = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255 -> 1 uint4 (8 BF16) per thread
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint4* x_vec = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * kHidden);
    const uint4* g_vec = reinterpret_cast<const uint4*>(gamma);
    uint4* y_vec = reinterpret_cast<uint4*>(y + static_cast<std::size_t>(t) * kHidden);

    const uint4 xv = x_vec[tid];
    float sq = warp_reduce_sum(sum_sq_bf16x8(xv));

    __shared__ float s_sq[kWarps];
    __shared__ float s_inv;
    if (lane == 0) {
        s_sq[warp_id] = sq;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total += s_sq[w];
        }
        s_inv = rsqrtf(total * (1.0f / static_cast<float>(kHidden)) + eps);
    }
    __syncthreads();

    const uint4 gv = g_vec[tid];
    y_vec[tid] = scale_bf16x8(xv, gv, s_inv);
}

__global__ void rmsnorm_bf16_generic_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ y,
    int H,
    float eps) {
    constexpr int kWarps = 8;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* x_row = x + static_cast<std::size_t>(t) * static_cast<std::size_t>(H);
    __nv_bfloat16* y_row = y + static_cast<std::size_t>(t) * static_cast<std::size_t>(H);

    const int h_vec = H >> 3;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x_row);
    const uint4* g_vec = reinterpret_cast<const uint4*>(gamma);
    uint4* y_vec = reinterpret_cast<uint4*>(y_row);

    float sq = 0.0f;
    for (int i = tid; i < h_vec; i += 256) {
        sq += sum_sq_bf16x8(x_vec[i]);
    }
    sq = warp_reduce_sum(sq);

    __shared__ float s_sq[kWarps];
    __shared__ float s_inv;
    if (lane == 0) {
        s_sq[warp_id] = sq;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total += s_sq[w];
        }
        s_inv = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv = s_inv;
    for (int i = tid; i < h_vec; i += 256) {
        y_vec[i] = scale_bf16x8(x_vec[i], g_vec[i], inv);
    }
}

__global__ void hc_residual_inject_bf16_kernel(
    __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ y,
    const float* __restrict__ inject,
    int H) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int h_vec = H >> 3;

    const uint4* y_vec = reinterpret_cast<const uint4*>(y + static_cast<std::size_t>(t) * static_cast<std::size_t>(H));
    uint4* r_base = reinterpret_cast<uint4*>(R + static_cast<std::size_t>(t) * 4u * static_cast<std::size_t>(H));

    const float inj0 = inject[t * 4 + 0];
    const float inj1 = inject[t * 4 + 1];
    const float inj2 = inject[t * 4 + 2];
    const float inj3 = inject[t * 4 + 3];

    auto add_scaled = [](uint4 rv, uint4 yv, float alpha) -> uint4 {
        const float2 r0 = bf16x2_u32_to_float2(rv.x);
        const float2 y0 = bf16x2_u32_to_float2(yv.x);
        const float2 r1 = bf16x2_u32_to_float2(rv.y);
        const float2 y1 = bf16x2_u32_to_float2(yv.y);
        const float2 r2 = bf16x2_u32_to_float2(rv.z);
        const float2 y2 = bf16x2_u32_to_float2(yv.z);
        const float2 r3 = bf16x2_u32_to_float2(rv.w);
        const float2 y3 = bf16x2_u32_to_float2(yv.w);
        return make_uint4(
            float2_to_bf16x2_u32(fmaf(alpha, y0.x, r0.x), fmaf(alpha, y0.y, r0.y)),
            float2_to_bf16x2_u32(fmaf(alpha, y1.x, r1.x), fmaf(alpha, y1.y, r1.y)),
            float2_to_bf16x2_u32(fmaf(alpha, y2.x, r2.x), fmaf(alpha, y2.y, r2.y)),
            float2_to_bf16x2_u32(fmaf(alpha, y3.x, r3.x), fmaf(alpha, y3.y, r3.y)));
    };

    for (int i = tid; i < h_vec; i += 256) {
        const uint4 yv = y_vec[i];
        r_base[0 * h_vec + i] = add_scaled(r_base[0 * h_vec + i], yv, inj0);
        r_base[1 * h_vec + i] = add_scaled(r_base[1 * h_vec + i], yv, inj1);
        r_base[2 * h_vec + i] = add_scaled(r_base[2 * h_vec + i], yv, inj2);
        r_base[3 * h_vec + i] = add_scaled(r_base[3 * h_vec + i], yv, inj3);
    }
}

// =============================================================================
// 4.1 — Vertical Fusion: Hyper-Connections (hc=4, lowrank=256, H=2048) + RMSNorm
// =============================================================================

// 4.1A Unfused Kernel 1: Per-stream RMSNorm writing intermediate Rn[T, 4, H] to DRAM
__global__ void hc_rmsnorm_4stream_unfused_kernel(
    const __nv_bfloat16* __restrict__ R_in,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ Rn_out,
    int H,
    float eps) {
    constexpr int kWarps = 8;
    const int t = blockIdx.x;
    const int s = blockIdx.y;  // 0..3
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int h_vec = H >> 3;
    const std::size_t off = (static_cast<std::size_t>(t) * 4u + static_cast<std::size_t>(s)) *
                            static_cast<std::size_t>(h_vec);
    const uint4* r_vec = reinterpret_cast<const uint4*>(R_in) + off;
    const uint4* g_vec = reinterpret_cast<const uint4*>(gamma) + static_cast<std::size_t>(s) * static_cast<std::size_t>(h_vec);
    uint4* out_vec = reinterpret_cast<uint4*>(Rn_out) + off;

    float sq = 0.0f;
    for (int i = tid; i < h_vec; i += 256) {
        sq += sum_sq_bf16x8(r_vec[i]);
    }
    sq = warp_reduce_sum(sq);

    __shared__ float s_sq[kWarps];
    __shared__ float s_inv;
    if (lane == 0) {
        s_sq[warp_id] = sq;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total += s_sq[w];
        }
        s_inv = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv = s_inv;
    for (int i = tid; i < h_vec; i += 256) {
        out_vec[i] = scale_bf16x8(r_vec[i], g_vec[i], inv);
    }
}

// 4.1A Unfused Kernel 2: 4-stream HC Residual Mix reading Rn from DRAM -> R_out
__global__ void hc_mix_res_unfused_kernel(
    const __nv_bfloat16* __restrict__ Rn,
    const float* __restrict__ H_res,
    __nv_bfloat16* __restrict__ R_out,
    int H) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int h_vec = H >> 3;

    __shared__ float s_hres[16];
    if (tid < 16) {
        s_hres[tid] = H_res[t * 16 + tid];
    }
    __syncthreads();

    const std::size_t tok_off = static_cast<std::size_t>(t) * 4u * static_cast<std::size_t>(h_vec);
    const uint4* rn_vec = reinterpret_cast<const uint4*>(Rn) + tok_off;
    uint4* ro_vec = reinterpret_cast<uint4*>(R_out) + tok_off;

    auto mix_word = [&](std::uint32_t w0, std::uint32_t w1, std::uint32_t w2, std::uint32_t w3,
                        const float* h) -> std::uint32_t {
        const float2 f0 = bf16x2_u32_to_float2(w0);
        const float2 f1 = bf16x2_u32_to_float2(w1);
        const float2 f2 = bf16x2_u32_to_float2(w2);
        const float2 f3 = bf16x2_u32_to_float2(w3);
        const float ox = fmaf(h[3], f3.x, fmaf(h[2], f2.x, fmaf(h[1], f1.x, h[0] * f0.x)));
        const float oy = fmaf(h[3], f3.y, fmaf(h[2], f2.y, fmaf(h[1], f1.y, h[0] * f0.y)));
        return float2_to_bf16x2_u32(ox, oy);
    };

    for (int i = tid; i < h_vec; i += 256) {
        const uint4 n0 = rn_vec[0 * h_vec + i];
        const uint4 n1 = rn_vec[1 * h_vec + i];
        const uint4 n2 = rn_vec[2 * h_vec + i];
        const uint4 n3 = rn_vec[3 * h_vec + i];

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float* h = s_hres + s * 4;
            uint4 out;
            out.x = mix_word(n0.x, n1.x, n2.x, n3.x, h);
            out.y = mix_word(n0.y, n1.y, n2.y, n3.y, h);
            out.z = mix_word(n0.z, n1.z, n2.z, n3.z, h);
            out.w = mix_word(n0.w, n1.w, n2.w, n3.w, h);
            ro_vec[s * h_vec + i] = out;
        }
    }
}

// 4.1A Unfused Kernel 3: 4-stream HC Branch Collapse reading Rn from DRAM -> x_out
__global__ void hc_collapse_pre_unfused_kernel(
    const __nv_bfloat16* __restrict__ Rn,
    const float* __restrict__ H_pre,
    __nv_bfloat16* __restrict__ x_out,
    int H) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int h_vec = H >> 3;

    const float hp0 = H_pre[t * 4 + 0];
    const float hp1 = H_pre[t * 4 + 1];
    const float hp2 = H_pre[t * 4 + 2];
    const float hp3 = H_pre[t * 4 + 3];

    const std::size_t tok_off = static_cast<std::size_t>(t) * 4u * static_cast<std::size_t>(h_vec);
    const uint4* rn_vec = reinterpret_cast<const uint4*>(Rn) + tok_off;
    uint4* xo_vec = reinterpret_cast<uint4*>(x_out) + static_cast<std::size_t>(t) * static_cast<std::size_t>(h_vec);

    auto collapse_word = [&](std::uint32_t w0, std::uint32_t w1, std::uint32_t w2, std::uint32_t w3) -> std::uint32_t {
        const float2 f0 = bf16x2_u32_to_float2(w0);
        const float2 f1 = bf16x2_u32_to_float2(w1);
        const float2 f2 = bf16x2_u32_to_float2(w2);
        const float2 f3 = bf16x2_u32_to_float2(w3);
        const float ox = fmaf(hp3, f3.x, fmaf(hp2, f2.x, fmaf(hp1, f1.x, hp0 * f0.x)));
        const float oy = fmaf(hp3, f3.y, fmaf(hp2, f2.y, fmaf(hp1, f1.y, hp0 * f0.y)));
        return float2_to_bf16x2_u32(ox, oy);
    };

    for (int i = tid; i < h_vec; i += 256) {
        const uint4 n0 = rn_vec[0 * h_vec + i];
        const uint4 n1 = rn_vec[1 * h_vec + i];
        const uint4 n2 = rn_vec[2 * h_vec + i];
        const uint4 n3 = rn_vec[3 * h_vec + i];

        uint4 out;
        out.x = collapse_word(n0.x, n1.x, n2.x, n3.x);
        out.y = collapse_word(n0.y, n1.y, n2.y, n3.y);
        out.z = collapse_word(n0.z, n1.z, n2.z, n3.z);
        out.w = collapse_word(n0.w, n1.w, n2.w, n3.w);
        xo_vec[i] = out;
    }
}

// 4.1A Vertically Fused Single Kernel (Fast Path H == 2048):
//   - 1 block/token, 256 threads/block (1 uint4 = 8 BF16 per thread per stream).
//   - Loads R_in ONCE into 16 registers (ZERO second DRAM read, ZERO Rn writeback!).
//   - Warp Shuffle computes 4-stream RMSNorm inv_rms in 224 B SMEM.
//   - Register-level 4-stream HC mix + branch collapse, 128-bit STG.E.128 writeback.
//   - Achieves EXACT 1.00x theoretical minimum DRAM traffic (2.33x less than unfused)!
__global__ void hc_rmsnorm_mix_fused_2048_kernel(
    const __nv_bfloat16* __restrict__ R_in,
    const __nv_bfloat16* __restrict__ gamma,
    const float* __restrict__ H_res,
    const float* __restrict__ H_pre,
    __nv_bfloat16* __restrict__ R_out,
    __nv_bfloat16* __restrict__ x_out,
    float eps) {
    constexpr int kHidden = 2048;
    constexpr int kVec = kHidden / 8;  // 256 uint4s per stream
    constexpr int kWarps = 8;

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const std::size_t tok_off = static_cast<std::size_t>(t) * 4u * kVec;
    const uint4* r_in_vec = reinterpret_cast<const uint4*>(R_in) + tok_off;
    const uint4* g_vec = reinterpret_cast<const uint4*>(gamma);
    uint4* r_out_vec = reinterpret_cast<uint4*>(R_out) + tok_off;
    uint4* x_out_vec = reinterpret_cast<uint4*>(x_out) + static_cast<std::size_t>(t) * kVec;

    // Single vectorized read of all 4 streams + early gamma prefetch before barrier
    const uint4 r0 = r_in_vec[0 * kVec + tid];
    const uint4 r1 = r_in_vec[1 * kVec + tid];
    const uint4 r2 = r_in_vec[2 * kVec + tid];
    const uint4 r3 = r_in_vec[3 * kVec + tid];
    const uint4 g0 = g_vec[0 * kVec + tid];
    const uint4 g1 = g_vec[1 * kVec + tid];
    const uint4 g2 = g_vec[2 * kVec + tid];
    const uint4 g3 = g_vec[3 * kVec + tid];

    const float sq0 = warp_reduce_sum(sum_sq_bf16x8(r0));
    const float sq1 = warp_reduce_sum(sum_sq_bf16x8(r1));
    const float sq2 = warp_reduce_sum(sum_sq_bf16x8(r2));
    const float sq3 = warp_reduce_sum(sum_sq_bf16x8(r3));

    __shared__ float s_sq[4][kWarps];
    __shared__ float s_hres[16];
    __shared__ float s_hpre[4];

    if (lane == 0) {
        s_sq[0][warp_id] = sq0;
        s_sq[1][warp_id] = sq1;
        s_sq[2][warp_id] = sq2;
        s_sq[3][warp_id] = sq3;
    }
    if (tid < 16) {
        s_hres[tid] = H_res[t * 16 + tid];
    }
    if (tid < 4) {
        s_hpre[tid] = H_pre[t * 4 + tid];
    }
    __syncthreads();

    // Every warp reduces 8 SMEM floats directly -> eliminates 2nd __syncthreads()!
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        tot0 += s_sq[0][w];
        tot1 += s_sq[1][w];
        tot2 += s_sq[2][w];
        tot3 += s_sq[3][w];
    }
    constexpr float kInvH = 1.0f / static_cast<float>(kHidden);
    const float inv0 = rsqrtf(tot0 * kInvH + eps);
    const float inv1 = rsqrtf(tot1 * kInvH + eps);
    const float inv2 = rsqrtf(tot2 * kInvH + eps);
    const float inv3 = rsqrtf(tot3 * kInvH + eps);

    uint4 ro0, ro1, ro2, ro3, xo;
    hc_mix_bf16x2_pair(r0.x, r1.x, r2.x, r3.x, g0.x, g1.x, g2.x, g3.x,
                       inv0, inv1, inv2, inv3, s_hres, s_hpre,
                       ro0.x, ro1.x, ro2.x, ro3.x, xo.x);
    hc_mix_bf16x2_pair(r0.y, r1.y, r2.y, r3.y, g0.y, g1.y, g2.y, g3.y,
                       inv0, inv1, inv2, inv3, s_hres, s_hpre,
                       ro0.y, ro1.y, ro2.y, ro3.y, xo.y);
    hc_mix_bf16x2_pair(r0.z, r1.z, r2.z, r3.z, g0.z, g1.z, g2.z, g3.z,
                       inv0, inv1, inv2, inv3, s_hres, s_hpre,
                       ro0.z, ro1.z, ro2.z, ro3.z, xo.z);
    hc_mix_bf16x2_pair(r0.w, r1.w, r2.w, r3.w, g0.w, g1.w, g2.w, g3.w,
                       inv0, inv1, inv2, inv3, s_hres, s_hpre,
                       ro0.w, ro1.w, ro2.w, ro3.w, xo.w);

    r_out_vec[0 * kVec + tid] = ro0;
    r_out_vec[1 * kVec + tid] = ro1;
    r_out_vec[2 * kVec + tid] = ro2;
    r_out_vec[3 * kVec + tid] = ro3;
    x_out_vec[tid] = xo;
}

// Generic fallback for H != 2048 (H % 8 == 0)
__global__ void hc_rmsnorm_mix_fused_generic_kernel(
    const __nv_bfloat16* __restrict__ R_in,
    const __nv_bfloat16* __restrict__ gamma,
    const float* __restrict__ H_res,
    const float* __restrict__ H_pre,
    __nv_bfloat16* __restrict__ R_out,
    __nv_bfloat16* __restrict__ x_out,
    int H,
    float eps) {
    constexpr int kWarps = 8;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int h_vec = H >> 3;

    const std::size_t tok_off = static_cast<std::size_t>(t) * 4u * static_cast<std::size_t>(h_vec);
    const uint4* r_in_vec = reinterpret_cast<const uint4*>(R_in) + tok_off;
    const uint4* g_vec = reinterpret_cast<const uint4*>(gamma);
    uint4* r_out_vec = reinterpret_cast<uint4*>(R_out) + tok_off;
    uint4* x_out_vec = reinterpret_cast<uint4*>(x_out) + static_cast<std::size_t>(t) * static_cast<std::size_t>(h_vec);

    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    for (int i = tid; i < h_vec; i += 256) {
        sq0 += sum_sq_bf16x8(r_in_vec[0 * h_vec + i]);
        sq1 += sum_sq_bf16x8(r_in_vec[1 * h_vec + i]);
        sq2 += sum_sq_bf16x8(r_in_vec[2 * h_vec + i]);
        sq3 += sum_sq_bf16x8(r_in_vec[3 * h_vec + i]);
    }
    sq0 = warp_reduce_sum(sq0);
    sq1 = warp_reduce_sum(sq1);
    sq2 = warp_reduce_sum(sq2);
    sq3 = warp_reduce_sum(sq3);

    __shared__ float s_sq[4][kWarps];
    __shared__ float s_inv[4];
    __shared__ float s_hres[16];
    __shared__ float s_hpre[4];

    if (lane == 0) {
        s_sq[0][warp_id] = sq0;
        s_sq[1][warp_id] = sq1;
        s_sq[2][warp_id] = sq2;
        s_sq[3][warp_id] = sq3;
    }
    if (tid < 16) s_hres[tid] = H_res[t * 16 + tid];
    if (tid < 4)  s_hpre[tid] = H_pre[t * 4 + tid];
    __syncthreads();

    if (warp_id == 0 && lane < 4) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) total += s_sq[lane][w];
        s_inv[lane] = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv0 = s_inv[0], inv1 = s_inv[1], inv2 = s_inv[2], inv3 = s_inv[3];
    for (int i = tid; i < h_vec; i += 256) {
        const uint4 r0 = r_in_vec[0 * h_vec + i];
        const uint4 r1 = r_in_vec[1 * h_vec + i];
        const uint4 r2 = r_in_vec[2 * h_vec + i];
        const uint4 r3 = r_in_vec[3 * h_vec + i];
        const uint4 g0 = g_vec[0 * h_vec + i];
        const uint4 g1 = g_vec[1 * h_vec + i];
        const uint4 g2 = g_vec[2 * h_vec + i];
        const uint4 g3 = g_vec[3 * h_vec + i];

        uint4 ro0, ro1, ro2, ro3, xo;
        hc_mix_bf16x2_pair(r0.x, r1.x, r2.x, r3.x, g0.x, g1.x, g2.x, g3.x,
                           inv0, inv1, inv2, inv3, s_hres, s_hpre,
                           ro0.x, ro1.x, ro2.x, ro3.x, xo.x);
        hc_mix_bf16x2_pair(r0.y, r1.y, r2.y, r3.y, g0.y, g1.y, g2.y, g3.y,
                           inv0, inv1, inv2, inv3, s_hres, s_hpre,
                           ro0.y, ro1.y, ro2.y, ro3.y, xo.y);
        hc_mix_bf16x2_pair(r0.z, r1.z, r2.z, r3.z, g0.z, g1.z, g2.z, g3.z,
                           inv0, inv1, inv2, inv3, s_hres, s_hpre,
                           ro0.z, ro1.z, ro2.z, ro3.z, xo.z);
        hc_mix_bf16x2_pair(r0.w, r1.w, r2.w, r3.w, g0.w, g1.w, g2.w, g3.w,
                           inv0, inv1, inv2, inv3, s_hres, s_hpre,
                           ro0.w, ro1.w, ro2.w, ro3.w, xo.w);
        r_out_vec[0 * h_vec + i] = ro0;
        r_out_vec[1 * h_vec + i] = ro1;
        r_out_vec[2 * h_vec + i] = ro2;
        r_out_vec[3 * h_vec + i] = ro3;
        x_out_vec[i] = xo;
    }
}

// 4.1C (P2-1) Vertically Fused HC Residual Inject + 4-Stream RMSNorm + HC Mix & Collapse (H == 2048):
//   - Replaces sequential hc_residual_inject_bf16 + hc_rmsnorm_mix_fused (1 launch vs 2 launches).
//   - Bit-exact to sequential (uses identical add_scaled_bf16x8 in registers, zero intermediate DRAM!).
//   - Overlaps gamma_next load with R_in + branch_out BEFORE the single __syncthreads() (hides 2nd DRAM RTT).
//   - Safe for BOTH out-of-place (R_in != R_out) and in-place (R_in == R_out): all reads complete before barrier.
__global__ void hc_inject_rmsnorm_mix_fused_2048_kernel(
    const __nv_bfloat16* R_in,
    const __nv_bfloat16* __restrict__ branch_out,
    const float* __restrict__ H_post_prev,
    const __nv_bfloat16* __restrict__ gamma_next,
    const float* __restrict__ H_res_next,
    const float* __restrict__ H_pre_next,
    __nv_bfloat16* R_out,
    __nv_bfloat16* __restrict__ x_branch_next,
    float eps) {
    constexpr int kHidden = 2048;
    constexpr int kVec = kHidden / 8;  // 256 uint4s per stream
    constexpr int kWarps = 8;

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const std::size_t tok_off = static_cast<std::size_t>(t) * 4u * kVec;
    const uint4* r_in_vec = reinterpret_cast<const uint4*>(R_in) + tok_off;
    const uint4* y_vec = reinterpret_cast<const uint4*>(branch_out) + static_cast<std::size_t>(t) * kVec;
    const uint4* g_vec = reinterpret_cast<const uint4*>(gamma_next);
    uint4* r_out_vec = reinterpret_cast<uint4*>(R_out) + tok_off;
    uint4* x_out_vec = reinterpret_cast<uint4*>(x_branch_next) + static_cast<std::size_t>(t) * kVec;

    const float inj0 = H_post_prev[t * 4 + 0];
    const float inj1 = H_post_prev[t * 4 + 1];
    const float inj2 = H_post_prev[t * 4 + 2];
    const float inj3 = H_post_prev[t * 4 + 3];

    // Issue R_in, branch_out, and gamma_next reads concurrently before single barrier
    const uint4 r0_raw = r_in_vec[0 * kVec + tid];
    const uint4 r1_raw = r_in_vec[1 * kVec + tid];
    const uint4 r2_raw = r_in_vec[2 * kVec + tid];
    const uint4 r3_raw = r_in_vec[3 * kVec + tid];
    const uint4 yv = y_vec[tid];
    const uint4 g0 = g_vec[0 * kVec + tid];
    const uint4 g1 = g_vec[1 * kVec + tid];
    const uint4 g2 = g_vec[2 * kVec + tid];
    const uint4 g3 = g_vec[3 * kVec + tid];

    const uint4 r0 = add_scaled_bf16x8(r0_raw, yv, inj0);
    const uint4 r1 = add_scaled_bf16x8(r1_raw, yv, inj1);
    const uint4 r2 = add_scaled_bf16x8(r2_raw, yv, inj2);
    const uint4 r3 = add_scaled_bf16x8(r3_raw, yv, inj3);

    const float sq0 = warp_reduce_sum(sum_sq_bf16x8(r0));
    const float sq1 = warp_reduce_sum(sum_sq_bf16x8(r1));
    const float sq2 = warp_reduce_sum(sum_sq_bf16x8(r2));
    const float sq3 = warp_reduce_sum(sum_sq_bf16x8(r3));

    __shared__ float s_sq[4][kWarps];
    __shared__ float s_hres[16];
    __shared__ float s_hpre[4];

    if (lane == 0) {
        s_sq[0][warp_id] = sq0;
        s_sq[1][warp_id] = sq1;
        s_sq[2][warp_id] = sq2;
        s_sq[3][warp_id] = sq3;
    }
    if (tid < 16) {
        s_hres[tid] = H_res_next[t * 16 + tid];
    }
    if (tid < 4) {
        s_hpre[tid] = H_pre_next[t * 4 + tid];
    }
    __syncthreads();

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        tot0 += s_sq[0][w];
        tot1 += s_sq[1][w];
        tot2 += s_sq[2][w];
        tot3 += s_sq[3][w];
    }
    constexpr float kInvH = 1.0f / static_cast<float>(kHidden);
    const float inv0 = rsqrtf(tot0 * kInvH + eps);
    const float inv1 = rsqrtf(tot1 * kInvH + eps);
    const float inv2 = rsqrtf(tot2 * kInvH + eps);
    const float inv3 = rsqrtf(tot3 * kInvH + eps);

    uint4 ro0, ro1, ro2, ro3, xo;
    hc_mix_bf16x2_pair(r0.x, r1.x, r2.x, r3.x, g0.x, g1.x, g2.x, g3.x,
                       inv0, inv1, inv2, inv3, s_hres, s_hpre,
                       ro0.x, ro1.x, ro2.x, ro3.x, xo.x);
    hc_mix_bf16x2_pair(r0.y, r1.y, r2.y, r3.y, g0.y, g1.y, g2.y, g3.y,
                       inv0, inv1, inv2, inv3, s_hres, s_hpre,
                       ro0.y, ro1.y, ro2.y, ro3.y, xo.y);
    hc_mix_bf16x2_pair(r0.z, r1.z, r2.z, r3.z, g0.z, g1.z, g2.z, g3.z,
                       inv0, inv1, inv2, inv3, s_hres, s_hpre,
                       ro0.z, ro1.z, ro2.z, ro3.z, xo.z);
    hc_mix_bf16x2_pair(r0.w, r1.w, r2.w, r3.w, g0.w, g1.w, g2.w, g3.w,
                       inv0, inv1, inv2, inv3, s_hres, s_hpre,
                       ro0.w, ro1.w, ro2.w, ro3.w, xo.w);

    r_out_vec[0 * kVec + tid] = ro0;
    r_out_vec[1 * kVec + tid] = ro1;
    r_out_vec[2 * kVec + tid] = ro2;
    r_out_vec[3 * kVec + tid] = ro3;
    x_out_vec[tid] = xo;
}

// Generic fallback for H != 2048 (H % 8 == 0); safe for in-place (R_in == R_out) too
__global__ void hc_inject_rmsnorm_mix_fused_generic_kernel(
    const __nv_bfloat16* R_in,
    const __nv_bfloat16* __restrict__ branch_out,
    const float* __restrict__ H_post_prev,
    const __nv_bfloat16* __restrict__ gamma_next,
    const float* __restrict__ H_res_next,
    const float* __restrict__ H_pre_next,
    __nv_bfloat16* R_out,
    __nv_bfloat16* __restrict__ x_branch_next,
    int H,
    float eps) {
    constexpr int kWarps = 8;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int h_vec = H >> 3;

    const std::size_t tok_off = static_cast<std::size_t>(t) * 4u * static_cast<std::size_t>(h_vec);
    const uint4* r_in_vec = reinterpret_cast<const uint4*>(R_in) + tok_off;
    const uint4* y_vec = reinterpret_cast<const uint4*>(branch_out) + static_cast<std::size_t>(t) * static_cast<std::size_t>(h_vec);
    const uint4* g_vec = reinterpret_cast<const uint4*>(gamma_next);
    uint4* r_out_vec = reinterpret_cast<uint4*>(R_out) + tok_off;
    uint4* x_out_vec = reinterpret_cast<uint4*>(x_branch_next) + static_cast<std::size_t>(t) * static_cast<std::size_t>(h_vec);

    const float inj0 = H_post_prev[t * 4 + 0];
    const float inj1 = H_post_prev[t * 4 + 1];
    const float inj2 = H_post_prev[t * 4 + 2];
    const float inj3 = H_post_prev[t * 4 + 3];

    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    for (int i = tid; i < h_vec; i += 256) {
        const uint4 yv = y_vec[i];
        sq0 += sum_sq_bf16x8(add_scaled_bf16x8(r_in_vec[0 * h_vec + i], yv, inj0));
        sq1 += sum_sq_bf16x8(add_scaled_bf16x8(r_in_vec[1 * h_vec + i], yv, inj1));
        sq2 += sum_sq_bf16x8(add_scaled_bf16x8(r_in_vec[2 * h_vec + i], yv, inj2));
        sq3 += sum_sq_bf16x8(add_scaled_bf16x8(r_in_vec[3 * h_vec + i], yv, inj3));
    }
    sq0 = warp_reduce_sum(sq0);
    sq1 = warp_reduce_sum(sq1);
    sq2 = warp_reduce_sum(sq2);
    sq3 = warp_reduce_sum(sq3);

    __shared__ float s_sq[4][kWarps];
    __shared__ float s_hres[16];
    __shared__ float s_hpre[4];

    if (lane == 0) {
        s_sq[0][warp_id] = sq0;
        s_sq[1][warp_id] = sq1;
        s_sq[2][warp_id] = sq2;
        s_sq[3][warp_id] = sq3;
    }
    if (tid < 16) s_hres[tid] = H_res_next[t * 16 + tid];
    if (tid < 4)  s_hpre[tid] = H_pre_next[t * 4 + tid];
    __syncthreads();

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        tot0 += s_sq[0][w];
        tot1 += s_sq[1][w];
        tot2 += s_sq[2][w];
        tot3 += s_sq[3][w];
    }
    const float inv_h = 1.0f / static_cast<float>(H);
    const float inv0 = rsqrtf(tot0 * inv_h + eps);
    const float inv1 = rsqrtf(tot1 * inv_h + eps);
    const float inv2 = rsqrtf(tot2 * inv_h + eps);
    const float inv3 = rsqrtf(tot3 * inv_h + eps);

    for (int i = tid; i < h_vec; i += 256) {
        const uint4 yv = y_vec[i];
        const uint4 r0 = add_scaled_bf16x8(r_in_vec[0 * h_vec + i], yv, inj0);
        const uint4 r1 = add_scaled_bf16x8(r_in_vec[1 * h_vec + i], yv, inj1);
        const uint4 r2 = add_scaled_bf16x8(r_in_vec[2 * h_vec + i], yv, inj2);
        const uint4 r3 = add_scaled_bf16x8(r_in_vec[3 * h_vec + i], yv, inj3);
        const uint4 g0 = g_vec[0 * h_vec + i];
        const uint4 g1 = g_vec[1 * h_vec + i];
        const uint4 g2 = g_vec[2 * h_vec + i];
        const uint4 g3 = g_vec[3 * h_vec + i];

        uint4 ro0, ro1, ro2, ro3, xo;
        hc_mix_bf16x2_pair(r0.x, r1.x, r2.x, r3.x, g0.x, g1.x, g2.x, g3.x,
                           inv0, inv1, inv2, inv3, s_hres, s_hpre,
                           ro0.x, ro1.x, ro2.x, ro3.x, xo.x);
        hc_mix_bf16x2_pair(r0.y, r1.y, r2.y, r3.y, g0.y, g1.y, g2.y, g3.y,
                           inv0, inv1, inv2, inv3, s_hres, s_hpre,
                           ro0.y, ro1.y, ro2.y, ro3.y, xo.y);
        hc_mix_bf16x2_pair(r0.z, r1.z, r2.z, r3.z, g0.z, g1.z, g2.z, g3.z,
                           inv0, inv1, inv2, inv3, s_hres, s_hpre,
                           ro0.z, ro1.z, ro2.z, ro3.z, xo.z);
        hc_mix_bf16x2_pair(r0.w, r1.w, r2.w, r3.w, g0.w, g1.w, g2.w, g3.w,
                           inv0, inv1, inv2, inv3, s_hres, s_hpre,
                           ro0.w, ro1.w, ro2.w, ro3.w, xo.w);
        r_out_vec[0 * h_vec + i] = ro0;
        r_out_vec[1 * h_vec + i] = ro1;
        r_out_vec[2 * h_vec + i] = ro2;
        r_out_vec[3 * h_vec + i] = ro3;
        x_out_vec[i] = xo;
    }
}

// 4.1B Unfused Helper Kernels (for full Qwen4 hc=4, lowrank=256, H=2048 T=1 Decode)
__global__ void hc_down_gemv_unfused_kernel(
    const __nv_bfloat16* __restrict__ Rn_flat,  // [8192]
    const __nv_bfloat16* __restrict__ W_down,   // [256, 8192]
    __nv_bfloat16* __restrict__ z_out) {        // [256]
    constexpr int kWarpsPerBlock = 4;
    constexpr int kVec = 8192 / 8;  // 1024 uint4
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= 256) return;

    const uint4* x_vec = reinterpret_cast<const uint4*>(Rn_flat);
    const uint4* w_vec = reinterpret_cast<const uint4*>(W_down) + static_cast<std::size_t>(row) * kVec;
    float acc = 0.0f;
    for (int i = lane; i < kVec; i += 32) {
        acc = fma_bf16x8(w_vec[i], x_vec[i], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        z_out[row] = __float2bfloat16(acc);
    }
}

__global__ void hc_silu_div4_unfused_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    float* __restrict__ m_out) {
    const int r = threadIdx.x;
    if (r < 256) {
        m_out[r] = silu_f32(__bfloat162float(z_in[r]) * 0.25f);
    }
}

__global__ void hc_gate_up_unfused_kernel(
    const float* __restrict__ m_in,             // [256]
    const __nv_bfloat16* __restrict__ W_gate,   // [20, 256]
    float* __restrict__ H_res_out,              // [16]
    float* __restrict__ H_pre_out) {            // [4]
    const int row = blockIdx.x;  // 0..19
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* w_row = W_gate + static_cast<std::size_t>(row) * 256u;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = lane + k * 32;
        acc = fmaf(__bfloat162float(w_row[idx]), m_in[idx], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (row < 16) {
            const float eye = ((row / 4) == (row % 4)) ? 1.0f : 0.0f;
            H_res_out[row] = eye + 0.1f * tanhf(acc);
        } else {
            H_pre_out[row - 16] = 0.25f * (1.0f + tanhf(acc));
        }
    }
}

// 4.1B Fused Kernel 1: Fuses 4-stream RMSNorm (on-chip in 16 KB SMEM) + W_down[256, 8192] + SiLU/4
//   32 CTAs x 256 threads (8 warps/CTA = 256 warps, 1 clean wave on 36 SMs).
//   Zero Rn[8192] written to DRAM, zero z[256] written to DRAM!
__global__ void hc_lowrank_norm_down_silu_fused_kernel(
    const __nv_bfloat16* __restrict__ R_in,     // [4, 2048]
    const __nv_bfloat16* __restrict__ gamma,    // [4, 2048]
    const __nv_bfloat16* __restrict__ W_down,   // [256, 8192]
    float* __restrict__ m_out,                  // [256]
    float* __restrict__ inv_rms_out,            // [4]
    float eps) {
    constexpr int kWarpsPerBlock = 8;  // 256 threads/block, 32 blocks -> 256 warps
    constexpr int kHidden = 2048;
    constexpr int kStreamVec = kHidden / 8;    // 256 uint4s per stream (1 per thread)
    constexpr int kTotalVec = 4 * kStreamVec;  // 1024 uint4s

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;

    __shared__ uint4 s_Rn[kTotalVec];  // 16 KB SMEM
    __shared__ float s_sq[kWarpsPerBlock];
    __shared__ float s_inv;

    const uint4* r_vec = reinterpret_cast<const uint4*>(R_in);
    const uint4* g_vec = reinterpret_cast<const uint4*>(gamma);

    // Compute per-stream RMSNorm on-chip into SMEM (stream-by-stream keeps register count tiny)
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint4 v = r_vec[s * kStreamVec + tid];
        const float sq = warp_reduce_sum(sum_sq_bf16x8(v));
        if (lane == 0) {
            s_sq[warp_id] = sq;
        }
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                total += s_sq[w];
            }
            const float inv = rsqrtf(total * (1.0f / static_cast<float>(kHidden)) + eps);
            s_inv = inv;
            if (blockIdx.x == 0) {
                inv_rms_out[s] = inv;
            }
        }
        __syncthreads();

        const uint4 g = g_vec[s * kStreamVec + tid];
        s_Rn[s * kStreamVec + tid] = scale_bf16x8(v, g, s_inv);
    }
    __syncthreads();

    if (row < 256) {
        const uint4* w_vec = reinterpret_cast<const uint4*>(W_down) + static_cast<std::size_t>(row) * kTotalVec;
        float acc = 0.0f;
        for (int i = lane; i < kTotalVec; i += 32) {
            acc = fma_bf16x8(w_vec[i], s_Rn[i], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            m_out[row] = silu_f32(acc * 0.25f);
        }
    }
}

// 4.1B Fused Kernel 2: Fuses W_gate[20, 256] @ m[256] + tanh + 4-Stream RMSNorm-scaled HC Mix & Collapse
// Zero H_res/H_pre written to DRAM!
__global__ void hc_lowrank_up_mix_fused_kernel(
    const __nv_bfloat16* __restrict__ R_in,     // [4, 2048]
    const __nv_bfloat16* __restrict__ gamma,    // [4, 2048]
    const __nv_bfloat16* __restrict__ W_gate,   // [20, 256]
    const float* __restrict__ m_in,             // [256]
    const float* __restrict__ inv_rms_in,       // [4]
    __nv_bfloat16* __restrict__ R_out,          // [4, 2048]
    __nv_bfloat16* __restrict__ x_out) {        // [2048]
    constexpr int kVec = 2048 / 8;  // 256
    const int tid = threadIdx.x;    // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_m[256];
    __shared__ float s_hres[16];
    __shared__ float s_hpre[4];

    s_m[tid] = m_in[tid];
    __syncthreads();

    // 8 warps compute 20 gate rows (2-3 rows/warp) directly into SMEM
    for (int row = warp_id; row < 20; row += 8) {
        const __nv_bfloat16* w_row = W_gate + static_cast<std::size_t>(row) * 256u;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = lane + k * 32;
            acc = fmaf(__bfloat162float(w_row[idx]), s_m[idx], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            if (row < 16) {
                const float eye = ((row / 4) == (row % 4)) ? 1.0f : 0.0f;
                s_hres[row] = eye + 0.1f * tanhf(acc);
            } else {
                s_hpre[row - 16] = 0.25f * (1.0f + tanhf(acc));
            }
        }
    }
    __syncthreads();

    const float inv0 = inv_rms_in[0];
    const float inv1 = inv_rms_in[1];
    const float inv2 = inv_rms_in[2];
    const float inv3 = inv_rms_in[3];

    const uint4* r_in_vec = reinterpret_cast<const uint4*>(R_in);
    const uint4* g_vec = reinterpret_cast<const uint4*>(gamma);
    uint4* r_out_vec = reinterpret_cast<uint4*>(R_out);
    uint4* x_out_vec = reinterpret_cast<uint4*>(x_out);

    const uint4 r0 = r_in_vec[0 * kVec + tid];
    const uint4 r1 = r_in_vec[1 * kVec + tid];
    const uint4 r2 = r_in_vec[2 * kVec + tid];
    const uint4 r3 = r_in_vec[3 * kVec + tid];
    const uint4 g0 = g_vec[0 * kVec + tid];
    const uint4 g1 = g_vec[1 * kVec + tid];
    const uint4 g2 = g_vec[2 * kVec + tid];
    const uint4 g3 = g_vec[3 * kVec + tid];

    uint4 ro0, ro1, ro2, ro3, xo;
    hc_mix_bf16x2_pair(r0.x, r1.x, r2.x, r3.x, g0.x, g1.x, g2.x, g3.x,
                       inv0, inv1, inv2, inv3, s_hres, s_hpre,
                       ro0.x, ro1.x, ro2.x, ro3.x, xo.x);
    hc_mix_bf16x2_pair(r0.y, r1.y, r2.y, r3.y, g0.y, g1.y, g2.y, g3.y,
                       inv0, inv1, inv2, inv3, s_hres, s_hpre,
                       ro0.y, ro1.y, ro2.y, ro3.y, xo.y);
    hc_mix_bf16x2_pair(r0.z, r1.z, r2.z, r3.z, g0.z, g1.z, g2.z, g3.z,
                       inv0, inv1, inv2, inv3, s_hres, s_hpre,
                       ro0.z, ro1.z, ro2.z, ro3.z, xo.z);
    hc_mix_bf16x2_pair(r0.w, r1.w, r2.w, r3.w, g0.w, g1.w, g2.w, g3.w,
                       inv0, inv1, inv2, inv3, s_hres, s_hpre,
                       ro0.w, ro1.w, ro2.w, ro3.w, xo.w);

    r_out_vec[0 * kVec + tid] = ro0;
    r_out_vec[1 * kVec + tid] = ro1;
    r_out_vec[2 * kVec + tid] = ro2;
    r_out_vec[3 * kVec + tid] = ro3;
    x_out_vec[tid] = xo;
}

// =============================================================================
// 4.2 — GEMV Epilogue Fusion (Bias + Scale + SwiGLU + Residual)
// =============================================================================

// Unfused Batched BF16 GEMV (SmallBlk W=2, 128-bit uint4 + Warp Shuffle)
template <int kWarpsPerBlock>
__global__ void batched_gemv_bf16_plain_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    const int b = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 3;
    const uint4* x_vec = reinterpret_cast<const uint4*>(
        x + static_cast<std::size_t>(b) * static_cast<std::size_t>(K));
    const uint4* w_vec = reinterpret_cast<const uint4*>(
        W + (static_cast<std::size_t>(b) * static_cast<std::size_t>(N) + static_cast<std::size_t>(row)) *
                static_cast<std::size_t>(K));

    float acc = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        acc = fma_bf16x8(w_vec[i], x_vec[i], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[static_cast<std::size_t>(b) * static_cast<std::size_t>(N) + static_cast<std::size_t>(row)] =
            __float2bfloat16(acc);
    }
}

// Unfused SwiGLU + Scale + Bias Epilogue Kernel
__global__ void bias_scale_swiglu_unfused_kernel(
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ up_in,
    const float* __restrict__ scale_gate,
    const float* __restrict__ bias_gate,
    const float* __restrict__ scale_up,
    const float* __restrict__ bias_up,
    __nv_bfloat16* __restrict__ y_out,
    int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float g = fmaf(__bfloat162float(gate_in[idx]), scale_gate[idx], bias_gate[idx]);
    const float u = fmaf(__bfloat162float(up_in[idx]), scale_up[idx], bias_up[idx]);
    y_out[idx] = __float2bfloat16(silu_f32(g) * u);
}

// Unfused Scale + Bias + Residual Epilogue Kernel
__global__ void scale_bias_residual_unfused_kernel(
    const __nv_bfloat16* __restrict__ y_in,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float alpha,
    __nv_bfloat16* __restrict__ y_out,
    int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float v = __bfloat162float(y_in[idx]);
    if (scale != nullptr) v *= scale[idx];
    if (bias != nullptr)  v += bias[idx];
    const float r = __bfloat162float(residual[idx]);
    y_out[idx] = __float2bfloat16(fmaf(alpha, v, r));
}

// 4.2A Fused Kernel: Gate & Up GEMV + Scale + Bias + SwiGLU Epilogue in Registers
// Reads x ONCE for both W_gate and W_up; ZERO intermediate gate/up tensors touch DRAM!
template <int kWarpsPerBlock>
__global__ void moe_gate_up_swiglu_fused_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W_gate,
    const __nv_bfloat16* __restrict__ W_up,
    const float* __restrict__ scale_gate,
    const float* __restrict__ bias_gate,
    const float* __restrict__ scale_up,
    const float* __restrict__ bias_up,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    const int b = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 3;
    const std::size_t row_off =
        (static_cast<std::size_t>(b) * static_cast<std::size_t>(N) + static_cast<std::size_t>(row)) *
        static_cast<std::size_t>(K);

    const uint4* x_vec = reinterpret_cast<const uint4*>(
        x + static_cast<std::size_t>(b) * static_cast<std::size_t>(K));
    const uint4* wg_vec = reinterpret_cast<const uint4*>(W_gate + row_off);
    const uint4* wu_vec = reinterpret_cast<const uint4*>(W_up + row_off);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        const uint4 xv = x_vec[i];
        const uint4 wgv = wg_vec[i];
        const uint4 wuv = wu_vec[i];
        acc_g = fma_bf16x8(wgv, xv, acc_g);
        acc_u = fma_bf16x8(wuv, xv, acc_u);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);

    if (lane == 0) {
        const std::size_t out_idx =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(N) + static_cast<std::size_t>(row);
        const float g = fmaf(acc_g, scale_gate[out_idx], bias_gate[out_idx]);
        const float u = fmaf(acc_u, scale_up[out_idx], bias_up[out_idx]);
        y[out_idx] = __float2bfloat16(silu_f32(g) * u);
    }
}

// 4.2B Fused Kernel: Down GEMV + Scale + Bias + Residual Epilogue in Registers
// Zero intermediate y tensor written/read from DRAM!
template <int kWarpsPerBlock>
__global__ void moe_down_residual_fused_kernel(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ W_down,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float alpha,
    __nv_bfloat16* __restrict__ y_out,
    int N,
    int K) {
    const int b = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 3;
    const std::size_t row_off =
        (static_cast<std::size_t>(b) * static_cast<std::size_t>(N) + static_cast<std::size_t>(row)) *
        static_cast<std::size_t>(K);

    const uint4* h_vec = reinterpret_cast<const uint4*>(
        h + static_cast<std::size_t>(b) * static_cast<std::size_t>(K));
    const uint4* wd_vec = reinterpret_cast<const uint4*>(W_down + row_off);

    float acc = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        acc = fma_bf16x8(wd_vec[i], h_vec[i], acc);
    }
    acc = warp_reduce_sum(acc);

    if (lane == 0) {
        const std::size_t out_idx =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(N) + static_cast<std::size_t>(row);
        float v = acc;
        if (scale != nullptr) v *= scale[out_idx];
        if (bias != nullptr)  v += bias[out_idx];
        const float r = __bfloat162float(residual[out_idx]);
        y_out[out_idx] = __float2bfloat16(fmaf(alpha, v, r));
    }
}

// =============================================================================
// 4.3 — Router + Softmax + Top-8 + Normalization Single-Kernel Fusion
// =============================================================================

// 4.3A Unfused Kernel 1: Numerically stable Softmax over 256 experts -> DRAM probs[T, 256]
__global__ void router_softmax_unfused_kernel(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (t >= T) return;

    const float* src = logits + static_cast<std::size_t>(t) * 256u;
    float* dst = probs + static_cast<std::size_t>(t) * 256u;

    float v0 = src[lane + 0];
    float v1 = src[lane + 32];
    float v2 = src[lane + 64];
    float v3 = src[lane + 96];
    float v4 = src[lane + 128];
    float v5 = src[lane + 160];
    float v6 = src[lane + 192];
    float v7 = src[lane + 224];

    const float local_max = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                                  fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    const float m = warp_reduce_max(local_max);

    v0 = expf(v0 - m); v1 = expf(v1 - m); v2 = expf(v2 - m); v3 = expf(v3 - m);
    v4 = expf(v4 - m); v5 = expf(v5 - m); v6 = expf(v6 - m); v7 = expf(v7 - m);

    const float inv_s = 1.0f / warp_reduce_sum(((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)));
    dst[lane + 0]   = v0 * inv_s;
    dst[lane + 32]  = v1 * inv_s;
    dst[lane + 64]  = v2 * inv_s;
    dst[lane + 96]  = v3 * inv_s;
    dst[lane + 128] = v4 * inv_s;
    dst[lane + 160] = v5 * inv_s;
    dst[lane + 192] = v6 * inv_s;
    dst[lane + 224] = v7 * inv_s;
}

// 4.3A Unfused Kernel 2: Top-8 selection reading probs[T, 256] -> DRAM raw_ids/raw_w[T, 8]
__global__ void router_topk8_unfused_kernel(
    const float* __restrict__ probs,
    int* __restrict__ out_ids,
    float* __restrict__ out_raw_w,
    int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (t >= T) return;

    const float* p = probs + static_cast<std::size_t>(t) * 256u;
    float v0 = p[lane + 0];
    float v1 = p[lane + 32];
    float v2 = p[lane + 64];
    float v3 = p[lane + 96];
    float v4 = p[lane + 128];
    float v5 = p[lane + 160];
    float v6 = p[lane + 192];
    float v7 = p[lane + 224];

    int my_id = 0;
    float my_w = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = v0;
        int bi = lane + 0;
        if (better_pair(v1, lane + 32, bv, bi))  { bv = v1; bi = lane + 32; }
        if (better_pair(v2, lane + 64, bv, bi))  { bv = v2; bi = lane + 64; }
        if (better_pair(v3, lane + 96, bv, bi))  { bv = v3; bi = lane + 96; }
        if (better_pair(v4, lane + 128, bv, bi)) { bv = v4; bi = lane + 128; }
        if (better_pair(v5, lane + 160, bv, bi)) { bv = v5; bi = lane + 160; }
        if (better_pair(v6, lane + 192, bv, bi)) { bv = v6; bi = lane + 192; }
        if (better_pair(v7, lane + 224, bv, bi)) { bv = v7; bi = lane + 224; }
        warp_reduce_argmax(bv, bi);
        if (lane == k) {
            my_id = bi;
            my_w = bv;
        }
        if (bi == lane + 0)   v0 = -1.0f;
        if (bi == lane + 32)  v1 = -1.0f;
        if (bi == lane + 64)  v2 = -1.0f;
        if (bi == lane + 96)  v3 = -1.0f;
        if (bi == lane + 128) v4 = -1.0f;
        if (bi == lane + 160) v5 = -1.0f;
        if (bi == lane + 192) v6 = -1.0f;
        if (bi == lane + 224) v7 = -1.0f;
    }
    if (lane < 8) {
        out_ids[static_cast<std::size_t>(t) * 8u + static_cast<std::size_t>(lane)] = my_id;
        out_raw_w[static_cast<std::size_t>(t) * 8u + static_cast<std::size_t>(lane)] = my_w;
    }
}

// 4.3A Unfused Kernel 3: Top-8 Renormalization reading raw_w[T, 8] -> norm_w[T, 8]
__global__ void router_renorm_unfused_kernel(
    const float* __restrict__ raw_w,
    float* __restrict__ norm_w,
    int T) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;

    const float* src = raw_w + static_cast<std::size_t>(t) * 8u;
    float* dst = norm_w + static_cast<std::size_t>(t) * 8u;

    const float w0 = src[0], w1 = src[1], w2 = src[2], w3 = src[3];
    const float w4 = src[4], w5 = src[5], w6 = src[6], w7 = src[7];
    const float s = ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7));
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    dst[0] = (s > 0.0f) ? (w0 * inv) : 0.125f;
    dst[1] = (s > 0.0f) ? (w1 * inv) : 0.125f;
    dst[2] = (s > 0.0f) ? (w2 * inv) : 0.125f;
    dst[3] = (s > 0.0f) ? (w3 * inv) : 0.125f;
    dst[4] = (s > 0.0f) ? (w4 * inv) : 0.125f;
    dst[5] = (s > 0.0f) ? (w5 * inv) : 0.125f;
    dst[6] = (s > 0.0f) ? (w6 * inv) : 0.125f;
    dst[7] = (s > 0.0f) ? (w7 * inv) : 0.125f;
}

// 4.3A Single-Kernel Fused Router (Softmax + Top-8 + Renorm):
//   - 1 warp/token, 0 B SMEM, 0 barriers, 0 B stack, 0 spills!
__global__ void moe_router_topk8_fused_kernel(
    const float* __restrict__ logits,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (t >= T) return;

    warp_softmax_topk8_renorm_256<false>(
        logits + static_cast<std::size_t>(t) * 256u,
        topk_ids + static_cast<std::size_t>(t) * 8u,
        topk_weights + static_cast<std::size_t>(t) * 8u,
        lane);
}

// 4.3B Unfused GEMV helper: W_router[256, 2048] @ x[2048] -> FP32 logits[256]
__global__ void router_gemv_f32_unfused_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W_router,
    float* __restrict__ logits_out) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kVec = 2048 / 8;  // 256
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= 256) return;

    const uint4* x_vec = reinterpret_cast<const uint4*>(x);
    const uint4* w_vec = reinterpret_cast<const uint4*>(W_router) + static_cast<std::size_t>(row) * kVec;
    float acc = 0.0f;
    for (int i = lane; i < kVec; i += 32) {
        acc = fma_bf16x8(w_vec[i], x_vec[i], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        logits_out[row] = acc;
    }
}

// 4.3B (P4 Optimized) Single-Kernel Full Decode Router (GEMV + Softmax + Top-8 + Renorm in 1 Launch):
//   - 64 CTAs x 8 warps (256 thr/CTA) feed ALL 36/36 SMs on RTX 5060 Ti with zero idle SMs!
//   - In-CTA Split-K=2: 2 warps per row burst contiguous 2048 B K-chunks (4-way prefetched uint4 loads)
//     via ld.global.nc.L1::no_allocate.L2::256B on W_router, keeping 4 KB x hot in L1.
//   - Lightweight st.global.cg + atom.release.gpu / ld.acquire.gpu handoff (zero __threadfence()!).
//   - Last CTA runs 8-warp (256-thread) 28-step FastBitonic Top-8 + 8-lane expf Renorm & resets counter=0.
__global__ void moe_router_gemv_topk8_fused_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W_router,
    float* workspace_logits,
    int* workspace_counter,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights) {
    constexpr int kCtas = 64;
    constexpr int kRowsPerCta = 4;
    constexpr int kVec = 2048 / 8;  // 256 uint4s per row

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int r_local = warp_id >> 1;  // 0..3
    const int ks = warp_id & 1;        // 0..1 (contiguous K-halves: [0..127], [128..255])

    __shared__ float s_part[kRowsPerCta][2];
    __shared__ int s_is_last;
    __shared__ std::uint64_t s_top64[64];

    const int row_begin = static_cast<int>(blockIdx.x) * kRowsPerCta;
    const int row = row_begin + r_local;

    const uint4* x_vec = reinterpret_cast<const uint4*>(x);
    const uint4* w_row = reinterpret_cast<const uint4*>(W_router) + static_cast<std::size_t>(row) * kVec;
    const int kb = ks * 128 + lane;

    // Issue all 4 streaming weight loads + 4 L1-cached x loads upfront for max MLP
    const uint4 w0 = ld_global_nc_na_256b_u128(w_row + kb + 0);
    const uint4 w1 = ld_global_nc_na_256b_u128(w_row + kb + 32);
    const uint4 w2 = ld_global_nc_na_256b_u128(w_row + kb + 64);
    const uint4 w3 = ld_global_nc_na_256b_u128(w_row + kb + 96);
    const uint4 x0 = ld_global_nc_u128(x_vec + kb + 0);
    const uint4 x1 = ld_global_nc_u128(x_vec + kb + 32);
    const uint4 x2 = ld_global_nc_u128(x_vec + kb + 64);
    const uint4 x3 = ld_global_nc_u128(x_vec + kb + 96);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    acc0 = fma_bf16x8_dual(w0, x0, acc0, acc1);
    acc0 = fma_bf16x8_dual(w1, x1, acc0, acc1);
    acc0 = fma_bf16x8_dual(w2, x2, acc0, acc1);
    acc0 = fma_bf16x8_dual(w3, x3, acc0, acc1);

    const float partial = warp_reduce_sum(acc0 + acc1);
    if (lane == 0) {
        s_part[r_local][ks] = partial;
    }
    __syncthreads();

    if (warp_id == 0) {
        if (lane < kRowsPerCta) {
            st_global_cg_f32(workspace_logits + row_begin + lane, s_part[lane][0] + s_part[lane][1]);
        }
        __syncwarp();
        if (lane == 0) {
            const int done = atom_add_release_gpu_s32(workspace_counter, 1) + 1;
            if (done == kCtas) {
                (void)ld_acquire_gpu_s32(workspace_counter);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
    }
    __syncthreads();

    if (s_is_last != 0) {
        block8w_fast_bitonic_topk8_256(workspace_logits, topk_ids, topk_weights, warp_id, lane, s_top64);
        if (tid == 0) {
            st_global_cg_s32(workspace_counter, 0);
        }
    }
}

// =============================================================================
// 4.5 — Blackwell sm_120a PDL & Persistent Kernel Exploration
// =============================================================================

// 4.5A Stage 1: RMSNorm(2048) with optional Blackwell PDL
//   - Prefetches gamma before griddepcontrol.wait (when kWaitPrior == true)
//   - Reads producer x via coherent ld.global.cg.v4.u32 AFTER wait (avoids L8 hoisting!)
//   - Triggers dependent Down+SiLU kernel early (only 1 CTA, leaves 35 SMs free for weight staging!)
template <bool kUsePdl, bool kWaitPrior>
__global__ void chain_rmsnorm_kernel(
    const __nv_bfloat16* x_src,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ y_norm,
    float eps) {
    constexpr int kHidden = 2048;
    constexpr int kWarps = 8;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Prefetch read-only gamma before waiting on prior layer's Up+Residual kernel
    const uint4 gv = reinterpret_cast<const uint4*>(gamma)[tid];

    if constexpr (kUsePdl) {
        if constexpr (kWaitPrior) {
            pdl_wait_dependents();
        }
        // Short 1-CTA producer: launch 32-CTA dependent Down kernel onto idle 35 SMs immediately!
        pdl_trigger_dependents();
    }

    const uint4* x_vec = reinterpret_cast<const uint4*>(x_src);
    const uint4 xv = kUsePdl ? ld_global_u128_cg(x_vec + tid) : x_vec[tid];
    const float sq = warp_reduce_sum(sum_sq_bf16x8(xv));

    __shared__ float s_sq[kWarps];
    __shared__ float s_inv;
    if (lane == 0) {
        s_sq[warp_id] = sq;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total += s_sq[w];
        }
        s_inv = rsqrtf(total * (1.0f / static_cast<float>(kHidden)) + eps);
    }
    __syncthreads();

    reinterpret_cast<uint4*>(y_norm)[tid] = scale_bf16x8(xv, gv, s_inv);
}

// 4.5A Stage 2: Down GEMV [256, 2048] + SiLU with optional Blackwell PDL
//   - Prefetches first 2 weight vectors (32 B/lane = 1 KB/warp) BEFORE griddepcontrol.wait!
//   - Optimal policy (kEarlyTrigger == false): triggers Up+Residual AFTER main K-loop.
//   - Anti-pattern   (kEarlyTrigger == true):  triggers at entry (reproduces bandwidth contention!).
template <bool kUsePdl, bool kEarlyTrigger>
__global__ void chain_down_silu_kernel(
    const __nv_bfloat16* x_norm,
    const __nv_bfloat16* __restrict__ W_down,
    __nv_bfloat16* __restrict__ h_mid) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kVec = 2048 / 8;  // 256 uint4s
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= 256) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(W_down) + static_cast<std::size_t>(row) * kVec;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x_norm);

    if constexpr (kUsePdl && kEarlyTrigger) {
        pdl_trigger_dependents();
    }

    // Overlap independent W_down DRAM prefetch with prior RMSNorm kernel!
    const uint4 w_pref0 = w_vec[lane];
    const uint4 w_pref1 = w_vec[lane + 32];

    if constexpr (kUsePdl) {
        pdl_wait_dependents();
    }

    const uint4 x0 = kUsePdl ? ld_global_u128_cg(x_vec + lane)      : x_vec[lane];
    const uint4 x1 = kUsePdl ? ld_global_u128_cg(x_vec + lane + 32) : x_vec[lane + 32];
    float acc = fma_bf16x8(w_pref0, x0, 0.0f);
    acc = fma_bf16x8(w_pref1, x1, acc);

    for (int i = lane + 64; i < kVec; i += 32) {
        const uint4 wv = w_vec[i];
        const uint4 xv = kUsePdl ? ld_global_u128_cg(x_vec + i) : x_vec[i];
        acc = fma_bf16x8(wv, xv, acc);
    }

    if constexpr (kUsePdl && !kEarlyTrigger) {
        // Optimal Blackwell rule: trigger dependents after streaming loop finishes
        pdl_trigger_dependents();
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        h_mid[row] = __float2bfloat16(silu_f32(acc));
    }
}

// 4.5A Stage 3: Up GEMV [2048, 256] + Residual Add with optional Blackwell PDL
//   - K = 256 -> k_vec = 32 -> EVERY lane prefetches its ENTIRE W_up row (1 uint4) BEFORE wait!
template <bool kUsePdl, bool kEarlyTrigger, bool kTriggerNext>
__global__ void chain_up_residual_kernel(
    const __nv_bfloat16* h_mid,
    const __nv_bfloat16* __restrict__ W_up,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* x_out) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kVec = 256 / 8;  // 32 uint4s = exactly 1 uint4 per lane!
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= 2048) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(W_up) + static_cast<std::size_t>(row) * kVec;
    const uint4* h_vec = reinterpret_cast<const uint4*>(h_mid);

    if constexpr (kUsePdl && kEarlyTrigger && kTriggerNext) {
        pdl_trigger_dependents();
    }

    // Entire W_up weight row fetched BEFORE griddepcontrol.wait!
    const uint4 wv = w_vec[lane];

    if constexpr (kUsePdl) {
        pdl_wait_dependents();
    }

    const uint4 hv = kUsePdl ? ld_global_u128_cg(h_vec + lane) : h_vec[lane];
    float acc = fma_bf16x8(wv, hv, 0.0f);

    if constexpr (kUsePdl && !kEarlyTrigger && kTriggerNext) {
        pdl_trigger_dependents();
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const __nv_bfloat16 r_bf = kUsePdl ? ld_global_bf16_cg(res_in + row) : res_in[row];
        x_out[row] = __float2bfloat16(acc + __bfloat162float(r_bf));
    }
}

// 4.5B-1: Persistent Cooperative Multi-Layer Kernel
//   1 SINGLE launch resident across RTX 5060 Ti's 36 SMs, running ALL num_layers with
//   hardware grid.sync() between stages (zero inter-kernel launch bubbles!).
__global__ void chain_residual_persistent_coop_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const ChainLayerWeights* __restrict__ d_layers,
    int num_layers,
    __nv_bfloat16* x_buf,
    __nv_bfloat16* ws_norm,
    __nv_bfloat16* ws_mid,
    float eps) {
    constexpr int kHidden = 2048;
    constexpr int kRank = 256;
    constexpr int kWarpsPerBlock = 8;
    constexpr int kHiddenVec = kHidden / 8;  // 256
    constexpr int kRankVec = kRank / 8;      // 32

    cg::grid_group grid = cg::this_grid();
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = blockIdx.x * kWarpsPerBlock + warp_id;
    const int total_warps = gridDim.x * kWarpsPerBlock;

    __shared__ float s_sq[kWarpsPerBlock];
    __shared__ float s_inv;

    for (int l = 0; l < num_layers; ++l) {
        const ChainLayerWeights lw = d_layers[l];
        const __nv_bfloat16* src_x = (l == 0) ? x_in : x_buf;

        // Stage 1: RMSNorm(2048) on CTA 0
        if (blockIdx.x == 0) {
            const uint4* src_vec = reinterpret_cast<const uint4*>(src_x);
            const uint4* g_vec = reinterpret_cast<const uint4*>(lw.gamma);
            const uint4 xv = (l == 0) ? src_vec[tid] : ld_global_u128_cg(src_vec + tid);
            const float sq = warp_reduce_sum(sum_sq_bf16x8(xv));
            if (lane == 0) s_sq[warp_id] = sq;
            __syncthreads();
            if (tid == 0) {
                float total = 0.0f;
                #pragma unroll
                for (int w = 0; w < kWarpsPerBlock; ++w) total += s_sq[w];
                s_inv = rsqrtf(total * (1.0f / static_cast<float>(kHidden)) + eps);
            }
            __syncthreads();
            reinterpret_cast<uint4*>(ws_norm)[tid] = scale_bf16x8(xv, g_vec[tid], s_inv);
        }
        grid.sync();

        // Stage 2: Down [256, 2048] + SiLU across all resident warps
        const uint4* norm_vec = reinterpret_cast<const uint4*>(ws_norm);
        for (int r = global_warp; r < kRank; r += total_warps) {
            const uint4* w_vec =
                reinterpret_cast<const uint4*>(lw.W_down) + static_cast<std::size_t>(r) * kHiddenVec;
            float acc = 0.0f;
            for (int i = lane; i < kHiddenVec; i += 32) {
                acc = fma_bf16x8(w_vec[i], ld_global_u128_cg(norm_vec + i), acc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                ws_mid[r] = __float2bfloat16(silu_f32(acc));
            }
        }
        grid.sync();

        // Stage 3: Up [2048, 256] + Residual across all resident warps
        const uint4* mid_vec = reinterpret_cast<const uint4*>(ws_mid);
        const uint4 hv = ld_global_u128_cg(mid_vec + lane);  // K=256 -> 1 uint4/lane, reused across all rows!
        for (int r = global_warp; r < kHidden; r += total_warps) {
            const uint4* w_vec =
                reinterpret_cast<const uint4*>(lw.W_up) + static_cast<std::size_t>(r) * kRankVec;
            float acc = fma_bf16x8(w_vec[lane], hv, 0.0f);
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                const __nv_bfloat16 r_bf = (l == 0) ? x_in[r] : ld_global_bf16_cg(x_buf + r);
                x_buf[r] = __float2bfloat16(acc + __bfloat162float(r_bf));
            }
        }
        grid.sync();
    }
}

// 4.5B-2: Non-Cooperative Persistent Cross-Wave Kernel (always works without cooperativeLaunch!)
//   Fixed 72 CTAs (2 CTAs/SM on 36-SM RTX 5060 Ti) loop persistently across all B*N rows of
//   MoE Gate&Up + SwiGLU, eliminating B-1 sequential launch gaps and cross-expert tail waves.
template <int kWarpsPerBlock>
__global__ void moe_gate_up_swiglu_persistent_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W_gate,
    const __nv_bfloat16* __restrict__ W_up,
    const float* __restrict__ scale_gate,
    const float* __restrict__ bias_gate,
    const float* __restrict__ scale_up,
    const float* __restrict__ bias_up,
    __nv_bfloat16* __restrict__ y,
    int B,
    int N,
    int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_warp = blockIdx.x * kWarpsPerBlock + warp_id;
    const int total_warps = gridDim.x * kWarpsPerBlock;
    const int total_rows = B * N;
    const int k_vec = K >> 3;

    for (int flat_row = global_warp; flat_row < total_rows; flat_row += total_warps) {
        const int b = flat_row / N;
        const std::size_t row_off = static_cast<std::size_t>(flat_row) * static_cast<std::size_t>(K);

        const uint4* x_vec = reinterpret_cast<const uint4*>(
            x + static_cast<std::size_t>(b) * static_cast<std::size_t>(K));
        const uint4* wg_vec = reinterpret_cast<const uint4*>(W_gate + row_off);
        const uint4* wu_vec = reinterpret_cast<const uint4*>(W_up + row_off);

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int i = lane; i < k_vec; i += 32) {
            const uint4 xv = x_vec[i];
            acc_g = fma_bf16x8(wg_vec[i], xv, acc_g);
            acc_u = fma_bf16x8(wu_vec[i], xv, acc_u);
        }
        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);

        if (lane == 0) {
            const float g = fmaf(acc_g, scale_gate[flat_row], bias_gate[flat_row]);
            const float u = fmaf(acc_u, scale_up[flat_row], bias_up[flat_row]);
            y[flat_row] = __float2bfloat16(silu_f32(g) * u);
        }
    }
}

// =============================================================================
// Host Launch Wrappers (STRICTLY ZERO dynamic allocation / cudaMemset!)
// =============================================================================

void rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    __nv_bfloat16* y,
    int T,
    int H,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    if (H == 2048) {
        rmsnorm_bf16_2048_kernel<<<T, 256, 0, stream>>>(x, gamma, y, eps);
    } else {
        rmsnorm_bf16_generic_kernel<<<T, 256, 0, stream>>>(x, gamma, y, H, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void hc_residual_inject_bf16(
    __nv_bfloat16* R,
    const __nv_bfloat16* y,
    const float* inject,
    int T,
    int H,
    cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    hc_residual_inject_bf16_kernel<<<T, 256, 0, stream>>>(R, y, inject, H);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t hc_rmsnorm_mix_unfused_workspace_bytes(int T, int H) {
    if (T <= 0 || H <= 0) return 0;
    return static_cast<std::size_t>(T) * 4u * static_cast<std::size_t>(H) * sizeof(__nv_bfloat16);
}

void hc_rmsnorm_mix_unfused(
    const __nv_bfloat16* R_in,
    const __nv_bfloat16* gamma,
    const float* H_res,
    const float* H_pre,
    __nv_bfloat16* R_out,
    __nv_bfloat16* x_out,
    __nv_bfloat16* workspace_Rn,
    int T,
    int H,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    const dim3 norm_grid(static_cast<unsigned int>(T), 4u, 1u);
    hc_rmsnorm_4stream_unfused_kernel<<<norm_grid, 256, 0, stream>>>(R_in, gamma, workspace_Rn, H, eps);
    hc_mix_res_unfused_kernel<<<T, 256, 0, stream>>>(workspace_Rn, H_res, R_out, H);
    hc_collapse_pre_unfused_kernel<<<T, 256, 0, stream>>>(workspace_Rn, H_pre, x_out, H);
    CUDA_CHECK(cudaGetLastError());
}

void hc_rmsnorm_mix_fused(
    const __nv_bfloat16* R_in,
    const __nv_bfloat16* gamma,
    const float* H_res,
    const float* H_pre,
    __nv_bfloat16* R_out,
    __nv_bfloat16* x_out,
    int T,
    int H,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    if (H == 2048) {
        hc_rmsnorm_mix_fused_2048_kernel<<<T, 256, 0, stream>>>(
            R_in, gamma, H_res, H_pre, R_out, x_out, eps);
    } else {
        hc_rmsnorm_mix_fused_generic_kernel<<<T, 256, 0, stream>>>(
            R_in, gamma, H_res, H_pre, R_out, x_out, H, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void hc_inject_rmsnorm_mix_fused(
    const __nv_bfloat16* R_in,
    const __nv_bfloat16* branch_out,
    const float* H_post_prev,
    const __nv_bfloat16* gamma_next,
    const float* H_res_next,
    const float* H_pre_next,
    __nv_bfloat16* R_out,
    __nv_bfloat16* x_branch_next,
    int T,
    int H,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    if (H == 2048) {
        hc_inject_rmsnorm_mix_fused_2048_kernel<<<T, 256, 0, stream>>>(
            R_in, branch_out, H_post_prev, gamma_next, H_res_next, H_pre_next,
            R_out, x_branch_next, eps);
    } else {
        hc_inject_rmsnorm_mix_fused_generic_kernel<<<T, 256, 0, stream>>>(
            R_in, branch_out, H_post_prev, gamma_next, H_res_next, H_pre_next,
            R_out, x_branch_next, H, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void hc_lowrank_pipeline_unfused(
    const __nv_bfloat16* R_in,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* W_down,
    const __nv_bfloat16* W_gate,
    __nv_bfloat16* R_out,
    __nv_bfloat16* x_out,
    const HcLowrankWorkspace& ws,
    float eps,
    cudaStream_t stream) {
    // 6 separate kernels spilling Rn[8192], z[256], m[256], H_res[16], H_pre[4] to DRAM
    const dim3 norm_grid(1u, 4u, 1u);
    hc_rmsnorm_4stream_unfused_kernel<<<norm_grid, 256, 0, stream>>>(R_in, gamma, ws.Rn, 2048, eps);
    hc_down_gemv_unfused_kernel<<<64, 128, 0, stream>>>(ws.Rn, W_down, ws.z);
    hc_silu_div4_unfused_kernel<<<1, 256, 0, stream>>>(ws.z, ws.m);
    hc_gate_up_unfused_kernel<<<20, 32, 0, stream>>>(ws.m, W_gate, ws.H_res, ws.H_pre);
    hc_mix_res_unfused_kernel<<<1, 256, 0, stream>>>(ws.Rn, ws.H_res, R_out, 2048);
    hc_collapse_pre_unfused_kernel<<<1, 256, 0, stream>>>(ws.Rn, ws.H_pre, x_out, 2048);
    CUDA_CHECK(cudaGetLastError());
}

void hc_lowrank_pipeline_fused(
    const __nv_bfloat16* R_in,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* W_down,
    const __nv_bfloat16* W_gate,
    __nv_bfloat16* R_out,
    __nv_bfloat16* x_out,
    const HcLowrankWorkspace& ws,
    float eps,
    cudaStream_t stream) {
    // 2 vertically fused kernels: zero Rn[8192], zero z[256], zero H_res/H_pre written to DRAM
    hc_lowrank_norm_down_silu_fused_kernel<<<32, 256, 0, stream>>>(
        R_in, gamma, W_down, ws.m, ws.inv_rms, eps);
    hc_lowrank_up_mix_fused_kernel<<<1, 256, 0, stream>>>(
        R_in, gamma, W_gate, ws.m, ws.inv_rms, R_out, x_out);
    CUDA_CHECK(cudaGetLastError());
}

void moe_gate_up_swiglu_unfused(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W_gate,
    const __nv_bfloat16* W_up,
    const float* scale_gate,
    const float* bias_gate,
    const float* scale_up,
    const float* bias_up,
    __nv_bfloat16* workspace_gate,
    __nv_bfloat16* workspace_up,
    __nv_bfloat16* y,
    int B,
    int N,
    int K,
    cudaStream_t stream) {
    if (B <= 0 || N <= 0 || K <= 0) return;
    constexpr int kWarps = 2;
    const dim3 grid(static_cast<unsigned int>(qwen4::div_up(N, kWarps)),
                    static_cast<unsigned int>(B),
                    1u);
    batched_gemv_bf16_plain_kernel<kWarps><<<grid, kWarps * 32, 0, stream>>>(x, W_gate, workspace_gate, N, K);
    batched_gemv_bf16_plain_kernel<kWarps><<<grid, kWarps * 32, 0, stream>>>(x, W_up, workspace_up, N, K);
    const int total = B * N;
    const int ep_blocks = qwen4::div_up(total, 256);
    bias_scale_swiglu_unfused_kernel<<<ep_blocks, 256, 0, stream>>>(
        workspace_gate, workspace_up, scale_gate, bias_gate, scale_up, bias_up, y, total);
    CUDA_CHECK(cudaGetLastError());
}

void moe_gate_up_swiglu_fused(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W_gate,
    const __nv_bfloat16* W_up,
    const float* scale_gate,
    const float* bias_gate,
    const float* scale_up,
    const float* bias_up,
    __nv_bfloat16* y,
    int B,
    int N,
    int K,
    cudaStream_t stream) {
    if (B <= 0 || N <= 0 || K <= 0) return;
    constexpr int kWarps = 2;
    const dim3 grid(static_cast<unsigned int>(qwen4::div_up(N, kWarps)),
                    static_cast<unsigned int>(B),
                    1u);
    moe_gate_up_swiglu_fused_kernel<kWarps><<<grid, kWarps * 32, 0, stream>>>(
        x, W_gate, W_up, scale_gate, bias_gate, scale_up, bias_up, y, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void moe_down_residual_unfused(
    const __nv_bfloat16* h,
    const __nv_bfloat16* W_down,
    const float* scale,
    const float* bias,
    const __nv_bfloat16* residual,
    float alpha,
    __nv_bfloat16* workspace_y,
    __nv_bfloat16* y_out,
    int B,
    int N,
    int K,
    cudaStream_t stream) {
    if (B <= 0 || N <= 0 || K <= 0) return;
    constexpr int kWarps = 2;
    const dim3 grid(static_cast<unsigned int>(qwen4::div_up(N, kWarps)),
                    static_cast<unsigned int>(B),
                    1u);
    batched_gemv_bf16_plain_kernel<kWarps><<<grid, kWarps * 32, 0, stream>>>(h, W_down, workspace_y, N, K);
    const int total = B * N;
    const int ep_blocks = qwen4::div_up(total, 256);
    scale_bias_residual_unfused_kernel<<<ep_blocks, 256, 0, stream>>>(
        workspace_y, scale, bias, residual, alpha, y_out, total);
    CUDA_CHECK(cudaGetLastError());
}

void moe_down_residual_fused(
    const __nv_bfloat16* h,
    const __nv_bfloat16* W_down,
    const float* scale,
    const float* bias,
    const __nv_bfloat16* residual,
    float alpha,
    __nv_bfloat16* y_out,
    int B,
    int N,
    int K,
    cudaStream_t stream) {
    if (B <= 0 || N <= 0 || K <= 0) return;
    constexpr int kWarps = 2;
    const dim3 grid(static_cast<unsigned int>(qwen4::div_up(N, kWarps)),
                    static_cast<unsigned int>(B),
                    1u);
    moe_down_residual_fused_kernel<kWarps><<<grid, kWarps * 32, 0, stream>>>(
        h, W_down, scale, bias, residual, alpha, y_out, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void moe_router_topk8_unfused(
    const float* logits,
    float* workspace_probs,
    float* workspace_raw_w,
    int* topk_ids,
    float* topk_weights,
    int T,
    cudaStream_t stream) {
    if (T <= 0) return;
    const int warps_per_blk = (T == 1) ? 1 : 8;
    const int blocks = qwen4::div_up(T, warps_per_blk);
    router_softmax_unfused_kernel<<<blocks, warps_per_blk * 32, 0, stream>>>(logits, workspace_probs, T);
    router_topk8_unfused_kernel<<<blocks, warps_per_blk * 32, 0, stream>>>(
        workspace_probs, topk_ids, workspace_raw_w, T);
    const int rn_blocks = qwen4::div_up(T, 128);
    router_renorm_unfused_kernel<<<rn_blocks, 128, 0, stream>>>(workspace_raw_w, topk_weights, T);
    CUDA_CHECK(cudaGetLastError());
}

void moe_router_topk8_fused(
    const float* logits,
    int* topk_ids,
    float* topk_weights,
    int T,
    cudaStream_t stream) {
    if (T <= 0) return;
    const int warps_per_blk = (T == 1) ? 1 : 8;
    const int blocks = qwen4::div_up(T, warps_per_blk);
    moe_router_topk8_fused_kernel<<<blocks, warps_per_blk * 32, 0, stream>>>(
        logits, topk_ids, topk_weights, T);
    CUDA_CHECK(cudaGetLastError());
}

void moe_router_gemv_topk8_unfused(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W_router,
    float* workspace_logits,
    float* workspace_probs,
    float* workspace_raw_w,
    int* topk_ids,
    float* topk_weights,
    cudaStream_t stream) {
    router_gemv_f32_unfused_kernel<<<32, 256, 0, stream>>>(x, W_router, workspace_logits);
    router_softmax_unfused_kernel<<<1, 32, 0, stream>>>(workspace_logits, workspace_probs, 1);
    router_topk8_unfused_kernel<<<1, 32, 0, stream>>>(workspace_probs, topk_ids, workspace_raw_w, 1);
    router_renorm_unfused_kernel<<<1, 32, 0, stream>>>(workspace_raw_w, topk_weights, 1);
    CUDA_CHECK(cudaGetLastError());
}

void moe_router_gemv_topk8_fused(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W_router,
    float* workspace_logits,
    int* workspace_counter,
    int* topk_ids,
    float* topk_weights,
    cudaStream_t stream) {
    moe_router_gemv_topk8_fused_kernel<<<64, 256, 0, stream>>>(
        x, W_router, workspace_logits, workspace_counter, topk_ids, topk_weights);
    CUDA_CHECK(cudaGetLastError());
}

void chain_residual_sequential(
    const __nv_bfloat16* x_in,
    const ChainLayerWeights* layers,
    int num_layers,
    __nv_bfloat16* x_buf,
    __nv_bfloat16* ws_norm,
    __nv_bfloat16* ws_mid,
    float eps,
    cudaStream_t stream) {
    for (int l = 0; l < num_layers; ++l) {
        const __nv_bfloat16* src_x = (l == 0) ? x_in : x_buf;
        chain_rmsnorm_kernel<false, false><<<1, 256, 0, stream>>>(src_x, layers[l].gamma, ws_norm, eps);
        chain_down_silu_kernel<false, false><<<32, 256, 0, stream>>>(ws_norm, layers[l].W_down, ws_mid);
        chain_up_residual_kernel<false, false, false><<<256, 256, 0, stream>>>(
            ws_mid, layers[l].W_up, src_x, x_buf);
    }
    CUDA_CHECK(cudaGetLastError());
}

cudaError_t chain_residual_pdl(
    const __nv_bfloat16* x_in,
    const ChainLayerWeights* layers,
    int num_layers,
    __nv_bfloat16* x_buf,
    __nv_bfloat16* ws_norm,
    __nv_bfloat16* ws_mid,
    bool early_streaming_trigger,
    float eps,
    cudaStream_t stream) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg_norm{};
    cfg_norm.gridDim = dim3(1u, 1u, 1u);
    cfg_norm.blockDim = dim3(256u, 1u, 1u);
    cfg_norm.dynamicSmemBytes = 0;
    cfg_norm.stream = stream;
    cfg_norm.attrs = &attr;
    cfg_norm.numAttrs = 1;

    cudaLaunchConfig_t cfg_down = cfg_norm;
    cfg_down.gridDim = dim3(32u, 1u, 1u);

    cudaLaunchConfig_t cfg_up = cfg_norm;
    cfg_up.gridDim = dim3(256u, 1u, 1u);

    for (int l = 0; l < num_layers; ++l) {
        const __nv_bfloat16* src_x = (l == 0) ? x_in : x_buf;
        const bool has_next = (l + 1 < num_layers);
        cudaError_t st = cudaSuccess;

        if (l == 0) {
            // First kernel has no prior dependent grid to wait on
            cudaLaunchConfig_t cfg_first = cfg_norm;
            cfg_first.attrs = nullptr;
            cfg_first.numAttrs = 0;
            st = cudaLaunchKernelEx(&cfg_first, chain_rmsnorm_kernel<true, false>,
                                    src_x, layers[l].gamma, ws_norm, eps);
        } else {
            st = cudaLaunchKernelEx(&cfg_norm, chain_rmsnorm_kernel<true, true>,
                                    src_x, layers[l].gamma, ws_norm, eps);
        }
        if (st != cudaSuccess) return st;

        if (early_streaming_trigger) {
            st = cudaLaunchKernelEx(&cfg_down, chain_down_silu_kernel<true, true>,
                                    ws_norm, layers[l].W_down, ws_mid);
        } else {
            st = cudaLaunchKernelEx(&cfg_down, chain_down_silu_kernel<true, false>,
                                    ws_norm, layers[l].W_down, ws_mid);
        }
        if (st != cudaSuccess) return st;

        if (early_streaming_trigger) {
            if (has_next) {
                st = cudaLaunchKernelEx(&cfg_up, chain_up_residual_kernel<true, true, true>,
                                        ws_mid, layers[l].W_up, src_x, x_buf);
            } else {
                st = cudaLaunchKernelEx(&cfg_up, chain_up_residual_kernel<true, true, false>,
                                        ws_mid, layers[l].W_up, src_x, x_buf);
            }
        } else {
            if (has_next) {
                st = cudaLaunchKernelEx(&cfg_up, chain_up_residual_kernel<true, false, true>,
                                        ws_mid, layers[l].W_up, src_x, x_buf);
            } else {
                st = cudaLaunchKernelEx(&cfg_up, chain_up_residual_kernel<true, false, false>,
                                        ws_mid, layers[l].W_up, src_x, x_buf);
            }
        }
        if (st != cudaSuccess) return st;
    }
    return cudaGetLastError();
}

bool persistent_cooperative_supported(int* out_max_ctas) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int coop = 0;
    if (cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess || coop == 0) {
        if (out_max_ctas != nullptr) *out_max_ctas = 0;
        return false;
    }
    int sm_count = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
    int max_blks_per_sm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blks_per_sm, chain_residual_persistent_coop_kernel, 256, 0) != cudaSuccess ||
        max_blks_per_sm <= 0) {
        if (out_max_ctas != nullptr) *out_max_ctas = 0;
        return false;
    }
    if (out_max_ctas != nullptr) {
        *out_max_ctas = max_blks_per_sm * sm_count;
    }
    return true;
}

cudaError_t chain_residual_persistent_coop(
    const __nv_bfloat16* x_in,
    const ChainLayerWeights* d_layers,
    int num_layers,
    __nv_bfloat16* x_buf,
    __nv_bfloat16* ws_norm,
    __nv_bfloat16* ws_mid,
    float eps,
    cudaStream_t stream) {
    int max_ctas = 0;
    if (!persistent_cooperative_supported(&max_ctas) || max_ctas <= 0) {
        return cudaErrorNotSupported;
    }
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    int sm_count = qwen4::hw::kSmCount;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));

    // Cap at 2 CTAs/SM (72 CTAs = 576 warps on RTX 5060 Ti) for low grid.sync() cost + full BW hiding
    int num_ctas = sm_count * 2;
    if (num_ctas > max_ctas) {
        num_ctas = max_ctas;
    }

    void* args[] = {
        &x_in,
        &d_layers,
        &num_layers,
        &x_buf,
        &ws_norm,
        &ws_mid,
        &eps,
    };
    return cudaLaunchCooperativeKernel(
        chain_residual_persistent_coop_kernel,
        dim3(static_cast<unsigned int>(num_ctas), 1u, 1u),
        dim3(256u, 1u, 1u),
        args,
        0,
        stream);
}

void moe_gate_up_swiglu_persistent(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W_gate,
    const __nv_bfloat16* W_up,
    const float* scale_gate,
    const float* bias_gate,
    const float* scale_up,
    const float* bias_up,
    __nv_bfloat16* y,
    int B,
    int N,
    int K,
    cudaStream_t stream) {
    if (B <= 0 || N <= 0 || K <= 0) return;
    constexpr int kWarpsPerBlock = 4;  // 128 threads/CTA
    // Fixed resident grid: 2 CTAs/SM x 36 SMs = 72 CTAs (288 persistent warps)
    constexpr int kResidentCtas = qwen4::hw::kSmCount * 2;
    moe_gate_up_swiglu_persistent_kernel<kWarpsPerBlock><<<kResidentCtas, kWarpsPerBlock * 32, 0, stream>>>(
        x, W_gate, W_up, scale_gate, bias_gate, scale_up, bias_up, y, B, N, K);
    CUDA_CHECK(cudaGetLastError());
}
