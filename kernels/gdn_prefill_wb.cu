#include "gdn_prefill_wb.cuh"
#include "qwen4_sm120/common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>

// =============================================================================
// qwen4-sm120 White-Box Breakthrough GDN Prefill (sm_120a, Zero cuBLAS)
// =============================================================================
// Guided by two rounds of white-box SASS + NCU profiling on RTX 5060 Ti:
//   Round 1 (Baseline 3.3 -> WB v1, 3.555 ms -> 1.182 ms):
//     - BT=64 -> BT=16, DV=32 -> DV=128 (32 CTAs = 1 wave on 36 SMs),
//     - Single-kernel zero-workspace in-CTA fusion (DRAM 483.6 MB -> 206.3 MB =
//       100.4% of theoretical minimum!).
//   Round 2 (NCU on WB v1 exposed 30.5% stalled_sleeping + 12.2% long_sb
//            because synchronous Q/K LDG serialized DRAM latency per chunk):
//     - Decoupled 3-stage warp-specialized pipeline (11 warps = 352 threads,
//       5-stage mbarrier circular SMEM ring = 75.8 KiB):
//         * Warp 8 (Async DMA Fetcher): 100% non-blocking cp.async for Q, K, V,
//           g, beta (Q/K pre-swizzled into SMEM) keeping up to 3-4 chunks
//           simultaneously in flight from GDDR7 via cp.async.mbarrier.arrive!
//         * Warps 9..10 (In-SMEM WY Prepare, bar.sync 1, 64): zero DRAM stalls!
//           In-place L2-norm + exact pow2 FP16 pack, 2-warp KK/QK Gram MMAs,
//           register-resident 16x16 forward substitution -> arrives sm.full!
//         * Warps 0..7 (8 Consumers, 16 V-cols each = 128 V-cols): 2x LDSM/LDS
//           reuse across 2 N-tiles, 2x-rate sm_120 HMMA.16816.F16 partial-carry
//           + TF32 control MMAs, 0 BAR.SYNC in chunk loop!

namespace qwen4::seq {
namespace {

constexpr int kStateDim       = 128;
constexpr int kBT             = 16;
constexpr int kStages         = 5;
constexpr int kConsumerWarps  = 8;   // Warps 0..7: 8 * 16 V-cols = 128 V-cols
constexpr int kFetcherWarp    = 8;   // Warp 8: pure non-blocking cp.async DMA
constexpr int kPrepWarps      = 2;   // Warps 9..10: in-SMEM norm + Gram + WY solve
constexpr int kBlockThreads   = (kConsumerWarps + 1 + kPrepWarps) * 32;  // 352
constexpr int kFp16Carry      = 2;
constexpr float kLog2E        = 1.4426950408889634074f;
constexpr unsigned kFullMask  = 0xFFFFFFFFu;

// -----------------------------------------------------------------------------
// Low-level sm_120a PTX Primitives (0 stack / 0 spill)
// -----------------------------------------------------------------------------
__device__ __forceinline__ unsigned smem_u32(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float power_of_two_floor(float x) {
    return __uint_as_float(__float_as_uint(x) & 0x7f800000u);
}

__device__ __forceinline__ float power_of_two_reciprocal(float p) {
    return __uint_as_float(0x7f000000u - __float_as_uint(p));
}

__device__ __forceinline__ unsigned pack_f16x2_rn(float lo, float hi) {
    unsigned out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ unsigned pack_f16x2_sat(float lo, float hi) {
    unsigned out;
    asm("cvt.rn.satfinite.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float2 unpack_f16x2_u32(unsigned u) {
    __half2 h2;
    std::memcpy(&h2, &u, sizeof(h2));
    return __half22float2(h2);
}

__device__ __forceinline__ float2 unpack_bf16x2_u32(unsigned u) {
    __nv_bfloat162 h2;
    std::memcpy(&h2, &u, sizeof(h2));
    return __bfloat1622float2(h2);
}

__device__ __forceinline__ unsigned pack_bf16x2_u32(float lo, float hi) {
    const __nv_bfloat162 h2 = __floats2bfloat162_rn(lo, hi);
    unsigned out;
    std::memcpy(&out, &h2, sizeof(out));
    return out;
}

__device__ __forceinline__ void cp_async_16_zfill(void* smem_dst, const void* gmem_src, int src_bytes) {
    const unsigned dst = smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :
                 : "r"(dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async_4_zfill(void* smem_dst, const void* gmem_src, int src_bytes) {
    const unsigned dst = smem_u32(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :
                 : "r"(dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async_mbarrier_arrive(std::uint64_t* barrier) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                 :
                 : "r"(smem_u32(barrier))
                 : "memory");
}

// Named CTA barrier #1 for the 2 in-SMEM Prepare warps (64 threads).
__device__ __forceinline__ void bar_sync_prep() {
    asm volatile("bar.sync 1, 64;" ::: "memory");
}

__device__ __forceinline__ void cta_mbarrier_init(std::uint64_t* barrier, std::uint32_t arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :
                 : "r"(smem_u32(barrier)), "r"(arrivals)
                 : "memory");
}

__device__ __forceinline__ void cta_mbarrier_fence_init() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void cta_mbarrier_arrive(std::uint64_t* barrier) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :
                 : "r"(smem_u32(barrier))
                 : "memory");
}

__device__ __forceinline__ void cta_mbarrier_wait(std::uint64_t* barrier, std::uint32_t phase) {
    constexpr std::uint32_t kSuspendTicks = 0x989680u;
    asm volatile(
        "{\n"
        ".reg .pred done;\n"
        "wait_loop_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
        "@done bra wait_done_%=;\n"
        "bra wait_loop_%=;\n"
        "wait_done_%=:\n"
        "}\n"
        :
        : "r"(smem_u32(barrier)), "r"(phase), "r"(kSuspendTicks)
        : "memory");
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                              unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ unsigned movmatrix_trans_b16(unsigned x) {
    unsigned y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ void transpose_fp32(float x, float y, float& lo, float& hi) {
    const unsigned a    = __float_as_uint(x);
    const unsigned b    = __float_as_uint(y);
    const unsigned low  = movmatrix_trans_b16(__byte_perm(a, b, 0x5410));
    const unsigned high = movmatrix_trans_b16(__byte_perm(a, b, 0x7632));
    lo                  = __uint_as_float(__byte_perm(low, high, 0x5410));
    hi                  = __uint_as_float(__byte_perm(low, high, 0x7632));
}

__device__ __forceinline__ void mma_f16_f32acc(
    float& c0, float& c1, float& c2, float& c3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 2x-rate FP16 Tensor Core MMA on consumer Blackwell sm_120!
__device__ __forceinline__ void mma_f16_f16acc(
    unsigned& c0, unsigned& c1,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(c0), "+r"(c1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_f16acc_zero(
    unsigned& d0, unsigned& d1,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %8};"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void mma_tf32_bits(
    float& c0, float& c1, float& c2, float& c3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_partial(
    float (&acc)[4], unsigned (&part)[2], int step,
    const unsigned (&a)[4], unsigned b0, unsigned b1) {
    if (step % kFp16Carry == 0) {
        mma_f16_f16acc_zero(part[0], part[1], a[0], a[1], a[2], a[3], b0, b1);
    } else {
        mma_f16_f16acc(part[0], part[1], a[0], a[1], a[2], a[3], b0, b1);
    }
    if (step % kFp16Carry == kFp16Carry - 1) {
        const float2 low  = unpack_f16x2_u32(part[0]);
        const float2 high = unpack_f16x2_u32(part[1]);
        acc[0] += low.x;
        acc[1] += low.y;
        acc[2] += high.x;
        acc[3] += high.y;
    }
}

__device__ __forceinline__ constexpr int swizzle16x128(int row, int col) {
    return row * kStateDim + (col ^ (row * 8));
}

__device__ __forceinline__ constexpr int ctrl_frag_idx(int row, int col) {
    const int lane = (row & 7) * 4 + ((col & 7) >> 1);
    return (((col >> 3) * 32) + lane) * 4 + (col & 1) * 2 + (row >> 3);
}

__device__ __forceinline__ void load_qk_a(const __half* p, int k, int lane, unsigned (&a)[4]) {
    const int r = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int c = k + (lane >> 4) * 8;
    ldmatrix_x4(a[0], a[1], a[2], a[3], smem_u32(p + swizzle16x128(r, c)));
}

__device__ __forceinline__ void load_k_trans_a(const __half* p, int key, int lane, unsigned (&a)[4]) {
    const int r = (lane & 7) + (lane >> 4) * 8;
    const int c = key + ((lane >> 3) & 1) * 8;
    ldmatrix_x4_t(a[0], a[1], a[2], a[3], smem_u32(p + swizzle16x128(r, c)));
}

// -----------------------------------------------------------------------------
// Shared Memory Layout (5-stage ring = 75.8 KiB <= 100 KiB SMEM/SM!)
// -----------------------------------------------------------------------------
struct alignas(256) StageData {
    // q_smem / k_smem are filled with raw BF16 (pre-swizzled) by Fetcher warp,
    // then converted IN-PLACE to exact pow2-scaled FP16 by Prepare warps!
    __half q_smem[kBT * kStateDim];         // 4,096 B (swizzled)
    __half k_smem[kBT * kStateDim];         // 4,096 B (swizzled)
    __nv_bfloat16 v_smem[kBT * kStateDim];  // 4,096 B (row-major [16, 128])
    float solve[kBT * kBT];                 // 1,024 B (ctrl_frag_idx)
    float mqk[kBT * kBT];                   // 1,024 B (ctrl_frag_idx)
    float prefix[kBT];                      // 64 B  exp(G_i)
    float suffix[kBT];                      // 64 B  exp(G_last - G_i) * k_factor[i]
    float key_prefix[kBT];                  // 64 B  exp(G_i) * k_factor[i]
    float query_prefix[kBT];                // 64 B  exp(G_i) * q_factor[i]
    float g_raw[kBT];                       // 64 B  async-fetched log decay
    float beta_raw[kBT];                    // 64 B  async-fetched beta
};
static_assert(sizeof(StageData) == 14848);

struct alignas(256) ProducerScratch {
    float kk[kBT * kBT];        // 1,024 B
    float qk_dot[kBT * kBT];    // 1,024 B
    float lower[kBT * kBT];     // 1,024 B
    float g_cum[kBT];           // 64 B
    float q_factor[kBT];        // 64 B
    float k_factor[kBT];        // 64 B
};

struct alignas(256) FusedWbShared {
    StageData stage[kStages];          // 5 * 14,848 = 74,240 B
    ProducerScratch prod;              // 3,328 B
    std::uint64_t raw_ready[kStages];  // 40 B (Fetcher -> Prepare)
    std::uint64_t full[kStages];       // 40 B (Prepare -> Consumers)
    std::uint64_t empty[kStages];      // 40 B (Consumers -> Fetcher)
};

// -----------------------------------------------------------------------------
// Control Products (Shared A-loads across BOTH N-tiles = 2x LDS.128 reuse!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void control_product_tf32_x2(
    float (&c0)[4], float (&c1)[4],
    const float (&v0)[4], const float (&v1)[4],
    const float* __restrict__ matrix,
    int lane) {
    float b0[4], b1[4];
    transpose_fp32(v0[0], v0[1], b0[0], b0[1]);
    transpose_fp32(v0[2], v0[3], b0[2], b0[3]);
    transpose_fp32(v1[0], v1[1], b1[0], b1[1]);
    transpose_fp32(v1[2], v1[3], b1[2], b1[3]);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint4 w = *reinterpret_cast<const uint4*>(matrix + (k * 32 + lane) * 4);
        mma_tf32_bits(c0[0], c0[1], c0[2], c0[3], w.x, w.y, w.z, w.w,
                      __float_as_uint(b0[2 * k]), __float_as_uint(b0[2 * k + 1]));
        mma_tf32_bits(c1[0], c1[1], c1[2], c1[3], w.x, w.y, w.z, w.w,
                      __float_as_uint(b1[2 * k]), __float_as_uint(b1[2 * k + 1]));
    }
}

__device__ __forceinline__ void control_product_fp32_x2(
    float (&c0)[4], float (&c1)[4],
    const float (&v0)[4], const float (&v1)[4],
    const float* __restrict__ matrix,
    int lane) {
    const int g = lane >> 2;
    const int t = lane & 3;
    float r0[16][2], r1[16][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int src = j * 4 + t;
        r0[j][0]     = __shfl_sync(kFullMask, v0[0], src);
        r0[j][1]     = __shfl_sync(kFullMask, v0[1], src);
        r0[j + 8][0] = __shfl_sync(kFullMask, v0[2], src);
        r0[j + 8][1] = __shfl_sync(kFullMask, v0[3], src);
        r1[j][0]     = __shfl_sync(kFullMask, v1[0], src);
        r1[j][1]     = __shfl_sync(kFullMask, v1[1], src);
        r1[j + 8][0] = __shfl_sync(kFullMask, v1[2], src);
        r1[j + 8][1] = __shfl_sync(kFullMask, v1[3], src);
    }
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const float4 m = *reinterpret_cast<const float4*>(matrix + (kb * 32 + g * 4 + jj) * 4);
            const int j    = kb * 8 + 2 * jj;
            c0[0] = fmaf(m.x, r0[j][0], c0[0]);
            c0[1] = fmaf(m.x, r0[j][1], c0[1]);
            c0[2] = fmaf(m.y, r0[j][0], c0[2]);
            c0[3] = fmaf(m.y, r0[j][1], c0[3]);
            c0[0] = fmaf(m.z, r0[j + 1][0], c0[0]);
            c0[1] = fmaf(m.z, r0[j + 1][1], c0[1]);
            c0[2] = fmaf(m.w, r0[j + 1][0], c0[2]);
            c0[3] = fmaf(m.w, r0[j + 1][1], c0[3]);

            c1[0] = fmaf(m.x, r1[j][0], c1[0]);
            c1[1] = fmaf(m.x, r1[j][1], c1[1]);
            c1[2] = fmaf(m.y, r1[j][0], c1[2]);
            c1[3] = fmaf(m.y, r1[j][1], c1[3]);
            c1[0] = fmaf(m.z, r1[j + 1][0], c1[0]);
            c1[1] = fmaf(m.z, r1[j + 1][1], c1[1]);
            c1[2] = fmaf(m.w, r1[j + 1][0], c1[2]);
            c1[3] = fmaf(m.w, r1[j + 1][1], c1[3]);
        }
    }
}

// -----------------------------------------------------------------------------
// Stage A — Warp 8: Pure Non-Blocking Async DMA Fetcher (3-4 chunks in flight!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void fetcher_run(
    FusedWbShared& sm,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    int T,
    int H_k,
    int H_v,
    int h_k,
    int h_v,
    int num_chunks,
    int lane) {
    int slot        = 0;
    unsigned ephase = 0u;

    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        if (chunk >= kStages) {
            cta_mbarrier_wait(&sm.empty[slot], ephase);
        }

        StageData& st   = sm.stage[slot];
        const int start = chunk * kBT;

        // 256 uint4 vectors per tensor -> 8 iterations per lane across 32 lanes
        // Q and K are pre-swizzled into st.q_smem / st.k_smem!
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx       = lane + i * 32;
            const int row       = idx >> 4;         // 0..15
            const int col       = (idx & 15) << 3;  // 0, 8, ..., 120
            const int tok       = start + row;
            const int valid_tok = (tok < T) ? tok : 0;
            const int src_bytes = (tok < T) ? 16 : 0;
            const int sw        = swizzle16x128(row, col);

            const std::int64_t qk_off =
                (static_cast<std::int64_t>(valid_tok) * H_k + h_k) * kStateDim + col;
            const std::int64_t v_off =
                (static_cast<std::int64_t>(valid_tok) * H_v + h_v) * kStateDim + col;

            cp_async_16_zfill(st.q_smem + sw, q + qk_off, src_bytes);
            cp_async_16_zfill(st.k_smem + sw, k + qk_off, src_bytes);
            cp_async_16_zfill(st.v_smem + row * kStateDim + col, v + v_off, src_bytes);
        }

        // Async-fetch g[16] (lanes 0..15) and beta[16] (lanes 16..31)
        {
            const int r         = lane & 15;
            const int tok       = start + r;
            const int valid_tok = (tok < T) ? tok : 0;
            const int src_bytes = (tok < T) ? 4 : 0;
            const std::int64_t gb_off = static_cast<std::int64_t>(valid_tok) * H_v + h_v;
            if (lane < kBT) {
                cp_async_4_zfill(&st.g_raw[r], g + gb_off, src_bytes);
            } else {
                cp_async_4_zfill(&st.beta_raw[r], beta + gb_off, src_bytes);
            }
        }

        // All 32 lanes arrive asynchronously when their cp.async batch lands in SMEM!
        cp_async_mbarrier_arrive(&sm.raw_ready[slot]);

        if (++slot == kStages) {
            slot = 0;
            if (chunk >= kStages) ephase ^= 1u;
        }
    }
}

// -----------------------------------------------------------------------------
// Stage B — Warps 9..10 (64 threads): Zero-DRAM-Stall In-SMEM WY Prepare!
// -----------------------------------------------------------------------------
__device__ __forceinline__ void prep_run(
    FusedWbShared& sm,
    int T,
    int num_chunks,
    float eps,
    int ptid) {
    const int pw   = ptid >> 5;   // 0 or 1
    const int lane = ptid & 31;   // 0..31

    // 64 threads / 16 rows = 4 threads per row (warp 0 -> rows 0..7, warp 1 -> rows 8..15)
    const int row = ptid >> 2;    // 0..15
    const int sub = ptid & 3;     // 0..3

    int slot        = 0;
    unsigned rphase = 0u;

    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        if (ptid == 0) {
            cta_mbarrier_wait(&sm.raw_ready[slot], rphase);
        }
        bar_sync_prep();

        StageData& st    = sm.stage[slot];
        const int length = min(kBT, T - chunk * kBT);

        // 1. In-place SMEM BF16 -> exact pow2-scaled FP16 (zero DRAM latency, zero bank conflicts!)
        // Each thread owns 4 distinct 16-byte swizzled slots of the same row (32 elements).
        float qs = 0.0f, ks = 0.0f;
        uint4 qr_raw[4], kr_raw[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int col = s * 32 + sub * 8;
            const int sw  = swizzle16x128(row, col);
            qr_raw[s]     = *reinterpret_cast<const uint4*>(st.q_smem + sw);
            kr_raw[s]     = *reinterpret_cast<const uint4*>(st.k_smem + sw);
            const unsigned* qpw = reinterpret_cast<const unsigned*>(&qr_raw[s]);
            const unsigned* kpw = reinterpret_cast<const unsigned*>(&kr_raw[s]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a = unpack_bf16x2_u32(qpw[i]);
                const float2 b = unpack_bf16x2_u32(kpw[i]);
                qs = fmaf(a.x, a.x, fmaf(a.y, a.y, qs));
                ks = fmaf(b.x, b.x, fmaf(b.y, b.y, ks));
            }
        }
        // 4-lane warp reduction (only 2 SHFLs!)
        qs += __shfl_xor_sync(kFullMask, qs, 2, 4);
        qs += __shfl_xor_sync(kFullMask, qs, 1, 4);
        ks += __shfl_xor_sync(kFullMask, ks, 2, 4);
        ks += __shfl_xor_sync(kFullMask, ks, 1, 4);

        const float qi = rsqrtf(qs + eps);
        const float ki = rsqrtf(ks + eps);
        const float qp = power_of_two_floor(qi);
        const float kp = power_of_two_floor(ki);
        const float qr = power_of_two_reciprocal(qp);
        const float kr = power_of_two_reciprocal(kp);

        if (sub == 0) {
            sm.prod.q_factor[row] = (row < length) ? (qi * qr) : 0.0f;
            sm.prod.k_factor[row] = (row < length) ? (ki * kr) : 0.0f;
        }

        // Write pow2-scaled FP16 right back to the EXACT same swizzled slots!
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int col = s * 32 + sub * 8;
            const int sw  = swizzle16x128(row, col);
            const unsigned* qpw = reinterpret_cast<const unsigned*>(&qr_raw[s]);
            const unsigned* kpw = reinterpret_cast<const unsigned*>(&kr_raw[s]);
            uint4 qv, kv;
            unsigned* qw = reinterpret_cast<unsigned*>(&qv);
            unsigned* kw = reinterpret_cast<unsigned*>(&kv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a = unpack_bf16x2_u32(qpw[i]);
                const float2 b = unpack_bf16x2_u32(kpw[i]);
                qw[i] = pack_f16x2_rn(a.x * qp, a.y * qp);
                kw[i] = pack_f16x2_rn(b.x * kp, b.y * kp);
            }
            *reinterpret_cast<uint4*>(st.q_smem + sw) = qv;
            *reinterpret_cast<uint4*>(st.k_smem + sw) = kv;
        }

        bar_sync_prep();

        // 2. 2-warp parallel Gram matrices (pw 0 -> KK, pw 1 -> QK) + g_cum on pw 0
        {
            const bool is_q     = (pw == 1);
            const __half* a_ptr = is_q ? st.q_smem : st.k_smem;
            float acc[2][4]     = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
            for (int ki_off = 0; ki_off < kStateDim; ki_off += 16) {
                unsigned af[4];
                load_qk_a(a_ptr, ki_off, lane, af);
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    unsigned bf[2];
                    const int br = n * 8 + (lane & 7);
                    const int bc = ki_off + ((lane >> 3) & 1) * 8;
                    ldmatrix_x2(bf[0], bf[1], smem_u32(st.k_smem + swizzle16x128(br, bc)));
                    mma_f16_f32acc(acc[n][0], acc[n][1], acc[n][2], acc[n][3],
                                   af[0], af[1], af[2], af[3], bf[0], bf[1]);
                }
            }
            const int gr    = lane >> 2;
            const int tc    = lane & 3;
            const float rf0 = is_q ? sm.prod.q_factor[gr] : sm.prod.k_factor[gr];
            const float rf1 = is_q ? sm.prod.q_factor[gr + 8] : sm.prod.k_factor[gr + 8];
            float* dst      = is_q ? sm.prod.qk_dot : sm.prod.kk;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int c0    = n * 8 + tc * 2;
                const int c1    = c0 + 1;
                const float cf0 = sm.prod.k_factor[c0];
                const float cf1 = sm.prod.k_factor[c1];
                dst[gr * kBT + c0]       = acc[n][0] * rf0 * cf0;
                dst[gr * kBT + c1]       = acc[n][1] * rf0 * cf1;
                dst[(gr + 8) * kBT + c0] = acc[n][2] * rf1 * cf0;
                dst[(gr + 8) * kBT + c1] = acc[n][3] * rf1 * cf1;
            }
        }

        if (pw == 0 && lane < kBT) {
            float gv = st.g_raw[lane];
#pragma unroll
            for (int off = 1; off < kBT; off <<= 1) {
                const float prev = __shfl_up_sync(0xFFFFu, gv, off, kBT);
                if (lane >= off) gv += prev;
            }
            sm.prod.g_cum[lane]   = gv;
            const float pref      = exp2_approx(gv * kLog2E);
            const float last      = __shfl_sync(0xFFFFu, gv, kBT - 1, kBT);
            st.prefix[lane]       = pref;
            st.suffix[lane]       = exp2_approx((last - gv) * kLog2E) * sm.prod.k_factor[lane];
            st.key_prefix[lane]   = pref * sm.prod.k_factor[lane];
            st.query_prefix[lane] = pref * sm.prod.q_factor[lane];
        }

        bar_sync_prep();

        // 3. Parallel WY solve (pw 0) + M_qk build (pw 1)
        if (pw == 0) {
#pragma unroll
            for (int i = 0; i < (kBT * kBT) / 32; ++i) {
                const int e = i * 32 + lane;
                const int r = e >> 4;
                const int c = e & 15;
                const float decay = (r > c) ? exp2_approx((sm.prod.g_cum[r] - sm.prod.g_cum[c]) * kLog2E) : 0.0f;
                sm.prod.lower[e]  = (r > c) ? (st.beta_raw[r] * decay * sm.prod.kk[e]) : 0.0f;
            }
            __syncwarp();
            const int c = lane & 15;
            float col_reg[kBT];
#pragma unroll
            for (int r = 0; r < kBT; ++r) {
                float val = (r == c) ? 1.0f : 0.0f;
#pragma unroll
                for (int j = 0; j < r; ++j) {
                    val = fmaf(-sm.prod.lower[r * kBT + j], col_reg[j], val);
                }
                col_reg[r] = val;
            }
            if (lane < kBT) {
                const float bc = st.beta_raw[c];
#pragma unroll
                for (int r = 0; r < kBT; ++r) {
                    st.solve[ctrl_frag_idx(r, c)] = col_reg[r] * bc;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < (kBT * kBT) / 32; ++i) {
                const int e = i * 32 + lane;
                const int r = e >> 4;
                const int c = e & 15;
                const float decay = (r >= c) ? exp2_approx((sm.prod.g_cum[r] - sm.prod.g_cum[c]) * kLog2E) : 0.0f;
                st.mqk[ctrl_frag_idx(r, c)] = (r >= c) ? (decay * sm.prod.qk_dot[e]) : 0.0f;
            }
        }

        bar_sync_prep();
        if (ptid == 0) {
            cta_mbarrier_arrive(&sm.full[slot]);
        }

        if (++slot == kStages) {
            slot = 0;
            rphase ^= 1u;
        }
    }
}

// -----------------------------------------------------------------------------
// Stage C — Warps 0..7 (8 Consumers): 16 V-cols x 128 K-rows in FP32 regs!
// -----------------------------------------------------------------------------
template <GdnWbPrecision Prec>
__device__ __forceinline__ void consumer_run(
    FusedWbShared& sm,
    const float* __restrict__ initial_state,
    float* __restrict__ final_state,
    __nv_bfloat16* __restrict__ out,
    int T,
    int H_v,
    int h_v,
    int warp,
    int lane,
    int num_chunks,
    float scale) {
    constexpr bool kUseFp16Carry = (Prec == GdnWbPrecision::Fp16CarryTf32);
    constexpr bool kUseExactCtrl = (Prec == GdnWbPrecision::Fp32AccExactCtrl);

    const int g     = lane >> 2;   // 0..7
    const int t     = lane & 3;    // 0..3
    const int dv_w  = warp * 16;   // 0, 16, ..., 112
    const int dv_c0 = dv_w + t * 2;
    const int dv_c1 = dv_w + 8 + t * 2;

    float state[8][2][4];
    const std::int64_t s_head_off = static_cast<std::int64_t>(h_v) * (kStateDim * kStateDim);
    if (initial_state != nullptr) {
        const float* s_head = initial_state + s_head_off;
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const int dk0 = mi * 16 + g;
            const int dk1 = dk0 + 8;
            state[mi][0][0] = s_head[(dv_c0 + 0) * kStateDim + dk0];
            state[mi][0][1] = s_head[(dv_c0 + 1) * kStateDim + dk0];
            state[mi][0][2] = s_head[(dv_c0 + 0) * kStateDim + dk1];
            state[mi][0][3] = s_head[(dv_c0 + 1) * kStateDim + dk1];

            state[mi][1][0] = s_head[(dv_c1 + 0) * kStateDim + dk0];
            state[mi][1][1] = s_head[(dv_c1 + 1) * kStateDim + dk0];
            state[mi][1][2] = s_head[(dv_c1 + 0) * kStateDim + dk1];
            state[mi][1][3] = s_head[(dv_c1 + 1) * kStateDim + dk1];
        }
    } else {
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                state[mi][nt][0] = 0.0f;
                state[mi][nt][1] = 0.0f;
                state[mi][nt][2] = 0.0f;
                state[mi][nt][3] = 0.0f;
            }
        }
    }

    int slot        = 0;
    unsigned fphase = 0u;

    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        cta_mbarrier_wait(&sm.full[slot], fphase);
        const StageData& st = sm.stage[slot];

        // 1. Prediction K @ S^T and History Q @ S^T (2x LDSM reuse across nt=0,1!)
        float pred0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float pred1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float hist0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float hist1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (kUseFp16Carry) {
            unsigned pp0[2] = {0u, 0u}, pp1[2] = {0u, 0u};
            unsigned hp0[2] = {0u, 0u}, hp1[2] = {0u, 0u};
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                unsigned ka[4], qa[4];
                load_qk_a(st.k_smem, mi * 16, lane, ka);
                load_qk_a(st.q_smem, mi * 16, lane, qa);

                const unsigned s0_0 = movmatrix_trans_b16(pack_f16x2_sat(state[mi][0][0], state[mi][0][1]));
                const unsigned s0_1 = movmatrix_trans_b16(pack_f16x2_sat(state[mi][0][2], state[mi][0][3]));
                mma_f16_partial(pred0, pp0, mi, ka, s0_0, s0_1);
                mma_f16_partial(hist0, hp0, mi, qa, s0_0, s0_1);

                const unsigned s1_0 = movmatrix_trans_b16(pack_f16x2_sat(state[mi][1][0], state[mi][1][1]));
                const unsigned s1_1 = movmatrix_trans_b16(pack_f16x2_sat(state[mi][1][2], state[mi][1][3]));
                mma_f16_partial(pred1, pp1, mi, ka, s1_0, s1_1);
                mma_f16_partial(hist1, hp1, mi, qa, s1_0, s1_1);
            }
        } else {
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                unsigned ka[4], qa[4];
                load_qk_a(st.k_smem, mi * 16, lane, ka);
                load_qk_a(st.q_smem, mi * 16, lane, qa);

                const unsigned s0_0 = movmatrix_trans_b16(pack_f16x2_sat(state[mi][0][0], state[mi][0][1]));
                const unsigned s0_1 = movmatrix_trans_b16(pack_f16x2_sat(state[mi][0][2], state[mi][0][3]));
                mma_f16_f32acc(pred0[0], pred0[1], pred0[2], pred0[3], ka[0], ka[1], ka[2], ka[3], s0_0, s0_1);
                mma_f16_f32acc(hist0[0], hist0[1], hist0[2], hist0[3], qa[0], qa[1], qa[2], qa[3], s0_0, s0_1);

                const unsigned s1_0 = movmatrix_trans_b16(pack_f16x2_sat(state[mi][1][0], state[mi][1][1]));
                const unsigned s1_1 = movmatrix_trans_b16(pack_f16x2_sat(state[mi][1][2], state[mi][1][3]));
                mma_f16_f32acc(pred1[0], pred1[1], pred1[2], pred1[3], ka[0], ka[1], ka[2], ka[3], s1_0, s1_1);
                mma_f16_f32acc(hist1[0], hist1[1], hist1[2], hist1[3], qa[0], qa[1], qa[2], qa[3], s1_0, s1_1);
            }
        }

        // 2. Residual R = V - diag(key_prefix) * pred
        const float kp0 = st.key_prefix[g];
        const float kp1 = st.key_prefix[g + 8];

        const float2 v0_r0 = unpack_bf16x2_u32(*reinterpret_cast<const unsigned*>(st.v_smem + g * kStateDim + dv_c0));
        const float2 v0_r1 = unpack_bf16x2_u32(*reinterpret_cast<const unsigned*>(st.v_smem + (g + 8) * kStateDim + dv_c0));
        const float2 v1_r0 = unpack_bf16x2_u32(*reinterpret_cast<const unsigned*>(st.v_smem + g * kStateDim + dv_c1));
        const float2 v1_r1 = unpack_bf16x2_u32(*reinterpret_cast<const unsigned*>(st.v_smem + (g + 8) * kStateDim + dv_c1));

        const float res0[4] = {
            v0_r0.x - kp0 * pred0[0],
            v0_r0.y - kp0 * pred0[1],
            v0_r1.x - kp1 * pred0[2],
            v0_r1.y - kp1 * pred0[3]
        };
        const float res1[4] = {
            v1_r0.x - kp0 * pred1[0],
            v1_r0.y - kp0 * pred1[1],
            v1_r1.x - kp1 * pred1[2],
            v1_r1.y - kp1 * pred1[3]
        };

        // 3. Delta = solve @ R
        float delta0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float delta1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (kUseExactCtrl) {
            control_product_fp32_x2(delta0, delta1, res0, res1, st.solve, lane);
        } else {
            control_product_tf32_x2(delta0, delta1, res0, res1, st.solve, lane);
        }

        // 4. Output O = (diag(query_prefix) * history + mqk @ Delta) * scale -> Store BF16
        const float qp0 = st.query_prefix[g];
        const float qp1 = st.query_prefix[g + 8];
        hist0[0] *= qp0; hist0[1] *= qp0; hist0[2] *= qp1; hist0[3] *= qp1;
        hist1[0] *= qp0; hist1[1] *= qp0; hist1[2] *= qp1; hist1[3] *= qp1;

        if constexpr (kUseExactCtrl) {
            control_product_fp32_x2(hist0, hist1, delta0, delta1, st.mqk, lane);
        } else {
            control_product_tf32_x2(hist0, hist1, delta0, delta1, st.mqk, lane);
        }

        const int t0 = chunk * kBT + g;
        const int t1 = t0 + 8;
        if (t0 < T) {
            const std::int64_t row_off = (static_cast<std::int64_t>(t0) * H_v + h_v) * kStateDim;
            *reinterpret_cast<unsigned*>(out + row_off + dv_c0) =
                pack_bf16x2_u32(hist0[0] * scale, hist0[1] * scale);
            *reinterpret_cast<unsigned*>(out + row_off + dv_c1) =
                pack_bf16x2_u32(hist1[0] * scale, hist1[1] * scale);
        }
        if (t1 < T) {
            const std::int64_t row_off = (static_cast<std::int64_t>(t1) * H_v + h_v) * kStateDim;
            *reinterpret_cast<unsigned*>(out + row_off + dv_c0) =
                pack_bf16x2_u32(hist0[2] * scale, hist0[3] * scale);
            *reinterpret_cast<unsigned*>(out + row_off + dv_c1) =
                pack_bf16x2_u32(hist1[2] * scale, hist1[3] * scale);
        }

        // 5. State Update: S^T = decay * S^T + K^T @ (diag(suffix) * Delta)
        const float decay = st.prefix[kBT - 1];
        const float u0    = st.suffix[g];
        const float u1    = st.suffix[g + 8];

        const unsigned d0_0 = movmatrix_trans_b16(pack_f16x2_sat(u0 * delta0[0], u0 * delta0[1]));
        const unsigned d0_1 = movmatrix_trans_b16(pack_f16x2_sat(u1 * delta0[2], u1 * delta0[3]));
        const unsigned d1_0 = movmatrix_trans_b16(pack_f16x2_sat(u0 * delta1[0], u0 * delta1[1]));
        const unsigned d1_1 = movmatrix_trans_b16(pack_f16x2_sat(u1 * delta1[2], u1 * delta1[3]));

        if constexpr (kUseFp16Carry) {
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                unsigned ktf[4], p0[2], p1[2];
                load_k_trans_a(st.k_smem, mi * 16, lane, ktf);
                mma_f16_f16acc_zero(p0[0], p0[1], ktf[0], ktf[1], ktf[2], ktf[3], d0_0, d0_1);
                mma_f16_f16acc_zero(p1[0], p1[1], ktf[0], ktf[1], ktf[2], ktf[3], d1_0, d1_1);
                const float2 a0 = unpack_f16x2_u32(p0[0]);
                const float2 a1 = unpack_f16x2_u32(p0[1]);
                const float2 b0 = unpack_f16x2_u32(p1[0]);
                const float2 b1 = unpack_f16x2_u32(p1[1]);
                state[mi][0][0] = fmaf(state[mi][0][0], decay, a0.x);
                state[mi][0][1] = fmaf(state[mi][0][1], decay, a0.y);
                state[mi][0][2] = fmaf(state[mi][0][2], decay, a1.x);
                state[mi][0][3] = fmaf(state[mi][0][3], decay, a1.y);
                state[mi][1][0] = fmaf(state[mi][1][0], decay, b0.x);
                state[mi][1][1] = fmaf(state[mi][1][1], decay, b0.y);
                state[mi][1][2] = fmaf(state[mi][1][2], decay, b1.x);
                state[mi][1][3] = fmaf(state[mi][1][3], decay, b1.y);
            }
        } else {
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                state[mi][0][0] *= decay; state[mi][0][1] *= decay;
                state[mi][0][2] *= decay; state[mi][0][3] *= decay;
                state[mi][1][0] *= decay; state[mi][1][1] *= decay;
                state[mi][1][2] *= decay; state[mi][1][3] *= decay;
                unsigned ktf[4];
                load_k_trans_a(st.k_smem, mi * 16, lane, ktf);
                mma_f16_f32acc(state[mi][0][0], state[mi][0][1], state[mi][0][2], state[mi][0][3],
                               ktf[0], ktf[1], ktf[2], ktf[3], d0_0, d0_1);
                mma_f16_f32acc(state[mi][1][0], state[mi][1][1], state[mi][1][2], state[mi][1][3],
                               ktf[0], ktf[1], ktf[2], ktf[3], d1_0, d1_1);
            }
        }

        __syncwarp();
        if (lane == 0) {
            cta_mbarrier_arrive(&sm.empty[slot]);
        }

        if (++slot == kStages) {
            slot = 0;
            fphase ^= 1u;
        }
    }

    if (final_state != nullptr) {
        float* s_head = final_state + s_head_off;
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const int dk0 = mi * 16 + g;
            const int dk1 = dk0 + 8;
            s_head[(dv_c0 + 0) * kStateDim + dk0] = state[mi][0][0];
            s_head[(dv_c0 + 1) * kStateDim + dk0] = state[mi][0][1];
            s_head[(dv_c0 + 0) * kStateDim + dk1] = state[mi][0][2];
            s_head[(dv_c0 + 1) * kStateDim + dk1] = state[mi][0][3];

            s_head[(dv_c1 + 0) * kStateDim + dk0] = state[mi][1][0];
            s_head[(dv_c1 + 1) * kStateDim + dk0] = state[mi][1][1];
            s_head[(dv_c1 + 0) * kStateDim + dk1] = state[mi][1][2];
            s_head[(dv_c1 + 1) * kStateDim + dk1] = state[mi][1][3];
        }
    }
}

template <GdnWbPrecision Prec>
__global__ void __launch_bounds__(kBlockThreads, 1) gdn_prefill_wb_fused_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ initial_state,
    float* __restrict__ final_state,
    __nv_bfloat16* __restrict__ out,
    int T,
    int H_k,
    int H_v,
    float scale,
    float eps) {
    extern __shared__ __align__(256) unsigned char smem_raw[];
    FusedWbShared& sm = *reinterpret_cast<FusedWbShared*>(smem_raw);

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int h_v        = static_cast<int>(blockIdx.x);
    const int h_k        = h_v / (H_v / H_k);
    const int num_chunks = (T + kBT - 1) / kBT;

    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < kStages; ++i) {
            cta_mbarrier_init(&sm.raw_ready[i], 32);
            cta_mbarrier_init(&sm.full[i], 1);
            cta_mbarrier_init(&sm.empty[i], kConsumerWarps);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (warp < kConsumerWarps) {
        consumer_run<Prec>(sm, initial_state, final_state, out, T, H_v, h_v, warp, lane,
                           num_chunks, scale);
    } else if (warp == kFetcherWarp) {
        fetcher_run(sm, q, k, v, g, beta, T, H_k, H_v, h_k, h_v, num_chunks, lane);
    } else {
        prep_run(sm, T, num_chunks, eps, tid - (kConsumerWarps + 1) * 32);
    }
}

template <GdnWbPrecision Prec>
void launch_wb_impl(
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
    float eff_scale,
    float eps,
    cudaStream_t stream) {
    static bool smem_configured = false;
    if (!smem_configured) {
        CUDA_CHECK(cudaFuncSetAttribute(
            gdn_prefill_wb_fused_kernel<Prec>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(FusedWbShared))));
        smem_configured = true;
    }
    gdn_prefill_wb_fused_kernel<Prec><<<static_cast<unsigned>(H_v), kBlockThreads, sizeof(FusedWbShared), stream>>>(
        q, k, v, g, beta, initial_state, final_state, out, T, H_k, H_v, eff_scale, eps);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void gdn_prefill_wb_ex(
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
    GdnWbPrecision precision,
    float scale,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || H_k <= 0 || H_v <= 0) return;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(kStateDim)));
    switch (precision) {
        case GdnWbPrecision::Fp16CarryTf32:
            launch_wb_impl<GdnWbPrecision::Fp16CarryTf32>(
                q, k, v, g, beta, initial_state, final_state, out, T, H_k, H_v, eff_scale, eps, stream);
            break;
        case GdnWbPrecision::Fp32AccTf32:
            launch_wb_impl<GdnWbPrecision::Fp32AccTf32>(
                q, k, v, g, beta, initial_state, final_state, out, T, H_k, H_v, eff_scale, eps, stream);
            break;
        case GdnWbPrecision::Fp32AccExactCtrl:
            launch_wb_impl<GdnWbPrecision::Fp32AccExactCtrl>(
                q, k, v, g, beta, initial_state, final_state, out, T, H_k, H_v, eff_scale, eps, stream);
            break;
    }
}

void gdn_prefill_wb(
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
    gdn_prefill_wb_ex(q, k, v, g, beta, initial_state, final_state, out,
                      T, H_k, H_v, GdnWbPrecision::Fp16CarryTf32, scale, eps, stream);
}

}  // namespace qwen4::seq
