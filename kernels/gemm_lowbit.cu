#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemm.cuh"

#include <cstddef>
#include <cstdint>

namespace {

// =============================================================================
// Low-Level sm_120a PTX Primitives (Zero third-party libraries)
// =============================================================================

__device__ __forceinline__ unsigned smem_u32_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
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

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr, bool valid) {
    const unsigned dst = smem_u32_addr(smem_ptr);
    const int src_bytes = valid ? 4 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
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

// 2x-throughput consumer Blackwell sm_120a FP8 MMA:
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32
// With UE8M0 = 0x7F (exact 1.0) it unlocks full 2x FP8 rate (~169 TF vs ~102 TF plain FP8).
// With per-32 UE8M0 scales it performs native hardware block-scaled MXFP8.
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

// Native Blackwell sm_120a NVFP4 W4A4 MMA:
//   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
// Consumes 4 packed UE4M3 block scales per 32-bit register (1 scale per 16 K elements).
__device__ __forceinline__ void mma_sync_m16n8k64_nvfp4(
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
    constexpr unsigned short kBlockId = 0;
    constexpr unsigned short kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBlockId), "h"(kTid),
          "r"(sfb), "h"(kBlockId), "h"(kTid));
}

// Bank-conflict-free 64-byte row XOR swizzle (4 x 16B segments per row).
__device__ __forceinline__ int swizzle_64b_offset(int row, int col_byte) {
    const int seg = (col_byte >> 4) ^ ((row >> 1) & 3);
    return (row << 6) + (seg << 4);
}

// 2D L2-friendly CTA Group Swizzle
__device__ __forceinline__ void cta_swizzle_2d(
    int block_idx,
    int num_tiles_m,
    int num_tiles_n,
    int group_m_size,
    int& tile_m,
    int& tile_n) {
    const int tiles_per_group = group_m_size * num_tiles_n;
    const int group_id = block_idx / tiles_per_group;
    const int first_tile_m = group_id * group_m_size;
    const int group_m =
        (first_tile_m + group_m_size <= num_tiles_m) ? group_m_size : (num_tiles_m - first_tile_m);
    const int in_group = block_idx - group_id * tiles_per_group;
    tile_m = first_tile_m + (in_group % group_m);
    tile_n = in_group / group_m;
}

// =============================================================================
// 2.7 v6a: sm_120a 2x FP8 Unit-Scale GEMM (kind::mxf8f6f4 with UE8M0 = 0x7F)
//
// Template configs (all 4 warps = 128 threads, __launch_bounds__(128, 2) => 2 CTAs/SM):
//   - Large (M > 512):  BM=128, BN=128, BK=64, STAGES=3 => 48 KB SMEM, 128 FLOPs/B AI
//   - Medium (M <= 512): BM=64, BN=128, BK=64, STAGES=3 => 36 KB SMEM, higher wave count
// =============================================================================
template <int BM, int BN, int STAGES>
__launch_bounds__(128, 2)
__global__ void gemm_fp8_v6_mxf8_unit_kernel(
    const std::uint8_t* __restrict__ A,
    const std::uint8_t* __restrict__ B,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K,
    float alpha) {
    static_assert(BM == 64 || BM == 128);
    static_assert(BN == 128);
    static_assert(STAGES == 2 || STAGES == 3);

    constexpr int BK = 64;  // 64 bytes/row = 4 x 16B segments = 2 x k32 MMA steps
    constexpr int WARP_M = BM / 2;
    constexpr int WARP_N = BN / 2;  // 64
    constexpr int MMA_M = WARP_M / 16;  // 2 or 4
    constexpr int MMA_N_PAIRS = WARP_N / 16;  // 4 (8 N-tiles of 8)
    constexpr int A_PASSES = BM / 32;  // 2 or 4
    constexpr int B_PASSES = BN / 32;  // 4
    constexpr unsigned kAStageBytes = BM * BK;
    constexpr unsigned kBStageBytes = BN * BK;
    constexpr unsigned kUnitScale = 0x7F7F7F7Fu;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    unsigned char* As_raw = smem_raw;
    unsigned char* Bs_raw = smem_raw + static_cast<std::size_t>(STAGES) * kAStageBytes;

    int tile_m = 0;
    int tile_n = 0;
    cta_swizzle_2d(static_cast<int>(blockIdx.x), (M + BM - 1) / BM, (N + BN - 1) / BN, 8, tile_m, tile_n);
    const int bm = tile_m * BM;
    const int bn = tile_n * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int load_row0 = tid >> 2;             // 0..31
    const int load_col_byte = (tid & 3) << 4;   // 0, 16, 32, 48
    // Algebraic swizzle identity: swizzle_64b_offset(row + 32*p, col) == dst_g2s0 + p*2048
    const int dst_g2s0 = swizzle_64b_offset(load_row0, load_col_byte);

    const std::size_t k_stride = static_cast<std::size_t>(K);

    auto issue_stage = [&](int stage, int kt) {
        const int gk = kt * BK + load_col_byte;
        const bool k_ok = (gk < K);
        const std::size_t k_off = k_ok ? static_cast<std::size_t>(gk) : 0ULL;

        unsigned char* a_dst = As_raw + static_cast<std::size_t>(stage) * kAStageBytes + dst_g2s0;
        unsigned char* b_dst = Bs_raw + static_cast<std::size_t>(stage) * kBStageBytes + dst_g2s0;

#pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int gm = bm + load_row0 + p * 32;
            const bool valid = (gm < M) && k_ok;
            const void* src = valid ? static_cast<const void*>(A + static_cast<std::size_t>(gm) * k_stride + k_off)
                                    : static_cast<const void*>(A);
            cp_async_cg_16(a_dst + p * 2048, src, valid);
        }

#pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int gn = bn + load_row0 + p * 32;
            const bool valid = (gn < N) && k_ok;
            const void* src = valid ? static_cast<const void*>(B + static_cast<std::size_t>(gn) * k_stride + k_off)
                                    : static_cast<const void*>(B);
            cp_async_cg_16(b_dst + p * 2048, src, valid);
        }
    };

    const int mat = lane >> 3;
    const int a_row_off = (lane & 7) + ((mat & 1) << 3);
    const int a_col_off = (mat >> 1) << 4;
    const int b_row_off = (lane & 7) + ((mat >> 1) << 3);
    const int b_col_off = (mat & 1) << 4;

    // Compact ldmatrix offsets (2 regs instead of 16):
    // swizzle_64b_offset(row + 16*i, col + 32*ks) == (base0 ^ (ks * 32)) + i * 1024
    const unsigned a_ld_off0 = static_cast<unsigned>(swizzle_64b_offset(warp_m * WARP_M + a_row_off, a_col_off));
    const unsigned b_ld_off0 = static_cast<unsigned>(swizzle_64b_offset(warp_n * WARP_N + b_row_off, b_col_off));

    const unsigned a_stage_base = smem_u32_addr(As_raw);
    const unsigned b_stage_base = smem_u32_addr(Bs_raw);

    float acc[MMA_M][MMA_N_PAIRS * 2][4];
#pragma unroll
    for (int mi = 0; mi < MMA_M; ++mi) {
#pragma unroll
        for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int num_k_tiles = (K + BK - 1) / BK;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k_tiles) {
            issue_stage(s, s);
        }
        cp_async_commit();
    }

    int stage_cur = 0;
    int stage_pref = STAGES - 1;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        cp_async_wait_group<STAGES - 2>();
        __syncthreads();

        if (kt + (STAGES - 1) < num_k_tiles) {
            issue_stage(stage_pref, kt + (STAGES - 1));
        }
        cp_async_commit();

        const unsigned a_stage_cur = a_stage_base + static_cast<unsigned>(stage_cur) * kAStageBytes;
        const unsigned b_stage_cur = b_stage_base + static_cast<unsigned>(stage_cur) * kBStageBytes;
        const unsigned a_cur_ks[2] = {a_stage_cur + a_ld_off0, a_stage_cur + (a_ld_off0 ^ 32u)};
        const unsigned b_cur_ks[2] = {b_stage_cur + b_ld_off0, b_stage_cur + (b_ld_off0 ^ 32u)};

        unsigned a_reg[MMA_M][4];
        unsigned b_buf[2][4];

        // Prefetch k_sub = 0: all A M-tiles + first B pair (np = 0)
#pragma unroll
        for (int mi = 0; mi < MMA_M; ++mi) {
            ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        a_cur_ks[0] + static_cast<unsigned>(mi) * 1024u);
        }
        ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_cur_ks[0]);

        // k_sub = 0 & k_sub = 1 with register-pipelined B loads and early k_sub=1 A prefetch
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int np = 0; np < MMA_N_PAIRS; ++np) {
                const int cur_b = np & 1;
                const int nxt_b = cur_b ^ 1;

                if (np + 1 < MMA_N_PAIRS) {
                    ldmatrix_x4(b_buf[nxt_b][0], b_buf[nxt_b][1], b_buf[nxt_b][2], b_buf[nxt_b][3],
                                b_cur_ks[ks] + static_cast<unsigned>(np + 1) * 1024u);
                } else if (ks == 0) {
                    // Overlap B(ks=1, np=0) load with final np=3 MMAs of ks=0
                    ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_cur_ks[1]);
                }

#pragma unroll
                for (int mi = 0; mi < MMA_M; ++mi) {
                    mma_sync_m16n8k32_mxf8<0, 0>(
                        acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                        acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        b_buf[cur_b][0], b_buf[cur_b][1],
                        kUnitScale, kUnitScale);
                    mma_sync_m16n8k32_mxf8<0, 0>(
                        acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                        acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        b_buf[cur_b][2], b_buf[cur_b][3],
                        kUnitScale, kUnitScale);

                    // Immediately refill a_reg[mi] for ks=1 once ks=0 finishes with it!
                    if (ks == 0 && np == MMA_N_PAIRS - 1) {
                        ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                    a_cur_ks[1] + static_cast<unsigned>(mi) * 1024u);
                    }
                }
            }
        }

        stage_cur = (stage_cur == STAGES - 1) ? 0 : (stage_cur + 1);
        stage_pref = (stage_pref == STAGES - 1) ? 0 : (stage_pref + 1);
    }

    cp_async_wait_group<0>();

    // Epilogue: scale by alpha & store BF16 D[M, N]
    const int group_id = lane >> 2;
    const int t_in_group = lane & 3;
    const bool even_n = ((N & 1) == 0);

#pragma unroll
    for (int mi = 0; mi < MMA_M; ++mi) {
        const int row0 = bm + warp_m * WARP_M + mi * 16 + group_id;
        const int row1 = row0 + 8;
        __nv_bfloat16* d_row0 = D + static_cast<std::size_t>(row0) * static_cast<std::size_t>(N);
        __nv_bfloat16* d_row1 = D + static_cast<std::size_t>(row1) * static_cast<std::size_t>(N);

#pragma unroll
        for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni) {
            const int col = bn + warp_n * WARP_N + ni * 8 + t_in_group * 2;
            const float c0 = acc[mi][ni][0] * alpha;
            const float c1 = acc[mi][ni][1] * alpha;
            const float c2 = acc[mi][ni][2] * alpha;
            const float c3 = acc[mi][ni][3] * alpha;
            if (even_n && (col + 1 < N)) {
                if (row0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(d_row0 + col) = __floats2bfloat162_rn(c0, c1);
                }
                if (row1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(d_row1 + col) = __floats2bfloat162_rn(c2, c3);
                }
            } else {
                if (row0 < M) {
                    if (col < N) d_row0[col] = __float2bfloat16(c0);
                    if (col + 1 < N) d_row0[col + 1] = __float2bfloat16(c1);
                }
                if (row1 < M) {
                    if (col < N) d_row1[col] = __float2bfloat16(c2);
                    if (col + 1 < N) d_row1[col + 1] = __float2bfloat16(c3);
                }
            }
        }
    }
}

// =============================================================================
// 2.7 v6b: sm_120a True MXFP8 Block-Scaled GEMM (per-32 UE8M0 scales)
// Hardware-native block_scale.scale_vec::1X with ByteA/ByteB = {0, 1} across BK=64.
// =============================================================================
template <int BM, int BN, int STAGES>
__launch_bounds__(128, 2)
__global__ void gemm_mxfp8_v6_blockscaled_kernel(
    const std::uint8_t* __restrict__ A,
    const std::uint8_t* __restrict__ A_scales,
    const std::uint8_t* __restrict__ B,
    const std::uint8_t* __restrict__ B_scales,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K,
    float alpha) {
    static_assert(BM == 64 || BM == 128);
    static_assert(BN == 128);
    static_assert(STAGES == 2 || STAGES == 3);

    constexpr int BK = 64;
    constexpr int WARP_M = BM / 2;
    constexpr int WARP_N = BN / 2;
    constexpr int MMA_M = WARP_M / 16;
    constexpr int MMA_N_PAIRS = WARP_N / 16;
    constexpr int A_PASSES = BM / 32;
    constexpr int B_PASSES = BN / 32;
    constexpr unsigned kAStageBytes = BM * BK;
    constexpr unsigned kBStageBytes = BN * BK;
    constexpr unsigned kASfStageBytes = BM * 2;  // 2 UE8M0 bytes per row (uint16_t)
    constexpr unsigned kBSfStageBytes = BN * 2;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    unsigned char* As_raw = smem_raw;
    unsigned char* Bs_raw = As_raw + static_cast<std::size_t>(STAGES) * kAStageBytes;
    std::uint16_t* Asf_smem =
        reinterpret_cast<std::uint16_t*>(Bs_raw + static_cast<std::size_t>(STAGES) * kBStageBytes);
    std::uint16_t* Bsf_smem =
        reinterpret_cast<std::uint16_t*>(reinterpret_cast<unsigned char*>(Asf_smem) +
                                         static_cast<std::size_t>(STAGES) * kASfStageBytes);

    int tile_m = 0;
    int tile_n = 0;
    cta_swizzle_2d(static_cast<int>(blockIdx.x), (M + BM - 1) / BM, (N + BN - 1) / BN, 8, tile_m, tile_n);
    const int bm = tile_m * BM;
    const int bn = tile_n * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int load_row0 = tid >> 2;
    const int load_col_byte = (tid & 3) << 4;
    const int dst_g2s0 = swizzle_64b_offset(load_row0, load_col_byte);

    const std::size_t k_stride = static_cast<std::size_t>(K);
    const int k_sf_cols = K >> 5;  // K / 32

    auto issue_stage = [&](int stage, int kt) {
        const int gk = kt * BK + load_col_byte;
        const bool k_ok = (gk < K);
        const std::size_t k_off = k_ok ? static_cast<std::size_t>(gk) : 0ULL;

        unsigned char* a_dst = As_raw + static_cast<std::size_t>(stage) * kAStageBytes + dst_g2s0;
        unsigned char* b_dst = Bs_raw + static_cast<std::size_t>(stage) * kBStageBytes + dst_g2s0;

#pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int gm = bm + load_row0 + p * 32;
            const bool valid = (gm < M) && k_ok;
            const void* src = valid ? static_cast<const void*>(A + static_cast<std::size_t>(gm) * k_stride + k_off)
                                    : static_cast<const void*>(A);
            cp_async_cg_16(a_dst + p * 2048, src, valid);
        }

#pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int gn = bn + load_row0 + p * 32;
            const bool valid = (gn < N) && k_ok;
            const void* src = valid ? static_cast<const void*>(B + static_cast<std::size_t>(gn) * k_stride + k_off)
                                    : static_cast<const void*>(B);
            cp_async_cg_16(b_dst + p * 2048, src, valid);
        }

        // Load 2 UE8M0 scale bytes per row (pack into uint16_t in SMEM)
        const int sf_k0 = kt * 2;
        const int sf_k1 = sf_k0 + 1;
        if (tid < BM) {
            const int gm = bm + tid;
            std::uint16_t packed = 0u;
            if (gm < M) {
                const std::uint8_t* row_ptr = A_scales + static_cast<std::size_t>(gm) * static_cast<std::size_t>(k_sf_cols);
                const std::uint8_t s0 = (sf_k0 < k_sf_cols) ? row_ptr[sf_k0] : 0u;
                const std::uint8_t s1 = (sf_k1 < k_sf_cols) ? row_ptr[sf_k1] : 0u;
                packed = static_cast<std::uint16_t>(s0) | (static_cast<std::uint16_t>(s1) << 8);
            }
            Asf_smem[stage * BM + tid] = packed;
        }
        {
            const int gn = bn + tid;  // BN == 128 == blockDim.x
            std::uint16_t packed = 0u;
            if (gn < N) {
                const std::uint8_t* row_ptr = B_scales + static_cast<std::size_t>(gn) * static_cast<std::size_t>(k_sf_cols);
                const std::uint8_t s0 = (sf_k0 < k_sf_cols) ? row_ptr[sf_k0] : 0u;
                const std::uint8_t s1 = (sf_k1 < k_sf_cols) ? row_ptr[sf_k1] : 0u;
                packed = static_cast<std::uint16_t>(s0) | (static_cast<std::uint16_t>(s1) << 8);
            }
            Bsf_smem[stage * BN + tid] = packed;
        }
    };

    const int mat = lane >> 3;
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

    float acc[MMA_M][MMA_N_PAIRS * 2][4];
#pragma unroll
    for (int mi = 0; mi < MMA_M; ++mi) {
#pragma unroll
        for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int num_k_tiles = (K + BK - 1) / BK;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k_tiles) {
            issue_stage(s, s);
        }
        cp_async_commit();
    }

    int stage_cur = 0;
    int stage_pref = STAGES - 1;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        cp_async_wait_group<STAGES - 2>();
        __syncthreads();

        if (kt + (STAGES - 1) < num_k_tiles) {
            issue_stage(stage_pref, kt + (STAGES - 1));
        }
        cp_async_commit();

        const unsigned a_stage_cur = a_stage_base + static_cast<unsigned>(stage_cur) * kAStageBytes;
        const unsigned b_stage_cur = b_stage_base + static_cast<unsigned>(stage_cur) * kBStageBytes;
        const unsigned a_cur0 = a_stage_cur + a_ld_off0;
        const unsigned a_cur1 = a_stage_cur + (a_ld_off0 ^ 32u);
        const unsigned b_cur0 = b_stage_cur + b_ld_off0;
        const unsigned b_cur1 = b_stage_cur + (b_ld_off0 ^ 32u);
        const std::uint16_t* a_sf_cur = Asf_smem + stage_cur * BM;
        const std::uint16_t* b_sf_cur = Bsf_smem + stage_cur * BN;

        unsigned a_sf[MMA_M];
#pragma unroll
        for (int mi = 0; mi < MMA_M; ++mi) {
            a_sf[mi] = static_cast<unsigned>(a_sf_cur[warp_m * WARP_M + mi * 16 + sfa_row_off]);
        }

        unsigned a_reg[MMA_M][4];
        unsigned b_buf[2][4];

#pragma unroll
        for (int mi = 0; mi < MMA_M; ++mi) {
            ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        a_cur0 + static_cast<unsigned>(mi) * 1024u);
        }
        ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_cur0);

        // ks = 0 (ByteA=0, ByteB=0)
#pragma unroll
        for (int np = 0; np < MMA_N_PAIRS; ++np) {
            const int cur_b = np & 1;
            const int nxt_b = cur_b ^ 1;
            if (np + 1 < MMA_N_PAIRS) {
                ldmatrix_x4(b_buf[nxt_b][0], b_buf[nxt_b][1], b_buf[nxt_b][2], b_buf[nxt_b][3],
                            b_cur0 + static_cast<unsigned>(np + 1) * 1024u);
            } else {
                ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_cur1);
            }
            const unsigned b_sf0 = static_cast<unsigned>(b_sf_cur[warp_n * WARP_N + np * 16 + 0 + sfb_row_off]);
            const unsigned b_sf1 = static_cast<unsigned>(b_sf_cur[warp_n * WARP_N + np * 16 + 8 + sfb_row_off]);

#pragma unroll
            for (int mi = 0; mi < MMA_M; ++mi) {
                mma_sync_m16n8k32_mxf8<0, 0>(
                    acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                    acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                    a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                    b_buf[cur_b][0], b_buf[cur_b][1],
                    a_sf[mi], b_sf0);
                mma_sync_m16n8k32_mxf8<0, 0>(
                    acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                    acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                    a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                    b_buf[cur_b][2], b_buf[cur_b][3],
                    a_sf[mi], b_sf1);

                if (np == MMA_N_PAIRS - 1) {
                    ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                a_cur1 + static_cast<unsigned>(mi) * 1024u);
                }
            }
        }

        // ks = 1 (ByteA=1, ByteB=1)
#pragma unroll
        for (int np = 0; np < MMA_N_PAIRS; ++np) {
            const int cur_b = np & 1;
            const int nxt_b = cur_b ^ 1;
            if (np + 1 < MMA_N_PAIRS) {
                ldmatrix_x4(b_buf[nxt_b][0], b_buf[nxt_b][1], b_buf[nxt_b][2], b_buf[nxt_b][3],
                            b_cur1 + static_cast<unsigned>(np + 1) * 1024u);
            }
            const unsigned b_sf0 = static_cast<unsigned>(b_sf_cur[warp_n * WARP_N + np * 16 + 0 + sfb_row_off]);
            const unsigned b_sf1 = static_cast<unsigned>(b_sf_cur[warp_n * WARP_N + np * 16 + 8 + sfb_row_off]);

#pragma unroll
            for (int mi = 0; mi < MMA_M; ++mi) {
                mma_sync_m16n8k32_mxf8<1, 1>(
                    acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                    acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                    a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                    b_buf[cur_b][0], b_buf[cur_b][1],
                    a_sf[mi], b_sf0);
                mma_sync_m16n8k32_mxf8<1, 1>(
                    acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                    acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                    a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                    b_buf[cur_b][2], b_buf[cur_b][3],
                    a_sf[mi], b_sf1);
            }
        }

        stage_cur = (stage_cur == STAGES - 1) ? 0 : (stage_cur + 1);
        stage_pref = (stage_pref == STAGES - 1) ? 0 : (stage_pref + 1);
    }

    cp_async_wait_group<0>();

    const int group_id = lane >> 2;
    const int t_in_group = lane & 3;
    const bool even_n = ((N & 1) == 0);

#pragma unroll
    for (int mi = 0; mi < MMA_M; ++mi) {
        const int row0 = bm + warp_m * WARP_M + mi * 16 + group_id;
        const int row1 = row0 + 8;
        __nv_bfloat16* d_row0 = D + static_cast<std::size_t>(row0) * static_cast<std::size_t>(N);
        __nv_bfloat16* d_row1 = D + static_cast<std::size_t>(row1) * static_cast<std::size_t>(N);

#pragma unroll
        for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni) {
            const int col = bn + warp_n * WARP_N + ni * 8 + t_in_group * 2;
            const float c0 = acc[mi][ni][0] * alpha;
            const float c1 = acc[mi][ni][1] * alpha;
            const float c2 = acc[mi][ni][2] * alpha;
            const float c3 = acc[mi][ni][3] * alpha;
            if (even_n && (col + 1 < N)) {
                if (row0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(d_row0 + col) = __floats2bfloat162_rn(c0, c1);
                }
                if (row1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(d_row1 + col) = __floats2bfloat162_rn(c2, c3);
                }
            } else {
                if (row0 < M) {
                    if (col < N) d_row0[col] = __float2bfloat16(c0);
                    if (col + 1 < N) d_row0[col + 1] = __float2bfloat16(c1);
                }
                if (row1 < M) {
                    if (col < N) d_row1[col] = __float2bfloat16(c2);
                    if (col + 1 < N) d_row1[col + 1] = __float2bfloat16(c3);
                }
            }
        }
    }
}

// =============================================================================
// 2.8 v7: sm_120a Native NVFP4 W4A4 GEMM (kind::mxf4nvf4.scale_vec::4X.m16n8k64)
//
// BK = 128 elements => 64 bytes/row of packed E2M1 codes + 8 bytes/row (2 x uint32_t)
// of per-16 UE4M3 scales!
// - Large (M > 512):  BM=128, BN=128, BK=128, STAGES=2 => 36 KB SMEM (2 CTAs/SM, 227.5 FLOPs/B AI!)
// - Medium (M <= 512): BM=64, BN=128, BK=128, STAGES=3 => 40.5 KB SMEM (2 CTAs/SM, 128 CTAs on 512x2048!)
// =============================================================================
template <int BM, int BN, int STAGES>
__launch_bounds__(128, 2)
__global__ void gemm_nvfp4_v7_mxf4_kernel(
    const std::uint8_t* __restrict__ A_fp4,
    const std::uint8_t* __restrict__ A_scales,
    const std::uint8_t* __restrict__ B_fp4,
    const std::uint8_t* __restrict__ B_scales,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K,
    float alpha) {
    static_assert(BM == 64 || BM == 128);
    static_assert(BN == 128);
    static_assert(STAGES == 2 || STAGES == 3);

    constexpr int BK = 128;              // 128 FP4 = 64 bytes/row = 2 x k64 MMA steps
    constexpr int BK_CODE_BYTES = 64;    // 4 x 16B segments
    constexpr int BK_SF_U32 = 2;         // 8 scale bytes/row = 2 x uint32_t (4 scales per k64)
    constexpr int WARP_M = BM / 2;
    constexpr int WARP_N = BN / 2;
    constexpr int MMA_M = WARP_M / 16;
    constexpr int MMA_N_PAIRS = WARP_N / 16;
    constexpr int A_PASSES = BM / 32;
    constexpr int B_PASSES = BN / 32;

    constexpr unsigned kACodeStageBytes = BM * BK_CODE_BYTES;
    constexpr unsigned kBCodeStageBytes = BN * BK_CODE_BYTES;
    constexpr unsigned kASfStageBytes = BM * BK_SF_U32 * 4;
    constexpr unsigned kBSfStageBytes = BN * BK_SF_U32 * 4;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    unsigned char* As_codes = smem_raw;
    unsigned char* Bs_codes = As_codes + static_cast<std::size_t>(STAGES) * kACodeStageBytes;
    std::uint32_t* As_sf =
        reinterpret_cast<std::uint32_t*>(Bs_codes + static_cast<std::size_t>(STAGES) * kBCodeStageBytes);
    std::uint32_t* Bs_sf =
        reinterpret_cast<std::uint32_t*>(reinterpret_cast<unsigned char*>(As_sf) +
                                         static_cast<std::size_t>(STAGES) * kASfStageBytes);

    int tile_m = 0;
    int tile_n = 0;
    cta_swizzle_2d(static_cast<int>(blockIdx.x), (M + BM - 1) / BM, (N + BN - 1) / BN, 8, tile_m, tile_n);
    const int bm = tile_m * BM;
    const int bn = tile_n * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int load_row0 = tid >> 2;             // 0..31
    const int load_col_byte = (tid & 3) << 4;   // 0, 16, 32, 48
    const int dst_g2s0 = swizzle_64b_offset(load_row0, load_col_byte);

    const int k_code_bytes = K >> 1;  // K / 2
    const int k_sf_bytes = K >> 4;    // K / 16
    const std::size_t code_stride = static_cast<std::size_t>(k_code_bytes);
    const std::size_t sf_stride = static_cast<std::size_t>(k_sf_bytes);

    // 128 threads loading scales (4B cp.async.ca -> always 4B-aligned for any K % 64 == 0!)
    // For 128 rows x 2 u32 = 256 tasks: tid handles (row = tid >> 1, ks = tid & 1) and (+64, ks)
    const int sf_row0 = tid >> 1;   // 0..63
    const int sf_ks = tid & 1;      // 0 or 1

    auto issue_stage = [&](int stage, int kt) {
        const int gk_byte = kt * BK_CODE_BYTES + load_col_byte;
        const bool code_k_ok = (gk_byte < k_code_bytes);
        const std::size_t code_off = code_k_ok ? static_cast<std::size_t>(gk_byte) : 0ULL;

        unsigned char* a_dst = As_codes + static_cast<std::size_t>(stage) * kACodeStageBytes + dst_g2s0;
        unsigned char* b_dst = Bs_codes + static_cast<std::size_t>(stage) * kBCodeStageBytes + dst_g2s0;

#pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int gm = bm + load_row0 + p * 32;
            const bool valid = (gm < M) && code_k_ok;
            const void* src = valid
                                  ? static_cast<const void*>(A_fp4 + static_cast<std::size_t>(gm) * code_stride + code_off)
                                  : static_cast<const void*>(A_fp4);
            cp_async_cg_16(a_dst + p * 2048, src, valid);
        }

#pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int gn = bn + load_row0 + p * 32;
            const bool valid = (gn < N) && code_k_ok;
            const void* src = valid
                                  ? static_cast<const void*>(B_fp4 + static_cast<std::size_t>(gn) * code_stride + code_off)
                                  : static_cast<const void*>(B_fp4);
            cp_async_cg_16(b_dst + p * 2048, src, valid);
        }

        // Stage A & B scales via 4-byte cp.async.ca (overlaps seamlessly in the same group!)
        const int gsf_byte = kt * 8 + sf_ks * 4;
        const bool sf_k_ok = (gsf_byte < k_sf_bytes);
        const std::size_t sf_off = sf_k_ok ? static_cast<std::size_t>(gsf_byte) : 0ULL;

        std::uint32_t* a_sf_dst = As_sf + static_cast<std::size_t>(stage) * (BM * BK_SF_U32);
        std::uint32_t* b_sf_dst = Bs_sf + static_cast<std::size_t>(stage) * (BN * BK_SF_U32);

        {
            const int gm0 = bm + sf_row0;
            const bool v0 = (gm0 < M) && sf_k_ok;
            const void* src0 = v0 ? static_cast<const void*>(A_scales + static_cast<std::size_t>(gm0) * sf_stride + sf_off)
                                  : static_cast<const void*>(A_scales);
            cp_async_ca_4(a_sf_dst + sf_row0 * 2 + sf_ks, src0, v0);

            if constexpr (BM == 128) {
                const int gm1 = gm0 + 64;
                const bool v1 = (gm1 < M) && sf_k_ok;
                const void* src1 = v1 ? static_cast<const void*>(A_scales + static_cast<std::size_t>(gm1) * sf_stride + sf_off)
                                      : static_cast<const void*>(A_scales);
                cp_async_ca_4(a_sf_dst + (sf_row0 + 64) * 2 + sf_ks, src1, v1);
            }
        }
        {
            const int gn0 = bn + sf_row0;
            const bool v0 = (gn0 < N) && sf_k_ok;
            const void* src0 = v0 ? static_cast<const void*>(B_scales + static_cast<std::size_t>(gn0) * sf_stride + sf_off)
                                  : static_cast<const void*>(B_scales);
            cp_async_ca_4(b_sf_dst + sf_row0 * 2 + sf_ks, src0, v0);

            const int gn1 = gn0 + 64;
            const bool v1 = (gn1 < N) && sf_k_ok;
            const void* src1 = v1 ? static_cast<const void*>(B_scales + static_cast<std::size_t>(gn1) * sf_stride + sf_off)
                                  : static_cast<const void*>(B_scales);
            cp_async_ca_4(b_sf_dst + (sf_row0 + 64) * 2 + sf_ks, src1, v1);
        }
    };

    const int mat = lane >> 3;
    const int a_row_off = (lane & 7) + ((mat & 1) << 3);
    const int a_col_off = (mat >> 1) << 4;
    const int b_row_off = (lane & 7) + ((mat >> 1) << 3);
    const int b_col_off = (mat & 1) << 4;
    const int sfa_row_off = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row_off = lane >> 2;

    const unsigned a_ld_off0 = static_cast<unsigned>(swizzle_64b_offset(warp_m * WARP_M + a_row_off, a_col_off));
    const unsigned b_ld_off0 = static_cast<unsigned>(swizzle_64b_offset(warp_n * WARP_N + b_row_off, b_col_off));

    const unsigned a_stage_base = smem_u32_addr(As_codes);
    const unsigned b_stage_base = smem_u32_addr(Bs_codes);

    float acc[MMA_M][MMA_N_PAIRS * 2][4];
#pragma unroll
    for (int mi = 0; mi < MMA_M; ++mi) {
#pragma unroll
        for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int num_k_tiles = (K + BK - 1) / BK;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k_tiles) {
            issue_stage(s, s);
        }
        cp_async_commit();
    }

    int stage_cur = 0;
    int stage_pref = STAGES - 1;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        cp_async_wait_group<STAGES - 2>();
        __syncthreads();

        if (kt + (STAGES - 1) < num_k_tiles) {
            issue_stage(stage_pref, kt + (STAGES - 1));
        }
        cp_async_commit();

        const unsigned a_stage_cur = a_stage_base + static_cast<unsigned>(stage_cur) * kACodeStageBytes;
        const unsigned b_stage_cur = b_stage_base + static_cast<unsigned>(stage_cur) * kBCodeStageBytes;
        const unsigned a_cur_ks[2] = {a_stage_cur + a_ld_off0, a_stage_cur + (a_ld_off0 ^ 32u)};
        const unsigned b_cur_ks[2] = {b_stage_cur + b_ld_off0, b_stage_cur + (b_ld_off0 ^ 32u)};
        const std::uint32_t* a_sf_cur = As_sf + static_cast<std::size_t>(stage_cur) * (BM * BK_SF_U32);
        const std::uint32_t* b_sf_cur = Bs_sf + static_cast<std::size_t>(stage_cur) * (BN * BK_SF_U32);

        unsigned a_reg[MMA_M][4];
        unsigned a_sf[MMA_M];
        unsigned b_buf[2][4];
        unsigned b_sf[2][2];

        // Prefetch k_sub = 0: A codes + A scales + B pair 0 (codes & scales)
#pragma unroll
        for (int mi = 0; mi < MMA_M; ++mi) {
            ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        a_cur_ks[0] + static_cast<unsigned>(mi) * 1024u);
            a_sf[mi] = a_sf_cur[(warp_m * WARP_M + mi * 16 + sfa_row_off) * 2 + 0];
        }
        ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_cur_ks[0]);
        b_sf[0][0] = b_sf_cur[(warp_n * WARP_N + 0 + sfb_row_off) * 2 + 0];
        b_sf[0][1] = b_sf_cur[(warp_n * WARP_N + 8 + sfb_row_off) * 2 + 0];

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int np = 0; np < MMA_N_PAIRS; ++np) {
                const int cur_b = np & 1;
                const int nxt_b = cur_b ^ 1;

                if (np + 1 < MMA_N_PAIRS) {
                    ldmatrix_x4(b_buf[nxt_b][0], b_buf[nxt_b][1], b_buf[nxt_b][2], b_buf[nxt_b][3],
                                b_cur_ks[ks] + static_cast<unsigned>(np + 1) * 1024u);
                    b_sf[nxt_b][0] = b_sf_cur[(warp_n * WARP_N + (np + 1) * 16 + 0 + sfb_row_off) * 2 + ks];
                    b_sf[nxt_b][1] = b_sf_cur[(warp_n * WARP_N + (np + 1) * 16 + 8 + sfb_row_off) * 2 + ks];
                } else if (ks == 0) {
                    ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_cur_ks[1]);
                    b_sf[0][0] = b_sf_cur[(warp_n * WARP_N + 0 + sfb_row_off) * 2 + 1];
                    b_sf[0][1] = b_sf_cur[(warp_n * WARP_N + 8 + sfb_row_off) * 2 + 1];
                }

#pragma unroll
                for (int mi = 0; mi < MMA_M; ++mi) {
                    mma_sync_m16n8k64_nvfp4(
                        acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                        acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        b_buf[cur_b][0], b_buf[cur_b][1],
                        a_sf[mi], b_sf[cur_b][0]);
                    mma_sync_m16n8k64_nvfp4(
                        acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                        acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        b_buf[cur_b][2], b_buf[cur_b][3],
                        a_sf[mi], b_sf[cur_b][1]);

                    if (ks == 0 && np == MMA_N_PAIRS - 1) {
                        ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                    a_cur_ks[1] + static_cast<unsigned>(mi) * 1024u);
                        a_sf[mi] = a_sf_cur[(warp_m * WARP_M + mi * 16 + sfa_row_off) * 2 + 1];
                    }
                }
            }
        }

        stage_cur = (stage_cur == STAGES - 1) ? 0 : (stage_cur + 1);
        stage_pref = (stage_pref == STAGES - 1) ? 0 : (stage_pref + 1);
    }

    cp_async_wait_group<0>();

    const int group_id = lane >> 2;
    const int t_in_group = lane & 3;
    const bool even_n = ((N & 1) == 0);

#pragma unroll
    for (int mi = 0; mi < MMA_M; ++mi) {
        const int row0 = bm + warp_m * WARP_M + mi * 16 + group_id;
        const int row1 = row0 + 8;
        __nv_bfloat16* d_row0 = D + static_cast<std::size_t>(row0) * static_cast<std::size_t>(N);
        __nv_bfloat16* d_row1 = D + static_cast<std::size_t>(row1) * static_cast<std::size_t>(N);

#pragma unroll
        for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni) {
            const int col = bn + warp_n * WARP_N + ni * 8 + t_in_group * 2;
            const float c0 = acc[mi][ni][0] * alpha;
            const float c1 = acc[mi][ni][1] * alpha;
            const float c2 = acc[mi][ni][2] * alpha;
            const float c3 = acc[mi][ni][3] * alpha;
            if (even_n && (col + 1 < N)) {
                if (row0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(d_row0 + col) = __floats2bfloat162_rn(c0, c1);
                }
                if (row1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(d_row1 + col) = __floats2bfloat162_rn(c2, c3);
                }
            } else {
                if (row0 < M) {
                    if (col < N) d_row0[col] = __float2bfloat16(c0);
                    if (col + 1 < N) d_row0[col + 1] = __float2bfloat16(c1);
                }
                if (row1 < M) {
                    if (col < N) d_row1[col] = __float2bfloat16(c2);
                    if (col + 1 < N) d_row1[col + 1] = __float2bfloat16(c3);
                }
            }
        }
    }
}

template <typename KernelFn>
void configure_dynamic_smem_once(KernelFn kernel, std::size_t smem_bytes, bool& done_flag) {
    if (!done_flag) {
        CUDA_CHECK(cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
        done_flag = true;
    }
}

}  // namespace

// =============================================================================
// Public Launch Wrappers (Milestone B: 2.7 ~ 2.8)
// =============================================================================

void gemm_fp8_v6_mxf8_unit(
    const std::uint8_t* A_fp8,
    const std::uint8_t* B_fp8,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    float alpha,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        std::fprintf(stderr, "[ERROR] gemm_fp8_v6_mxf8_unit requires K %% 32 == 0 (got K=%d)\n", K);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }

    if (M <= 512) {
        constexpr int BM = 64, BN = 128, BK = 64, STAGES = 3;
        constexpr std::size_t kSmem = static_cast<std::size_t>(STAGES) * (BM + BN) * BK;
        static bool configured = false;
        configure_dynamic_smem_once(gemm_fp8_v6_mxf8_unit_kernel<BM, BN, STAGES>, kSmem, configured);
        const dim3 grid(qwen4::div_up(M, BM) * qwen4::div_up(N, BN));
        gemm_fp8_v6_mxf8_unit_kernel<BM, BN, STAGES><<<grid, 128, kSmem, stream>>>(
            A_fp8, B_fp8, D, M, N, K, alpha);
    } else {
        constexpr int BM = 128, BN = 128, BK = 64, STAGES = 3;
        constexpr std::size_t kSmem = static_cast<std::size_t>(STAGES) * (BM + BN) * BK;
        static bool configured = false;
        configure_dynamic_smem_once(gemm_fp8_v6_mxf8_unit_kernel<BM, BN, STAGES>, kSmem, configured);
        const dim3 grid(qwen4::div_up(M, BM) * qwen4::div_up(N, BN));
        gemm_fp8_v6_mxf8_unit_kernel<BM, BN, STAGES><<<grid, 128, kSmem, stream>>>(
            A_fp8, B_fp8, D, M, N, K, alpha);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemm_mxfp8_v6_blockscaled(
    const std::uint8_t* A_fp8,
    const std::uint8_t* A_scales,
    const std::uint8_t* B_fp8,
    const std::uint8_t* B_scales,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    float alpha,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        std::fprintf(stderr, "[ERROR] gemm_mxfp8_v6_blockscaled requires K %% 32 == 0 (got K=%d)\n", K);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }

    if (M <= 512) {
        constexpr int BM = 64, BN = 128, BK = 64, STAGES = 3;
        constexpr std::size_t kSmem = static_cast<std::size_t>(STAGES) * ((BM + BN) * BK + (BM + BN) * 2);
        static bool configured = false;
        configure_dynamic_smem_once(gemm_mxfp8_v6_blockscaled_kernel<BM, BN, STAGES>, kSmem, configured);
        const dim3 grid(qwen4::div_up(M, BM) * qwen4::div_up(N, BN));
        gemm_mxfp8_v6_blockscaled_kernel<BM, BN, STAGES><<<grid, 128, kSmem, stream>>>(
            A_fp8, A_scales, B_fp8, B_scales, D, M, N, K, alpha);
    } else {
        constexpr int BM = 128, BN = 128, BK = 64, STAGES = 2;
        constexpr std::size_t kSmem = static_cast<std::size_t>(STAGES) * ((BM + BN) * BK + (BM + BN) * 2);
        static bool configured = false;
        configure_dynamic_smem_once(gemm_mxfp8_v6_blockscaled_kernel<BM, BN, STAGES>, kSmem, configured);
        const dim3 grid(qwen4::div_up(M, BM) * qwen4::div_up(N, BN));
        gemm_mxfp8_v6_blockscaled_kernel<BM, BN, STAGES><<<grid, 128, kSmem, stream>>>(
            A_fp8, A_scales, B_fp8, B_scales, D, M, N, K, alpha);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemm_nvfp4_v7_mxf4(
    const std::uint8_t* A_fp4,
    const std::uint8_t* A_scales,
    const std::uint8_t* B_fp4,
    const std::uint8_t* B_scales,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    float alpha,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 63) != 0) {
        std::fprintf(stderr, "[ERROR] gemm_nvfp4_v7_mxf4 requires K %% 64 == 0 (got K=%d)\n", K);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }

    if (M <= 512) {
        constexpr int BM = 64, BN = 128, BK_BYTES = 64, SF_BYTES = 8, STAGES = 3;
        constexpr std::size_t kSmem = static_cast<std::size_t>(STAGES) * (BM + BN) * (BK_BYTES + SF_BYTES);
        static bool configured = false;
        configure_dynamic_smem_once(gemm_nvfp4_v7_mxf4_kernel<BM, BN, STAGES>, kSmem, configured);
        const dim3 grid(qwen4::div_up(M, BM) * qwen4::div_up(N, BN));
        gemm_nvfp4_v7_mxf4_kernel<BM, BN, STAGES><<<grid, 128, kSmem, stream>>>(
            A_fp4, A_scales, B_fp4, B_scales, D, M, N, K, alpha);
    } else {
        constexpr int BM = 128, BN = 128, BK_BYTES = 64, SF_BYTES = 8, STAGES = 2;
        constexpr std::size_t kSmem = static_cast<std::size_t>(STAGES) * (BM + BN) * (BK_BYTES + SF_BYTES);
        static bool configured = false;
        configure_dynamic_smem_once(gemm_nvfp4_v7_mxf4_kernel<BM, BN, STAGES>, kSmem, configured);
        const dim3 grid(qwen4::div_up(M, BM) * qwen4::div_up(N, BN));
        gemm_nvfp4_v7_mxf4_kernel<BM, BN, STAGES><<<grid, 128, kSmem, stream>>>(
            A_fp4, A_scales, B_fp4, B_scales, D, M, N, K, alpha);
    }
    CUDA_CHECK(cudaGetLastError());
}
