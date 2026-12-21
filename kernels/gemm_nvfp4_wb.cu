#include "gemm_nvfp4_wb.cuh"
#include "qwen4_sm120/common.cuh"

#include <cuda.h>  // Header-only CUtensorMap types; resolved dynamically via libcudart

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace {

// =============================================================================
// Dynamic TMA Descriptor Encoder via libcudart (ZERO -lcuda linkage required)
// =============================================================================

using PfnCuTensorMapEncodeTiled = CUresult(CUDAAPI*)(
    CUtensorMap*,
    CUtensorMapDataType,
    cuuint32_t,
    void*,
    const cuuint64_t*,
    const cuuint64_t*,
    const cuuint32_t*,
    const cuuint32_t*,
    CUtensorMapInterleave,
    CUtensorMapSwizzle,
    CUtensorMapL2promotion,
    CUtensorMapFloatOOBfill);

inline PfnCuTensorMapEncodeTiled get_tma_encoder(cudaError_t* out_err) {
    static std::atomic<PfnCuTensorMapEncodeTiled> cached_pfn{nullptr};
    PfnCuTensorMapEncodeTiled pfn = cached_pfn.load(std::memory_order_acquire);
    if (pfn) {
        if (out_err) *out_err = cudaSuccess;
        return pfn;
    }

    static std::mutex resolve_mtx;
    std::lock_guard<std::mutex> lock(resolve_mtx);
    pfn = cached_pfn.load(std::memory_order_relaxed);
    if (!pfn) {
        void* raw = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12050)
        cudaDriverEntryPointQueryResult driver_status = cudaDriverEntryPointSuccess;
        cudaError_t err = cudaGetDriverEntryPointByVersion(
            "cuTensorMapEncodeTiled", &raw, 12000u, cudaEnableDefault, &driver_status);
        if (err == cudaSuccess && driver_status != cudaDriverEntryPointSuccess) {
            err = cudaErrorCallRequiresNewerDriver;
        }
#else
        cudaError_t err = cudaGetDriverEntryPoint(
            "cuTensorMapEncodeTiled", &raw, cudaEnableDefault);
#endif
        if (err != cudaSuccess || !raw) {
            std::fprintf(stderr, "[ERROR] Failed to resolve cuTensorMapEncodeTiled via libcudart (%d)\n",
                         static_cast<int>(err));
            const cudaError_t ret = (err != cudaSuccess) ? err : cudaErrorMissingConfiguration;
            if (out_err) *out_err = ret;
            qwen4::set_last_cuda_error(ret);
            return nullptr;
        }
        pfn = reinterpret_cast<PfnCuTensorMapEncodeTiled>(raw);
        cached_pfn.store(pfn, std::memory_order_release);
    }
    if (out_err) *out_err = cudaSuccess;
    return pfn;
}

struct TmaDescKey {
    const void* ptr = nullptr;
    std::uint64_t width_bytes = 0;
    std::uint64_t height_rows = 0;
    std::uint32_t box_w_bytes = 0;
    std::uint32_t box_h_rows = 0;
    int swizzle = 0;
    int device_id = -1;

    bool operator==(const TmaDescKey& o) const {
        return ptr == o.ptr && width_bytes == o.width_bytes && height_rows == o.height_rows &&
               box_w_bytes == o.box_w_bytes && box_h_rows == o.box_h_rows &&
               swizzle == o.swizzle && device_id == o.device_id;
    }
};

inline std::size_t hash_tma_key(const TmaDescKey& k) {
    std::uint64_t h = reinterpret_cast<std::uintptr_t>(k.ptr);
    h ^= k.width_bytes * 0x9E3779B97F4A7C15ULL;
    h ^= (k.height_rows << 13) | (k.height_rows >> 51);
    h ^= (static_cast<std::uint64_t>(k.box_w_bytes) << 32) | k.box_h_rows;
    h ^= (static_cast<std::uint64_t>(k.swizzle) << 8) ^ static_cast<std::uint64_t>(k.device_id);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return static_cast<std::size_t>(h);
}

struct TmaDescCache {
    static constexpr std::size_t kSlots = 512u;
    struct Entry {
        bool valid = false;
        TmaDescKey key{};
        alignas(64) CUtensorMap desc{};
    };
    Entry entries[kSlots];
};

inline cudaError_t make_tma_desc_2d(
    CUtensorMap* tmap_out,
    int device_id,
    const void* gmem_ptr,
    std::uint64_t width_bytes,
    std::uint64_t height_rows,
    std::uint32_t box_w_bytes,
    std::uint32_t box_h_rows,
    CUtensorMapSwizzle swizzle) {
    const TmaDescKey key{
        gmem_ptr, width_bytes, height_rows, box_w_bytes, box_h_rows, static_cast<int>(swizzle), device_id};
    thread_local TmaDescCache cache;
    TmaDescCache::Entry& slot = cache.entries[hash_tma_key(key) & (TmaDescCache::kSlots - 1u)];
    if (slot.valid && slot.key == key) {
        *tmap_out = slot.desc;
        return cudaSuccess;
    }

    cudaError_t err = cudaSuccess;
    PfnCuTensorMapEncodeTiled encode_fn = get_tma_encoder(&err);
    if (!encode_fn) return err;
    *tmap_out = CUtensorMap{};
    const cuuint64_t global_dim[2] = {width_bytes, height_rows};
    const cuuint64_t global_stride[1] = {width_bytes};
    const cuuint32_t box_dim[2] = {box_w_bytes, box_h_rows};
    const cuuint32_t elem_stride[2] = {1u, 1u};
    CUresult res = encode_fn(
        tmap_out,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2u,
        const_cast<void*>(gmem_ptr),
        global_dim,
        global_stride,
        box_dim,
        elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (res != CUDA_SUCCESS) {
        std::fprintf(stderr,
                     "[ERROR] cuTensorMapEncodeTiled failed (%d): ptr=%p w=%llu h=%llu box=(%u,%u)\n",
                     static_cast<int>(res),
                     gmem_ptr,
                     static_cast<unsigned long long>(width_bytes),
                     static_cast<unsigned long long>(height_rows),
                     box_w_bytes,
                     box_h_rows);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return cudaErrorInvalidValue;
    }
    slot.key = key;
    slot.desc = *tmap_out;
    slot.valid = true;
    return cudaSuccess;
}

// =============================================================================
// Low-Level sm_120a PTX Primitives (Warp-Level MMA + TMA + mbarrier + setmaxnreg)
// =============================================================================

__device__ __forceinline__ unsigned smem_u32_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ bool elect_one_sync() {
    unsigned pred = 0;
    asm volatile(
        "{\n"
        ".reg .pred P;\n"
        "elect.sync _|P, 0xFFFFFFFF;\n"
        "selp.b32 %0, 1, 0, P;\n"
        "}\n"
        : "=r"(pred));
    return pred != 0;
}

__device__ __forceinline__ void warpgroup_reg_alloc_224() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
}

__device__ __forceinline__ void warpgroup_reg_dealloc_48() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 48;\n" ::: "memory");
}

__device__ __forceinline__ void mbarrier_init(std::uint64_t* mbar, int arrive_count) {
    const unsigned addr = smem_u32_addr(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" : : "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void fence_mbarrier_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(std::uint64_t* mbar, unsigned tx_bytes) {
    const unsigned addr = smem_u32_addr(mbar);
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
        :
        : "r"(addr), "r"(tx_bytes)
        : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(std::uint64_t* mbar) {
    const unsigned addr = smem_u32_addr(mbar);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" : : "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(std::uint64_t* mbar, int phase) {
    const unsigned addr = smem_u32_addr(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n"
        "@!P1 bra.uni LAB_WAIT_%=;\n"
        "}\n"
        :
        : "r"(addr), "r"(phase)
        : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst,
    const CUtensorMap* tmap,
    int coord_x_bytes,
    int coord_y_rows,
    std::uint64_t* mbar) {
    const unsigned dst_addr = smem_u32_addr(smem_dst);
    const unsigned mbar_addr = smem_u32_addr(mbar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];\n"
        :
        : "r"(dst_addr), "l"(tmap), "r"(coord_x_bytes), "r"(coord_y_rows), "r"(mbar_addr)
        : "memory");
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

__device__ __forceinline__ unsigned swizzle_128b_offset(int row, int col_byte) {
    const int chunk = (col_byte >> 4) ^ (row & 7);
    return static_cast<unsigned>((row << 7) + (chunk << 4));
}

__device__ __forceinline__ int swizzle_64b_offset(int row, int col_byte) {
    const int seg = (col_byte >> 4) ^ ((row >> 1) & 3);
    return (row << 6) + (seg << 4);
}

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

__device__ __forceinline__ unsigned get_lane_u32(const uint4& v, int ks) {
    if (ks == 0) return v.x;
    if (ks == 1) return v.y;
    if (ks == 2) return v.z;
    return v.w;
}

// =============================================================================
// Guided Breakthrough Kernel v3:
//   Persistent Warp-Specialized TMA (384 threads: setmaxnreg 48 / 224) +
//   BK=256 (2x Unrolled Stage Loop for SF_BYTES=32 -> 128 OMMAs/iter, constant SMEM bases!) +
//   8 MMA Warps (4x2) + Smoothly Interleaved LDSM + Dedicated 18 KB Dual-Phase Epilogue SMEM
// =============================================================================

template <int BM, int BN, int STAGES, int SF_BYTES>
__launch_bounds__(384, 1)
__global__ void gemm_nvfp4_wb_tma_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const __grid_constant__ CUtensorMap tmap_sfa,
    const __grid_constant__ CUtensorMap tmap_sfb,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K,
    float alpha) {
    static_assert(BM == 128 && BN == 128);
    static_assert(STAGES == 2);
    static_assert(SF_BYTES == 16 || SF_BYTES == 32);

    constexpr int BK = 256;
    constexpr int BK_CODE_BYTES = 128;
    constexpr int WARP_M = BM / 4;            // 32
    constexpr int WARP_N = BN / 2;            // 64
    constexpr int MMA_M = WARP_M / 16;        // 2
    constexpr int MMA_N_PAIRS = WARP_N / 16;  // 4 (8 N-tiles of 8)
    constexpr int NUM_MMA_WARPS = 8;
    constexpr int EPI_STRIDE = WARP_N + 8;    // 72 bf16 = 144B (16B aligned, 0 bank conflict)
    constexpr unsigned kEpiHalfBytes = 4u * WARP_M * EPI_STRIDE * sizeof(__nv_bfloat16);  // 18,432 B

    constexpr unsigned kACodeStageBytes = BM * BK_CODE_BYTES;
    constexpr unsigned kBCodeStageBytes = BN * BK_CODE_BYTES;
    constexpr unsigned kASfSlotBytes = BM * SF_BYTES;
    constexpr unsigned kBSfSlotBytes = BN * SF_BYTES;
    constexpr int SF_SLOTS = 2;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    unsigned char* As_codes = smem_raw;
    unsigned char* Bs_codes = As_codes + static_cast<std::size_t>(STAGES) * kACodeStageBytes;
    unsigned char* As_sf = Bs_codes + static_cast<std::size_t>(STAGES) * kBCodeStageBytes;
    unsigned char* Bs_sf = As_sf + static_cast<std::size_t>(SF_SLOTS) * kASfSlotBytes;
    __nv_bfloat16* Epi_smem = reinterpret_cast<__nv_bfloat16*>(
        Bs_sf + static_cast<std::size_t>(SF_SLOTS) * kBSfSlotBytes);
    std::uint64_t* mbar_base = reinterpret_cast<std::uint64_t*>(
        reinterpret_cast<unsigned char*>(Epi_smem) + kEpiHalfBytes);
    std::uint64_t* full_mbar = mbar_base;
    std::uint64_t* empty_mbar = mbar_base + STAGES;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(&full_mbar[s], 1);
            mbarrier_init(&empty_mbar[s], NUM_MMA_WARPS);
        }
        fence_mbarrier_init();
    }
    __syncthreads();

    const int num_tiles_m = (M + BM - 1) / BM;
    const int num_tiles_n = (N + BN - 1) / BN;
    const int total_tiles = num_tiles_m * num_tiles_n;
    const int num_k_tiles = (K + BK - 1) / BK;

    // -------------------------------------------------------------------------
    // Producer Warpgroup: Warps 8..11 (deallocate to 48 regs -> frees 224 regs for MMA warps!)
    // -------------------------------------------------------------------------
    if (warp_id >= NUM_MMA_WARPS) {
        warpgroup_reg_dealloc_48();
        if (warp_id == NUM_MMA_WARPS && elect_one_sync()) {
            int stage = 0;
            int empty_phase = 1;
            int global_step = 0;

            for (int t_idx = static_cast<int>(blockIdx.x); t_idx < total_tiles;
                 t_idx += static_cast<int>(gridDim.x)) {
                int tile_m = 0, tile_n = 0;
                cta_swizzle_2d(t_idx, num_tiles_m, num_tiles_n, 8, tile_m, tile_n);
                const int bm = tile_m * BM;
                const int bn = tile_n * BN;

                for (int kt = 0; kt < num_k_tiles; ++kt) {
                    if (global_step >= STAGES) {
                        mbarrier_wait(&empty_mbar[stage], empty_phase);
                    }

                    unsigned char* a_dst = As_codes + static_cast<std::size_t>(stage) * kACodeStageBytes;
                    unsigned char* b_dst = Bs_codes + static_cast<std::size_t>(stage) * kBCodeStageBytes;
                    const int code_k_byte = kt * BK_CODE_BYTES;

                    if constexpr (SF_BYTES == 32) {
                        if ((kt & 1) == 0) {
                            const int sf_slot = (global_step >> 1) & 1;
                            unsigned char* as_dst = As_sf + static_cast<std::size_t>(sf_slot) * kASfSlotBytes;
                            unsigned char* bs_dst = Bs_sf + static_cast<std::size_t>(sf_slot) * kBSfSlotBytes;
                            const int sf_k_byte = kt * 16;
                            constexpr unsigned kTxBytesWithSf =
                                kACodeStageBytes + kBCodeStageBytes + kASfSlotBytes + kBSfSlotBytes;
                            mbarrier_arrive_expect_tx(&full_mbar[stage], kTxBytesWithSf);
                            tma_load_2d(a_dst, &tmap_a, code_k_byte, bm, &full_mbar[stage]);
                            tma_load_2d(b_dst, &tmap_b, code_k_byte, bn, &full_mbar[stage]);
                            tma_load_2d(as_dst, &tmap_sfa, sf_k_byte, bm, &full_mbar[stage]);
                            tma_load_2d(bs_dst, &tmap_sfb, sf_k_byte, bn, &full_mbar[stage]);
                        } else {
                            constexpr unsigned kTxBytesCodesOnly = kACodeStageBytes + kBCodeStageBytes;
                            mbarrier_arrive_expect_tx(&full_mbar[stage], kTxBytesCodesOnly);
                            tma_load_2d(a_dst, &tmap_a, code_k_byte, bm, &full_mbar[stage]);
                            tma_load_2d(b_dst, &tmap_b, code_k_byte, bn, &full_mbar[stage]);
                        }
                    } else {
                        unsigned char* as_dst = As_sf + static_cast<std::size_t>(stage) * kASfSlotBytes;
                        unsigned char* bs_dst = Bs_sf + static_cast<std::size_t>(stage) * kBSfSlotBytes;
                        const int sf_k_byte = kt * 16;
                        constexpr unsigned kTxBytesAll =
                            kACodeStageBytes + kBCodeStageBytes + kASfSlotBytes + kBSfSlotBytes;
                        mbarrier_arrive_expect_tx(&full_mbar[stage], kTxBytesAll);
                        tma_load_2d(a_dst, &tmap_a, code_k_byte, bm, &full_mbar[stage]);
                        tma_load_2d(b_dst, &tmap_b, code_k_byte, bn, &full_mbar[stage]);
                        tma_load_2d(as_dst, &tmap_sfa, sf_k_byte, bm, &full_mbar[stage]);
                        tma_load_2d(bs_dst, &tmap_sfb, sf_k_byte, bn, &full_mbar[stage]);
                    }

                    ++global_step;
                    stage ^= 1;
                    if (stage == 0) {
                        empty_phase ^= 1;
                    }
                }
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Consumer Warpgroups: Warps 0..7 (4x2 MMA warps, 224 regs/thread via setmaxnreg!)
    // -------------------------------------------------------------------------
    warpgroup_reg_alloc_224();

    const int warp_m = warp_id >> 1;  // 0..3
    const int warp_n = warp_id & 1;   // 0..1

    const int mat = lane >> 3;
    const int a_row_off = (lane & 7) + ((mat & 1) << 3);
    const int a_col_off = (mat >> 1) << 4;
    const int b_row_off = (lane & 7) + ((mat >> 1) << 3);
    const int b_col_off = (mat & 1) << 4;
    const int sfa_row_off = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row_off = lane >> 2;

    const unsigned a_ld_off0 = swizzle_128b_offset(warp_m * WARP_M + a_row_off, a_col_off);
    const unsigned b_ld_off0 = swizzle_128b_offset(warp_n * WARP_N + b_row_off, b_col_off);
    const unsigned a_stage_base = smem_u32_addr(As_codes);
    const unsigned b_stage_base = smem_u32_addr(Bs_codes);

    const int a_sf_row_base = warp_m * WARP_M + sfa_row_off;
    const int b_sf_row_base = warp_n * WARP_N + sfb_row_off;

    const int group_id = lane >> 2;
    const int t_in_group = lane & 3;
    const int epi_r_sub = lane >> 3;
    const int epi_c_off = (lane & 7) << 3;
    const bool d_aligned_16 = ((reinterpret_cast<std::uintptr_t>(D) & 15u) == 0u) && ((N & 7) == 0);
    __nv_bfloat16* warp_epi = Epi_smem + static_cast<std::size_t>(warp_id & 3) * (WARP_M * EPI_STRIDE);

    int stage = 0;
    int full_phase = 0;
    int sf_slot = 0;

    // Helper: Execute 1 complete BK=256 stage (64 OMMAs) with smoothly interleaved LDSMs!
    auto run_stage = [&](float acc[MMA_M][MMA_N_PAIRS * 2][4],
                         int st,
                         int fphase,
                         const unsigned char* as_cur,
                         const unsigned char* bs_cur) {
        mbarrier_wait(&full_mbar[st], fphase);

        const unsigned a_sbase = a_stage_base + static_cast<unsigned>(st) * kACodeStageBytes;
        const unsigned b_sbase = b_stage_base + static_cast<unsigned>(st) * kBCodeStageBytes;

        uint4 a_sf4[MMA_M];
        uint4 b_sf4[MMA_N_PAIRS * 2];
        unsigned a_reg[2][MMA_M][4];
        unsigned b_reg[2][MMA_N_PAIRS][4];

        // Prefetch ks=0 codes + all 4-k64 scales (interleaving A/B codes & scales)
        {
            const unsigned a_addr0 = a_sbase + a_ld_off0;
            const unsigned b_addr0 = b_sbase + b_ld_off0;
#pragma unroll
            for (int mi = 0; mi < MMA_M; ++mi) {
                ldmatrix_x4(a_reg[0][mi][0], a_reg[0][mi][1], a_reg[0][mi][2], a_reg[0][mi][3],
                            a_addr0 + static_cast<unsigned>(mi) * 2048u);
                a_sf4[mi] = *reinterpret_cast<const uint4*>(as_cur + (a_sf_row_base + mi * 16) * SF_BYTES);
            }
#pragma unroll
            for (int np = 0; np < MMA_N_PAIRS; ++np) {
                ldmatrix_x4(b_reg[0][np][0], b_reg[0][np][1], b_reg[0][np][2], b_reg[0][np][3],
                            b_addr0 + static_cast<unsigned>(np) * 2048u);
                b_sf4[np * 2 + 0] = *reinterpret_cast<const uint4*>(bs_cur + (b_sf_row_base + (np * 2 + 0) * 8) * SF_BYTES);
                b_sf4[np * 2 + 1] = *reinterpret_cast<const uint4*>(bs_cur + (b_sf_row_base + (np * 2 + 1) * 8) * SF_BYTES);
            }
        }

        // ks = 0, 1, 2, 3: Smoothly interleave ks+1's 6 LDSMs across the 16 OMMAs of ks!
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int cur = ks & 1;
            const int nxt = cur ^ 1;
            const unsigned a_addr_nxt = a_sbase + (a_ld_off0 ^ (static_cast<unsigned>(ks + 1) << 5));
            const unsigned b_addr_nxt = b_sbase + (b_ld_off0 ^ (static_cast<unsigned>(ks + 1) << 5));
            const unsigned sfa0 = get_lane_u32(a_sf4[0], ks);
            const unsigned sfa1 = get_lane_u32(a_sf4[1], ks);

            // mi = 0 across all 4 np (8 OMMAs), interleaving B(ks+1) LDSMs
#pragma unroll
            for (int np = 0; np < MMA_N_PAIRS; ++np) {
                const unsigned sfb0 = get_lane_u32(b_sf4[np * 2 + 0], ks);
                const unsigned sfb1 = get_lane_u32(b_sf4[np * 2 + 1], ks);
                mma_sync_m16n8k64_nvfp4(
                    acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                    acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                    a_reg[cur][0][0], a_reg[cur][0][1], a_reg[cur][0][2], a_reg[cur][0][3],
                    b_reg[cur][np][0], b_reg[cur][np][1], sfa0, sfb0);
                mma_sync_m16n8k64_nvfp4(
                    acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                    acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                    a_reg[cur][0][0], a_reg[cur][0][1], a_reg[cur][0][2], a_reg[cur][0][3],
                    b_reg[cur][np][2], b_reg[cur][np][3], sfa0, sfb1);
                if (ks < 3) {
                    ldmatrix_x4(b_reg[nxt][np][0], b_reg[nxt][np][1], b_reg[nxt][np][2], b_reg[nxt][np][3],
                                b_addr_nxt + static_cast<unsigned>(np) * 2048u);
                }
            }

            // mi = 1 across all 4 np (8 OMMAs), interleaving A(ks+1) LDSMs
#pragma unroll
            for (int np = 0; np < MMA_N_PAIRS; ++np) {
                const unsigned sfb0 = get_lane_u32(b_sf4[np * 2 + 0], ks);
                const unsigned sfb1 = get_lane_u32(b_sf4[np * 2 + 1], ks);
                mma_sync_m16n8k64_nvfp4(
                    acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1],
                    acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                    a_reg[cur][1][0], a_reg[cur][1][1], a_reg[cur][1][2], a_reg[cur][1][3],
                    b_reg[cur][np][0], b_reg[cur][np][1], sfa1, sfb0);
                mma_sync_m16n8k64_nvfp4(
                    acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1],
                    acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                    a_reg[cur][1][0], a_reg[cur][1][1], a_reg[cur][1][2], a_reg[cur][1][3],
                    b_reg[cur][np][2], b_reg[cur][np][3], sfa1, sfb1);
                if (ks < 3 && np < MMA_M) {
                    ldmatrix_x4(a_reg[nxt][np][0], a_reg[nxt][np][1], a_reg[nxt][np][2], a_reg[nxt][np][3],
                                a_addr_nxt + static_cast<unsigned>(np) * 2048u);
                }
            }
        }

        __syncwarp();
        // Order consumer generic-proxy SMEM reads (ldmatrix / uint4) before producer async-proxy TMA refill.
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        if (elect_one_sync()) {
            mbarrier_arrive(&empty_mbar[st]);
        }
    };

    for (int t_idx = static_cast<int>(blockIdx.x); t_idx < total_tiles;
         t_idx += static_cast<int>(gridDim.x)) {
        int tile_m = 0, tile_n = 0;
        cta_swizzle_2d(t_idx, num_tiles_m, num_tiles_n, 8, tile_m, tile_n);
        const int bm = tile_m * BM;
        const int bn = tile_n * BN;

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

        if constexpr (SF_BYTES == 32) {
            // 2x unrolled K-loop: num_k_tiles is guaranteed even (K % 512 == 0).
            // Stage 0 and Stage 1 addresses are compile-time constants!
            for (int kt = 0; kt < num_k_tiles; kt += 2) {
                const unsigned char* as_slot = As_sf + static_cast<std::size_t>(sf_slot) * kASfSlotBytes;
                const unsigned char* bs_slot = Bs_sf + static_cast<std::size_t>(sf_slot) * kBSfSlotBytes;
                run_stage(acc, 0, full_phase, as_slot, bs_slot);
                run_stage(acc, 1, full_phase, as_slot + 16, bs_slot + 16);
                full_phase ^= 1;
                sf_slot ^= 1;
            }
        } else {
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                const unsigned char* as_cur = As_sf + static_cast<std::size_t>(stage) * kASfSlotBytes;
                const unsigned char* bs_cur = Bs_sf + static_cast<std::size_t>(stage) * kBSfSlotBytes;
                run_stage(acc, stage, full_phase, as_cur, bs_cur);
                stage ^= 1;
                if (stage == 0) {
                    full_phase ^= 1;
                }
            }
        }

        // ---------------------------------------------------------------------
        // Dedicated 18 KB Dual-Phase Epilogue (100% Overlapped with Next Tile's TMA!)
        // ---------------------------------------------------------------------
        const bool full_tile = d_aligned_16 && (bm + BM <= M) && (bn + BN <= N);

        if (full_tile) {
            const int g_row_base = bm + warp_m * WARP_M + epi_r_sub;
            const int g_col = bn + warp_n * WARP_N + epi_c_off;

            auto do_warp_epi = [&]() {
#pragma unroll
                for (int mi = 0; mi < MMA_M; ++mi) {
                    const int r0 = mi * 16 + group_id;
                    const int r1 = r0 + 8;
#pragma unroll
                    for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni) {
                        const int c = ni * 8 + t_in_group * 2;
                        *reinterpret_cast<__nv_bfloat162*>(warp_epi + r0 * EPI_STRIDE + c) =
                            __floats2bfloat162_rn(acc[mi][ni][0] * alpha, acc[mi][ni][1] * alpha);
                        *reinterpret_cast<__nv_bfloat162*>(warp_epi + r1 * EPI_STRIDE + c) =
                            __floats2bfloat162_rn(acc[mi][ni][2] * alpha, acc[mi][ni][3] * alpha);
                    }
                }
                __syncwarp();
#pragma unroll
                for (int rb = 0; rb < WARP_M; rb += 4) {
                    const uint4 vec = *reinterpret_cast<const uint4*>(
                        warp_epi + (rb + epi_r_sub) * EPI_STRIDE + epi_c_off);
                    *reinterpret_cast<uint4*>(
                        D + static_cast<std::size_t>(g_row_base + rb) * static_cast<std::size_t>(N) + g_col) = vec;
                }
            };

            if (warp_id < 4) {
                do_warp_epi();
            }
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            if (warp_id >= 4) {
                do_warp_epi();
            }
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
        } else {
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
                        if (row0 < M) *reinterpret_cast<__nv_bfloat162*>(d_row0 + col) = __floats2bfloat162_rn(c0, c1);
                        if (row1 < M) *reinterpret_cast<__nv_bfloat162*>(d_row1 + col) = __floats2bfloat162_rn(c2, c3);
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
    }
}

// =============================================================================
// Exact Safe Fallback for K % 64 == 0 && K % 256 != 0 (e.g. adversarial 137x263x192)
// =============================================================================
__launch_bounds__(128, 2)
__global__ void gemm_nvfp4_wb_fallback_kernel(
    const std::uint8_t* __restrict__ A_fp4,
    const std::uint8_t* __restrict__ A_scales,
    const std::uint8_t* __restrict__ B_fp4,
    const std::uint8_t* __restrict__ B_scales,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K,
    float alpha) {
    constexpr int BM = 64, BN = 128, BK = 128, BK_CODE_BYTES = 64, BK_SF_U32 = 2, STAGES = 2;
    constexpr int WARP_M = BM / 2, WARP_N = BN / 2;
    constexpr int MMA_M = WARP_M / 16, MMA_N_PAIRS = WARP_N / 16;
    constexpr int A_PASSES = BM / 32, B_PASSES = BN / 32;
    constexpr unsigned kACodeStageBytes = BM * BK_CODE_BYTES;
    constexpr unsigned kBCodeStageBytes = BN * BK_CODE_BYTES;
    constexpr unsigned kASfStageBytes = BM * BK_SF_U32 * 4;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    unsigned char* As_codes = smem_raw;
    unsigned char* Bs_codes = As_codes + STAGES * kACodeStageBytes;
    std::uint32_t* As_sf = reinterpret_cast<std::uint32_t*>(Bs_codes + STAGES * kBCodeStageBytes);
    std::uint32_t* Bs_sf = reinterpret_cast<std::uint32_t*>(
        reinterpret_cast<unsigned char*>(As_sf) + STAGES * kASfStageBytes);

    int tile_m = 0, tile_n = 0;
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

    const int k_code_bytes = K >> 1;
    const int k_sf_bytes = K >> 4;
    const std::size_t code_stride = static_cast<std::size_t>(k_code_bytes);
    const std::size_t sf_stride = static_cast<std::size_t>(k_sf_bytes);

    const int sf_row0 = tid >> 1;
    const int sf_ks = tid & 1;

    auto issue_stage = [&](int stage, int kt) {
        const int gk_byte = kt * BK_CODE_BYTES + load_col_byte;
        const bool code_k_ok = (gk_byte < k_code_bytes);
        const std::size_t code_off = code_k_ok ? static_cast<std::size_t>(gk_byte) : 0ULL;

        unsigned char* a_dst = As_codes + stage * kACodeStageBytes + dst_g2s0;
        unsigned char* b_dst = Bs_codes + stage * kBCodeStageBytes + dst_g2s0;

#pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int gm = bm + load_row0 + p * 32;
            const bool valid = (gm < M) && code_k_ok;
            const void* src = valid ? static_cast<const void*>(A_fp4 + static_cast<std::size_t>(gm) * code_stride + code_off)
                                    : static_cast<const void*>(A_fp4);
            cp_async_cg_16(a_dst + p * 2048, src, valid);
        }
#pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int gn = bn + load_row0 + p * 32;
            const bool valid = (gn < N) && code_k_ok;
            const void* src = valid ? static_cast<const void*>(B_fp4 + static_cast<std::size_t>(gn) * code_stride + code_off)
                                    : static_cast<const void*>(B_fp4);
            cp_async_cg_16(b_dst + p * 2048, src, valid);
        }

        const int gsf_byte = kt * 8 + sf_ks * 4;
        const bool sf_k_ok = (gsf_byte < k_sf_bytes);
        const std::size_t sf_off = sf_k_ok ? static_cast<std::size_t>(gsf_byte) : 0ULL;

        std::uint32_t* a_sf_dst = As_sf + stage * (BM * BK_SF_U32);
        std::uint32_t* b_sf_dst = Bs_sf + stage * (BN * BK_SF_U32);

        const int gm0 = bm + sf_row0;
        const bool va0 = (gm0 < M) && sf_k_ok;
        cp_async_ca_4(a_sf_dst + sf_row0 * 2 + sf_ks,
                      va0 ? static_cast<const void*>(A_scales + static_cast<std::size_t>(gm0) * sf_stride + sf_off)
                          : static_cast<const void*>(A_scales),
                      va0);

        const int gn0 = bn + sf_row0;
        const bool vb0 = (gn0 < N) && sf_k_ok;
        cp_async_ca_4(b_sf_dst + sf_row0 * 2 + sf_ks,
                      vb0 ? static_cast<const void*>(B_scales + static_cast<std::size_t>(gn0) * sf_stride + sf_off)
                          : static_cast<const void*>(B_scales),
                      vb0);

        const int gn1 = gn0 + 64;
        const bool vb1 = (gn1 < N) && sf_k_ok;
        cp_async_ca_4(b_sf_dst + (sf_row0 + 64) * 2 + sf_ks,
                      vb1 ? static_cast<const void*>(B_scales + static_cast<std::size_t>(gn1) * sf_stride + sf_off)
                          : static_cast<const void*>(B_scales),
                      vb1);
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
    for (int mi = 0; mi < MMA_M; ++mi)
#pragma unroll
        for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int num_k_tiles = (K + BK - 1) / BK;
    if (num_k_tiles > 0) issue_stage(0, 0);
    cp_async_commit();

    int stage_cur = 0, stage_pref = 1;
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        cp_async_wait_group<0>();
        __syncthreads();

        if (kt + 1 < num_k_tiles) issue_stage(stage_pref, kt + 1);
        cp_async_commit();

        const unsigned a_sc = a_stage_base + stage_cur * kACodeStageBytes;
        const unsigned b_sc = b_stage_base + stage_cur * kBCodeStageBytes;
        const unsigned a_cur_ks[2] = {a_sc + a_ld_off0, a_sc + (a_ld_off0 ^ 32u)};
        const unsigned b_cur_ks[2] = {b_sc + b_ld_off0, b_sc + (b_ld_off0 ^ 32u)};
        const std::uint32_t* a_sf_cur = As_sf + stage_cur * (BM * BK_SF_U32);
        const std::uint32_t* b_sf_cur = Bs_sf + stage_cur * (BN * BK_SF_U32);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            unsigned a_reg[MMA_M][4];
            unsigned a_sf[MMA_M];
#pragma unroll
            for (int mi = 0; mi < MMA_M; ++mi) {
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                            a_cur_ks[ks] + static_cast<unsigned>(mi) * 1024u);
                a_sf[mi] = a_sf_cur[(warp_m * WARP_M + mi * 16 + sfa_row_off) * 2 + ks];
            }
#pragma unroll
            for (int np = 0; np < MMA_N_PAIRS; ++np) {
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, b_cur_ks[ks] + static_cast<unsigned>(np) * 1024u);
                const unsigned bsf0 = b_sf_cur[(warp_n * WARP_N + np * 16 + 0 + sfb_row_off) * 2 + ks];
                const unsigned bsf1 = b_sf_cur[(warp_n * WARP_N + np * 16 + 8 + sfb_row_off) * 2 + ks];
#pragma unroll
                for (int mi = 0; mi < MMA_M; ++mi) {
                    mma_sync_m16n8k64_nvfp4(
                        acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                        acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        b0, b1, a_sf[mi], bsf0);
                    mma_sync_m16n8k64_nvfp4(
                        acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                        acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        b2, b3, a_sf[mi], bsf1);
                }
            }
        }
        stage_cur ^= 1;
        stage_pref ^= 1;
    }
    cp_async_wait_group<0>();

    const int group_id = lane >> 2;
    const int t_in_group = lane & 3;
#pragma unroll
    for (int mi = 0; mi < MMA_M; ++mi) {
        const int row0 = bm + warp_m * WARP_M + mi * 16 + group_id;
        const int row1 = row0 + 8;
        __nv_bfloat16* d_row0 = D + static_cast<std::size_t>(row0) * static_cast<std::size_t>(N);
        __nv_bfloat16* d_row1 = D + static_cast<std::size_t>(row1) * static_cast<std::size_t>(N);
#pragma unroll
        for (int ni = 0; ni < MMA_N_PAIRS * 2; ++ni) {
            const int col = bn + warp_n * WARP_N + ni * 8 + t_in_group * 2;
            if (row0 < M) {
                if (col < N) d_row0[col] = __float2bfloat16(acc[mi][ni][0] * alpha);
                if (col + 1 < N) d_row0[col + 1] = __float2bfloat16(acc[mi][ni][1] * alpha);
            }
            if (row1 < M) {
                if (col < N) d_row1[col] = __float2bfloat16(acc[mi][ni][2] * alpha);
                if (col + 1 < N) d_row1[col + 1] = __float2bfloat16(acc[mi][ni][3] * alpha);
            }
        }
    }
}

template <typename KernelFn>
cudaError_t configure_smem_for_device(
    KernelFn kernel,
    std::size_t smem_bytes,
    int device_id,
    std::atomic<bool> (&configured)[qwen4::hw::kMaxCachedDevices]) {
    if (device_id >= 0 && device_id < qwen4::hw::kMaxCachedDevices) {
        if (configured[device_id].load(std::memory_order_acquire)) {
            return cudaSuccess;
        }
    }
    CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    if (device_id >= 0 && device_id < qwen4::hw::kMaxCachedDevices) {
        configured[device_id].store(true, std::memory_order_release);
    }
    return cudaSuccess;
}

template <int SF_BYTES>
cudaError_t launch_wb_tma_persistent(
    const std::uint8_t* A_fp4,
    const std::uint8_t* A_scales,
    const std::uint8_t* B_fp4,
    const std::uint8_t* B_scales,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    float alpha,
    int device_id,
    cudaStream_t stream) {
    constexpr int BM = 128, BN = 128, STAGES = 2, SF_SLOTS = 2;
    constexpr std::size_t kEpiHalfBytes = 4ULL * 32ULL * 72ULL * sizeof(__nv_bfloat16);  // 18,432 B
    constexpr std::size_t kSmemBytes =
        static_cast<std::size_t>(STAGES) * (BM + BN) * 128 +
        static_cast<std::size_t>(SF_SLOTS) * (BM + BN) * SF_BYTES +
        kEpiHalfBytes + 128;

    static std::atomic<bool> configured[qwen4::hw::kMaxCachedDevices];
    CUDA_RETURN_IF_ERROR(configure_smem_for_device(
        gemm_nvfp4_wb_tma_kernel<BM, BN, STAGES, SF_BYTES>, kSmemBytes, device_id, configured));

    const std::uint64_t k_code_bytes = static_cast<std::uint64_t>(K >> 1);
    const std::uint64_t k_sf_bytes = static_cast<std::uint64_t>(K >> 4);

    alignas(64) CUtensorMap tmap_a{}, tmap_b{}, tmap_sfa{}, tmap_sfb{};
    CUDA_RETURN_IF_ERROR(make_tma_desc_2d(
        &tmap_a, device_id, A_fp4, k_code_bytes, static_cast<std::uint64_t>(M), 128u, static_cast<std::uint32_t>(BM),
        CU_TENSOR_MAP_SWIZZLE_128B));
    CUDA_RETURN_IF_ERROR(make_tma_desc_2d(
        &tmap_b, device_id, B_fp4, k_code_bytes, static_cast<std::uint64_t>(N), 128u, static_cast<std::uint32_t>(BN),
        CU_TENSOR_MAP_SWIZZLE_128B));
    CUDA_RETURN_IF_ERROR(make_tma_desc_2d(
        &tmap_sfa, device_id, A_scales, k_sf_bytes, static_cast<std::uint64_t>(M), static_cast<std::uint32_t>(SF_BYTES),
        static_cast<std::uint32_t>(BM), CU_TENSOR_MAP_SWIZZLE_NONE));
    CUDA_RETURN_IF_ERROR(make_tma_desc_2d(
        &tmap_sfb, device_id, B_scales, k_sf_bytes, static_cast<std::uint64_t>(N), static_cast<std::uint32_t>(SF_BYTES),
        static_cast<std::uint32_t>(BN), CU_TENSOR_MAP_SWIZZLE_NONE));

    int sm_count = 0;
    CUDA_RETURN_IF_ERROR(qwen4::hw::query_sm_count(&sm_count, device_id));
    const int total_tiles = qwen4::div_up(M, BM) * qwen4::div_up(N, BN);
    const int num_ctas = (total_tiles < sm_count) ? total_tiles : sm_count;
    const dim3 grid(num_ctas);
    gemm_nvfp4_wb_tma_kernel<BM, BN, STAGES, SF_BYTES><<<grid, 384, kSmemBytes, stream>>>(
        tmap_a, tmap_b, tmap_sfa, tmap_sfb, D, M, N, K, alpha);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return cudaSuccess;
}

}  // namespace

cudaError_t gemm_nvfp4_wb(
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
    if (M <= 0 || N <= 0 || K <= 0) return cudaSuccess;
    if ((K & 63) != 0) {
        std::fprintf(stderr, "[ERROR] gemm_nvfp4_wb requires K %% 64 == 0 (got K=%d)\n", K);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return cudaErrorInvalidValue;
    }

    int device_id = 0;
    CUDA_RETURN_IF_ERROR(cudaGetDevice(&device_id));

    const bool ptrs_aligned_16 =
        ((reinterpret_cast<std::uintptr_t>(A_fp4) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(B_fp4) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(A_scales) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(B_scales) & 15u) == 0u);

    if (ptrs_aligned_16 && (K & 511) == 0) {
        return launch_wb_tma_persistent<32>(A_fp4, A_scales, B_fp4, B_scales, D, M, N, K, alpha, device_id, stream);
    }

    if (ptrs_aligned_16 && (K & 255) == 0) {
        return launch_wb_tma_persistent<16>(A_fp4, A_scales, B_fp4, B_scales, D, M, N, K, alpha, device_id, stream);
    }

    constexpr int BM = 64, BN = 128, STAGES = 2;
    constexpr std::size_t kSmem = static_cast<std::size_t>(STAGES) * (BM + BN) * (64 + 8);
    static std::atomic<bool> fb_configured[qwen4::hw::kMaxCachedDevices];
    CUDA_RETURN_IF_ERROR(configure_smem_for_device(gemm_nvfp4_wb_fallback_kernel, kSmem, device_id, fb_configured));
    const dim3 grid(qwen4::div_up(M, BM) * qwen4::div_up(N, BN));
    gemm_nvfp4_wb_fallback_kernel<<<grid, 128, kSmem, stream>>>(
        A_fp4, A_scales, B_fp4, B_scales, D, M, N, K, alpha);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return cudaSuccess;
}
