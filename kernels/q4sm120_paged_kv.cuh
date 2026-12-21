#pragma once

#include "qwen4_sm120/common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// =============================================================================
// Two-Tier (GPU Hot + Pinned Mapped Host Cold) Paged KV Cache (BF16 / FP8 / Q4)
//
// Designed for 128K-native (structurally 1M-capable, zero hardcoded seq cap)
// Qwen4-35B-A3B inference on RTX 5060 Ti 16 GB VRAM + 15 GiB Host RAM:
//   - Page granularity: kKvPageTokens = 16 (= 4 QSA indexer groups of 4 tokens,
//     guaranteeing zero cross-page straddling for any QSA block).
//   - Storage formats:
//       * BF16     : 2,048 B/tok/layer (exact baseline parity mode)
//       * FP8_E4M3 : 1,088 B/tok/layer (per-32 FP16 scale; 1.33 GiB @ 128K 10L)
//       * Q4_0     :   576 B/tok/layer (per-32 FP16 scale; 720 MiB @ 128K 10L)
//   - Two-tier physical page IDs:
//       * pid in [0, num_gpu_pages)               -> GPU VRAM hot tier
//       * pid in [num_gpu_pages, total_pages)     -> Pinned GPU-mapped Host RAM
//     Preventing silent WDDM shared-memory paging while enabling zero-copy
//     device reads of cold blocks selected by the QSA Indexer.
//   - Refcounted pages support zero-copy CoW shared System Prompt prefix caching.
//
// Core linkage: libcudart ONLY. Zero std::exit(). All kernels 0 stack / 0 spill.
// =============================================================================

namespace qwen4::paged_kv {

constexpr int kKvPageTokens     = 16;   // 16 tokens = 4 QSA blocks of 4 tokens
constexpr int kKvScaleGroup     = 32;   // 32 dims per FP16 scale group
constexpr int kDefaultQsaLayers = 10;
constexpr int kDefaultQsaHkv    = 2;
constexpr int kDefaultQsaHeadD  = 256;
constexpr int kDefaultRotaryDim = 64;

enum class KvStorageFormat : std::uint32_t {
    BF16     = 0u,  // 2 B/elem, no scale plane
    FP8_E4M3 = 1u,  // 1 B/elem E4M3FN + per-32 FP16 scale
    Q4_0     = 2u,  // 0.5 B/elem symmetric int4 (q + 8 in [0..15]) + per-32 FP16 scale
};

inline const char* kv_format_name(KvStorageFormat fmt) {
    switch (fmt) {
        case KvStorageFormat::BF16:     return "bf16";
        case KvStorageFormat::FP8_E4M3: return "fp8_e4m3";
        case KvStorageFormat::Q4_0:     return "q4_0";
        default:                        return "unknown";
    }
}

__host__ __device__ __forceinline__ std::size_t kv_head_data_bytes(KvStorageFormat fmt, int head_dim) {
    switch (fmt) {
        case KvStorageFormat::BF16:     return static_cast<std::size_t>(head_dim) * 2u;
        case KvStorageFormat::FP8_E4M3: return static_cast<std::size_t>(head_dim);
        case KvStorageFormat::Q4_0:     return static_cast<std::size_t>(head_dim >> 1);
        default:                        return 0u;
    }
}

__host__ __device__ __forceinline__ std::size_t kv_head_scale_count(KvStorageFormat fmt, int head_dim) {
    return (fmt == KvStorageFormat::BF16) ? 0u : static_cast<std::size_t>(head_dim / kKvScaleGroup);
}

__host__ __device__ __forceinline__ std::size_t kv_page_data_bytes_per_plane(
    KvStorageFormat fmt, int num_kv_heads, int head_dim) {
    return static_cast<std::size_t>(kKvPageTokens) *
           static_cast<std::size_t>(num_kv_heads) *
           kv_head_data_bytes(fmt, head_dim);
}

__host__ __device__ __forceinline__ std::size_t kv_page_scale_bytes_per_plane(
    KvStorageFormat fmt, int num_kv_heads, int head_dim) {
    return static_cast<std::size_t>(kKvPageTokens) *
           static_cast<std::size_t>(num_kv_heads) *
           kv_head_scale_count(fmt, head_dim) * sizeof(std::uint16_t);
}

// =============================================================================
// Device-Side FP64 RoPE & Unified Codec Primitives (0 B stack / 0 spill)
// =============================================================================
#ifdef __CUDACC__

// Full FP64 frequency + FP64 Cody-Waite range reduction mod 2*pi -> hardware __sincosf.
// Accurate across full 1M native context (rope_theta = 1e7, partial_rotary_dim = 64).
__device__ __forceinline__ void rope_sincos_f64(
    int pos,
    int pair_idx,
    int rotary_dim,
    double rope_theta,
    float* s_out,
    float* c_out) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647692;
    const double exp_arg = -2.0 * static_cast<double>(pair_idx) / static_cast<double>(rotary_dim);
    const double freq_d  = pow(rope_theta, exp_arg);
    const double ang_d   = static_cast<double>(pos) * freq_d;
    const float  ang_r   = static_cast<float>(ang_d - rint(ang_d * kInvTwoPi) * kTwoPi);
    __sincosf(ang_r, s_out, c_out);
}

__device__ __forceinline__ std::uint16_t cvt_f32x2_to_e4m3x2_kv(float lo, float hi) {
    std::uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float2 cvt_e4m3x2_to_f32x2_kv(std::uint16_t pair) {
    unsigned h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_bits) : "h"(pair));
    __half2 h2;
    std::memcpy(&h2, &h2_bits, sizeof(h2));
    return __half22float2(h2);
}

#endif  // __CUDACC__

// =============================================================================
// Trivially-Copyable Per-Layer Device View (Unified GPU Hot + Mapped Host Cold)
// =============================================================================
struct PagedKvLayerDeviceView {
    std::uint8_t*   gpu_k_data     = nullptr;
    std::uint8_t*   gpu_v_data     = nullptr;
    std::uint16_t*  gpu_k_scales   = nullptr;
    std::uint16_t*  gpu_v_scales   = nullptr;
    std::uint8_t*   host_k_data    = nullptr;  // GPU-mapped pinned host pointer
    std::uint8_t*   host_v_data    = nullptr;
    std::uint16_t*  host_k_scales  = nullptr;
    std::uint16_t*  host_v_scales  = nullptr;
    int             num_gpu_pages  = 0;
    int             num_host_pages = 0;
    int             num_kv_heads   = kDefaultQsaHkv;
    int             head_dim       = kDefaultQsaHeadD;
    KvStorageFormat format         = KvStorageFormat::FP8_E4M3;

    __host__ __device__ __forceinline__ bool valid() const {
        return (gpu_k_data != nullptr && gpu_v_data != nullptr && num_gpu_pages > 0) ||
               (host_k_data != nullptr && host_v_data != nullptr && num_host_pages > 0);
    }

    __host__ __device__ __forceinline__ std::uint8_t* k_row_ptr(int pid, int slot, int kh) const {
        const std::size_t row_b  = kv_head_data_bytes(format, head_dim);
        const std::size_t page_b = kv_page_data_bytes_per_plane(format, num_kv_heads, head_dim);
        const std::size_t sub    = (static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_kv_heads) +
                                    static_cast<std::size_t>(kh)) * row_b;
        if (pid < num_gpu_pages) {
            return gpu_k_data + static_cast<std::size_t>(pid) * page_b + sub;
        }
        return host_k_data + static_cast<std::size_t>(pid - num_gpu_pages) * page_b + sub;
    }

    __host__ __device__ __forceinline__ std::uint8_t* v_row_ptr(int pid, int slot, int kh) const {
        const std::size_t row_b  = kv_head_data_bytes(format, head_dim);
        const std::size_t page_b = kv_page_data_bytes_per_plane(format, num_kv_heads, head_dim);
        const std::size_t sub    = (static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_kv_heads) +
                                    static_cast<std::size_t>(kh)) * row_b;
        if (pid < num_gpu_pages) {
            return gpu_v_data + static_cast<std::size_t>(pid) * page_b + sub;
        }
        return host_v_data + static_cast<std::size_t>(pid - num_gpu_pages) * page_b + sub;
    }

    __host__ __device__ __forceinline__ std::uint16_t* k_scale_ptr(int pid, int slot, int kh) const {
        const std::size_t sc_cnt  = kv_head_scale_count(format, head_dim);
        const std::size_t page_sc = static_cast<std::size_t>(kKvPageTokens) *
                                    static_cast<std::size_t>(num_kv_heads) * sc_cnt;
        const std::size_t sub     = (static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_kv_heads) +
                                     static_cast<std::size_t>(kh)) * sc_cnt;
        if (pid < num_gpu_pages) {
            return gpu_k_scales + static_cast<std::size_t>(pid) * page_sc + sub;
        }
        return host_k_scales + static_cast<std::size_t>(pid - num_gpu_pages) * page_sc + sub;
    }

    __host__ __device__ __forceinline__ std::uint16_t* v_scale_ptr(int pid, int slot, int kh) const {
        const std::size_t sc_cnt  = kv_head_scale_count(format, head_dim);
        const std::size_t page_sc = static_cast<std::size_t>(kKvPageTokens) *
                                    static_cast<std::size_t>(num_kv_heads) * sc_cnt;
        const std::size_t sub     = (static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_kv_heads) +
                                     static_cast<std::size_t>(kh)) * sc_cnt;
        if (pid < num_gpu_pages) {
            return gpu_v_scales + static_cast<std::size_t>(pid) * page_sc + sub;
        }
        return host_v_scales + static_cast<std::size_t>(pid - num_gpu_pages) * page_sc + sub;
    }
};

#ifdef __CUDACC__
// Warp-level (32 lanes, 8 contiguous dims per lane: [lane*8 .. lane*8 + 7])
// load & decode of a single 256-dim KV vector from PagedKvLayerDeviceView!
__device__ __forceinline__ void paged_kv_load_vec8_f32(
    const PagedKvLayerDeviceView& view,
    bool is_value,
    int pid,
    int slot,
    int kh,
    int lane,
    float (&out)[8]) {
    const std::uint8_t* row = is_value ? view.v_row_ptr(pid, slot, kh) : view.k_row_ptr(pid, slot, kh);
    if (view.format == KvStorageFormat::BF16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row + static_cast<std::size_t>(lane) * 16u);
        __nv_bfloat162 h0, h1, h2, h3;
        std::memcpy(&h0, &raw.x, sizeof(h0));
        std::memcpy(&h1, &raw.y, sizeof(h1));
        std::memcpy(&h2, &raw.z, sizeof(h2));
        std::memcpy(&h3, &raw.w, sizeof(h3));
        const float2 f0 = __bfloat1622float2(h0);
        const float2 f1 = __bfloat1622float2(h1);
        const float2 f2 = __bfloat1622float2(h2);
        const float2 f3 = __bfloat1622float2(h3);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
        return;
    }

    const std::uint16_t* sc_row = is_value ? view.v_scale_ptr(pid, slot, kh) : view.k_scale_ptr(pid, slot, kh);
    const float scale = __half2float(__ushort_as_half(sc_row[lane >> 2]));

    if (view.format == KvStorageFormat::FP8_E4M3) {
        const uint2 raw = *reinterpret_cast<const uint2*>(row + static_cast<std::size_t>(lane) * 8u);
        const float2 f0 = cvt_e4m3x2_to_f32x2_kv(static_cast<std::uint16_t>(raw.x & 0xFFFFu));
        const float2 f1 = cvt_e4m3x2_to_f32x2_kv(static_cast<std::uint16_t>(raw.x >> 16));
        const float2 f2 = cvt_e4m3x2_to_f32x2_kv(static_cast<std::uint16_t>(raw.y & 0xFFFFu));
        const float2 f3 = cvt_e4m3x2_to_f32x2_kv(static_cast<std::uint16_t>(raw.y >> 16));
        out[0] = f0.x * scale; out[1] = f0.y * scale;
        out[2] = f1.x * scale; out[3] = f1.y * scale;
        out[4] = f2.x * scale; out[5] = f2.y * scale;
        out[6] = f3.x * scale; out[7] = f3.y * scale;
        return;
    }

    // Q4_0: 8 nibbles packed into 1 uint32 per lane; q in [0..15] -> (q - 8) * scale
    const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(row + static_cast<std::size_t>(lane) * 4u);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = static_cast<int>((packed >> (i * 4)) & 0xFu) - 8;
        out[i] = static_cast<float>(q) * scale;
    }
}

// Warp-level (32 lanes, 8 contiguous dims per lane: [lane*8 .. lane*8 + 7])
// quantize & store of a 256-dim KV vector into PagedKvLayerDeviceView!
__device__ __forceinline__ void paged_kv_store_vec8_f32(
    const PagedKvLayerDeviceView& view,
    bool is_value,
    int pid,
    int slot,
    int kh,
    int lane,
    const float (&in)[8]) {
    std::uint8_t* row = is_value ? view.v_row_ptr(pid, slot, kh) : view.k_row_ptr(pid, slot, kh);
    if (view.format == KvStorageFormat::BF16) {
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(in[0], in[1]);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(in[2], in[3]);
        const __nv_bfloat162 h2 = __floats2bfloat162_rn(in[4], in[5]);
        const __nv_bfloat162 h3 = __floats2bfloat162_rn(in[6], in[7]);
        uint4 raw;
        std::memcpy(&raw.x, &h0, sizeof(h0));
        std::memcpy(&raw.y, &h1, sizeof(h1));
        std::memcpy(&raw.z, &h2, sizeof(h2));
        std::memcpy(&raw.w, &h3, sizeof(h3));
        *reinterpret_cast<uint4*>(row + static_cast<std::size_t>(lane) * 16u) = raw;
        return;
    }

    // 4-lane sub-warp max reduction for per-32 scale group (lanes 4g..4g+3)
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(in[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    std::uint16_t* sc_row = is_value ? view.v_scale_ptr(pid, slot, kh) : view.k_scale_ptr(pid, slot, kh);

    if (view.format == KvStorageFormat::FP8_E4M3) {
        const float raw_s = (amax > 1.0e-30f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        const __half h_s  = __float2half_rn(raw_s);
        const float s_eff = __half2float(h_s);
        const float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
        if ((lane & 3) == 0) {
            sc_row[lane >> 2] = __half_as_ushort(h_s);
        }
        const std::uint32_t p0 = cvt_f32x2_to_e4m3x2_kv(in[0] * inv_s, in[1] * inv_s);
        const std::uint32_t p1 = cvt_f32x2_to_e4m3x2_kv(in[2] * inv_s, in[3] * inv_s);
        const std::uint32_t p2 = cvt_f32x2_to_e4m3x2_kv(in[4] * inv_s, in[5] * inv_s);
        const std::uint32_t p3 = cvt_f32x2_to_e4m3x2_kv(in[6] * inv_s, in[7] * inv_s);
        const uint2 out_u = make_uint2(p0 | (p1 << 16), p2 | (p3 << 16));
        *reinterpret_cast<uint2*>(row + static_cast<std::size_t>(lane) * 8u) = out_u;
        return;
    }

    // Q4_0: symmetric signed 4-bit in [-7..+7] (stored as q + 8 in [1..15])
    const float raw_s = (amax > 1.0e-30f) ? (amax * (1.0f / 7.0f)) : 0.0f;
    const __half h_s  = __float2half_rn(raw_s);
    const float s_eff = __half2float(h_s);
    const float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
    if ((lane & 3) == 0) {
        sc_row[lane >> 2] = __half_as_ushort(h_s);
    }
    std::uint32_t packed = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = static_cast<int>(rintf(in[i] * inv_s));
        q = max(-7, min(7, q));
        packed |= (static_cast<std::uint32_t>(q + 8) & 0xFu) << (i * 4);
    }
    *reinterpret_cast<std::uint32_t*>(row + static_cast<std::size_t>(lane) * 4u) = packed;
}
#endif  // __CUDACC__

// =============================================================================
// Dynamic Per-Sequence Block Table (Zero Hardcoded Sequence Cap; 1M-Capable)
// =============================================================================
struct PagedBlockTable {
    std::vector<std::int32_t> h_pages;
    std::int32_t*             d_pages  = nullptr;
    int                       capacity = 0;

    PagedBlockTable() = default;
    ~PagedBlockTable() { release(); }

    PagedBlockTable(const PagedBlockTable&) = delete;
    PagedBlockTable& operator=(const PagedBlockTable&) = delete;

    PagedBlockTable(PagedBlockTable&& o) noexcept
        : h_pages(std::move(o.h_pages)), d_pages(o.d_pages), capacity(o.capacity) {
        o.d_pages = nullptr;
        o.capacity = 0;
    }

    PagedBlockTable& operator=(PagedBlockTable&& o) noexcept {
        if (this != &o) {
            release();
            h_pages    = std::move(o.h_pages);
            d_pages    = o.d_pages;
            capacity   = o.capacity;
            o.d_pages  = nullptr;
            o.capacity = 0;
        }
        return *this;
    }

    void release() {
        if (d_pages != nullptr) {
            cudaFree(d_pages);
            d_pages = nullptr;
        }
        h_pages.clear();
        capacity = 0;
    }

    int num_pages() const { return static_cast<int>(h_pages.size()); }

    cudaError_t reserve(int min_pages, cudaStream_t stream = 0) {
        if (min_pages <= capacity) return cudaSuccess;
        int new_cap = (capacity > 0) ? capacity : 256;
        while (new_cap < min_pages) new_cap *= 2;
        std::int32_t* new_d = nullptr;
        CUDA_RETURN_IF_ERROR(cudaMalloc(&new_d, static_cast<std::size_t>(new_cap) * sizeof(std::int32_t)));
        if (!h_pages.empty()) {
            const cudaError_t err = cudaMemcpyAsync(
                new_d, h_pages.data(), h_pages.size() * sizeof(std::int32_t),
                cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) {
                cudaFree(new_d);
                return err;
            }
        }
        if (d_pages != nullptr) {
            CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
            cudaFree(d_pages);
        }
        d_pages  = new_d;
        capacity = new_cap;
        return cudaSuccess;
    }

    cudaError_t sync_to_device(cudaStream_t stream = 0) {
        if (h_pages.empty()) return cudaSuccess;
        CUDA_RETURN_IF_ERROR(reserve(static_cast<int>(h_pages.size()), stream));
        return cudaMemcpyAsync(
            d_pages, h_pages.data(), h_pages.size() * sizeof(std::int32_t),
            cudaMemcpyHostToDevice, stream);
    }

    cudaError_t sync_entry_to_device(int logical_page, cudaStream_t stream = 0) {
        if (logical_page < 0 || logical_page >= static_cast<int>(h_pages.size())) {
            return cudaErrorInvalidValue;
        }
        CUDA_RETURN_IF_ERROR(reserve(static_cast<int>(h_pages.size()), stream));
        return cudaMemcpyAsync(
            d_pages + logical_page, &h_pages[static_cast<std::size_t>(logical_page)],
            sizeof(std::int32_t), cudaMemcpyHostToDevice, stream);
    }
};

// =============================================================================
// Two-Tier Refcounted Physical Page Pool (GPU Hot + Pinned Mapped Host Cold)
// =============================================================================
struct PagedKvConfig {
    int             num_qsa_layers = kDefaultQsaLayers;
    int             num_kv_heads   = kDefaultQsaHkv;
    int             head_dim       = kDefaultQsaHeadD;
    int             num_gpu_pages  = 2048;  // 32K tokens hot on GPU (~340 MiB FP8 / 180 MiB Q4)
    int             num_host_pages = 6144;  // 96K tokens cold in Pinned Host RAM (~1.0 GiB FP8 / 540 MiB Q4)
    KvStorageFormat format         = KvStorageFormat::FP8_E4M3;
};

struct PagedKvPool {
    PagedKvConfig cfg{};

    void* d_gpu_arena    = nullptr;
    void* h_host_arena   = nullptr;  // Pinned cudaHostAllocMapped
    void* d_host_mapped  = nullptr;  // Device pointer alias via cudaHostGetDevicePointer
    std::size_t gpu_bytes  = 0;
    std::size_t host_bytes = 0;

    std::vector<PagedKvLayerDeviceView> layers;
    std::vector<int>                    refcounts;
    std::vector<std::int32_t>           free_gpu_pages;
    std::vector<std::int32_t>           free_host_pages;

    PagedKvPool() = default;
    ~PagedKvPool() { release(); }

    PagedKvPool(const PagedKvPool&) = delete;
    PagedKvPool& operator=(const PagedKvPool&) = delete;

    cudaError_t allocate(const PagedKvConfig& config);
    void release();

    int total_pages() const { return cfg.num_gpu_pages + cfg.num_host_pages; }
    int num_free_gpu_pages() const { return static_cast<int>(free_gpu_pages.size()); }
    int num_free_host_pages() const { return static_cast<int>(free_host_pages.size()); }
    bool is_gpu_page(std::int32_t pid) const { return pid >= 0 && pid < cfg.num_gpu_pages; }
    bool is_host_page(std::int32_t pid) const { return pid >= cfg.num_gpu_pages && pid < total_pages(); }

    const PagedKvLayerDeviceView& layer_view(int qsa_idx) const {
        return layers[static_cast<std::size_t>(qsa_idx)];
    }

    // Allocate 1 physical page (refcount = 1). Returns -1 if exhausted.
    std::int32_t alloc_page(bool prefer_gpu = true);
    bool retain_page(std::int32_t pid);
    void release_page(std::int32_t pid);
    void release_table(PagedBlockTable& table);

    // Copy all layers of a single physical GPU page -> newly allocated Host cold page.
    // Does NOT release `gpu_pid`; caller updates block tables and calls release_page(gpu_pid).
    cudaError_t copy_gpu_page_to_host(
        std::int32_t gpu_pid,
        std::int32_t* out_host_pid,
        cudaStream_t stream = 0);

    // Copy all layers of a single physical Host cold page -> newly allocated GPU hot page.
    cudaError_t copy_host_page_to_gpu(
        std::int32_t host_pid,
        std::int32_t* out_gpu_pid,
        cudaStream_t stream = 0);

    // Ensure `table` has enough allocated pages for `target_tokens`.
    // When GPU free pages are exhausted, automatically spills older non-shared GPU
    // pages (outside the trailing `keep_recent_gpu_pages` window) to Host cold tier,
    // or allocates directly in Host cold tier if needed. Zero WDDM paging!
    cudaError_t ensure_sequence_capacity(
        PagedBlockTable& table,
        int target_tokens,
        cudaStream_t stream = 0,
        int keep_recent_gpu_pages = 64);
};

// =============================================================================
// Paged QSA Q/K RMSNorm + FP64 NeoX Partial RoPE(64) + Gate Split + Paged Append
//   - Works for T=1 (decode), T=3 (speculative verify), and T=N (chunked prefill).
//   - CUDA-Graph safe via dynamic `const int* d_pos` (falls back to `pos_offset` if null).
//   - Supports all 3 storage formats (BF16 / FP8_E4M3 / Q4_0) and both tiers!
// =============================================================================
cudaError_t qsa_paged_qkv_norm_rope_append(
    const __nv_bfloat16* q_full,        // [T, 16, 512] BF16 (nullptr for KV-only)
    const __nv_bfloat16* k_raw,         // [T, 2, 256] BF16
    const __nv_bfloat16* v_raw,         // [T, 2, 256] BF16
    const float* q_norm_w,              // [256] F32 (nullptr for KV-only)
    const float* k_norm_w,              // [256] F32
    __nv_bfloat16* q_out,               // [T, 16, 256] BF16 (nullptr for KV-only)
    __nv_bfloat16* gate_out,            // [T, 16, 256] BF16 (nullptr for KV-only)
    const PagedKvLayerDeviceView& kv,   // unified GPU hot + mapped Host cold view
    const std::int32_t* d_block_table,  // [num_logical_pages] int32 physical page IDs
    int num_logical_pages,
    int T,
    int pos_offset_fallback,
    const int* d_pos,                   // optional dynamic device pos (Graph-safe!)
    float eps = 1.0e-6f,
    double rope_theta = 1.0e7,
    cudaStream_t stream = 0);

}  // namespace qwen4::paged_kv
