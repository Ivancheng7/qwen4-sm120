#include "q4sm120_paged_kv.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace qwen4::paged_kv {
namespace {

__host__ __device__ __forceinline__ std::size_t align_up_256(std::size_t n) {
    return (n + 255ULL) & ~255ULL;
}

__device__ __forceinline__ float warp_sum_32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ void __launch_bounds__(32, 16) qsa_paged_qkv_norm_rope_append_kernel(
    const __nv_bfloat16* __restrict__ q_full,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    PagedKvLayerDeviceView kv,
    const std::int32_t* __restrict__ d_block_table,
    int num_logical_pages,
    int T,
    int pos_offset_fallback,
    const int* __restrict__ d_pos,
    float eps,
    double rope_theta,
    int kv_only) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int hid  = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);  // 0..31
    if (tok >= T || lane >= 32) return;

    const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset_fallback;
    const int pos      = base_pos + tok;
    if (pos < 0) return;

    float s_th = 0.0f, c_th = 1.0f;
    rope_sincos_f64(pos, lane, kDefaultRotaryDim, rope_theta, &s_th, &c_th);

    if (!kv_only && hid < 16) {
        const __nv_bfloat16* q_src = q_full + (static_cast<std::size_t>(tok) * 16u + static_cast<std::size_t>(hid)) * 512u;
        const __nv_bfloat16* g_src = q_src + 256;
        __nv_bfloat16* q_dst = q_out    + (static_cast<std::size_t>(tok) * 16u + static_cast<std::size_t>(hid)) * 256u;
        __nv_bfloat16* g_dst = gate_out + (static_cast<std::size_t>(tok) * 16u + static_cast<std::size_t>(hid)) * 256u;

        float vals[8];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = i * 32 + lane;
            vals[i]  = __bfloat162float(q_src[d]);
            ss       = fmaf(vals[i], vals[i], ss);
            g_dst[d] = g_src[d];
        }
        ss = warp_sum_32(ss);
        const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] *= inv * q_norm_w[i * 32 + lane];
        }
        const float q0 = vals[0];
        const float q1 = vals[1];
        vals[0] = q0 * c_th - q1 * s_th;
        vals[1] = q0 * s_th + q1 * c_th;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_dst[i * 32 + lane] = __float2bfloat16_rn(vals[i]);
        }
        return;
    }

    const int kh = kv_only ? hid : (hid - 16);
    if (kh < 0 || kh >= kv.num_kv_heads) return;

    const int logical_page = pos >> 4;  // pos / 16
    const int slot         = pos & 15;  // pos % 16
    if (logical_page < 0 || logical_page >= num_logical_pages) return;
    const int pid = d_block_table[logical_page];
    if (pid < 0 || pid >= (kv.num_gpu_pages + kv.num_host_pages)) return;

    __shared__ float sm_k[256];

    const __nv_bfloat16* k_src = k_raw + (static_cast<std::size_t>(tok) * static_cast<std::size_t>(kv.num_kv_heads) +
                                          static_cast<std::size_t>(kh)) * 256u;
    const __nv_bfloat16* v_src = v_raw + (static_cast<std::size_t>(tok) * static_cast<std::size_t>(kv.num_kv_heads) +
                                          static_cast<std::size_t>(kh)) * 256u;

    // 1. K RMSNorm + FP64 NeoX Partial RoPE(64) -> SMEM transpose -> coalesced codec store
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        vals[i] = __bfloat162float(k_src[d]);
        ss = fmaf(vals[i], vals[i], ss);
    }
    ss = warp_sum_32(ss);
    const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] *= inv * k_norm_w[i * 32 + lane];
    }
    const float k0 = vals[0];
    const float k1 = vals[1];
    vals[0] = k0 * c_th - k1 * s_th;
    vals[1] = k0 * s_th + k1 * c_th;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm_k[i * 32 + lane] = vals[i];
    }
    __syncwarp();

    float k_contig[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        k_contig[i] = sm_k[lane * 8 + i];
    }
    paged_kv_store_vec8_f32(kv, /*is_value=*/false, pid, slot, kh, lane, k_contig);

    // 2. V direct coalesced load + codec store (no RoPE/norm on V)
    float v_contig[8];
    const uint4 vraw = *reinterpret_cast<const uint4*>(v_src + static_cast<std::size_t>(lane) * 8u);
    __nv_bfloat162 vh0, vh1, vh2, vh3;
    std::memcpy(&vh0, &vraw.x, sizeof(vh0));
    std::memcpy(&vh1, &vraw.y, sizeof(vh1));
    std::memcpy(&vh2, &vraw.z, sizeof(vh2));
    std::memcpy(&vh3, &vraw.w, sizeof(vh3));
    const float2 vf0 = __bfloat1622float2(vh0);
    const float2 vf1 = __bfloat1622float2(vh1);
    const float2 vf2 = __bfloat1622float2(vh2);
    const float2 vf3 = __bfloat1622float2(vh3);
    v_contig[0] = vf0.x; v_contig[1] = vf0.y; v_contig[2] = vf1.x; v_contig[3] = vf1.y;
    v_contig[4] = vf2.x; v_contig[5] = vf2.y; v_contig[6] = vf3.x; v_contig[7] = vf3.y;
    paged_kv_store_vec8_f32(kv, /*is_value=*/true, pid, slot, kh, lane, v_contig);
}

}  // namespace

// =============================================================================
// PagedKvPool Implementation
// =============================================================================

cudaError_t PagedKvPool::allocate(const PagedKvConfig& config) {
    release();
    if (config.num_qsa_layers <= 0 || config.num_kv_heads <= 0 || config.head_dim != 256 ||
        config.num_gpu_pages < 0 || config.num_host_pages < 0 ||
        (config.num_gpu_pages + config.num_host_pages) <= 0) {
        return cudaErrorInvalidValue;
    }

    cfg = config;
    const std::size_t page_data_b  = kv_page_data_bytes_per_plane(cfg.format, cfg.num_kv_heads, cfg.head_dim);
    const std::size_t page_scale_b = kv_page_scale_bytes_per_plane(cfg.format, cfg.num_kv_heads, cfg.head_dim);

    const std::size_t gpu_data_layer_b  = static_cast<std::size_t>(cfg.num_gpu_pages) * page_data_b;
    const std::size_t gpu_scale_layer_b = static_cast<std::size_t>(cfg.num_gpu_pages) * page_scale_b;
    const std::size_t host_data_layer_b  = static_cast<std::size_t>(cfg.num_host_pages) * page_data_b;
    const std::size_t host_scale_layer_b = static_cast<std::size_t>(cfg.num_host_pages) * page_scale_b;

    auto compute_arena_bytes = [&](std::size_t data_b, std::size_t scale_b) -> std::size_t {
        if (data_b == 0u) return 0u;
        std::size_t off = 0u;
        for (int l = 0; l < cfg.num_qsa_layers; ++l) {
            off = align_up_256(off) + data_b;   // K data
            off = align_up_256(off) + data_b;   // V data
            if (scale_b > 0u) {
                off = align_up_256(off) + scale_b;  // K scales
                off = align_up_256(off) + scale_b;  // V scales
            }
        }
        return align_up_256(off);
    };

    gpu_bytes  = compute_arena_bytes(gpu_data_layer_b, gpu_scale_layer_b);
    host_bytes = compute_arena_bytes(host_data_layer_b, host_scale_layer_b);

    if (gpu_bytes > 0u) {
        const cudaError_t err = cudaMalloc(&d_gpu_arena, gpu_bytes);
        if (err != cudaSuccess) { release(); return err; }
        const cudaError_t zerr = cudaMemset(d_gpu_arena, 0, gpu_bytes);
        if (zerr != cudaSuccess) { release(); return zerr; }
    }

    if (host_bytes > 0u) {
        const cudaError_t err = cudaHostAlloc(&h_host_arena, host_bytes, cudaHostAllocMapped);
        if (err != cudaSuccess) { release(); return err; }
        std::memset(h_host_arena, 0, host_bytes);
        const cudaError_t derr = cudaHostGetDevicePointer(&d_host_mapped, h_host_arena, 0);
        if (derr != cudaSuccess) { release(); return derr; }
    }

    layers.resize(static_cast<std::size_t>(cfg.num_qsa_layers));
    std::size_t goff = 0u;
    std::size_t hoff = 0u;
    auto gslice = [&](std::size_t b) -> void* {
        if (d_gpu_arena == nullptr || b == 0u) return nullptr;
        goff = align_up_256(goff);
        void* p = static_cast<std::uint8_t*>(d_gpu_arena) + goff;
        goff += b;
        return p;
    };
    auto hslice = [&](std::size_t b) -> void* {
        if (d_host_mapped == nullptr || b == 0u) return nullptr;
        hoff = align_up_256(hoff);
        void* p = static_cast<std::uint8_t*>(d_host_mapped) + hoff;
        hoff += b;
        return p;
    };

    for (int l = 0; l < cfg.num_qsa_layers; ++l) {
        auto& lv = layers[static_cast<std::size_t>(l)];
        lv = PagedKvLayerDeviceView{};
        lv.num_gpu_pages  = cfg.num_gpu_pages;
        lv.num_host_pages = cfg.num_host_pages;
        lv.num_kv_heads   = cfg.num_kv_heads;
        lv.head_dim       = cfg.head_dim;
        lv.format         = cfg.format;

        if (gpu_bytes > 0u) {
            lv.gpu_k_data   = static_cast<std::uint8_t*>(gslice(gpu_data_layer_b));
            lv.gpu_v_data   = static_cast<std::uint8_t*>(gslice(gpu_data_layer_b));
            lv.gpu_k_scales = static_cast<std::uint16_t*>(gslice(gpu_scale_layer_b));
            lv.gpu_v_scales = static_cast<std::uint16_t*>(gslice(gpu_scale_layer_b));
        }
        if (host_bytes > 0u) {
            lv.host_k_data   = static_cast<std::uint8_t*>(hslice(host_data_layer_b));
            lv.host_v_data   = static_cast<std::uint8_t*>(hslice(host_data_layer_b));
            lv.host_k_scales = static_cast<std::uint16_t*>(hslice(host_scale_layer_b));
            lv.host_v_scales = static_cast<std::uint16_t*>(hslice(host_scale_layer_b));
        }
    }

    const int tot = total_pages();
    refcounts.assign(static_cast<std::size_t>(tot), 0);
    free_gpu_pages.clear();
    free_gpu_pages.reserve(static_cast<std::size_t>(cfg.num_gpu_pages));
    for (int p = cfg.num_gpu_pages - 1; p >= 0; --p) {
        free_gpu_pages.push_back(p);
    }
    free_host_pages.clear();
    free_host_pages.reserve(static_cast<std::size_t>(cfg.num_host_pages));
    for (int p = tot - 1; p >= cfg.num_gpu_pages; --p) {
        free_host_pages.push_back(p);
    }

    return cudaSuccess;
}

void PagedKvPool::release() {
    if (d_gpu_arena != nullptr) {
        cudaFree(d_gpu_arena);
        d_gpu_arena = nullptr;
    }
    if (h_host_arena != nullptr) {
        cudaFreeHost(h_host_arena);
        h_host_arena = nullptr;
    }
    d_host_mapped = nullptr;
    gpu_bytes     = 0u;
    host_bytes    = 0u;
    layers.clear();
    refcounts.clear();
    free_gpu_pages.clear();
    free_host_pages.clear();
    cfg = PagedKvConfig{};
}

std::int32_t PagedKvPool::alloc_page(bool prefer_gpu) {
    if (prefer_gpu) {
        if (!free_gpu_pages.empty()) {
            const std::int32_t pid = free_gpu_pages.back();
            free_gpu_pages.pop_back();
            refcounts[static_cast<std::size_t>(pid)] = 1;
            return pid;
        }
        if (!free_host_pages.empty()) {
            const std::int32_t pid = free_host_pages.back();
            free_host_pages.pop_back();
            refcounts[static_cast<std::size_t>(pid)] = 1;
            return pid;
        }
        return -1;
    }
    if (!free_host_pages.empty()) {
        const std::int32_t pid = free_host_pages.back();
        free_host_pages.pop_back();
        refcounts[static_cast<std::size_t>(pid)] = 1;
        return pid;
    }
    if (!free_gpu_pages.empty()) {
        const std::int32_t pid = free_gpu_pages.back();
        free_gpu_pages.pop_back();
        refcounts[static_cast<std::size_t>(pid)] = 1;
        return pid;
    }
    return -1;
}

bool PagedKvPool::retain_page(std::int32_t pid) {
    if (pid < 0 || pid >= total_pages()) return false;
    int& rc = refcounts[static_cast<std::size_t>(pid)];
    if (rc <= 0) return false;
    ++rc;
    return true;
}

void PagedKvPool::release_page(std::int32_t pid) {
    if (pid < 0 || pid >= total_pages()) return;
    int& rc = refcounts[static_cast<std::size_t>(pid)];
    if (rc <= 0) return;
    --rc;
    if (rc == 0) {
        if (pid < cfg.num_gpu_pages) {
            free_gpu_pages.push_back(pid);
        } else {
            free_host_pages.push_back(pid);
        }
    }
}

void PagedKvPool::release_table(PagedBlockTable& table) {
    for (std::int32_t pid : table.h_pages) {
        release_page(pid);
    }
    table.release();
}

cudaError_t PagedKvPool::copy_gpu_page_to_host(
    std::int32_t gpu_pid,
    std::int32_t* out_host_pid,
    cudaStream_t stream) {
    if (out_host_pid == nullptr || !is_gpu_page(gpu_pid) || free_host_pages.empty()) {
        return cudaErrorInvalidValue;
    }
    const std::int32_t h_pid = alloc_page(/*prefer_gpu=*/false);
    if (!is_host_page(h_pid)) {
        if (h_pid >= 0) release_page(h_pid);
        return cudaErrorMemoryAllocation;
    }
    const std::size_t page_data_b  = kv_page_data_bytes_per_plane(cfg.format, cfg.num_kv_heads, cfg.head_dim);
    const std::size_t page_scale_b = kv_page_scale_bytes_per_plane(cfg.format, cfg.num_kv_heads, cfg.head_dim);
    const std::size_t h_idx        = static_cast<std::size_t>(h_pid - cfg.num_gpu_pages);

    for (int l = 0; l < cfg.num_qsa_layers; ++l) {
        const auto& lv = layers[static_cast<std::size_t>(l)];
        const std::uint8_t* src_k = lv.gpu_k_data + static_cast<std::size_t>(gpu_pid) * page_data_b;
        const std::uint8_t* src_v = lv.gpu_v_data + static_cast<std::size_t>(gpu_pid) * page_data_b;
        std::uint8_t* dst_k = static_cast<std::uint8_t*>(h_host_arena) +
                              (lv.host_k_data - static_cast<const std::uint8_t*>(d_host_mapped)) + h_idx * page_data_b;
        std::uint8_t* dst_v = static_cast<std::uint8_t*>(h_host_arena) +
                              (lv.host_v_data - static_cast<const std::uint8_t*>(d_host_mapped)) + h_idx * page_data_b;
        cudaError_t err = cudaMemcpyAsync(dst_k, src_k, page_data_b, cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) { release_page(h_pid); return err; }
        err = cudaMemcpyAsync(dst_v, src_v, page_data_b, cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) { release_page(h_pid); return err; }

        if (page_scale_b > 0u) {
            const std::size_t page_sc = page_scale_b / sizeof(std::uint16_t);
            const std::uint16_t* src_ks = lv.gpu_k_scales + static_cast<std::size_t>(gpu_pid) * page_sc;
            const std::uint16_t* src_vs = lv.gpu_v_scales + static_cast<std::size_t>(gpu_pid) * page_sc;
            std::uint8_t* dst_ks = static_cast<std::uint8_t*>(h_host_arena) +
                                   (reinterpret_cast<const std::uint8_t*>(lv.host_k_scales) -
                                    static_cast<const std::uint8_t*>(d_host_mapped)) + h_idx * page_scale_b;
            std::uint8_t* dst_vs = static_cast<std::uint8_t*>(h_host_arena) +
                                   (reinterpret_cast<const std::uint8_t*>(lv.host_v_scales) -
                                    static_cast<const std::uint8_t*>(d_host_mapped)) + h_idx * page_scale_b;
            err = cudaMemcpyAsync(dst_ks, src_ks, page_scale_b, cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) { release_page(h_pid); return err; }
            err = cudaMemcpyAsync(dst_vs, src_vs, page_scale_b, cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) { release_page(h_pid); return err; }
        }
    }
    *out_host_pid = h_pid;
    return cudaSuccess;
}

cudaError_t PagedKvPool::copy_host_page_to_gpu(
    std::int32_t host_pid,
    std::int32_t* out_gpu_pid,
    cudaStream_t stream) {
    if (out_gpu_pid == nullptr || !is_host_page(host_pid) || free_gpu_pages.empty()) {
        return cudaErrorInvalidValue;
    }
    const std::int32_t g_pid = alloc_page(/*prefer_gpu=*/true);
    if (!is_gpu_page(g_pid)) {
        if (g_pid >= 0) release_page(g_pid);
        return cudaErrorMemoryAllocation;
    }
    const std::size_t page_data_b  = kv_page_data_bytes_per_plane(cfg.format, cfg.num_kv_heads, cfg.head_dim);
    const std::size_t page_scale_b = kv_page_scale_bytes_per_plane(cfg.format, cfg.num_kv_heads, cfg.head_dim);
    const std::size_t h_idx        = static_cast<std::size_t>(host_pid - cfg.num_gpu_pages);

    for (int l = 0; l < cfg.num_qsa_layers; ++l) {
        const auto& lv = layers[static_cast<std::size_t>(l)];
        std::uint8_t* dst_k = lv.gpu_k_data + static_cast<std::size_t>(g_pid) * page_data_b;
        std::uint8_t* dst_v = lv.gpu_v_data + static_cast<std::size_t>(g_pid) * page_data_b;
        const std::uint8_t* src_k = static_cast<const std::uint8_t*>(h_host_arena) +
                                    (lv.host_k_data - static_cast<const std::uint8_t*>(d_host_mapped)) + h_idx * page_data_b;
        const std::uint8_t* src_v = static_cast<const std::uint8_t*>(h_host_arena) +
                                    (lv.host_v_data - static_cast<const std::uint8_t*>(d_host_mapped)) + h_idx * page_data_b;
        cudaError_t err = cudaMemcpyAsync(dst_k, src_k, page_data_b, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) { release_page(g_pid); return err; }
        err = cudaMemcpyAsync(dst_v, src_v, page_data_b, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) { release_page(g_pid); return err; }

        if (page_scale_b > 0u) {
            const std::size_t page_sc = page_scale_b / sizeof(std::uint16_t);
            std::uint16_t* dst_ks = lv.gpu_k_scales + static_cast<std::size_t>(g_pid) * page_sc;
            std::uint16_t* dst_vs = lv.gpu_v_scales + static_cast<std::size_t>(g_pid) * page_sc;
            const std::uint8_t* src_ks = static_cast<const std::uint8_t*>(h_host_arena) +
                                         (reinterpret_cast<const std::uint8_t*>(lv.host_k_scales) -
                                          static_cast<const std::uint8_t*>(d_host_mapped)) + h_idx * page_scale_b;
            const std::uint8_t* src_vs = static_cast<const std::uint8_t*>(h_host_arena) +
                                         (reinterpret_cast<const std::uint8_t*>(lv.host_v_scales) -
                                          static_cast<const std::uint8_t*>(d_host_mapped)) + h_idx * page_scale_b;
            err = cudaMemcpyAsync(dst_ks, src_ks, page_scale_b, cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) { release_page(g_pid); return err; }
            err = cudaMemcpyAsync(dst_vs, src_vs, page_scale_b, cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) { release_page(g_pid); return err; }
        }
    }
    *out_gpu_pid = g_pid;
    return cudaSuccess;
}

cudaError_t PagedKvPool::ensure_sequence_capacity(
    PagedBlockTable& table,
    int target_tokens,
    cudaStream_t stream,
    int keep_recent_gpu_pages) {
    if (target_tokens <= 0) return cudaSuccess;
    const int needed_pages = (target_tokens + kKvPageTokens - 1) / kKvPageTokens;
    if (needed_pages <= table.num_pages()) return cudaSuccess;

    bool dirty_table = false;
    while (table.num_pages() < needed_pages) {
        std::int32_t pid = -1;
        if (!free_gpu_pages.empty()) {
            pid = alloc_page(/*prefer_gpu=*/true);
        } else if (!free_host_pages.empty()) {
            // Try spilling an older private GPU page (outside recent window) to keep hot tail on GPU
            const int cur_n = table.num_pages();
            const int spill_limit = std::max(0, cur_n - keep_recent_gpu_pages);
            int victim_logical = -1;
            for (int lp = 0; lp < spill_limit; ++lp) {
                const std::int32_t cand = table.h_pages[static_cast<std::size_t>(lp)];
                if (is_gpu_page(cand) && refcounts[static_cast<std::size_t>(cand)] == 1) {
                    victim_logical = lp;
                    break;
                }
            }
            if (victim_logical >= 0) {
                const std::int32_t old_gpu_pid = table.h_pages[static_cast<std::size_t>(victim_logical)];
                std::int32_t new_host_pid = -1;
                CUDA_RETURN_IF_ERROR(copy_gpu_page_to_host(old_gpu_pid, &new_host_pid, stream));
                table.h_pages[static_cast<std::size_t>(victim_logical)] = new_host_pid;
                release_page(old_gpu_pid);  // returns old_gpu_pid to free_gpu_pages!
                pid = alloc_page(/*prefer_gpu=*/true);
                dirty_table = true;
            } else {
                // Allocate directly in Pinned Mapped Host cold tier
                pid = alloc_page(/*prefer_gpu=*/false);
            }
        }
        if (pid < 0) {
            return cudaErrorMemoryAllocation;
        }
        table.h_pages.push_back(pid);
        dirty_table = true;
    }

    if (dirty_table) {
        CUDA_RETURN_IF_ERROR(table.sync_to_device(stream));
    }
    return cudaSuccess;
}

cudaError_t qsa_paged_qkv_norm_rope_append(
    const __nv_bfloat16* q_full,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* q_norm_w,
    const float* k_norm_w,
    __nv_bfloat16* q_out,
    __nv_bfloat16* gate_out,
    const PagedKvLayerDeviceView& kv,
    const std::int32_t* d_block_table,
    int num_logical_pages,
    int T,
    int pos_offset_fallback,
    const int* d_pos,
    float eps,
    double rope_theta,
    cudaStream_t stream) {
    if (k_raw == nullptr || v_raw == nullptr || k_norm_w == nullptr ||
        d_block_table == nullptr || !kv.valid() || num_logical_pages <= 0 || T <= 0) {
        return cudaErrorInvalidValue;
    }
    const bool kv_only = (q_full == nullptr || q_out == nullptr || gate_out == nullptr || q_norm_w == nullptr);
    const int grid_y   = kv_only ? kv.num_kv_heads : (16 + kv.num_kv_heads);

    qsa_paged_qkv_norm_rope_append_kernel<<<dim3(T, grid_y, 1), 32, 0, stream>>>(
        q_full, k_raw, v_raw, q_norm_w, k_norm_w, q_out, gate_out,
        kv, d_block_table, num_logical_pages, T, pos_offset_fallback, d_pos,
        eps, rope_theta, kv_only ? 1 : 0);
    return cudaGetLastError();
}

}  // namespace qwen4::paged_kv
