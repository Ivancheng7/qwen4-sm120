#pragma once

#include "q4sm120_paged_kv.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/qsa_indexer.cuh"
#include "qwen4_sm120/sampler.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// =============================================================================
// Single-User Multi-Session Hybrid State Pool & Shared Prefix Cache
//
// Designed for 2-4 concurrent/switching sessions on RTX 5060 Ti 16 GB VRAM +
// WSL2 15 GiB Host RAM with native 128K (structurally 1M-capable) context:
//   - Recurrent State Footprint per Session (constant regardless of seq_len!):
//       * 30L FP32 GDN States      : 60.000 MiB (30 x 32 x 128 x 128 x 4 B)
//       * 30L FP32 GDN Conv1D      :  2.813 MiB (30 x 3 x 8192 x 4 B)
//       * Layer-1 FP32 PLE Conv1D  :  0.281 MiB (9 x 8192 x 4 B)
//       * 10L BF16 Indexer K Tails :  0.007 MiB (10 x 3 x 128 x 2 B)
//       Total contiguous checkpoint: ~63.10 MiB (1 async D2H + 1 H2D ~= 5 ms!)
//   - Only 1 active GPU recurrent slot (~63.1 MiB VRAM) is needed; inactive
//     sessions reside in Pinned Host RAM (~252 MiB for 4 sessions).
//   - Shared System Prompt Prefix Caching caches BOTH:
//       (1) Refcounted CoW QSA Paged KV + GPU Indexer K pages (0 duplicate KV!)
//       (2) Pinned Host 63.1 MiB GDN+Conv+PLE+IdxTail recurrent checkpoint!
//     Aligned to kKvPageTokens (16) so new tokens never mutate shared pages.
//
// Core linkage: libcudart ONLY. Zero std::exit(). Strict cudaError_t returns.
// =============================================================================

namespace qwen4::session {

constexpr int kDefaultGdnLayers      = 30;
constexpr int kDefaultQsaLayers      = 10;
constexpr int kDefaultMaxSessions    = 4;
constexpr int kDefaultMaxPrefixCache = 4;

// Byte-layout descriptor for the contiguous hybrid recurrent checkpoint.
struct RecurrentStateLayout {
    int         num_gdn_layers = kDefaultGdnLayers;
    int         num_qsa_layers = kDefaultQsaLayers;
    std::size_t gdn_off        = 0u;
    std::size_t gdn_bytes      = 0u;
    std::size_t conv_off       = 0u;
    std::size_t conv_bytes     = 0u;
    std::size_t ple_off        = 0u;
    std::size_t ple_bytes      = 0u;
    std::size_t idx_tail_off   = 0u;
    std::size_t idx_tail_bytes = 0u;
    std::size_t total_bytes    = 0u;

    static std::size_t align256(std::size_t n) { return (n + 255ULL) & ~255ULL; }

    static RecurrentStateLayout make(int n_gdn = kDefaultGdnLayers, int n_qsa = kDefaultQsaLayers) {
        RecurrentStateLayout L{};
        L.num_gdn_layers = n_gdn;
        L.num_qsa_layers = n_qsa;
        std::size_t off  = 0u;

        L.gdn_off        = align256(off);
        L.gdn_bytes      = static_cast<std::size_t>(n_gdn) * 32u * 128u * 128u * sizeof(float);
        off              = L.gdn_off + L.gdn_bytes;

        L.conv_off       = align256(off);
        L.conv_bytes     = static_cast<std::size_t>(n_gdn) * 3u * 8192u * sizeof(float);
        off              = L.conv_off + L.conv_bytes;

        L.ple_off        = align256(off);
        L.ple_bytes      = 9u * 8192u * sizeof(float);
        off              = L.ple_off + L.ple_bytes;

        L.idx_tail_off   = align256(off);
        L.idx_tail_bytes = static_cast<std::size_t>(n_qsa) * 3u *
                           static_cast<std::size_t>(qwen4::qsa_idx::kIdxHeadDim) * sizeof(__nv_bfloat16);
        off              = L.idx_tail_off + L.idx_tail_bytes;

        L.total_bytes    = align256(off);
        return L;
    }
};

// Active GPU recurrent state buffer (either pool-owned or bound to engine arena).
struct ActiveGpuRecurrentSlot {
    RecurrentStateLayout layout{};
    void*                d_base           = nullptr;
    bool                 owns_memory      = false;

    float*               d_gdn_states     = nullptr;  // [num_gdn, 32, 128, 128] FP32
    float*               d_gdn_conv       = nullptr;  // [num_gdn, 3, 8192] FP32
    float*               d_ple_conv       = nullptr;  // [9, 8192] FP32
    __nv_bfloat16*       d_idx_tail_k     = nullptr;  // [num_qsa, 3, 128] BF16

    ActiveGpuRecurrentSlot() = default;
    ~ActiveGpuRecurrentSlot() { release(); }

    ActiveGpuRecurrentSlot(const ActiveGpuRecurrentSlot&) = delete;
    ActiveGpuRecurrentSlot& operator=(const ActiveGpuRecurrentSlot&) = delete;

    void bind_pointers() {
        if (d_base == nullptr) {
            d_gdn_states = nullptr;
            d_gdn_conv   = nullptr;
            d_ple_conv   = nullptr;
            d_idx_tail_k = nullptr;
            return;
        }
        auto* p      = static_cast<std::uint8_t*>(d_base);
        d_gdn_states = reinterpret_cast<float*>(p + layout.gdn_off);
        d_gdn_conv   = reinterpret_cast<float*>(p + layout.conv_off);
        d_ple_conv   = reinterpret_cast<float*>(p + layout.ple_off);
        d_idx_tail_k = reinterpret_cast<__nv_bfloat16*>(p + layout.idx_tail_off);
    }

    cudaError_t allocate(const RecurrentStateLayout& lay) {
        release();
        layout = lay;
        if (layout.total_bytes == 0u) return cudaErrorInvalidValue;
        CUDA_RETURN_IF_ERROR(cudaMalloc(&d_base, layout.total_bytes));
        const cudaError_t err = cudaMemset(d_base, 0, layout.total_bytes);
        if (err != cudaSuccess) {
            cudaFree(d_base);
            d_base = nullptr;
            return err;
        }
        owns_memory = true;
        bind_pointers();
        return cudaSuccess;
    }

    cudaError_t bind_external(void* external_d_base, const RecurrentStateLayout& lay) {
        release();
        if (external_d_base == nullptr || lay.total_bytes == 0u) return cudaErrorInvalidValue;
        layout      = lay;
        d_base      = external_d_base;
        owns_memory = false;
        bind_pointers();
        return cudaSuccess;
    }

    void release() {
        if (owns_memory && d_base != nullptr) {
            cudaFree(d_base);
        }
        d_base       = nullptr;
        owns_memory  = false;
        d_gdn_states = nullptr;
        d_gdn_conv   = nullptr;
        d_ple_conv   = nullptr;
        d_idx_tail_k = nullptr;
    }

    cudaError_t zero_async(cudaStream_t stream = 0) {
        if (d_base == nullptr) return cudaErrorInvalidValue;
        return cudaMemsetAsync(d_base, 0, layout.total_bytes, stream);
    }

    __nv_bfloat16* idx_tail_for_layer(int qsa_idx) const {
        return d_idx_tail_k + static_cast<std::size_t>(qsa_idx) * 3u *
                                  static_cast<std::size_t>(qwen4::qsa_idx::kIdxHeadDim);
    }
};

// Per-session hybrid state (GDN/Conv/PLE/IdxTail checkpoint + Paged KV block table).
struct HybridSession {
    std::string                      session_id;
    int                              seq_len          = 0;
    std::vector<int>                 token_history;
    qwen4::paged_kv::PagedBlockTable block_table;
    qwen4::sampler::SamplerParams    sampler_state{};

    void*                            h_pinned_state   = nullptr;  // Pinned Host recurrent checkpoint
    std::size_t                      pinned_bytes     = 0u;
    bool                             has_valid_state  = false;    // false => fresh zero state
    bool                             is_gpu_active    = false;
    std::uint64_t                    last_access_tick = 0ULL;

    HybridSession() = default;
    ~HybridSession() { release_host_checkpoint(); }

    HybridSession(const HybridSession&) = delete;
    HybridSession& operator=(const HybridSession&) = delete;

    cudaError_t alloc_host_checkpoint(std::size_t nbytes) {
        if (h_pinned_state != nullptr && pinned_bytes == nbytes) return cudaSuccess;
        release_host_checkpoint();
        CUDA_RETURN_IF_ERROR(cudaHostAlloc(&h_pinned_state, nbytes, cudaHostAllocDefault));
        std::memset(h_pinned_state, 0, nbytes);
        pinned_bytes = nbytes;
        return cudaSuccess;
    }

    void release_host_checkpoint() {
        if (h_pinned_state != nullptr) {
            cudaFreeHost(h_pinned_state);
            h_pinned_state = nullptr;
            pinned_bytes   = 0u;
        }
    }
};

// Cached shared System Prompt prefix (CoW KV/Indexer pages + pinned GDN checkpoint).
struct HybridPrefixEntry {
    std::uint64_t             hash             = 0ULL;
    std::vector<int>          tokens;            // Exact length = multiple of kKvPageTokens (16)
    std::vector<std::int32_t> retained_pages;    // Refcounted physical page IDs
    void*                     h_pinned_state   = nullptr;
    std::size_t               pinned_bytes     = 0u;
    std::uint64_t             last_access_tick = 0ULL;

    HybridPrefixEntry() = default;
    ~HybridPrefixEntry() { release_host(); }

    HybridPrefixEntry(const HybridPrefixEntry&) = delete;
    HybridPrefixEntry& operator=(const HybridPrefixEntry&) = delete;

    cudaError_t alloc_host(std::size_t nbytes) {
        release_host();
        CUDA_RETURN_IF_ERROR(cudaHostAlloc(&h_pinned_state, nbytes, cudaHostAllocDefault));
        pinned_bytes = nbytes;
        return cudaSuccess;
    }

    void release_host() {
        if (h_pinned_state != nullptr) {
            cudaFreeHost(h_pinned_state);
            h_pinned_state = nullptr;
            pinned_bytes   = 0u;
        }
    }
};

struct HybridSessionPoolConfig {
    int                           num_gdn_layers         = kDefaultGdnLayers;
    int                           num_qsa_layers         = kDefaultQsaLayers;
    int                           max_sessions           = kDefaultMaxSessions;
    int                           max_prefix_entries     = kDefaultMaxPrefixCache;
    int                           keep_recent_gpu_pages  = 64;     // 1K hot tokens kept on GPU during spill
    int                           active_table_max_pages = 8192;   // Fixed Graph-safe block table (8192 = 128K; 65536 = 1M)
    qwen4::paged_kv::PagedKvConfig kv_config{};
    qwen4::qsa_idx::IndexerKFormat idx_k_format          = qwen4::qsa_idx::IndexerKFormat::FP8_E4M3;
    int                           idx_ws_init_blocks     = 32768;  // 128K blocks ready out of the box

    // Verified 16 GB VRAM-safe 128K-native preset (<= ~410 MiB total GPU KV+Indexer+WS,
    // leaving ample headroom alongside ~12.15 GiB weights + ~0.23 GiB MTP + WDDM desktop).
    static HybridSessionPoolConfig make_16gb_128k_preset(
        qwen4::paged_kv::KvStorageFormat fmt = qwen4::paged_kv::KvStorageFormat::FP8_E4M3,
        int max_sess = kDefaultMaxSessions) {
        HybridSessionPoolConfig c{};
        c.num_gdn_layers           = kDefaultGdnLayers;
        c.num_qsa_layers           = kDefaultQsaLayers;
        c.max_sessions             = std::max(1, max_sess);
        c.max_prefix_entries       = std::min(4, std::max(1, max_sess));
        c.keep_recent_gpu_pages    = 64;
        c.active_table_max_pages   = 8192;  // 131,072 tokens (32 KiB fixed Graph table)
        c.kv_config.num_qsa_layers = kDefaultQsaLayers;
        c.kv_config.num_kv_heads   = qwen4::paged_kv::kDefaultQsaHkv;
        c.kv_config.head_dim       = qwen4::paged_kv::kDefaultQsaHeadD;
        c.kv_config.format         = fmt;
        if (fmt == qwen4::paged_kv::KvStorageFormat::Q4_0) {
            c.kv_config.num_gpu_pages  = 4096;  // 64K hot tokens (~360 MiB VRAM)
            c.kv_config.num_host_pages = 4096;  // 64K cold tokens (~360 MiB Pinned Host)
        } else if (fmt == qwen4::paged_kv::KvStorageFormat::FP8_E4M3) {
            c.kv_config.num_gpu_pages  = 2048;  // 32K hot tokens (~340 MiB VRAM)
            c.kv_config.num_host_pages = 6144;  // 96K cold tokens (~1.0 GiB Pinned Host)
        } else {
            c.kv_config.num_gpu_pages  = 1024;  // 16K hot BF16 tokens (~320 MiB VRAM)
            c.kv_config.num_host_pages = 7168;  // 112K cold BF16 tokens (~2.24 GiB Pinned Host)
        }
        c.idx_k_format       = qwen4::qsa_idx::IndexerKFormat::FP8_E4M3;  // 41.25 MiB VRAM @ 128K 10L
        c.idx_ws_init_blocks = 32768;                                     // 8.5 MiB VRAM
        return c;
    }
};

struct HybridSessionPoolStats {
    int         active_sessions      = 0;
    int         cached_prefixes      = 0;
    int         free_gpu_kv_pages    = 0;
    int         free_host_kv_pages   = 0;
    std::size_t total_gpu_bytes      = 0u;
    std::size_t total_host_bytes     = 0u;
    std::uint64_t session_swaps      = 0ULL;
    std::uint64_t prefix_cache_hits  = 0ULL;
    std::uint64_t prefix_cache_misses = 0ULL;
};

struct HybridSessionPool {
    HybridSessionPoolConfig                cfg{};
    RecurrentStateLayout                   rec_layout{};
    qwen4::paged_kv::PagedKvPool           kv_pool;
    qwen4::qsa_idx::IndexerKPool           idx_pool;
    qwen4::qsa_idx::QsaIndexerWorkspace    idx_ws;
    ActiveGpuRecurrentSlot                 gpu_slot;

    // Fixed-address active device block table so captured T=1 / T=3 CUDA Graphs
    // never need recapture across session switches or context growth!
    std::int32_t*                          d_active_block_table   = nullptr;
    int                                    active_block_table_cap = 0;

    std::unordered_map<std::string, std::unique_ptr<HybridSession>> sessions;
    std::vector<std::unique_ptr<HybridPrefixEntry>>                 prefix_cache;
    std::string                                                     active_session_id;
    std::uint64_t                                                   access_clock = 0ULL;

    std::uint64_t stat_swaps         = 0ULL;
    std::uint64_t stat_prefix_hits   = 0ULL;
    std::uint64_t stat_prefix_misses = 0ULL;

    HybridSessionPool() = default;
    ~HybridSessionPool() { release(); }

    HybridSessionPool(const HybridSessionPool&) = delete;
    HybridSessionPool& operator=(const HybridSessionPool&) = delete;

    static std::uint64_t hash_tokens(const int* toks, std::size_t n) {
        std::uint64_t h = 14695981039346656037ULL;
        for (std::size_t i = 0; i < n; ++i) {
            h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(toks[i]));
            h *= 1099511628211ULL;
        }
        return h;
    }

    cudaError_t init(const HybridSessionPoolConfig& config, void* external_gpu_rec_buf = nullptr) {
        release();
        if (config.max_sessions <= 0 || config.num_gdn_layers <= 0 || config.num_qsa_layers <= 0) {
            return cudaErrorInvalidValue;
        }
        cfg = config;
        cfg.kv_config.num_qsa_layers = cfg.num_qsa_layers;
        rec_layout = RecurrentStateLayout::make(cfg.num_gdn_layers, cfg.num_qsa_layers);

        cudaError_t err = kv_pool.allocate(cfg.kv_config);
        if (err != cudaSuccess) { release(); return err; }

        err = idx_pool.allocate(cfg.num_qsa_layers, kv_pool.total_pages(), cfg.idx_k_format);
        if (err != cudaSuccess) { release(); return err; }

        err = idx_ws.allocate(cfg.idx_ws_init_blocks);
        if (err != cudaSuccess) { release(); return err; }

        if (external_gpu_rec_buf != nullptr) {
            err = gpu_slot.bind_external(external_gpu_rec_buf, rec_layout);
        } else {
            err = gpu_slot.allocate(rec_layout);
        }
        if (err != cudaSuccess) { release(); return err; }

        active_block_table_cap = std::max(cfg.active_table_max_pages, kv_pool.total_pages());
        err = cudaMalloc(&d_active_block_table, static_cast<std::size_t>(active_block_table_cap) * sizeof(std::int32_t));
        if (err != cudaSuccess) { release(); return err; }
        err = cudaMemset(d_active_block_table, 0xFF, static_cast<std::size_t>(active_block_table_cap) * sizeof(std::int32_t));
        if (err != cudaSuccess) { release(); return err; }

        return cudaSuccess;
    }

    const std::int32_t* active_block_table_device_ptr() const { return d_active_block_table; }
    int active_block_table_capacity() const { return active_block_table_cap; }

    cudaError_t sync_active_block_table(const HybridSession& sess, cudaStream_t stream = 0) {
        if (d_active_block_table == nullptr) return cudaErrorInvalidValue;
        const int n = sess.block_table.num_pages();
        if (n <= 0) return cudaSuccess;
        if (n > active_block_table_cap) return cudaErrorMemoryAllocation;
        return cudaMemcpyAsync(
            d_active_block_table, sess.block_table.h_pages.data(),
            static_cast<std::size_t>(n) * sizeof(std::int32_t),
            cudaMemcpyHostToDevice, stream);
    }

    void release() {
        if (d_active_block_table != nullptr) {
            cudaFree(d_active_block_table);
            d_active_block_table   = nullptr;
            active_block_table_cap = 0;
        }
        for (auto& kv : sessions) {
            if (kv.second) {
                kv_pool.release_table(kv.second->block_table);
                kv.second->release_host_checkpoint();
            }
        }
        sessions.clear();
        for (auto& pe : prefix_cache) {
            if (pe) {
                for (std::int32_t pid : pe->retained_pages) {
                    kv_pool.release_page(pid);
                }
                pe->release_host();
            }
        }
        prefix_cache.clear();
        active_session_id.clear();
        gpu_slot.release();
        idx_ws.release();
        idx_pool.release();
        kv_pool.release();
    }

    HybridSession* find_session(const std::string& session_id) {
        auto it = sessions.find(session_id);
        return (it != sessions.end()) ? it->second.get() : nullptr;
    }

    // Create or retrieve session; evicts LRU inactive session if at `max_sessions`.
    cudaError_t get_or_create_session(const std::string& session_id, HybridSession** out_sess) {
        if (session_id.empty() || out_sess == nullptr) return cudaErrorInvalidValue;
        auto it = sessions.find(session_id);
        if (it != sessions.end()) {
            it->second->last_access_tick = ++access_clock;
            *out_sess = it->second.get();
            return cudaSuccess;
        }

        // Evict LRU inactive session if pool is full
        if (static_cast<int>(sessions.size()) >= cfg.max_sessions) {
            std::string victim_id;
            std::uint64_t oldest = UINT64_MAX;
            for (const auto& entry : sessions) {
                if (entry.first == active_session_id) continue;
                if (entry.second->last_access_tick < oldest) {
                    oldest    = entry.second->last_access_tick;
                    victim_id = entry.first;
                }
            }
            if (!victim_id.empty()) {
                delete_session(victim_id);
            } else {
                return cudaErrorMemoryAllocation;
            }
        }

        auto s = std::make_unique<HybridSession>();
        s->session_id       = session_id;
        s->last_access_tick = ++access_clock;
        CUDA_RETURN_IF_ERROR(s->alloc_host_checkpoint(rec_layout.total_bytes));
        HybridSession* raw = s.get();
        sessions.emplace(session_id, std::move(s));
        *out_sess = raw;
        return cudaSuccess;
    }

    // Fast async GPU <-> Pinned Host swap (~5 ms for 63.1 MiB recurrent state; 0 ms for KV pages!)
    cudaError_t activate_session(const std::string& session_id, cudaStream_t stream = 0) {
        HybridSession* target = nullptr;
        CUDA_RETURN_IF_ERROR(get_or_create_session(session_id, &target));

        if (active_session_id == session_id && target->is_gpu_active) {
            target->last_access_tick = ++access_clock;
            return cudaSuccess;
        }

        // 1. Swap out currently active GPU session -> its pinned host checkpoint
        if (!active_session_id.empty()) {
            HybridSession* cur = find_session(active_session_id);
            if (cur != nullptr && cur->is_gpu_active) {
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                    cur->h_pinned_state, gpu_slot.d_base, rec_layout.total_bytes,
                    cudaMemcpyDeviceToHost, stream));
                cur->has_valid_state = true;
                cur->is_gpu_active   = false;
            }
        }

        // 2. Swap in target session (H2D from pinned host or zero-init if brand new)
        if (target->has_valid_state) {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                gpu_slot.d_base, target->h_pinned_state, rec_layout.total_bytes,
                cudaMemcpyHostToDevice, stream));
            ++stat_swaps;
        } else {
            CUDA_RETURN_IF_ERROR(gpu_slot.zero_async(stream));
            target->has_valid_state = true;
        }

        target->is_gpu_active    = true;
        target->last_access_tick = ++access_clock;
        active_session_id        = session_id;
        CUDA_RETURN_IF_ERROR(sync_active_block_table(*target, stream));
        return cudaSuccess;
    }

    void delete_session(const std::string& session_id) {
        auto it = sessions.find(session_id);
        if (it == sessions.end()) return;
        if (active_session_id == session_id) {
            active_session_id.clear();
        }
        kv_pool.release_table(it->second->block_table);
        it->second->release_host_checkpoint();
        sessions.erase(it);
    }

    // Evict the least-recently-used prefix cache entry, releasing its retained KV pages.
    bool evict_lru_prefix_entry() {
        if (prefix_cache.empty()) return false;
        std::size_t victim = 0u;
        for (std::size_t i = 1u; i < prefix_cache.size(); ++i) {
            if (prefix_cache[i]->last_access_tick < prefix_cache[victim]->last_access_tick) {
                victim = i;
            }
        }
        for (std::int32_t pid : prefix_cache[victim]->retained_pages) {
            kv_pool.release_page(pid);
        }
        prefix_cache[victim]->release_host();
        prefix_cache.erase(prefix_cache.begin() + static_cast<std::ptrdiff_t>(victim));
        return true;
    }

    // Evict the least-recently-used inactive session holding KV pages (never evicts `keep_sid`).
    bool evict_lru_inactive_session(const std::string& keep_sid) {
        std::string victim_id;
        std::uint64_t oldest = UINT64_MAX;
        for (const auto& entry : sessions) {
            if (entry.first == keep_sid || entry.first == active_session_id) continue;
            if (entry.second->block_table.num_pages() <= 0) continue;
            if (entry.second->last_access_tick < oldest) {
                oldest    = entry.second->last_access_tick;
                victim_id = entry.first;
            }
        }
        if (victim_id.empty()) return false;
        delete_session(victim_id);
        return true;
    }

    // Grow session KV + Indexer pages to hold `target_tokens` (spilling old private
    // GPU pages to Pinned Mapped Host RAM AND mirroring GPU Indexer K blocks, and
    // reclaiming LRU cached prefixes / inactive sessions when the page pool is full!).
    cudaError_t ensure_session_tokens(
        HybridSession& sess,
        int target_tokens,
        cudaStream_t stream = 0) {
        if (target_tokens <= 0) return cudaSuccess;
        const int needed_pages = (target_tokens + qwen4::paged_kv::kKvPageTokens - 1) /
                                 qwen4::paged_kv::kKvPageTokens;
        if (needed_pages <= sess.block_table.num_pages()) return cudaSuccess;

        bool dirty = false;
        while (sess.block_table.num_pages() < needed_pages) {
            // If both GPU and Host page pools are exhausted, reclaim LRU prefix cache
            // entries first, then LRU inactive sessions holding cold pages.
            while (kv_pool.num_free_gpu_pages() == 0 && kv_pool.num_free_host_pages() == 0) {
                if (evict_lru_prefix_entry()) continue;
                if (evict_lru_inactive_session(sess.session_id)) continue;
                break;
            }

            std::int32_t pid = -1;
            if (kv_pool.num_free_gpu_pages() > 0) {
                pid = kv_pool.alloc_page(/*prefer_gpu=*/true);
            } else if (kv_pool.num_free_host_pages() > 0) {
                const int cur_n       = sess.block_table.num_pages();
                const int spill_limit = std::max(0, cur_n - cfg.keep_recent_gpu_pages);
                int victim_lp = -1;
                for (int lp = 0; lp < spill_limit; ++lp) {
                    const std::int32_t cand = sess.block_table.h_pages[static_cast<std::size_t>(lp)];
                    if (kv_pool.is_gpu_page(cand) && kv_pool.refcounts[static_cast<std::size_t>(cand)] == 1) {
                        victim_lp = lp;
                        break;
                    }
                }
                if (victim_lp >= 0) {
                    const std::int32_t old_gpu_pid = sess.block_table.h_pages[static_cast<std::size_t>(victim_lp)];
                    std::int32_t new_host_pid = -1;
                    CUDA_RETURN_IF_ERROR(kv_pool.copy_gpu_page_to_host(old_gpu_pid, &new_host_pid, stream));
                    // Keep GPU-resident Indexer K blocks mirrored 1-to-1 with physical page IDs!
                    CUDA_RETURN_IF_ERROR(idx_pool.copy_page_all_layers(old_gpu_pid, new_host_pid, stream));
                    sess.block_table.h_pages[static_cast<std::size_t>(victim_lp)] = new_host_pid;
                    kv_pool.release_page(old_gpu_pid);
                    pid = kv_pool.alloc_page(/*prefer_gpu=*/true);
                    dirty = true;
                } else {
                    pid = kv_pool.alloc_page(/*prefer_gpu=*/false);
                }
            }
            if (pid < 0) return cudaErrorMemoryAllocation;
            sess.block_table.h_pages.push_back(pid);
            dirty = true;
        }
        if (dirty) {
            CUDA_RETURN_IF_ERROR(sess.block_table.sync_to_device(stream));
            if (sess.is_gpu_active) {
                CUDA_RETURN_IF_ERROR(sync_active_block_table(sess, stream));
            }
        }
        return cudaSuccess;
    }

    // Trim a session back to `new_seq_len` (reclaiming trailing private KV pages,
    // including any pre-allocated headroom pages even if `sess.seq_len` was already updated).
    cudaError_t rollback_session_tokens(HybridSession& sess, int new_seq_len, cudaStream_t stream = 0) {
        if (new_seq_len < 0) return cudaErrorInvalidValue;
        const int keep_pages = (new_seq_len + qwen4::paged_kv::kKvPageTokens - 1) /
                               qwen4::paged_kv::kKvPageTokens;
        if (new_seq_len >= sess.seq_len && sess.block_table.num_pages() <= keep_pages) {
            return cudaSuccess;
        }
        bool trimmed = false;
        while (sess.block_table.num_pages() > keep_pages) {
            const std::int32_t pid = sess.block_table.h_pages.back();
            sess.block_table.h_pages.pop_back();
            kv_pool.release_page(pid);
            trimmed = true;
        }
        sess.seq_len = std::min(sess.seq_len, new_seq_len);
        if (static_cast<int>(sess.token_history.size()) > new_seq_len) {
            sess.token_history.resize(static_cast<std::size_t>(new_seq_len));
        }
        if (trimmed) {
            CUDA_RETURN_IF_ERROR(sess.block_table.sync_to_device(stream));
            if (sess.is_gpu_active) {
                CUDA_RETURN_IF_ERROR(sync_active_block_table(sess, stream));
            }
        }
        return cudaSuccess;
    }

    // Reset session to empty (releases all KV pages, zeroes recurrent state if active).
    cudaError_t reset_session(const std::string& session_id, cudaStream_t stream = 0) {
        HybridSession* s = find_session(session_id);
        if (s == nullptr) return cudaErrorInvalidValue;
        kv_pool.release_table(s->block_table);
        s->seq_len = 0;
        s->token_history.clear();
        s->has_valid_state = false;
        if (s->is_gpu_active) {
            CUDA_RETURN_IF_ERROR(gpu_slot.zero_async(stream));
            s->has_valid_state = true;
        }
        return cudaSuccess;
    }

    // -------------------------------------------------------------------------
    // Shared System Prompt Prefix Caching (Hybrid CoW KV Pages + GDN Checkpoint)
    // -------------------------------------------------------------------------

    // Snapshot the active session's current state at `prefix_len` (must be <= seq_len
    // and aligned to kKvPageTokens = 16; rounded down to nearest multiple of 16).
    cudaError_t cache_prefix_from_active(
        const std::string& session_id,
        int prefix_len,
        cudaStream_t stream = 0) {
        if (cfg.max_prefix_entries <= 0) return cudaSuccess;
        HybridSession* s = find_session(session_id);
        if (s == nullptr || !s->is_gpu_active) return cudaErrorInvalidValue;

        const int aligned_len = (std::min(prefix_len, s->seq_len) / qwen4::paged_kv::kKvPageTokens) *
                                qwen4::paged_kv::kKvPageTokens;
        if (aligned_len <= 0 || static_cast<int>(s->token_history.size()) < aligned_len) {
            return cudaSuccess;
        }
        const int num_pages = aligned_len / qwen4::paged_kv::kKvPageTokens;
        if (s->block_table.num_pages() < num_pages) return cudaErrorInvalidValue;

        const std::uint64_t h = hash_tokens(s->token_history.data(), static_cast<std::size_t>(aligned_len));
        // Skip duplicate entry if identical prefix is already cached
        for (auto& pe : prefix_cache) {
            if (pe->hash == h && static_cast<int>(pe->tokens.size()) == aligned_len &&
                std::memcmp(pe->tokens.data(), s->token_history.data(),
                            static_cast<std::size_t>(aligned_len) * sizeof(int)) == 0) {
                pe->last_access_tick = ++access_clock;
                return cudaSuccess;
            }
        }

        // Evict LRU prefix entry if at capacity
        if (static_cast<int>(prefix_cache.size()) >= cfg.max_prefix_entries) {
            std::size_t victim = 0u;
            for (std::size_t i = 1u; i < prefix_cache.size(); ++i) {
                if (prefix_cache[i]->last_access_tick < prefix_cache[victim]->last_access_tick) {
                    victim = i;
                }
            }
            for (std::int32_t pid : prefix_cache[victim]->retained_pages) {
                kv_pool.release_page(pid);
            }
            prefix_cache[victim]->release_host();
            prefix_cache.erase(prefix_cache.begin() + static_cast<std::ptrdiff_t>(victim));
        }

        auto pe = std::make_unique<HybridPrefixEntry>();
        CUDA_RETURN_IF_ERROR(pe->alloc_host(rec_layout.total_bytes));
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            pe->h_pinned_state, gpu_slot.d_base, rec_layout.total_bytes,
            cudaMemcpyDeviceToHost, stream));
        // Ensure snapshot copy completes before returning so caller may continue mutating GPU state
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));

        pe->hash = h;
        pe->tokens.assign(s->token_history.begin(), s->token_history.begin() + aligned_len);
        pe->retained_pages.reserve(static_cast<std::size_t>(num_pages));
        for (int lp = 0; lp < num_pages; ++lp) {
            const std::int32_t pid = s->block_table.h_pages[static_cast<std::size_t>(lp)];
            kv_pool.retain_page(pid);
            pe->retained_pages.push_back(pid);
        }
        pe->last_access_tick = ++access_clock;
        prefix_cache.push_back(std::move(pe));
        return cudaSuccess;
    }

    // Match longest cached prefix against `prompt_tokens` for an activated session.
    // Guarantees at least 1 trailing token remains unprefilled so LM-head logits
    // can be produced for the final prompt position.
    // On hit: retains shared CoW KV/Indexer pages + H2D restores 63.1 MiB GDN checkpoint!
    cudaError_t match_and_restore_prefix(
        const std::string& session_id,
        const std::vector<int>& prompt_tokens,
        int* out_matched_tokens,
        cudaStream_t stream = 0) {
        if (out_matched_tokens == nullptr) return cudaErrorInvalidValue;
        *out_matched_tokens = 0;

        HybridSession* s = find_session(session_id);
        if (s == nullptr || !s->is_gpu_active) return cudaErrorInvalidValue;
        if (prompt_tokens.size() <= static_cast<std::size_t>(qwen4::paged_kv::kKvPageTokens)) {
            ++stat_prefix_misses;
            return cudaSuccess;
        }

        HybridPrefixEntry* best = nullptr;
        for (auto& pe : prefix_cache) {
            const std::size_t plen = pe->tokens.size();
            if (plen >= prompt_tokens.size()) continue;  // Leave >= 1 token to compute final logits
            if (best != nullptr && plen <= best->tokens.size()) continue;
            if (hash_tokens(prompt_tokens.data(), plen) != pe->hash) continue;
            if (std::memcmp(prompt_tokens.data(), pe->tokens.data(), plen * sizeof(int)) == 0) {
                best = pe.get();
            }
        }

        if (best == nullptr) {
            ++stat_prefix_misses;
            return cudaSuccess;
        }

        // Release any old pages owned by this session and attach shared CoW prefix pages
        kv_pool.release_table(s->block_table);
        s->block_table.h_pages.reserve(best->retained_pages.size());
        for (std::int32_t pid : best->retained_pages) {
            kv_pool.retain_page(pid);
            s->block_table.h_pages.push_back(pid);
        }
        CUDA_RETURN_IF_ERROR(s->block_table.sync_to_device(stream));
        CUDA_RETURN_IF_ERROR(sync_active_block_table(*s, stream));

        // Restore GDN + Conv1D + PLE + Indexer-K-tail checkpoint H2D (~2.5 ms!)
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            gpu_slot.d_base, best->h_pinned_state, rec_layout.total_bytes,
            cudaMemcpyHostToDevice, stream));

        const int matched = static_cast<int>(best->tokens.size());
        s->seq_len = matched;
        s->token_history.assign(best->tokens.begin(), best->tokens.end());
        s->has_valid_state     = true;
        best->last_access_tick = ++access_clock;
        ++stat_prefix_hits;
        *out_matched_tokens = matched;
        return cudaSuccess;
    }

    HybridSessionPoolStats stats() const {
        HybridSessionPoolStats st{};
        st.active_sessions     = static_cast<int>(sessions.size());
        st.cached_prefixes     = static_cast<int>(prefix_cache.size());
        st.free_gpu_kv_pages   = kv_pool.num_free_gpu_pages();
        st.free_host_kv_pages  = kv_pool.num_free_host_pages();
        st.total_gpu_bytes     = kv_pool.gpu_bytes + idx_pool.gpu_bytes + idx_ws.device_bytes +
                                 (gpu_slot.owns_memory ? rec_layout.total_bytes : 0u);
        st.total_host_bytes    = kv_pool.host_bytes +
                                 (sessions.size() + prefix_cache.size()) * rec_layout.total_bytes;
        st.session_swaps       = stat_swaps;
        st.prefix_cache_hits   = stat_prefix_hits;
        st.prefix_cache_misses = stat_prefix_misses;
        return st;
    }
};

}  // namespace qwen4::session
