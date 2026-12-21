#pragma once

#include "engine/engine_hooks.cuh"
#include "engine/final_runtime.cuh"
#include "q4sm120_engine.cuh"
#include "q4sm120_mtp.cuh"
#include "q4sm120_paged_kv.cuh"
#include "q4sm120_session_pool.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/qsa_indexer.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace qwen4::q4sm_final {

// End-to-end adapter connecting:
//   - Two-Tier Paged KV (GPU hot + Pinned Mapped Host cold, BF16 / FP8_E4M3 / Q4_0)
//   - True 10-Layer QSA Indexer (compressed GPU K cache + Top-512 selection + sparse paged attn)
//   - Single-User Multi-Session Hybrid State Pool (2-4 sessions + CoW shared prefix caching)
//   - Bit-exact T=3 speculative rollback for 10L Indexer rolling 3-token K tail
// Zero third-party op libraries (libcudart only). Zero std::exit().
struct LongCtxSessionAdapter {
    struct IdxLayerWeights {
        qwen4::q4sm::Q4sm120TensorView q_proj;
        qwen4::q4sm::Q4sm120TensorView k_proj;
        qwen4::q4sm::Q4sm120TensorView q_norm;
        qwen4::q4sm::Q4sm120TensorView k_norm;
        bool valid = false;
    };

    qwen4::session::HybridSessionPool pool;
    std::vector<IdxLayerWeights>      idx_weights;
    int                               num_qsa_layers = 0;
    int                               max_chunk_T    = 0;
    bool                              has_all_indexers = false;

    // Adapter scratchpad (~1.15 MiB total VRAM for chunk_max=512, 10 QSA layers)
    void*          d_scratch       = nullptr;
    __nv_bfloat16* d_idx_q_raw     = nullptr;  // [max_chunk_T, 512] BF16
    __nv_bfloat16* d_idx_k_raw     = nullptr;  // [max_chunk_T, 128] BF16
    __nv_bfloat16* d_idx_q_out     = nullptr;  // [max_chunk_T, 512] BF16
    __nv_bfloat16* d_snap_idx_tail = nullptr;  // [num_qsa, 3, 128] BF16
    __nv_bfloat16* d_k_tape_t3     = nullptr;  // [num_qsa, 3, 128] BF16

    static constexpr const char* kStatelessSessionId = "__stateless__";

    ~LongCtxSessionAdapter() { release(); }

    void release() {
        if (d_scratch != nullptr) {
            cudaFree(d_scratch);
            d_scratch = nullptr;
        }
        d_idx_q_raw = d_idx_k_raw = d_idx_q_out = nullptr;
        d_snap_idx_tail = d_k_tape_t3 = nullptr;
        pool.release();
        idx_weights.clear();
        num_qsa_layers = 0;
        max_chunk_T = 0;
        has_all_indexers = false;
    }

    static std::string normalize_sid(const char* session_id) {
        if (session_id == nullptr || session_id[0] == '\0') {
            return std::string(kStatelessSessionId);
        }
        return std::string(session_id);
    }

    static cudaError_t project_idx_linear(
        const __nv_bfloat16* x,
        const qwen4::q4sm::Q4sm120TensorView& w,
        __nv_bfloat16* y,
        int T,
        cudaStream_t stream) {
        const int N = static_cast<int>(w.shape[0]);
        const int K = static_cast<int>(w.shape[1]);
        if (w.dtype == qwen4::fmt::Q4SM120_DTYPE_NVFP4) {
            if (T == 1) {
                if (w.wht_block == 0 && (K % 256) == 0 && (N % 4) == 0) {
                    qwen4::q4sm_turbo::gemv_nvfp4_turbo_raw_bf16(
                        x, static_cast<const std::uint8_t*>(w.d_data),
                        static_cast<const std::uint8_t*>(w.d_scales),
                        w.tensor_scale, y, N, K, stream);
                } else {
                    qwen4::q4sm::gemv_nvfp4_raw_bf16(
                        x, static_cast<const std::uint8_t*>(w.d_data),
                        static_cast<const std::uint8_t*>(w.d_scales),
                        w.tensor_scale, y, N, K, static_cast<int>(w.wht_block), stream);
                }
            } else if (T == 3) {
                qwen4::q4sm_mtp::gemm_nvfp4_raw_t3_bf16(
                    x, static_cast<const std::uint8_t*>(w.d_data),
                    static_cast<const std::uint8_t*>(w.d_scales),
                    w.tensor_scale, y, N, K, static_cast<int>(w.wht_block), stream);
            } else {
                qwen4::q4sm::gemm_nvfp4_w4a16_mma_bf16(
                    x, static_cast<const std::uint8_t*>(w.d_data),
                    static_cast<const std::uint8_t*>(w.d_scales),
                    w.tensor_scale, y, T, N, K, static_cast<int>(w.wht_block), stream);
            }
        } else if (w.dtype == qwen4::fmt::Q4SM120_DTYPE_BF16) {
            if (T == 1) {
                qwen4::q4sm::gemv_bf16_raw(x, static_cast<const __nv_bfloat16*>(w.d_data), y, N, K, stream);
            } else if (T <= 4) {
                qwen4::q4sm_mtp::gemm_bf16_raw_tn(
                    x, static_cast<const __nv_bfloat16*>(w.d_data), y, T, N, K, stream);
            } else {
                ::gemm_bf16_v5_mma(x, static_cast<const __nv_bfloat16*>(w.d_data), y, T, N, K, stream);
            }
        } else {
            return cudaErrorInvalidValue;
        }
        return cudaSuccess;
    }

    cudaError_t init(
        const qwen4::q4sm::Q4sm120Model& model,
        Q4sm120FinalRuntime& rt,
        int max_seq,
        int chunk_max,
        qwen4::paged_kv::KvStorageFormat kv_fmt = qwen4::paged_kv::KvStorageFormat::FP8_E4M3,
        int max_sessions = 4,
        cudaStream_t stream = 0) {
        release();
        if (rt.d_state_buf == nullptr || rt.num_qsa_layers <= 0 || max_seq <= 0) {
            return cudaErrorInvalidValue;
        }
        num_qsa_layers = rt.num_qsa_layers;
        max_chunk_T    = std::max(chunk_max, 64);

        // 1. Bind per-QSA-layer indexer weights from model.tensor_map (if present in .q4sm120)
        idx_weights.resize(static_cast<std::size_t>(num_qsa_layers));
        int qi = 0;
        int found_idx = 0;
        for (int il = 0; il < static_cast<int>(model.layers.size()); ++il) {
            if (!model.layers[static_cast<std::size_t>(il)].is_qsa) continue;
            char pfx[32];
            std::snprintf(pfx, sizeof(pfx), "L%02d.qsa.indexer_", il);
            auto lookup = [&](const char* suffix) -> qwen4::q4sm::Q4sm120TensorView {
                auto it = model.tensor_map.find(std::string(pfx) + suffix);
                return (it != model.tensor_map.end()) ? it->second : qwen4::q4sm::Q4sm120TensorView{};
            };
            IdxLayerWeights& w = idx_weights[static_cast<std::size_t>(qi)];
            w.q_proj = lookup("q_proj");
            w.k_proj = lookup("k_proj");
            w.q_norm = lookup("q_norm");
            w.k_norm = lookup("k_norm");
            w.valid  = w.q_proj.valid() && w.k_proj.valid() && w.q_norm.valid() && w.k_norm.valid();
            if (w.valid) ++found_idx;
            ++qi;
        }
        has_all_indexers = (found_idx == num_qsa_layers && num_qsa_layers > 0);

        // 2. Compute VRAM-safe GPU hot + Pinned Host cold page counts (zero WDDM paging!)
        auto cfg = qwen4::session::HybridSessionPoolConfig::make_16gb_128k_preset(kv_fmt, max_sessions);
        cfg.num_gdn_layers           = std::max(rt.num_gdn_layers, 1);
        cfg.num_qsa_layers           = num_qsa_layers;
        cfg.kv_config.num_qsa_layers = num_qsa_layers;
        cfg.active_table_max_pages   = std::max(256, qwen4::div_up(max_seq + 64, qwen4::paged_kv::kKvPageTokens));
        cfg.idx_ws_init_blocks       = std::max(1024, qwen4::div_up(max_seq + 64, qwen4::qsa_idx::kIdxCompressRatio));

        const int pages_for_seq = qwen4::div_up(max_seq + 64, qwen4::paged_kv::kKvPageTokens);
        const int total_pages_target = (max_seq <= 16384)
            ? std::min(8192, std::max(pages_for_seq + 128, pages_for_seq * std::min(max_sessions, 2)))
            : (pages_for_seq + 256);

        const std::size_t kv_plane_b =
            qwen4::paged_kv::kv_page_data_bytes_per_plane(kv_fmt, 2, 256) +
            qwen4::paged_kv::kv_page_scale_bytes_per_plane(kv_fmt, 2, 256);
        const std::size_t gpu_bytes_per_page = static_cast<std::size_t>(num_qsa_layers) * 2u * kv_plane_b;
        const std::size_t est_idx_k_bytes =
            static_cast<std::size_t>(total_pages_target) * static_cast<std::size_t>(num_qsa_layers) * 4u * 132u;
        const std::size_t est_idx_ws_bytes =
            static_cast<std::size_t>(cfg.idx_ws_init_blocks) * 64u * sizeof(float) + 2u * 1024u * 1024u;

        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            free_b = 1024ULL * 1024ULL * 1024ULL;
        }
        constexpr std::size_t kWddmSafetyReserve = 420ULL * 1024ULL * 1024ULL;
        constexpr std::size_t kMaxGpuKvBudget    = 768ULL * 1024ULL * 1024ULL;
        const std::size_t fixed_overhead = kWddmSafetyReserve + est_idx_k_bytes + est_idx_ws_bytes + (32ULL << 20);
        const std::size_t avail_gpu_kv =
            (free_b > fixed_overhead) ? std::min(free_b - fixed_overhead, kMaxGpuKvBudget) : (64ULL << 20);

        int gpu_pages = static_cast<int>(avail_gpu_kv / std::max<std::size_t>(gpu_bytes_per_page, 1u));
        gpu_pages = std::max(64, std::min(gpu_pages, total_pages_target));
        int host_pages = std::max(0, total_pages_target - gpu_pages);
        // Keep a modest Pinned Host cold spillover buffer for multi-session switching at long contexts.
        if (max_seq > 16384 && host_pages < 2048) {
            host_pages = 2048;
        }

        cfg.kv_config.num_gpu_pages  = gpu_pages;
        cfg.kv_config.num_host_pages = host_pages;
        cfg.keep_recent_gpu_pages    = std::min(64, std::max(8, gpu_pages / 4));

        const auto expected_layout = qwen4::session::RecurrentStateLayout::make(cfg.num_gdn_layers, cfg.num_qsa_layers);
        if (rt.state_bytes < expected_layout.total_bytes) {
            std::fprintf(stderr, "[ERROR] LongCtxSessionAdapter: rt.state_bytes=%zu < rec_layout=%zu\n",
                         rt.state_bytes, expected_layout.total_bytes);
            return cudaErrorInvalidValue;
        }

        CUDA_TRY_CLEANUP(pool.init(cfg, rt.d_state_buf), release());

        // 3. Allocate tiny adapter scratchpad
        auto align256 = [](std::size_t n) { return (n + 255ULL) & ~255ULL; };
        const std::size_t q_raw_b = static_cast<std::size_t>(max_chunk_T) * 512u * sizeof(__nv_bfloat16);
        const std::size_t k_raw_b = static_cast<std::size_t>(max_chunk_T) * 128u * sizeof(__nv_bfloat16);
        const std::size_t q_out_b = q_raw_b;
        const std::size_t tail_b  = static_cast<std::size_t>(num_qsa_layers) * 3u * 128u * sizeof(__nv_bfloat16);
        std::size_t off = 0;
        auto add = [&](std::size_t b) { off = align256(off) + b; };
        add(q_raw_b);
        add(k_raw_b);
        add(q_out_b);
        add(tail_b);
        add(tail_b);
        const std::size_t total_sc = align256(off);
        CUDA_TRY_CLEANUP(cudaMalloc(&d_scratch, total_sc), release());
        CUDA_TRY_CLEANUP(cudaMemset(d_scratch, 0, total_sc), release());

        auto* p = static_cast<std::uint8_t*>(d_scratch);
        off = 0;
        auto alloc = [&](std::size_t b) -> void* {
            off = align256(off);
            void* ptr = p + off;
            off += b;
            return ptr;
        };
        d_idx_q_raw     = static_cast<__nv_bfloat16*>(alloc(q_raw_b));
        d_idx_k_raw     = static_cast<__nv_bfloat16*>(alloc(k_raw_b));
        d_idx_q_out     = static_cast<__nv_bfloat16*>(alloc(q_out_b));
        d_snap_idx_tail = static_cast<__nv_bfloat16*>(alloc(tail_b));
        d_k_tape_t3     = static_cast<__nv_bfloat16*>(alloc(tail_b));

        // 4. Pre-activate stateless session with initial pages so Graph capture sees valid page IDs
        CUDA_TRY_CLEANUP(pool.activate_session(kStatelessSessionId, stream), release());
        auto* s0 = pool.find_session(kStatelessSessionId);
        if (s0 == nullptr) { release(); return cudaErrorUnknown; }
        CUDA_TRY_CLEANUP(pool.ensure_session_tokens(*s0, std::min(max_seq, 64), stream), release());
        CUDA_TRY_CLEANUP(cudaStreamSynchronize(stream), release());

        // 5. Bind both QSA Paged/Indexer and Multi-Session hooks onto runtime
        rt.qsa_kv_hook  = make_qsa_hook();
        rt.session_hook = make_session_hook();
        return cudaSuccess;
    }

    // -------------------------------------------------------------------------
    // QsaSparseKvHook callbacks
    // -------------------------------------------------------------------------
    static cudaError_t append_cb(
        void* ctx,
        int qsa_layer_idx,
        const __nv_bfloat16* x_branch,
        const __nv_bfloat16* q_full,
        const __nv_bfloat16* k_raw,
        const __nv_bfloat16* v_raw,
        const float* q_norm_w,
        const float* k_norm_w,
        __nv_bfloat16* q_out,
        __nv_bfloat16* gate_out,
        int T,
        int pos_offset_fallback,
        const int* d_pos,
        float eps,
        double rope_theta,
        cudaStream_t stream) {
        auto* self = static_cast<LongCtxSessionAdapter*>(ctx);
        const std::int32_t* d_bt = self->pool.active_block_table_device_ptr();
        const int bt_cap         = self->pool.active_block_table_capacity();

        CUDA_RETURN_IF_ERROR(qwen4::paged_kv::qsa_paged_qkv_norm_rope_append(
            q_full, k_raw, v_raw, q_norm_w, k_norm_w, q_out, gate_out,
            self->pool.kv_pool.layer_view(qsa_layer_idx),
            d_bt, bt_cap, T, pos_offset_fallback, d_pos, eps, rope_theta, stream));

        const IdxLayerWeights& iw = self->idx_weights[static_cast<std::size_t>(qsa_layer_idx)];
        if (iw.valid && x_branch != nullptr) {
            CUDA_RETURN_IF_ERROR(project_idx_linear(x_branch, iw.q_proj, self->d_idx_q_raw, T, stream));
            CUDA_RETURN_IF_ERROR(project_idx_linear(x_branch, iw.k_proj, self->d_idx_k_raw, T, stream));
            if (T == 3) {
                __nv_bfloat16* tape_dst =
                    self->d_k_tape_t3 + static_cast<std::size_t>(qsa_layer_idx) * 3u * 128u;
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                    tape_dst, self->d_idx_k_raw, 3u * 128u * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream));
            }
            CUDA_RETURN_IF_ERROR(qwen4::qsa_idx::qsa_indexer_prepare_and_append(
                self->d_idx_q_raw, self->d_idx_k_raw,
                static_cast<const float*>(iw.q_norm.d_data),
                static_cast<const float*>(iw.k_norm.d_data),
                self->d_idx_q_out,
                self->pool.gpu_slot.idx_tail_for_layer(qsa_layer_idx),
                self->pool.idx_pool.layer_view(qsa_layer_idx),
                d_bt, bt_cap, T, pos_offset_fallback, d_pos, eps, rope_theta, stream));
        }
        return cudaSuccess;
    }

    static cudaError_t attend_cb(
        void* ctx,
        int qsa_layer_idx,
        const __nv_bfloat16* q,
        __nv_bfloat16* out,
        int T,
        int pos_offset_fallback,
        const int* d_pos,
        bool is_prefill,
        cudaStream_t stream) {
        auto* self = static_cast<LongCtxSessionAdapter*>(ctx);
        const std::int32_t* d_bt = self->pool.active_block_table_device_ptr();
        const int bt_cap         = self->pool.active_block_table_capacity();
        const auto& kv_view      = self->pool.kv_pool.layer_view(qsa_layer_idx);
        const auto& idx_view     = self->pool.idx_pool.layer_view(qsa_layer_idx);
        const IdxLayerWeights& iw = self->idx_weights[static_cast<std::size_t>(qsa_layer_idx)];

        if (iw.valid) {
            if (is_prefill) {
                return qwen4::qsa_idx::qsa_sparse_attend_paged_prefill(
                    q, self->d_idx_q_out, kv_view, idx_view, d_bt, bt_cap,
                    self->pool.idx_ws, out, T, pos_offset_fallback, stream);
            }
            CUDA_RETURN_IF_ERROR(qwen4::qsa_idx::qsa_indexer_select_top512(
                self->d_idx_q_out, idx_view, d_bt, bt_cap, T, pos_offset_fallback, d_pos,
                self->pool.idx_ws, stream));
            return qwen4::qsa_idx::qsa_sparse_attend_paged_decode(
                q, kv_view, d_bt, bt_cap, self->pool.idx_ws, out, T, pos_offset_fallback, d_pos, stream);
        }

        // Dense paged fallback when model file lacks QSA indexer tensors (0xFF => -1 dense mode)
        if (!is_prefill) {
            CUDA_RETURN_IF_ERROR(cudaMemsetAsync(
                self->pool.idx_ws.d_sel_counts, 0xFF, static_cast<std::size_t>(T) * sizeof(std::int32_t), stream));
            return qwen4::qsa_idx::qsa_sparse_attend_paged_decode(
                q, kv_view, d_bt, bt_cap, self->pool.idx_ws, out, T, pos_offset_fallback, d_pos, stream);
        }
        CUDA_RETURN_IF_ERROR(cudaMemsetAsync(
            self->pool.idx_ws.d_sel_counts, 0xFF, 4u * sizeof(std::int32_t), stream));
        for (int off = 0; off < T; off += 4) {
            const int cur = std::min(4, T - off);
            CUDA_RETURN_IF_ERROR(qwen4::qsa_idx::qsa_sparse_attend_paged_decode(
                q + static_cast<std::size_t>(off) * 4096u,
                kv_view, d_bt, bt_cap, self->pool.idx_ws,
                out + static_cast<std::size_t>(off) * 4096u,
                cur, pos_offset_fallback + off, nullptr, stream));
        }
        return cudaSuccess;
    }

    static cudaError_t snapshot_t3_cb(void* ctx, cudaStream_t stream) {
        auto* self = static_cast<LongCtxSessionAdapter*>(ctx);
        if (!self->has_all_indexers) return cudaSuccess;
        const std::size_t bytes = static_cast<std::size_t>(self->num_qsa_layers) * 3u * 128u * sizeof(__nv_bfloat16);
        return cudaMemcpyAsync(
            self->d_snap_idx_tail, self->pool.gpu_slot.d_idx_tail_k, bytes,
            cudaMemcpyDeviceToDevice, stream);
    }

    static cudaError_t rewind_t3_cb(void* ctx, int base_pos, int n_keep, cudaStream_t stream) {
        auto* self = static_cast<LongCtxSessionAdapter*>(ctx);
        if (!self->has_all_indexers) return cudaSuccess;
        return qwen4::qsa_idx::qsa_indexer_tail_rewind_replay(
            self->d_snap_idx_tail, self->d_k_tape_t3, self->pool.gpu_slot.d_idx_tail_k,
            self->num_qsa_layers, base_pos, n_keep, stream);
    }

    // Proactively reclaim LRU cached prefixes before spilling GPU hot pages to Pinned Host RAM,
    // keeping single-request 128K 100% GPU-resident; full-pool eviction is handled by HybridSessionPool.
    cudaError_t ensure_tokens_prefer_gpu(
        qwen4::session::HybridSession& sess,
        int target_tokens,
        cudaStream_t stream) {
        const int needed_pages = (target_tokens + qwen4::paged_kv::kKvPageTokens - 1) /
                                 qwen4::paged_kv::kKvPageTokens;
        const int delta_pages = std::max(0, needed_pages - sess.block_table.num_pages());
        while (delta_pages > 0 && pool.kv_pool.num_free_gpu_pages() < delta_pages &&
               pool.evict_lru_prefix_entry()) {
        }
        return pool.ensure_session_tokens(sess, target_tokens, stream);
    }

    // -------------------------------------------------------------------------
    // SessionPoolHook callbacks (Multi-Turn Continuation + Shared Prefix Cache)
    // -------------------------------------------------------------------------
    static cudaError_t bind_session_cb(
        void* ctx,
        const char* session_id,
        const int* prompt_ids,
        int prompt_len,
        int* out_matched_prefix_len,
        cudaStream_t stream) {
        auto* self = static_cast<LongCtxSessionAdapter*>(ctx);
        if (out_matched_prefix_len == nullptr) return cudaErrorInvalidValue;
        *out_matched_prefix_len = 0;

        const bool is_stateless = (session_id == nullptr || session_id[0] == '\0');
        const std::string sid   = normalize_sid(session_id);

        CUDA_RETURN_IF_ERROR(self->pool.activate_session(sid, stream));
        auto* sess = self->pool.find_session(sid);
        if (sess == nullptr) return cudaErrorUnknown;

        // 1. Multi-turn continuation: if named session history is an exact strict prefix of prompt_ids
        if (!is_stateless && sess->seq_len > 0 && sess->seq_len < prompt_len &&
            static_cast<int>(sess->token_history.size()) >= sess->seq_len &&
            std::memcmp(sess->token_history.data(), prompt_ids,
                        static_cast<std::size_t>(sess->seq_len) * sizeof(int)) == 0) {
            CUDA_RETURN_IF_ERROR(self->ensure_tokens_prefer_gpu(*sess, prompt_len + 16, stream));
            *out_matched_prefix_len = sess->seq_len;
            return cudaSuccess;
        }

        // 2. Fresh or diverged prompt: reset session and check Shared System Prompt Prefix Cache
        CUDA_RETURN_IF_ERROR(self->pool.reset_session(sid, stream));
        std::vector<int> prompt_vec(prompt_ids, prompt_ids + prompt_len);
        int matched = 0;
        CUDA_RETURN_IF_ERROR(self->pool.match_and_restore_prefix(sid, prompt_vec, &matched, stream));
        CUDA_RETURN_IF_ERROR(self->ensure_tokens_prefer_gpu(*sess, prompt_len + 16, stream));
        *out_matched_prefix_len = matched;
        return cudaSuccess;
    }

    static cudaError_t ensure_tokens_cb(
        void* ctx,
        const char* session_id,
        int target_tokens,
        cudaStream_t stream) {
        auto* self = static_cast<LongCtxSessionAdapter*>(ctx);
        auto* sess = self->pool.find_session(normalize_sid(session_id));
        if (sess == nullptr) return cudaErrorInvalidValue;
        return self->ensure_tokens_prefer_gpu(*sess, target_tokens, stream);
    }

    static cudaError_t cache_prefix_cb(
        void* ctx,
        const char* session_id,
        const int* prompt_ids,
        int prefix_len,
        cudaStream_t stream) {
        auto* self = static_cast<LongCtxSessionAdapter*>(ctx);
        const std::string sid = normalize_sid(session_id);
        auto* sess = self->pool.find_session(sid);
        if (sess == nullptr || prefix_len < qwen4::paged_kv::kKvPageTokens) return cudaSuccess;
        sess->seq_len = prefix_len;
        sess->token_history.assign(prompt_ids, prompt_ids + prefix_len);
        return self->pool.cache_prefix_from_active(sid, prefix_len, stream);
    }

    static cudaError_t save_session_cb(
        void* ctx,
        const char* session_id,
        const int* full_history_ids,
        int committed_len,
        cudaStream_t stream) {
        auto* self = static_cast<LongCtxSessionAdapter*>(ctx);
        const bool is_stateless = (session_id == nullptr || session_id[0] == '\0');
        const std::string sid   = normalize_sid(session_id);
        auto* sess = self->pool.find_session(sid);
        if (sess == nullptr) return cudaSuccess;
        if (is_stateless) {
            return self->pool.reset_session(sid, stream);
        }
        sess->seq_len = committed_len;
        sess->token_history.assign(full_history_ids, full_history_ids + committed_len);
        return self->pool.rollback_session_tokens(*sess, committed_len, stream);
    }

    static cudaError_t drop_session_cb(void* ctx, const char* session_id) {
        auto* self = static_cast<LongCtxSessionAdapter*>(ctx);
        if (session_id == nullptr || session_id[0] == '\0') return cudaErrorInvalidValue;
        self->pool.delete_session(session_id);
        return cudaSuccess;
    }

    static void get_stats_cb(void* ctx, SessionPoolMetrics* out_metrics) {
        if (!ctx || !out_metrics) return;
        const auto* self = static_cast<const LongCtxSessionAdapter*>(ctx);
        const auto st    = self->pool.stats();
        out_metrics->active_sessions     = st.active_sessions;
        out_metrics->cached_prefixes     = st.cached_prefixes;
        out_metrics->free_gpu_kv_pages   = st.free_gpu_kv_pages;
        out_metrics->free_host_kv_pages  = st.free_host_kv_pages;
        out_metrics->total_gpu_bytes     = st.total_gpu_bytes;
        out_metrics->total_host_bytes    = st.total_host_bytes;
        out_metrics->session_swaps       = st.session_swaps;
        out_metrics->prefix_cache_hits   = st.prefix_cache_hits;
        out_metrics->prefix_cache_misses = st.prefix_cache_misses;
    }

    QsaSparseKvHook make_qsa_hook() {
        QsaSparseKvHook h{};
        h.ctx         = this;
        h.append      = &LongCtxSessionAdapter::append_cb;
        h.attend      = &LongCtxSessionAdapter::attend_cb;
        h.snapshot_t3 = &LongCtxSessionAdapter::snapshot_t3_cb;
        h.rewind_t3   = &LongCtxSessionAdapter::rewind_t3_cb;
        return h;
    }

    SessionPoolHook make_session_hook() {
        SessionPoolHook h{};
        h.ctx           = this;
        h.bind_session  = &LongCtxSessionAdapter::bind_session_cb;
        h.ensure_tokens = &LongCtxSessionAdapter::ensure_tokens_cb;
        h.cache_prefix  = &LongCtxSessionAdapter::cache_prefix_cb;
        h.save_session  = &LongCtxSessionAdapter::save_session_cb;
        h.drop_session  = &LongCtxSessionAdapter::drop_session_cb;
        h.get_stats     = &LongCtxSessionAdapter::get_stats_cb;
        return h;
    }
};

}  // namespace qwen4::q4sm_final
