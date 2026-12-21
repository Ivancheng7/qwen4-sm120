#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace qwen4::q4sm_final {

// Sampling configuration shared between CLI, daemon protocol, C ABI, and pluggable Sampler modules.
struct SamplingConfig {
    float         temperature        = 0.0f;   // <= 0.0 uses exact greedy argmax fast path
    int           top_k              = 0;      // 0 = disabled
    float         top_p              = 1.0f;   // 1.0 = disabled
    float         min_p              = 0.0f;   // 0.0 = disabled
    float         repetition_penalty = 1.0f;   // 1.0 = disabled
    int           repetition_window  = 64;     // trailing history window for repetition penalty
    std::uint64_t seed               = 42ULL;
    std::uint64_t step_index         = 0ULL;

    bool is_greedy() const {
        return temperature <= 0.0f && repetition_penalty == 1.0f;
    }
};

// Lock-free cancellation token checked between prefill chunks and decode steps.
struct CancelToken {
    const std::atomic<bool>* flag = nullptr;

    bool is_cancelled() const {
        return flag != nullptr && flag->load(std::memory_order_acquire);
    }
};

// Runtime metrics exported by the Multi-Session Hybrid State Pool.
struct SessionPoolMetrics {
    int           active_sessions     = 0;
    int           cached_prefixes     = 0;
    int           free_gpu_kv_pages   = 0;
    int           free_host_kv_pages  = 0;
    std::size_t   total_gpu_bytes     = 0u;
    std::size_t   total_host_bytes    = 0u;
    std::uint64_t session_swaps       = 0ULL;
    std::uint64_t prefix_cache_hits   = 0ULL;
    std::uint64_t prefix_cache_misses = 0ULL;
};

// Optional hook for external stochastic Sampler + lossless Speculative Rejection Sampling.
struct SamplerHook {
    using SampleT1Fn = cudaError_t (*)(
        void* ctx,
        const __nv_bfloat16* d_logits,
        int vocab_size,
        const SamplingConfig& params,
        const int* h_recent_tokens,
        int num_recent,
        int* h_out_token,
        float* d_out_probs_opt,
        cudaStream_t stream);

    using VerifyT3Fn = cudaError_t (*)(
        void* ctx,
        const __nv_bfloat16* d_target_logits_3xV,
        const float* d_draft_probs_opt,
        const int* h_draft_tokens,
        int num_drafts,
        int vocab_size,
        const SamplingConfig& params,
        const int* h_recent_tokens,
        int num_recent,
        int* h_out_emitted,
        int* h_out_num_emitted,
        cudaStream_t stream);

    void*      ctx       = nullptr;
    SampleT1Fn sample_t1 = nullptr;
    VerifyT3Fn verify_t3 = nullptr;

    bool has_sampler() const { return sample_t1 != nullptr; }
    bool has_verifier() const { return verify_t3 != nullptr; }
};

// Optional hook for QSA Indexer sparse top-512 selection + Two-Tier Paged KV attention.
struct QsaSparseKvHook {
    using AppendFn = cudaError_t (*)(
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
        cudaStream_t stream);

    using AttendFn = cudaError_t (*)(
        void* ctx,
        int qsa_layer_idx,
        const __nv_bfloat16* q,
        __nv_bfloat16* out,
        int T,
        int pos_offset_fallback,
        const int* d_pos,
        bool is_prefill,
        cudaStream_t stream);

    using SnapshotT3Fn = cudaError_t (*)(void* ctx, cudaStream_t stream);
    using RewindT3Fn   = cudaError_t (*)(void* ctx, int base_pos, int n_keep, cudaStream_t stream);

    void*        ctx         = nullptr;
    AppendFn     append      = nullptr;
    AttendFn     attend      = nullptr;
    SnapshotT3Fn snapshot_t3 = nullptr;
    RewindT3Fn   rewind_t3   = nullptr;

    bool bound() const { return append != nullptr && attend != nullptr; }
};

// Optional hook for Multi-Session Hybrid State Pool (GDN checkpoints + Paged KV + prefix cache).
struct SessionPoolHook {
    using BindFn = cudaError_t (*)(
        void* ctx,
        const char* session_id,
        const int* prompt_ids,
        int prompt_len,
        int* out_matched_prefix_len,
        cudaStream_t stream);

    using EnsureFn = cudaError_t (*)(
        void* ctx,
        const char* session_id,
        int target_tokens,
        cudaStream_t stream);

    using CachePrefixFn = cudaError_t (*)(
        void* ctx,
        const char* session_id,
        const int* prompt_ids,
        int prompt_len,
        cudaStream_t stream);

    using SaveFn = cudaError_t (*)(
        void* ctx,
        const char* session_id,
        const int* full_history_ids,
        int total_len,
        cudaStream_t stream);

    using DropFn = cudaError_t (*)(
        void* ctx,
        const char* session_id);

    using StatsFn = void (*)(
        void* ctx,
        SessionPoolMetrics* out_metrics);

    void*         ctx            = nullptr;
    BindFn        bind_session   = nullptr;
    EnsureFn      ensure_tokens  = nullptr;
    CachePrefixFn cache_prefix   = nullptr;
    SaveFn        save_session   = nullptr;
    DropFn        drop_session   = nullptr;
    StatsFn       get_stats      = nullptr;

    bool bound() const { return bind_session != nullptr && save_session != nullptr; }
};

}  // namespace qwen4::q4sm_final
