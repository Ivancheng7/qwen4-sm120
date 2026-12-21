#pragma once

#include "qwen4_sm120/common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// =============================================================================
// Deterministic GPU Sampler & Lossless Speculative Rejection Sampling
//
// Zero third-party operator libraries (libcudart only). Zero std::exit().
// Every device kernel compiles with 0 B stack frame and 0 register spills.
//
// Features:
//   - Counter-based SplitMix64 PRNG keyed by (seed, step_index, stream_tag)
//     for bitwise-reproducible multi-session sampling without global state.
//   - Fast-path vectorized greedy argmax when temperature <= 0 and
//     repetition_penalty == 1.
//   - Exact GPU repetition_penalty, temperature, min_p, top_k (4-pass radix
//     select), and top_p (4-pass fixed-point mass-weighted radix select).
//   - Mathematically lossless Speculative Rejection Sampling supporting both
//     full neural draft distributions (blk.40 MTP) and deterministic delta
//     proposals (CPU Suffix Automaton), collapsing cleanly to exact greedy
//     verification when temperature <= 0.
// =============================================================================

namespace qwen4::sampler {

constexpr int kMaxSpecDraftK = 8;

struct SamplerParams {
    float         temperature        = 0.0f;   // <= 0.0f => exact greedy argmax
    int           top_k              = 0;      // <= 0 or >= V => disabled
    float         top_p              = 1.0f;   // >= 1.0f => disabled; (0, 1) => nucleus
    float         min_p              = 0.0f;   // <= 0.0f => disabled; keeps p >= min_p * p_max
    float         repetition_penalty = 1.0f;   // == 1.0f => disabled; > 1.0f => HF penalty
    int           repetition_window  = 64;     // trailing tokens penalized (0 => all provided)
    std::uint64_t seed               = 42ULL;  // deterministic base seed
    std::uint64_t step_index         = 0ULL;   // per-token monotonic RNG counter
};

// Host/device deterministic counter-based PRNG returning u in (0, 1).
#ifdef __CUDACC__
#define Q4SM_SAMPLER_HD __host__ __device__ __forceinline__
#else
#define Q4SM_SAMPLER_HD inline
#endif

Q4SM_SAMPLER_HD std::uint64_t splitmix64_mix(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

Q4SM_SAMPLER_HD float deterministic_uniform_f32(
    std::uint64_t seed,
    std::uint64_t step_index,
    std::uint64_t stream_tag) {
    const std::uint64_t h = splitmix64_mix(
        seed ^ splitmix64_mix(step_index * 0x9E3779B97F4A7C15ULL + stream_tag));
    // Map upper 24 bits to strictly open interval (0, 1): [(k + 0.5) / 2^24]
    const std::uint32_t mant = static_cast<std::uint32_t>(h >> 40);
    return (static_cast<float>(mant) + 0.5f) * (1.0f / 16777216.0f);
}

#undef Q4SM_SAMPLER_HD

// Pre-allocated reusable GPU + pinned-host workspace for zero-allocation decode.
struct SamplerWorkspace {
    int         vocab_size        = 0;
    int         max_draft_k       = 0;
    int         max_recent_tokens = 4096;
    std::size_t device_bytes      = 0;

    void*  d_buf            = nullptr;
    float* d_logits_f32     = nullptr;  // [vocab_size] working FP32 logits
    float* d_work_probs     = nullptr;  // [vocab_size] working FP32 probs
    float* d_target_probs   = nullptr;  // [(max_draft_k + 1) * vocab_size] post-filter target probs
    float* d_draft_probs    = nullptr;  // [max_draft_k * vocab_size] optional draft probs buffer
    int*   d_recent_ids     = nullptr;  // [max_recent_tokens] deduplicated recent token IDs
    int*   d_draft_ids      = nullptr;  // [max_draft_k]
    int*   d_out_tokens     = nullptr;  // [max_draft_k + 2]: [0]=n_emit, [1..K+1]=tokens

    int*   h_recent_pin     = nullptr;  // [max_recent_tokens] pinned host staging
    int*   h_draft_pin      = nullptr;  // [max_draft_k] pinned host staging
    int*   h_out_pin        = nullptr;  // [max_draft_k + 2] pinned host output

    SamplerWorkspace() = default;
    ~SamplerWorkspace() { release(); }

    SamplerWorkspace(const SamplerWorkspace&) = delete;
    SamplerWorkspace& operator=(const SamplerWorkspace&) = delete;

    cudaError_t allocate(int vocab_sz, int max_k = 2, int max_recent = 4096);
    void release();
};

// Validate sampling parameters (returns false and optional reason on invalid inputs).
bool validate_sampler_params(const SamplerParams& params, const char** reason_out = nullptr);

// Sample a single token from device BF16 logits [vocab_size].
//   - If d_out_probs_opt != nullptr, writes the exact post-filter probability
//     distribution [vocab_size] (FP32, sums to 1.0) for speculative drafting.
//   - Synchronizes `stream` before writing *h_out_token.
cudaError_t sample_token_bf16(
    const __nv_bfloat16* d_logits,
    int vocab_size,
    const SamplerParams& params,
    const int* h_recent_tokens,
    int num_recent,
    SamplerWorkspace& ws,
    int* h_out_token,
    float* d_out_probs_opt = nullptr,
    cudaStream_t stream = 0);

// Sample a single token from device FP32 logits [vocab_size].
cudaError_t sample_token_f32(
    const float* d_logits,
    int vocab_size,
    const SamplerParams& params,
    const int* h_recent_tokens,
    int num_recent,
    SamplerWorkspace& ws,
    int* h_out_token,
    float* d_out_probs_opt = nullptr,
    cudaStream_t stream = 0);

// Lossless speculative verification for K draft tokens (T = K + 1 target rows).
//   - d_target_logits_TxV : [(K + 1), vocab_size] BF16 target logits
//   - d_draft_probs_opt   : [K, vocab_size] FP32 post-filter draft distributions
//                           (from sample_token_bf16 during blk.40 MTP drafting),
//                           OR nullptr for deterministic delta proposals (SAM).
//   - h_draft_tokens      : [K] draft token IDs proposed at steps 0..K-1.
//   - h_out_emitted       : [K + 1] output buffer receiving 1..(K + 1) emitted tokens.
//   - h_out_num_emitted   : receives exact number of emitted tokens in [1, K + 1].
//   - Synchronizes `stream` before writing host outputs.
cudaError_t verify_speculative_rejection_bf16(
    const __nv_bfloat16* d_target_logits_TxV,
    const float* d_draft_probs_opt,
    const int* h_draft_tokens,
    int K,
    int vocab_size,
    const SamplerParams& params,
    const int* h_recent_tokens,
    int num_recent,
    SamplerWorkspace& ws,
    int* h_out_emitted,
    int* h_out_num_emitted,
    cudaStream_t stream = 0);

}  // namespace qwen4::sampler
