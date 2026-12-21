#pragma once

#include "engine/engine_hooks.cuh"
#include "qwen4_sm120/sampler.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace qwen4::q4sm_final {

// Lazy-allocated adapter binding qwen4::sampler (GPU Sampler + Lossless Speculative Rejection)
// to Q4sm120FinalRuntime::sampler_hook with zero VRAM cost for purely greedy workloads.
struct DefaultGpuSamplerAdapter {
    qwen4::sampler::SamplerWorkspace ws{};

    static qwen4::sampler::SamplerParams to_sampler_params(const SamplingConfig& cfg) {
        qwen4::sampler::SamplerParams p{};
        p.temperature        = cfg.temperature;
        p.top_k              = cfg.top_k;
        p.top_p              = cfg.top_p;
        p.min_p              = cfg.min_p;
        p.repetition_penalty = cfg.repetition_penalty;
        p.repetition_window  = cfg.repetition_window;
        p.seed               = cfg.seed;
        p.step_index         = cfg.step_index;
        return p;
    }

    cudaError_t ensure_allocated(int vocab_size, int max_k) {
        if (ws.d_buf != nullptr && ws.vocab_size >= vocab_size && ws.max_draft_k >= max_k) {
            return cudaSuccess;
        }
        return ws.allocate(vocab_size, max_k);
    }

    static cudaError_t sample_t1_cb(
        void* ctx,
        const __nv_bfloat16* d_logits,
        int vocab_size,
        const SamplingConfig& params,
        const int* h_recent_tokens,
        int num_recent,
        int* h_out_token,
        float* d_out_probs_opt,
        cudaStream_t stream) {
        auto* self = static_cast<DefaultGpuSamplerAdapter*>(ctx);
        CUDA_RETURN_IF_ERROR(self->ensure_allocated(vocab_size, 2));
        const auto sp = to_sampler_params(params);
        return qwen4::sampler::sample_token_bf16(
            d_logits, vocab_size, sp, h_recent_tokens, num_recent,
            self->ws, h_out_token, d_out_probs_opt, stream);
    }

    static cudaError_t verify_t3_cb(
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
        cudaStream_t stream) {
        auto* self = static_cast<DefaultGpuSamplerAdapter*>(ctx);
        CUDA_RETURN_IF_ERROR(self->ensure_allocated(vocab_size, num_drafts));
        const auto sp = to_sampler_params(params);
        return qwen4::sampler::verify_speculative_rejection_bf16(
            d_target_logits_3xV, d_draft_probs_opt, h_draft_tokens, num_drafts, vocab_size,
            sp, h_recent_tokens, num_recent, self->ws, h_out_emitted, h_out_num_emitted, stream);
    }

    SamplerHook make_hook() {
        SamplerHook hook{};
        hook.ctx       = this;
        hook.sample_t1 = &DefaultGpuSamplerAdapter::sample_t1_cb;
        hook.verify_t3 = &DefaultGpuSamplerAdapter::verify_t3_cb;
        return hook;
    }
};

}  // namespace qwen4::q4sm_final
