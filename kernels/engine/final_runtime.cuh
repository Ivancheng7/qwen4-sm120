#pragma once

#include "engine/engram_pool.cuh"
#include "engine/engine_hooks.cuh"
#include "engine/final_kernels.cuh"
#include "q4sm120_decode_turbo.cuh"
#include "q4sm120_engine.cuh"
#include "q4sm120_mtp.cuh"
#include "q4sm120_prefill_fp8.cuh"
#include "qwen4_sm120/common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace qwen4::q4sm_final {

// Unified GPU State Bank & Workspace Scratchpad for Qwen4-35B-A3B Inference
struct Q4sm120FinalRuntime {
    int num_layers     = 0;
    int num_gdn_layers = 0;
    int num_qsa_layers = 0;
    int max_tokens     = 0;
    int max_seq        = 0;
    bool alloc_bf16_moe = false;
    bool alloc_spec_t3  = false;

    void* d_state_buf   = nullptr;
    void* d_scratch_buf = nullptr;
    std::size_t state_bytes   = 0;
    std::size_t scratch_bytes = 0;

    // Persistent State Bank
    float*         gdn_states      = nullptr;  // [num_gdn, 32, 128, 128]
    float*         gdn_conv_states = nullptr;  // [num_gdn, 3, 8192]
    __nv_bfloat16* qsa_k_cache     = nullptr;  // [num_qsa, max_seq, 2, 256] (dense mode only)
    __nv_bfloat16* qsa_v_cache     = nullptr;  // [num_qsa, max_seq, 2, 256] (dense mode only)
    float*         ple_conv_state  = nullptr;  // [9, 8192]
    __nv_bfloat16* idx_tail_k      = nullptr;  // [num_qsa, 3, 128] (paged/indexer mode)

    // Speculative Rollback Snapshots (bit-exact rewind)
    qwen4::q4sm_mtp::Q4smGdnStateBank30 gdn_bank{};
    float*         snap_ple_conv   = nullptr;  // [9, 8192]
    float*         ple_convin_t3   = nullptr;  // [3, 8192]

    // Dynamic Device Position + Fixed Graph I/O Buffers
    int*           d_pos           = nullptr;  // [1]
    __nv_bfloat16* d_R_t1          = nullptr;  // [1, 8192]
    __nv_bfloat16* d_R_t3          = nullptr;  // [3, 8192]
    __nv_bfloat16* d_ple_emb_t1    = nullptr;  // [1, 2048]
    __nv_bfloat16* d_ple_emb_t3    = nullptr;  // [3, 2048]
    __nv_bfloat16* d_logits_t3     = nullptr;  // [3, V] (first V reused for T=1)
    int*           d_best_ids      = nullptr;  // [4]

    // Shared Prefill / Decode Scratchpad
    __nv_bfloat16* hc_xn          = nullptr;  // [T, 8192]
    __nv_bfloat16* hc_lo_inj      = nullptr;  // [T, 260]
    __nv_bfloat16* hc_lo          = nullptr;  // [T, 256]
    float*         hc_inject      = nullptr;  // [T, 4]
    __nv_bfloat16* hc_gate        = nullptr;  // [T, 8192]
    __nv_bfloat16* x_branch       = nullptr;  // [T, 2048]
    __nv_bfloat16* y_branch       = nullptr;  // [T, 2048]
    std::uint8_t*  act_fp4        = nullptr;  // [T, 4096]
    std::uint8_t*  act_sc         = nullptr;  // [T, 512]
    __nv_bfloat16* gdn_qkvz       = nullptr;  // [T, 12288]
    __nv_bfloat16* gdn_q          = nullptr;  // [T, 2048]
    __nv_bfloat16* gdn_k          = nullptr;  // [T, 2048]
    __nv_bfloat16* gdn_v          = nullptr;  // [T, 4096]
    __nv_bfloat16* gdn_z          = nullptr;  // [T, 4096]
    __nv_bfloat16* gdn_o          = nullptr;  // [T, 4096]
    float*         gdn_g          = nullptr;  // [T, 32]
    float*         gdn_beta       = nullptr;  // [T, 32]
    __nv_bfloat16* qsa_q_full     = nullptr;  // [T, 8192]
    __nv_bfloat16* qsa_k_raw      = nullptr;  // [T, 512]
    __nv_bfloat16* qsa_v_raw      = nullptr;  // [T, 512]
    __nv_bfloat16* qsa_q          = nullptr;  // [T, 4096]
    __nv_bfloat16* qsa_gate       = nullptr;  // [T, 4096]
    __nv_bfloat16* qsa_o          = nullptr;  // [T, 4096]
    float*         qsa_sk_m       = nullptr;  // [3, 16, kQsaSplitK]
    float*         qsa_sk_l       = nullptr;  // [3, 16, kQsaSplitK]
    float*         qsa_sk_o       = nullptr;  // [3, 16, kQsaSplitK, 256]
    float*         router_f32     = nullptr;  // [T, 256]
    unsigned int*  router_cnt     = nullptr;  // [1]
    int*           topk_ids       = nullptr;  // [T, 8]
    float*         topk_weights   = nullptr;  // [T, 8]
    float*         shared_w       = nullptr;  // [T]
    __nv_bfloat16* shared_gate    = nullptr;  // [T, 512]
    __nv_bfloat16* shared_up      = nullptr;  // [T, 512]
    __nv_bfloat16* shared_down    = nullptr;  // [T, 2048]
    void*          turbo_inter_q8 = nullptr;  // 8-strided Q8_1 intermediate
    float*         ple_gated_buf  = nullptr;  // [ple_ws_T, 8192] FP32
    float*         ple_convin_buf = nullptr;  // [ple_ws_T, 8192] FP32

    // Grouped MoE Prefill Workspaces & T=3 Verify Scratchpad
    qwen4::q4sm::HqMoePrefillFp8Workspace moe_fp8_ws{};
    qwen4::q4sm::HqMoePrefillWorkspace    moe_bf16_ws{};
    qwen4::q4sm_mtp::Q4smVerifyT3Scratch  t3_sc{};

    // Non-owning External Component Hooks (Engram, Sampler, Paged/Sparse QSA, Multi-Session Pool)
    FinalEngramPoolL1* engram_pool  = nullptr;
    SamplerHook        sampler_hook{};
    QsaSparseKvHook    qsa_kv_hook{};
    SessionPoolHook    session_hook{};

    // Pinned host staging for zero-sync T=1 / T=3 embed + pos H2D
    __nv_bfloat16* h_emb_hc_pin = nullptr;  // [3, 8192] BF16
    int*           h_pos_pin    = nullptr;  // [4] int32

    ~Q4sm120FinalRuntime() { release(); }

    void release() {
        gdn_bank.free_snap();
        if (d_state_buf)   { cudaFree(d_state_buf);      d_state_buf   = nullptr; }
        if (d_scratch_buf) { cudaFree(d_scratch_buf);    d_scratch_buf = nullptr; }
        if (h_emb_hc_pin)  { cudaFreeHost(h_emb_hc_pin); h_emb_hc_pin  = nullptr; }
        if (h_pos_pin)     { cudaFreeHost(h_pos_pin);    h_pos_pin     = nullptr; }
        gdn_states = gdn_conv_states = ple_conv_state = nullptr;
        qsa_k_cache = qsa_v_cache = idx_tail_k = nullptr;
        snap_ple_conv = ple_convin_t3 = nullptr;
        d_pos = d_best_ids = nullptr;
        d_R_t1 = d_R_t3 = d_ple_emb_t1 = d_ple_emb_t3 = d_logits_t3 = nullptr;
        state_bytes = scratch_bytes = 0;
        max_tokens = max_seq = 0;
    }

    cudaError_t allocate(
        const qwen4::q4sm::Q4sm120Model& m,
        int max_tok,
        int max_seq_len,
        bool need_bf16_moe,
        bool need_spec_t3,
        bool alloc_dense_qsa_kv = true) {
        release();
        if (max_tok <= 0 || max_seq_len <= 0) {
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return cudaErrorInvalidValue;
        }
        num_layers = static_cast<int>(m.layers.size());
        num_gdn_layers = 0;
        num_qsa_layers = 0;
        for (const auto& lv : m.layers) {
            if (lv.is_qsa) ++num_qsa_layers;
            else ++num_gdn_layers;
        }
        max_tokens     = max_tok;
        max_seq        = max_seq_len;
        alloc_bf16_moe = need_bf16_moe;
        alloc_spec_t3  = need_spec_t3;

        auto align256 = [](std::size_t n) { return (n + 255ULL) & ~255ULL; };

        // 1. Persistent State Bank
        // When alloc_dense_qsa_kv == false, layout matches qwen4::session::RecurrentStateLayout
        // byte-for-byte so HybridSessionPool binds d_state_buf directly with zero extra VRAM!
        std::size_t soff = 0;
        auto sadd = [&](std::size_t b) { soff = align256(soff) + b; };
        const std::size_t gdn_st_bytes   = static_cast<std::size_t>(num_gdn_layers) * 32u * 128u * 128u * sizeof(float);
        const std::size_t gdn_cv_bytes   = static_cast<std::size_t>(num_gdn_layers) * 3u * 8192u * sizeof(float);
        const std::size_t qsa_kv_bytes   = alloc_dense_qsa_kv
            ? (static_cast<std::size_t>(num_qsa_layers) * static_cast<std::size_t>(max_seq) * 512u * sizeof(__nv_bfloat16))
            : 0u;
        const std::size_t ple_cv_bytes   = 9u * 8192u * sizeof(float);
        const std::size_t idx_tail_bytes = alloc_dense_qsa_kv
            ? 0u
            : (static_cast<std::size_t>(num_qsa_layers) * 3u * 128u * sizeof(__nv_bfloat16));
        sadd(gdn_st_bytes);
        sadd(gdn_cv_bytes);
        if (qsa_kv_bytes > 0) {
            sadd(qsa_kv_bytes);
            sadd(qsa_kv_bytes);
        }
        sadd(ple_cv_bytes);
        if (idx_tail_bytes > 0) {
            sadd(idx_tail_bytes);
        }
        state_bytes = align256(soff);

        const std::size_t state_alloc_bytes = std::max<std::size_t>(state_bytes, 4096u);
        CUDA_TRY_CLEANUP(cudaMalloc(&d_state_buf, state_alloc_bytes), release());
        CUDA_TRY_CLEANUP(cudaMemset(d_state_buf, 0, state_alloc_bytes), release());

        auto* sp = static_cast<std::uint8_t*>(d_state_buf);
        soff = 0;
        auto salloc = [&](std::size_t b) -> void* {
            soff = align256(soff);
            void* ptr = sp + soff;
            soff += b;
            return ptr;
        };
        gdn_states      = static_cast<float*>(salloc(gdn_st_bytes));
        gdn_conv_states = static_cast<float*>(salloc(gdn_cv_bytes));
        qsa_k_cache     = (qsa_kv_bytes > 0) ? static_cast<__nv_bfloat16*>(salloc(qsa_kv_bytes)) : nullptr;
        qsa_v_cache     = (qsa_kv_bytes > 0) ? static_cast<__nv_bfloat16*>(salloc(qsa_kv_bytes)) : nullptr;
        ple_conv_state  = static_cast<float*>(salloc(ple_cv_bytes));
        idx_tail_k      = (idx_tail_bytes > 0) ? static_cast<__nv_bfloat16*>(salloc(idx_tail_bytes)) : nullptr;

        if (need_spec_t3 && num_gdn_layers > 0) {
            qwen4::clear_last_cuda_error();
            gdn_bank.bind_live_and_alloc_snap(gdn_states, gdn_conv_states, num_gdn_layers);
            if (gdn_bank.snap_gdn == nullptr || gdn_bank.snap_conv == nullptr) {
                const cudaError_t snap_err = qwen4::take_last_cuda_error();
                release();
                return (snap_err != cudaSuccess) ? snap_err : cudaErrorMemoryAllocation;
            }
        }

        // 2. Unified Scratchpad
        const std::size_t T = static_cast<std::size_t>(max_tokens);
        const int V = m.lm_head.valid() ? static_cast<int>(m.lm_head.shape[0]) : 248320;
        const std::size_t fp8_ws_bytes  = qwen4::q4sm::hq_moe_prefill_fp8_workspace_bytes(max_tokens, 256, 8, 2048, 512);
        const std::size_t bf16_ws_bytes = need_bf16_moe ? qwen4::q4sm::hq_moe_prefill_workspace_bytes(max_tokens, 256, 8, 2048, 512) : 0u;
        const std::size_t t3_ws_bytes   = need_spec_t3 ? qwen4::q4sm_mtp::q4sm_verify_t3_scratch_bytes(std::max(num_gdn_layers, 1)) : 0u;
        const std::size_t q8_bytes      = qwen4::q4sm_turbo::moe_turbo_inter_q8_bytes(8, 512);
        const std::size_t sk_m_bytes    = 3u * 16u * detail::kQsaSplitK * sizeof(float);
        const std::size_t sk_o_bytes    = 3u * 16u * detail::kQsaSplitK * 256u * sizeof(float);
        const std::size_t ple_ws_T      = std::min<std::size_t>(T, 512u);

        std::size_t off = 0;
        auto add = [&](std::size_t b) { off = align256(off) + b; };
        add(sizeof(int));                           // d_pos
        add(8192u * sizeof(__nv_bfloat16));         // d_R_t1
        add(3u * 8192u * sizeof(__nv_bfloat16));    // d_R_t3
        add(2048u * sizeof(__nv_bfloat16));         // d_ple_emb_t1
        add(3u * 2048u * sizeof(__nv_bfloat16));    // d_ple_emb_t3
        add(static_cast<std::size_t>(need_spec_t3 ? 3 : 1) * static_cast<std::size_t>(V) * sizeof(__nv_bfloat16)); // d_logits_t3
        add(4u * sizeof(int));                      // d_best_ids
        add(9u * 8192u * sizeof(float));            // snap_ple_conv
        add(3u * 8192u * sizeof(float));            // ple_convin_t3
        add(T * 8192u * sizeof(__nv_bfloat16));     // hc_xn
        add(T * 260u  * sizeof(__nv_bfloat16));     // hc_lo_inj
        add(T * 256u  * sizeof(__nv_bfloat16));     // hc_lo
        add(T * 4u    * sizeof(float));             // hc_inject
        add(T * 8192u * sizeof(__nv_bfloat16));     // hc_gate
        add(T * 2048u * sizeof(__nv_bfloat16));     // x_branch
        add(T * 2048u * sizeof(__nv_bfloat16));     // y_branch
        add(T * 4096u);                             // act_fp4
        add(T * 512u);                              // act_sc
        add(T * 12288u * sizeof(__nv_bfloat16));    // gdn_qkvz
        add(T * 2048u  * sizeof(__nv_bfloat16));    // gdn_q
        add(T * 2048u  * sizeof(__nv_bfloat16));    // gdn_k
        add(T * 4096u  * sizeof(__nv_bfloat16));    // gdn_v
        add(T * 4096u  * sizeof(__nv_bfloat16));    // gdn_z
        add(T * 4096u  * sizeof(__nv_bfloat16));    // gdn_o
        add(T * 32u    * sizeof(float));            // gdn_g
        add(T * 32u    * sizeof(float));            // gdn_beta
        add(T * 8192u  * sizeof(__nv_bfloat16));    // qsa_q_full
        add(T * 512u   * sizeof(__nv_bfloat16));    // qsa_k_raw
        add(T * 512u   * sizeof(__nv_bfloat16));    // qsa_v_raw
        add(T * 4096u  * sizeof(__nv_bfloat16));    // qsa_q
        add(T * 4096u  * sizeof(__nv_bfloat16));    // qsa_gate
        add(T * 4096u  * sizeof(__nv_bfloat16));    // qsa_o
        add(sk_m_bytes);                            // qsa_sk_m
        add(sk_m_bytes);                            // qsa_sk_l
        add(sk_o_bytes);                            // qsa_sk_o
        add(T * 256u   * sizeof(float));            // router_f32
        add(sizeof(unsigned int));                  // router_cnt
        add(T * 8u     * sizeof(int));              // topk_ids
        add(T * 8u     * sizeof(float));            // topk_weights
        add(T * sizeof(float));                     // shared_w
        add(T * 512u   * sizeof(__nv_bfloat16));    // shared_gate
        add(T * 512u   * sizeof(__nv_bfloat16));    // shared_up
        add(T * 2048u  * sizeof(__nv_bfloat16));    // shared_down
        add(q8_bytes);                              // turbo_inter_q8
        add(ple_ws_T * 8192u * sizeof(float));      // ple_gated_buf
        add(ple_ws_T * 8192u * sizeof(float));      // ple_convin_buf
        add(fp8_ws_bytes);
        if (bf16_ws_bytes > 0) add(bf16_ws_bytes);
        if (t3_ws_bytes > 0)   add(t3_ws_bytes);

        scratch_bytes = align256(off);
        CUDA_TRY_CLEANUP(cudaMalloc(&d_scratch_buf, scratch_bytes), release());
        CUDA_TRY_CLEANUP(cudaMemset(d_scratch_buf, 0, scratch_bytes), release());
        CUDA_TRY_CLEANUP(cudaHostAlloc(&h_emb_hc_pin, 3u * 8192u * sizeof(__nv_bfloat16), cudaHostAllocDefault), release());
        CUDA_TRY_CLEANUP(cudaHostAlloc(&h_pos_pin, 4u * sizeof(int), cudaHostAllocDefault), release());

        auto* p = static_cast<std::uint8_t*>(d_scratch_buf);
        off = 0;
        auto alloc = [&](std::size_t b) -> void* {
            off = align256(off);
            void* ptr = p + off;
            off += b;
            return ptr;
        };
        d_pos          = static_cast<int*>(alloc(sizeof(int)));
        d_R_t1         = static_cast<__nv_bfloat16*>(alloc(8192u * sizeof(__nv_bfloat16)));
        d_R_t3         = static_cast<__nv_bfloat16*>(alloc(3u * 8192u * sizeof(__nv_bfloat16)));
        d_ple_emb_t1   = static_cast<__nv_bfloat16*>(alloc(2048u * sizeof(__nv_bfloat16)));
        d_ple_emb_t3   = static_cast<__nv_bfloat16*>(alloc(3u * 2048u * sizeof(__nv_bfloat16)));
        d_logits_t3    = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(need_spec_t3 ? 3 : 1) * static_cast<std::size_t>(V) * sizeof(__nv_bfloat16)));
        d_best_ids     = static_cast<int*>(alloc(4u * sizeof(int)));
        snap_ple_conv  = static_cast<float*>(alloc(9u * 8192u * sizeof(float)));
        ple_convin_t3  = static_cast<float*>(alloc(3u * 8192u * sizeof(float)));
        hc_xn          = static_cast<__nv_bfloat16*>(alloc(T * 8192u * sizeof(__nv_bfloat16)));
        hc_lo_inj      = static_cast<__nv_bfloat16*>(alloc(T * 260u  * sizeof(__nv_bfloat16)));
        hc_lo          = static_cast<__nv_bfloat16*>(alloc(T * 256u  * sizeof(__nv_bfloat16)));
        hc_inject      = static_cast<float*>(alloc(T * 4u * sizeof(float)));
        hc_gate        = static_cast<__nv_bfloat16*>(alloc(T * 8192u * sizeof(__nv_bfloat16)));
        x_branch       = static_cast<__nv_bfloat16*>(alloc(T * 2048u * sizeof(__nv_bfloat16)));
        y_branch       = static_cast<__nv_bfloat16*>(alloc(T * 2048u * sizeof(__nv_bfloat16)));
        act_fp4        = static_cast<std::uint8_t*>(alloc(T * 4096u));
        act_sc         = static_cast<std::uint8_t*>(alloc(T * 512u));
        gdn_qkvz       = static_cast<__nv_bfloat16*>(alloc(T * 12288u * sizeof(__nv_bfloat16)));
        gdn_q          = static_cast<__nv_bfloat16*>(alloc(T * 2048u  * sizeof(__nv_bfloat16)));
        gdn_k          = static_cast<__nv_bfloat16*>(alloc(T * 2048u  * sizeof(__nv_bfloat16)));
        gdn_v          = static_cast<__nv_bfloat16*>(alloc(T * 4096u  * sizeof(__nv_bfloat16)));
        gdn_z          = static_cast<__nv_bfloat16*>(alloc(T * 4096u  * sizeof(__nv_bfloat16)));
        gdn_o          = static_cast<__nv_bfloat16*>(alloc(T * 4096u  * sizeof(__nv_bfloat16)));
        gdn_g          = static_cast<float*>(alloc(T * 32u * sizeof(float)));
        gdn_beta       = static_cast<float*>(alloc(T * 32u * sizeof(float)));
        qsa_q_full     = static_cast<__nv_bfloat16*>(alloc(T * 8192u * sizeof(__nv_bfloat16)));
        qsa_k_raw      = static_cast<__nv_bfloat16*>(alloc(T * 512u  * sizeof(__nv_bfloat16)));
        qsa_v_raw      = static_cast<__nv_bfloat16*>(alloc(T * 512u  * sizeof(__nv_bfloat16)));
        qsa_q          = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
        qsa_gate       = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
        qsa_o          = static_cast<__nv_bfloat16*>(alloc(T * 4096u * sizeof(__nv_bfloat16)));
        qsa_sk_m       = static_cast<float*>(alloc(sk_m_bytes));
        qsa_sk_l       = static_cast<float*>(alloc(sk_m_bytes));
        qsa_sk_o       = static_cast<float*>(alloc(sk_o_bytes));
        router_f32     = static_cast<float*>(alloc(T * 256u * sizeof(float)));
        router_cnt     = static_cast<unsigned int*>(alloc(sizeof(unsigned int)));
        topk_ids       = static_cast<int*>(alloc(T * 8u * sizeof(int)));
        topk_weights   = static_cast<float*>(alloc(T * 8u * sizeof(float)));
        shared_w       = static_cast<float*>(alloc(T * sizeof(float)));
        shared_gate    = static_cast<__nv_bfloat16*>(alloc(T * 512u  * sizeof(__nv_bfloat16)));
        shared_up      = static_cast<__nv_bfloat16*>(alloc(T * 512u  * sizeof(__nv_bfloat16)));
        shared_down    = static_cast<__nv_bfloat16*>(alloc(T * 2048u * sizeof(__nv_bfloat16)));
        turbo_inter_q8 = alloc(q8_bytes);
        ple_gated_buf  = static_cast<float*>(alloc(ple_ws_T * 8192u * sizeof(float)));
        ple_convin_buf = static_cast<float*>(alloc(ple_ws_T * 8192u * sizeof(float)));
        moe_fp8_ws     = qwen4::q4sm::hq_moe_prefill_fp8_bind_workspace(alloc(fp8_ws_bytes), max_tokens, 256, 8, 2048, 512);
        if (bf16_ws_bytes > 0) {
            moe_bf16_ws = qwen4::q4sm::hq_moe_prefill_bind_workspace(alloc(bf16_ws_bytes), max_tokens, 256, 8, 2048, 512);
        }
        if (t3_ws_bytes > 0) {
            t3_sc = qwen4::q4sm_mtp::q4sm_bind_verify_t3_scratch(alloc(t3_ws_bytes), std::max(num_gdn_layers, 1));
        }
        return cudaSuccess;
    }

    cudaError_t reset_states(cudaStream_t stream = 0) {
        if (d_state_buf && state_bytes > 0) {
            CUDA_RETURN_IF_ERROR(cudaMemsetAsync(d_state_buf, 0, state_bytes, stream));
        }
        return cudaSuccess;
    }
};

}  // namespace qwen4::q4sm_final
