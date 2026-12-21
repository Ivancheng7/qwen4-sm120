#pragma once

#include "q4sm120_engine.cuh"
#include "qwen4_sm120/common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace qwen4::q4sm_final {

// Trained blk.40 Multi-Token Prediction (MTP) Sidecar Model & Runtime
struct Q4sm120Mtp40Model {
    qwen4::q4sm::Q4sm120Model raw;
    bool loaded = false;

    qwen4::q4sm::Q4sm120TensorView enorm;
    qwen4::q4sm::Q4sm120TensorView hnorm;
    qwen4::q4sm::Q4sm120TensorView eh_proj;
    qwen4::q4sm::Q4sm120TensorView output_hc_norm;
    qwen4::q4sm::Q4sm120TensorView output_hc_down;
    qwen4::q4sm::Q4sm120TensorView output_hc_up;
    qwen4::q4sm::Q4sm120LayerView  layer{};

    bool load_from_file(const std::string& path) {
        loaded = false;
        if (!raw.load_from_file(path)) return false;
        auto get = [&](const std::string& name) -> qwen4::q4sm::Q4sm120TensorView {
            auto it = raw.tensor_map.find(name);
            return (it != raw.tensor_map.end()) ? it->second : qwen4::q4sm::Q4sm120TensorView{};
        };
        enorm          = get("L40.mtp.enorm");
        hnorm          = get("L40.mtp.hnorm");
        eh_proj        = get("L40.mtp.eh_proj");
        output_hc_norm = get("L40.mtp.output_hc.norm");
        output_hc_down = get("L40.mtp.output_hc.down");
        output_hc_up   = get("L40.mtp.output_hc.up");

        layer = qwen4::q4sm::Q4sm120LayerView{};
        layer.layer_id            = 40;
        layer.is_qsa              = true;
        layer.has_ple             = false;
        layer.hc_attn_norm        = get("L40.hc_attn.norm");
        layer.hc_attn_down_inject = get("L40.hc_attn.down_inject");
        layer.hc_attn_up          = get("L40.hc_attn.up");
        layer.hc_ffn_norm         = get("L40.hc_ffn.norm");
        layer.hc_ffn_down_inject  = get("L40.hc_ffn.down_inject");
        layer.hc_ffn_up           = get("L40.hc_ffn.up");
        layer.qsa_q_proj          = get("L40.qsa.q_proj");
        layer.qsa_k_proj          = get("L40.qsa.k_proj");
        layer.qsa_v_proj          = get("L40.qsa.v_proj");
        layer.qsa_o_proj          = get("L40.qsa.o_proj");
        layer.qsa_q_norm          = get("L40.qsa.q_norm");
        layer.qsa_k_norm          = get("L40.qsa.k_norm");
        layer.moe_router          = get("L40.moe.router");
        layer.moe_shared_gate_inp = get("L40.moe.shared_gate_inp");
        layer.moe_shared_gate     = get("L40.moe.shared.gate");
        layer.moe_shared_up       = get("L40.moe.shared.up");
        layer.moe_shared_down     = get("L40.moe.shared.down");
        layer.moe_routed_gate     = get("L40.moe.routed.gate");
        layer.moe_routed_up       = get("L40.moe.routed.up");
        layer.moe_routed_down     = get("L40.moe.routed.down");

        loaded = enorm.valid() && hnorm.valid() && eh_proj.valid() &&
                 output_hc_norm.valid() && output_hc_down.valid() && output_hc_up.valid() &&
                 layer.qsa_q_proj.valid() && layer.moe_routed_gate.valid() &&
                 layer.moe_routed_up.valid() && layer.moe_routed_down.valid();
        if (!loaded) {
            std::fprintf(stderr, "[ERROR] Q4sm120Mtp40Model: missing canonical L40.* tensors in %s\n", path.c_str());
            raw.release();
        }
        return loaded;
    }
};

struct Q4sm120Mtp40Runtime {
    static constexpr int kPrefillSubChunk = 64;
    static constexpr int kMaxDeferred     = 64;
    int max_seq = 0;
    int max_pre_chunk = 0;
    void* d_buf = nullptr;
    std::size_t total_bytes = 0;

    __nv_bfloat16* k_cache        = nullptr;  // [max_seq, 2, 256] BF16
    __nv_bfloat16* v_cache        = nullptr;  // [max_seq, 2, 256] BF16
    int*           d_mtp_pos      = nullptr;  // [1]
    int*           d_mtp_best_id  = nullptr;  // [1]
    __nv_bfloat16* d_R_trunk_last = nullptr;  // [8192] BF16 (carry H^(40)_{pos-1})
    __nv_bfloat16* d_mtp_h_in     = nullptr;  // [8192] BF16 (fixed graph input H)
    __nv_bfloat16* d_R_mtp        = nullptr;  // [8192] BF16 (fixed graph output R_mtp)
    __nv_bfloat16* d_mtp_emb      = nullptr;  // [2048] BF16 (fixed graph input embed)
    __nv_bfloat16* d_mtp_eh_in    = nullptr;  // [kPrefillSubChunk * 4, 4096] BF16
    __nv_bfloat16* d_mtp_R_chunk  = nullptr;  // [kPrefillSubChunk, 8192] BF16
    __nv_bfloat16* d_mtp_pre_emb  = nullptr;  // [max_pre_chunk, 2048] BF16
    __nv_bfloat16* d_def_h        = nullptr;  // [kMaxDeferred, 8192] BF16
    __nv_bfloat16* d_def_emb      = nullptr;  // [kMaxDeferred, 2048] BF16

    // Pinned host staging for async embed/pos H2D
    __nv_bfloat16* h_mtp_emb_pin = nullptr;  // [3, 2048] BF16
    int*           h_mtp_pos_pin = nullptr;  // [4] int32

    ~Q4sm120Mtp40Runtime() { release(); }

    void release() {
        if (d_buf)         { cudaFree(d_buf);             d_buf = nullptr; }
        if (h_mtp_emb_pin) { cudaFreeHost(h_mtp_emb_pin); h_mtp_emb_pin = nullptr; }
        if (h_mtp_pos_pin) { cudaFreeHost(h_mtp_pos_pin); h_mtp_pos_pin = nullptr; }
        k_cache = v_cache = nullptr;
        d_mtp_pos = d_mtp_best_id = nullptr;
        d_R_trunk_last = d_mtp_h_in = d_R_mtp = d_mtp_emb = nullptr;
        d_mtp_eh_in = d_mtp_R_chunk = d_mtp_pre_emb = nullptr;
        d_def_h = d_def_emb = nullptr;
        total_bytes = 0;
        max_seq = 0;
        max_pre_chunk = 0;
    }

    cudaError_t allocate(int max_seq_len, int prefill_chunk_max) {
        release();
        if (max_seq_len <= 0) {
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return cudaErrorInvalidValue;
        }
        max_seq = max_seq_len;
        max_pre_chunk = std::max(prefill_chunk_max, kPrefillSubChunk);
        auto align256 = [](std::size_t n) { return (n + 255ULL) & ~255ULL; };
        const std::size_t kv_bytes = static_cast<std::size_t>(max_seq) * 512u * sizeof(__nv_bfloat16);
        std::size_t off = 0;
        auto add = [&](std::size_t b) { off = align256(off) + b; };
        add(kv_bytes);                                                                        // k_cache
        add(kv_bytes);                                                                        // v_cache
        add(sizeof(int));                                                                     // d_mtp_pos
        add(sizeof(int));                                                                     // d_mtp_best_id
        add(8192u * sizeof(__nv_bfloat16));                                                   // d_R_trunk_last
        add(8192u * sizeof(__nv_bfloat16));                                                   // d_mtp_h_in
        add(8192u * sizeof(__nv_bfloat16));                                                   // d_R_mtp
        add(2048u * sizeof(__nv_bfloat16));                                                   // d_mtp_emb
        add(static_cast<std::size_t>(kPrefillSubChunk) * 4u * 4096u * sizeof(__nv_bfloat16)); // d_mtp_eh_in
        add(static_cast<std::size_t>(kPrefillSubChunk) * 8192u * sizeof(__nv_bfloat16));      // d_mtp_R_chunk
        add(static_cast<std::size_t>(max_pre_chunk) * 2048u * sizeof(__nv_bfloat16));         // d_mtp_pre_emb
        add(static_cast<std::size_t>(kMaxDeferred) * 8192u * sizeof(__nv_bfloat16));          // d_def_h
        add(static_cast<std::size_t>(kMaxDeferred) * 2048u * sizeof(__nv_bfloat16));          // d_def_emb
        total_bytes = align256(off);

        CUDA_TRY_CLEANUP(cudaMalloc(&d_buf, total_bytes), release());
        CUDA_TRY_CLEANUP(cudaMemset(d_buf, 0, total_bytes), release());
        CUDA_TRY_CLEANUP(cudaHostAlloc(&h_mtp_emb_pin, 3u * 2048u * sizeof(__nv_bfloat16), cudaHostAllocDefault), release());
        CUDA_TRY_CLEANUP(cudaHostAlloc(&h_mtp_pos_pin, 4u * sizeof(int), cudaHostAllocDefault), release());

        auto* p = static_cast<std::uint8_t*>(d_buf);
        off = 0;
        auto alloc = [&](std::size_t b) -> void* {
            off = align256(off);
            void* ptr = p + off;
            off += b;
            return ptr;
        };
        k_cache        = static_cast<__nv_bfloat16*>(alloc(kv_bytes));
        v_cache        = static_cast<__nv_bfloat16*>(alloc(kv_bytes));
        d_mtp_pos      = static_cast<int*>(alloc(sizeof(int)));
        d_mtp_best_id  = static_cast<int*>(alloc(sizeof(int)));
        d_R_trunk_last = static_cast<__nv_bfloat16*>(alloc(8192u * sizeof(__nv_bfloat16)));
        d_mtp_h_in     = static_cast<__nv_bfloat16*>(alloc(8192u * sizeof(__nv_bfloat16)));
        d_R_mtp        = static_cast<__nv_bfloat16*>(alloc(8192u * sizeof(__nv_bfloat16)));
        d_mtp_emb      = static_cast<__nv_bfloat16*>(alloc(2048u * sizeof(__nv_bfloat16)));
        d_mtp_eh_in    = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(kPrefillSubChunk) * 4u * 4096u * sizeof(__nv_bfloat16)));
        d_mtp_R_chunk  = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(kPrefillSubChunk) * 8192u * sizeof(__nv_bfloat16)));
        d_mtp_pre_emb  = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(max_pre_chunk) * 2048u * sizeof(__nv_bfloat16)));
        d_def_h        = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(kMaxDeferred) * 8192u * sizeof(__nv_bfloat16)));
        d_def_emb      = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(kMaxDeferred) * 2048u * sizeof(__nv_bfloat16)));
        return cudaSuccess;
    }

    cudaError_t reset(cudaStream_t stream = 0) {
        if (d_buf && total_bytes > 0) {
            CUDA_RETURN_IF_ERROR(cudaMemsetAsync(d_buf, 0, total_bytes, stream));
        }
        return cudaSuccess;
    }
};

}  // namespace qwen4::q4sm_final
