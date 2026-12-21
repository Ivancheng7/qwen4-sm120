#pragma once

#include "engine/engram_pool.cuh"
#include "engine/engine_hooks.cuh"
#include "engine/final_kernels.cuh"
#include "engine/final_runtime.cuh"
#include "engine/mtp40_runtime.cuh"
#include "q4sm120_e8p_v2.cuh"
#include "qwen4_sm120/cpu_suffix_drafter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// =============================================================================
// Unified Zero-cuBLAS Qwen4-35B-A3B Inference Engine (Blackwell sm_120a)
//
// Core linkage: libcudart + pthread ONLY (zero cuBLAS/cuDNN/CUTLASS/FlashInfer).
// Every kernel compiles with 0 B stack frame, 0 spill stores, 0 spill loads.
// =============================================================================

namespace qwen4::q4sm_final {

enum class PrefillMode : int {
    FP8_FAST   = 0,  // 2x FP8 QMMA.SF MoE + W4A4 NVFP4 dense (max throughput, opt-in)
    FP8_W4A16  = 1,  // 2x FP8 QMMA.SF MoE + W4A16 dense + FP32 GDN control (default balanced accuracy/speed)
    BF16_EXACT = 2,  // Exact W4A16 dense + BF16 TC MoE + exact GDN
};

enum class SpecMode : int {
    OFF             = 0,
    SAM             = 1,  // Lossless CPU Suffix Automaton + T=3 Verify Graph + bit-exact rewind
    HYBRID          = 2,  // SAM -> trained blk.40 neural MTP fallback on SAM miss -> T=3 Verify Graph
    MTP             = 3,  // Always-on trained blk.40 neural MTP drafter -> T=3 Verify Graph
    HYBRID_ADAPTIVE = 4,  // SAM -> EWMA-gated blk.40 MTP (auto-throttles on high-entropy prose + probe recovery)
};

struct Q4sm120FinalEngine {
    const qwen4::q4sm::Q4sm120Model* model     = nullptr;
    Q4sm120FinalRuntime*             rt        = nullptr;
    const Q4sm120Mtp40Model*         mtp_model = nullptr;
    Q4sm120Mtp40Runtime*             mtp_rt    = nullptr;

    PrefillMode prefill_mode   = PrefillMode::FP8_W4A16;
    bool        prune_hq3      = false;
    float       prune_thresh   = 0.60f;
    float       prune_alpha    = 1.25f;
    bool        mtp_stream_tap = true;
    static constexpr float kActScale = 1.0f / 8.0f;

    // Pre-built layer views for T=3 Verify Graph
    std::vector<qwen4::q4sm_mtp::Q4smMtpLayerDesc> mtp_descs;

    // Split-2 Captured CUDA Graphs (Layer 0 || CPU Pool8 PLE -> Layers 1..39 + LM Head + Argmax)
    cudaGraph_t     g_t1_l0 = nullptr, g_t1_l1_39 = nullptr;
    cudaGraphExec_t e_t1_l0 = nullptr, e_t1_l1_39 = nullptr;
    bool            t1_graphs_ready = false;

    cudaGraph_t     g_t3_l0 = nullptr, g_t3_l1_39 = nullptr;
    cudaGraphExec_t e_t3_l0 = nullptr, e_t3_l1_39 = nullptr;
    bool            t3_graphs_ready = false;

    // Trained blk.40 MTP Static CUDA Graphs (1-step Draft w/ LM Head + 1-step KV-only)
    cudaGraph_t     g_mtp_draft = nullptr, g_mtp_kv = nullptr;
    cudaGraphExec_t e_mtp_draft = nullptr, e_mtp_kv = nullptr;
    bool            mtp_graphs_ready = false;

    ~Q4sm120FinalEngine() { destroy_graphs(); }

    void destroy_graphs() {
        if (e_t1_l0)     { cudaGraphExecDestroy(e_t1_l0);     e_t1_l0 = nullptr; }
        if (g_t1_l0)     { cudaGraphDestroy(g_t1_l0);         g_t1_l0 = nullptr; }
        if (e_t1_l1_39)  { cudaGraphExecDestroy(e_t1_l1_39);  e_t1_l1_39 = nullptr; }
        if (g_t1_l1_39)  { cudaGraphDestroy(g_t1_l1_39);      g_t1_l1_39 = nullptr; }
        t1_graphs_ready = false;
        if (e_t3_l0)     { cudaGraphExecDestroy(e_t3_l0);     e_t3_l0 = nullptr; }
        if (g_t3_l0)     { cudaGraphDestroy(g_t3_l0);         g_t3_l0 = nullptr; }
        if (e_t3_l1_39)  { cudaGraphExecDestroy(e_t3_l1_39);  e_t3_l1_39 = nullptr; }
        if (g_t3_l1_39)  { cudaGraphDestroy(g_t3_l1_39);      g_t3_l1_39 = nullptr; }
        t3_graphs_ready = false;
        if (e_mtp_draft) { cudaGraphExecDestroy(e_mtp_draft); e_mtp_draft = nullptr; }
        if (g_mtp_draft) { cudaGraphDestroy(g_mtp_draft);     g_mtp_draft = nullptr; }
        if (e_mtp_kv)    { cudaGraphExecDestroy(e_mtp_kv);    e_mtp_kv = nullptr; }
        if (g_mtp_kv)    { cudaGraphDestroy(g_mtp_kv);        g_mtp_kv = nullptr; }
        mtp_graphs_ready = false;
    }

    bool has_mtp40() const {
        return mtp_model != nullptr && mtp_model->loaded && mtp_rt != nullptr && mtp_rt->d_buf != nullptr;
    }

    static qwen4::q4sm_mtp::Nvfp4LinearView as_nvfp4_view(const qwen4::q4sm::Q4sm120TensorView& tv) {
        qwen4::q4sm_mtp::Nvfp4LinearView v{};
        v.data         = static_cast<const std::uint8_t*>(tv.d_data);
        v.scales       = static_cast<const std::uint8_t*>(tv.d_scales);
        v.tensor_scale = tv.tensor_scale;
        v.wht_block    = static_cast<int>(tv.wht_block);
        return v;
    }

    void init_mtp_descs() {
        const int L = static_cast<int>(model->layers.size());
        mtp_descs.resize(L);
        for (int il = 0; il < L; ++il) {
            const auto& lv = model->layers[il];
            auto& d = mtp_descs[il];
            d = qwen4::q4sm_mtp::Q4smMtpLayerDesc{};
            d.is_qsa              = lv.is_qsa;
            d.hc_attn_norm        = static_cast<const float*>(lv.hc_attn_norm.d_data);
            d.hc_attn_down_inject = as_nvfp4_view(lv.hc_attn_down_inject);
            d.hc_attn_up          = as_nvfp4_view(lv.hc_attn_up);
            d.hc_ffn_norm         = static_cast<const float*>(lv.hc_ffn_norm.d_data);
            d.hc_ffn_down_inject  = as_nvfp4_view(lv.hc_ffn_down_inject);
            d.hc_ffn_up           = as_nvfp4_view(lv.hc_ffn_up);
            if (!lv.is_qsa) {
                d.gdn_in_proj_qkvz = as_nvfp4_view(lv.gdn_in_proj_qkvz);
                d.gdn_in_proj_ba   = static_cast<const __nv_bfloat16*>(lv.gdn_in_proj_ba.d_data);
                d.gdn_conv1d       = static_cast<const float*>(lv.gdn_conv1d.d_data);
                d.gdn_ssm_a        = static_cast<const float*>(lv.gdn_ssm_a.d_data);
                d.gdn_dt_bias      = static_cast<const float*>(lv.gdn_dt_bias.d_data);
                d.gdn_norm         = static_cast<const float*>(lv.gdn_norm.d_data);
                d.gdn_out_proj     = as_nvfp4_view(lv.gdn_out_proj);
            } else {
                d.qsa_q_proj = as_nvfp4_view(lv.qsa_q_proj);
                d.qsa_k_proj = as_nvfp4_view(lv.qsa_k_proj);
                d.qsa_v_proj = as_nvfp4_view(lv.qsa_v_proj);
                d.qsa_o_proj = as_nvfp4_view(lv.qsa_o_proj);
                d.qsa_q_norm = static_cast<const float*>(lv.qsa_q_norm.d_data);
                d.qsa_k_norm = static_cast<const float*>(lv.qsa_k_norm.d_data);
            }
            d.moe_router          = static_cast<const __nv_bfloat16*>(lv.moe_router.d_data);
            d.moe_shared_gate_inp = static_cast<const float*>(lv.moe_shared_gate_inp.d_data);
            d.moe_shared_gate     = as_nvfp4_view(lv.moe_shared_gate);
            d.moe_shared_up       = as_nvfp4_view(lv.moe_shared_up);
            d.moe_shared_down     = as_nvfp4_view(lv.moe_shared_down);
            d.moe_routed_gate     = lv.moe_routed_gate.as_hq_experts();
            d.moe_routed_up       = lv.moe_routed_up.as_hq_experts();
            d.moe_routed_down     = lv.moe_routed_down.as_hq_experts();
        }
    }

    // -------------------------------------------------------------------------
    // Linear Projection Dispatcher (Prefill W4A4 / W4A16 & Decode NVFP4 Turbo)
    // -------------------------------------------------------------------------
    cudaError_t linear_proj(
        const __nv_bfloat16* x,
        const qwen4::q4sm::Q4sm120TensorView& w,
        __nv_bfloat16* y,
        int T,
        bool x_already_quantized_fp4,
        cudaStream_t stream) const {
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
            } else if (prefill_mode != PrefillMode::FP8_FAST || T <= 4) {
                qwen4::q4sm::gemm_nvfp4_w4a16_mma_bf16(
                    x, static_cast<const std::uint8_t*>(w.d_data),
                    static_cast<const std::uint8_t*>(w.d_scales),
                    w.tensor_scale, y, T, N, K, static_cast<int>(w.wht_block), stream);
            } else {
                if (!x_already_quantized_fp4) {
                    qwen4::moe::moe_quantize_bf16_to_nvfp4(x, rt->act_fp4, rt->act_sc, kActScale, T, K, stream);
                }
                CUDA_RETURN_IF_ERROR(::gemm_nvfp4_wb(
                    rt->act_fp4, rt->act_sc,
                    static_cast<const std::uint8_t*>(w.d_data),
                    static_cast<const std::uint8_t*>(w.d_scales),
                    y, T, N, K, kActScale * w.tensor_scale, stream));
            }
        } else if (w.dtype == qwen4::fmt::Q4SM120_DTYPE_BF16) {
            if (T == 1) {
                qwen4::q4sm::gemv_bf16_raw(x, static_cast<const __nv_bfloat16*>(w.d_data), y, N, K, stream);
            } else {
                ::gemm_bf16_v5_mma(x, static_cast<const __nv_bfloat16*>(w.d_data), y, T, N, K, stream);
            }
        }
        return cudaSuccess;
    }

    // -------------------------------------------------------------------------
    // Graph-Capturable Layer-1 PLE GPU Compute (reads pre-uploaded d_ple_emb)
    // -------------------------------------------------------------------------
    cudaError_t run_ple_gpu_from_buf(
        const qwen4::q4sm::Q4sm120LayerView& lv,
        const __nv_bfloat16* d_ple_emb,  // [T, 2048] BF16
        __nv_bfloat16* R_inout,          // [T, 8192] BF16
        int T,
        float* save_convin_opt,          // optional [T, 8192] FP32 copy for T=3 rollback
        cudaStream_t stream) const {
        if (!lv.has_ple || !lv.ple_key_proj.valid() || !lv.ple_value_proj.valid() || !lv.ple_conv1d.valid()) {
            return cudaSuccess;
        }

        if (T == 3) {
            qwen4::q4sm_mtp::gemm_nvfp4_raw_t3_bf16(
                d_ple_emb,
                static_cast<const std::uint8_t*>(lv.ple_key_proj.d_data),
                static_cast<const std::uint8_t*>(lv.ple_key_proj.d_scales),
                lv.ple_key_proj.tensor_scale, rt->hc_xn, 8192, 2048, 0, stream);
            qwen4::q4sm_mtp::gemm_nvfp4_raw_t3_bf16(
                d_ple_emb,
                static_cast<const std::uint8_t*>(lv.ple_value_proj.d_data),
                static_cast<const std::uint8_t*>(lv.ple_value_proj.d_scales),
                lv.ple_value_proj.tensor_scale, rt->y_branch, 2048, 2048, 0, stream);
        } else {
            CUDA_RETURN_IF_ERROR(linear_proj(d_ple_emb, lv.ple_key_proj,   rt->hc_xn,    T, false, stream));
            CUDA_RETURN_IF_ERROR(linear_proj(d_ple_emb, lv.ple_value_proj, rt->y_branch, T, false, stream));
        }

        float* convin_dst = (save_convin_opt != nullptr) ? save_convin_opt : rt->ple_convin_buf;
        qwen4::q4sm::eng_detail::q4sm_ple_gate_and_norm_kernel<<<dim3(T, 4, 1), 256, 0, stream>>>(
            rt->hc_xn, rt->y_branch, R_inout,
            static_cast<const float*>(lv.ple_norm_key.d_data),
            static_cast<const float*>(lv.ple_norm_query.d_data),
            static_cast<const float*>(lv.ple_norm_conv.d_data),
            rt->ple_gated_buf, convin_dst, T, model->header.rms_norm_eps);

        qwen4::q4sm::eng_detail::q4sm_ple_dilated_conv_add_kernel<<<32, 256, 0, stream>>>(
            convin_dst, rt->ple_gated_buf,
            static_cast<const float*>(lv.ple_conv1d.d_data),
            rt->ple_conv_state, R_inout, T);
        return cudaSuccess;
    }

    // -------------------------------------------------------------------------
    // Single-Token Decode Layer (Static Graph-Safe; HQ2_G32 / HQ3_G32 / E8P_G64)
    // -------------------------------------------------------------------------
    cudaError_t forward_layer_t1_turbo_view(
        const qwen4::q4sm::Q4sm120LayerView& lv,
        __nv_bfloat16* R_inout,
        float* g_st,
        float* g_cv,
        __nv_bfloat16* k_cache,
        __nv_bfloat16* v_cache,
        int qsa_idx_for_hook,
        int kv_max_seq,
        const int* d_pos,
        int pos_fallback,
        bool run_ple_from_d_buf,
        cudaStream_t stream,
        int* router_top8_out = nullptr) const {
        const float eps   = model->header.rms_norm_eps;
        const double theta = static_cast<double>(model->header.rope_theta);
        const double neg_log_theta_step = qwen4::rope_neg_log_theta_step(theta, 64);

        if (lv.has_ple && run_ple_from_d_buf) {
            CUDA_RETURN_IF_ERROR(run_ple_gpu_from_buf(lv, rt->d_ple_emb_t1, R_inout, 1, nullptr, stream));
        }

        // 1. Pre-Attention Fused Low-Rank HC
        qwen4::q4sm::hc_post_combine_rmsnorm_fused_t1(
            R_inout, nullptr, nullptr, static_cast<const float*>(lv.hc_attn_norm.d_data),
            rt->hc_xn, eps, stream);
        qwen4::q4sm::gemv_nvfp4_hc_down_silu_split_t1(
            rt->hc_xn,
            static_cast<const std::uint8_t*>(lv.hc_attn_down_inject.d_data),
            static_cast<const std::uint8_t*>(lv.hc_attn_down_inject.d_scales),
            lv.hc_attn_down_inject.tensor_scale,
            rt->hc_lo, rt->hc_inject, static_cast<int>(lv.hc_attn_down_inject.shape[0]), 8192, stream);
        qwen4::q4sm::gemv_nvfp4_hc_up_pre_gate_mean_t1(
            rt->hc_lo,
            static_cast<const std::uint8_t*>(lv.hc_attn_up.d_data),
            static_cast<const std::uint8_t*>(lv.hc_attn_up.d_scales),
            lv.hc_attn_up.tensor_scale, rt->hc_xn, rt->x_branch, stream);

        // 2. Sequence Mixer (GDN or QSA)
        if (!lv.is_qsa) {
            qwen4::q4sm_turbo::gemv_nvfp4_turbo_raw_bf16(
                rt->x_branch,
                static_cast<const std::uint8_t*>(lv.gdn_in_proj_qkvz.d_data),
                static_cast<const std::uint8_t*>(lv.gdn_in_proj_qkvz.d_scales),
                lv.gdn_in_proj_qkvz.tensor_scale, rt->gdn_qkvz, 12288, 2048, stream);
            qwen4::q4sm::gdn_in_proj_ba_gate_fused_t1(
                rt->x_branch,
                static_cast<const __nv_bfloat16*>(lv.gdn_in_proj_ba.d_data),
                static_cast<const float*>(lv.gdn_ssm_a.d_data),
                static_cast<const float*>(lv.gdn_dt_bias.d_data),
                rt->gdn_g, rt->gdn_beta, stream);
            qwen4::q4sm::eng_detail::q4sm_gdn_conv1d_silu_split_kernel<<<32, 256, 0, stream>>>(
                rt->gdn_qkvz, static_cast<const float*>(lv.gdn_conv1d.d_data), g_cv,
                rt->gdn_q, rt->gdn_k, rt->gdn_v, rt->gdn_z, 1);
            qwen4::q4sm::gdn_decode_norm_sigmoid_gate_fused_t1(
                rt->gdn_q, rt->gdn_k, rt->gdn_v, rt->gdn_g, rt->gdn_beta, rt->gdn_z,
                static_cast<const float*>(lv.gdn_norm.d_data),
                g_st, rt->gdn_o, eps, qwen4::seq::kGdnL2NormEps, stream);
            qwen4::q4sm_turbo::gemv_nvfp4_turbo_raw_bf16(
                rt->gdn_o,
                static_cast<const std::uint8_t*>(lv.gdn_out_proj.d_data),
                static_cast<const std::uint8_t*>(lv.gdn_out_proj.d_scales),
                lv.gdn_out_proj.tensor_scale, rt->y_branch, 2048, 4096, stream);
        } else {
            qwen4::q4sm::gemv_nvfp4_qsa_qkv_fused_t1(
                rt->x_branch,
                static_cast<const std::uint8_t*>(lv.qsa_q_proj.d_data),
                static_cast<const std::uint8_t*>(lv.qsa_q_proj.d_scales), lv.qsa_q_proj.tensor_scale,
                static_cast<const std::uint8_t*>(lv.qsa_k_proj.d_data),
                static_cast<const std::uint8_t*>(lv.qsa_k_proj.d_scales), lv.qsa_k_proj.tensor_scale,
                static_cast<const std::uint8_t*>(lv.qsa_v_proj.d_data),
                static_cast<const std::uint8_t*>(lv.qsa_v_proj.d_scales), lv.qsa_v_proj.tensor_scale,
                rt->qsa_q_full, rt->qsa_k_raw, rt->qsa_v_raw, stream);

            if (qsa_idx_for_hook >= 0 && rt->qsa_kv_hook.bound()) {
                CUDA_RETURN_IF_ERROR(rt->qsa_kv_hook.append(
                    rt->qsa_kv_hook.ctx, qsa_idx_for_hook, rt->x_branch,
                    rt->qsa_q_full, rt->qsa_k_raw, rt->qsa_v_raw,
                    static_cast<const float*>(lv.qsa_q_norm.d_data),
                    static_cast<const float*>(lv.qsa_k_norm.d_data),
                    rt->qsa_q, rt->qsa_gate, 1, pos_fallback, d_pos, eps, theta, stream));
                CUDA_RETURN_IF_ERROR(rt->qsa_kv_hook.attend(
                    rt->qsa_kv_hook.ctx, qsa_idx_for_hook,
                    rt->qsa_q, rt->qsa_o, 1, pos_fallback, d_pos, /*is_prefill=*/false, stream));
            } else {
                detail::final_qsa_qkv_norm_rope_cache_dpos_kernel<<<dim3(1, 18, 1), 32, 0, stream>>>(
                    rt->qsa_q_full, rt->qsa_k_raw, rt->qsa_v_raw,
                    static_cast<const float*>(lv.qsa_q_norm.d_data),
                    static_cast<const float*>(lv.qsa_k_norm.d_data),
                    rt->qsa_q, rt->qsa_gate, k_cache, v_cache, 1, pos_fallback, d_pos, kv_max_seq, eps, neg_log_theta_step);
                detail::final_qsa_attend_splitk_dpos_kernel<<<dim3(4, detail::kQsaSplitK, 1), 128, 0, stream>>>(
                    rt->qsa_q, k_cache, v_cache, rt->qsa_sk_m, rt->qsa_sk_l, rt->qsa_sk_o, 1, pos_fallback, d_pos, kv_max_seq);
                detail::final_qsa_reduce_splitk_kernel<<<16, 128, 0, stream>>>(
                    rt->qsa_sk_m, rt->qsa_sk_l, rt->qsa_sk_o, rt->qsa_o, 1);
            }

            qwen4::q4sm::gemv_nvfp4_gated_input_t1(
                rt->qsa_o, rt->qsa_gate,
                static_cast<const std::uint8_t*>(lv.qsa_o_proj.d_data),
                static_cast<const std::uint8_t*>(lv.qsa_o_proj.d_scales),
                lv.qsa_o_proj.tensor_scale, rt->y_branch, 2048, 4096, stream);
        }

        // 3+4. Fused Post-Attn HC Combine + Pre-MoE Grouped RMSNorm + Fused Down/Up
        qwen4::q4sm::hc_post_combine_rmsnorm_fused_t1(
            R_inout, rt->y_branch, rt->hc_inject,
            static_cast<const float*>(lv.hc_ffn_norm.d_data), rt->hc_xn, eps, stream);
        qwen4::q4sm::gemv_nvfp4_hc_down_silu_split_t1(
            rt->hc_xn,
            static_cast<const std::uint8_t*>(lv.hc_ffn_down_inject.d_data),
            static_cast<const std::uint8_t*>(lv.hc_ffn_down_inject.d_scales),
            lv.hc_ffn_down_inject.tensor_scale,
            rt->hc_lo, rt->hc_inject, static_cast<int>(lv.hc_ffn_down_inject.shape[0]), 8192, stream);
        qwen4::q4sm::gemv_nvfp4_hc_up_pre_gate_mean_t1(
            rt->hc_lo,
            static_cast<const std::uint8_t*>(lv.hc_ffn_up.d_data),
            static_cast<const std::uint8_t*>(lv.hc_ffn_up.d_scales),
            lv.hc_ffn_up.tensor_scale, rt->hc_xn, rt->x_branch, stream);

        // 5. Fused 256-Expert Router + Top-8 + Renorm
        ::moe_router_gemv_topk8_fused(
            rt->x_branch, static_cast<const __nv_bfloat16*>(lv.moe_router.d_data),
            rt->router_f32, reinterpret_cast<int*>(rt->router_cnt), rt->topk_ids, rt->topk_weights, stream);
        if (router_top8_out != nullptr) {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                router_top8_out, rt->topk_ids, 8u * sizeof(int), cudaMemcpyDeviceToDevice, stream));
        }

        // 6. Fused Shared Expert Gate+Up+SiLU + NVFP4 Shared Down
        qwen4::q4sm::gemv_nvfp4_shared_gate_up_silu_fused_t1(
            rt->x_branch,
            static_cast<const std::uint8_t*>(lv.moe_shared_gate.d_data),
            static_cast<const std::uint8_t*>(lv.moe_shared_gate.d_scales), lv.moe_shared_gate.tensor_scale,
            static_cast<const std::uint8_t*>(lv.moe_shared_up.d_data),
            static_cast<const std::uint8_t*>(lv.moe_shared_up.d_scales), lv.moe_shared_up.tensor_scale,
            static_cast<const float*>(lv.moe_shared_gate_inp.d_data),
            rt->shared_gate, rt->shared_w, stream);
        qwen4::q4sm_turbo::gemv_nvfp4_turbo_raw_bf16(
            rt->shared_gate,
            static_cast<const std::uint8_t*>(lv.moe_shared_down.d_data),
            static_cast<const std::uint8_t*>(lv.moe_shared_down.d_scales),
            lv.moe_shared_down.tensor_scale, rt->shared_down, 2048, 512, stream);

        // 7+8. Q8_DP4A MoE Decode (HQ2_G32 / HQ3_G32 / E8P_G64) + Fused Post-MoE HC Inject
        const auto gw = lv.moe_routed_gate.as_hq_experts();
        const auto uw = lv.moe_routed_up.as_hq_experts();
        const auto dw = lv.moe_routed_down.as_hq_experts();
        const bool gu_both_e8p = (gw.dtype == qwen4::fmt::Q4SM120_DTYPE_E8P_G64 &&
                                  uw.dtype == qwen4::fmt::Q4SM120_DTYPE_E8P_G64);
        const bool dn_e8p      = (dw.dtype == qwen4::fmt::Q4SM120_DTYPE_E8P_G64);
        const bool gu_both_hq3 = (gw.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32 &&
                                  uw.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);
        const bool dn_hq3      = (dw.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32);

        if (gu_both_e8p) {
            qwen4::e8p_v2::moe_e8p_g64_gate_up_wht_q8(
                rt->x_branch, rt->topk_ids, gw, uw, rt->turbo_inter_q8, 8, 2048, 512, stream);
        } else if (prune_hq3 && gu_both_hq3) {
            qwen4::q4sm_turbo::moe_turbo_hq3_gate_up_wht_q8_pruned(
                rt->x_branch, rt->topk_ids, rt->topk_weights, gw, uw, rt->turbo_inter_q8,
                8, 2048, 512, prune_thresh, prune_alpha, stream);
        } else {
            qwen4::q4sm_turbo::moe_turbo_hq_gate_up_wht_q8(
                rt->x_branch, rt->topk_ids, gw, uw, rt->turbo_inter_q8, 8, 2048, 512, stream);
        }

        if (dn_e8p) {
            qwen4::e8p_v2::moe_e8p_g64_down_from_q8_hc(
                rt->turbo_inter_q8, rt->topk_ids, rt->topk_weights, dw,
                rt->shared_down, rt->shared_w, nullptr, 8, 2048, 512,
                stream, R_inout, rt->hc_inject);
        } else if (prune_hq3 && dn_hq3) {
            qwen4::q4sm_turbo::moe_turbo_hq3_down_from_q8_hc_pruned(
                rt->turbo_inter_q8, rt->topk_ids, rt->topk_weights, dw,
                rt->shared_down, rt->shared_w, nullptr, 8, 2048, 512,
                prune_thresh, prune_alpha, stream, R_inout, rt->hc_inject);
        } else {
            qwen4::q4sm_turbo::moe_turbo_hq_down_from_q8_hc(
                rt->turbo_inter_q8, rt->topk_ids, rt->topk_weights, dw,
                rt->shared_down, rt->shared_w, nullptr, 8, 2048, 512,
                stream, R_inout, rt->hc_inject);
        }
        return cudaSuccess;
    }

    cudaError_t forward_layer_t1_turbo(
        int il,
        __nv_bfloat16* R_inout,
        int gdn_idx,
        int qsa_idx,
        const int* d_pos,
        int pos_fallback,
        bool run_ple_from_d_buf,
        cudaStream_t stream,
        int* router_top8_out = nullptr) const {
        const auto& lv = model->layers[il];
        float* g_st = !lv.is_qsa ? (rt->gdn_states + static_cast<std::size_t>(gdn_idx) * (32u * 128u * 128u)) : nullptr;
        float* g_cv = !lv.is_qsa ? (rt->gdn_conv_states + static_cast<std::size_t>(gdn_idx) * (3u * 8192u)) : nullptr;
        const std::size_t kv_stride = static_cast<std::size_t>(rt->max_seq) * 512u;
        __nv_bfloat16* k_cache = (lv.is_qsa && rt->qsa_k_cache != nullptr)
                                     ? (rt->qsa_k_cache + static_cast<std::size_t>(qsa_idx) * kv_stride)
                                     : nullptr;
        __nv_bfloat16* v_cache = (lv.is_qsa && rt->qsa_v_cache != nullptr)
                                     ? (rt->qsa_v_cache + static_cast<std::size_t>(qsa_idx) * kv_stride)
                                     : nullptr;
        return forward_layer_t1_turbo_view(
            lv, R_inout, g_st, g_cv, k_cache, v_cache, lv.is_qsa ? qsa_idx : -1, rt->max_seq,
            d_pos, pos_fallback, run_ple_from_d_buf, stream, router_top8_out);
    }

    // NVFP4 Turbo 248K LM Head with custom output_hc (shared by trunk & blk.40 MTP)
    cudaError_t forward_lm_head_t1_turbo_custom(
        const __nv_bfloat16* R_tok,
        const qwen4::q4sm::Q4sm120TensorView& out_hc_norm,
        const qwen4::q4sm::Q4sm120TensorView& out_hc_down,
        const qwen4::q4sm::Q4sm120TensorView& out_hc_up,
        __nv_bfloat16* logits_bf16_out,
        cudaStream_t stream) const {
        if (!model->lm_head.valid()) return cudaSuccess;
        const float eps = model->header.rms_norm_eps;
        if (out_hc_norm.valid() && out_hc_down.valid() && out_hc_up.valid()) {
            qwen4::q4sm::hc_post_combine_rmsnorm_fused_t1(
                const_cast<__nv_bfloat16*>(R_tok), nullptr, nullptr,
                static_cast<const float*>(out_hc_norm.d_data), rt->hc_xn, eps, stream);
            qwen4::q4sm::gemv_nvfp4_hc_down_silu_split_t1(
                rt->hc_xn,
                static_cast<const std::uint8_t*>(out_hc_down.d_data),
                static_cast<const std::uint8_t*>(out_hc_down.d_scales),
                out_hc_down.tensor_scale,
                rt->hc_lo, nullptr, static_cast<int>(out_hc_down.shape[0]), 8192, stream);
            qwen4::q4sm::gemv_nvfp4_hc_up_pre_gate_mean_t1(
                rt->hc_lo,
                static_cast<const std::uint8_t*>(out_hc_up.d_data),
                static_cast<const std::uint8_t*>(out_hc_up.d_scales),
                out_hc_up.tensor_scale, rt->hc_xn, rt->x_branch, stream);
        } else {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                rt->x_branch, R_tok, 2048u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        }
        qwen4::q4sm_turbo::gemv_nvfp4_turbo_raw_bf16(
            rt->x_branch,
            static_cast<const std::uint8_t*>(model->lm_head.d_data),
            static_cast<const std::uint8_t*>(model->lm_head.d_scales),
            model->lm_head.tensor_scale, logits_bf16_out,
            static_cast<int>(model->lm_head.shape[0]), static_cast<int>(model->lm_head.shape[1]), stream);
        return cudaSuccess;
    }

    cudaError_t forward_lm_head_t1_turbo(
        const __nv_bfloat16* R_tok, __nv_bfloat16* logits_bf16_out, cudaStream_t stream) const {
        return forward_lm_head_t1_turbo_custom(
            R_tok, model->output_hc_norm, model->output_hc_down, model->output_hc_up,
            logits_bf16_out, stream);
    }

    cudaError_t forward_lm_head_t1_f32_turbo(
        const __nv_bfloat16* R_tok, float* logits_f32_out, cudaStream_t stream) const {
        if (!model->lm_head.valid()) return cudaSuccess;
        const float eps = model->header.rms_norm_eps;
        if (model->output_hc_norm.valid() && model->output_hc_down.valid() && model->output_hc_up.valid()) {
            qwen4::q4sm::hc_post_combine_rmsnorm_fused_t1(
                const_cast<__nv_bfloat16*>(R_tok), nullptr, nullptr,
                static_cast<const float*>(model->output_hc_norm.d_data), rt->hc_xn, eps, stream);
            qwen4::q4sm::gemv_nvfp4_hc_down_silu_split_t1(
                rt->hc_xn,
                static_cast<const std::uint8_t*>(model->output_hc_down.d_data),
                static_cast<const std::uint8_t*>(model->output_hc_down.d_scales),
                model->output_hc_down.tensor_scale,
                rt->hc_lo, nullptr, static_cast<int>(model->output_hc_down.shape[0]), 8192, stream);
            qwen4::q4sm::gemv_nvfp4_hc_up_pre_gate_mean_t1(
                rt->hc_lo,
                static_cast<const std::uint8_t*>(model->output_hc_up.d_data),
                static_cast<const std::uint8_t*>(model->output_hc_up.d_scales),
                model->output_hc_up.tensor_scale, rt->hc_xn, rt->x_branch, stream);
        } else {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                rt->x_branch, R_tok, 2048u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        }
        qwen4::q4sm_turbo::gemv_nvfp4_turbo_raw_f32(
            rt->x_branch,
            static_cast<const std::uint8_t*>(model->lm_head.d_data),
            static_cast<const std::uint8_t*>(model->lm_head.d_scales),
            model->lm_head.tensor_scale, logits_f32_out,
            static_cast<int>(model->lm_head.shape[0]), static_cast<int>(model->lm_head.shape[1]), stream);
        return cudaSuccess;
    }

    // -------------------------------------------------------------------------
    // T=3 Speculative Verify Layer (Static CUDA-Graph Safe)
    // -------------------------------------------------------------------------
    cudaError_t forward_layer_t3_verify(
        int il,
        __nv_bfloat16* R_inout,
        int gdn_idx,
        int qsa_idx,
        const int* d_pos,
        bool run_ple_from_d_buf,
        cudaStream_t stream) const {
        const auto& lv = model->layers[il];
        const auto& ld = mtp_descs[il];
        const float eps   = model->header.rms_norm_eps;
        const double theta = static_cast<double>(model->header.rope_theta);
        const double neg_log_theta_step = qwen4::rope_neg_log_theta_step(theta, 64);

        if (lv.has_ple && run_ple_from_d_buf) {
            CUDA_RETURN_IF_ERROR(run_ple_gpu_from_buf(lv, rt->d_ple_emb_t3, R_inout, 3, rt->ple_convin_t3, stream));
        }

        if (!lv.is_qsa) {
            float* g_st = rt->gdn_states + static_cast<std::size_t>(gdn_idx) * (32u * 128u * 128u);
            float* g_cv = rt->gdn_conv_states + static_cast<std::size_t>(gdn_idx) * (3u * 8192u);
            qwen4::q4sm_mtp::q4sm_layer_verify_t3_step(
                R_inout, ld, g_st, g_cv, nullptr, nullptr, 0, gdn_idx,
                rt->t3_sc, eps, model->header.rope_theta, nullptr, nullptr, stream);
            return cudaSuccess;
        }

        const std::size_t kv_stride = static_cast<std::size_t>(rt->max_seq) * 512u;
        __nv_bfloat16* k_cache = (rt->qsa_k_cache != nullptr)
                                     ? (rt->qsa_k_cache + static_cast<std::size_t>(qsa_idx) * kv_stride)
                                     : nullptr;
        __nv_bfloat16* v_cache = (rt->qsa_v_cache != nullptr)
                                     ? (rt->qsa_v_cache + static_cast<std::size_t>(qsa_idx) * kv_stride)
                                     : nullptr;

        // 1. Pre-Attn HC (T=3)
        qwen4::q4sm::eng_detail::q4sm_hc_grouped_rmsnorm_kernel<<<dim3(3, 4, 1), 256, 0, stream>>>(
            R_inout, ld.hc_attn_norm, rt->t3_sc.hc_xn, 3, eps);
        qwen4::q4sm_mtp::gemm_nvfp4_raw_t3_bf16(
            rt->t3_sc.hc_xn, ld.hc_attn_down_inject.data, ld.hc_attn_down_inject.scales,
            ld.hc_attn_down_inject.tensor_scale, rt->t3_sc.hc_lo_inj, 260, 8192, 0, stream);
        qwen4::q4sm::eng_detail::q4sm_hc_silu_split_scale_kernel<<<3, 256, 0, stream>>>(
            rt->t3_sc.hc_lo_inj, rt->t3_sc.hc_lo, rt->t3_sc.hc_inject, 3, 260);
        qwen4::q4sm_mtp::gemm_nvfp4_raw_t3_bf16(
            rt->t3_sc.hc_lo, ld.hc_attn_up.data, ld.hc_attn_up.scales,
            ld.hc_attn_up.tensor_scale, rt->t3_sc.hc_gate, 8192, 256, 0, stream);
        qwen4::q4sm::eng_detail::q4sm_hc_pre_gate_mean_kernel<<<dim3(8, 3, 1), 256, 0, stream>>>(
            rt->t3_sc.hc_xn, rt->t3_sc.hc_gate, rt->t3_sc.x_branch, 3);

        // 2. QSA Q/K/V + Dynamic *d_pos Norm/RoPE/Cache + Split-K Causal Attend + Gate + O-Proj
        qwen4::q4sm_mtp::gemm_nvfp4_raw_t3_bf16(
            rt->t3_sc.x_branch, ld.qsa_q_proj.data, ld.qsa_q_proj.scales,
            ld.qsa_q_proj.tensor_scale, rt->t3_sc.qsa_q_full, 8192, 2048, 0, stream);
        qwen4::q4sm_mtp::gemm_nvfp4_raw_t3_bf16(
            rt->t3_sc.x_branch, ld.qsa_k_proj.data, ld.qsa_k_proj.scales,
            ld.qsa_k_proj.tensor_scale, rt->t3_sc.qsa_k_raw, 512, 2048, 0, stream);
        qwen4::q4sm_mtp::gemm_nvfp4_raw_t3_bf16(
            rt->t3_sc.x_branch, ld.qsa_v_proj.data, ld.qsa_v_proj.scales,
            ld.qsa_v_proj.tensor_scale, rt->t3_sc.qsa_v_raw, 512, 2048, 0, stream);

        if (rt->qsa_kv_hook.bound()) {
            CUDA_RETURN_IF_ERROR(rt->qsa_kv_hook.append(
                rt->qsa_kv_hook.ctx, qsa_idx, rt->t3_sc.x_branch,
                rt->t3_sc.qsa_q_full, rt->t3_sc.qsa_k_raw, rt->t3_sc.qsa_v_raw,
                ld.qsa_q_norm, ld.qsa_k_norm,
                rt->t3_sc.qsa_q, rt->t3_sc.qsa_gate, 3, 0, d_pos, eps, theta, stream));
            CUDA_RETURN_IF_ERROR(rt->qsa_kv_hook.attend(
                rt->qsa_kv_hook.ctx, qsa_idx,
                rt->t3_sc.qsa_q, rt->t3_sc.qsa_o, 3, 0, d_pos, /*is_prefill=*/false, stream));
        } else {
            detail::final_qsa_qkv_norm_rope_cache_dpos_kernel<<<dim3(3, 18, 1), 32, 0, stream>>>(
                rt->t3_sc.qsa_q_full, rt->t3_sc.qsa_k_raw, rt->t3_sc.qsa_v_raw,
                ld.qsa_q_norm, ld.qsa_k_norm,
                rt->t3_sc.qsa_q, rt->t3_sc.qsa_gate, k_cache, v_cache, 3, 0, d_pos, rt->max_seq, eps, neg_log_theta_step);
            detail::final_qsa_attend_splitk_dpos_kernel<<<dim3(12, detail::kQsaSplitK, 1), 128, 0, stream>>>(
                rt->t3_sc.qsa_q, k_cache, v_cache, rt->qsa_sk_m, rt->qsa_sk_l, rt->qsa_sk_o, 3, 0, d_pos, rt->max_seq);
            detail::final_qsa_reduce_splitk_kernel<<<48, 128, 0, stream>>>(
                rt->qsa_sk_m, rt->qsa_sk_l, rt->qsa_sk_o, rt->t3_sc.qsa_o, 3);
        }

        qwen4::q4sm::eng_detail::q4sm_qsa_apply_gate_kernel<<<(3 * 4096 + 255) / 256, 256, 0, stream>>>(
            rt->t3_sc.qsa_o, rt->t3_sc.qsa_gate, 3 * 4096);
        qwen4::q4sm_mtp::gemm_nvfp4_raw_t3_bf16(
            rt->t3_sc.qsa_o, ld.qsa_o_proj.data, ld.qsa_o_proj.scales,
            ld.qsa_o_proj.tensor_scale, rt->t3_sc.y_branch, 2048, 4096, 0, stream);

        // 3+4. Post-Attn Combine + Pre-MoE HC (T=3)
        qwen4::q4sm::eng_detail::q4sm_hc_post_combine_kernel<<<dim3(8, 3, 1), 256, 0, stream>>>(
            R_inout, rt->t3_sc.y_branch, rt->t3_sc.hc_inject, 3);
        qwen4::q4sm::eng_detail::q4sm_hc_grouped_rmsnorm_kernel<<<dim3(3, 4, 1), 256, 0, stream>>>(
            R_inout, ld.hc_ffn_norm, rt->t3_sc.hc_xn, 3, eps);
        qwen4::q4sm_mtp::gemm_nvfp4_raw_t3_bf16(
            rt->t3_sc.hc_xn, ld.hc_ffn_down_inject.data, ld.hc_ffn_down_inject.scales,
            ld.hc_ffn_down_inject.tensor_scale, rt->t3_sc.hc_lo_inj, 260, 8192, 0, stream);
        qwen4::q4sm::eng_detail::q4sm_hc_silu_split_scale_kernel<<<3, 256, 0, stream>>>(
            rt->t3_sc.hc_lo_inj, rt->t3_sc.hc_lo, rt->t3_sc.hc_inject, 3, 260);
        qwen4::q4sm_mtp::gemm_nvfp4_raw_t3_bf16(
            rt->t3_sc.hc_lo, ld.hc_ffn_up.data, ld.hc_ffn_up.scales,
            ld.hc_ffn_up.tensor_scale, rt->t3_sc.hc_gate, 8192, 256, 0, stream);
        qwen4::q4sm::eng_detail::q4sm_hc_pre_gate_mean_kernel<<<dim3(8, 3, 1), 256, 0, stream>>>(
            rt->t3_sc.hc_xn, rt->t3_sc.hc_gate, rt->t3_sc.x_branch, 3);

        // 5+6+7+8. T=3 Fused Router + Shared Gate + Deduplicated T=3 HQ2/HQ3 MoE + Fused HC Inject
        qwen4::mtp::moe_router_t3_topk8_fused(
            rt->t3_sc.x_branch, ld.moe_router, rt->t3_sc.router_logits, rt->t3_sc.router_cnt,
            rt->t3_sc.topk_ids, rt->t3_sc.topk_weights, stream);
        qwen4::q4sm::eng_detail::q4sm_shared_gate_kernel<<<3, 256, 0, stream>>>(
            rt->t3_sc.x_branch, ld.moe_shared_gate_inp, rt->t3_sc.shared_w, 3, 2048);
        qwen4::q4sm_mtp::moe_t3_hq_fused(
            rt->t3_sc.x_branch, rt->t3_sc.topk_ids, rt->t3_sc.topk_weights, rt->t3_sc.shared_w,
            ld.moe_routed_gate, ld.moe_routed_up, ld.moe_routed_down,
            ld.moe_shared_gate, ld.moe_shared_up, ld.moe_shared_down,
            nullptr, R_inout, rt->t3_sc.hc_inject, rt->t3_sc.moe_t3_ws, 2048, 512, stream);
        return cudaSuccess;
    }

    // -------------------------------------------------------------------------
    // Capture Split-2 Static CUDA Graphs (T=1 Turbo & T=3 SAM Verify)
    // -------------------------------------------------------------------------
    cudaError_t capture_decode_graphs(bool with_ple, bool capture_t3, cudaStream_t stream) {
        destroy_graphs();
        if (model == nullptr || rt == nullptr || rt->d_state_buf == nullptr || rt->d_scratch_buf == nullptr) {
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return cudaErrorInvalidValue;
        }
        const int L = static_cast<int>(model->layers.size());
        const int V = model->lm_head.valid() ? static_cast<int>(model->lm_head.shape[0]) : 248320;

        int zero = 0;
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(rt->d_pos, &zero, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));

        // 1. Capture T=1 Split-2 Graphs
        CUDA_TRY_CLEANUP(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), destroy_graphs());
        {
            const cudaError_t body_err = forward_layer_t1_turbo(0, rt->d_R_t1, 0, 0, rt->d_pos, 0, false, stream);
            const cudaError_t end_err = cudaStreamEndCapture(stream, &g_t1_l0);
            if (body_err != cudaSuccess) { destroy_graphs(); return body_err; }
            if (end_err != cudaSuccess)  { destroy_graphs(); qwen4::set_last_cuda_error(end_err); return end_err; }
        }
        CUDA_TRY_CLEANUP(cudaGraphInstantiate(&e_t1_l0, g_t1_l0, nullptr, nullptr, 0), destroy_graphs());

        CUDA_TRY_CLEANUP(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), destroy_graphs());
        {
            cudaError_t body_err = cudaSuccess;
            int gi = model->layers[0].is_qsa ? 0 : 1;
            int qi = model->layers[0].is_qsa ? 1 : 0;
            for (int il = 1; il < L && body_err == cudaSuccess; ++il) {
                body_err = forward_layer_t1_turbo(il, rt->d_R_t1, gi, qi, rt->d_pos, 0, with_ple, stream);
                if (model->layers[il].is_qsa) ++qi; else ++gi;
            }
            if (body_err == cudaSuccess) {
                body_err = forward_lm_head_t1_turbo(rt->d_R_t1, rt->d_logits_t3, stream);
            }
            if (body_err == cudaSuccess) {
                qwen4::q4sm::argmax_bf16_t1(rt->d_logits_t3, V, rt->d_best_ids, stream);
            }
            const cudaError_t end_err = cudaStreamEndCapture(stream, &g_t1_l1_39);
            if (body_err != cudaSuccess) { destroy_graphs(); return body_err; }
            if (end_err != cudaSuccess)  { destroy_graphs(); qwen4::set_last_cuda_error(end_err); return end_err; }
        }
        CUDA_TRY_CLEANUP(cudaGraphInstantiate(&e_t1_l1_39, g_t1_l1_39, nullptr, nullptr, 0), destroy_graphs());
        t1_graphs_ready = true;

        // 2. Capture T=3 Split-2 Graphs (for lossless SAM/MTP speculative verify)
        if (capture_t3 && rt->alloc_spec_t3) {
            if (mtp_descs.size() != static_cast<std::size_t>(L)) init_mtp_descs();

            CUDA_TRY_CLEANUP(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), destroy_graphs());
            {
                const cudaError_t body_err = forward_layer_t3_verify(0, rt->d_R_t3, 0, 0, rt->d_pos, false, stream);
                const cudaError_t end_err = cudaStreamEndCapture(stream, &g_t3_l0);
                if (body_err != cudaSuccess) { destroy_graphs(); return body_err; }
                if (end_err != cudaSuccess)  { destroy_graphs(); qwen4::set_last_cuda_error(end_err); return end_err; }
            }
            CUDA_TRY_CLEANUP(cudaGraphInstantiate(&e_t3_l0, g_t3_l0, nullptr, nullptr, 0), destroy_graphs());

            CUDA_TRY_CLEANUP(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), destroy_graphs());
            {
                cudaError_t body_err = cudaSuccess;
                int gi = model->layers[0].is_qsa ? 0 : 1;
                int qi = model->layers[0].is_qsa ? 1 : 0;
                for (int il = 1; il < L && body_err == cudaSuccess; ++il) {
                    body_err = forward_layer_t3_verify(il, rt->d_R_t3, gi, qi, rt->d_pos, with_ple, stream);
                    if (model->layers[il].is_qsa) ++qi; else ++gi;
                }
                if (body_err == cudaSuccess) {
                    qwen4::q4sm_mtp::q4sm_output_hc_tn(
                        rt->d_R_t3,
                        static_cast<const float*>(model->output_hc_norm.d_data),
                        as_nvfp4_view(model->output_hc_down),
                        as_nvfp4_view(model->output_hc_up),
                        rt->t3_sc.x_branch, rt->t3_sc, 3, model->header.rms_norm_eps, stream);
                    qwen4::q4sm_mtp::gemm_nvfp4_raw_t3_bf16(
                        rt->t3_sc.x_branch,
                        static_cast<const std::uint8_t*>(model->lm_head.d_data),
                        static_cast<const std::uint8_t*>(model->lm_head.d_scales),
                        model->lm_head.tensor_scale, rt->d_logits_t3, V, 2048, 0, stream);
                    detail::final_argmax_bf16_tn_kernel<<<3, 256, 0, stream>>>(rt->d_logits_t3, V, rt->d_best_ids);
                }
                const cudaError_t end_err = cudaStreamEndCapture(stream, &g_t3_l1_39);
                if (body_err != cudaSuccess) { destroy_graphs(); return body_err; }
                if (end_err != cudaSuccess)  { destroy_graphs(); qwen4::set_last_cuda_error(end_err); return end_err; }
            }
            CUDA_TRY_CLEANUP(cudaGraphInstantiate(&e_t3_l1_39, g_t3_l1_39, nullptr, nullptr, 0), destroy_graphs());
            t3_graphs_ready = true;
        }

        // 3. Capture Trained blk.40 MTP Static CUDA Graphs (Draft w/ LM Head + KV-only)
        if (has_mtp40()) {
            CUDA_TRY_CLEANUP(capture_mtp_graphs(stream), destroy_graphs());
        }
        return cudaSuccess;
    }

    // -------------------------------------------------------------------------
    // Trained blk.40 MTP Graph Capture, Prefill, K=2 Draft & KV Sync
    // -------------------------------------------------------------------------
    cudaError_t forward_mtp40_t1_step_body(bool run_lm_head, cudaStream_t stream) const {
        const float eps = model->header.rms_norm_eps;
        const int V = model->lm_head.valid() ? static_cast<int>(model->lm_head.shape[0]) : 248320;
        detail::final_mtp_fuse_input_kernel<<<1, 256, 0, stream>>>(
            mtp_rt->d_mtp_emb, mtp_rt->d_mtp_h_in, nullptr,
            static_cast<const float*>(mtp_model->enorm.d_data),
            static_cast<const float*>(mtp_model->hnorm.d_data),
            mtp_rt->d_mtp_eh_in, /*T=*/1, /*embed_stride=*/2048,
            mtp_stream_tap ? 1 : 0, eps);
        if (mtp_stream_tap) {
            qwen4::q4sm_mtp::gemm_nvfp4_raw_tn_bf16(
                mtp_rt->d_mtp_eh_in,
                static_cast<const std::uint8_t*>(mtp_model->eh_proj.d_data),
                static_cast<const std::uint8_t*>(mtp_model->eh_proj.d_scales),
                mtp_model->eh_proj.tensor_scale,
                mtp_rt->d_R_mtp, /*T=*/4, /*N=*/2048, /*K=*/4096, 0, stream);
        } else {
            qwen4::q4sm_turbo::gemv_nvfp4_turbo_raw_bf16(
                mtp_rt->d_mtp_eh_in,
                static_cast<const std::uint8_t*>(mtp_model->eh_proj.d_data),
                static_cast<const std::uint8_t*>(mtp_model->eh_proj.d_scales),
                mtp_model->eh_proj.tensor_scale,
                rt->x_branch, /*N=*/2048, /*K=*/4096, stream);
            detail::final_mtp_broadcast_4streams_kernel<<<dim3(8, 1, 1), 256, 0, stream>>>(
                rt->x_branch, mtp_rt->d_R_mtp, 1);
        }
        if (!run_lm_head) {
            const auto& lv = mtp_model->layer;
            const double neg_log_theta_step = qwen4::rope_neg_log_theta_step(static_cast<double>(model->header.rope_theta), 64);
            qwen4::q4sm::hc_post_combine_rmsnorm_fused_t1(
                mtp_rt->d_R_mtp, nullptr, nullptr, static_cast<const float*>(lv.hc_attn_norm.d_data),
                rt->hc_xn, eps, stream);
            qwen4::q4sm::gemv_nvfp4_hc_down_silu_split_t1(
                rt->hc_xn,
                static_cast<const std::uint8_t*>(lv.hc_attn_down_inject.d_data),
                static_cast<const std::uint8_t*>(lv.hc_attn_down_inject.d_scales),
                lv.hc_attn_down_inject.tensor_scale, rt->hc_lo, nullptr,
                static_cast<int>(lv.hc_attn_down_inject.shape[0]), 8192, stream);
            qwen4::q4sm::gemv_nvfp4_hc_up_pre_gate_mean_t1(
                rt->hc_lo,
                static_cast<const std::uint8_t*>(lv.hc_attn_up.d_data),
                static_cast<const std::uint8_t*>(lv.hc_attn_up.d_scales),
                lv.hc_attn_up.tensor_scale, rt->hc_xn, rt->x_branch, stream);
            qwen4::q4sm_turbo::gemv_nvfp4_turbo_raw_bf16(
                rt->x_branch,
                static_cast<const std::uint8_t*>(lv.qsa_k_proj.d_data),
                static_cast<const std::uint8_t*>(lv.qsa_k_proj.d_scales),
                lv.qsa_k_proj.tensor_scale, rt->qsa_k_raw, 512, 2048, stream);
            qwen4::q4sm_turbo::gemv_nvfp4_turbo_raw_bf16(
                rt->x_branch,
                static_cast<const std::uint8_t*>(lv.qsa_v_proj.d_data),
                static_cast<const std::uint8_t*>(lv.qsa_v_proj.d_scales),
                lv.qsa_v_proj.tensor_scale, rt->qsa_v_raw, 512, 2048, stream);
            detail::final_qsa_kv_only_norm_rope_cache_dpos_kernel<<<dim3(1, 2, 1), 32, 0, stream>>>(
                rt->qsa_k_raw, rt->qsa_v_raw,
                static_cast<const float*>(lv.qsa_k_norm.d_data),
                mtp_rt->k_cache, mtp_rt->v_cache, 1, 0, mtp_rt->d_mtp_pos, mtp_rt->max_seq, eps, neg_log_theta_step);
            return cudaSuccess;
        }
        CUDA_RETURN_IF_ERROR(forward_layer_t1_turbo_view(
            mtp_model->layer, mtp_rt->d_R_mtp, nullptr, nullptr,
            mtp_rt->k_cache, mtp_rt->v_cache, /*qsa_idx_for_hook=*/-1, mtp_rt->max_seq,
            mtp_rt->d_mtp_pos, 0, false, stream, nullptr));
        CUDA_RETURN_IF_ERROR(forward_lm_head_t1_turbo_custom(
            mtp_rt->d_R_mtp,
            mtp_model->output_hc_norm, mtp_model->output_hc_down, mtp_model->output_hc_up,
            rt->d_logits_t3, stream));
        qwen4::q4sm::argmax_bf16_t1(rt->d_logits_t3, V, mtp_rt->d_mtp_best_id, stream);
        return cudaSuccess;
    }

    cudaError_t capture_mtp_graphs(cudaStream_t stream) {
        if (!has_mtp40()) return cudaSuccess;
        auto cleanup_mtp = [&]() {
            if (e_mtp_draft) { cudaGraphExecDestroy(e_mtp_draft); e_mtp_draft = nullptr; }
            if (g_mtp_draft) { cudaGraphDestroy(g_mtp_draft);     g_mtp_draft = nullptr; }
            if (e_mtp_kv)    { cudaGraphExecDestroy(e_mtp_kv);    e_mtp_kv = nullptr; }
            if (g_mtp_kv)    { cudaGraphDestroy(g_mtp_kv);        g_mtp_kv = nullptr; }
            mtp_graphs_ready = false;
        };
        cleanup_mtp();

        int zero = 0;
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(mtp_rt->d_mtp_pos, &zero, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));

        CUDA_TRY_CLEANUP(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), cleanup_mtp());
        {
            const cudaError_t body_err = forward_mtp40_t1_step_body(/*run_lm_head=*/true, stream);
            const cudaError_t end_err = cudaStreamEndCapture(stream, &g_mtp_draft);
            if (body_err != cudaSuccess) { cleanup_mtp(); return body_err; }
            if (end_err != cudaSuccess)  { cleanup_mtp(); qwen4::set_last_cuda_error(end_err); return end_err; }
        }
        CUDA_TRY_CLEANUP(cudaGraphInstantiate(&e_mtp_draft, g_mtp_draft, nullptr, nullptr, 0), cleanup_mtp());

        CUDA_TRY_CLEANUP(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), cleanup_mtp());
        {
            const cudaError_t body_err = forward_mtp40_t1_step_body(/*run_lm_head=*/false, stream);
            const cudaError_t end_err = cudaStreamEndCapture(stream, &g_mtp_kv);
            if (body_err != cudaSuccess) { cleanup_mtp(); return body_err; }
            if (end_err != cudaSuccess)  { cleanup_mtp(); qwen4::set_last_cuda_error(end_err); return end_err; }
        }
        CUDA_TRY_CLEANUP(cudaGraphInstantiate(&e_mtp_kv, g_mtp_kv, nullptr, nullptr, 0), cleanup_mtp());
        mtp_graphs_ready = true;
        return cudaSuccess;
    }

    cudaError_t mtp_prefill_chunk(
        const __nv_bfloat16* d_emb_Tx2048,
        const __nv_bfloat16* d_trunk_R_Tx8192,
        int T,
        int pos_offset,
        cudaStream_t stream) const {
        if (!has_mtp40() || T <= 0) return cudaSuccess;
        const float eps = model->header.rms_norm_eps;
        const double neg_log_theta_step = qwen4::rope_neg_log_theta_step(static_cast<double>(model->header.rope_theta), 64);
        if (pos_offset == 0) {
            CUDA_RETURN_IF_ERROR(cudaMemsetAsync(
                mtp_rt->d_R_trunk_last, 0, 8192u * sizeof(__nv_bfloat16), stream));
        }
        int done = 0;
        while (done < T) {
            const int cur = std::min(Q4sm120Mtp40Runtime::kPrefillSubChunk, T - done);
            const __nv_bfloat16* emb_sub = d_emb_Tx2048 + static_cast<std::size_t>(done) * 2048u;
            const __nv_bfloat16* h_sub   = d_trunk_R_Tx8192 + static_cast<std::size_t>(done) * 8192u;
            const __nv_bfloat16* carry_h = (done == 0)
                                               ? mtp_rt->d_R_trunk_last
                                               : (d_trunk_R_Tx8192 + static_cast<std::size_t>(done - 1) * 8192u);
            detail::final_mtp_fuse_input_kernel<<<cur, 256, 0, stream>>>(
                emb_sub, h_sub, carry_h,
                static_cast<const float*>(mtp_model->enorm.d_data),
                static_cast<const float*>(mtp_model->hnorm.d_data),
                mtp_rt->d_mtp_eh_in, cur, /*embed_stride=*/2048,
                mtp_stream_tap ? 1 : 0, eps);

            if (mtp_stream_tap) {
                qwen4::q4sm::gemm_nvfp4_w4a16_mma_bf16(
                    mtp_rt->d_mtp_eh_in,
                    static_cast<const std::uint8_t*>(mtp_model->eh_proj.d_data),
                    static_cast<const std::uint8_t*>(mtp_model->eh_proj.d_scales),
                    mtp_model->eh_proj.tensor_scale,
                    mtp_rt->d_mtp_R_chunk, cur * 4, 2048, 4096, 0, stream);
            } else {
                qwen4::q4sm::gemm_nvfp4_w4a16_mma_bf16(
                    mtp_rt->d_mtp_eh_in,
                    static_cast<const std::uint8_t*>(mtp_model->eh_proj.d_data),
                    static_cast<const std::uint8_t*>(mtp_model->eh_proj.d_scales),
                    mtp_model->eh_proj.tensor_scale,
                    rt->x_branch, cur, 2048, 4096, 0, stream);
                detail::final_mtp_broadcast_4streams_kernel<<<dim3(8, cur, 1), 256, 0, stream>>>(
                    rt->x_branch, mtp_rt->d_mtp_R_chunk, cur);
            }

            const auto& lv = mtp_model->layer;
            qwen4::q4sm::eng_detail::q4sm_hc_grouped_rmsnorm_kernel<<<dim3(cur, 4, 1), 256, 0, stream>>>(
                mtp_rt->d_mtp_R_chunk, static_cast<const float*>(lv.hc_attn_norm.d_data), rt->hc_xn, cur, eps);
            qwen4::q4sm::gemm_nvfp4_w4a16_hc_down_silu_split(
                rt->hc_xn,
                static_cast<const std::uint8_t*>(lv.hc_attn_down_inject.d_data),
                static_cast<const std::uint8_t*>(lv.hc_attn_down_inject.d_scales),
                lv.hc_attn_down_inject.tensor_scale, rt->hc_lo, nullptr,
                cur, static_cast<int>(lv.hc_attn_down_inject.shape[0]), 8192, stream);
            qwen4::q4sm::gemm_nvfp4_w4a16_mma_bf16(
                rt->hc_lo,
                static_cast<const std::uint8_t*>(lv.hc_attn_up.d_data),
                static_cast<const std::uint8_t*>(lv.hc_attn_up.d_scales),
                lv.hc_attn_up.tensor_scale, rt->hc_gate, cur, 8192, 256, 0, stream);
            qwen4::q4sm::eng_detail::q4sm_hc_pre_gate_mean_kernel<<<dim3(8, cur, 1), 256, 0, stream>>>(
                rt->hc_xn, rt->hc_gate, rt->x_branch, cur);
            qwen4::q4sm::gemm_nvfp4_w4a16_mma_bf16(
                rt->x_branch,
                static_cast<const std::uint8_t*>(lv.qsa_k_proj.d_data),
                static_cast<const std::uint8_t*>(lv.qsa_k_proj.d_scales),
                lv.qsa_k_proj.tensor_scale, rt->qsa_k_raw, cur, 512, 2048, 0, stream);
            qwen4::q4sm::gemm_nvfp4_w4a16_mma_bf16(
                rt->x_branch,
                static_cast<const std::uint8_t*>(lv.qsa_v_proj.d_data),
                static_cast<const std::uint8_t*>(lv.qsa_v_proj.d_scales),
                lv.qsa_v_proj.tensor_scale, rt->qsa_v_raw, cur, 512, 2048, 0, stream);
            detail::final_qsa_kv_only_norm_rope_cache_dpos_kernel<<<dim3(cur, 2, 1), 32, 0, stream>>>(
                rt->qsa_k_raw, rt->qsa_v_raw,
                static_cast<const float*>(lv.qsa_k_norm.d_data),
                mtp_rt->k_cache, mtp_rt->v_cache, cur, pos_offset + done, nullptr, mtp_rt->max_seq, eps, neg_log_theta_step);
            done += cur;
        }
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            mtp_rt->d_R_trunk_last,
            d_trunk_R_Tx8192 + static_cast<std::size_t>(T - 1) * 8192u,
            8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        return cudaGetLastError();
    }

    cudaError_t mtp_draft_k2(int tok0, int pos, int drafts_out[2], cudaStream_t stream) const {
        if (!has_mtp40() || !mtp_graphs_ready) {
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return cudaErrorInvalidValue;
        }
        if (model->read_embed_row_bf16_host(tok0, mtp_rt->h_mtp_emb_pin)) {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                mtp_rt->d_mtp_emb, mtp_rt->h_mtp_emb_pin,
                2048u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        }
        mtp_rt->h_mtp_pos_pin[0] = pos;
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            mtp_rt->d_mtp_h_in, mtp_rt->d_R_trunk_last,
            8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            mtp_rt->d_mtp_pos, &mtp_rt->h_mtp_pos_pin[0], sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_RETURN_IF_ERROR(cudaGraphLaunch(e_mtp_draft, stream));
        int d1 = 0;
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(&d1, mtp_rt->d_mtp_best_id, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
        drafts_out[0] = d1;

        if (model->read_embed_row_bf16_host(d1, mtp_rt->h_mtp_emb_pin + 2048u)) {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                mtp_rt->d_mtp_emb, mtp_rt->h_mtp_emb_pin + 2048u,
                2048u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        }
        mtp_rt->h_mtp_pos_pin[1] = pos + 1;
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            mtp_rt->d_mtp_h_in, mtp_rt->d_R_mtp,
            8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            mtp_rt->d_mtp_pos, &mtp_rt->h_mtp_pos_pin[1], sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_RETURN_IF_ERROR(cudaGraphLaunch(e_mtp_draft, stream));
        int d2 = 0;
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(&d2, mtp_rt->d_mtp_best_id, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
        drafts_out[1] = d2;
        return cudaSuccess;
    }

    cudaError_t mtp_sync_after_t3(
        int tok0, int d1, int d2,
        int pos, int n_emit,
        bool slot0_already_exact,
        cudaStream_t stream) const {
        if (!has_mtp40() || !mtp_graphs_ready) return cudaSuccess;
        const int toks[3] = {tok0, d1, d2};
        const int start_j = slot0_already_exact ? 1 : 0;
        for (int j = start_j; j < n_emit; ++j) {
            __nv_bfloat16* h_slot = mtp_rt->h_mtp_emb_pin + static_cast<std::size_t>(j) * 2048u;
            if (model->read_embed_row_bf16_host(toks[j], h_slot)) {
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                    mtp_rt->d_mtp_emb, h_slot,
                    2048u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            }
            mtp_rt->h_mtp_pos_pin[j] = pos + j;
            const __nv_bfloat16* h_src = (j == 0)
                                             ? mtp_rt->d_R_trunk_last
                                             : (rt->d_R_t3 + static_cast<std::size_t>(j - 1) * 8192u);
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                mtp_rt->d_mtp_h_in, h_src,
                8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                mtp_rt->d_mtp_pos, &mtp_rt->h_mtp_pos_pin[j], sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_RETURN_IF_ERROR(cudaGraphLaunch(e_mtp_kv, stream));
        }
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            mtp_rt->d_R_trunk_last,
            rt->d_R_t3 + static_cast<std::size_t>(n_emit - 1) * 8192u,
            8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        return cudaSuccess;
    }

    cudaError_t mtp_sync_after_t1(int tok0, int pos, cudaStream_t stream) const {
        if (!has_mtp40() || !mtp_graphs_ready) return cudaSuccess;
        if (rt->h_emb_hc_pin != nullptr) {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                mtp_rt->d_mtp_emb, rt->h_emb_hc_pin,
                2048u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        } else if (model->read_embed_row_bf16_host(tok0, mtp_rt->h_mtp_emb_pin)) {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                mtp_rt->d_mtp_emb, mtp_rt->h_mtp_emb_pin,
                2048u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        }
        mtp_rt->h_mtp_pos_pin[0] = pos;
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            mtp_rt->d_mtp_h_in, mtp_rt->d_R_trunk_last,
            8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            mtp_rt->d_mtp_pos, &mtp_rt->h_mtp_pos_pin[0], sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_RETURN_IF_ERROR(cudaGraphLaunch(e_mtp_kv, stream));
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            mtp_rt->d_R_trunk_last, rt->d_R_t1,
            8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        return cudaSuccess;
    }

    cudaError_t mtp_defer_append_t1(int def_idx, cudaStream_t stream) const {
        if (!has_mtp40() || def_idx < 0 || def_idx >= Q4sm120Mtp40Runtime::kMaxDeferred) return cudaSuccess;
        if (rt->h_emb_hc_pin != nullptr) {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                mtp_rt->d_def_emb + static_cast<std::size_t>(def_idx) * 2048u,
                rt->h_emb_hc_pin, 2048u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        }
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            mtp_rt->d_def_h + static_cast<std::size_t>(def_idx) * 8192u,
            rt->d_R_t1, 8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        return cudaSuccess;
    }

    cudaError_t mtp_defer_flush(int def_start_pos, int n_def, cudaStream_t stream) const {
        if (!has_mtp40() || n_def <= 0) return cudaSuccess;
        return mtp_prefill_chunk(mtp_rt->d_def_emb, mtp_rt->d_def_h, n_def, def_start_pos, stream);
    }

    // Launch 1 T=1 decode step with overlapped Layer-0 GPU || Pool8 PLE CPU + Full 40L+LM Graph.
    cudaError_t step_t1_graph(
        int tok_id,
        int pos,
        const int* all_history,
        int* out_next_tok,
        cudaStream_t stream,
        const SamplingConfig* sampling_opt = nullptr,
        int history_len = 0) const {
        if (out_next_tok == nullptr || !t1_graphs_ready) {
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return cudaErrorInvalidValue;
        }
        if (rt->h_emb_hc_pin != nullptr && model->read_embed_row_bf16_host(tok_id, rt->h_emb_hc_pin)) {
            for (int c = 1; c < 4; ++c) {
                std::memcpy(rt->h_emb_hc_pin + static_cast<std::size_t>(c) * 2048u,
                            rt->h_emb_hc_pin, 2048u * sizeof(__nv_bfloat16));
            }
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                rt->d_R_t1, rt->h_emb_hc_pin,
                8192u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        } else {
            if (!model->lookup_embed_token_to_hc(tok_id, rt->d_R_t1, stream)) {
                qwen4::set_last_cuda_error(cudaErrorUnknown);
                return cudaErrorUnknown;
            }
        }
        rt->h_pos_pin[0] = pos;
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            rt->d_pos, &rt->h_pos_pin[0], sizeof(int), cudaMemcpyHostToDevice, stream));

        const bool has_ple = (rt->engram_pool != nullptr && rt->engram_pool->is_open() && all_history != nullptr);
        if (has_ple) rt->engram_pool->prefetch_async(all_history, pos, 1);

        CUDA_RETURN_IF_ERROR(cudaGraphLaunch(e_t1_l0, stream));
        if (has_ple) CUDA_RETURN_IF_ERROR(rt->engram_pool->wait_and_h2d(rt->d_ple_emb_t1, 1, stream));
        CUDA_RETURN_IF_ERROR(cudaGraphLaunch(e_t1_l1_39, stream));

        const bool use_stochastic =
            (sampling_opt != nullptr && !sampling_opt->is_greedy() && rt->sampler_hook.has_sampler());
        if (use_stochastic) {
            const int V = model->lm_head.valid() ? static_cast<int>(model->lm_head.shape[0]) : 248320;
            const int win = std::min(history_len, std::max(0, sampling_opt->repetition_window));
            const int* recent_ptr = (all_history != nullptr && win > 0) ? (all_history + (history_len - win)) : nullptr;
            CUDA_RETURN_IF_ERROR(rt->sampler_hook.sample_t1(
                rt->sampler_hook.ctx, rt->d_logits_t3, V, *sampling_opt,
                recent_ptr, win, out_next_tok, nullptr, stream));
            return cudaSuccess;
        }

        int next_tok = 0;
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(&next_tok, rt->d_best_ids, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
        *out_next_tok = next_tok;
        return cudaSuccess;
    }

    // Launch 1 T=3 SAM/MTP Speculative Verify step + bit-exact rollback on mismatch.
    cudaError_t step_t3_spec_graph(
        int tok0, int d1, int d2,
        int pos,
        const int* temp_hist,
        int emitted[3],
        int* out_n_emit,
        cudaStream_t stream,
        const SamplingConfig* sampling_opt = nullptr,
        const float* d_draft_probs_opt = nullptr,
        int history_len = 0) const {
        if (out_n_emit == nullptr || !t3_graphs_ready) {
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return cudaErrorInvalidValue;
        }
        // 1. Snapshot 30L GDN+Conv + Layer-1 PLE Conv + 10L Indexer K tail
        qwen4::q4sm_mtp::q4sm_gdn_bank_snapshot(rt->gdn_bank, stream);
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            rt->snap_ple_conv, rt->ple_conv_state, 9u * 8192u * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
        if (rt->qsa_kv_hook.snapshot_t3 != nullptr) {
            CUDA_RETURN_IF_ERROR(rt->qsa_kv_hook.snapshot_t3(rt->qsa_kv_hook.ctx, stream));
        }

        // 2. Lookup 3 embeddings into pinned staging + upload d_pos
        const int tids[3] = {tok0, d1, d2};
        bool pin_ok = (rt->h_emb_hc_pin != nullptr);
        if (pin_ok) {
            for (int t = 0; t < 3; ++t) {
                __nv_bfloat16* dst = rt->h_emb_hc_pin + static_cast<std::size_t>(t) * 8192u;
                if (!model->read_embed_row_bf16_host(tids[t], dst)) { pin_ok = false; break; }
                for (int c = 1; c < 4; ++c) {
                    std::memcpy(dst + static_cast<std::size_t>(c) * 2048u, dst, 2048u * sizeof(__nv_bfloat16));
                }
            }
        }
        if (pin_ok) {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                rt->d_R_t3, rt->h_emb_hc_pin,
                3u * 8192u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        } else {
            if (!model->lookup_embed_batch_to_hc({tok0, d1, d2}, rt->d_R_t3, stream)) {
                qwen4::set_last_cuda_error(cudaErrorUnknown);
                return cudaErrorUnknown;
            }
        }
        rt->h_pos_pin[0] = pos;
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            rt->d_pos, &rt->h_pos_pin[0], sizeof(int), cudaMemcpyHostToDevice, stream));

        // 3. Overlap Pool8 PLE lookup for [pos, pos+1, pos+2] with Layer-0 T=3 Graph
        const bool has_ple = (rt->engram_pool != nullptr && rt->engram_pool->is_open() && temp_hist != nullptr);
        if (has_ple) rt->engram_pool->prefetch_async(temp_hist, pos, 3);

        CUDA_RETURN_IF_ERROR(cudaGraphLaunch(e_t3_l0, stream));
        if (has_ple) CUDA_RETURN_IF_ERROR(rt->engram_pool->wait_and_h2d(rt->d_ple_emb_t3, 3, stream));
        CUDA_RETURN_IF_ERROR(cudaGraphLaunch(e_t3_l1_39, stream));

        // 4. Lossless Verification (Stochastic Rejection Sampling when hooked, else exact Greedy)
        int n_emit = 1;
        const bool use_stochastic =
            (sampling_opt != nullptr && !sampling_opt->is_greedy() && rt->sampler_hook.has_verifier());
        if (use_stochastic) {
            const int V = model->lm_head.valid() ? static_cast<int>(model->lm_head.shape[0]) : 248320;
            const int drafts[2] = {d1, d2};
            const int win = std::min(history_len, std::max(0, sampling_opt->repetition_window));
            const int* recent_ptr = (temp_hist != nullptr && win > 0) ? (temp_hist + (history_len - win)) : nullptr;
            CUDA_RETURN_IF_ERROR(rt->sampler_hook.verify_t3(
                rt->sampler_hook.ctx, rt->d_logits_t3, d_draft_probs_opt, drafts, 2, V,
                *sampling_opt, recent_ptr, win, emitted, &n_emit, stream));
        } else {
            int preds[3] = {0, 0, 0};
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(preds, rt->d_best_ids, 3u * sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
            if (preds[0] != d1) {
                emitted[0] = preds[0];
                n_emit = 1;
            } else if (preds[1] != d2) {
                emitted[0] = d1;
                emitted[1] = preds[1];
                n_emit = 2;
            } else {
                emitted[0] = d1;
                emitted[1] = d2;
                emitted[2] = preds[2];
                n_emit = 3;
            }
        }

        // 5. Bit-exact Rollback when fewer than 3 tokens were accepted
        if (n_emit < 3) {
            qwen4::q4sm_mtp::q4sm_gdn_bank_rewind_and_replay_accepted(
                rt->gdn_bank, rt->t3_sc.replay_tape, n_emit, stream);
            detail::final_ple_conv_rewind_replay_kernel<<<32, 256, 0, stream>>>(
                rt->snap_ple_conv, rt->ple_convin_t3, rt->ple_conv_state, n_emit);
            CUDA_RETURN_IF_ERROR(cudaGetLastError());
            if (rt->qsa_kv_hook.rewind_t3 != nullptr) {
                CUDA_RETURN_IF_ERROR(rt->qsa_kv_hook.rewind_t3(rt->qsa_kv_hook.ctx, pos, n_emit, stream));
            }
        }
        *out_n_emit = n_emit;
        return cudaSuccess;
    }

    // -------------------------------------------------------------------------
    // Chunked Prefill Path (2x FP8 QMMA.SF MoE + W4A16/W4A4 Dense + Exact/WB GDN)
    // -------------------------------------------------------------------------
    cudaError_t run_hc_pre_prefill(
        const __nv_bfloat16* R_in,
        const qwen4::q4sm::Q4sm120TensorView& norm_w,
        const qwen4::q4sm::Q4sm120TensorView& down_inj_w,
        const qwen4::q4sm::Q4sm120TensorView& up_w,
        int T,
        bool has_inject,
        cudaStream_t stream) const {
        const float eps = model->header.rms_norm_eps;
        qwen4::q4sm::eng_detail::q4sm_hc_grouped_rmsnorm_kernel<<<dim3(T, 4, 1), 256, 0, stream>>>(
            R_in, static_cast<const float*>(norm_w.d_data), rt->hc_xn, T, eps);
        const int stride_in = static_cast<int>(down_inj_w.shape[0]);
        if (prefill_mode != PrefillMode::FP8_FAST) {
            qwen4::q4sm::gemm_nvfp4_w4a16_hc_down_silu_split(
                rt->hc_xn,
                static_cast<const std::uint8_t*>(down_inj_w.d_data),
                static_cast<const std::uint8_t*>(down_inj_w.d_scales),
                down_inj_w.tensor_scale, rt->hc_lo, has_inject ? rt->hc_inject : nullptr,
                T, stride_in, 8192, stream);
            CUDA_RETURN_IF_ERROR(linear_proj(rt->hc_lo, up_w, rt->hc_gate, T, false, stream));
            qwen4::q4sm::eng_detail::q4sm_hc_pre_gate_mean_kernel<<<dim3(8, T, 1), 256, 0, stream>>>(
                rt->hc_xn, rt->hc_gate, rt->x_branch, T);
        } else {
            CUDA_RETURN_IF_ERROR(linear_proj(rt->hc_xn, down_inj_w, rt->hc_lo_inj, T, false, stream));
            qwen4::q4sm::eng_detail::q4sm_hc_silu_split_scale_kernel<<<T, 256, 0, stream>>>(
                rt->hc_lo_inj, rt->hc_lo, has_inject ? rt->hc_inject : nullptr, T, stride_in);
            CUDA_RETURN_IF_ERROR(linear_proj(rt->hc_lo, up_w, rt->hc_gate, T, false, stream));
            qwen4::q4sm::eng_detail::q4sm_hc_pre_gate_mean_kernel<<<dim3(8, T, 1), 256, 0, stream>>>(
                rt->hc_xn, rt->hc_gate, rt->x_branch, T);
        }
        return cudaSuccess;
    }

    cudaError_t forward_layer_prefill_view(
        const qwen4::q4sm::Q4sm120LayerView& lv,
        __nv_bfloat16* R_inout,
        int T,
        int pos_offset,
        float* g_st,
        float* g_cv,
        __nv_bfloat16* k_cache,
        __nv_bfloat16* v_cache,
        int qsa_idx_for_hook,
        const int* all_history,
        cudaStream_t stream,
        float* imatrix_wht64_accum = nullptr) const {
        if (T == 1) {
            if (lv.has_ple && rt->engram_pool && rt->engram_pool->is_open() && all_history) {
                rt->engram_pool->prefetch_async(all_history, pos_offset, 1);
                CUDA_RETURN_IF_ERROR(rt->engram_pool->wait_and_h2d(rt->d_ple_emb_t1, 1, stream));
            }
            return forward_layer_t1_turbo_view(
                lv, R_inout, g_st, g_cv, k_cache, v_cache, qsa_idx_for_hook, rt->max_seq, nullptr, pos_offset,
                (lv.has_ple && rt->engram_pool && rt->engram_pool->is_open() && all_history != nullptr), stream);
        }

        const float eps   = model->header.rms_norm_eps;
        const double theta = static_cast<double>(model->header.rope_theta);
        const double neg_log_theta_step = qwen4::rope_neg_log_theta_step(theta, 64);

        // 0. Layer-1 PLE (chunked <= 512)
        if (lv.has_ple && rt->engram_pool && rt->engram_pool->is_open() && all_history != nullptr) {
            int done = 0;
            while (done < T) {
                const int cur = std::min(512, T - done);
                rt->engram_pool->prefetch_async(all_history, pos_offset + done, cur);
                CUDA_RETURN_IF_ERROR(rt->engram_pool->wait_and_h2d(rt->x_branch, cur, stream));
                CUDA_RETURN_IF_ERROR(run_ple_gpu_from_buf(
                    lv, rt->x_branch, R_inout + static_cast<std::size_t>(done) * 8192u, cur, nullptr, stream));
                done += cur;
            }
        }

        // 1. Pre-Attention HC
        CUDA_RETURN_IF_ERROR(run_hc_pre_prefill(
            R_inout, lv.hc_attn_norm, lv.hc_attn_down_inject, lv.hc_attn_up, T, true, stream));

        // 2. Sequence Mixer
        if (!lv.is_qsa) {
            CUDA_RETURN_IF_ERROR(linear_proj(rt->x_branch, lv.gdn_in_proj_qkvz, rt->gdn_qkvz, T, false, stream));
            qwen4::q4sm::gemm_bf16_to_f32_mma(
                rt->x_branch, static_cast<const __nv_bfloat16*>(lv.gdn_in_proj_ba.d_data),
                rt->router_f32, T, 64, 2048, stream);
            qwen4::q4sm::eng_detail::q4sm_gdn_beta_gate_f32_kernel<<<T, 32, 0, stream>>>(
                rt->router_f32, static_cast<const float*>(lv.gdn_ssm_a.d_data),
                static_cast<const float*>(lv.gdn_dt_bias.d_data), rt->gdn_g, rt->gdn_beta, T);
            qwen4::q4sm::eng_detail::q4sm_gdn_conv1d_silu_split_kernel<<<32, 256, 0, stream>>>(
                rt->gdn_qkvz, static_cast<const float*>(lv.gdn_conv1d.d_data), g_cv,
                rt->gdn_q, rt->gdn_k, rt->gdn_v, rt->gdn_z, T);

            if (prefill_mode != PrefillMode::FP8_FAST && T <= 128) {
                qwen4::q4sm::gdn_prefill_exact_norm_sigmoid_fused(
                    rt->gdn_q, rt->gdn_k, rt->gdn_v, rt->gdn_g, rt->gdn_beta, rt->gdn_z,
                    static_cast<const float*>(lv.gdn_norm.d_data),
                    g_st, rt->gdn_o, T, eps, qwen4::seq::kGdnL2NormEps, stream);
                CUDA_RETURN_IF_ERROR(linear_proj(rt->gdn_o, lv.gdn_out_proj, rt->y_branch, T, false, stream));
            } else {
                qwen4::seq::gdn_prefill_wb_ex(
                    rt->gdn_q, rt->gdn_k, rt->gdn_v, rt->gdn_g, rt->gdn_beta,
                    g_st, g_st, rt->gdn_o, T, 16, 32,
                    (prefill_mode == PrefillMode::FP8_FAST) ? qwen4::seq::GdnWbPrecision::Fp16CarryTf32
                                                            : qwen4::seq::GdnWbPrecision::Fp32AccExactCtrl,
                    0.0f, qwen4::seq::kGdnL2NormEps, stream);
                // Write norm+gate output into non-aliasing rt->qsa_o ([T, 4096], unused in GDN layers)
                qwen4::q4sm::eng_detail::q4sm_gdn_norm_sigmoid_gate_kernel<<<(T * 32 + 3) / 4, 128, 0, stream>>>(
                    rt->gdn_o, static_cast<const float*>(lv.gdn_norm.d_data), rt->gdn_z, rt->qsa_o, T, eps);
                CUDA_RETURN_IF_ERROR(linear_proj(rt->qsa_o, lv.gdn_out_proj, rt->y_branch, T, false, stream));
            }
        } else {
            const bool shared_q = (prefill_mode == PrefillMode::FP8_FAST && T > 4);
            if (shared_q) {
                qwen4::moe::moe_quantize_bf16_to_nvfp4(rt->x_branch, rt->act_fp4, rt->act_sc, kActScale, T, 2048, stream);
            }
            CUDA_RETURN_IF_ERROR(linear_proj(rt->x_branch, lv.qsa_q_proj, rt->qsa_q_full, T, shared_q, stream));
            CUDA_RETURN_IF_ERROR(linear_proj(rt->x_branch, lv.qsa_k_proj, rt->qsa_k_raw,  T, shared_q, stream));
            CUDA_RETURN_IF_ERROR(linear_proj(rt->x_branch, lv.qsa_v_proj, rt->qsa_v_raw,  T, shared_q, stream));

            if (qsa_idx_for_hook >= 0 && rt->qsa_kv_hook.bound()) {
                CUDA_RETURN_IF_ERROR(rt->qsa_kv_hook.append(
                    rt->qsa_kv_hook.ctx, qsa_idx_for_hook, rt->x_branch,
                    rt->qsa_q_full, rt->qsa_k_raw, rt->qsa_v_raw,
                    static_cast<const float*>(lv.qsa_q_norm.d_data),
                    static_cast<const float*>(lv.qsa_k_norm.d_data),
                    rt->qsa_q, rt->qsa_gate, T, pos_offset, nullptr, eps, theta, stream));
                CUDA_RETURN_IF_ERROR(rt->qsa_kv_hook.attend(
                    rt->qsa_kv_hook.ctx, qsa_idx_for_hook,
                    rt->qsa_q, rt->qsa_o, T, pos_offset, nullptr, /*is_prefill=*/true, stream));
            } else {
                detail::final_qsa_qkv_norm_rope_cache_dpos_kernel<<<dim3(T, 18, 1), 32, 0, stream>>>(
                    rt->qsa_q_full, rt->qsa_k_raw, rt->qsa_v_raw,
                    static_cast<const float*>(lv.qsa_q_norm.d_data),
                    static_cast<const float*>(lv.qsa_k_norm.d_data),
                    rt->qsa_q, rt->qsa_gate, k_cache, v_cache, T, pos_offset, nullptr, rt->max_seq, eps, neg_log_theta_step);

                if (pos_offset > 0 || prefill_mode == PrefillMode::BF16_EXACT) {
                    qwen4::q4sm::eng_detail::q4sm_qsa_attend_causal_cached_kernel<<<(T * 16 + 3) / 4, 128, 0, stream>>>(
                        rt->qsa_q, k_cache, v_cache, rt->qsa_o, T, pos_offset);
                } else {
                    qwen4::seq::qsa_flash_prefill_causal(
                        rt->qsa_q, k_cache, v_cache, rt->qsa_o, T, 16, 2, 256, 0.0f, stream);
                }
            }

            qwen4::q4sm::eng_detail::q4sm_qsa_apply_gate_kernel<<<(T * 4096 + 255) / 256, 256, 0, stream>>>(
                rt->qsa_o, rt->qsa_gate, T * 4096);
            CUDA_RETURN_IF_ERROR(linear_proj(rt->qsa_o, lv.qsa_o_proj, rt->y_branch, T, false, stream));
        }

        // 3. Post-Attn HC Combine
        qwen4::q4sm::eng_detail::q4sm_hc_post_combine_kernel<<<dim3(8, T, 1), 256, 0, stream>>>(
            R_inout, rt->y_branch, rt->hc_inject, T);

        // 4. Pre-MoE HC (+ optional WHT-64 imatrix diagonal collection)
        CUDA_RETURN_IF_ERROR(run_hc_pre_prefill(
            R_inout, lv.hc_ffn_norm, lv.hc_ffn_down_inject, lv.hc_ffn_up, T, true, stream));
        if (imatrix_wht64_accum != nullptr) {
            detail::final_accum_wht64_sq_kernel<<<32, 32, 0, stream>>>(rt->x_branch, T, imatrix_wht64_accum);
        }

        // 5. Router + Shared Gate Scalar
        qwen4::q4sm::gemm_bf16_to_f32_mma(
            rt->x_branch, static_cast<const __nv_bfloat16*>(lv.moe_router.d_data),
            rt->router_f32, T, 256, 2048, stream);
        ::moe_router_topk8_fused(rt->router_f32, rt->topk_ids, rt->topk_weights, T, stream);
        qwen4::q4sm::eng_detail::q4sm_shared_gate_kernel<<<T, 256, 0, stream>>>(
            rt->x_branch, static_cast<const float*>(lv.moe_shared_gate_inp.d_data), rt->shared_w, T, 2048);

        // 6. Shared Expert
        if (prefill_mode != PrefillMode::FP8_FAST) {
            qwen4::q4sm::gemm_nvfp4_w4a16_gate_up_silu_mma_bf16(
                rt->x_branch,
                static_cast<const std::uint8_t*>(lv.moe_shared_gate.d_data),
                static_cast<const std::uint8_t*>(lv.moe_shared_gate.d_scales), lv.moe_shared_gate.tensor_scale,
                static_cast<const std::uint8_t*>(lv.moe_shared_up.d_data),
                static_cast<const std::uint8_t*>(lv.moe_shared_up.d_scales), lv.moe_shared_up.tensor_scale,
                rt->shared_gate, T, 512, 2048, stream);
            CUDA_RETURN_IF_ERROR(linear_proj(rt->shared_gate, lv.moe_shared_down, rt->shared_down, T, false, stream));
        } else {
            const bool shared_q = (T > 4);
            if (shared_q) {
                qwen4::moe::moe_quantize_bf16_to_nvfp4(rt->x_branch, rt->act_fp4, rt->act_sc, kActScale, T, 2048, stream);
            }
            CUDA_RETURN_IF_ERROR(linear_proj(rt->x_branch, lv.moe_shared_gate, rt->shared_gate, T, shared_q, stream));
            CUDA_RETURN_IF_ERROR(linear_proj(rt->x_branch, lv.moe_shared_up,   rt->shared_up,   T, shared_q, stream));
            // Write SiLU*up into non-aliasing rt->qsa_k_raw ([T, 512], unused in MoE)
            qwen4::q4sm::eng_detail::q4sm_silu_mul_bf16_kernel<<<(T * 512 + 255) / 256, 256, 0, stream>>>(
                rt->shared_gate, rt->shared_up, rt->qsa_k_raw, T * 512);
            CUDA_RETURN_IF_ERROR(linear_proj(rt->qsa_k_raw, lv.moe_shared_down, rt->shared_down, T, false, stream));
        }

        // 7. 256-Expert Routed MoE: 2x FP8 QMMA.SF (HQ2/HQ3/E8P_G64) or BF16 HMMA
        const auto gw = lv.moe_routed_gate.as_hq_experts();
        const auto uw = lv.moe_routed_up.as_hq_experts();
        const auto dw = lv.moe_routed_down.as_hq_experts();
        const bool has_e8p = (gw.dtype == qwen4::fmt::Q4SM120_DTYPE_E8P_G64 ||
                              uw.dtype == qwen4::fmt::Q4SM120_DTYPE_E8P_G64 ||
                              dw.dtype == qwen4::fmt::Q4SM120_DTYPE_E8P_G64);
        if (has_e8p || prefill_mode != PrefillMode::BF16_EXACT || !rt->alloc_bf16_moe) {
            qwen4::q4sm::moe_prefill_hq_fp8_tc(
                rt->x_branch, rt->topk_ids, rt->topk_weights, gw, uw, dw,
                rt->shared_down, rt->shared_w, rt->y_branch, rt->moe_fp8_ws,
                T, 256, 8, 2048, 512, stream);
        } else {
            qwen4::q4sm::moe_prefill_hq_routed_tc(
                rt->x_branch, rt->topk_ids, rt->topk_weights, gw, uw, dw,
                rt->shared_down, rt->shared_w, rt->y_branch, rt->moe_bf16_ws,
                T, 256, 8, 2048, 512, stream);
        }

        // 8. Post-MoE HC Combine
        qwen4::q4sm::eng_detail::q4sm_hc_post_combine_kernel<<<dim3(8, T, 1), 256, 0, stream>>>(
            R_inout, rt->y_branch, rt->hc_inject, T);
        return cudaGetLastError();
    }

    cudaError_t forward_layer_prefill(
        int il,
        __nv_bfloat16* R_inout,
        int T,
        int pos_offset,
        int gdn_idx,
        int qsa_idx,
        const int* all_history,
        cudaStream_t stream,
        float* imatrix_wht64_accum = nullptr) const {
        const auto& lv = model->layers[il];
        float* g_st = !lv.is_qsa ? (rt->gdn_states + static_cast<std::size_t>(gdn_idx) * (32u * 128u * 128u)) : nullptr;
        float* g_cv = !lv.is_qsa ? (rt->gdn_conv_states + static_cast<std::size_t>(gdn_idx) * (3u * 8192u)) : nullptr;
        const std::size_t kv_stride = static_cast<std::size_t>(rt->max_seq) * 512u;
        __nv_bfloat16* k_cache = (lv.is_qsa && rt->qsa_k_cache != nullptr)
                                     ? (rt->qsa_k_cache + static_cast<std::size_t>(qsa_idx) * kv_stride)
                                     : nullptr;
        __nv_bfloat16* v_cache = (lv.is_qsa && rt->qsa_v_cache != nullptr)
                                     ? (rt->qsa_v_cache + static_cast<std::size_t>(qsa_idx) * kv_stride)
                                     : nullptr;
        return forward_layer_prefill_view(
            lv, R_inout, T, pos_offset, g_st, g_cv, k_cache, v_cache, lv.is_qsa ? qsa_idx : -1,
            all_history, stream, imatrix_wht64_accum);
    }

    cudaError_t forward_layers_prefill(
        __nv_bfloat16* R_inout, int T, int pos_offset, const int* all_history, cudaStream_t stream,
        float* imatrix_wht64_all_layers = nullptr) const {
        const int L = static_cast<int>(model->layers.size());
        int gi = 0, qi = 0;
        for (int il = 0; il < L; ++il) {
            float* im_ptr = (imatrix_wht64_all_layers != nullptr)
                                ? (imatrix_wht64_all_layers + static_cast<std::size_t>(il) * 2048u)
                                : nullptr;
            CUDA_RETURN_IF_ERROR(forward_layer_prefill(il, R_inout, T, pos_offset, gi, qi, all_history, stream, im_ptr));
            if (model->layers[il].is_qsa) ++qi; else ++gi;
        }
        return cudaSuccess;
    }
};

}  // namespace qwen4::q4sm_final
