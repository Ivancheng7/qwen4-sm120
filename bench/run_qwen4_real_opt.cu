#include "qwen4_real_decode_opt.cuh"
#include "qwen4_real_prefill_opt.cuh"
#include "qwen4_real_loader.cuh"
#include "gdn_prefill_wb.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/sequence.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace qwen4::real;
using namespace qwen4::real::opt;

namespace {

static std::pair<double, double> read_proc_rss_hwm_mib() {
    double rss_mib = 0.0, hwm_mib = 0.0;
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            rss_mib = kb / 1024.0;
        } else if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            hwm_mib = kb / 1024.0;
        }
    }
    return {rss_mib, hwm_mib};
}

struct OptRuntimeArena {
    static constexpr int kMaxSeq   = 2560;
    static constexpr int kMaxBatch = 512;
    static constexpr int kNumGdn   = 30;
    static constexpr int kNumQsa   = 10;

    void* d_base = nullptr;
    std::size_t total_bytes = 0;

    // Persistent states
    float* gdn_states[kNumGdn]          = {};  // [32, 128, 128] FP32
    float* gdn_conv_states[kNumGdn]     = {};  // [3, 8192] FP32
    float* ple_conv_state               = nullptr;  // [9, 8192] FP32
    __nv_bfloat16* qsa_k_cache[kNumQsa] = {};  // [kMaxSeq, 2, 256] BF16
    __nv_bfloat16* qsa_v_cache[kNumQsa] = {};  // [kMaxSeq, 2, 256] BF16

    // Per-step activations (up to kMaxBatch)
    float* res_hc       = nullptr;  // [B, 8192]
    float* xn           = nullptr;  // [B, 8192]
    float* lo_inj       = nullptr;  // [B, 260]
    float* lo           = nullptr;  // [B, 256]
    float* inject       = nullptr;  // [B, 4]
    float* hc_gate      = nullptr;  // [B, 8192]
    float* mixed        = nullptr;  // [B, 2048]
    float* block_out    = nullptr;  // [B, 2048]

    // Q8_1 quantized decode activation buffers (tiny! < 20 KiB total)
    BlockQ8_1* xn_q8       = nullptr;  // [256] (8192 dims)
    BlockQ8_1* lo_q8       = nullptr;  // [8]   (256 dims)
    BlockQ8_1* mixed_q8    = nullptr;  // [64]  (2048 dims)
    BlockQ8_1* seq_out_q8  = nullptr;  // [128] (4096 dims)
    BlockQ8_1* moe_inter_q8 = nullptr; // [9*16] (5760 B)

    // PLE scratch
    float* ple_emb      = nullptr;  // [B, 2048]
    float* ple_key      = nullptr;  // [B, 8192]
    float* ple_val      = nullptr;  // [B, 2048]
    float* ple_gated    = nullptr;  // [B, 8192]
    float* ple_convin   = nullptr;  // [B, 8192]

    // GDN scratch
    float* qkvz         = nullptr;  // [B, 12288]
    float* ba           = nullptr;  // [B, 64]
    float* gdn_g        = nullptr;  // [B, 32]
    float* gdn_beta     = nullptr;  // [B, 32]
    float* gdn_z        = nullptr;  // [B, 4096]
    float* gdn_normed   = nullptr;  // [B, 4096]
    __nv_bfloat16* q32  = nullptr;  // [B, 4096]
    __nv_bfloat16* k32  = nullptr;  // [B, 4096]
    __nv_bfloat16* v32  = nullptr;  // [B, 4096]
    __nv_bfloat16* gdn_o = nullptr; // [B, 4096]

    // QSA scratch
    float* qsa_q_full   = nullptr;  // [B, 8192]
    float* qsa_k_raw    = nullptr;  // [B, 512]
    float* qsa_v_raw    = nullptr;  // [B, 512]
    float* qsa_q        = nullptr;  // [B, 4096]
    float* qsa_gate     = nullptr;  // [B, 4096]
    float* qsa_out      = nullptr;  // [B, 4096]

    // MoE scratch
    float* router_logits = nullptr;  // [B, 256]
    int*   topk_ids      = nullptr;  // [B, 8]
    float* topk_weights  = nullptr;  // [B, 8]
    float* shexp_gate    = nullptr;  // [B]

    // LM Head + fused argmax scratch + dynamic pos
    float* logits        = nullptr;  // [248320] (for prefill / debug)
    float* lm_part_vals  = nullptr;  // [2048]
    int*   lm_part_ids   = nullptr;  // [2048]
    int*   d_next_tok    = nullptr;  // [1]
    float* d_next_val    = nullptr;  // [1]
    int*   d_pos         = nullptr;  // [1]

    // Track A Tensor Core Prefill scratch (21.04 MiB @ kMaxBatch=512, replaces old 68 MiB tc_w/x/y!)
    PrefillOptScratch prefill_scratch;

    void allocate() {
        std::size_t off = 0;
        auto reserve = [&](std::size_t bytes) -> std::size_t {
            off = align_up_sz(off, 256u);
            const std::size_t cur = off;
            off += bytes;
            return cur;
        };

        std::size_t gdn_s_off[kNumGdn], gdn_c_off[kNumGdn];
        for (int i = 0; i < kNumGdn; ++i) {
            gdn_s_off[i] = reserve(32u * 128u * 128u * sizeof(float));
            gdn_c_off[i] = reserve(3u * 8192u * sizeof(float));
        }
        const std::size_t ple_c_off = reserve(9u * 8192u * sizeof(float));

        std::size_t qsa_k_off[kNumQsa], qsa_v_off[kNumQsa];
        for (int i = 0; i < kNumQsa; ++i) {
            qsa_k_off[i] = reserve(static_cast<std::size_t>(kMaxSeq) * 2u * 256u * sizeof(__nv_bfloat16));
            qsa_v_off[i] = reserve(static_cast<std::size_t>(kMaxSeq) * 2u * 256u * sizeof(__nv_bfloat16));
        }

        const std::size_t B = kMaxBatch;
        const std::size_t o_res_hc      = reserve(B * 8192u * sizeof(float));
        const std::size_t o_xn          = reserve(B * 8192u * sizeof(float));
        const std::size_t o_lo_inj      = reserve(B * 260u * sizeof(float));
        const std::size_t o_lo          = reserve(B * 256u * sizeof(float));
        const std::size_t o_inject      = reserve(B * 4u * sizeof(float));
        const std::size_t o_hc_gate     = reserve(B * 8192u * sizeof(float));
        const std::size_t o_mixed       = reserve(B * 2048u * sizeof(float));
        const std::size_t o_block_out   = reserve(B * 2048u * sizeof(float));

        const std::size_t o_xn_q8       = reserve(256u * sizeof(BlockQ8_1));
        const std::size_t o_lo_q8       = reserve(8u * sizeof(BlockQ8_1));
        const std::size_t o_mixed_q8    = reserve(64u * sizeof(BlockQ8_1));
        const std::size_t o_seq_out_q8  = reserve(128u * sizeof(BlockQ8_1));
        const std::size_t o_moe_int_q8  = reserve(9u * 16u * sizeof(BlockQ8_1));

        const std::size_t o_ple_emb     = reserve(B * 2048u * sizeof(float));
        const std::size_t o_ple_key     = reserve(B * 8192u * sizeof(float));
        const std::size_t o_ple_val     = reserve(B * 2048u * sizeof(float));
        const std::size_t o_ple_gated   = reserve(B * 8192u * sizeof(float));
        const std::size_t o_ple_convin  = reserve(B * 8192u * sizeof(float));

        const std::size_t o_qkvz        = reserve(B * 12288u * sizeof(float));
        const std::size_t o_ba          = reserve(B * 64u * sizeof(float));
        const std::size_t o_gdn_g       = reserve(B * 32u * sizeof(float));
        const std::size_t o_gdn_beta    = reserve(B * 32u * sizeof(float));
        const std::size_t o_gdn_z       = reserve(B * 4096u * sizeof(float));
        const std::size_t o_gdn_normed  = reserve(B * 4096u * sizeof(float));
        const std::size_t o_q32         = reserve(B * 4096u * sizeof(__nv_bfloat16));
        const std::size_t o_k32         = reserve(B * 4096u * sizeof(__nv_bfloat16));
        const std::size_t o_v32         = reserve(B * 4096u * sizeof(__nv_bfloat16));
        const std::size_t o_gdn_o       = reserve(B * 4096u * sizeof(__nv_bfloat16));

        const std::size_t o_qsa_qfull   = reserve(B * 8192u * sizeof(float));
        const std::size_t o_qsa_kraw    = reserve(B * 512u * sizeof(float));
        const std::size_t o_qsa_vraw    = reserve(B * 512u * sizeof(float));
        const std::size_t o_qsa_q       = reserve(B * 4096u * sizeof(float));
        const std::size_t o_qsa_gate    = reserve(B * 4096u * sizeof(float));
        const std::size_t o_qsa_out     = reserve(B * 4096u * sizeof(float));

        const std::size_t o_rlogits     = reserve(B * 256u * sizeof(float));
        const std::size_t o_topk_ids    = reserve(B * 8u * sizeof(int));
        const std::size_t o_topk_w      = reserve(B * 8u * sizeof(float));
        const std::size_t o_shexp_g     = reserve(B * sizeof(float));

        const std::size_t o_logits      = reserve(Qwen4RealModel::kVocabSize * sizeof(float));
        const std::size_t o_lm_pv       = reserve(2048u * sizeof(float));
        const std::size_t o_lm_pi       = reserve(2048u * sizeof(int));
        const std::size_t o_next_tok    = reserve(sizeof(int));
        const std::size_t o_next_val    = reserve(sizeof(float));
        const std::size_t o_pos         = reserve(sizeof(int));

        const std::size_t pf_bytes      = PrefillOptScratch::required_bytes(kMaxBatch);
        const std::size_t o_pf_scratch  = reserve(pf_bytes);

        total_bytes = align_up_sz(off, 256u);
        CUDA_CHECK(cudaMalloc(&d_base, total_bytes));
        CUDA_CHECK(cudaMemset(d_base, 0, total_bytes));

        auto* base = static_cast<std::uint8_t*>(d_base);
        for (int i = 0; i < kNumGdn; ++i) {
            gdn_states[i]      = reinterpret_cast<float*>(base + gdn_s_off[i]);
            gdn_conv_states[i] = reinterpret_cast<float*>(base + gdn_c_off[i]);
        }
        ple_conv_state = reinterpret_cast<float*>(base + ple_c_off);
        for (int i = 0; i < kNumQsa; ++i) {
            qsa_k_cache[i] = reinterpret_cast<__nv_bfloat16*>(base + qsa_k_off[i]);
            qsa_v_cache[i] = reinterpret_cast<__nv_bfloat16*>(base + qsa_v_off[i]);
        }

        res_hc        = reinterpret_cast<float*>(base + o_res_hc);
        xn            = reinterpret_cast<float*>(base + o_xn);
        lo_inj        = reinterpret_cast<float*>(base + o_lo_inj);
        lo            = reinterpret_cast<float*>(base + o_lo);
        inject        = reinterpret_cast<float*>(base + o_inject);
        hc_gate       = reinterpret_cast<float*>(base + o_hc_gate);
        mixed         = reinterpret_cast<float*>(base + o_mixed);
        block_out     = reinterpret_cast<float*>(base + o_block_out);

        xn_q8         = reinterpret_cast<BlockQ8_1*>(base + o_xn_q8);
        lo_q8         = reinterpret_cast<BlockQ8_1*>(base + o_lo_q8);
        mixed_q8      = reinterpret_cast<BlockQ8_1*>(base + o_mixed_q8);
        seq_out_q8    = reinterpret_cast<BlockQ8_1*>(base + o_seq_out_q8);
        moe_inter_q8  = reinterpret_cast<BlockQ8_1*>(base + o_moe_int_q8);

        ple_emb       = reinterpret_cast<float*>(base + o_ple_emb);
        ple_key       = reinterpret_cast<float*>(base + o_ple_key);
        ple_val       = reinterpret_cast<float*>(base + o_ple_val);
        ple_gated     = reinterpret_cast<float*>(base + o_ple_gated);
        ple_convin    = reinterpret_cast<float*>(base + o_ple_convin);

        qkvz          = reinterpret_cast<float*>(base + o_qkvz);
        ba            = reinterpret_cast<float*>(base + o_ba);
        gdn_g         = reinterpret_cast<float*>(base + o_gdn_g);
        gdn_beta      = reinterpret_cast<float*>(base + o_gdn_beta);
        gdn_z         = reinterpret_cast<float*>(base + o_gdn_z);
        gdn_normed    = reinterpret_cast<float*>(base + o_gdn_normed);
        q32           = reinterpret_cast<__nv_bfloat16*>(base + o_q32);
        k32           = reinterpret_cast<__nv_bfloat16*>(base + o_k32);
        v32           = reinterpret_cast<__nv_bfloat16*>(base + o_v32);
        gdn_o         = reinterpret_cast<__nv_bfloat16*>(base + o_gdn_o);

        qsa_q_full    = reinterpret_cast<float*>(base + o_qsa_qfull);
        qsa_k_raw     = reinterpret_cast<float*>(base + o_qsa_kraw);
        qsa_v_raw     = reinterpret_cast<float*>(base + o_qsa_vraw);
        qsa_q         = reinterpret_cast<float*>(base + o_qsa_q);
        qsa_gate      = reinterpret_cast<float*>(base + o_qsa_gate);
        qsa_out       = reinterpret_cast<float*>(base + o_qsa_out);

        router_logits = reinterpret_cast<float*>(base + o_rlogits);
        topk_ids      = reinterpret_cast<int*>(base + o_topk_ids);
        topk_weights  = reinterpret_cast<float*>(base + o_topk_w);
        shexp_gate    = reinterpret_cast<float*>(base + o_shexp_g);

        logits        = reinterpret_cast<float*>(base + o_logits);
        lm_part_vals  = reinterpret_cast<float*>(base + o_lm_pv);
        lm_part_ids   = reinterpret_cast<int*>(base + o_lm_pi);
        d_next_tok    = reinterpret_cast<int*>(base + o_next_tok);
        d_next_val    = reinterpret_cast<float*>(base + o_next_val);
        d_pos         = reinterpret_cast<int*>(base + o_pos);

        prefill_scratch.bind(base + o_pf_scratch, pf_bytes, kMaxBatch);
    }

    void reset_states(cudaStream_t stream = 0) {
        for (int i = 0; i < kNumGdn; ++i) {
            CUDA_CHECK(cudaMemsetAsync(gdn_states[i], 0, 32u * 128u * 128u * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(gdn_conv_states[i], 0, 3u * 8192u * sizeof(float), stream));
        }
        CUDA_CHECK(cudaMemsetAsync(ple_conv_state, 0, 9u * 8192u * sizeof(float), stream));
        for (int i = 0; i < kNumQsa; ++i) {
            CUDA_CHECK(cudaMemsetAsync(qsa_k_cache[i], 0,
                                       static_cast<std::size_t>(kMaxSeq) * 2u * 256u * sizeof(__nv_bfloat16), stream));
            CUDA_CHECK(cudaMemsetAsync(qsa_v_cache[i], 0,
                                       static_cast<std::size_t>(kMaxSeq) * 2u * 256u * sizeof(__nv_bfloat16), stream));
        }
    }

    void free_all() {
        if (d_base) { cudaFree(d_base); d_base = nullptr; }
    }
};

// Enqueue layers [layer_begin, layer_end) using our super-fused Q8_1 + DP4A decode kernels!
static void enqueue_opt_decode_layers(
    const Qwen4RealModel& model,
    OptRuntimeArena& rt,
    int layer_begin,
    int layer_end,
    bool include_lm_head,
    cudaStream_t stream) {
    int gdn_idx = 0;
    int qsa_idx = 0;
    for (int i = 0; i < layer_begin; ++i) {
        if (model.layers[i].is_linear) ++gdn_idx; else ++qsa_idx;
    }

    for (int il = layer_begin; il < layer_end; ++il) {
        const Qwen4RealLayerWeights& L = model.layers[il];

        // PLE / Engram (Layer 1)
        if (L.has_ple && L.ple_key.valid()) {
            opt_decode_linear_q8(nullptr, rt.ple_emb, L.ple_key,   rt.ple_key, stream);
            opt_decode_linear_q8(nullptr, rt.ple_emb, L.ple_value, rt.ple_val, stream);
            real_ple_gate_and_norm(
                rt.ple_key, rt.ple_val, rt.res_hc,
                static_cast<const float*>(L.ple_norm_key.d_ptr),
                static_cast<const float*>(L.ple_norm_query.d_ptr),
                static_cast<const float*>(L.ple_norm_conv.d_ptr),
                rt.ple_gated, rt.ple_convin, 1, model.rms_norm_eps, stream);
            real_ple_dilated_conv_add(
                rt.ple_convin, rt.ple_gated,
                static_cast<const __half*>(L.ple_conv1d.d_ptr),
                rt.ple_conv_state, rt.res_hc, 1, stream);
        }

        // Attention HC Pre-Mix (all Q8_1 quantizations + hc_up+gate+mean fused!)
        opt_hc_grouped_rmsnorm_q8(rt.res_hc, static_cast<const float*>(L.hc_attn_norm.d_ptr),
                                  rt.xn, rt.xn_q8, model.rms_norm_eps, stream);
        opt_decode_linear_q8(rt.xn_q8, rt.xn, L.hc_attn_down_inject, rt.lo_inj, stream);
        opt_hc_silu_split_scale_q8(rt.lo_inj, rt.lo_q8, rt.inject, stream);
        opt_hc_up_gate_mean_q8(rt.lo_q8, rt.xn, L.hc_attn_up, rt.mixed, rt.mixed_q8, rt.hc_gate, stream);

        // Sequence Mixer (GDN or QSA) + Fused HC Post-Combine!
        if (L.is_linear) {
            opt_decode_linear_q8(rt.mixed_q8, rt.mixed, L.attn_qkv_gate, rt.qkvz, stream);
            opt_decode_linear_q8(rt.mixed_q8, rt.mixed, L.ssm_beta_alpha, rt.ba, stream);
            real_gdn_conv1d_silu_split(
                rt.qkvz,
                static_cast<const float*>(L.ssm_conv1d.d_ptr),
                rt.gdn_conv_states[gdn_idx],
                rt.q32, rt.k32, rt.v32, rt.gdn_z, 1, stream);
            real_gdn_beta_gate(
                rt.ba,
                static_cast<const float*>(L.ssm_a.d_ptr),
                static_cast<const float*>(L.ssm_dt.d_ptr),
                rt.gdn_g, rt.gdn_beta, 1, stream);
            qwen4::seq::gdn_decode_precomputed_gate(
                rt.q32, rt.k32, rt.v32, rt.gdn_g, rt.gdn_beta,
                rt.gdn_states[gdn_idx], rt.gdn_states[gdn_idx],
                rt.gdn_o, 1, 32, 32, true, 0.0f, model.rms_norm_eps, stream);
            opt_gdn_norm_sigmoid_gate_q8(
                rt.gdn_o,
                static_cast<const float*>(L.ssm_norm.d_ptr),
                rt.gdn_z, rt.seq_out_q8, model.rms_norm_eps, stream);
            opt_decode_linear_q8_hc_post(rt.seq_out_q8, nullptr, L.ssm_out, rt.inject, rt.res_hc, rt.block_out, stream);
            ++gdn_idx;
        } else {
            opt_decode_linear_q8(rt.mixed_q8, rt.mixed, L.attn_q, rt.qsa_q_full, stream);
            opt_decode_linear_q8(rt.mixed_q8, rt.mixed, L.attn_k, rt.qsa_k_raw,  stream);
            opt_decode_linear_q8(rt.mixed_q8, rt.mixed, L.attn_v, rt.qsa_v_raw,  stream);
            real_qsa_qkv_norm_rope_cache(
                rt.qsa_q_full, rt.qsa_k_raw, rt.qsa_v_raw,
                static_cast<const float*>(L.attn_q_norm.d_ptr),
                static_cast<const float*>(L.attn_k_norm.d_ptr),
                rt.qsa_q, rt.qsa_gate,
                rt.qsa_k_cache[qsa_idx], rt.qsa_v_cache[qsa_idx],
                1, 0, rt.d_pos, model.rms_norm_eps, model.rope_theta, stream);
            opt_qsa_attend_gate_q8(
                rt.qsa_q, rt.qsa_k_cache[qsa_idx], rt.qsa_v_cache[qsa_idx],
                rt.qsa_gate, rt.seq_out_q8, rt.d_pos, stream);
            opt_decode_linear_q8_hc_post(rt.seq_out_q8, nullptr, L.attn_output, rt.inject, rt.res_hc, rt.block_out, stream);
            ++qsa_idx;
        }

        // MoE FFN HC Pre-Mix
        opt_hc_grouped_rmsnorm_q8(rt.res_hc, static_cast<const float*>(L.hc_ffn_norm.d_ptr),
                                  rt.xn, rt.xn_q8, model.rms_norm_eps, stream);
        opt_decode_linear_q8(rt.xn_q8, rt.xn, L.hc_ffn_down_inject, rt.lo_inj, stream);
        opt_hc_silu_split_scale_q8(rt.lo_inj, rt.lo_q8, rt.inject, stream);
        opt_hc_up_gate_mean_q8(rt.lo_q8, rt.xn, L.hc_ffn_up, rt.mixed, rt.mixed_q8, rt.hc_gate, stream);

        // MoE Router + Fused Shexp Gate + Fused 2-Launch DP4A 8+1 Experts + Fused HC Post-Combine!
        opt_decode_linear_q8(rt.mixed_q8, rt.mixed, L.ffn_gate_inp, rt.router_logits, stream);
        opt_moe_router_topk8(rt.router_logits, rt.mixed,
                             static_cast<const float*>(L.ffn_gate_inp_shexp.d_ptr),
                             rt.topk_ids, rt.topk_weights, rt.shexp_gate, stream);
        opt_moe_decode_fused_hc(
            rt.mixed_q8, nullptr, rt.topk_ids, rt.topk_weights,
            L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
            L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
            nullptr,
            rt.moe_inter_q8, rt.shexp_gate, rt.inject, rt.res_hc, stream);
    }

    if (include_lm_head) {
        opt_hc_grouped_rmsnorm_q8(rt.res_hc, static_cast<const float*>(model.output_hc_norm.d_ptr),
                                  rt.xn, rt.xn_q8, model.rms_norm_eps, stream);
        opt_decode_linear_q8(rt.xn_q8, rt.xn, model.output_hc_down, rt.lo_inj, stream);
        opt_hc_silu_split_scale_q8(rt.lo_inj, rt.lo_q8, nullptr, stream);
        opt_hc_up_gate_mean_q8(rt.lo_q8, rt.xn, model.output_hc_up, rt.mixed, rt.mixed_q8, rt.hc_gate, stream);

        // Fused 248,320-vocab Q6_K LM Head + 2-Stage Argmax!
        opt_lm_head_argmax_q6_k(
            rt.mixed_q8, model.output_weight,
            rt.lm_part_vals, rt.lm_part_ids,
            rt.d_next_tok, rt.d_next_val, stream);
    }
}

// Teacher-forcing golden dump accumulator (zero extra GPU VRAM, < 3 MiB Host RAM!)
struct GoldenDumpState {
    static constexpr int kTopK = 64;
    int n_total = 0;  // total prompt tokens
    int n_eval  = 0;  // n_total - 1
    std::vector<std::int32_t> target_ids;      // [n_eval]
    std::vector<std::int32_t> router_top8;     // [40, n_eval, 8] (exact [L, T, 8] layout!)
    std::vector<std::int32_t> top64_ids;       // [n_eval, 64]
    std::vector<float>        top64_logits;    // [n_eval, 64]
    std::vector<float>        target_logprobs; // [n_eval]
    std::vector<float>        logsumexp;       // [n_eval]
    std::vector<float>        h_logits;        // [vocab] (reused per position)
    std::vector<std::uint16_t> h_logits_f16;   // [vocab] (streamed to disk)
    std::ofstream             logits_ofs;
    double nll_sum = 0.0;
    int top1_hits  = 0;

    static std::uint16_t f32_to_f16(float v) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        const std::uint32_t sign = (bits >> 16) & 0x8000u;
        const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
        std::uint32_t mant = bits & 0x007FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return static_cast<std::uint16_t>(sign);
            mant = (mant | 0x00800000u) >> (1 - exp);
            return static_cast<std::uint16_t>(sign | ((mant + 0x00001000u) >> 13));
        }
        if (exp >= 31) {
            if (((bits >> 23) & 0xFFu) == 0xFFu && mant != 0) {
                return static_cast<std::uint16_t>(sign | 0x7E00u);  // NaN
            }
            return static_cast<std::uint16_t>(sign | 0x7C00u);      // Inf
        }
        const std::uint32_t round_bit = (mant & 0x00001FFFu);
        std::uint32_t h = sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13);
        if (round_bit > 0x00001000u || (round_bit == 0x00001000u && (h & 1u))) {
            ++h;
        }
        return static_cast<std::uint16_t>(h);
    }

    void init(int total_tokens, const std::string& out_dir) {
        n_total = total_tokens;
        n_eval  = std::max(0, total_tokens - 1);
        target_ids.assign(static_cast<std::size_t>(n_eval), 0);
        router_top8.assign(static_cast<std::size_t>(Qwen4RealModel::kNumLayers) * n_eval * 8u, 0);
        top64_ids.assign(static_cast<std::size_t>(n_eval) * kTopK, 0);
        top64_logits.assign(static_cast<std::size_t>(n_eval) * kTopK, 0.0f);
        target_logprobs.assign(static_cast<std::size_t>(n_eval), 0.0f);
        logsumexp.assign(static_cast<std::size_t>(n_eval), 0.0f);
        h_logits.resize(Qwen4RealModel::kVocabSize);
        h_logits_f16.resize(Qwen4RealModel::kVocabSize);
        std::filesystem::create_directories(out_dir);
        logits_ofs.open(out_dir + "/logits_f16.bin", std::ios::binary | std::ios::trunc);
        nll_sum = 0.0;
        top1_hits = 0;
    }
};

// Prefill forward pass (Track A Tensor Core dense + grouped TC MoE)
static int forward_prefill_chunk(
    const Qwen4RealModel& model,
    OptRuntimeArena& rt,
    const std::vector<std::int32_t>& history_tokens,
    int pos_offset,
    int T,
    bool compute_logits,
    cudaStream_t stream,
    GoldenDumpState* golden = nullptr) {
    static std::vector<float> h_res_hc;
    static std::vector<float> h_ple_emb;
    h_res_hc.resize(static_cast<std::size_t>(T) * 8192u);
    h_ple_emb.resize(static_cast<std::size_t>(T) * 2048u);

    float emb_tmp[2048];
    for (int t = 0; t < T; ++t) {
        model.lookup_token_embd_cpu(history_tokens[pos_offset + t], emb_tmp);
        for (int c = 0; c < 4; ++c) {
            std::memcpy(h_res_hc.data() + (static_cast<std::size_t>(t) * 4 + c) * 2048u,
                        emb_tmp, sizeof(emb_tmp));
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(rt.res_hc, h_res_hc.data(),
                               sizeof(float) * static_cast<std::size_t>(T) * 8192u,
                               cudaMemcpyHostToDevice, stream));

    auto lin = [&](const float* x, const GgufTensorView& w, float* y, int M) {
        real_linear_prefill_opt(x, w, y, M, stream);
    };

    int gdn_idx = 0, qsa_idx = 0;
    for (int il = 0; il < Qwen4RealModel::kNumLayers; ++il) {
        const Qwen4RealLayerWeights& L = model.layers[il];
        if (L.has_ple && L.ple_key.valid()) {
            for (int t = 0; t < T; ++t) {
                model.lookup_ple_embd_f32_cpu(history_tokens.data(), pos_offset + t,
                                              h_ple_emb.data() + static_cast<std::size_t>(t) * 2048u);
            }
            CUDA_CHECK(cudaMemcpyAsync(rt.ple_emb, h_ple_emb.data(),
                                       sizeof(float) * static_cast<std::size_t>(T) * 2048u,
                                       cudaMemcpyHostToDevice, stream));
            lin(rt.ple_emb, L.ple_key,   rt.ple_key, T);
            lin(rt.ple_emb, L.ple_value, rt.ple_val, T);
            real_ple_gate_and_norm(
                rt.ple_key, rt.ple_val, rt.res_hc,
                static_cast<const float*>(L.ple_norm_key.d_ptr),
                static_cast<const float*>(L.ple_norm_query.d_ptr),
                static_cast<const float*>(L.ple_norm_conv.d_ptr),
                rt.ple_gated, rt.ple_convin, T, model.rms_norm_eps, stream);
            real_ple_dilated_conv_add(
                rt.ple_convin, rt.ple_gated,
                static_cast<const __half*>(L.ple_conv1d.d_ptr),
                rt.ple_conv_state, rt.res_hc, T, stream);
        }

        real_hc_grouped_rmsnorm(rt.res_hc, static_cast<const float*>(L.hc_attn_norm.d_ptr),
                                rt.xn, T, model.rms_norm_eps, stream);
        lin(rt.xn, L.hc_attn_down_inject, rt.lo_inj, T);
        real_hc_silu_split_scale(rt.lo_inj, rt.lo, rt.inject, T, 260, stream);
        lin(rt.lo, L.hc_attn_up, rt.hc_gate, T);
        real_hc_pre_gate_mean(rt.xn, rt.hc_gate, rt.mixed, T, stream);

        if (L.is_linear) {
            lin(rt.mixed, L.attn_qkv_gate, rt.qkvz, T);
            lin(rt.mixed, L.ssm_beta_alpha, rt.ba, T);
            real_gdn_conv1d_silu_split(
                rt.qkvz, static_cast<const float*>(L.ssm_conv1d.d_ptr),
                rt.gdn_conv_states[gdn_idx], rt.q32, rt.k32, rt.v32, rt.gdn_z, T, stream);
            real_gdn_beta_gate(
                rt.ba, static_cast<const float*>(L.ssm_a.d_ptr),
                static_cast<const float*>(L.ssm_dt.d_ptr), rt.gdn_g, rt.gdn_beta, T, stream);
            if (T > 1) {
                qwen4::seq::gdn_prefill_wb(
                    rt.q32, rt.k32, rt.v32, rt.gdn_g, rt.gdn_beta,
                    rt.gdn_states[gdn_idx], rt.gdn_states[gdn_idx],
                    rt.gdn_o, T, 32, 32, 0.0f, model.rms_norm_eps, stream);
            } else {
                qwen4::seq::gdn_decode_precomputed_gate(
                    rt.q32, rt.k32, rt.v32, rt.gdn_g, rt.gdn_beta,
                    rt.gdn_states[gdn_idx], rt.gdn_states[gdn_idx],
                    rt.gdn_o, 1, 32, 32, true, 0.0f, model.rms_norm_eps, stream);
            }
            real_gdn_norm_sigmoid_gate(
                rt.gdn_o, static_cast<const float*>(L.ssm_norm.d_ptr),
                rt.gdn_z, rt.gdn_normed, T, model.rms_norm_eps, stream);
            lin(rt.gdn_normed, L.ssm_out, rt.block_out, T);
            ++gdn_idx;
        } else {
            lin(rt.mixed, L.attn_q, rt.qsa_q_full, T);
            lin(rt.mixed, L.attn_k, rt.qsa_k_raw,  T);
            lin(rt.mixed, L.attn_v, rt.qsa_v_raw,  T);
            real_qsa_qkv_norm_rope_cache(
                rt.qsa_q_full, rt.qsa_k_raw, rt.qsa_v_raw,
                static_cast<const float*>(L.attn_q_norm.d_ptr),
                static_cast<const float*>(L.attn_k_norm.d_ptr),
                rt.qsa_q, rt.qsa_gate, rt.qsa_k_cache[qsa_idx], rt.qsa_v_cache[qsa_idx],
                T, pos_offset, nullptr, model.rms_norm_eps, model.rope_theta, stream);
            real_qsa_attend_and_gate(
                rt.qsa_q, rt.qsa_k_cache[qsa_idx], rt.qsa_v_cache[qsa_idx],
                rt.qsa_gate, rt.qsa_out, T, pos_offset, nullptr, stream);
            lin(rt.qsa_out, L.attn_output, rt.block_out, T);
            ++qsa_idx;
        }
        real_hc_post_combine(rt.res_hc, rt.block_out, rt.inject, T, stream);

        real_hc_grouped_rmsnorm(rt.res_hc, static_cast<const float*>(L.hc_ffn_norm.d_ptr),
                                rt.xn, T, model.rms_norm_eps, stream);
        lin(rt.xn, L.hc_ffn_down_inject, rt.lo_inj, T);
        real_hc_silu_split_scale(rt.lo_inj, rt.lo, rt.inject, T, 260, stream);
        lin(rt.lo, L.hc_ffn_up, rt.hc_gate, T);
        real_hc_pre_gate_mean(rt.xn, rt.hc_gate, rt.mixed, T, stream);

        lin(rt.mixed, L.ffn_gate_inp, rt.router_logits, T);
        real_moe_router_topk8(rt.router_logits, rt.topk_ids, rt.topk_weights, T, stream);
        if (golden != nullptr) {
            const int valid_t = std::min(T, golden->n_eval - pos_offset);
            if (valid_t > 0) {
                std::int32_t* dst = golden->router_top8.data() +
                    (static_cast<std::size_t>(il) * static_cast<std::size_t>(golden->n_eval) +
                     static_cast<std::size_t>(pos_offset)) * 8u;
                CUDA_CHECK(cudaMemcpyAsync(dst, rt.topk_ids,
                                           sizeof(std::int32_t) * static_cast<std::size_t>(valid_t) * 8u,
                                           cudaMemcpyDeviceToHost, stream));
            }
        }
        real_moe_forward_prefill_opt(
            rt.mixed, rt.topk_ids, rt.topk_weights,
            L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
            L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
            static_cast<const float*>(L.ffn_gate_inp_shexp.d_ptr),
            rt.block_out, T, rt.prefill_scratch, stream);
        real_hc_post_combine(rt.res_hc, rt.block_out, rt.inject, T, stream);
    }

    if (golden != nullptr) {
        const int valid_t = std::min(T, golden->n_eval - pos_offset);
        constexpr int V = Qwen4RealModel::kVocabSize;
        constexpr int K = GoldenDumpState::kTopK;
        std::pair<float, int> heap[K];
        for (int t = 0; t < valid_t; ++t) {
            const int g = pos_offset + t;
            const int tid = history_tokens[g + 1];
            const float* t_res_hc = rt.res_hc + static_cast<std::size_t>(t) * 8192u;
            opt_hc_grouped_rmsnorm_q8(t_res_hc, static_cast<const float*>(model.output_hc_norm.d_ptr),
                                      rt.xn, rt.xn_q8, model.rms_norm_eps, stream);
            opt_decode_linear_q8(rt.xn_q8, rt.xn, model.output_hc_down, rt.lo_inj, stream);
            opt_hc_silu_split_scale_q8(rt.lo_inj, rt.lo_q8, nullptr, stream);
            opt_hc_up_gate_mean_q8(rt.lo_q8, rt.xn, model.output_hc_up, rt.mixed, rt.mixed_q8, rt.hc_gate, stream);
            opt_decode_linear_q8(rt.mixed_q8, nullptr, model.output_weight, rt.logits, stream);
            CUDA_CHECK(cudaMemcpyAsync(golden->h_logits.data(), rt.logits,
                                       sizeof(float) * V, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            const float* lg = golden->h_logits.data();
            float max_v = -1.0e30f;
            int argmax_id = 0;
            for (int v = 0; v < V; ++v) {
                const float x = lg[v];
                if (x > max_v) { max_v = x; argmax_id = v; }
                golden->h_logits_f16[v] = GoldenDumpState::f32_to_f16(x);
            }
            golden->logits_ofs.write(reinterpret_cast<const char*>(golden->h_logits_f16.data()),
                                     sizeof(std::uint16_t) * V);

            double sum_exp = 0.0;
            const double max_d = static_cast<double>(max_v);
            for (int v = 0; v < V; ++v) {
                sum_exp += std::exp(static_cast<double>(lg[v]) - max_d);
            }
            const double lse = max_d + std::log(sum_exp);
            const double t_lp = static_cast<double>(lg[tid]) - lse;
            golden->target_ids[g]      = tid;
            golden->target_logprobs[g] = static_cast<float>(t_lp);
            golden->logsumexp[g]       = static_cast<float>(lse);
            golden->nll_sum           -= t_lp;
            if (argmax_id == tid) golden->top1_hits++;

            // Exact Top-64 via min-heap
            auto min_cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            };
            for (int v = 0; v < K; ++v) heap[v] = {lg[v], v};
            std::make_heap(heap, heap + K, min_cmp);
            for (int v = K; v < V; ++v) {
                const float x = lg[v];
                if (x > heap[0].first) {
                    std::pop_heap(heap, heap + K, min_cmp);
                    heap[K - 1] = {x, v};
                    std::push_heap(heap, heap + K, min_cmp);
                }
            }
            std::sort(heap, heap + K, [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            for (int k = 0; k < K; ++k) {
                golden->top64_logits[static_cast<std::size_t>(g) * K + k] = heap[k].first;
                golden->top64_ids[static_cast<std::size_t>(g) * K + k]    = heap[k].second;
            }
        }
        return -1;
    }

    if (!compute_logits) return -1;

    const float* last_res_hc = rt.res_hc + static_cast<std::size_t>(T - 1) * 8192u;
    opt_hc_grouped_rmsnorm_q8(last_res_hc, static_cast<const float*>(model.output_hc_norm.d_ptr),
                              rt.xn, rt.xn_q8, model.rms_norm_eps, stream);
    opt_decode_linear_q8(rt.xn_q8, rt.xn, model.output_hc_down, rt.lo_inj, stream);
    opt_hc_silu_split_scale_q8(rt.lo_inj, rt.lo_q8, nullptr, stream);
    opt_hc_up_gate_mean_q8(rt.lo_q8, rt.xn, model.output_hc_up, rt.mixed, rt.mixed_q8, rt.hc_gate, stream);

    opt_lm_head_argmax_q6_k(
        rt.mixed_q8, model.output_weight,
        rt.lm_part_vals, rt.lm_part_ids,
        rt.d_next_tok, rt.d_next_val, stream);

    int next_tok = 0;
    CUDA_CHECK(cudaMemcpyAsync(&next_tok, rt.d_next_tok, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return next_tok;
}

static std::vector<std::int32_t> parse_ids(const std::string& s) {
    std::vector<std::int32_t> out;
    std::string cleaned = s;
    for (char& c : cleaned) if (c == ',') c = ' ';
    std::istringstream iss(cleaned);
    int v = 0;
    while (iss >> v) out.push_back(v);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const char* env_model_dir = std::getenv("QWEN4_MODEL_DIR");
    const std::string default_gguf_dir = (env_model_dir && env_model_dir[0] != '\0')
        ? std::string(env_model_dir)
        : std::string("./models/Qwen4-35B-A3B-UD-IQ2_XS");
    std::string gguf_main = default_gguf_dir + "/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf";
    std::string gguf_ple  = default_gguf_dir + "/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf";
    std::string prompt_ids_str;
    std::string prompt_ids_file;
    std::string prompt2_ids_str;
    std::string dump_golden_dir;
    int max_tokens = 128;
    int bench_pp   = 0;
    int bench_pp2  = 0;
    bool ignore_eos  = false;
    bool no_ple      = false;
    bool profile_gpu = false;
    bool stream_toks = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf(
                "Usage: %s --prompt-ids \"248045,846,...\" [options]\n"
                "  --model <path>           Main GGUF shard (default: $QWEN4_MODEL_DIR or ./models/Qwen4-35B-A3B-UD-IQ2_XS/...00001-of-00002.gguf)\n"
                "  --ple <path>             PLE GGUF shard (default: ...00002-of-00002.gguf)\n"
                "  --prompt-ids <csv>       Comma-separated prompt token IDs\n"
                "  --prompt-ids-file <path> File containing comma-separated prompt token IDs\n"
                "  --prompt2-ids <csv>      Optional second turn prompt token IDs\n"
                "  --max-tokens <N>         Maximum generated tokens (default: 128)\n"
                "  --bench-pp <N>           Cold-L2 prefill benchmark length 1\n"
                "  --bench-pp2 <N>          Cold-L2 prefill benchmark length 2\n"
                "  --dump-golden <dir>      Dump golden.npz verification archive\n"
                "  --ignore-eos             Ignore EOS during generation\n"
                "  --no-ple                 Disable Layer-1 PLE lookup\n"
                "  --profile-gpu            Print per-stage GPU timing breakdown\n"
                "  --stream                 Stream TOKEN <id> lines to stdout\n",
                argv[0]);
            return 0;
        }
        if (a == "--model" && i + 1 < argc) gguf_main = argv[++i];
        else if (a == "--ple" && i + 1 < argc) gguf_ple = argv[++i];
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_ids_str = argv[++i];
        else if (a == "--prompt-ids-file" && i + 1 < argc) prompt_ids_file = argv[++i];
        else if (a == "--prompt2-ids" && i + 1 < argc) prompt2_ids_str = argv[++i];
        else if (a == "--dump-golden" && i + 1 < argc) dump_golden_dir = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--bench-pp" && i + 1 < argc) bench_pp = std::atoi(argv[++i]);
        else if (a == "--bench-pp2" && i + 1 < argc) bench_pp2 = std::atoi(argv[++i]);
        else if (a == "--ignore-eos") ignore_eos = true;
        else if (a == "--no-ple") no_ple = true;
        else if (a == "--profile-gpu") profile_gpu = true;
        else if (a == "--stream") stream_toks = true;
    }

    if (prompt_ids_str.empty() && !prompt_ids_file.empty()) {
        std::ifstream pfs(prompt_ids_file);
        std::ostringstream oss;
        oss << pfs.rdbuf();
        prompt_ids_str = oss.str();
    }

    if (prompt_ids_str.empty()) {
        std::fprintf(stderr, "Usage: %s --prompt-ids \"248045,846,...\" [--prompt-ids-file path] [--prompt2-ids \"...\"] [--max-tokens 128] [--bench-pp 512] [--dump-golden out_dir] [--stream]\n", argv[0]);
        return 1;
    }

    std::vector<std::vector<std::int32_t>> prompts;
    prompts.push_back(parse_ids(prompt_ids_str));
    if (!prompt2_ids_str.empty()) prompts.push_back(parse_ids(prompt2_ids_str));

    cudaDeviceProp prop {};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("================================================================\n");
    std::printf("qwen4-sm120 Real-Weight OPT Zero-cuBLAS 40L Engine (sm_%d%d)\n", prop.major, prop.minor);
    std::printf("GPU: %s (%.2f GiB total)\n", prop.name, static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("================================================================\n");

    Qwen4RealModel model;
    if (!model.load(gguf_main, no_ple ? "" : gguf_ple)) {
        std::fprintf(stderr, "ERROR: model.load() failed\n");
        return 1;
    }

    OptRuntimeArena rt;
    rt.allocate();

    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    auto [rss_mib, hwm_mib] = read_proc_rss_hwm_mib();
    std::printf("Loaded REAL Qwen4-35B-A3B-UD-IQ2_XS in %.2f s\n", model.load_seconds);
    std::printf("  Weights Arena : %.3f GiB | Runtime Arena : %.3f GiB\n",
                static_cast<double>(model.arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(rt.total_bytes) / (1024.0 * 1024.0 * 1024.0));
    std::printf("  GPU VRAM Used : %.3f / %.3f GiB (Free: %.3f GiB)\n",
                static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));
    std::printf("  Host Memory   : VmRSS = %.1f MiB | Peak VmHWM = %.1f MiB\n", rss_mib, hwm_mib);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Capture 2-Graph Decode (Graph_L0 overlaps CPU SSD PLE pread with Layer 0 GPU compute!)
    cudaGraph_t g_l0 = nullptr, g_rest = nullptr;
    cudaGraphExec_t gx_l0 = nullptr, gx_rest = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    enqueue_opt_decode_layers(model, rt, 0, 1, false, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &g_l0));
    CUDA_CHECK(cudaGraphInstantiate(&gx_l0, g_l0, nullptr, nullptr, 0));

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    enqueue_opt_decode_layers(model, rt, 1, Qwen4RealModel::kNumLayers, true, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &g_rest));
    CUDA_CHECK(cudaGraphInstantiate(&gx_rest, g_rest, nullptr, nullptr, 0));

    float h_dec_res_hc[8192];
    float h_dec_ple_emb[2048];
    float h_dec_emb_tmp[2048];

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // Optional zero-sync GPU per-component breakdown on 1 warm decode step (--profile-gpu)
    if (profile_gpu) {
        rt.reset_states(stream);
        int zero_pos = 16;
        CUDA_CHECK(cudaMemcpyAsync(rt.d_pos, &zero_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(gx_l0, stream));
        CUDA_CHECK(cudaGraphLaunch(gx_rest, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        constexpr int kEvMax = 40 * 10 + 16;
        cudaEvent_t ev[kEvMax];
        for (int i = 0; i < kEvMax; ++i) CUDA_CHECK(cudaEventCreate(&ev[i]));
        int ei = 0;
        auto mark = [&]() { int id = ei++; CUDA_CHECK(cudaEventRecord(ev[id], stream)); return id; };

        int m_hc_a0[40], m_hc_a1[40], m_seq0[40], m_seq1[40], m_hc_f0[40], m_hc_f1[40];
        int m_rtr0[40], m_rtr1[40], m_moe0[40], m_moe1[40];
        int gdn_idx = 0, qsa_idx = 0;
        const int m_all0 = mark();
        for (int il = 0; il < Qwen4RealModel::kNumLayers; ++il) {
            const Qwen4RealLayerWeights& L = model.layers[il];
            if (L.has_ple && L.ple_key.valid()) {
                opt_decode_linear_q8(nullptr, rt.ple_emb, L.ple_key,   rt.ple_key, stream);
                opt_decode_linear_q8(nullptr, rt.ple_emb, L.ple_value, rt.ple_val, stream);
                real_ple_gate_and_norm(
                    rt.ple_key, rt.ple_val, rt.res_hc,
                    static_cast<const float*>(L.ple_norm_key.d_ptr),
                    static_cast<const float*>(L.ple_norm_query.d_ptr),
                    static_cast<const float*>(L.ple_norm_conv.d_ptr),
                    rt.ple_gated, rt.ple_convin, 1, model.rms_norm_eps, stream);
                real_ple_dilated_conv_add(
                    rt.ple_convin, rt.ple_gated,
                    static_cast<const __half*>(L.ple_conv1d.d_ptr),
                    rt.ple_conv_state, rt.res_hc, 1, stream);
            }
            m_hc_a0[il] = mark();
            opt_hc_grouped_rmsnorm_q8(rt.res_hc, static_cast<const float*>(L.hc_attn_norm.d_ptr),
                                      rt.xn, rt.xn_q8, model.rms_norm_eps, stream);
            opt_decode_linear_q8(rt.xn_q8, rt.xn, L.hc_attn_down_inject, rt.lo_inj, stream);
            opt_hc_silu_split_scale_q8(rt.lo_inj, rt.lo_q8, rt.inject, stream);
            opt_hc_up_gate_mean_q8(rt.lo_q8, rt.xn, L.hc_attn_up, rt.mixed, rt.mixed_q8, rt.hc_gate, stream);
            m_hc_a1[il] = mark();

            m_seq0[il] = mark();
            if (L.is_linear) {
                opt_decode_linear_q8(rt.mixed_q8, rt.mixed, L.attn_qkv_gate, rt.qkvz, stream);
                opt_decode_linear_q8(rt.mixed_q8, rt.mixed, L.ssm_beta_alpha, rt.ba, stream);
                real_gdn_conv1d_silu_split(
                    rt.qkvz, static_cast<const float*>(L.ssm_conv1d.d_ptr),
                    rt.gdn_conv_states[gdn_idx], rt.q32, rt.k32, rt.v32, rt.gdn_z, 1, stream);
                real_gdn_beta_gate(
                    rt.ba, static_cast<const float*>(L.ssm_a.d_ptr),
                    static_cast<const float*>(L.ssm_dt.d_ptr), rt.gdn_g, rt.gdn_beta, 1, stream);
                qwen4::seq::gdn_decode_precomputed_gate(
                    rt.q32, rt.k32, rt.v32, rt.gdn_g, rt.gdn_beta,
                    rt.gdn_states[gdn_idx], rt.gdn_states[gdn_idx],
                    rt.gdn_o, 1, 32, 32, true, 0.0f, model.rms_norm_eps, stream);
                opt_gdn_norm_sigmoid_gate_q8(
                    rt.gdn_o, static_cast<const float*>(L.ssm_norm.d_ptr),
                    rt.gdn_z, rt.seq_out_q8, model.rms_norm_eps, stream);
                opt_decode_linear_q8_hc_post(rt.seq_out_q8, nullptr, L.ssm_out, rt.inject, rt.res_hc, rt.block_out, stream);
                ++gdn_idx;
            } else {
                opt_decode_linear_q8(rt.mixed_q8, rt.mixed, L.attn_q, rt.qsa_q_full, stream);
                opt_decode_linear_q8(rt.mixed_q8, rt.mixed, L.attn_k, rt.qsa_k_raw,  stream);
                opt_decode_linear_q8(rt.mixed_q8, rt.mixed, L.attn_v, rt.qsa_v_raw,  stream);
                real_qsa_qkv_norm_rope_cache(
                    rt.qsa_q_full, rt.qsa_k_raw, rt.qsa_v_raw,
                    static_cast<const float*>(L.attn_q_norm.d_ptr),
                    static_cast<const float*>(L.attn_k_norm.d_ptr),
                    rt.qsa_q, rt.qsa_gate, rt.qsa_k_cache[qsa_idx], rt.qsa_v_cache[qsa_idx],
                    1, 0, rt.d_pos, model.rms_norm_eps, model.rope_theta, stream);
                opt_qsa_attend_gate_q8(
                    rt.qsa_q, rt.qsa_k_cache[qsa_idx], rt.qsa_v_cache[qsa_idx],
                    rt.qsa_gate, rt.seq_out_q8, rt.d_pos, stream);
                opt_decode_linear_q8_hc_post(rt.seq_out_q8, nullptr, L.attn_output, rt.inject, rt.res_hc, rt.block_out, stream);
                ++qsa_idx;
            }
            m_seq1[il] = mark();

            m_hc_f0[il] = mark();
            opt_hc_grouped_rmsnorm_q8(rt.res_hc, static_cast<const float*>(L.hc_ffn_norm.d_ptr),
                                      rt.xn, rt.xn_q8, model.rms_norm_eps, stream);
            opt_decode_linear_q8(rt.xn_q8, rt.xn, L.hc_ffn_down_inject, rt.lo_inj, stream);
            opt_hc_silu_split_scale_q8(rt.lo_inj, rt.lo_q8, rt.inject, stream);
            opt_hc_up_gate_mean_q8(rt.lo_q8, rt.xn, L.hc_ffn_up, rt.mixed, rt.mixed_q8, rt.hc_gate, stream);
            m_hc_f1[il] = mark();

            m_rtr0[il] = mark();
            opt_decode_linear_q8(rt.mixed_q8, rt.mixed, L.ffn_gate_inp, rt.router_logits, stream);
            opt_moe_router_topk8(rt.router_logits, rt.mixed,
                                 static_cast<const float*>(L.ffn_gate_inp_shexp.d_ptr),
                                 rt.topk_ids, rt.topk_weights, rt.shexp_gate, stream);
            m_rtr1[il] = mark();

            m_moe0[il] = mark();
            opt_moe_decode_fused_hc(
                rt.mixed_q8, nullptr, rt.topk_ids, rt.topk_weights,
                L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
                nullptr,
                rt.moe_inter_q8, rt.shexp_gate, rt.inject, rt.res_hc, stream);
            m_moe1[il] = mark();
        }
        const int m_lm0 = mark();
        opt_hc_grouped_rmsnorm_q8(rt.res_hc, static_cast<const float*>(model.output_hc_norm.d_ptr),
                                  rt.xn, rt.xn_q8, model.rms_norm_eps, stream);
        opt_decode_linear_q8(rt.xn_q8, rt.xn, model.output_hc_down, rt.lo_inj, stream);
        opt_hc_silu_split_scale_q8(rt.lo_inj, rt.lo_q8, nullptr, stream);
        opt_hc_up_gate_mean_q8(rt.lo_q8, rt.xn, model.output_hc_up, rt.mixed, rt.mixed_q8, rt.hc_gate, stream);
        opt_lm_head_argmax_q6_k(rt.mixed_q8, model.output_weight, rt.lm_part_vals, rt.lm_part_ids,
                                rt.d_next_tok, rt.d_next_val, stream);
        const int m_lm1 = mark();
        CUDA_CHECK(cudaStreamSynchronize(stream));

        double t_hc = 0, t_gdn = 0, t_qsa = 0, t_rtr = 0, t_moe = 0;
        float dt = 0;
        for (int il = 0; il < 40; ++il) {
            cudaEventElapsedTime(&dt, ev[m_hc_a0[il]], ev[m_hc_a1[il]]); t_hc += dt;
            cudaEventElapsedTime(&dt, ev[m_hc_f0[il]], ev[m_hc_f1[il]]); t_hc += dt;
            cudaEventElapsedTime(&dt, ev[m_seq0[il]],  ev[m_seq1[il]]);
            if (model.layers[il].is_linear) t_gdn += dt; else t_qsa += dt;
            cudaEventElapsedTime(&dt, ev[m_rtr0[il]],  ev[m_rtr1[il]]);  t_rtr += dt;
            cudaEventElapsedTime(&dt, ev[m_moe0[il]],  ev[m_moe1[il]]);  t_moe += dt;
        }
        float t_lm = 0, t_all = 0;
        cudaEventElapsedTime(&t_lm,  ev[m_lm0],  ev[m_lm1]);
        cudaEventElapsedTime(&t_all, ev[m_all0], ev[m_lm1]);
        std::printf("[GPU-Event 1-Tok Breakdown] Total=%.2fms | HC=%.2fms GDN(30)=%.2fms QSA(10)=%.2fms Router=%.2fms MoE(40)=%.2fms LMHead=%.2fms\n",
                    t_all, t_hc, t_gdn, t_qsa, t_rtr, t_moe, t_lm);
        for (int i = 0; i < kEvMax; ++i) CUDA_CHECK(cudaEventDestroy(ev[i]));
    }

    if (!dump_golden_dir.empty()) {
        const auto& prompt = prompts[0];
        const int n_prompt = static_cast<int>(prompt.size());
        if (n_prompt < 2) {
            std::fprintf(stderr, "ERROR: --dump-golden requires at least 2 prompt tokens\n");
            return 1;
        }
        GoldenDumpState golden;
        golden.init(n_prompt, dump_golden_dir);
        rt.reset_states(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const auto tg0 = std::chrono::steady_clock::now();
        int pos = 0;
        while (pos < n_prompt) {
            const int chunk = std::min(OptRuntimeArena::kMaxBatch, n_prompt - pos);
            forward_prefill_chunk(model, rt, prompt, pos, chunk, false, stream, &golden);
            pos += chunk;
        }
        golden.logits_ofs.close();
        const auto tg1 = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

        auto write_bin = [](const std::string& path, const void* ptr, std::size_t bytes) {
            std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(bytes));
        };
        write_bin(dump_golden_dir + "/token_ids.bin", prompt.data(), prompt.size() * sizeof(std::int32_t));
        write_bin(dump_golden_dir + "/target_ids.bin", golden.target_ids.data(), golden.target_ids.size() * sizeof(std::int32_t));
        write_bin(dump_golden_dir + "/router_top8.bin", golden.router_top8.data(), golden.router_top8.size() * sizeof(std::int32_t));
        write_bin(dump_golden_dir + "/top64_ids.bin", golden.top64_ids.data(), golden.top64_ids.size() * sizeof(std::int32_t));
        write_bin(dump_golden_dir + "/top64_logits.bin", golden.top64_logits.data(), golden.top64_logits.size() * sizeof(float));
        write_bin(dump_golden_dir + "/target_logprobs.bin", golden.target_logprobs.data(), golden.target_logprobs.size() * sizeof(float));
        write_bin(dump_golden_dir + "/logsumexp.bin", golden.logsumexp.data(), golden.logsumexp.size() * sizeof(float));

        const double mean_nll = golden.nll_sum / static_cast<double>(golden.n_eval);
        const double ppl = std::exp(mean_nll);
        const double top1_pct = 100.0 * static_cast<double>(golden.top1_hits) / static_cast<double>(golden.n_eval);
        {
            std::ofstream mfs(dump_golden_dir + "/golden_meta.json", std::ios::trunc);
            mfs << "{\n"
                << "  \"model\": \"Qwen4-35B-A3B-UD-IQ2_XS\",\n"
                << "  \"engine\": \"run_qwen4_real_opt\",\n"
                << "  \"n_tokens\": " << golden.n_total << ",\n"
                << "  \"n_eval\": " << golden.n_eval << ",\n"
                << "  \"vocab_size\": " << Qwen4RealModel::kVocabSize << ",\n"
                << "  \"num_layers\": " << Qwen4RealModel::kNumLayers << ",\n"
                << "  \"top_k_logits\": " << GoldenDumpState::kTopK << ",\n"
                << "  \"mean_nll\": " << mean_nll << ",\n"
                << "  \"ppl\": " << ppl << ",\n"
                << "  \"top1_hits\": " << golden.top1_hits << ",\n"
                << "  \"top1_acc_pct\": " << top1_pct << ",\n"
                << "  \"elapsed_ms\": " << elapsed_ms << "\n"
                << "}\n";
        }
        auto [grss, ghwm] = read_proc_rss_hwm_mib();
        std::printf("----------------------------------------------------------------\n");
        std::printf("[Golden Dump] Dir: %s | Tokens: %d (eval=%d) | Time: %.2f ms\n",
                    dump_golden_dir.c_str(), golden.n_total, golden.n_eval, elapsed_ms);
        std::printf("[Golden Dump] Exact PPL: %.6f | Mean NLL: %.6f | Top-1 Acc: %.2f%% (%d/%d)\n",
                    ppl, mean_nll, top1_pct, golden.top1_hits, golden.n_eval);
        std::printf("Host RAM : VmRSS = %.1f MiB | Peak VmHWM = %.1f MiB\n", grss, ghwm);
        prompts.clear();
    }

    for (std::size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& prompt = prompts[pi];
        rt.reset_states(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::int32_t> history = prompt;
        std::vector<std::int32_t> generated;
        generated.reserve(max_tokens);

        const auto t_pp0 = std::chrono::steady_clock::now();
        int next_tok = -1;
        int pos = 0;
        const int n_prompt = static_cast<int>(prompt.size());
        while (pos < n_prompt) {
            const int chunk = std::min(OptRuntimeArena::kMaxBatch, n_prompt - pos);
            const bool is_last = (pos + chunk == n_prompt);
            next_tok = forward_prefill_chunk(model, rt, history, pos, chunk, is_last, stream);
            pos += chunk;
        }
        const auto t_pp1 = std::chrono::steady_clock::now();
        const double ttft_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();

        double gpu_event_ms = 0.0;
        const auto t_tg0 = std::chrono::steady_clock::now();
        for (int step = 0; step < max_tokens; ++step) {
            generated.push_back(next_tok);
            if (stream_toks) {
                std::printf("TOKEN %d\n", next_tok);
                std::fflush(stdout);
            }
            if (!ignore_eos && (next_tok == 248046 || next_tok == 248044)) break;
            if (step + 1 >= max_tokens || static_cast<int>(history.size()) >= OptRuntimeArena::kMaxSeq - 1) break;

            history.push_back(next_tok);
            const int cur_pos = static_cast<int>(history.size()) - 1;

            // 1. Tiny 1,152 B token embedding lookup + launch Layer 0 IMMEDIATELY
            model.lookup_token_embd_cpu(next_tok, h_dec_emb_tmp);
            for (int c = 0; c < 4; ++c) {
                std::memcpy(h_dec_res_hc + c * 2048, h_dec_emb_tmp, sizeof(h_dec_emb_tmp));
            }
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            CUDA_CHECK(cudaMemcpyAsync(rt.res_hc, h_dec_res_hc, sizeof(h_dec_res_hc), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(rt.d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaGraphLaunch(gx_l0, stream));

            // 2. OVERLAP: while Layer 0 runs on GPU, CPU reads 16x 72 B PLE rows from SSD!
            model.lookup_ple_embd_f32_cpu(history.data(), cur_pos, h_dec_ple_emb);

            // 3. Upload PLE emb (8 KB) + launch Layers 1..39 + Fused 248K LM Head + Argmax!
            CUDA_CHECK(cudaMemcpyAsync(rt.ple_emb, h_dec_ple_emb, sizeof(h_dec_ple_emb), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaGraphLaunch(gx_rest, stream));
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaMemcpyAsync(&next_tok, rt.d_next_tok, sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            float ems = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ems, ev0, ev1));
            gpu_event_ms += ems;
        }
        const auto t_tg1 = std::chrono::steady_clock::now();
        const int n_steps = std::max(0, static_cast<int>(generated.size()) - 1);
        const double tg_ms = std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count();
        const double tg_tok_s = (n_steps > 0) ? (n_steps * 1000.0 / tg_ms) : 0.0;
        const double gpu_tok_s = (n_steps > 0) ? (n_steps * 1000.0 / gpu_event_ms) : 0.0;

        auto [rss2, hwm2] = read_proc_rss_hwm_mib();
        std::printf("----------------------------------------------------------------\n");
        std::printf("[Prompt %zu] Prompt: %d tok | TTFT: %.2f ms | Prefill: %.2f tok/s\n",
                    pi + 1, n_prompt, ttft_ms, (n_prompt * 1000.0) / ttft_ms);
        std::printf("[Prompt %zu] Decode: %d tok (%d steps) | Wall: %.2f tok/s (%.2f ms/tok) | GPU: %.2f tok/s (%.2f ms/tok) [2-Graph DP4A]\n",
                    pi + 1, static_cast<int>(generated.size()), n_steps,
                    tg_tok_s, (n_steps > 0 ? tg_ms / n_steps : 0.0),
                    gpu_tok_s, (n_steps > 0 ? gpu_event_ms / n_steps : 0.0));
        std::printf("Host RAM : VmRSS = %.1f MiB | Peak VmHWM = %.1f MiB\n", rss2, hwm2);
        std::printf("GENERATED_IDS_%zu:", pi + 1);
        for (std::int32_t id : generated) std::printf(" %d", id);
        std::printf("\n");
    }

    auto run_pp_bench = [&](int pp_len) {
        if (pp_len <= 0) return;
        std::vector<std::int32_t> long_prompt;
        long_prompt.reserve(pp_len);
        while (static_cast<int>(long_prompt.size()) < pp_len) {
            for (auto id : prompts[0]) {
                if (static_cast<int>(long_prompt.size()) < pp_len) long_prompt.push_back(id);
            }
        }
        for (int run = 0; run < 2; ++run) {
            rt.reset_states(stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto t0 = std::chrono::steady_clock::now();
            int pos = 0;
            while (pos < pp_len) {
                const int chunk = std::min(OptRuntimeArena::kMaxBatch, pp_len - pos);
                forward_prefill_chunk(model, rt, long_prompt, pos, chunk, (pos + chunk == pp_len), stream);
                pos += chunk;
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (run == 1) {
                std::printf("----------------------------------------------------------------\n");
                std::printf("[Bench PP%d] Real 40-Layer Prefill: %.2f ms | %.2f tok/s\n",
                            pp_len, ms, (pp_len * 1000.0) / ms);
            }
        }
    };
    run_pp_bench(bench_pp);
    run_pp_bench(bench_pp2);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaGraphExecDestroy(gx_l0));
    CUDA_CHECK(cudaGraphExecDestroy(gx_rest));
    CUDA_CHECK(cudaGraphDestroy(g_l0));
    CUDA_CHECK(cudaGraphDestroy(g_rest));
    CUDA_CHECK(cudaStreamDestroy(stream));
    rt.free_all();
    model.free_all();
    return 0;
}
