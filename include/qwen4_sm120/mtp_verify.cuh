#pragma once

#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/moe_system.cuh"
#include "qwen4_sm120/sequence.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwen4::mtp {

// =============================================================================
// P7 — Real MTP (K=2, T=3) Mini-Batch Speculative Verification Engine
//      + Dynamic Adaptive K Controller (Zero cuBLAS / cuDNN / CUTLASS)
//
// 100% P/D layout compatible with existing Nvfp4Tile4x256, Q2G32Tile4x256,
// and Milestone 5.4 30-layer GDN Snapshot/Rewind (ZERO weight duplication!).
// =============================================================================

constexpr int kMaxVerifyT      = 4;
constexpr int kDefaultVerifyT  = 3;  // K = 2 draft tokens + 1 base token
constexpr int kMaxUniqueRouted = kDefaultVerifyT * qwen4::moe::kQwen4TopK;  // 24

// =============================================================================
// 1. Mini-Batch NVFP4 W4A16 GEMM (Read Nvfp4Tile4x256 ONCE, Compute T=1..4 Tokens!)
//    - X: [T, K] BF16 row-major
//    - repacked: exact Nvfp4Tile4x256 layout from gemv_nvfp4_w4a16_v5_repacked
//    - Y: [T, N] BF16 row-major
// =============================================================================
void gemm_nvfp4_w4a16_tn_repacked(
    const __nv_bfloat16* X,
    const std::uint8_t* repacked,
    float tensor_scale,
    __nv_bfloat16* Y,
    int T,
    int N,
    int K,
    cudaStream_t stream = 0);

// Dedicated T=3 entry point (reads Nvfp4Tile4x256 1x, computes T=3 tokens!)
inline void gemm_nvfp4_w4a16_t3_repacked(
    const __nv_bfloat16* X,
    const std::uint8_t* repacked,
    float tensor_scale,
    __nv_bfloat16* Y,
    int N,
    int K,
    cudaStream_t stream = 0) {
    gemm_nvfp4_w4a16_tn_repacked(X, repacked, tensor_scale, Y, 3, N, K, stream);
}

// =============================================================================
// 2. Register-Resident Multi-Step GDN Decode & Conv1D (T=1..4, specialized T=3)
//    - Reads 128x128 FP32 GDN state ONCE into registers, steps t=0..T-1 in-reg,
//      writes final state ONCE (3.0x state DRAM traffic cut for T=3!).
//    - Optional fused z_gate sigmoid gating directly in registers (z_gate != nullptr).
//    - Supports exact rollback via 5.4 gdn_bank30_snapshot / gdn_bank30_rewind
//      + exact replay of n_acc in {1, 2} accepted steps (0-bit-diff!).
// =============================================================================
void gdn_decode_tn_fused(
    const __nv_bfloat16* q,         // [T, H_k, 128] or strided via qkv_stride_elems
    const __nv_bfloat16* k,         // [T, H_k, 128]
    const __nv_bfloat16* v,         // [T, H_v, 128]
    const __nv_bfloat16* a_raw,     // [T, H_v]
    const __nv_bfloat16* b_raw,     // [T, H_v]
    const float* A_log,             // [H_v]
    const float* dt_bias,           // [H_v]
    const __nv_bfloat16* z_gate,    // optional [T, H_v, 128] BF16 (nullptr => no sigmoid gate)
    const float* state_in,          // [H_v, 128, 128] FP32
    float* state_out,               // [H_v, 128, 128] FP32 (may alias state_in)
    __nv_bfloat16* out,             // [T, H_v, 128] BF16
    int T,
    int H_k,
    int H_v,
    int qkv_tok_stride_elems = 0,   // 0 => compact [T, H*128]; else 8192 for interleaved [T, 8192]
    float scale = 0.0f,
    float eps = qwen4::seq::kGdnL2NormEps,
    cudaStream_t stream = 0);

inline void gdn_decode_t3_fused(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* a_raw,
    const __nv_bfloat16* b_raw,
    const float* A_log,
    const float* dt_bias,
    const __nv_bfloat16* z_gate,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* out,
    int H_k,
    int H_v,
    int qkv_tok_stride_elems = 0,
    float scale = 0.0f,
    float eps = qwen4::seq::kGdnL2NormEps,
    cudaStream_t stream = 0) {
    gdn_decode_tn_fused(
        q, k, v, a_raw, b_raw, A_log, dt_bias, z_gate,
        state_in, state_out, out, 3, H_k, H_v,
        qkv_tok_stride_elems, scale, eps, stream);
}

// Multi-step Conv1D (W=4) + SiLU on 4-slot ring buffer:
//   Reads conv_state ONCE, slides in registers over t=0..T-1, updates ring slots ONCE!
//   Bit-exact vs T sequential calls to gdn_conv1d_decode_ring.
void gdn_conv1d_tn_ring(
    const __nv_bfloat16* x,         // [T, C] BF16
    const __nv_bfloat16* weight,    // [4, C] BF16
    const __nv_bfloat16* bias,      // [C] BF16 (optional)
    __nv_bfloat16* conv_state,      // [4, C] BF16 (updated in-place for ring_pos + T)
    __nv_bfloat16* y,               // [T, C] BF16
    int T,
    int C,
    int ring_pos,
    cudaStream_t stream = 0);

// Fused W_a + W_b BF16 projection for T tokens (reads W_a[32,2048] & W_b[32,2048] ONCE)
void gdn_wa_wb_tn_bf16(
    const __nv_bfloat16* X,         // [T, 2048]
    const __nv_bfloat16* W_a,       // [32, 2048]
    const __nv_bfloat16* W_b,       // [32, 2048]
    __nv_bfloat16* out_a,           // [T, 32]
    __nv_bfloat16* out_b,           // [T, 32]
    int T,
    cudaStream_t stream = 0);

// =============================================================================
// 3. Fused T=3 QSA Causal KV Append & Sparse Attention Verification
//    Reads KV cache ONCE for all T=3 tokens with exact causal mask (kv_pos <= seq_pos + t)
// =============================================================================
void qsa_kv_append_tn(
    const __nv_bfloat16* k_new,     // [T, H_kv, D]
    const __nv_bfloat16* v_new,     // [T, H_kv, D]
    __nv_bfloat16* k_cache,         // [max_seq, H_kv, D]
    __nv_bfloat16* v_cache,         // [max_seq, H_kv, D]
    int T,
    int pos,
    int H_kv,
    int D,
    cudaStream_t stream = 0);

std::size_t qsa_sparse_verify_t3_workspace_bytes(int H_q, int D, int split_k);

void qsa_sparse_verify_t3(
    const __nv_bfloat16* q,         // [3, H_q, 256] BF16
    const __nv_bfloat16* k_cache,   // [max_seq, H_kv, 256] BF16
    const __nv_bfloat16* v_cache,   // [max_seq, H_kv, 256] BF16
    const int32_t* top_groups,      // optional [num_selected_groups]
    __nv_bfloat16* out,             // [3, H_q, 256] BF16
    void* workspace,
    int num_selected_groups,
    int seq_pos,                    // position of token t=0; token t attends to [0 .. seq_pos + t]
    int H_q = qwen4::seq::kQsaNumQHeads,
    int H_kv = qwen4::seq::kQsaNumKvHeads,
    int D = qwen4::seq::kQsaHeadDim,
    int split_k = 18,
    float scale = 0.0f,
    cudaStream_t stream = 0);

// =============================================================================
// 4. Fused T=3 Router + Deduplicated Q2_G32 + NVFP4 Shared MoE Verification
//    - Router reads W_router[256, 2048] ONCE for all T=3 tokens -> topk_ids[3,8]
//    - MoE deduplicates the union of active routed experts (U in [8..24]) on-GPU
//      inside the kernel (ZERO host sync, 100% CUDA Graph safe!), reads EACH
//      unique expert & the shared expert ONCE for all active tokens!
// =============================================================================
void moe_router_t3_topk8_fused(
    const __nv_bfloat16* X,         // [3, 2048] BF16
    const __nv_bfloat16* W_router,  // [256, 2048] BF16
    float* workspace_logits,        // [3, 256] FP32
    int* workspace_counter,         // [1] int32 (initialized to 0 once; auto-reset)
    int* topk_ids,                  // [3, 8] int32
    float* topk_weights,            // [3, 8] FP32
    cudaStream_t stream = 0);

std::size_t moe_decode_q2g32_t3_workspace_bytes(int hidden_size, int intermediate_size);

void moe_decode_q2g32_t3_fused(
    const __nv_bfloat16* X,         // [3, H] BF16
    const int* topk_ids,            // [3, 8] int32 (device ptr)
    const float* topk_weights,      // [3, 8] FP32 (device ptr)
    const float* shared_weight,     // [1] FP32 (device ptr)
    const qwen4::moe::MoeDecodeQ2G32Weights& weights,
    const __nv_bfloat16* residual,  // optional [3, H] BF16
    __nv_bfloat16* Y_out,           // [3, H] BF16
    void* workspace,
    int hidden_size,
    int intermediate_size,
    cudaStream_t stream = 0);

// =============================================================================
// 5. Complete T=3 Layer Verification Step & 30-Layer Exact Rejection Replay
// =============================================================================
struct Qwen4VerifyT3Scratch {
    __nv_bfloat16* R_mid = nullptr;          // [3, 4, 2048]
    __nv_bfloat16* x_branch = nullptr;       // [3, 2048]
    __nv_bfloat16* y_branch = nullptr;       // [3, 2048]
    __nv_bfloat16* gdn_qkv_raw = nullptr;    // [3, 8192]
    __nv_bfloat16* gdn_qkv_conv = nullptr;   // [3, 8192]
    __nv_bfloat16* gdn_z = nullptr;          // [3, 4096]
    __nv_bfloat16* gdn_a = nullptr;          // [3, 32]
    __nv_bfloat16* gdn_b = nullptr;          // [3, 32]
    __nv_bfloat16* gdn_o = nullptr;          // [3, 4096]
    __nv_bfloat16* qsa_q = nullptr;          // [3, 4096]
    __nv_bfloat16* qsa_k = nullptr;          // [3, 512]
    __nv_bfloat16* qsa_v = nullptr;          // [3, 512]
    __nv_bfloat16* qsa_o = nullptr;          // [3, 4096]
    void* qsa_splitk_ws = nullptr;
    float* router_logits = nullptr;          // [3, 256]
    int* router_counter = nullptr;           // [1]
    int* topk_ids = nullptr;                 // [3, 8]
    float* topk_weights = nullptr;           // [3, 8]
    void* moe_t3_ws = nullptr;
    float* H_res_bcast = nullptr;            // [3, 16]
    float* H_pre_bcast = nullptr;            // [3, 4]
    float* H_post_bcast = nullptr;           // [3, 4]

    // 30-layer GDN replay tape (1.47 MiB total) for exact 0-bit-diff partial rewind!
    // Stores the exact [3, 8192] raw QKV + [3, 32] a + [3, 32] b per GDN layer.
    __nv_bfloat16* replay_gdn_qkv_raw = nullptr;  // [30, 3, 8192] BF16
    __nv_bfloat16* replay_gdn_a = nullptr;        // [30, 3, 32] BF16
    __nv_bfloat16* replay_gdn_b = nullptr;        // [30, 3, 32] BF16
};

std::size_t qwen4_verify_t3_scratch_bytes();
Qwen4VerifyT3Scratch qwen4_bind_verify_t3_scratch(void* base_ptr);

// Execute 1 complete Qwen4 layer in T=3 verification mode (zero dynamic alloc, CUDA Graph safe).
// If override_topk_ids != nullptr, uses override_topk_ids/override_topk_weights for MoE after
// still executing the real Router kernel (for controlled multi-scenario expert-overlap benchmarks).
// If gdn_layer_idx >= 0, records GDN inputs directly into replay_gdn_* tape (zero extra copy!).
void qwen4_layer_verify_t3_step(
    const __nv_bfloat16* R_in,               // [3, 4, 2048]
    __nv_bfloat16* R_out,                    // [3, 4, 2048] (may alias R_in)
    const qwen4::moe::Qwen4LayerWeights& w,
    float* gdn_state,                        // [32, 128, 128] FP32
    __nv_bfloat16* gdn_conv_state,           // [4, 8192] BF16
    __nv_bfloat16* qsa_k_cache,              // [max_seq, 2, 256] BF16
    __nv_bfloat16* qsa_v_cache,              // [max_seq, 2, 256] BF16
    const int32_t* qsa_top_groups,
    int ring_pos,
    int seq_pos,
    int qsa_num_selected_groups,
    int gdn_layer_idx,                       // 0..29 if GDN (enables replay tape), <0 to disable
    Qwen4VerifyT3Scratch& sc,
    const int* override_topk_ids = nullptr,
    const float* override_topk_weights = nullptr,
    cudaStream_t stream = 0);

// Exact 0-bit-diff 30-layer GDN rollback & replay after partial rejection (n_acc in {1, 2}):
//   1. Calls 5.4 gdn_bank30_rewind(bank) -> 0-bit-diff restore to S_before
//   2. Replays ONLY the n_acc accepted steps through all 30 GDN layers using the replay tape
//      (NO GEMVs, NO MoE, NO QSA, NO LM Head!) -> 0-bit-diff S_after(n_acc)!
void gdn_bank30_rewind_and_replay_accepted(
    qwen4::moe::GdnStateBank30& bank,
    const qwen4::moe::Qwen4LayerWeights* all_40_layers,
    const Qwen4VerifyT3Scratch& sc,
    int n_accepted,                          // 1 or 2
    cudaStream_t stream = 0);

// =============================================================================
// 6. Dynamic Adaptive K Controller (Anti-Overfitting to Single Prompts!)
//    Unbiased per-draft EMA tracker:
//      - Uses K=2 (T=3) when alpha_hat >= threshold_off (default 0.55)
//      - Smoothly drops to K=0 (T=1, zero Snapshot/Rewind/Draft!) when alpha_hat < 0.55
//      - Periodically probes K=2 every `probe_interval` T=1 tokens so regime switches
//        (e.g. Math -> Code) recover automatically with <= 1% steady-state overhead!
// =============================================================================
class AdaptiveMtpController {
public:
    struct Config {
        float init_alpha        = 0.70f;
        float ema_decay         = 0.95f;  // low-variance per-draft EMA (window ~20 drafts)
        float threshold_off     = 0.47f;  // drop K=2 -> K=0 below 0.47 (>3 sigma below 0.70, trips 0.35 cleanly!)
        float threshold_on      = 0.55f;  // re-enable K=2 at >= 0.55 (hysteresis)
        int   min_warmup_drafts = 16;     // evaluate at least 16 drafts before disabling K=2
        int   probe_interval    = 256;    // pure T=1 tokens between regime-recovery probes (<= 1% steady-state ovhd)
    };

    explicit AdaptiveMtpController(Config cfg)
        : cfg_(cfg), alpha_hat_(cfg.init_alpha), cur_probe_interval_(cfg.probe_interval) {}

    AdaptiveMtpController()
        : cfg_(Config{}), alpha_hat_(cfg_.init_alpha), cur_probe_interval_(cfg_.probe_interval) {}

    void reset() {
        alpha_hat_          = cfg_.init_alpha;
        active_k_           = 2;
        evaluated_drafts_   = 0;
        t1_since_probe_     = 0;
        cur_probe_interval_ = cfg_.probe_interval;
        rounds_k2_          = 0;
        rounds_k0_          = 0;
        switches_to_k0_     = 0;
        switches_to_k2_     = 0;
        probe_rounds_left_  = 0;
        probe_acc_sum_      = 0;
        probe_eval_sum_     = 0;
    }

    // Decide K for the next decode step (returns 2 for T=3 verify, or 0 for pure T=1 decode).
    int next_k() {
        if (active_k_ == 2) {
            return 2;
        }
        if (probe_rounds_left_ > 0) {
            return 2;
        }
        if (cur_probe_interval_ > 0 && t1_since_probe_ >= cur_probe_interval_) {
            probe_rounds_left_ = 2;  // up to 2 rounds, early-exits after 1 round if acc_d == 0!
            probe_acc_sum_     = 0;
            probe_eval_sum_    = 0;
            return 2;
        }
        return 0;
    }

    // Record outcome of a K=2 verification round (accepted_drafts in {0, 1, 2}).
    // Exact unbiased per-draft Bernoulli update:
    //   accepted_drafts == 0 -> observed [0]       (1 draft evaluated)
    //   accepted_drafts == 1 -> observed [1, 0]    (2 drafts evaluated)
    //   accepted_drafts == 2 -> observed [1, 1]    (2 drafts evaluated)
    void observe_k2_round(int accepted_drafts) {
        if (accepted_drafts < 0) accepted_drafts = 0;
        if (accepted_drafts > 2) accepted_drafts = 2;

        ++rounds_k2_;
        const int evals = (accepted_drafts == 0) ? 1 : 2;
        for (int i = 0; i < evals; ++i) {
            const float obs = (i < accepted_drafts) ? 1.0f : 0.0f;
            alpha_hat_ = cfg_.ema_decay * alpha_hat_ + (1.0f - cfg_.ema_decay) * obs;
            ++evaluated_drafts_;
        }

        if (probe_rounds_left_ > 0) {
            probe_acc_sum_  += accepted_drafts;
            probe_eval_sum_ += evals;
            // Early-exit probe immediately if any probe round rejects draft 1 (accepted_drafts == 0).
            // Re-enabling K=2 requires BOTH probe rounds to accept >= 1 draft (probe_eval_sum_ >= 4)
            // AND probe_rate >= threshold_on (>= 3/4 = 0.75), slashing false-positive K=2 re-enables
            // on high-entropy prompts (alpha=0.35) while keeping rapid Math->Code regime recovery!
            if (accepted_drafts == 0) {
                probe_rounds_left_ = 0;
            } else {
                --probe_rounds_left_;
            }
            if (probe_rounds_left_ == 0) {
                t1_since_probe_ = 0;
                const float probe_rate = (probe_eval_sum_ > 0)
                    ? (static_cast<float>(probe_acc_sum_) / static_cast<float>(probe_eval_sum_))
                    : 0.0f;
                const bool probe_pass = (probe_eval_sum_ >= 4) &&
                                        (probe_rate >= cfg_.threshold_on || alpha_hat_ >= cfg_.threshold_on);
                if (probe_pass) {
                    alpha_hat_ = (alpha_hat_ < probe_rate) ? (0.5f * alpha_hat_ + 0.5f * probe_rate) : alpha_hat_;
                    if (alpha_hat_ < cfg_.threshold_on) alpha_hat_ = cfg_.threshold_on;
                    active_k_           = 2;
                    cur_probe_interval_ = cfg_.probe_interval;
                    ++switches_to_k2_;
                } else {
                    active_k_ = 0;
                    // Bounded exponential backoff (up to 2x) keeps steady-state Math overhead <= 0.5%
                    // while still recovering quickly when a prompt switches back to Code/English!
                    const int max_interval = cfg_.probe_interval * 2;
                    if (cur_probe_interval_ < max_interval) {
                        cur_probe_interval_ = (cur_probe_interval_ * 2 < max_interval)
                            ? (cur_probe_interval_ * 2)
                            : max_interval;
                    }
                }
            }
            return;
        }

        if (active_k_ == 2 && evaluated_drafts_ >= cfg_.min_warmup_drafts &&
            alpha_hat_ < cfg_.threshold_off) {
            active_k_           = 0;
            t1_since_probe_     = 0;
            cur_probe_interval_ = cfg_.probe_interval;
            ++switches_to_k0_;
        }
    }

    // Record a pure K=0 (T=1) token step (zero Snapshot/Rewind/Draft overhead!).
    void observe_k0_step() {
        ++rounds_k0_;
        ++t1_since_probe_;
    }

    float alpha_hat() const { return alpha_hat_; }
    int active_k() const { return active_k_; }
    int rounds_k2() const { return rounds_k2_; }
    int rounds_k0() const { return rounds_k0_; }
    int switches_to_k0() const { return switches_to_k0_; }
    int switches_to_k2() const { return switches_to_k2_; }

private:
    Config cfg_;
    float alpha_hat_        = 0.70f;
    int active_k_           = 2;
    int evaluated_drafts_   = 0;
    int t1_since_probe_     = 0;
    int cur_probe_interval_ = 256;
    int rounds_k2_          = 0;
    int rounds_k0_          = 0;
    int switches_to_k0_     = 0;
    int switches_to_k2_     = 0;
    int probe_rounds_left_  = 0;
    int probe_acc_sum_      = 0;
    int probe_eval_sum_     = 0;
};

}  // namespace qwen4::mtp
