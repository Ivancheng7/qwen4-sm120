#pragma once

#include "q4sm120_hadamard_kernels.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/mtp_verify.cuh"
#include "qwen4_sm120/q4sm120_format.h"
#include "qwen4_sm120/sequence.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// =============================================================================
// P7 Wave 2: Native .q4sm120 T=3 (K=2) Adaptive MTP Speculative Verification
//
// 100% Zero-cuBLAS / Zero-cuDNN / Zero-CUTLASS (`libcudart` ONLY).
// Every kernel targets 0 B stack frame, 0 spill stores, 0 spill loads.
//
// Zero-copy weight compatibility with .q4sm120 v1 binary format:
//   - NVFP4 raw row-major [N, K/2] + [N, K/16] UE4M3 (dense / HC / shared / 248K LM Head)
//   - LUT-free Hadamard WHT-64/32 HQ2_G32 (2.50 bpw) & HQ3_G32 (3.50 bpw, 2+1 planes)
//   - Reuses verified `qsa_sparse_verify_t3`, `moe_router_t3_topk8_fused`, and
//     `AdaptiveMtpController` from `mtp_verify.cuh` / `libqwen4_sm120.a`!
// =============================================================================

namespace qwen4::q4sm_mtp {

constexpr int kVerifyT        = 3;
constexpr int kMaxUniqueRouted = 24;  // 3 tokens x top_k=8

// -----------------------------------------------------------------------------
// 1. Mini-Batch T=1..4 Raw Row-Major NVFP4 W4A16 GEMM (Reads Weights ONCE!)
//    - Bit-identical semantics to `gemv_nvfp4_raw_bf16` (inline optional WHT)
//    - Supports arbitrary N (including N=260 HC down & N=248320 LM Head!)
// -----------------------------------------------------------------------------
void gemm_nvfp4_raw_tn_bf16(
    const __nv_bfloat16* X,         // [T, K] BF16
    const std::uint8_t* W_fp4,      // [N, K/2] E2M1
    const std::uint8_t* W_scales,   // [N, K/16] UE4M3
    float tensor_scale,
    __nv_bfloat16* Y,               // [T, N] BF16
    int T,                          // 1..4 (fast-path specialized for T=3, T=1)
    int N,
    int K,
    int wht_block = 0,
    cudaStream_t stream = 0);

inline void gemm_nvfp4_raw_t3_bf16(
    const __nv_bfloat16* X,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* Y,
    int N,
    int K,
    int wht_block = 0,
    cudaStream_t stream = 0) {
    gemm_nvfp4_raw_tn_bf16(X, W_fp4, W_scales, tensor_scale, Y, 3, N, K, wht_block, stream);
}

// Mini-Batch T=1..4 Raw Row-Major BF16 GEMM (e.g. GDN in_proj_ba [64, 2048])
void gemm_bf16_raw_tn(
    const __nv_bfloat16* X,         // [T, K] BF16
    const __nv_bfloat16* W,         // [N, K] BF16
    __nv_bfloat16* Y,               // [T, N] BF16
    int T,
    int N,
    int K,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// 2. Fused T=3 Deduplicated WHT + HQ2_G32/HQ3_G32 Routed + NVFP4 Shared MoE
//    - Deduplicates active experts on-GPU (U in [8..24], 0 host sync, Graph-safe!)
//    - Reads each unique expert & shared expert ONCE for all sharing tokens
//    - Uses exact inline WHT-64/32 + Q8_1 + __dp4a (bit-exact vs 3x T=1!)
//    - Optional fused Post-MoE HC residual inject (when R_inout & hc_inject != nullptr)
// -----------------------------------------------------------------------------
struct Nvfp4LinearView {
    const std::uint8_t* data   = nullptr;
    const std::uint8_t* scales = nullptr;
    float tensor_scale         = 1.0f;
    int   wht_block            = 0;
};

std::size_t moe_t3_hq_workspace_bytes(int H = 2048, int I = 512);

void moe_t3_hq_fused(
    const __nv_bfloat16* X,                       // [3, H] BF16
    const int* topk_ids,                          // [3, 8] int32
    const float* topk_weights,                    // [3, 8] FP32
    const float* shared_weights,                  // [3] FP32 (per-token sigmoid gate)
    const qwen4::q4sm::HqExpertWeights& gate_w,   // [256, I, H] HQ2 or HQ3
    const qwen4::q4sm::HqExpertWeights& up_w,     // [256, I, H] HQ2 or HQ3
    const qwen4::q4sm::HqExpertWeights& down_w,   // [256, H, I] HQ2 or HQ3
    const Nvfp4LinearView& shared_gate_w,         // [I, H] NVFP4
    const Nvfp4LinearView& shared_up_w,           // [I, H] NVFP4
    const Nvfp4LinearView& shared_down_w,         // [H, I] NVFP4
    __nv_bfloat16* Y_out,                         // [3, H] BF16 (may be nullptr if R_inout != nullptr)
    __nv_bfloat16* R_inout,                       // optional [3, 4, H] BF16 for fused Post-MoE HC inject
    const float* hc_inject,                       // optional [3, 4] FP32 HC inject weights
    void* workspace,
    int H = 2048,
    int I = 512,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// 3. Register-Resident Multi-Step .q4sm120 GDN (T=1..3) + 0-Bit-Diff 30L Rewind
//    - Matches exact .q4sm120 GDN contract:
//      * conv_state: [3, 8192] FP32 shift register, conv_w: [8192, 4] FP32
//      * ssm_a: [32] FP32 (already -exp(A_log)), dt_bias: [32] FP32
//      * gdn_norm: [128] FP32 head-wise RMSNorm + sigmoid(z) fused in registers!
//    - Reads 128x128 FP32 GDN state ONCE into registers, steps t=0..T-1, writes ONCE!
// -----------------------------------------------------------------------------
void q4sm_gdn_decode_tn_fused(
    const __nv_bfloat16* q,         // [T, 16, 128] BF16
    const __nv_bfloat16* k,         // [T, 16, 128] BF16
    const __nv_bfloat16* v,         // [T, 32, 128] BF16
    const float* g_decay,           // [T, 32] FP32 (precomputed log-decay <= 0)
    const float* beta,              // [T, 32] FP32 (precomputed sigmoid)
    const __nv_bfloat16* z_gate,    // [T, 32, 128] BF16 (nullptr to skip norm+gate)
    const float* gdn_norm_w,        // [128] FP32 (nullptr to skip norm+gate)
    const float* state_in,          // [32, 128, 128] FP32
    float* state_out,               // [32, 128, 128] FP32 (may alias state_in)
    __nv_bfloat16* out,             // [T, 32, 128] BF16
    int T,                          // 1..3
    float rms_eps = 1.0e-6f,
    float l2_eps  = qwen4::seq::kGdnL2NormEps,
    cudaStream_t stream = 0);

// Exact 30-Layer GDN + Conv1D Snapshot / Rewind Bank (0-bit-diff rollback!)
struct Q4smGdnStateBank30 {
    static constexpr int kNumGdnLayers = 30;
    static constexpr std::size_t kGdnLayerFloats  = 32u * 128u * 128u;  // 524,288 floats = 2.0 MiB
    static constexpr std::size_t kConvLayerFloats = 3u * 8192u;         // 24,576 floats  = 96 KiB
    static constexpr std::size_t kTotalGdnBytes   = static_cast<std::size_t>(kNumGdnLayers) * kGdnLayerFloats * sizeof(float);
    static constexpr std::size_t kTotalConvBytes  = static_cast<std::size_t>(kNumGdnLayers) * kConvLayerFloats * sizeof(float);

    float* live_gdn  = nullptr;     // [30, 32, 128, 128] FP32 (60.0 MiB)
    float* live_conv = nullptr;     // [30, 3, 8192] FP32      (2.8125 MiB)
    float* snap_gdn  = nullptr;     // [30, 32, 128, 128] FP32 (60.0 MiB)
    float* snap_conv = nullptr;     // [30, 3, 8192] FP32      (2.8125 MiB)
    int    num_gdn   = kNumGdnLayers;
    bool   owns_snap = false;

    void bind_live_and_alloc_snap(float* gdn_ptr, float* conv_ptr, int n_gdn = kNumGdnLayers);
    void free_snap();
};

// 30-layer GDN Replay Tape (~2.2 MiB): records per-layer pre-conv qkvz + g + beta during T=3 verify
struct Q4smGdnReplayTape {
    __nv_bfloat16* q_tape    = nullptr;  // [num_gdn, 3, 2048] BF16 (360 KiB)
    __nv_bfloat16* k_tape    = nullptr;  // [num_gdn, 3, 2048] BF16 (360 KiB)
    __nv_bfloat16* v_tape    = nullptr;  // [num_gdn, 3, 4096] BF16 (720 KiB)
    __nv_bfloat16* raw_qkv   = nullptr;  // [num_gdn, 3, 8192] BF16 (1.44 MiB) for exact conv1d shift replay
    float*         g_tape    = nullptr;  // [num_gdn, 3, 32] FP32   (11.25 KiB)
    float*         beta_tape = nullptr;  // [num_gdn, 3, 32] FP32   (11.25 KiB)
    int            num_gdn   = 30;
};

std::size_t q4sm_gdn_replay_tape_bytes(int num_gdn = 30);
Q4smGdnReplayTape q4sm_bind_gdn_replay_tape(void* base_ptr, int num_gdn = 30);

// 0-bit-diff Snapshot & Rewind + Exact Accepted-Step Replay (n_accepted in {0, 1, 2})
void q4sm_gdn_bank_snapshot(const Q4smGdnStateBank30& bank, cudaStream_t stream = 0);
void q4sm_gdn_bank_rewind(const Q4smGdnStateBank30& bank, cudaStream_t stream = 0);
void q4sm_gdn_bank_rewind_and_replay_accepted(
    const Q4smGdnStateBank30& bank,
    const Q4smGdnReplayTape& tape,
    int n_accepted,                 // 0, 1, or 2 accepted tokens (0-bit-diff vs sequential T=1!)
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// 4. Complete .q4sm120 T=3 Verification Scratchpad & Layer Step
// -----------------------------------------------------------------------------
struct Q4smMtpLayerDesc {
    bool is_qsa = false;

    // Hyper-Connections
    const float*    hc_attn_norm = nullptr;       // [8192] F32
    Nvfp4LinearView hc_attn_down_inject{};        // [260, 8192]
    Nvfp4LinearView hc_attn_up{};                 // [8192, 256]
    const float*    hc_ffn_norm = nullptr;        // [8192] F32
    Nvfp4LinearView hc_ffn_down_inject{};         // [260, 8192]
    Nvfp4LinearView hc_ffn_up{};                  // [8192, 256]

    // GDN
    Nvfp4LinearView      gdn_in_proj_qkvz{};      // [12288, 2048]
    const __nv_bfloat16* gdn_in_proj_ba = nullptr;// [64, 2048] BF16
    const float*         gdn_conv1d     = nullptr;// [8192, 4] F32
    const float*         gdn_ssm_a      = nullptr;// [32] F32
    const float*         gdn_dt_bias    = nullptr;// [32] F32
    const float*         gdn_norm       = nullptr;// [128] F32
    Nvfp4LinearView      gdn_out_proj{};          // [2048, 4096]

    // QSA
    Nvfp4LinearView qsa_q_proj{};                 // [8192, 2048]
    Nvfp4LinearView qsa_k_proj{};                 // [512, 2048]
    Nvfp4LinearView qsa_v_proj{};                 // [512, 2048]
    Nvfp4LinearView qsa_o_proj{};                 // [2048, 4096]
    const float*    qsa_q_norm = nullptr;         // [256] F32
    const float*    qsa_k_norm = nullptr;         // [256] F32

    // MoE
    const __nv_bfloat16* moe_router          = nullptr; // [256, 2048] BF16
    const float*         moe_shared_gate_inp = nullptr; // [2048] F32
    Nvfp4LinearView      moe_shared_gate{};             // [512, 2048]
    Nvfp4LinearView      moe_shared_up{};               // [512, 2048]
    Nvfp4LinearView      moe_shared_down{};             // [2048, 512]
    qwen4::q4sm::HqExpertWeights moe_routed_gate{};     // [256, 512, 2048]
    qwen4::q4sm::HqExpertWeights moe_routed_up{};       // [256, 512, 2048]
    qwen4::q4sm::HqExpertWeights moe_routed_down{};     // [256, 2048, 512]
};

struct Q4smVerifyT3Scratch {
    __nv_bfloat16* hc_xn        = nullptr;  // [3, 8192]
    __nv_bfloat16* hc_lo_inj    = nullptr;  // [3, 260]
    __nv_bfloat16* hc_lo        = nullptr;  // [3, 256]
    float*         hc_inject    = nullptr;  // [3, 4]
    __nv_bfloat16* hc_gate      = nullptr;  // [3, 8192]
    __nv_bfloat16* x_branch     = nullptr;  // [3, 2048]
    __nv_bfloat16* y_branch     = nullptr;  // [3, 2048]
    __nv_bfloat16* gdn_qkvz     = nullptr;  // [3, 12288]
    __nv_bfloat16* gdn_ba       = nullptr;  // [3, 64]
    __nv_bfloat16* gdn_z        = nullptr;  // [3, 4096]
    __nv_bfloat16* gdn_o        = nullptr;  // [3, 4096]
    __nv_bfloat16* qsa_q_full   = nullptr;  // [3, 8192]
    __nv_bfloat16* qsa_k_raw    = nullptr;  // [3, 512]
    __nv_bfloat16* qsa_v_raw    = nullptr;  // [3, 512]
    __nv_bfloat16* qsa_q        = nullptr;  // [3, 4096]
    __nv_bfloat16* qsa_gate     = nullptr;  // [3, 4096]
    __nv_bfloat16* qsa_o        = nullptr;  // [3, 4096]
    void*          qsa_splitk_ws = nullptr;
    float*         router_logits = nullptr; // [3, 256]
    int*           router_cnt    = nullptr; // [1]
    int*           topk_ids      = nullptr; // [3, 8]
    float*         topk_weights  = nullptr; // [3, 8]
    float*         shared_w      = nullptr; // [3]
    void*          moe_t3_ws     = nullptr;
    Q4smGdnReplayTape replay_tape{};
};

std::size_t q4sm_verify_t3_scratch_bytes(int num_gdn = 30);
Q4smVerifyT3Scratch q4sm_bind_verify_t3_scratch(void* base_ptr, int num_gdn = 30);

// Execute 1 complete .q4sm120 layer in T=3 verification mode (CUDA Graph safe!)
// If `override_topk_ids != nullptr`, still executes the real Router kernel, then uses
// `override_topk_ids` / `override_topk_weights` for controlled multi-scenario benchmarks.
void q4sm_layer_verify_t3_step(
    __nv_bfloat16* R_inout,                 // [3, 4, 2048] BF16 (in-place updated)
    const Q4smMtpLayerDesc& lw,
    float* gdn_state,                       // [32, 128, 128] FP32 (ignored if QSA)
    float* gdn_conv_state,                  // [3, 8192] FP32 (ignored if QSA)
    __nv_bfloat16* qsa_k_cache,             // [max_seq, 2, 256] BF16 (ignored if GDN)
    __nv_bfloat16* qsa_v_cache,             // [max_seq, 2, 256] BF16 (ignored if GDN)
    int pos_offset,                         // sequence position of token t=0
    int gdn_layer_idx,                      // 0..num_gdn-1 (indexes replay tape)
    Q4smVerifyT3Scratch& sc,
    float rms_eps = 1.0e-6f,
    float rope_theta = 1.0e7f,
    const int* override_topk_ids = nullptr,
    const float* override_topk_weights = nullptr,
    cudaStream_t stream = 0);

// Final Output HC (T=1..3): R[T, 4, 2048] -> x_final[T, 2048]
void q4sm_output_hc_tn(
    const __nv_bfloat16* R_in,              // [T, 4, 2048] BF16
    const float* norm_w,                    // [8192] F32
    const Nvfp4LinearView& down_w,          // [256, 8192] NVFP4
    const Nvfp4LinearView& up_w,            // [8192, 256] NVFP4
    __nv_bfloat16* x_out,                   // [T, 2048] BF16
    Q4smVerifyT3Scratch& sc,
    int T,
    float rms_eps = 1.0e-6f,
    cudaStream_t stream = 0);

}  // namespace qwen4::q4sm_mtp
