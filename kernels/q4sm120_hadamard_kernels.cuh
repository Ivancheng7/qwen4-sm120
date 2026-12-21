#pragma once

#include "qwen4_sm120/q4sm120_format.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// =============================================================================
// .q4sm120 Hardware-Native sm_120a Hadamard + LUT-Free HQ2/HQ3 + P2/P3/P4 Kernels
//
// Core linkage: libcudart ONLY (zero cuBLAS / cuDNN / CUTLASS / FlashInfer).
// Every kernel compiles with 0 B stack frame, 0 spill stores, 0 spill loads.
//
// Wave-1 Grand Convergence Highlights:
//   1. Register-level orthonormal Walsh-Hadamard Transform (WHT-32 / WHT-64)
//      via __shfl_xor_sync (0 B SMEM, < 1 us on single-token decode), fused
//      directly into Decode & Prefill SMEM staging (0 standalone WHT launches!).
//   2. P3 Zero-I2F lop3.b32 0xEA FP16x2 HQ2_G32 & HQ3_G32 Decode with L2::256B
//      prefetch + st.global.cg + fused Post-MoE HC Residual Inject (-40L/tok!).
//   3. P2 Format-Agnostic Decode Fusions (-449L/tok!):
//      - hc_post_combine_rmsnorm_fused_t1          (-79L)
//      - gemv_nvfp4_hc_down_silu_split_t1          (-80L)
//      - gemv_nvfp4_hc_up_pre_gate_mean_t1         (-80L)
//      - gdn_in_proj_ba_gate_fused_t1              (-30L)
//      - gdn_decode_norm_sigmoid_gate_fused_t1     (-30L)
//      - gemv_nvfp4_qsa_qkv_fused_t1               (-20L)
//      - gemv_nvfp4_gated_input_t1                 (-10L)
//      - gemv_nvfp4_shared_gate_up_silu_fused_t1   (-120L)
//   4. Fused Hadamard HQ2_G32 / HQ3_G32 & W4A16 NVFP4 Tensor Core MMA Prefill
//      (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, 0 global dequant buf).
// =============================================================================

namespace qwen4::q4sm {

// -----------------------------------------------------------------------------
// 1. Standalone Orthonormal Walsh-Hadamard Transform (WHT-32 / WHT-64)
// -----------------------------------------------------------------------------
void wht_f32(
    const float* in,
    float* out,
    int rows,
    int K,
    int wht_block,
    cudaStream_t stream = 0);

void wht_bf16(
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int rows,
    int K,
    int wht_block,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// 2. Single-Matrix Decode GEMV (T = 1, raw .q4sm120 zero-copy layout, L2::256B)
// -----------------------------------------------------------------------------
void gemv_nvfp4_raw_bf16(
    const __nv_bfloat16* x,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* y,
    int N,
    int K,
    int wht_block = 0,
    cudaStream_t stream = 0);

// Exact FP32-output NVFP4 GEMV (for high-precision LM-Head logits in --dump-equiv / --dump-golden!)
void gemv_nvfp4_raw_f32(
    const __nv_bfloat16* x,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    float* y_f32,
    int N,
    int K,
    cudaStream_t stream = 0);

void gemv_hq2_g32_bf16(
    const __nv_bfloat16* x,
    const std::uint8_t* W_q2,
    const std::uint16_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* y,
    int N,
    int K,
    int wht_block = 64,
    cudaStream_t stream = 0);

void gemv_hq3_g32_bf16(
    const __nv_bfloat16* x,
    const std::uint8_t* W_qlo,
    const std::uint8_t* W_qhi,
    const std::uint16_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* y,
    int N,
    int K,
    int wht_block = 64,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// 3. P3 Fused 8-Expert Batched MoE Decode (Zero-I2F lop3.b32 FP16x2 + L2::256B
//    + st.global.cg + Optional Fused Post-MoE HC Residual Inject!)
// -----------------------------------------------------------------------------
struct HqExpertWeights {
    std::uint32_t dtype        = qwen4::fmt::Q4SM120_DTYPE_HQ2_G32;
    int           wht_block    = 64;
    const std::uint8_t*  data  = nullptr;
    const std::uint8_t*  aux   = nullptr;
    const std::uint16_t* scales = nullptr;
    float         tensor_scale = 1.0f;
    std::uint64_t data_stride  = 0;
    std::uint64_t aux_stride   = 0;
    std::uint64_t scale_stride = 0;
};

void moe_decode_hq_gate_up_silu(
    const __nv_bfloat16* x,
    const int* expert_ids,
    const HqExpertWeights& gate_w,
    const HqExpertWeights& up_w,
    __nv_bfloat16* inter_out,
    int top_k,
    int H,
    int I,
    cudaStream_t stream = 0);

// If R_hc_inout != nullptr && hc_inject_4 != nullptr: fuses Post-MoE HC Residual
// Combine (R_hc[c, d] += 2 * sigmoid(inject[c]) * y_moe[d]) directly into epilogue (-40L/tok!)
// and optionally skips writing y_out if y_out == nullptr!
void moe_decode_hq_down_reduce(
    const __nv_bfloat16* inter_in,
    const int* expert_ids,
    const float* expert_weights,
    const HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,
    const float* shared_weight,
    __nv_bfloat16* y_out,
    int top_k,
    int H,
    int I,
    cudaStream_t stream = 0,
    __nv_bfloat16* R_hc_inout = nullptr,
    const float* hc_inject_4 = nullptr);

// -----------------------------------------------------------------------------
// 4. P2 Format-Agnostic Decode Fusions (T = 1, Zero Spills, -449 Launches/tok!)
// -----------------------------------------------------------------------------

// P2-1: Fused Post-Block HC Residual Combine + Next 4-Stream Grouped RMSNorm (-79L/tok!)
void hc_post_combine_rmsnorm_fused_t1(
    __nv_bfloat16* R_inout,              // [4, 2048]
    const __nv_bfloat16* y_prev,         // [2048] (if nullptr, skips combine and only runs RMSNorm)
    const float* inject_prev,            // [4]
    const float* w_norm_next,            // [4, 2048]
    __nv_bfloat16* xn_out,               // [4, 2048]
    float eps,
    cudaStream_t stream = 0);

// Fused HC Down+Inject NVFP4 GEMV [260 or 256, 8192] + SiLU(v*0.25) + Inject*0.25 (-80L/tok!)
void gemv_nvfp4_hc_down_silu_split_t1(
    const __nv_bfloat16* xn,             // [8192]
    const std::uint8_t* W_fp4,           // [N_total, 4096]
    const std::uint8_t* W_scales,        // [N_total, 512]
    float tensor_scale,
    __nv_bfloat16* lo_out,               // [256]
    float* inject_out,                   // [4] (nullptr for output_hc)
    int N_total,                         // 260 or 256
    int K,                               // 8192
    cudaStream_t stream = 0);

// Fused HC Up NVFP4 GEMV [8192, 256] + 4-Stream Pre-Gate Mean -> x_branch [2048] (-80L/tok!)
void gemv_nvfp4_hc_up_pre_gate_mean_t1(
    const __nv_bfloat16* lo,             // [256]
    const std::uint8_t* W_fp4,           // [8192, 128]
    const std::uint8_t* W_scales,        // [8192, 16]
    float tensor_scale,
    const __nv_bfloat16* xn,             // [4, 2048]
    __nv_bfloat16* x_out,                // [2048]
    cudaStream_t stream = 0);

// P2-2: Fused GDN in_proj_ba [64, 2048] BF16 GEMV + beta/g Gate Compute (-30L/tok!)
void gdn_in_proj_ba_gate_fused_t1(
    const __nv_bfloat16* x,              // [2048]
    const __nv_bfloat16* W_ba,           // [64, 2048]
    const float* ssm_a,                  // [32]
    const float* dt_bias,                // [32]
    float* g_out,                        // [32]
    float* beta_out,                     // [32]
    cudaStream_t stream = 0);

// P2-3: Fused GDN Decode (32x128x128 FP32 state) + Head RMSNorm(128) + Sigmoid(z) (-30L/tok!)
void gdn_decode_norm_sigmoid_gate_fused_t1(
    const __nv_bfloat16* q,              // [2048] (16 heads x 128)
    const __nv_bfloat16* k,              // [2048] (16 heads x 128)
    const __nv_bfloat16* v,              // [4096] (32 heads x 128)
    const float* g,                      // [32]
    const float* beta,                   // [32]
    const __nv_bfloat16* z,              // [4096]
    const float* ssm_norm,               // [128]
    float* state_inout,                  // [32, 128, 128] FP32
    __nv_bfloat16* out,                  // [4096]
    float rms_eps,
    float l2_eps,
    cudaStream_t stream = 0);

// Exact Register-Resident Multi-Token GDN + Fused Head RMSNorm(128) + Sigmoid(z)
// Loads state_inout ONCE, steps t=0..T-1 bit-identically to T x gdn_decode_norm_sigmoid_gate_fused_t1, stores ONCE!
void gdn_prefill_exact_norm_sigmoid_fused(
    const __nv_bfloat16* q,              // [T, 2048]
    const __nv_bfloat16* k,              // [T, 2048]
    const __nv_bfloat16* v,              // [T, 4096]
    const float* g,                      // [T, 32]
    const float* beta,                   // [T, 32]
    const __nv_bfloat16* z,              // [T, 4096]
    const float* ssm_norm,               // [128]
    float* state_inout,                  // [32, 128, 128] FP32
    __nv_bfloat16* out,                  // [T, 4096]
    int T,
    float rms_eps,
    float l2_eps,
    cudaStream_t stream = 0);

// Fused QSA Q[8192]+K[512]+V[512] Single-Launch NVFP4 GEMV (-20L/tok!)
void gemv_nvfp4_qsa_qkv_fused_t1(
    const __nv_bfloat16* x,              // [2048]
    const std::uint8_t* Wq_fp4, const std::uint8_t* Wq_sc, float q_ts,
    const std::uint8_t* Wk_fp4, const std::uint8_t* Wk_sc, float k_ts,
    const std::uint8_t* Wv_fp4, const std::uint8_t* Wv_sc, float v_ts,
    __nv_bfloat16* q_out,                // [8192]
    __nv_bfloat16* k_out,                // [512]
    __nv_bfloat16* v_out,                // [512]
    cudaStream_t stream = 0);

// Fused Sigmoid-Gate Input + NVFP4 GEMV (for QSA o_proj [2048, 4096], -10L/tok!)
void gemv_nvfp4_gated_input_t1(
    const __nv_bfloat16* x,              // [K]
    const __nv_bfloat16* gate,           // [K]
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* y,                    // [N]
    int N,
    int K,
    cudaStream_t stream = 0);

// Fused Shared Expert Gate[512,2048] + Up[512,2048] + SiLU + Shared Gate Scalar (-120L/tok!)
void gemv_nvfp4_shared_gate_up_silu_fused_t1(
    const __nv_bfloat16* x,              // [2048]
    const std::uint8_t* Wg_fp4, const std::uint8_t* Wg_sc, float g_ts,
    const std::uint8_t* Wu_fp4, const std::uint8_t* Wu_sc, float u_ts,
    const float* shared_gate_inp,        // [2048] F32
    __nv_bfloat16* act_out,              // [512]
    float* shared_w_out,                 // [1]
    cudaStream_t stream = 0);

// Fast GPU Argmax over BF16 logits [V] -> d_best_idx[1]
void argmax_bf16_t1(
    const __nv_bfloat16* logits,
    int V,
    int* d_best_idx,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// 5. Tensor Core MMA Prefill (mma.sync.m16n8k16 FP16, Inline WHT + 0-LUT Dequant)
// -----------------------------------------------------------------------------
void gemm_hq_mma_bf16(
    const __nv_bfloat16* X,
    const std::uint8_t* W_data,
    const std::uint8_t* W_aux,
    const std::uint16_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* Y,
    int M,
    int N,
    int K,
    std::uint32_t dtype,
    int wht_block = 64,
    cudaStream_t stream = 0);

void gemm_nvfp4_w4a16_mma_bf16(
    const __nv_bfloat16* X,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* Y,
    int M,
    int N,
    int K,
    int wht_block = 0,
    cudaStream_t stream = 0);

// Fused Prefill HC Down+Inject W4A16 MMA + FP32 SiLU(v*0.25) + FP32 Inject*0.25
void gemm_nvfp4_w4a16_hc_down_silu_split(
    const __nv_bfloat16* xn,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* lo_out,
    float* inject_out,
    int M,
    int N_total,
    int K,
    cudaStream_t stream = 0);

// Fused Prefill HC Up W4A16 MMA + FP32 Sigmoid(gate) -> gate_sig_f32 [M, 8192]
void gemm_nvfp4_w4a16_hc_up_sigmoid_f32(
    const __nv_bfloat16* lo,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    float* gate_sig_f32,
    int M,
    int N,
    int K,
    cudaStream_t stream = 0);

// Fused Prefill QSA Sigmoid-Gated Input + NVFP4 W4A16 MMA (exact parity with gemv_nvfp4_gated_input_t1!)
void gemm_nvfp4_w4a16_gated_input_mma_bf16(
    const __nv_bfloat16* X,
    const __nv_bfloat16* Gate,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* Y,
    int M,
    int N,
    int K,
    cudaStream_t stream = 0);

// Fused Prefill Shared Expert Gate+Up+SiLU NVFP4 W4A16 MMA (exact FP32 parity with shared_gate_up_silu_fused_t1!)
void gemm_nvfp4_w4a16_gate_up_silu_mma_bf16(
    const __nv_bfloat16* X,
    const std::uint8_t* Wg_fp4, const std::uint8_t* Wg_sc, float g_ts,
    const std::uint8_t* Wu_fp4, const std::uint8_t* Wu_sc, float u_ts,
    __nv_bfloat16* Y,
    int M,
    int N,
    int K,
    cudaStream_t stream = 0);

// Exact FP32-output BF16 Tensor Core GEMM (for Prefill MoE Router & GDN in_proj_ba!)
void gemm_bf16_to_f32_mma(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    float* Y_f32,
    int M,
    int N,
    int K,
    cudaStream_t stream = 0);

struct HqMoePrefillTile {
    int expert_id;
    int perm_start;
    int count;
};

struct HqMoePrefillWorkspace {
    int* expert_counts   = nullptr;
    int* expert_offsets  = nullptr;
    int* expert_cursor   = nullptr;
    int* perm_to_slot    = nullptr;
    int* slot_to_perm    = nullptr;
    int* num_m_tiles     = nullptr;
    HqMoePrefillTile* tiles = nullptr;
    __nv_bfloat16* x_perm     = nullptr;
    __nv_bfloat16* inter_perm = nullptr;
    float*         down_perm  = nullptr;
    int max_tokens  = 0;
    int num_experts = 0;
    int top_k       = 0;
    int max_m_tiles = 0;
};

std::size_t hq_moe_prefill_workspace_bytes(int max_tokens, int num_experts, int top_k, int H, int I);
HqMoePrefillWorkspace hq_moe_prefill_bind_workspace(
    void* base_ptr, int max_tokens, int num_experts, int top_k, int H, int I);

void moe_prefill_hq_routed_tc(
    const __nv_bfloat16* x_in,
    const int* topk_ids,
    const float* topk_weights,
    const HqExpertWeights& gate_w,
    const HqExpertWeights& up_w,
    const HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,
    const float* shared_weights,
    __nv_bfloat16* y_out,
    HqMoePrefillWorkspace& ws,
    int T,
    int num_experts,
    int top_k,
    int H,
    int I,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// 6. General Helpers & Exact Dequantizers
// -----------------------------------------------------------------------------
void gemv_bf16_raw(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream = 0);

void rmsnorm_f32w_bf16(
    const __nv_bfloat16* x,
    const float* w,
    __nv_bfloat16* y,
    int T,
    int D,
    float eps,
    cudaStream_t stream = 0);

void dequant_hq2_g32_to_f32(
    const std::uint8_t* W_q2,
    const std::uint16_t* W_scales,
    float tensor_scale,
    float* out,
    int N,
    int K,
    cudaStream_t stream = 0);

void dequant_hq3_g32_to_f32(
    const std::uint8_t* W_qlo,
    const std::uint8_t* W_qhi,
    const std::uint16_t* W_scales,
    float tensor_scale,
    float* out,
    int N,
    int K,
    cudaStream_t stream = 0);

void dequant_nvfp4_to_f32(
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    float* out,
    int N,
    int K,
    cudaStream_t stream = 0);

}  // namespace qwen4::q4sm
