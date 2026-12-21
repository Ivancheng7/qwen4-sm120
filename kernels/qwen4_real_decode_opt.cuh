#pragma once

#include "qwen4_real_loader.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// =============================================================================
// High-Throughput Zero-cuBLAS sm_120a Decode Kernels for Real Qwen4-35B-A3B
//
// Paradigm:
//   - On-the-fly FP32 -> BlockQ8_1 activation quantization fused directly into
//     norm/gate/silu epilogues (zero extra launches, 40 B / 32 elements)
//   - Hardware INT8 SIMD dot-product (`__dp4a`) + branchless two's-complement
//     sign negation (`__vsub4` + `__vcmpne4` / `c_ksigns64`) across ALL 6 GGUF
//     quant formats (`Q6_K`, `Q5_K`, `Q8_0`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`)
//   - 8 lanes per 256-elem superblock (1 warp = 4 superblocks = 1,024 weights/step)
//     with SMEM-cached `BlockQ8_1` inputs & multi-row register reuse (`R=2..4`)
//   - Fused 2-launch 8+1 MoE Decode (144-CTA R=4 Gate+Up+SiLU->Q8_1 + 256-CTA
//     zero-loop 16-lane/row Down+Reduce)
//   - Fused 248,320-vocab Q6_K LM Head + Argmax (single pass, no 1 MiB write)
//
// Core library linkage: libcudart ONLY (zero cuBLAS/cuDNN/CUTLASS/FlashInfer).
// =============================================================================

namespace qwen4::real::opt {

struct alignas(8) BlockQ8_1 {
    float d;            // max_abs / 127.0f
    float s;            // d * sum(qs[0..31])
    std::int8_t qs[32]; // quantized int8 activations
};
static_assert(sizeof(BlockQ8_1) == 40, "BlockQ8_1 must be 40 bytes");

// Quantize FP32 [K] -> BlockQ8_1 [K/32] (standalone fallback when needed)
void opt_quantize_q8_1(
    const float* x,
    BlockQ8_1* x_q8,
    int K,
    cudaStream_t stream = 0);

// Fast DP4A Quantized Decode GEMV (M = 1): y[N] = W[N, K] @ x_q8[K/32]
// Supports Q6_K, Q5_K, Q8_0, plus fast vectorized F32/BF16 fallback using x_f32.
void opt_decode_linear_q8(
    const BlockQ8_1* x_q8,
    const float* x_f32,          // used only if W is F32 or BF16
    const GgufTensorView& w,
    float* y,
    cudaStream_t stream = 0);

// Fused Q6_K Decode GEMV + HC Post-Combine (eliminates 40x hc_post_combine launches!)
// res_hc[c * 2048 + row] += 2 * sigmoid(hc_inject[c]) * (W @ x_q8)[row]
void opt_decode_linear_q8_hc_post(
    const BlockQ8_1* x_q8,
    const float* x_f32,
    const GgufTensorView& w,
    const float* hc_inject,      // [4]
    float* res_hc,               // [4, 2048]
    float* scratch_y,            // [2048] fallback only if W != Q6_K
    cudaStream_t stream = 0);

// Fused HC Up (Q6_K [8192, 256]) + Sigmoid Gate + Mean + BlockQ8_1 Emission!
// Eliminates 81 launches + 81x 64KB hc_gate DRAM roundtrip & reuses lo_q8 in regs 16x!
void opt_hc_up_gate_mean_q8(
    const BlockQ8_1* lo_q8,      // [8] blocks (256 dims)
    const float* xn,             // [4, 2048]
    const GgufTensorView& hc_up_w, // Q6_K [8192, 256]
    float* mixed_f32_out,        // [2048]
    BlockQ8_1* mixed_q8_out,     // [64] blocks
    float* hc_gate_scratch,      // [8192] fallback only if W != Q6_K
    cudaStream_t stream = 0);

// Fused Hyper-Connections (M = 1) with direct BlockQ8_1 emission (0 extra launches!)
void opt_hc_grouped_rmsnorm_q8(
    const float* res_hc,         // [4, 2048]
    const float* w_norm,         // [8192]
    float* xn_f32_out,           // [8192]
    BlockQ8_1* xn_q8_out,        // [256] blocks
    float eps,
    cudaStream_t stream = 0);

void opt_hc_silu_split_scale_q8(
    const float* lo_inject,      // [260] or [256]
    BlockQ8_1* lo_q8_out,        // [8] blocks (256 dims)
    float* inject_out,           // [4] optional
    cudaStream_t stream = 0);

void opt_hc_pre_gate_mean_q8(
    const float* xn,             // [4, 2048]
    const float* gate,           // [4, 2048]
    float* mixed_f32_out,        // [2048]
    BlockQ8_1* mixed_q8_out,     // [64] blocks
    cudaStream_t stream = 0);

// Fused GDN output RMSNorm + Sigmoid Gate -> direct BlockQ8_1[128] for ssm_out!
void opt_gdn_norm_sigmoid_gate_q8(
    const __nv_bfloat16* attn_out, // [32, 128]
    const float* ssm_norm,         // [128]
    const float* z,                // [32, 128]
    BlockQ8_1* out_q8,             // [128] blocks (4096 dims)
    float eps,
    cudaStream_t stream = 0);

// Fused QSA Attend + Sigmoid Gate -> direct BlockQ8_1[128] for attn_output!
void opt_qsa_attend_gate_q8(
    const float* q,                // [16, 256]
    const __nv_bfloat16* k_cache,  // [max_seq, 2, 256]
    const __nv_bfloat16* v_cache,  // [max_seq, 2, 256]
    const float* gate,             // [16, 256]
    BlockQ8_1* out_q8,             // [128] blocks (4096 dims)
    const int* d_pos_offset,
    cudaStream_t stream = 0);

// Fast 2-Warp Fused Top-8 MoE Router + Shared-Expert Gate Scalar (0 __syncthreads()!)
// Warp 0: top-8 softmax over 256 logits; Warp 1: sigmoid(dot(x_f32, shexp_gate_w))!
void opt_moe_router_topk8(
    const float* router_logits,
    const float* x_f32,          // optional [2048]; if non-null computes *shexp_gate_out in parallel!
    const float* shexp_gate_w,   // optional [2048]
    int* topk_ids,
    float* topk_weights,
    float* shexp_gate_out,       // optional [1]
    cudaStream_t stream = 0);

// Fused 2-Launch 8+1 Expert DP4A MoE Decode (M = 1) + Fused HC Post-Combine!
//   - Launch 1: 144 CTAs (R=4 rows/warp), SMEM x_q8[64], IQ2_XS/IQ2_S/Q8_0 DP4A
//               Gate+Up+SiLU -> directly writes inter_q8[9 * 16] (5.76 KiB)
//   - Launch 2: 256 CTAs (2 rows/warp, 16 lanes/row, ZERO K-loop!), SMEM inter_q8,
//               IQ2_S/IQ3_XXS/Q8_0 DP4A Down + Weighted Reduce + Fused HC Post-Combine!
void opt_moe_decode_fused_hc(
    const BlockQ8_1* x_q8,             // [64] blocks (2048 dims)
    const float* x_f32,                // [2048] (for shexp gate dot)
    const int* topk_ids,               // [8]
    const float* topk_weights,         // [8]
    const GgufTensorView& gate_exps,   // [2048, 512, 256] IQ2_XS / IQ2_S
    const GgufTensorView& up_exps,     // [2048, 512, 256] IQ2_XS / IQ2_S
    const GgufTensorView& down_exps,   // [512, 2048, 256] IQ2_S / IQ3_XXS
    const GgufTensorView& gate_shexp,  // [2048, 512] Q8_0
    const GgufTensorView& up_shexp,    // [2048, 512] Q8_0
    const GgufTensorView& down_shexp,  // [512, 2048] Q8_0
    const float* shexp_gate_w,         // [2048] F32
    BlockQ8_1* inter_q8_scratch,       // [9 * 16] blocks (5,760 B)
    float* shexp_gate_scalar,          // [1]
    const float* hc_inject,            // [4] (if non-null, fuses HC post-combine into res_hc!)
    float* res_hc_or_out,              // [4, 2048] if hc_inject!=nullptr, else [2048]
    cudaStream_t stream = 0);

// Fused 248,320-vocab Q6_K LM Head + 2-Stage Block Argmax (zero 1 MiB logit DRAM write!)
//   - partial_vals / partial_ids: [1024] scratch floats/ints
void opt_lm_head_argmax_q6_k(
    const BlockQ8_1* x_q8,             // [64] blocks (2048 dims)
    const GgufTensorView& output_w,    // Q6_K [2048, 248320]
    float* partial_vals,               // [>= 2048] scratch
    int*   partial_ids,                // [>= 2048] scratch
    int*   out_token_id,               // [1]
    float* out_max_val,                // [1]
    cudaStream_t stream = 0);

}  // namespace qwen4::real::opt
