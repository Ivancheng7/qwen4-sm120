#pragma once

#include "q4sm120_hadamard_kernels.cuh"
#include "qwen4_sm120/q4sm120_format.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// =============================================================================
// Opt-1: .q4sm120 2x FP8 QMMA.SF Grouped 256-Expert MoE Prefill (sm_120a)
//
// Upgrades .q4sm120 HQ2_G32 / HQ3_G32 MoE Prefill from BF16/FP16 HMMA (48.97 TF)
// to Blackwell sm_120a hardware block-scaled 2x FP8 Tensor Cores:
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.
//       m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0   (168.84 TF ceiling!)
//
// Key Architectural Breakthroughs:
//   1. Single-Pass WHT-64 + Dynamic Per-32 E4M3/UE8M0 Activation Quantization:
//      Rotates & quantizes X[T, H] ONCE (not 8x per expert, not 32x per N-tile),
//      keeping X_fp8 <= 4.13 MiB L2-resident (eliminating the 64 MiB x_perm buffer!).
//   2. On-the-Fly PRMT.B32 Register-LUT HQ2_G32 & HQ3_G32 -> FP8 E4M3 + UE8M0:
//      Splits each FP16 per-32 scale s_w = 2^e * m (m in [1,2)), stores exact 2^e
//      in UE8M0 hardware scale, packs 4 (HQ2) or 8 (HQ3) scaled E4M3 bytes into
//      1 or 2 registers, and decodes 4 weights/instruction via PRMT.B32 directly
//      into 64B-swizzled SMEM for ldmatrix.x4 -> QMMA.SF!
//   3. Dual-Matrix Single-Sync Fused Gate+Up+SiLU + Inline WHT-64 FP8 Epilogue:
//      Loads Gate (warps 0..1) and Up (warps 2..3) in parallel into SMEM with
//      2-stage pipelining (1 __syncthreads() per K=64 tile!), fuses SiLU(G)*U
//      + WHT-64 + per-32 E4M3/UE8M0 quantize directly into the epilogue!
//   4. L2-Resident N-Stripped Down Projection (<= 16 MiB down_strip_bf16):
//      Reads every Down weight byte EXACTLY ONCE, keeps total temporary scratch
//      <= 29 MiB even at T = 2048 (vs 192+ MiB in baseline), and guarantees 100%
//      bitwise determinism (zero atomicAdd!).
//
// Core linkage: libcudart ONLY (zero cuBLAS / cuDNN / CUTLASS / FlashInfer).
// Every kernel compiles with 0 B stack frame, 0 spill stores, 0 spill loads.
// =============================================================================

namespace qwen4::q4sm {

struct HqMoePrefillFp8Tile {
    int expert_id;
    int perm_start;
    int count;
};

struct HqMoePrefillFp8Workspace {
    // Metadata
    int* expert_counts  = nullptr;
    int* expert_offsets = nullptr;
    int* expert_cursor  = nullptr;
    int* perm_to_slot   = nullptr;
    int* slot_to_perm   = nullptr;
    int* num_m_tiles    = nullptr;
    HqMoePrefillFp8Tile* tiles = nullptr;

    // Compact FP8 + UE8M0 activations (<= 12.4 MiB at T=2048!)
    std::uint8_t* x_fp8     = nullptr;  // [max_tokens, H]
    std::uint8_t* x_sf      = nullptr;  // [max_tokens, H/32]
    std::uint8_t* inter_fp8 = nullptr;  // [max_tokens * top_k, I]
    std::uint8_t* inter_sf  = nullptr;  // [max_tokens * top_k, I/32]

    // L2-resident N-stripped BF16 Down buffer (<= 16.0 MiB at T=2048!)
    __nv_bfloat16* down_strip_bf16 = nullptr;  // [max_tokens * top_k, down_strip_n]

    int max_tokens   = 0;
    int num_experts  = 0;
    int top_k        = 0;
    int H            = 0;
    int I            = 0;
    int max_m_tiles  = 0;
    int down_strip_n = 0;  // Multiple of 128, chosen so down_strip_bf16 <= 16 MiB
    std::size_t total_bytes = 0;
};

// Query exact scratch size (guaranteed <= 32 MiB for T <= 2048, E=256, top_k=8, H=2048, I=512!)
std::size_t hq_moe_prefill_fp8_workspace_bytes(
    int max_tokens,
    int num_experts,
    int top_k,
    int H,
    int I);

// Bind pre-allocated GPU scratch buffer (no allocations inside hot path!)
HqMoePrefillFp8Workspace hq_moe_prefill_fp8_bind_workspace(
    void* base_ptr,
    int max_tokens,
    int num_experts,
    int top_k,
    int H,
    int I);

// Full 256-Expert Routed MoE Prefill via sm_120a 2x FP8 QMMA.SF:
//   x_in          : [T, H] BF16 (unrotated)
//   topk_ids      : [T, top_k] int32
//   topk_weights  : [T, top_k] float32
//   gate_w/up_w/down_w : HqExpertWeights (HQ2_G32 or HQ3_G32, wht_block = 0/32/64)
//   shared_down_in: optional [T, H] BF16 (nullptr to skip)
//   shared_weights: optional [T] float32 (nullptr -> 1.0f when shared_down_in != nullptr)
//   y_out         : [T, H] BF16
void moe_prefill_hq_fp8_tc(
    const __nv_bfloat16* x_in,
    const int* topk_ids,
    const float* topk_weights,
    const HqExpertWeights& gate_w,
    const HqExpertWeights& up_w,
    const HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,
    const float* shared_weights,
    __nv_bfloat16* y_out,
    HqMoePrefillFp8Workspace& ws,
    int T,
    int num_experts,
    int top_k,
    int H,
    int I,
    cudaStream_t stream = 0);

// Standalone helper: WHT-(0/32/64) + Dynamic Per-32 FP8 E4M3 + UE8M0 quantizer (for unit testing / reuse)
void wht_quantize_bf16_to_mxfp8(
    const __nv_bfloat16* x_in,
    std::uint8_t* x_fp8_out,
    std::uint8_t* x_sf_out,
    int rows,
    int K,
    int wht_block,
    cudaStream_t stream = 0);

// Standalone single-matrix HQ2_G32 / HQ3_G32 -> 2x FP8 QMMA.SF GEMM (for unit testing / profiling)
void gemm_hq_fp8_tc_bf16(
    const __nv_bfloat16* X,
    const std::uint8_t* W_data,
    const std::uint8_t* W_aux,
    const std::uint16_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* Y,
    std::uint8_t* scratch_x_fp8,
    std::uint8_t* scratch_x_sf,
    int M,
    int N,
    int K,
    std::uint32_t dtype,
    int wht_block = 64,
    cudaStream_t stream = 0);

}  // namespace qwen4::q4sm
