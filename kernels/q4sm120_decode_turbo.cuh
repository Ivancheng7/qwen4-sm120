#pragma once

#include "qwen4_sm120/q4sm120_format.h"
#include "q4sm120_hadamard_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// =============================================================================
// Opt-2: .q4sm120 Decode Bandwidth Turbo Kernels (sm_120a, Zero-cuBLAS)
//
// Core library linkage: libcudart ONLY (zero cuBLAS / cuDNN / CUTLASS / FlashInfer).
// Every kernel compiles with 0 B stack frame, 0 spill stores, 0 spill loads.
//
// Three White-Box Breakthroughs over Wave-1 q4sm120_hadamard_kernels:
//   1. Turbo 8-Expert HQ2_G32 & HQ3_G32 MoE Decode (219-249 -> 320-360+ GB/s):
//      - Variant A (FP16x2 Acc): Accumulates 16 half2s/group in ONE half2 reg
//        (cuts HADD2.F32 by 8x & FADD by 12x; cos >= 0.999998!).
//      - Variant B (8-Strided Q8_1 DP4A): Inline WHT-64 -> 8-strided BlockQ8_1
//        SMEM staging + hardware IDP.4A.S8.S8 (__dp4a) directly on packed 2-bit
//        and 2+1-bit bitplanes (cuts static insts 5-7x, ~36 regs, 100% sm_120
//        occupancy, cos >= 0.99995!).
//      - Software-pipelined multi-expert Down+Reduce + Fused Post-MoE HC Inject.
//   2. Dynamic Routing-Entropy 2+1 Bitplane Pruning for HQ3_G32 (0 Extra VRAM):
//      - GPU-side Top-2 weight share check (0 host sync, CUDA-Graph safe!).
//      - When Top-2 weight share > threshold (peaked routing), Top-2 experts
//        read full 3-bit (q_lo + q_hi + scales, 3.50 bpw) while tail experts
//        Top-3..8 skip the 2-bit data plane and read ONLY the 1-bit MSB sign
//        plane aux (q_hi + scales, 1.50 bpw -> 43% total MoE traffic cut!).
//      - Automatically falls back to exact full 3-bit on flat routing!
//   3. Turbo NVFP4 Decode (337 -> 380-405+ GB/s):
//      - Raw zero-copy SMEM half2 staging + pure half2 group accumulator +
//        4-row/warp MLP (eliminates 48 BF16->FP16 convs & 64 HADD2.F32/iter!).
//      - Optional Tile-4x256 interleaved fp4+scales layout for contiguous DRAM
//        bursts with zero separate scale-table cache-line misses.
// =============================================================================

namespace qwen4::q4sm_turbo {

enum class HqTurboMode : int {
    FP16X2_ACC = 0,  // Exact half2 group accumulator (cos >= 0.999998)
    Q8_DP4A    = 1,  // 8-strided Q8_1 __dp4a (cos >= 0.99995, 5-7x leaner SASS)
};

// Opaque 5,120 B (for top_k=8, I=512) 8-strided Q8_1 intermediate buffer between
// fused Gate+Up+SiLU+WHT-64->Q8_1 and Zero-SMEM 256-CTA 16-lane Down+Reduce+HC!
inline std::size_t moe_turbo_inter_q8_bytes(int top_k, int I) {
    return static_cast<std::size_t>(top_k) * static_cast<std::size_t>(I >> 5) * 40u;
}

// -----------------------------------------------------------------------------
// 1. Turbo 8-Expert HQ2_G32 / HQ3_G32 MoE Decode (Fused WHT-64->Q8_1 Epilogue +
//    Zero-SMEM 256-CTA 16-Lane Down+Reduce+HC -> 320-360+ GB/s!)
// -----------------------------------------------------------------------------
void moe_turbo_hq_gate_up_wht_q8(
    const __nv_bfloat16* x,                     // [H] BF16 (unrotated; WHT-64 fused!)
    const int* expert_ids,                      // [top_k]
    const qwen4::q4sm::HqExpertWeights& gate_w,
    const qwen4::q4sm::HqExpertWeights& up_w,
    void* inter_q8_out,                         // [moe_turbo_inter_q8_bytes(top_k, I)]
    int top_k,
    int H,
    int I,
    cudaStream_t stream = 0);

void moe_turbo_hq_down_from_q8_hc(
    const void* inter_q8_in,                    // [moe_turbo_inter_q8_bytes(top_k, I)]
    const int* expert_ids,                      // [top_k]
    const float* expert_weights,                // [top_k]
    const qwen4::q4sm::HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,        // optional [H]
    const float* shared_weight,                 // optional [1]
    __nv_bfloat16* y_out,                       // optional [H]
    int top_k,
    int H,
    int I,
    cudaStream_t stream = 0,
    __nv_bfloat16* R_hc_inout = nullptr,        // optional [4, H] fused HC inject!
    const float* hc_inject_4 = nullptr);        // optional [4]

// Dynamic Routing-Entropy 2+1 Bitplane Pruned Fused Pair (HQ3_G32, 0 Extra VRAM!)
void moe_turbo_hq3_gate_up_wht_q8_pruned(
    const __nv_bfloat16* x,
    const int* expert_ids,
    const float* expert_weights,
    const qwen4::q4sm::HqExpertWeights& gate_w,
    const qwen4::q4sm::HqExpertWeights& up_w,
    void* inter_q8_out,
    int top_k,
    int H,
    int I,
    float prune_threshold = 0.60f,
    float prune_alpha = 1.25f,
    cudaStream_t stream = 0);

void moe_turbo_hq3_down_from_q8_hc_pruned(
    const void* inter_q8_in,
    const int* expert_ids,
    const float* expert_weights,
    const qwen4::q4sm::HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,
    const float* shared_weight,
    __nv_bfloat16* y_out,
    int top_k,
    int H,
    int I,
    float prune_threshold = 0.60f,
    float prune_alpha = 1.25f,
    cudaStream_t stream = 0,
    __nv_bfloat16* R_hc_inout = nullptr,
    const float* hc_inject_4 = nullptr);

// Legacy BF16-intermediate drop-in wrappers (FP16X2_ACC & Q8_DP4A comparison)
void moe_turbo_hq_gate_up_silu(
    const __nv_bfloat16* x,                     // [H] BF16 (unrotated; WHT-64 fused!)
    const int* expert_ids,                      // [top_k]
    const qwen4::q4sm::HqExpertWeights& gate_w,
    const qwen4::q4sm::HqExpertWeights& up_w,
    __nv_bfloat16* inter_out,                   // [top_k, I]
    int top_k,
    int H,
    int I,
    HqTurboMode mode = HqTurboMode::Q8_DP4A,
    cudaStream_t stream = 0);

void moe_turbo_hq_down_reduce(
    const __nv_bfloat16* inter_in,              // [top_k, I] (unrotated; WHT-64 fused!)
    const int* expert_ids,                      // [top_k]
    const float* expert_weights,                // [top_k]
    const qwen4::q4sm::HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,        // optional [H]
    const float* shared_weight,                 // optional [1]
    __nv_bfloat16* y_out,                       // optional [H]
    int top_k,
    int H,
    int I,
    HqTurboMode mode = HqTurboMode::Q8_DP4A,
    cudaStream_t stream = 0,
    __nv_bfloat16* R_hc_inout = nullptr,        // optional [4, H] fused HC inject!
    const float* hc_inject_4 = nullptr);        // optional [4]

// -----------------------------------------------------------------------------
// 2. Dynamic Routing-Entropy 2+1 Bitplane Pruning for HQ3_G32 (0 Extra VRAM!)
//    - If (top2_weight_sum > prune_threshold): Top-2 experts use full 3-bit
//      (q_lo + q_hi), Top-3..8 skip q_lo and reconstruct signed weights from
//      the 1-bit MSB sign plane q_hi * (prune_alpha * s * ts)!
//    - If (top2_weight_sum <= prune_threshold): automatic full 3-bit fallback!
//    - Zero host sync, 100% CUDA-Graph safe.
// -----------------------------------------------------------------------------
void moe_turbo_hq3_gate_up_silu_pruned(
    const __nv_bfloat16* x,
    const int* expert_ids,
    const float* expert_weights,                // [top_k] used to decide dynamic prune!
    const qwen4::q4sm::HqExpertWeights& gate_w,
    const qwen4::q4sm::HqExpertWeights& up_w,
    __nv_bfloat16* inter_out,
    int top_k,
    int H,
    int I,
    float prune_threshold = 0.60f,
    float prune_alpha = 1.50f,
    cudaStream_t stream = 0);

void moe_turbo_hq3_down_reduce_pruned(
    const __nv_bfloat16* inter_in,
    const int* expert_ids,
    const float* expert_weights,
    const qwen4::q4sm::HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,
    const float* shared_weight,
    __nv_bfloat16* y_out,
    int top_k,
    int H,
    int I,
    float prune_threshold = 0.60f,
    float prune_alpha = 1.50f,
    cudaStream_t stream = 0,
    __nv_bfloat16* R_hc_inout = nullptr,
    const float* hc_inject_4 = nullptr);

// -----------------------------------------------------------------------------
// 3. Turbo NVFP4 Decode (Raw Zero-Copy & Optional Tile-4x256 Contiguous Layout)
// -----------------------------------------------------------------------------
void gemv_nvfp4_turbo_raw_bf16(
    const __nv_bfloat16* x,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream = 0);

void gemv_nvfp4_turbo_raw_f32(
    const __nv_bfloat16* x,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    float tensor_scale,
    float* y_f32,
    int N,
    int K,
    cudaStream_t stream = 0);

// Optional Tile-4x256 repacked layout: each [4 rows x 256 cols] tile is 576 B
// contiguous (512 B E2M1 fp4 + 64 B UE4M3 scales) for single-stream DRAM bursts!
inline std::size_t nvfp4_tile4x256_bytes(int N, int K) {
    const std::size_t nt = static_cast<std::size_t>((N + 3) / 4);
    const std::size_t kt = static_cast<std::size_t>(K / 256);
    return nt * kt * 576u;
}

void repack_nvfp4_to_tile4x256(
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    std::uint8_t* W_tiled_out,
    int N,
    int K,
    cudaStream_t stream = 0);

void gemv_nvfp4_turbo_tile4x256_bf16(
    const __nv_bfloat16* x,
    const std::uint8_t* W_tiled,
    float tensor_scale,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream = 0);

}  // namespace qwen4::q4sm_turbo
