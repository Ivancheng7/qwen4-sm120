#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

// =============================================================================
// qwen4-sm120 White-Box Breakthrough GDN Prefill API (sm_120a, Zero cuBLAS)
// =============================================================================
// Single-kernel, zero-workspace, warp-specialized producer-consumer Chunk-16
// WY + sm_120a mma.sync Gated DeltaNet Prefill (H_k, H_v, D = 128).
//
// Core library links ONLY libcudart (zero cuBLAS / cuDNN / CUTLASS / FlashInfer).

namespace qwen4::seq {

enum class GdnWbPrecision {
    // 2x-rate sm_120 HMMA.16816.F16 partial-carry (every 2 k16 steps into FP32)
    // + TF32 HMMA.1688.F32.TF32 control products + FP32 master state.
    Fp16CarryTf32 = 0,
    // Full FP32-accumulate HMMA.16816.F32 on K/Q/S contractions
    // + TF32 HMMA.1688.F32.TF32 control products + FP32 master state.
    Fp32AccTf32 = 1,
    // Full FP32-accumulate HMMA.16816.F32 on K/Q/S contractions
    // + exact FP32 FMA control products + FP32 master state.
    Fp32AccExactCtrl = 2,
};

// Zero workspace required for the fused single-kernel DV=128 path!
inline std::size_t gdn_prefill_wb_workspace_bytes(int /*T*/, int /*H_k*/, int /*H_v*/) {
    return 0;
}

// Primary breakthrough launcher (default precision selected after 5060 Ti
// accuracy + speed validation).
// Inputs/Outputs (exact contract match with 3.3 gdn_prefill_chunkwise):
//   - q: [T, H_k, 128] BF16
//   - k: [T, H_k, 128] BF16
//   - v: [T, H_v, 128] BF16
//   - g: [T, H_v] FP32 (log decay <= 0)
//   - beta: [T, H_v] FP32 in (0, 1)
//   - initial_state: optional [H_v, 128, 128] FP32 (nullptr -> zero state)
//   - final_state:   optional [H_v, 128, 128] FP32 (may alias initial_state)
//   - out: [T, H_v, 128] BF16
void gdn_prefill_wb(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const float* initial_state,
    float* final_state,
    __nv_bfloat16* out,
    int T,
    int H_k,
    int H_v,
    float scale = 0.0f,
    float eps = 1.0e-6f,
    cudaStream_t stream = 0);

// Precision-selectable launcher for controlled A/B benchmarking & ablation.
void gdn_prefill_wb_ex(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const float* initial_state,
    float* final_state,
    __nv_bfloat16* out,
    int T,
    int H_k,
    int H_v,
    GdnWbPrecision precision,
    float scale = 0.0f,
    float eps = 1.0e-6f,
    cudaStream_t stream = 0);

}  // namespace qwen4::seq
