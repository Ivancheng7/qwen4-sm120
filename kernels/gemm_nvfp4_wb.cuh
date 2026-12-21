#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

// =============================================================================
// White-Box Breakthrough NVFP4 W4A4 GEMM (sm_120a, Zero Third-Party Libraries)
//
// Computes:
//   D[M, N] = alpha * (A_fp4[M, K] @ B_fp4[N, K]^T) -> BF16
//
// Contract (100% drop-in compatible with gemm_nvfp4_v7_mxf4):
//   - A_fp4:    row-major [M, K/2] packed E2M1 (low nibble = even k, high nibble = odd k)
//   - A_scales: row-major [M, K/16] UE4M3 (positive E4M3FN byte per 16 K elements)
//   - B_fp4:    row-major [N, K/2] packed E2M1
//   - B_scales: row-major [N, K/16] UE4M3
//   - D:        row-major [M, N] __nv_bfloat16 (FP32 accumulation)
//   - alpha:    global FP32 scale (tensor_scale_A * tensor_scale_B)
//   - Requires: K % 64 == 0 (arbitrary M, N supported including odd/non-aligned)
//
// Core library linkage: libcudart ONLY (zero cuBLAS/cuDNN/CUTLASS/FlashInfer).
// =============================================================================

cudaError_t gemm_nvfp4_wb(
    const std::uint8_t* A_fp4,
    const std::uint8_t* A_scales,
    const std::uint8_t* B_fp4,
    const std::uint8_t* B_scales,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    float alpha = 1.0f,
    cudaStream_t stream = 0);
