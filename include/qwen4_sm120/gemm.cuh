#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// =============================================================================
// Level 2: Compute-Bound Tensor Core GEMM Library (sm_120a, Zero cuBLAS)
//
// Unified Matrix Multiplication Contract (matches PyTorch nn.Linear & gemv.cuh):
//   D[M, N] = A[M, K] @ B[N, K]^T
//   - A: row-major [M, K] (activations, K-contiguous)
//   - B: row-major [N, K] (weights, K-contiguous; column-major view is [K, N])
//   - D: row-major [M, N] (__nv_bfloat16, FP32 accumulation)
//
// Architecture discipline (RTX 5060 Ti, consumer Blackwell sm_120a):
//   - ZERO tcgen05 (UMMA) and ZERO wgmma (no TMEM on sm_120).
//   - Uses warp-level mma.sync + ldmatrix + cp.async software pipelines.
//   - ZERO third-party operator libraries (no cuBLAS/cuDNN/CUTLASS/FlashInfer).
// =============================================================================

// -----------------------------------------------------------------------------
// Milestone A (Learning Tree 2.1 ~ 2.6): BF16 GEMM Progressive Evolution
// -----------------------------------------------------------------------------

// 2.1 v0: Naive GEMM (1 thread = 1 output element, uncoalesced B reads, 0 reuse)
void gemm_bf16_v0_naive(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    cudaStream_t stream = 0);

// 2.2 v1: SMEM Tiling (32x32x32 shared-memory blocking, 32x DRAM traffic reduction)
void gemm_bf16_v1_smem_tile(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    cudaStream_t stream = 0);

// 2.3 v2: 2D Register Tiling (128x128x16 CTA, 8x8 outer-product per thread, 0 spill)
void gemm_bf16_v2_reg_tile(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    cudaStream_t stream = 0);

// 2.4 v3: SMEM XOR Swizzle (bank-conflict-free SMEM writes & float4 reads, 0 padding)
void gemm_bf16_v3_swizzle(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    cudaStream_t stream = 0);

// 2.5 v4: cp.async 3-Stage Ring-Buffer Software Pipeline (overlaps global DMA & SIMT FMA)
void gemm_bf16_v4_cpasync_pipe(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    cudaStream_t stream = 0);

// 2.6 v5: PTX mma.sync.m16n8k16 + ldmatrix + 3-Stage cp.async + 2D CTA Swizzle (BF16 Tensor Core)
void gemm_bf16_v5_mma(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// Milestone B (Learning Tree 2.7 ~ 2.8): sm_120a Low-Bit Tensor Core GEMM
// -----------------------------------------------------------------------------

// 2.7 v6a: sm_120a 2x FP8 Unit-Scale GEMM
//   Uses mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32
//   with constant UE8M0 = 0x7F (1.0) scales to unlock full 2x FP8 throughput
//   on consumer Blackwell sm_120 (beating cuBLASLt 12.8 half-rate FP8 ~102 TF).
//   D[M, N] = alpha * (A_fp8[M, K] @ B_fp8[N, K]^T), K % 32 == 0.
void gemm_fp8_v6_mxf8_unit(
    const std::uint8_t* A_fp8,
    const std::uint8_t* B_fp8,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    float alpha = 1.0f,
    cudaStream_t stream = 0);

// 2.7 v6b: sm_120a True MXFP8 Block-Scaled GEMM
//   Uses per-32 UE8M0 block scales (A_scales[M, K/32], B_scales[N, K/32])
//   directly in hardware via kind::mxf8f6f4.block_scale.scale_vec::1X.
//   Requires K % 32 == 0.
void gemm_mxfp8_v6_blockscaled(
    const std::uint8_t* A_fp8,
    const std::uint8_t* A_scales,
    const std::uint8_t* B_fp8,
    const std::uint8_t* B_scales,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    float alpha = 1.0f,
    cudaStream_t stream = 0);

// 2.8 v7: sm_120a Native NVFP4 W4A4 GEMM
//   Uses mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
//   with per-16 UE4M3 block scales directly in Tensor Core hardware!
//   - A_fp4:    row-major [M, K/2] packed E2M1 (low nibble = even k, high nibble = odd k)
//   - A_scales: row-major [M, K/16] UE4M3 (positive E4M3FN byte per 16 elements)
//   - B_fp4:    row-major [N, K/2] packed E2M1
//   - B_scales: row-major [N, K/16] UE4M3
//   - alpha:    global FP32 scale (tensor_scale_A * tensor_scale_B)
//   Requires K % 64 == 0.
void gemm_nvfp4_v7_mxf4(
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
