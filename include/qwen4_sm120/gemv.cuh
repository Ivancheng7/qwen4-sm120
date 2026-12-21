#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// BF16 GEMV Contract:
//   y[N] = W[N, K] @ x[K]
//   - W is row-major [N, K]: element (row, col) at W[row * K + col],
//     matching PyTorch nn.Linear(K, N) weight layout.
//   - x is length K, y is length N, all BF16, accumulated in FP32.

void gemv_bf16_v0_naive(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream = 0);

void gemv_bf16_v1_coalesced(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream = 0);

void gemv_bf16_v2_vec128(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream = 0);

void gemv_bf16_v3_shuffle(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream = 0);

// Lesson 1.5 — GEMV v4: Multi-Row x Register Reuse & 2-Stage Lock-Free Split-K
// Zero dynamic allocation: Split-K callers pre-allocate `workspace` with
// gemv_bf16_v4_splitk_workspace_bytes(N, split_k) bytes.

// Pure multi-row x register reuse (Split-K = 1, kWarpsPerBlock = 8).
// Supports rows_per_warp = 1 (dispatches to v3), 2, 4.
void gemv_bf16_v4_multirow(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    int rows_per_warp,
    cudaStream_t stream = 0);

// Required FP32 workspace size in bytes for 2-stage Split-K (0 when split_k <= 1).
std::size_t gemv_bf16_v4_splitk_workspace_bytes(int N, int split_k);

// Split-K Stage 1: writes FP32 partial sums to workspace[split_id * N + row] (coalesced).
void gemv_bf16_v4_splitk_partial(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    float* workspace,
    int N,
    int K,
    int split_k,
    cudaStream_t stream = 0);

// Split-K Stage 2: reduces workspace[0..split_k-1, row] -> y[row] (coalesced, lock-free).
void gemv_bf16_v4_splitk_reduce(
    const float* workspace,
    __nv_bfloat16* y,
    int N,
    int split_k,
    cudaStream_t stream = 0);

// Full 2-stage Split-K (R = 1, kWarpsPerBlock = 8).
// Dispatches directly to v3 when split_k <= 1 (workspace may be nullptr when split_k <= 1).
void gemv_bf16_v4_splitk(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    int split_k,
    float* workspace,
    cudaStream_t stream = 0);

// Bonus exploration 1: Split-K + Multi-Row x reuse combined (supports rows_per_warp = 1, 2).
void gemv_bf16_v4_splitk_multirow(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    int split_k,
    int rows_per_warp,
    float* workspace,
    cudaStream_t stream = 0);

// Bonus exploration 2: Smaller block size without Split-K (R = 1, S = 1; warps_per_block = 2, 4, 8).
void gemv_bf16_v4_smallblock(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    int warps_per_block,
    cudaStream_t stream = 0);

// =============================================================================
// Lesson 1.6 — GEMV v5: Low-Bit Dequantization (FP8 W8A16 & NVFP4 W4A16)
//                       + Weight Repack Layout Comparison
// =============================================================================

// v5a: FP8 E4M3 W8A16 GEMV
//   y[N] = (W_fp8[N, K] * scale_row[N]) @ x[K]
//   - W_fp8: row-major [N, K] __nv_fp8_e4m3 (1 B/elem)
//   - scale_row: [N] per-row FP32 dequantization scale
//   - x: [K] BF16, y: [N] BF16, FP32 accumulation
void gemv_fp8_w8a16_v5(
    const __nv_bfloat16* x,
    const std::uint8_t* W_fp8,
    const float* scale_row,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream = 0);

// v5b: NVFP4 E2M1 W4A16 GEMV — Naive Separate Row-Major Layout
//   y[N] = (dequant(W_fp4, scales) * tensor_scale) @ x[K]
//   - W_fp4: row-major [N, K/2] packed E2M1 (low nibble = even k, high nibble = odd k)
//   - scales: separate row-major [N, K/16] __nv_fp8_e4m3 (1 B per 16 elements)
//   - tensor_scale: global FP32 tensor scale
//   - Requires K % 16 == 0
void gemv_nvfp4_w4a16_v5_naive(
    const __nv_bfloat16* x,
    const std::uint8_t* W_fp4,
    const std::uint8_t* scales,
    float tensor_scale,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream = 0);

// v5c: NVFP4 E2M1 W4A16 GEMV — Weight Repack Fused Tile-4x256 Layout
// Offline 100% lossless repack into contiguous 576-byte Tile-4x256 structs
// (512 B warp-interleaved 4-row weights + 64 B fused 4-row FP8 scales, 0% padding
// whenever N % 4 == 0 and K % 256 == 0).
std::size_t gemv_nvfp4_v5_repacked_bytes(int N, int K);

void repack_nvfp4_weights_host(
    const std::uint8_t* W_fp4,
    const std::uint8_t* scales,
    std::uint8_t* repacked_out,
    int N,
    int K);

void unpack_nvfp4_weights_host(
    const std::uint8_t* repacked_in,
    std::uint8_t* W_fp4_out,
    std::uint8_t* scales_out,
    int N,
    int K);

void gemv_nvfp4_w4a16_v5_repacked(
    const __nv_bfloat16* x,
    const std::uint8_t* repacked,
    float tensor_scale,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream = 0);
