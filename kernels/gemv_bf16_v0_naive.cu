#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemv.cuh"

// Lesson 1 — GEMV v0 Naive (BF16, FP32 accumulate)
// 1 thread computes 1 output row: y[row] = sum_{k=0}^{K-1} W[row, k] * x[k]
//
// Deliberate pedagogical bottlenecks to observe in ncu & judge:
//   1. Uncoalesced global loads on W: lane 0..31 read W[(row_base + lane)*K + k],
//      stride = K * 2B (e.g. 4096 B for K=2048) -> 32 separate 32B sectors per warp load!
//   2. Severe SM under-utilization: N=512 launches only 2 blocks (2/36 SMs active),
//      N=2048 launches only 8 blocks (8/36 SMs active).
__global__ void gemv_bf16_v0_naive_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) {
        return;
    }

    const __nv_bfloat16* w_row = W + static_cast<std::size_t>(row) * static_cast<std::size_t>(K);
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += __bfloat162float(w_row[k]) * __bfloat162float(x[k]);
    }
    y[row] = __float2bfloat16(acc);
}

void gemv_bf16_v0_naive(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int blocks = qwen4::div_up(N, kThreads);
    gemv_bf16_v0_naive_kernel<<<blocks, kThreads, 0, stream>>>(x, W, y, N, K);
    CUDA_CHECK(cudaGetLastError());
}
