#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemv.cuh"

// Lesson 1.2 — GEMV v1 Coalesced Warp-per-Row (BF16, FP32 accumulate)
// Single variable changed vs v0:
//   - v0: 1 thread computes 1 row (vertical stride = K*2B -> 32 sectors/warp load, <=8 blocks).
//   - v1: 1 warp (32 threads) cooperates on 1 row, reading W[row, k] horizontally
//         (lane 0..31 -> contiguous 64B = 2x 32B sectors -> 100% coalesced, 64..256 blocks wake all 36 SMs).
//
// Deliberately NOT included yet (reserved for next single-variable lessons):
//   - Scalar BF16 load (no float4/uint4 128-bit vectorization -> Lesson 1.3 v2).
//   - Shared-memory tree reduction + __syncthreads() (no __shfl_xor_sync -> Lesson 1.4 v3).
__global__ void gemv_bf16_v1_coalesced_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kWarpSize = 32;

    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;     // 0..31
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;

    // 1. Warp-coalesced scalar BF16 dot product along K (stride = 32).
    //    Do NOT early-return for row >= N so all threads reach __syncthreads().
    float acc = 0.0f;
    if (row < N) {
        const __nv_bfloat16* w_row = W + static_cast<std::size_t>(row) * static_cast<std::size_t>(K);
        for (int k = lane; k < K; k += kWarpSize) {
            acc += __bfloat162float(w_row[k]) * __bfloat162float(x[k]);
        }
    }

    // 2. Shared-memory tree reduction within each warp (5 steps: 16 -> 8 -> 4 -> 2 -> 1).
    __shared__ float smem[kWarpsPerBlock][kWarpSize];
    smem[warp_id][lane] = acc;
    __syncthreads();

    for (int stride = kWarpSize / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            smem[warp_id][lane] += smem[warp_id][lane + stride];
        }
        __syncthreads();
    }

    if (row < N && lane == 0) {
        y[row] = __float2bfloat16(smem[warp_id][0]);
    }
}

void gemv_bf16_v1_coalesced(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kThreads = kWarpsPerBlock * 32;  // 256 threads -> 8 rows/block
    const int blocks = qwen4::div_up(N, kWarpsPerBlock);
    gemv_bf16_v1_coalesced_kernel<<<blocks, kThreads, 0, stream>>>(x, W, y, N, K);
    CUDA_CHECK(cudaGetLastError());
}
