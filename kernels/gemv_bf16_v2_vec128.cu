#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemv.cuh"

#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float fma_bf16x2(std::uint32_t w_bits, std::uint32_t x_bits, float acc) {
    __nv_bfloat162 w2;
    __nv_bfloat162 x2;
    std::memcpy(&w2, &w_bits, sizeof(w2));
    std::memcpy(&x2, &x_bits, sizeof(x2));
    const float2 wf = __bfloat1622float2(w2);
    const float2 xf = __bfloat1622float2(x2);
    acc = fmaf(wf.x, xf.x, acc);
    acc = fmaf(wf.y, xf.y, acc);
    return acc;
}

__device__ __forceinline__ float fma_bf16x8(uint4 wv, uint4 xv, float acc) {
    acc = fma_bf16x2(wv.x, xv.x, acc);
    acc = fma_bf16x2(wv.y, xv.y, acc);
    acc = fma_bf16x2(wv.z, xv.z, acc);
    acc = fma_bf16x2(wv.w, xv.w, acc);
    return acc;
}

}  // namespace

// Lesson 1.3 — GEMV v2 128-bit Vectorized Load (uint4, BF16, FP32 accumulate)
// Single variable changed vs v1:
//   - v1: scalar 16-bit BF16 loads (LDG.E.U16, 2 B/thread = 64 B/warp per load).
//   - v2: 128-bit uint4 loads (LDG.E.128, 16 B = 8 BF16/thread = 512 B/warp per load),
//         cutting global load instructions & loop iterations by 8x while keeping full coalescing.
//
// Deliberately kept IDENTICAL to v1 (reserved for next single-variable lessons):
//   - Same launch config: kWarpsPerBlock = 8 (256 threads/block, 1 warp = 1 row).
//   - Same shared-memory tree reduction + __syncthreads() (no __shfl_xor_sync -> Lesson 1.4 v3).
//   - No Split-K or multi-row x reuse (-> Lesson 1.5 v4).
__global__ void gemv_bf16_v2_vec128_kernel(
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

    // 1. Warp-coalesced 128-bit vectorized dot product along K (8 BF16/thread = 256 BF16/warp/iter).
    //    Do NOT early-return for row >= N so all threads reach __syncthreads().
    float acc = 0.0f;
    if (row < N) {
        const __nv_bfloat16* w_row = W + static_cast<std::size_t>(row) * static_cast<std::size_t>(K);
        const bool aligned_16b =
            ((reinterpret_cast<std::uintptr_t>(w_row) | reinterpret_cast<std::uintptr_t>(x)) & 15u) == 0u;

        if (aligned_16b) {
            const int k_vec = K >> 3;  // 8 BF16 (16 B) per uint4
            const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
            const uint4* x_vec = reinterpret_cast<const uint4*>(x);
            for (int idx = lane; idx < k_vec; idx += kWarpSize) {
                const uint4 wv = w_vec[idx];
                const uint4 xv = x_vec[idx];
                acc = fma_bf16x8(wv, xv, acc);
            }
            for (int k = (k_vec << 3) + lane; k < K; k += kWarpSize) {
                acc = fmaf(__bfloat162float(w_row[k]), __bfloat162float(x[k]), acc);
            }
        } else {
            // Unaligned fallback for arbitrary N x K (e.g., odd K making row > 0 unaligned)
            for (int k = lane; k < K; k += kWarpSize) {
                acc = fmaf(__bfloat162float(w_row[k]), __bfloat162float(x[k]), acc);
            }
        }
    }

    // 2. Shared-memory tree reduction within each warp (identical to v1: 5 steps + __syncthreads()).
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

void gemv_bf16_v2_vec128(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kThreads = kWarpsPerBlock * 32;  // 256 threads -> 8 rows/block
    const int blocks = qwen4::div_up(N, kWarpsPerBlock);
    gemv_bf16_v2_vec128_kernel<<<blocks, kThreads, 0, stream>>>(x, W, y, N, K);
    CUDA_CHECK(cudaGetLastError());
}
