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

// Lesson 1.4 — GEMV v3 Warp Shuffle Reduction (__shfl_xor_sync, BF16, FP32 accumulate)
// Single variable changed vs v2:
//   - v2: __shared__ float smem[8][32] (1024 B SMEM) + 6x __syncthreads() (BAR.SYNC) tree reduction.
//   - v3: 0 B SMEM, 0 __syncthreads(); 5-step register butterfly reduction via __shfl_xor_sync.
//
// Deliberately kept IDENTICAL to v2 (reserved for Lesson 1.5 v4):
//   - Same launch config: kWarpsPerBlock = 8 (256 threads/block, 1 warp = 1 row).
//   - Same 16B-aligned uint4 (128-bit) vectorized main loop + K % 8 tail + unaligned fallback.
//   - No Split-K or multi-row x register reuse (-> Lesson 1.5 v4).
__global__ void gemv_bf16_v3_shuffle_kernel(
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

    // Without __syncthreads(), out-of-bounds warps can exit cleanly as a whole warp
    // (all 32 lanes share the exact same row -> zero warp divergence).
    if (row >= N) {
        return;
    }

    // 1. Warp-coalesced 128-bit vectorized dot product along K (identical to v2).
    const __nv_bfloat16* w_row = W + static_cast<std::size_t>(row) * static_cast<std::size_t>(K);
    const bool aligned_16b =
        ((reinterpret_cast<std::uintptr_t>(w_row) | reinterpret_cast<std::uintptr_t>(x)) & 15u) == 0u;

    float acc = 0.0f;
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

    // 2. Register-level warp butterfly reduction (0 B SMEM, 0 block barriers).
    constexpr unsigned kFullMask = 0xffffffffu;
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(kFullMask, acc, offset);
    }
    if (lane == 0) {
        y[row] = __float2bfloat16(acc);
    }
}

void gemv_bf16_v3_shuffle(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kThreads = kWarpsPerBlock * 32;  // 256 threads -> 8 rows/block
    const int blocks = qwen4::div_up(N, kWarpsPerBlock);
    gemv_bf16_v3_shuffle_kernel<<<blocks, kThreads, 0, stream>>>(x, W, y, N, K);
    CUDA_CHECK(cudaGetLastError());
}
