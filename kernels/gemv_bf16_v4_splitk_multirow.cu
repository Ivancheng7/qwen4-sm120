#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemv.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

// =============================================================================
// Lesson 1.5 — GEMV v4 Kernel 1: Multi-Row x Register Reuse (& Small-Block)
// Single variable changed vs v3:
//   - Multi-row (kRowsPerWarp = 2, 4; kWarpsPerBlock = 8): each warp loads
//     uint4 xv = x_vec[idx] ONCE into registers and reuses it across R rows of W,
//     cutting x LDG.E.128 traffic by Rx and increasing per-warp ILP (at the cost
//     of R-fold fewer blocks and higher register count).
//   - Small-block (kRowsPerWarp = 1; kWarpsPerBlock = 2, 4): increases grid
//     blocks on small N without a Stage-2 reduction kernel.
// Zero SMEM, zero __syncthreads(), zero local stack/spill.
// =============================================================================
template <int kRowsPerWarp, int kWarpsPerBlock>
__global__ void gemv_bf16_v4_multirow_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    constexpr int kWarpSize = 32;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;

    if (row_base >= N) {
        return;
    }

    float acc[kRowsPerWarp];
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        acc[r] = 0.0f;
    }

    const bool full_rows = (row_base + kRowsPerWarp <= N);
    const __nv_bfloat16* w_row0 =
        W + static_cast<std::size_t>(row_base) * static_cast<std::size_t>(K);

    // For R == 1: only w_row0 and x must be 16B aligned (tail K % 8 handled separately).
    // For R > 1: additionally require (K & 7) == 0 so every row r in [0, R) is 16B aligned.
    const bool aligned_16b =
        (((reinterpret_cast<std::uintptr_t>(w_row0) | reinterpret_cast<std::uintptr_t>(x)) & 15u) == 0u) &&
        ((kRowsPerWarp == 1) || ((K & 7) == 0));

    if (full_rows && aligned_16b) {
        const int k_vec = K >> 3;  // 8 BF16 (16 B) per uint4
        const uint4* x_vec = reinterpret_cast<const uint4*>(x);
        const uint4* w_vec0 = reinterpret_cast<const uint4*>(w_row0);
        const std::size_t stride_vec = static_cast<std::size_t>(k_vec);

        for (int idx = lane; idx < k_vec; idx += kWarpSize) {
            const uint4 xv = x_vec[idx];
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const uint4 wv =
                    w_vec0[static_cast<std::size_t>(r) * stride_vec + static_cast<std::size_t>(idx)];
                acc[r] = fma_bf16x8(wv, xv, acc[r]);
            }
        }

        if constexpr (kRowsPerWarp == 1) {
            for (int k = (k_vec << 3) + lane; k < K; k += kWarpSize) {
                acc[0] = fmaf(__bfloat162float(w_row0[k]), __bfloat162float(x[k]), acc[0]);
            }
        }
    } else {
        // Boundary warp (row_base + R > N) or unaligned K (e.g. 13x517)
        for (int k = lane; k < K; k += kWarpSize) {
            const float xf = __bfloat162float(x[k]);
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row_base + r;
                if (row < N) {
                    const std::size_t off =
                        static_cast<std::size_t>(row) * static_cast<std::size_t>(K) +
                        static_cast<std::size_t>(k);
                    acc[r] = fmaf(__bfloat162float(W[off]), xf, acc[r]);
                }
            }
        }
    }

    constexpr unsigned kFullMask = 0xffffffffu;
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        #pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            acc[r] += __shfl_xor_sync(kFullMask, acc[r], offset);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row_base + r;
            if (row < N) {
                y[row] = __float2bfloat16(acc[r]);
            }
        }
    }
}

// =============================================================================
// Lesson 1.5 — GEMV v4 Kernel 2: 2-Stage Lock-Free Split-K (Stage 1 Partial)
// Single variable changed vs v3 (for kRowsPerWarp = 1, kWarpsPerBlock = 8):
//   - Grid expands along blockIdx.y in [0, split_k): each (row, split_id)
//     computes a disjoint 16B-aligned K slice and writes its FP32 partial sum to
//     workspace[split_id * N + row] (coalesced across warps, zero atomicAdd,
//     zero cudaMemset).
// =============================================================================
template <int kRowsPerWarp, int kWarpsPerBlock>
__global__ void gemv_bf16_v4_splitk_partial_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ workspace,
    int N,
    int K,
    int split_k) {
    constexpr int kWarpSize = 32;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    const int split_id = blockIdx.y;

    if (row_base >= N || split_id >= split_k) {
        return;
    }

    float acc[kRowsPerWarp];
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        acc[r] = 0.0f;
    }

    const bool full_rows = (row_base + kRowsPerWarp <= N);
    const __nv_bfloat16* w_row0 =
        W + static_cast<std::size_t>(row_base) * static_cast<std::size_t>(K);

    const bool aligned_16b =
        (((reinterpret_cast<std::uintptr_t>(w_row0) | reinterpret_cast<std::uintptr_t>(x)) & 15u) == 0u) &&
        ((kRowsPerWarp == 1) || ((K & 7) == 0));

    if (full_rows && aligned_16b) {
        const int k_vec = K >> 3;  // 8 BF16 (16 B) per uint4
        const int base_vec = k_vec / split_k;
        const int rem_vec = k_vec % split_k;
        const int vec_begin = split_id * base_vec + (split_id < rem_vec ? split_id : rem_vec);
        const int vec_end = vec_begin + base_vec + (split_id < rem_vec ? 1 : 0);

        const uint4* x_vec = reinterpret_cast<const uint4*>(x);
        const uint4* w_vec0 = reinterpret_cast<const uint4*>(w_row0);
        const std::size_t stride_vec = static_cast<std::size_t>(k_vec);

        for (int idx = vec_begin + lane; idx < vec_end; idx += kWarpSize) {
            const uint4 xv = x_vec[idx];
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const uint4 wv =
                    w_vec0[static_cast<std::size_t>(r) * stride_vec + static_cast<std::size_t>(idx)];
                acc[r] = fma_bf16x8(wv, xv, acc[r]);
            }
        }

        if constexpr (kRowsPerWarp == 1) {
            if (split_id == split_k - 1) {
                for (int k = (k_vec << 3) + lane; k < K; k += kWarpSize) {
                    acc[0] = fmaf(__bfloat162float(w_row0[k]), __bfloat162float(x[k]), acc[0]);
                }
            }
        }
    } else {
        const int base_k = K / split_k;
        const int rem_k = K % split_k;
        const int k_begin = split_id * base_k + (split_id < rem_k ? split_id : rem_k);
        const int k_end = k_begin + base_k + (split_id < rem_k ? 1 : 0);

        for (int k = k_begin + lane; k < k_end; k += kWarpSize) {
            const float xf = __bfloat162float(x[k]);
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row_base + r;
                if (row < N) {
                    const std::size_t off =
                        static_cast<std::size_t>(row) * static_cast<std::size_t>(K) +
                        static_cast<std::size_t>(k);
                    acc[r] = fmaf(__bfloat162float(W[off]), xf, acc[r]);
                }
            }
        }
    }

    constexpr unsigned kFullMask = 0xffffffffu;
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        #pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            acc[r] += __shfl_xor_sync(kFullMask, acc[r], offset);
        }
    }

    if (lane == 0) {
        const std::size_t ws_base =
            static_cast<std::size_t>(split_id) * static_cast<std::size_t>(N) +
            static_cast<std::size_t>(row_base);
        #pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            if (row_base + r < N) {
                workspace[ws_base + static_cast<std::size_t>(r)] = acc[r];
            }
        }
    }
}

// =============================================================================
// Lesson 1.5 — GEMV v4 Kernel 3: 2-Stage Lock-Free Split-K (Stage 2 Reduce)
// Each thread owns 1 output row < N, reads workspace[0..split_k-1, row] with
// 100% coalesced 128B warp transactions, and writes BF16 y[row].
// =============================================================================
__global__ void gemv_bf16_v4_splitk_reduce_kernel(
    const float* __restrict__ workspace,
    __nv_bfloat16* __restrict__ y,
    int N,
    int split_k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) {
        return;
    }

    float sum = 0.0f;
    const std::size_t stride = static_cast<std::size_t>(N);
    const std::size_t col = static_cast<std::size_t>(row);
    for (int s = 0; s < split_k; ++s) {
        sum += workspace[static_cast<std::size_t>(s) * stride + col];
    }
    y[row] = __float2bfloat16(sum);
}

// =============================================================================
// Host Launch Wrappers (strictly zero dynamic allocation!)
// =============================================================================
void gemv_bf16_v4_multirow(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    int rows_per_warp,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) {
        return;
    }
    constexpr int kWarpsPerBlock = 8;
    constexpr int kThreads = kWarpsPerBlock * 32;  // 256 threads/block
    switch (rows_per_warp) {
        case 1:
            gemv_bf16_v3_shuffle(x, W, y, N, K, stream);
            return;
        case 2: {
            const int blocks = qwen4::div_up(N, kWarpsPerBlock * 2);
            gemv_bf16_v4_multirow_kernel<2, kWarpsPerBlock><<<blocks, kThreads, 0, stream>>>(
                x, W, y, N, K);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        case 4: {
            const int blocks = qwen4::div_up(N, kWarpsPerBlock * 4);
            gemv_bf16_v4_multirow_kernel<4, kWarpsPerBlock><<<blocks, kThreads, 0, stream>>>(
                x, W, y, N, K);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        default:
            std::fprintf(stderr,
                         "[ERROR] gemv_bf16_v4_multirow: unsupported rows_per_warp=%d (expected 1, 2, or 4)\n",
                         rows_per_warp);
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return;
    }
}

std::size_t gemv_bf16_v4_splitk_workspace_bytes(int N, int split_k) {
    if (N <= 0 || split_k <= 1) {
        return 0;
    }
    return static_cast<std::size_t>(split_k) * static_cast<std::size_t>(N) * sizeof(float);
}

void gemv_bf16_v4_splitk_partial(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    float* workspace,
    int N,
    int K,
    int split_k,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0 || split_k <= 0) {
        return;
    }
    constexpr int kWarpsPerBlock = 8;
    constexpr int kThreads = kWarpsPerBlock * 32;  // 256 threads/block
    const dim3 grid(static_cast<unsigned int>(qwen4::div_up(N, kWarpsPerBlock)),
                    static_cast<unsigned int>(split_k),
                    1u);
    gemv_bf16_v4_splitk_partial_kernel<1, kWarpsPerBlock><<<grid, kThreads, 0, stream>>>(
        x, W, workspace, N, K, split_k);
    CUDA_CHECK(cudaGetLastError());
}

void gemv_bf16_v4_splitk_reduce(
    const float* workspace,
    __nv_bfloat16* y,
    int N,
    int split_k,
    cudaStream_t stream) {
    if (N <= 0 || split_k <= 0) {
        return;
    }
    constexpr int kThreads = 128;
    const int blocks = qwen4::div_up(N, kThreads);
    gemv_bf16_v4_splitk_reduce_kernel<<<blocks, kThreads, 0, stream>>>(workspace, y, N, split_k);
    CUDA_CHECK(cudaGetLastError());
}

void gemv_bf16_v4_splitk(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    int split_k,
    float* workspace,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) {
        return;
    }
    if (split_k <= 1) {
        gemv_bf16_v3_shuffle(x, W, y, N, K, stream);
        return;
    }
    if (workspace == nullptr) {
        std::fprintf(stderr,
                     "[ERROR] gemv_bf16_v4_splitk: workspace must not be null when split_k=%d > 1\n",
                     split_k);
        qwen4::set_last_cuda_error(cudaErrorInvalidValue);
        return;
    }
    gemv_bf16_v4_splitk_partial(x, W, workspace, N, K, split_k, stream);
    gemv_bf16_v4_splitk_reduce(workspace, y, N, split_k, stream);
}

void gemv_bf16_v4_splitk_multirow(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    int split_k,
    int rows_per_warp,
    float* workspace,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) {
        return;
    }
    if (split_k <= 1) {
        gemv_bf16_v4_multirow(x, W, y, N, K, rows_per_warp, stream);
        return;
    }
    if (rows_per_warp == 1) {
        gemv_bf16_v4_splitk(x, W, y, N, K, split_k, workspace, stream);
        return;
    }
    if (rows_per_warp == 2) {
        if (workspace == nullptr) {
            std::fprintf(stderr,
                         "[ERROR] gemv_bf16_v4_splitk_multirow: workspace must not be null when split_k=%d > 1\n",
                         split_k);
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return;
        }
        constexpr int kWarpsPerBlock = 8;
        constexpr int kThreads = kWarpsPerBlock * 32;
        const dim3 grid(static_cast<unsigned int>(qwen4::div_up(N, kWarpsPerBlock * 2)),
                        static_cast<unsigned int>(split_k),
                        1u);
        gemv_bf16_v4_splitk_partial_kernel<2, kWarpsPerBlock><<<grid, kThreads, 0, stream>>>(
            x, W, workspace, N, K, split_k);
        CUDA_CHECK(cudaGetLastError());
        gemv_bf16_v4_splitk_reduce(workspace, y, N, split_k, stream);
        return;
    }
    std::fprintf(stderr,
                 "[ERROR] gemv_bf16_v4_splitk_multirow: unsupported rows_per_warp=%d (expected 1 or 2)\n",
                 rows_per_warp);
    qwen4::set_last_cuda_error(cudaErrorInvalidValue);
    return;
}

void gemv_bf16_v4_smallblock(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    int warps_per_block,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) {
        return;
    }
    switch (warps_per_block) {
        case 8:
            gemv_bf16_v3_shuffle(x, W, y, N, K, stream);
            return;
        case 4: {
            constexpr int kWarps = 4;
            const int blocks = qwen4::div_up(N, kWarps);
            gemv_bf16_v4_multirow_kernel<1, kWarps><<<blocks, kWarps * 32, 0, stream>>>(
                x, W, y, N, K);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        case 2: {
            constexpr int kWarps = 2;
            const int blocks = qwen4::div_up(N, kWarps);
            gemv_bf16_v4_multirow_kernel<1, kWarps><<<blocks, kWarps * 32, 0, stream>>>(
                x, W, y, N, K);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        default:
            std::fprintf(stderr,
                         "[ERROR] gemv_bf16_v4_smallblock: unsupported warps_per_block=%d (expected 2, 4, or 8)\n",
                         warps_per_block);
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return;
    }
}
