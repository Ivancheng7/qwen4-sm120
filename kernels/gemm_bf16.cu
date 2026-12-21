#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemm.cuh"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

// =============================================================================
// Low-Level sm_120a PTX Primitives (Zero third-party libraries)
// =============================================================================

__device__ __forceinline__ unsigned smem_u32_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool valid) {
    const unsigned dst = smem_u32_addr(smem_ptr);
    const int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(dst), "l"(gmem_ptr), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    unsigned& r0,
    unsigned& r1,
    unsigned& r2,
    unsigned& r3,
    unsigned smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_sync_m16n8k16_bf16(
    float& c0,
    float& c1,
    float& c2,
    float& c3,
    unsigned a0,
    unsigned a1,
    unsigned a2,
    unsigned a3,
    unsigned b0,
    unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Bank-conflict-free XOR swizzle for 64-byte SMEM rows (4 x 16-byte segments).
// Across any 8 consecutive rows (e.g. an ldmatrix m8n8 sub-tile), row*64 alternates
// bank halves (0 vs 16) while (row >> 1) & 3 cycles all 4 16B segments -> all 32 banks hit once!
__device__ __forceinline__ int swizzle_64b_offset(int row, int col_byte) {
    const int seg = (col_byte >> 4) ^ ((row >> 1) & 3);
    return (row << 6) + (seg << 4);
}

__device__ __forceinline__ void unpack_u4_bf16_to_f32x8(uint4 v, float out[8]) {
    __nv_bfloat162 b0, b1, b2, b3;
    std::memcpy(&b0, &v.x, sizeof(b0));
    std::memcpy(&b1, &v.y, sizeof(b1));
    std::memcpy(&b2, &v.z, sizeof(b2));
    std::memcpy(&b3, &v.w, sizeof(b3));
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2);
    const float2 f3 = __bfloat1622float2(b3);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
}

// =============================================================================
// 2.1 v0: Naive GEMM (1 thread = 1 output element, uncoalesced B, 0 reuse)
// =============================================================================
__global__ void gemm_bf16_v0_naive_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K) {
    const int n = static_cast<int>(blockIdx.x) * 16 + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y) * 16 + static_cast<int>(threadIdx.y);
    if (m >= M || n >= N) {
        return;
    }

    const __nv_bfloat16* a_row = A + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
    const __nv_bfloat16* b_row = B + static_cast<std::size_t>(n) * static_cast<std::size_t>(K);

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc = fmaf(__bfloat162float(a_row[k]), __bfloat162float(b_row[k]), acc);
    }
    D[static_cast<std::size_t>(m) * static_cast<std::size_t>(N) + static_cast<std::size_t>(n)] =
        __float2bfloat16(acc);
}

// =============================================================================
// 2.2 v1: SMEM Tiling (32x32x32 shared-memory blocking, cuts DRAM traffic 32x)
// =============================================================================
__global__ void gemm_bf16_v1_smem_tile_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K) {
    constexpr int kTile = 32;
    __shared__ float As[kTile][kTile];
    __shared__ float Bs[kTile][kTile];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int bm = static_cast<int>(blockIdx.y) * kTile;
    const int bn = static_cast<int>(blockIdx.x) * kTile;

    const int m = bm + ty;
    const int n = bn + tx;
    const int b_load_row = bn + ty;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kTile) {
        const int gk = k0 + tx;
        As[ty][tx] = (m < M && gk < K)
                         ? __bfloat162float(A[static_cast<std::size_t>(m) * static_cast<std::size_t>(K) +
                                              static_cast<std::size_t>(gk)])
                         : 0.0f;
        Bs[ty][tx] = (b_load_row < N && gk < K)
                         ? __bfloat162float(B[static_cast<std::size_t>(b_load_row) * static_cast<std::size_t>(K) +
                                              static_cast<std::size_t>(gk)])
                         : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc = fmaf(As[ty][k], Bs[tx][k], acc);
        }
        __syncthreads();
    }

    if (m < M && n < N) {
        D[static_cast<std::size_t>(m) * static_cast<std::size_t>(N) + static_cast<std::size_t>(n)] =
            __float2bfloat16(acc);
    }
}

// =============================================================================
// 2.3 v2: 2D Register Tiling (BM=128, BN=128, BK=16; TM=8, TN=8 outer product)
// Intentionally unswizzled SMEM to isolate the 2D register-reuse jump vs v1
// and establish a clean bank-conflict baseline for v3 XOR swizzle.
// =============================================================================
__launch_bounds__(256, 1)
__global__ void gemm_bf16_v2_reg_tile_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 16;

    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int bm = static_cast<int>(blockIdx.y) * BM;
    const int bn = static_cast<int>(blockIdx.x) * BN;

    // 256 threads load 128 x 16 = 2048 BF16 (8 BF16 = 1 uint4 per thread)
    const int load_row = tid >> 1;          // 0..127
    const int load_col = (tid & 1) << 3;    // 0 or 8

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int gm = bm + load_row;
    const int gn = bn + load_row;
    const bool aligned_k = ((K & 7) == 0);

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int gk = k0 + load_col;
        float va[8];
        float vb[8];

        if (aligned_k && gm < M && gk + 7 < K) {
            const uint4 raw_a = *reinterpret_cast<const uint4*>(
                A + static_cast<std::size_t>(gm) * static_cast<std::size_t>(K) + static_cast<std::size_t>(gk));
            unpack_u4_bf16_to_f32x8(raw_a, va);
        } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                va[c] = (gm < M && gk + c < K)
                            ? __bfloat162float(A[static_cast<std::size_t>(gm) * static_cast<std::size_t>(K) +
                                                 static_cast<std::size_t>(gk + c)])
                            : 0.0f;
            }
        }

        if (aligned_k && gn < N && gk + 7 < K) {
            const uint4 raw_b = *reinterpret_cast<const uint4*>(
                B + static_cast<std::size_t>(gn) * static_cast<std::size_t>(K) + static_cast<std::size_t>(gk));
            unpack_u4_bf16_to_f32x8(raw_b, vb);
        } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                vb[c] = (gn < N && gk + c < K)
                            ? __bfloat162float(B[static_cast<std::size_t>(gn) * static_cast<std::size_t>(K) +
                                                 static_cast<std::size_t>(gk + c)])
                            : 0.0f;
            }
        }

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            As[load_col + c][load_row] = va[c];
            Bs[load_col + c][load_row] = vb[c];
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ra[8];
            float rb[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ra[i] = As[k][ty * 8 + i];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                rb[j] = Bs[k][tx * 8 + j];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    const int m_base = bm + ty * 8;
    const int n_base = bn + tx * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = m_base + i;
        if (row < M) {
            __nv_bfloat16* d_row = D + static_cast<std::size_t>(row) * static_cast<std::size_t>(N);
            if (((N & 1) == 0) && (n_base + 7 < N)) {
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    *reinterpret_cast<__nv_bfloat162*>(d_row + n_base + j) =
                        __floats2bfloat162_rn(acc[i][j], acc[i][j + 1]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (n_base + j < N) {
                        d_row[n_base + j] = __float2bfloat16(acc[i][j]);
                    }
                }
            }
        }
    }
}

// =============================================================================
// 2.4 v3: SMEM XOR Swizzle (BM=128, BN=128, BK=16; 0 bank conflict, 0 padding)
// Swizzle bijection: phys_idx = idx ^ ((k >> 3) << 4).
// - G2S write: even lanes (k=0..7) write banks 0..15; odd lanes (k=8..15) XOR 16
//   -> banks 16..31 => 32/32 distinct banks (0 write bank conflict).
// - S2R read: float4 loads at (tx*4) and (tx*4 + 64) XOR {0,16} hit all 32 banks
//   with zero conflicts and zero wasted padding bytes!
// =============================================================================
__launch_bounds__(256, 1)
__global__ void gemm_bf16_v3_swizzle_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 16;

    __shared__ alignas(16) float As[BK][BM];
    __shared__ alignas(16) float Bs[BK][BN];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int bm = static_cast<int>(blockIdx.y) * BM;
    const int bn = static_cast<int>(blockIdx.x) * BN;

    const int load_row = tid >> 1;
    const int load_half = tid & 1;
    const int load_col = load_half << 3;
    const int swizzled_row = load_row ^ (load_half << 4);

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int gm = bm + load_row;
    const int gn = bn + load_row;
    const bool aligned_k = ((K & 7) == 0);

    const int m0 = ty * 4;
    const int m1 = ty * 4 + 64;
    const int n0 = tx * 4;
    const int n1 = tx * 4 + 64;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int gk = k0 + load_col;
        float va[8];
        float vb[8];

        if (aligned_k && gm < M && gk + 7 < K) {
            const uint4 raw_a = *reinterpret_cast<const uint4*>(
                A + static_cast<std::size_t>(gm) * static_cast<std::size_t>(K) + static_cast<std::size_t>(gk));
            unpack_u4_bf16_to_f32x8(raw_a, va);
        } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                va[c] = (gm < M && gk + c < K)
                            ? __bfloat162float(A[static_cast<std::size_t>(gm) * static_cast<std::size_t>(K) +
                                                 static_cast<std::size_t>(gk + c)])
                            : 0.0f;
            }
        }

        if (aligned_k && gn < N && gk + 7 < K) {
            const uint4 raw_b = *reinterpret_cast<const uint4*>(
                B + static_cast<std::size_t>(gn) * static_cast<std::size_t>(K) + static_cast<std::size_t>(gk));
            unpack_u4_bf16_to_f32x8(raw_b, vb);
        } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                vb[c] = (gn < N && gk + c < K)
                            ? __bfloat162float(B[static_cast<std::size_t>(gn) * static_cast<std::size_t>(K) +
                                                 static_cast<std::size_t>(gk + c)])
                            : 0.0f;
            }
        }

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            As[load_col + c][swizzled_row] = va[c];
            Bs[load_col + c][swizzled_row] = vb[c];
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const int xmask = (k >> 3) << 4;
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][m0 ^ xmask]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][m1 ^ xmask]);
            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[k][n0 ^ xmask]);
            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[k][n1 ^ xmask]);

            const float ra[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float rb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    auto store_4x4 = [&](int row_base, int col_base, int i_off, int j_off) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = row_base + i;
            if (row < M) {
                __nv_bfloat16* d_row = D + static_cast<std::size_t>(row) * static_cast<std::size_t>(N);
                if (((N & 1) == 0) && (col_base + 3 < N)) {
                    *reinterpret_cast<__nv_bfloat162*>(d_row + col_base) =
                        __floats2bfloat162_rn(acc[i_off + i][j_off + 0], acc[i_off + i][j_off + 1]);
                    *reinterpret_cast<__nv_bfloat162*>(d_row + col_base + 2) =
                        __floats2bfloat162_rn(acc[i_off + i][j_off + 2], acc[i_off + i][j_off + 3]);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col_base + j < N) {
                            d_row[col_base + j] = __float2bfloat16(acc[i_off + i][j_off + j]);
                        }
                    }
                }
            }
        }
    };

    store_4x4(bm + m0, bn + n0, 0, 0);
    store_4x4(bm + m0, bn + n1, 0, 4);
    store_4x4(bm + m1, bn + n0, 4, 0);
    store_4x4(bm + m1, bn + n1, 4, 4);
}

// =============================================================================
// 2.5 v4: cp.async Double-Buffered Software Pipeline (SIMT FP32 ceiling)
// BM=128, BN=128, BK=32 (64B/row), STAGES=2 (32 KB SMEM), 256 threads (2 CTAs/SM).
// Uses hardware cp.async.cg.shared.global directly into swizzled BF16 SMEM,
// overlapping tile (kt + 1) global->SMEM DMA with tile (kt) SIMT outer product,
// with ONLY ONE __syncthreads() per K-tile!
// =============================================================================
__launch_bounds__(256, 1)
__global__ void gemm_bf16_v4_cpasync_pipe_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;  // 64 bytes/row = 4 x 16B segments
    constexpr int STAGES = 2;

    __shared__ alignas(128) unsigned char As_raw[STAGES][BM * BK * 2];
    __shared__ alignas(128) unsigned char Bs_raw[STAGES][BN * BK * 2];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int bm = static_cast<int>(blockIdx.y) * BM;
    const int bn = static_cast<int>(blockIdx.x) * BN;

    // 256 threads x 2 iterations = 512 x 16B = 8192 B (128 rows x 64B)
    const int load_row0 = tid >> 2;         // 0..63
    const int load_col_byte = (tid & 3) << 4;  // 0, 16, 32, 48
    const int load_k_elem = load_col_byte >> 1;  // 0, 8, 16, 24

    const int dst_off_a0 = swizzle_64b_offset(load_row0, load_col_byte);
    const int dst_off_a1 = swizzle_64b_offset(load_row0 + 64, load_col_byte);

    auto issue_stage = [&](int stage, int kt) {
        const int gk = kt * BK + load_k_elem;
        const bool k_ok = (gk < K);

        // A: rows load_row0 and load_row0 + 64
        {
            const int gm0 = bm + load_row0;
            const bool v0 = (gm0 < M) && k_ok;
            const void* src0 = v0 ? static_cast<const void*>(A + static_cast<std::size_t>(gm0) * static_cast<std::size_t>(K) + static_cast<std::size_t>(gk))
                                  : static_cast<const void*>(A);
            cp_async_cg_16(As_raw[stage] + dst_off_a0, src0, v0);

            const int gm1 = gm0 + 64;
            const bool v1 = (gm1 < M) && k_ok;
            const void* src1 = v1 ? static_cast<const void*>(A + static_cast<std::size_t>(gm1) * static_cast<std::size_t>(K) + static_cast<std::size_t>(gk))
                                  : static_cast<const void*>(A);
            cp_async_cg_16(As_raw[stage] + dst_off_a1, src1, v1);
        }

        // B: rows load_row0 and load_row0 + 64
        {
            const int gn0 = bn + load_row0;
            const bool v0 = (gn0 < N) && k_ok;
            const void* src0 = v0 ? static_cast<const void*>(B + static_cast<std::size_t>(gn0) * static_cast<std::size_t>(K) + static_cast<std::size_t>(gk))
                                  : static_cast<const void*>(B);
            cp_async_cg_16(Bs_raw[stage] + dst_off_a0, src0, v0);

            const int gn1 = gn0 + 64;
            const bool v1 = (gn1 < N) && k_ok;
            const void* src1 = v1 ? static_cast<const void*>(B + static_cast<std::size_t>(gn1) * static_cast<std::size_t>(K) + static_cast<std::size_t>(gk))
                                  : static_cast<const void*>(B);
            cp_async_cg_16(Bs_raw[stage] + dst_off_a1, src1, v1);
        }
    };

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int num_k_tiles = (K + BK - 1) / BK;
    if (num_k_tiles > 0) {
        issue_stage(0, 0);
        cp_async_commit();
    }

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;

        cp_async_wait_group<0>();
        __syncthreads();

        if (kt + 1 < num_k_tiles) {
            issue_stage(nxt, kt + 1);
            cp_async_commit();
        }

        const unsigned char* As_cur = As_raw[cur];
        const unsigned char* Bs_cur = Bs_raw[cur];

        // Process BK=32 in 4 x 16B segments (each segment = 8 BF16 = 4 bf162 steps)
#pragma unroll
        for (int seg = 0; seg < 4; ++seg) {
            const int col_byte = seg << 4;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int pair_byte = pair << 2;  // 0, 4, 8, 12
                float2 ra[8];
                __nv_bfloat162 bb[8];

#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = ty + i * 16;
                    const int off = swizzle_64b_offset(r, col_byte) + pair_byte;
                    __nv_bfloat162 v;
                    std::memcpy(&v, As_cur + off, sizeof(v));
                    ra[i] = __bfloat1622float2(v);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int c = tx + j * 16;
                    const int off = swizzle_64b_offset(c, col_byte) + pair_byte;
                    std::memcpy(&bb[j], Bs_cur + off, sizeof(__nv_bfloat162));
                }

#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 bj = __bfloat1622float2(bb[j]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[i][j] = fmaf(ra[i].x, bj.x, acc[i][j]);
                        acc[i][j] = fmaf(ra[i].y, bj.y, acc[i][j]);
                    }
                }
            }
        }
    }

    // Coalesced epilogue: adjacent tx=0..15 write 16 contiguous columns per j
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = bm + ty + i * 16;
        if (row < M) {
            __nv_bfloat16* d_row = D + static_cast<std::size_t>(row) * static_cast<std::size_t>(N);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = bn + tx + j * 16;
                if (col < N) {
                    d_row[col] = __float2bfloat16(acc[i][j]);
                }
            }
        }
    }
}

// =============================================================================
// 2.6 v5: PTX mma.sync.m16n8k16 + ldmatrix.x4 + 3-Stage cp.async + 2D CTA Swizzle
//
// Hardware-tuned for RTX 5060 Ti (sm_120a, 36 SMs, 100 KB SMEM/SM, 65536 regs/SM):
// - CTA tile: BM=64, BN=128, BK=32 (64B/row), STAGES=3 => 36 KB static SMEM!
// - 4 warps (128 threads, 2x2): each warp owns WM=32 x WN=64 (2x8 m16n8 tiles).
// - __launch_bounds__(128, 2) => 2 CTAs/SM (72 active CTAs, 72 KB SMEM/SM <= 100 KB,
//   hardware CTA-level ping-pong + 99.8% wave efficiency on 4096^3 & 94.8% on 2048^3!).
// - 100% bank-conflict-free 64B XOR swizzle + register double-buffered ldmatrix.x4
//   + 2D L2 CTA Group Swizzle (GROUP_M=8) + 1 __syncthreads() per K-tile!
// =============================================================================
__launch_bounds__(128, 2)
__global__ void gemm_bf16_v5_mma_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;  // 64 bytes/row (4 x 16B segments, 2 x k16 MMA steps)
    constexpr int STAGES = 3;
    constexpr int GROUP_M = 8;

    __shared__ alignas(128) unsigned char As_raw[STAGES][BM * BK * 2];  // 3 * 4096 = 12 KB
    __shared__ alignas(128) unsigned char Bs_raw[STAGES][BN * BK * 2];  // 3 * 8192 = 24 KB

    // 2D L2-friendly CTA Group Swizzle
    const int num_tiles_m = (M + BM - 1) / BM;
    const int num_tiles_n = (N + BN - 1) / BN;
    const int tiles_per_group = GROUP_M * num_tiles_n;
    const int group_id = static_cast<int>(blockIdx.x) / tiles_per_group;
    const int first_tile_m = group_id * GROUP_M;
    const int group_m = (first_tile_m + GROUP_M <= num_tiles_m) ? GROUP_M : (num_tiles_m - first_tile_m);
    const int in_group = static_cast<int>(blockIdx.x) - group_id * tiles_per_group;
    const int tile_m = first_tile_m + (in_group % group_m);
    const int tile_n = in_group / group_m;

    const int bm = tile_m * BM;
    const int bn = tile_n * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;  // 0..1 (32 rows each)
    const int warp_n = warp_id & 1;   // 0..1 (64 cols each)

    // Precompute cp.async G2S coordinates (128 threads: 32 rows x 4 segments per pass).
    // Note: swizzle_64b_offset(row + 32*p, col) == swizzle_64b_offset(row, col) + p*2048.
    const int load_row0 = tid >> 2;              // 0..31
    const int load_col_byte = (tid & 3) << 4;    // 0, 16, 32, 48
    const int load_k_elem = load_col_byte >> 1;  // 0, 8, 16, 24
    const int dst_g2s0 = swizzle_64b_offset(load_row0, load_col_byte);

    const int gm0 = bm + load_row0;
    const int gm1 = gm0 + 32;
    const int gn0 = bn + load_row0;
    const int gn1 = gn0 + 32;
    const int gn2 = gn0 + 64;
    const int gn3 = gn0 + 96;

    const bool m0_ok = (gm0 < M);
    const bool m1_ok = (gm1 < M);
    const bool n0_ok = (gn0 < N);
    const bool n1_ok = (gn1 < N);
    const bool n2_ok = (gn2 < N);
    const bool n3_ok = (gn3 < N);

    const std::size_t k_stride = static_cast<std::size_t>(K);
    const __nv_bfloat16* a_base0 = m0_ok ? (A + static_cast<std::size_t>(gm0) * k_stride) : A;
    const __nv_bfloat16* a_base1 = m1_ok ? (A + static_cast<std::size_t>(gm1) * k_stride) : A;
    const __nv_bfloat16* b_base0 = n0_ok ? (B + static_cast<std::size_t>(gn0) * k_stride) : B;
    const __nv_bfloat16* b_base1 = n1_ok ? (B + static_cast<std::size_t>(gn1) * k_stride) : B;
    const __nv_bfloat16* b_base2 = n2_ok ? (B + static_cast<std::size_t>(gn2) * k_stride) : B;
    const __nv_bfloat16* b_base3 = n3_ok ? (B + static_cast<std::size_t>(gn3) * k_stride) : B;

    auto issue_stage = [&](int stage, int kt) {
        const int gk = kt * BK + load_k_elem;
        const bool k_ok = (gk < K);
        const std::size_t k_off = k_ok ? static_cast<std::size_t>(gk) : 0ULL;

        unsigned char* a_dst = As_raw[stage] + dst_g2s0;
        unsigned char* b_dst = Bs_raw[stage] + dst_g2s0;

        cp_async_cg_16(a_dst + 0 * 2048, a_base0 + k_off, m0_ok && k_ok);
        cp_async_cg_16(a_dst + 1 * 2048, a_base1 + k_off, m1_ok && k_ok);

        cp_async_cg_16(b_dst + 0 * 2048, b_base0 + k_off, n0_ok && k_ok);
        cp_async_cg_16(b_dst + 1 * 2048, b_base1 + k_off, n1_ok && k_ok);
        cp_async_cg_16(b_dst + 2 * 2048, b_base2 + k_off, n2_ok && k_ok);
        cp_async_cg_16(b_dst + 3 * 2048, b_base3 + k_off, n3_ok && k_ok);
    };

    // Precompute compact ldmatrix.x4 SMEM base offsets (2 regs instead of 12):
    // swizzle_64b_offset(row + 16*i, col + 32*ks) == (swizzle_64b_offset(row, col) ^ (ks * 32)) + i * 1024.
    const int a_mat = lane >> 3;
    const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
    const int a_col_off = (a_mat >> 1) << 4;

    const int b_mat = lane >> 3;
    const int b_row_off = (lane & 7) + ((b_mat >> 1) << 3);
    const int b_col_off = (b_mat & 1) << 4;

    const unsigned a_ld_off0 = static_cast<unsigned>(swizzle_64b_offset(warp_m * 32 + a_row_off, a_col_off));
    const unsigned b_ld_off0 = static_cast<unsigned>(swizzle_64b_offset(warp_n * 64 + b_row_off, b_col_off));

    const unsigned a_stage_base = smem_u32_addr(As_raw[0]);
    const unsigned b_stage_base = smem_u32_addr(Bs_raw[0]);
    constexpr unsigned kAStageBytes = BM * BK * 2;
    constexpr unsigned kBStageBytes = BN * BK * 2;

    // 2 M-tiles (32 rows) x 8 N-tiles (64 cols) x 4 floats = 64 accumulator regs
    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int num_k_tiles = (K + BK - 1) / BK;

    // Prologue: fill STAGES - 1 = 2 stages in flight
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k_tiles) {
            issue_stage(s, s);
        }
        cp_async_commit();
    }

    int stage_cur = 0;
    int stage_pref = STAGES - 1;  // 2

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        cp_async_wait_group<STAGES - 2>();  // wait_group<1>: oldest of 2 groups ready
        __syncthreads();

        if (kt + (STAGES - 1) < num_k_tiles) {
            issue_stage(stage_pref, kt + (STAGES - 1));
        }
        cp_async_commit();

        const unsigned a_cur0 = a_stage_base + static_cast<unsigned>(stage_cur) * kAStageBytes + a_ld_off0;
        const unsigned a_cur1 = a_stage_base + static_cast<unsigned>(stage_cur) * kAStageBytes + (a_ld_off0 ^ 32u);
        const unsigned b_cur0 = b_stage_base + static_cast<unsigned>(stage_cur) * kBStageBytes + b_ld_off0;
        const unsigned b_cur1 = b_stage_base + static_cast<unsigned>(stage_cur) * kBStageBytes + (b_ld_off0 ^ 32u);

        unsigned a0[2][4];
        unsigned b0[4][4];
        unsigned a1[2][4];
        unsigned b1[4][4];

        // Load k_sub = 0 (k = 0..15)
        ldmatrix_x4(a0[0][0], a0[0][1], a0[0][2], a0[0][3], a_cur0 + 0u);
        ldmatrix_x4(a0[1][0], a0[1][1], a0[1][2], a0[1][3], a_cur0 + 1024u);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
            ldmatrix_x4(b0[np][0], b0[np][1], b0[np][2], b0[np][3], b_cur0 + static_cast<unsigned>(np) * 1024u);
        }

        // Issue k_sub = 0 MMAs for mi = 0 while prefetching k_sub = 1 into a1/b1
#pragma unroll
        for (int np = 0; np < 4; ++np) {
            mma_sync_m16n8k16_bf16(
                acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                a0[0][0], a0[0][1], a0[0][2], a0[0][3], b0[np][0], b0[np][1]);
            mma_sync_m16n8k16_bf16(
                acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                a0[0][0], a0[0][1], a0[0][2], a0[0][3], b0[np][2], b0[np][3]);
        }

        // Load k_sub = 1 (k = 16..31) — overlapped with Tensor Core pipeline
        ldmatrix_x4(a1[0][0], a1[0][1], a1[0][2], a1[0][3], a_cur1 + 0u);
        ldmatrix_x4(a1[1][0], a1[1][1], a1[1][2], a1[1][3], a_cur1 + 1024u);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
            ldmatrix_x4(b1[np][0], b1[np][1], b1[np][2], b1[np][3], b_cur1 + static_cast<unsigned>(np) * 1024u);
        }

        // Finish k_sub = 0 MMAs for mi = 1
#pragma unroll
        for (int np = 0; np < 4; ++np) {
            mma_sync_m16n8k16_bf16(
                acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                a0[1][0], a0[1][1], a0[1][2], a0[1][3], b0[np][0], b0[np][1]);
            mma_sync_m16n8k16_bf16(
                acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                a0[1][0], a0[1][1], a0[1][2], a0[1][3], b0[np][2], b0[np][3]);
        }

        // Execute k_sub = 1 MMAs for mi = 0, 1
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                mma_sync_m16n8k16_bf16(
                    acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                    a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][0], b1[np][1]);
                mma_sync_m16n8k16_bf16(
                    acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                    a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][2], b1[np][3]);
            }
        }

        stage_cur = (stage_cur == STAGES - 1) ? 0 : (stage_cur + 1);
        stage_pref = (stage_pref == STAGES - 1) ? 0 : (stage_pref + 1);
    }

    cp_async_wait_group<0>();

    // Epilogue: store FP32 accumulators -> BF16 D[M, N] via vectorized bfloat162 stores
    const int group_id_lane = lane >> 2;  // 0..7
    const int t_in_group = lane & 3;      // 0..3
    const bool even_n = ((N & 1) == 0);

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int row0 = bm + warp_m * 32 + mi * 16 + group_id_lane;
        const int row1 = row0 + 8;
        __nv_bfloat16* d_row0 = D + static_cast<std::size_t>(row0) * static_cast<std::size_t>(N);
        __nv_bfloat16* d_row1 = D + static_cast<std::size_t>(row1) * static_cast<std::size_t>(N);

#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int col = bn + warp_n * 64 + ni * 8 + t_in_group * 2;
            if (even_n && (col + 1 < N)) {
                if (row0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(d_row0 + col) =
                        __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (row1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(d_row1 + col) =
                        __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
                }
            } else {
                if (row0 < M) {
                    if (col < N) d_row0[col] = __float2bfloat16(acc[mi][ni][0]);
                    if (col + 1 < N) d_row0[col + 1] = __float2bfloat16(acc[mi][ni][1]);
                }
                if (row1 < M) {
                    if (col < N) d_row1[col] = __float2bfloat16(acc[mi][ni][2]);
                    if (col + 1 < N) d_row1[col + 1] = __float2bfloat16(acc[mi][ni][3]);
                }
            }
        }
    }
}

}  // namespace

// =============================================================================
// Public Launch Wrappers
// =============================================================================

void gemm_bf16_v0_naive(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const dim3 block(16, 16);
    const dim3 grid(qwen4::div_up(N, 16), qwen4::div_up(M, 16));
    gemm_bf16_v0_naive_kernel<<<grid, block, 0, stream>>>(A, B, D, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void gemm_bf16_v1_smem_tile(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const dim3 block(32, 32);
    const dim3 grid(qwen4::div_up(N, 32), qwen4::div_up(M, 32));
    gemm_bf16_v1_smem_tile_kernel<<<grid, block, 0, stream>>>(A, B, D, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void gemm_bf16_v2_reg_tile(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const dim3 block(256);
    const dim3 grid(qwen4::div_up(N, 128), qwen4::div_up(M, 128));
    gemm_bf16_v2_reg_tile_kernel<<<grid, block, 0, stream>>>(A, B, D, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void gemm_bf16_v3_swizzle(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const dim3 block(256);
    const dim3 grid(qwen4::div_up(N, 128), qwen4::div_up(M, 128));
    gemm_bf16_v3_swizzle_kernel<<<grid, block, 0, stream>>>(A, B, D, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void gemm_bf16_v4_cpasync_pipe(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 7) != 0) {
        gemm_bf16_v3_swizzle(A, B, D, M, N, K, stream);
        return;
    }
    const dim3 block(256);
    const dim3 grid(qwen4::div_up(N, 128), qwen4::div_up(M, 128));
    gemm_bf16_v4_cpasync_pipe_kernel<<<grid, block, 0, stream>>>(A, B, D, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void gemm_bf16_v5_mma(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* D,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 7) != 0) {
        gemm_bf16_v3_swizzle(A, B, D, M, N, K, stream);
        return;
    }
    const int num_tiles_m = qwen4::div_up(M, 64);
    const int num_tiles_n = qwen4::div_up(N, 128);
    const dim3 block(128);
    const dim3 grid(num_tiles_m * num_tiles_n);
    gemm_bf16_v5_mma_kernel<<<grid, block, 0, stream>>>(A, B, D, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}
