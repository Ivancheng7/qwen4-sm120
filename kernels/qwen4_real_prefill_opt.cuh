#pragma once

#include "qwen4_real_loader.cuh"
#include "qwen4_sm120/common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// =============================================================================
// Track A: Zero-cuBLAS sm_120a Tensor Core Prefill Engine for Real GGUF Weights
//
// Core library linkage: libcudart ONLY (zero cuBLAS/cuDNN/CUTLASS/FlashInfer).
// Every kernel targets 0 B stack frame, 0 spill stores, 0 spill loads.
//
// Supported real Qwen4-35B-A3B-UD-IQ2_XS GGUF types:
//   - Dense projections: Q8_0, Q5_K, Q6_K, BF16, F32 (also IQ2_XS, IQ2_S, IQ3_XXS)
//   - MoE routed experts: IQ2_XS / IQ2_S (gate/up), IQ2_S / IQ3_XXS (down)
//   - MoE shared expert: Q8_0 (gate/up/down)
//
// Key paradigm breakthroughs over v0 (qwen4_real_kernels.cu):
//   1. Fused On-the-Fly GGUF Dequant-to-Swizzled-SMEM + mma.sync.m16n8k16.bf16:
//      - 0 B GMEM weight scratch (eliminates 48 MiB tc_w & 3x DRAM round-trip!)
//      - Direct FP32 input -> BF16 SMEM -> FP32 output (eliminates cast kernels)
//      - Arbitrary M >= 1 and arbitrary N >= 1 (fixes N=260 HC-down TC fallback!)
//      - L1-TEX __ldg() grid lookup (eliminates __constant__ 32-way serialization!)
//   2. Fused Grouped-by-Expert Tensor Core MoE Prefill (Zero atomicAdd!):
//      - GPU expert grouping + compact M-tile task list (0 host syncs, Graph-safe)
//      - Fused Gate+Up+SiLU TC kernel reads compressed expert weights ONCE per tile
//      - Down TC kernel reads contiguous BF16 inter_sorted & writes contiguous BF16
//        out_sorted -> deterministic coalesced combine with shared expert!
// =============================================================================

namespace qwen4::real {

struct PrefillOptScratch {
    static constexpr int kDefaultMaxChunkT = 512;

    void* d_buf            = nullptr;
    std::size_t buf_bytes  = 0;
    int max_chunk_t        = 0;
    bool owns_memory       = false;

    // Sub-allocated pointers inside d_buf (all 256B aligned)
    __nv_bfloat16* inter_sorted   = nullptr;  // [max_chunk_t * 8, 512]   (4 MiB @ T=512)
    __nv_bfloat16* out_sorted     = nullptr;  // [max_chunk_t * 8, 2048]  (16 MiB @ T=512)
    float*         sh_inter       = nullptr;  // [max_chunk_t, 512]       (1 MiB @ T=512)
    float*         sh_gate_scalar = nullptr;  // [max_chunk_t]            (2 KiB @ T=512)
    int*           expert_off     = nullptr;  // [257]
    int*           expert_cur     = nullptr;  // [256]
    int*           sorted_tok     = nullptr;  // [max_chunk_t * 8]
    int*           tok_slot_pos   = nullptr;  // [max_chunk_t * 8] (maps tok*8+slot -> sorted idx)
    int*           tile_eid       = nullptr;  // [max_tiles]
    int*           tile_m_start   = nullptr;  // [max_tiles]
    int*           tile_m_count   = nullptr;  // [max_tiles]
    int*           num_tiles      = nullptr;  // [1]

    static constexpr int max_tiles_for(int chunk_t) {
        // Upper bound for BM=16 (or BM=32/64): 256 experts + (chunk_t * 8) / 16
        return 256 + ((chunk_t * 8) / 16) + 16;
    }

    static std::size_t required_bytes(int chunk_t = kDefaultMaxChunkT) {
        auto align256 = [](std::size_t x) { return (x + 255u) & ~static_cast<std::size_t>(255u); };
        const std::size_t T  = static_cast<std::size_t>(chunk_t);
        const std::size_t MT = static_cast<std::size_t>(max_tiles_for(chunk_t));
        std::size_t off = 0;
        off = align256(off) + T * 8u * 512u * sizeof(__nv_bfloat16);   // inter_sorted
        off = align256(off) + T * 8u * 2048u * sizeof(__nv_bfloat16);  // out_sorted
        off = align256(off) + T * 512u * sizeof(float);                // sh_inter
        off = align256(off) + T * sizeof(float);                       // sh_gate_scalar
        off = align256(off) + 257u * sizeof(int);                      // expert_off
        off = align256(off) + 256u * sizeof(int);                      // expert_cur
        off = align256(off) + T * 8u * sizeof(int);                    // sorted_tok
        off = align256(off) + T * 8u * sizeof(int);                    // tok_slot_pos
        off = align256(off) + MT * sizeof(int);                        // tile_eid
        off = align256(off) + MT * sizeof(int);                        // tile_m_start
        off = align256(off) + MT * sizeof(int);                        // tile_m_count
        off = align256(off) + 16u * sizeof(int);                       // num_tiles
        return align256(off);
    }

    void bind(void* external_buf, std::size_t bytes, int chunk_t = kDefaultMaxChunkT) {
        auto align256 = [](std::size_t x) { return (x + 255u) & ~static_cast<std::size_t>(255u); };
        const std::size_t need = required_bytes(chunk_t);
        if (!external_buf || bytes < need) {
            std::fprintf(stderr, "[ERROR] PrefillOptScratch::bind needs %zu B, got %zu B\n", need, bytes);
            qwen4::set_last_cuda_error(cudaErrorInvalidValue);
            return;
        }
        d_buf       = external_buf;
        buf_bytes   = bytes;
        max_chunk_t = chunk_t;
        owns_memory = false;

        auto* base = static_cast<std::uint8_t*>(d_buf);
        const std::size_t T  = static_cast<std::size_t>(chunk_t);
        const std::size_t MT = static_cast<std::size_t>(max_tiles_for(chunk_t));
        std::size_t off = 0;
        auto alloc_slice = [&](std::size_t sz) -> void* {
            off = align256(off);
            void* p = base + off;
            off += sz;
            return p;
        };

        inter_sorted   = static_cast<__nv_bfloat16*>(alloc_slice(T * 8u * 512u * sizeof(__nv_bfloat16)));
        out_sorted     = static_cast<__nv_bfloat16*>(alloc_slice(T * 8u * 2048u * sizeof(__nv_bfloat16)));
        sh_inter       = static_cast<float*>(alloc_slice(T * 512u * sizeof(float)));
        sh_gate_scalar = static_cast<float*>(alloc_slice(T * sizeof(float)));
        expert_off     = static_cast<int*>(alloc_slice(257u * sizeof(int)));
        expert_cur     = static_cast<int*>(alloc_slice(256u * sizeof(int)));
        sorted_tok     = static_cast<int*>(alloc_slice(T * 8u * sizeof(int)));
        tok_slot_pos   = static_cast<int*>(alloc_slice(T * 8u * sizeof(int)));
        tile_eid       = static_cast<int*>(alloc_slice(MT * sizeof(int)));
        tile_m_start   = static_cast<int*>(alloc_slice(MT * sizeof(int)));
        tile_m_count   = static_cast<int*>(alloc_slice(MT * sizeof(int)));
        num_tiles      = static_cast<int*>(alloc_slice(16u * sizeof(int)));
    }

    void allocate(int chunk_t = kDefaultMaxChunkT) {
        const std::size_t need = required_bytes(chunk_t);
        void* p = nullptr;
        cudaError_t err = cudaMalloc(&p, need);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[ERROR] PrefillOptScratch cudaMalloc(%zu B) failed: %s\n",
                         need, cudaGetErrorString(err));
            qwen4::set_last_cuda_error(err);
            return;
        }
        bind(p, need, chunk_t);
        owns_memory = true;
    }

    void free_all() {
        if (owns_memory && d_buf) {
            cudaFree(d_buf);
        }
        d_buf = nullptr;
        buf_bytes = 0;
        max_chunk_t = 0;
        owns_memory = false;
    }
};

// -----------------------------------------------------------------------------
// 1. Fused Dense Projection (0 B scratch, Tensor Core BF16 MMA for all GGUF types)
//    Y[M, N] = X[M, K] @ W[N, K]^T  (FP32 in, FP32 out; supports arbitrary M, N)
// -----------------------------------------------------------------------------
void real_linear_prefill_opt(
    const float* x,
    const GgufTensorView& w,
    float* y,
    int M,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// 2. Fused Grouped-by-Expert Tensor Core MoE Forward (256 routed + 1 shared)
//    out[T, 2048] = shexp_gate * Shexp(x) + sum_{k=0..7} topk_w * Expert_k(x)
//    Automatically chunks if T > scratch.max_chunk_t (zero extra VRAM!).
// -----------------------------------------------------------------------------
void real_moe_forward_prefill_opt(
    const float* x,
    const int* topk_ids,
    const float* topk_weights,
    const GgufTensorView& gate_exps,
    const GgufTensorView& up_exps,
    const GgufTensorView& down_exps,
    const GgufTensorView& gate_shexp,
    const GgufTensorView& up_shexp,
    const GgufTensorView& down_shexp,
    const float* shexp_gate_w,
    float* out,
    int T,
    PrefillOptScratch& scratch,
    cudaStream_t stream = 0);

}  // namespace qwen4::real
