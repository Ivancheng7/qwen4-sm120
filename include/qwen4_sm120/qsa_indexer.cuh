#pragma once

#include "q4sm120_paged_kv.cuh"
#include "qwen4_sm120/common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

// =============================================================================
// True 10-Layer Qwen4 QSA Indexer & Sparse Paged Attention (128K / 1M-Capable)
//
// Exact Qwen4-35B-A3B QSA mathematical contract:
//   - Attention: Hq = 16, Hkv = 2, D = 256, rotary_dim = 64, rope_theta = 1e7
//   - Indexer:   H_idx = 4, H_idx_kv = 1, D_idx = 128, rotary_dim = 64,
//                compress_ratio R = 4, budget B = 2048 (top_k_groups = 512)
//   - Compressed key for complete 4-token block b (positions [4b .. 4b+3]):
//       pooled_k[b] = RoPE_64(RMSNorm_128(bf16(mean(k_raw[4b..4b+3]))), 4*b)
//   - Block score for query at position p (c = (p + 1) / 4 complete blocks):
//       score[b] = (1 / sqrt(128)) * sum_{h=0..3} ReLU(<q_idx[h](p), pooled_k[b]>)
//   - Selection:
//       * If c <= 512: dense over all [0..p] (count = -1; bit-exact causal attn)
//       * If c >  512: exact top-512 blocks (tie-break by lower block ID,
//         emitted in ascending order) + trailing incomplete tail [4*c .. p].
//
// Memory alignment with PagedKvPool:
//   - Each 16-token physical page `pid` stores 4 compressed Indexer K blocks.
//   - ALL compressed Indexer K blocks stay GPU-resident (~41.25 MiB @ 128K in
//     FP8_E4M3 or ~80 MiB in BF16 across all 10 QSA layers), so 128K scoring
//     never touches PCIe even when cold KV pages reside in Pinned Host RAM!
//
// Core linkage: libcudart ONLY. Zero std::exit(). All kernels 0 stack / 0 spill.
// =============================================================================

namespace qwen4::qsa_idx {

constexpr int kIdxHeads         = 4;
constexpr int kIdxHeadDim       = 128;
constexpr int kIdxRotaryDim     = 64;
constexpr int kIdxCompressRatio = 4;
constexpr int kIdxBlocksPerPage = qwen4::paged_kv::kKvPageTokens / kIdxCompressRatio;  // 4
constexpr int kIdxBudgetTokens  = 2048;
constexpr int kIdxTopGroups     = kIdxBudgetTokens / kIdxCompressRatio;  // 512
constexpr int kQsaSparseSplitK  = 16;
constexpr int kPrefillSubChunkT = 64;  // Constant peak workspace for arbitrary prefill length

enum class IndexerKFormat : std::uint32_t {
    BF16     = 0u,  // 256 B / block -> 80.0 MiB across 10L @ 128K
    FP8_E4M3 = 1u,  // 128 B E4M3 + 4 B FP32 scale / block -> 41.25 MiB across 10L @ 128K
};

// Trivially-copyable per-layer device view of GPU-resident compressed Indexer K pages.
// Indexed by the SAME physical page ID `pid` used by `PagedKvPool` (0 .. total_pages - 1).
struct IndexerKLayerDeviceView {
    std::uint8_t*  d_k_data      = nullptr;  // [total_pages, 4, row_bytes]
    float*         d_k_scales    = nullptr;  // [total_pages, 4] FP32 (only for FP8_E4M3)
    int            total_pages   = 0;
    IndexerKFormat format        = IndexerKFormat::FP8_E4M3;

    __host__ __device__ __forceinline__ bool valid() const {
        return d_k_data != nullptr && total_pages > 0;
    }

    __host__ __device__ __forceinline__ std::size_t block_data_bytes() const {
        return (format == IndexerKFormat::BF16)
                   ? (static_cast<std::size_t>(kIdxHeadDim) * sizeof(__nv_bfloat16))
                   : static_cast<std::size_t>(kIdxHeadDim);
    }

    __host__ __device__ __forceinline__ std::uint8_t* block_data_ptr(int pid, int sub_blk) const {
        const std::size_t idx = static_cast<std::size_t>(pid) * static_cast<std::size_t>(kIdxBlocksPerPage) +
                                static_cast<std::size_t>(sub_blk);
        return d_k_data + idx * block_data_bytes();
    }

    __host__ __device__ __forceinline__ float* block_scale_ptr(int pid, int sub_blk) const {
        const std::size_t idx = static_cast<std::size_t>(pid) * static_cast<std::size_t>(kIdxBlocksPerPage) +
                                static_cast<std::size_t>(sub_blk);
        return d_k_scales + idx;
    }
};

// GPU-resident pool of compressed Indexer K pages aligned 1-to-1 with PagedKvPool page IDs.
struct IndexerKPool {
    int            num_qsa_layers = qwen4::paged_kv::kDefaultQsaLayers;
    int            total_pages    = 0;
    IndexerKFormat format         = IndexerKFormat::FP8_E4M3;
    void*          d_arena        = nullptr;
    std::size_t    gpu_bytes      = 0;
    std::vector<IndexerKLayerDeviceView> layers;

    IndexerKPool() = default;
    ~IndexerKPool() { release(); }

    IndexerKPool(const IndexerKPool&) = delete;
    IndexerKPool& operator=(const IndexerKPool&) = delete;

    cudaError_t allocate(
        int num_layers,
        int total_kv_pages,
        IndexerKFormat fmt = IndexerKFormat::FP8_E4M3);
    void release();

    const IndexerKLayerDeviceView& layer_view(int qsa_idx) const {
        return layers[static_cast<std::size_t>(qsa_idx)];
    }

    // Mirror page migration when PagedKvPool moves a page from src_pid -> dst_pid.
    // Keeps GPU-resident Indexer K 1-to-1 with PagedKvPool block tables (< 0.5 us D2D!).
    cudaError_t copy_page_all_layers(
        std::int32_t src_pid,
        std::int32_t dst_pid,
        cudaStream_t stream = 0) const;
};

// Constant-peak-memory workspace for QSA Indexer scoring, Top-512 selection, and Split-K decode.
struct QsaIndexerWorkspace {
    int         max_blocks      = 0;  // e.g. 32768 for 128K (or dynamically grown for 256K-1M)
    int         max_sub_tokens  = kPrefillSubChunkT;
    int         top_k_groups    = kIdxTopGroups;
    void*       d_buf           = nullptr;
    std::size_t device_bytes    = 0;

    float*        d_scores       = nullptr;  // [max_sub_tokens, max_blocks] FP32
    std::int32_t* d_top_groups   = nullptr;  // [max_sub_tokens, top_k_groups] int32
    std::int32_t* d_sel_counts   = nullptr;  // [max_sub_tokens] int32 (-1 = dense, else top_k_groups)
    float*        d_splitk_m     = nullptr;  // [4, 16, kQsaSparseSplitK] FP32
    float*        d_splitk_l     = nullptr;  // [4, 16, kQsaSparseSplitK] FP32
    float*        d_splitk_o     = nullptr;  // [4, 16, kQsaSparseSplitK, 256] FP32

    QsaIndexerWorkspace() = default;
    ~QsaIndexerWorkspace() { release(); }

    QsaIndexerWorkspace(const QsaIndexerWorkspace&) = delete;
    QsaIndexerWorkspace& operator=(const QsaIndexerWorkspace&) = delete;

    cudaError_t allocate(
        int max_compressed_blocks = 32768,
        int sub_tokens = kPrefillSubChunkT,
        int top_k = kIdxTopGroups);
    cudaError_t ensure_blocks(int required_blocks);
    void release();
};

// -----------------------------------------------------------------------------
// 1. Prepare Indexer Q (RMSNorm + FP64 RoPE(64)) and Compress/Append Indexer K
//    - Maintains per-layer 3-token raw-K tail `d_tail_k [3, 128]` BF16 so
//      chunked prefill & single-token decode produce bit-identical pooled keys.
//    - CUDA-Graph safe when `d_pos != nullptr`!
// -----------------------------------------------------------------------------
cudaError_t qsa_indexer_prepare_and_append(
    const __nv_bfloat16* q_idx_raw,     // [T, 4, 128] BF16 (nullptr for KV-only)
    const __nv_bfloat16* k_idx_raw,     // [T, 128] BF16
    const float* q_norm_w,              // [128] F32 (nullptr for KV-only)
    const float* k_norm_w,              // [128] F32
    __nv_bfloat16* q_idx_out,           // [T, 4, 128] BF16 (nullptr for KV-only)
    __nv_bfloat16* d_tail_k,            // [3, 128] BF16 per-layer rolling tail (updated in-place)
    const IndexerKLayerDeviceView& idx_k,
    const std::int32_t* d_block_table,  // [num_logical_pages] int32 physical page IDs
    int num_logical_pages,
    int T,
    int pos_offset_fallback,
    const int* d_pos,                   // optional dynamic device pos (Graph-safe!)
    float eps = 1.0e-6f,
    double rope_theta = 1.0e7,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// 2. Score Compressed Indexer K & Exact 4-Pass GPU Radix Select Top-512 Groups
//    - `T <= ws.max_sub_tokens` (e.g. T=1, T=3, or prefill sub-chunk <= 64).
//    - Sets `ws.d_sel_counts[t] = -1` (dense) whenever `(pos + 1) / 4 <= top_k`.
//    - CUDA-Graph safe via `*d_pos`!
// -----------------------------------------------------------------------------
cudaError_t qsa_indexer_select_top512(
    const __nv_bfloat16* q_idx,         // [T, 4, 128] BF16 (post-norm, post-RoPE)
    const IndexerKLayerDeviceView& idx_k,
    const std::int32_t* d_block_table,
    int num_logical_pages,
    int T,
    int pos_offset_fallback,
    const int* d_pos,                   // optional dynamic device pos (Graph-safe!)
    QsaIndexerWorkspace& ws,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// 3. Split-K Sparse Paged QSA Decode Attention (T = 1..4, Graph-safe via *d_pos!)
//    - Reads selected top-512 groups (2,048 tokens) + trailing 0..3 tail tokens
//      (or full dense [0..pos] when `d_sel_counts[t] < 0`) transparently from
//      both GPU hot pages and Pinned Mapped Host cold pages!
// -----------------------------------------------------------------------------
cudaError_t qsa_sparse_attend_paged_decode(
    const __nv_bfloat16* q,             // [T, 16, 256] BF16
    const qwen4::paged_kv::PagedKvLayerDeviceView& kv,
    const std::int32_t* d_block_table,
    int num_logical_pages,
    const QsaIndexerWorkspace& ws,      // uses d_top_groups, d_sel_counts, d_splitk_*
    __nv_bfloat16* out,                 // [T, 16, 256] BF16
    int T,                              // 1..4
    int pos_offset_fallback,
    const int* d_pos,                   // optional dynamic device pos (Graph-safe!)
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// 4. Chunked-Prefill Sparse Paged QSA Attention (Arbitrary T, Constant Peak WS!)
//    - Automatically loops in sub-chunks of `<= ws.max_sub_tokens` (64), running
//      true Indexer Top-512 selection per query token + sparse causal paged attn.
//    - Zero N x N attention matrix materialization; scales cleanly 4K -> 128K -> 1M!
// -----------------------------------------------------------------------------
cudaError_t qsa_sparse_attend_paged_prefill(
    const __nv_bfloat16* q,             // [T, 16, 256] BF16
    const __nv_bfloat16* q_idx,         // [T, 4, 128] BF16 (post-norm, post-RoPE)
    const qwen4::paged_kv::PagedKvLayerDeviceView& kv,
    const IndexerKLayerDeviceView& idx_k,
    const std::int32_t* d_block_table,
    int num_logical_pages,
    QsaIndexerWorkspace& ws,
    __nv_bfloat16* out,                 // [T, 16, 256] BF16
    int T,
    int pos_offset,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// 5. 0-Bit-Diff Speculative T=3 Rollback for 10L Indexer Rolling 3-Token K Tail
//    - Restores `d_live_tail_k [num_qsa, 3, 128]` from pre-verify snapshot
//      `d_snap_tail_k [num_qsa, 3, 128]` and replays the `n_keep` (1 or 2)
//      accepted raw indexer keys from `d_k_tape_t3 [num_qsa, 3, 128]` at `base_pos`.
// -----------------------------------------------------------------------------
cudaError_t qsa_indexer_tail_rewind_replay(
    const __nv_bfloat16* d_snap_tail_k,  // [num_qsa, 3, 128] BF16
    const __nv_bfloat16* d_k_tape_t3,    // [num_qsa, 3, 128] BF16
    __nv_bfloat16* d_live_tail_k,        // [num_qsa, 3, 128] BF16
    int num_qsa_layers,
    int base_pos,
    int n_keep,                          // 0, 1, or 2 accepted tokens
    cudaStream_t stream = 0);

}  // namespace qwen4::qsa_idx
