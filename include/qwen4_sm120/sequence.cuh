#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// =============================================================================
// qwen4-sm120 Sequence Core API (Stage 3: Gated DeltaNet 3.1-3.3 & QSA 3.4-3.5)
// Zero third-party operator libraries (ONLY libcudart). CUDA C++17 compatible.
// =============================================================================

namespace qwen4::seq {

// Exact Qwen4-35B-A3B Sequence Dimensions (from qwen4_config.json)
constexpr int kGdnNumKeyHeads    = 16;   // linear_num_key_heads
constexpr int kGdnNumValueHeads  = 32;   // linear_num_value_heads (GVA 2:1)
constexpr int kGdnKeyHeadDim     = 128;  // linear_key_head_dim
constexpr int kGdnValueHeadDim   = 128;  // linear_value_head_dim
constexpr int kGdnConvKernel     = 4;    // linear_conv_kernel_dim
constexpr int kGdnConvChannels   = kGdnNumKeyHeads * kGdnKeyHeadDim +
                                   kGdnNumKeyHeads * kGdnKeyHeadDim +
                                   kGdnNumValueHeads * kGdnValueHeadDim;  // 8192
constexpr int kGdnChunkSize      = 64;   // Chunkwise WY block size
constexpr float kGdnL2NormEps    = 1.0e-6f;

constexpr int kQsaNumQHeads      = 16;   // num_attention_heads
constexpr int kQsaNumKvHeads     = 2;    // num_key_value_heads (GQA 8:1)
constexpr int kQsaHeadDim        = 256;  // head_dim
constexpr int kQsaRotaryDim      = 64;   // partial_rotary_factor (0.25) * 256
constexpr float kQsaRopeTheta    = 10000000.0f;
constexpr int kQsaIndexerHeads   = 4;    // indexer_n_heads
constexpr int kQsaIndexerKvHeads = 1;    // indexer_kv_heads
constexpr int kQsaIndexerHeadDim = 128;  // indexer_head_dim
constexpr int kQsaCompressRatio  = 4;    // indexer_compress_ratio
constexpr int kQsaBudgetTokens   = 2048; // indexer_budget
constexpr int kQsaTopGroups      = kQsaBudgetTokens / kQsaCompressRatio;  // 512

// =============================================================================
// 3.1 Gated DeltaNet Decode (State-Resident Fused Recurrence)
// =============================================================================
// Asymmetric GVA contract (H_k = 16, H_v = 32, D_k = D_v = 128):
//   - q: [B, H_k, 128] BF16, k: [B, H_k, 128] BF16, v: [B, H_v, 128] BF16
//   - state_in / state_out: [B, H_v, 128, 128] FP32 (layout [b, h_v, dv, dk],
//     dk contiguous; 2.0 MiB/layer for B=1). state_out may alias state_in.
//   - out: [B, H_v, 128] BF16
//   - Exact GDN step (with L2 norm on q, k and scale = 1/sqrt(128) if <= 0):
//       q_hat = q / sqrt(||q||^2 + eps),  k_hat = k / sqrt(||k||^2 + eps)
//       S'    = exp(g) * S_{t-1}
//       S_t   = S' + beta * (v - S'^T k_hat) outer k_hat
//       o_t   = (S_t^T q_hat) * scale
//   - Fused gate version also computes in-kernel:
//       g    = -exp(A_log[h_v]) * softplus(a[b, h_v] + dt_bias[h_v])
//       beta = sigmoid(b[b, h_v])

void gdn_decode_fused(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* a_raw,
    const __nv_bfloat16* b_raw,
    const float* A_log,
    const float* dt_bias,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* out,
    int B,
    int H_k,
    int H_v,
    float scale = 0.0f,
    float eps = kGdnL2NormEps,
    cudaStream_t stream = 0);

// P2-3: Fused GDN Decode + in-register sigmoid(z_gate) output gating.
// Applies out[i] = gdn_out[i] * (1.0f / (1.0f + __expf(-z_gate[i]))) before writing BF16 out,
// eliminating the separate engine_sigmoid_gate_bf16 launch and 4096-BF16 global round-trip.
// If z_gate == nullptr, behaves identically to gdn_decode_fused.
void gdn_decode_fused_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* a_raw,
    const __nv_bfloat16* b_raw,
    const float* A_log,
    const float* dt_bias,
    const __nv_bfloat16* z_gate,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* out,
    int B,
    int H_k,
    int H_v,
    float scale = 0.0f,
    float eps = kGdnL2NormEps,
    cudaStream_t stream = 0);

// P2-2: High-MBU Fused W_a + W_b BF16 GEMV for GDN Decode (64 rows, in-CTA Split-K + L1::no_allocate).
// Eliminates 32/36 SM starvation of 2x gemv_bf16_v3_shuffle(32, 2048) and cuts 60 -> 30 launches/tok.
void gdn_wa_wb_gemv_fused(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W_a,
    const __nv_bfloat16* W_b,
    __nv_bfloat16* out_a,
    __nv_bfloat16* out_b,
    int N_a,
    int N_b,
    int K,
    cudaStream_t stream = 0);

inline void gdn_wa_wb_gemv_fused(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W_a,
    const __nv_bfloat16* W_b,
    __nv_bfloat16* out_a,
    __nv_bfloat16* out_b,
    cudaStream_t stream = 0) {
    gdn_wa_wb_gemv_fused(x, W_a, W_b, out_a, out_b,
                         kGdnNumValueHeads, kGdnNumValueHeads, 2048, stream);
}

void gdn_decode_precomputed_gate(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* out,
    int B,
    int H_k,
    int H_v,
    bool normalize_qk = true,
    float scale = 0.0f,
    float eps = kGdnL2NormEps,
    cudaStream_t stream = 0);

// Naive scalar decode baseline (1 thread per (h_v, dv), unvectorized) for benchmarking contrast.
void gdn_decode_naive_v0(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* a_raw,
    const __nv_bfloat16* b_raw,
    const float* A_log,
    const float* dt_bias,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* out,
    int B,
    int H_k,
    int H_v,
    float scale = 0.0f,
    float eps = kGdnL2NormEps,
    cudaStream_t stream = 0);

// =============================================================================
// 3.2 Gated DeltaNet Causal Short Conv1D (W = 4) + Fused SiLU
// =============================================================================
// Ring-buffer state layout: conv_state[4, C] BF16 (row-major, C contiguous).
// At decode step with `ring_pos` in [0, 3]:
//   - Slot `(ring_pos + 1) & 3` holds x_{t-3}
//   - Slot `(ring_pos + 2) & 3` holds x_{t-2}
//   - Slot `(ring_pos + 3) & 3` holds x_{t-1}
//   - Slot `ring_pos` is overwritten IN-PLACE with x_t (1 write instead of 3 shifts!)
//   - weight: [4, C] BF16 (weight[0] -> x_{t-3}, ..., weight[3] -> x_t)
//   - bias: [C] BF16 (optional, pass nullptr if none)
//   - Caller advances `ring_pos = (ring_pos + 1) & 3` after each step.

void gdn_conv1d_decode_ring(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* y,
    int C,
    int ring_pos,
    cudaStream_t stream = 0);

// Naive 3-slot shift-buffer decode baseline: conv_state_3[3, C] shifted every step.
void gdn_conv1d_decode_shift_naive(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* conv_state_3,
    __nv_bfloat16* y,
    int C,
    cudaStream_t stream = 0);

// Prefill causal conv1d + fused SiLU with register sliding window (zero redundant reads).
//   - x, y: [T, C] BF16 (row-major)
//   - conv_state_in: optional [4, C] BF16 ring buffer prior to t=0 (nullptr -> zeros)
//   - conv_state_out: optional [4, C] BF16 updated ring buffer after T tokens
//     (ready for next decode at ring_pos = (in_ring_pos + T) & 3; may alias conv_state_in).
void gdn_conv1d_prefill_silu(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* conv_state_in,
    __nv_bfloat16* conv_state_out,
    __nv_bfloat16* y,
    int T,
    int C,
    int in_ring_pos = 0,
    cudaStream_t stream = 0);

// =============================================================================
// 3.3 Gated DeltaNet Prefill Chunkwise Parallel (BT = 64 WY + sm_120a MMA)
// =============================================================================
// Inputs:
//   - q: [T, H_k, 128] BF16, k: [T, H_k, 128] BF16, v: [T, H_v, 128] BF16
//   - g: [T, H_v] FP32 (log decay <= 0), beta: [T, H_v] FP32 in (0, 1)
//   - initial_state: optional [H_v, 128, 128] FP32 (nullptr -> zero state)
//   - final_state:   optional [H_v, 128, 128] FP32 (may alias initial_state)
//   - out: [T, H_v, 128] BF16
// Zero dynamic allocation: caller pre-allocates `workspace` with
// gdn_prefill_chunkwise_workspace_bytes(T, H_k, H_v) bytes.

std::size_t gdn_prefill_chunkwise_workspace_bytes(int T, int H_k, int H_v);

void gdn_prefill_chunkwise(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const float* initial_state,
    float* final_state,
    __nv_bfloat16* out,
    void* workspace,
    int T,
    int H_k,
    int H_v,
    float scale = 0.0f,
    float eps = kGdnL2NormEps,
    cudaStream_t stream = 0);

// Serial step-by-step recurrent prefill baseline (no chunkwise WY / no Tensor Core)
// for direct apples-to-apples speedup comparison against gdn_prefill_chunkwise.
void gdn_prefill_recurrent_naive(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const float* initial_state,
    float* final_state,
    __nv_bfloat16* out,
    int T,
    int H_k,
    int H_v,
    float scale = 0.0f,
    float eps = kGdnL2NormEps,
    cudaStream_t stream = 0);

// =============================================================================
// 3.4 QSA Indexer (4-Token Mean Compress + 4-Head Scoring + Parallel Top-512)
// =============================================================================
// Exact Qwen4-35B-A3B Indexer contract:
//   - H_idx = 4, H_idx_kv = 1, D_idx = 128, compress_ratio R = 4, top_k_groups = 512 (budget = 2048)
//   - 100% GPU-resident: ZERO host-device sync / transfer! Zero dynamic alloc!

// Step 3.4a: 4-token mean pooling: k_raw[seq_len, 128] -> k_pooled[seq_len / 4, 128] (BF16)
void qsa_indexer_compress_keys(
    const __nv_bfloat16* k_raw,
    __nv_bfloat16* k_pooled,
    int seq_len,
    int D_idx = kQsaIndexerHeadDim,
    cudaStream_t stream = 0);

// Required FP32 score workspace bytes for qsa_indexer_select_top_groups.
std::size_t qsa_indexer_workspace_bytes(int num_groups);

// Step 3.4b + 3.4c: Score all `num_groups` compressed keys against `q_idx[H_idx, 128]`
//   score[g] = sum_{h=0..H_idx-1} w[h] * ReLU((q_idx[h] . k_pooled[g]) / sqrt(D_idx))
// and select the exact `top_k_groups` (default 512) highest-scoring groups in ascending
// group-ID order (ties broken deterministically by lower group ID) via 4-pass GPU Radix Select.
//   - head_weights: optional [H_idx] FP32 (nullptr -> all 1.0f)
//   - workspace: pre-allocated buffer of size qsa_indexer_workspace_bytes(num_groups)
//   - top_groups_out: [min(num_groups, top_k_groups)] int32_t (device memory, ascending order)
void qsa_indexer_select_top_groups(
    const __nv_bfloat16* q_idx,
    const __nv_bfloat16* k_pooled,
    const float* head_weights,
    int32_t* top_groups_out,
    float* scores_workspace,
    int num_groups,
    int top_k_groups = kQsaTopGroups,
    int H_idx = kQsaIndexerHeads,
    int D_idx = kQsaIndexerHeadDim,
    cudaStream_t stream = 0);

// =============================================================================
// 3.5 QSA Sparse FlashAttention / FlashDecoding (Hq=16, Hkv=2, D=256, RoPE 0.25)
// =============================================================================

// In-place Partial RoPE (rotates only the first rotary_dim = 64 dims of head_dim = 256;
// dims [64..255] are untouched, zero wasted DRAM traffic!).
//   - x: [T, H, D] BF16 (row-major)
void qsa_apply_partial_rope_inplace(
    __nv_bfloat16* x,
    int T,
    int H,
    int D = kQsaHeadDim,
    int rotary_dim = kQsaRotaryDim,
    int pos_offset = 0,
    float theta = kQsaRopeTheta,
    cudaStream_t stream = 0);

// P2-4: Fused QSA Decode Partial RoPE (Q + K) + KV Cache Append in ONE launch.
// Replaces qsa_apply_partial_rope_inplace(Q) + qsa_apply_partial_rope_inplace(K) + engine_qsa_kv_append.
//   - q_buf: [H_q, D] BF16 (rotated in-place on [0..rotary_dim-1])
//   - k_buf: [H_kv, D] BF16 (rotated in-place on [0..rotary_dim-1] and appended to k_cache[pos])
//   - v_buf: [H_kv, D] BF16 (appended directly to v_cache[pos])
//   - k_cache, v_cache: [max_seq_len, H_kv, D] BF16
void qsa_rope_qk_kv_append_fused(
    __nv_bfloat16* q_buf,
    __nv_bfloat16* k_buf,
    const __nv_bfloat16* v_buf,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int pos,
    float rope_theta = kQsaRopeTheta,
    cudaStream_t stream = 0,
    int H_q = kQsaNumQHeads,
    int H_kv = kQsaNumKvHeads,
    int D = kQsaHeadDim,
    int rotary_dim = kQsaRotaryDim);

// Required workspace bytes for Split-K QSA Sparse FlashDecoding.
std::size_t qsa_sparse_decode_workspace_bytes(int H_q, int D, int split_k);

// 3.5A: QSA Sparse FlashDecoding (GQA 8:1, D = 256, Online Softmax + 2-Stage Split-K).
//   - q: [H_q, 256] BF16
//   - k_cache, v_cache: [kv_cache_len, H_kv, 256] BF16
//   - top_groups: optional [num_selected_groups] int32_t (each group g selects 4 tokens [4g..4g+3]).
//                 If top_groups == nullptr, attends densely over [0 .. num_selected_groups*4 - 1].
//   - out: [H_q, 256] BF16
//   - workspace: pre-allocated with qsa_sparse_decode_workspace_bytes(H_q, D, split_k)
//   - split_k: number of K-splits per KV head (default 18 -> 36 CTAs on 36 SMs, or 36 -> 72 CTAs)
void qsa_sparse_decode(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* top_groups,
    __nv_bfloat16* out,
    void* workspace,
    int num_selected_groups,
    int kv_valid_len,
    int H_q = kQsaNumQHeads,
    int H_kv = kQsaNumKvHeads,
    int D = kQsaHeadDim,
    int split_k = 18,
    float scale = 0.0f,
    cudaStream_t stream = 0);

// Naive non-split-K FlashDecoding baseline (1 CTA per query head, no GQA KV sharing) for contrast.
void qsa_sparse_decode_naive(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* top_groups,
    __nv_bfloat16* out,
    int num_selected_groups,
    int kv_valid_len,
    int H_q = kQsaNumQHeads,
    int H_kv = kQsaNumKvHeads,
    int D = kQsaHeadDim,
    float scale = 0.0f,
    cudaStream_t stream = 0);

// 3.5B: QSA Causal FlashAttention Prefill (sm_120a Tensor Core mma.sync.m16n8k16 + Online Softmax)
// Zero N x N attention matrix materialization! Supports D = 256, GQA 8:1 (Hq=16, Hkv=2), 0 spill.
//   - q: [seq_len, H_q, 256] BF16
//   - k, v: [seq_len, H_kv, 256] BF16
//   - out: [seq_len, H_q, 256] BF16
void qsa_flash_prefill_causal(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int seq_len,
    int H_q = kQsaNumQHeads,
    int H_kv = kQsaNumKvHeads,
    int D = kQsaHeadDim,
    float scale = 0.0f,
    cudaStream_t stream = 0);

}  // namespace qwen4::seq
