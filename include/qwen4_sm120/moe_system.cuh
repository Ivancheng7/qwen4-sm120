#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwen4::moe {

// =============================================================================
// Qwen4-35B-A3B Exact MoE Contract (from Qwen4-35B-A3B config.json)
// =============================================================================
constexpr int kQwen4Hidden = 2048;
constexpr int kQwen4NumExperts = 256;
constexpr int kQwen4TopK = 8;
constexpr int kQwen4Intermediate = 512;
constexpr int kQwen4SharedIntermediate = 512;
constexpr int kQwen4ActivePaths = kQwen4TopK + 1;  // 8 routed experts + 1 shared expert

// =============================================================================
// Milestone 5.1 — Repacked NVFP4 Layout Utilities for Decode Grouped MoE
//
// Decode Gate+Up interleaved Tile-4x256 (576 B/tile, 0% padding):
//   Each tile covers 2 intermediate outputs (r0, r1) x 256 K-elements:
//     row 0 = gate[r0], row 1 = up[r0], row 2 = gate[r1], row 3 = up[r1]
//   Allows a single warp to compute (gate0, up0, gate1, up1) and fuse SiLU(gate)*up
//   directly in registers in one pass over x[K].
//
// Decode Down Tile-4x256 (576 B/tile, 0% padding):
//   Identical to Lesson 1.6 Nvfp4Tile4x256: 4 output rows x 256 K-elements.
// =============================================================================
std::size_t moe_nvfp4_gate_up_repacked_bytes(int intermediate_size, int hidden_size);
std::size_t moe_nvfp4_down_repacked_bytes(int hidden_size, int intermediate_size);

void repack_nvfp4_gate_up_host(
    const std::uint8_t* W_gate_fp4,
    const std::uint8_t* S_gate,
    const std::uint8_t* W_up_fp4,
    const std::uint8_t* S_up,
    std::uint8_t* repacked_gate_up_out,
    int intermediate_size,
    int hidden_size);

void repack_nvfp4_down_host(
    const std::uint8_t* W_down_fp4,
    const std::uint8_t* S_down,
    std::uint8_t* repacked_down_out,
    int hidden_size,
    int intermediate_size);

// =============================================================================
// Decode (M = 1) 8-Routed + 1-Shared NVFP4 MoE
//   Zero dynamic allocation during inference: caller pre-allocates `workspace`
//   with moe_decode_workspace_bytes(hidden_size, intermediate_size) bytes and
//   zero-initializes it ONCE at engine startup (CUDA Graph replay safe!).
// =============================================================================
struct MoeDecodeNvfp4Weights {
    // Routed experts bank (contiguous E experts)
    const std::uint8_t* routed_gate_up_repacked = nullptr;  // [E, gate_up_repacked_bytes]
    const std::uint8_t* routed_down_repacked = nullptr;     // [E, down_repacked_bytes]
    // Separate repacked gate & up pointers (used ONLY by serial baseline comparison)
    const std::uint8_t* routed_gate_repacked = nullptr;     // [E, down_repacked_bytes(I, H)]
    const std::uint8_t* routed_up_repacked = nullptr;       // [E, down_repacked_bytes(I, H)]
    const float* routed_gate_up_scale = nullptr;            // [E] FP32 tensor scale (gate & up)
    const float* routed_down_scale = nullptr;               // [E] FP32 tensor scale (down)

    // Shared expert
    const std::uint8_t* shared_gate_up_repacked = nullptr;
    const std::uint8_t* shared_down_repacked = nullptr;
    const std::uint8_t* shared_gate_repacked = nullptr;     // serial baseline only
    const std::uint8_t* shared_up_repacked = nullptr;       // serial baseline only
    float shared_gate_up_scale = 1.0f;
    float shared_down_scale = 1.0f;

    std::size_t routed_gate_up_stride_bytes = 0;
    std::size_t routed_down_stride_bytes = 0;
    std::size_t routed_single_gu_stride_bytes = 0;
};

std::size_t moe_decode_workspace_bytes(int hidden_size, int intermediate_size);

// Serial baseline: launches separate single-expert NVFP4 GEMV kernels per expert
// (9x Gate + 9x Up + 9x SwiGLU + 9x Down + 1x Weighted Unpermute = 37 launches).
void moe_decode_nvfp4_serial(
    const __nv_bfloat16* x,                  // [H]
    const int* expert_ids,                   // [8] device pointer
    const float* expert_weights,             // [8] device pointer
    const float* shared_weight,              // [1] device pointer
    const MoeDecodeNvfp4Weights& weights,
    const __nv_bfloat16* residual,           // [H] optional (may be nullptr)
    __nv_bfloat16* y_out,                    // [H]
    void* workspace,
    int hidden_size,
    int intermediate_size,
    cudaStream_t stream = 0);

// Single-Launch Fused 8+1 Expert NVFP4 Grouped MoE:
//   - 1 single persistent kernel launch (288 CTAs = 8 CTAs/SM = 9 paths x 32 CTAs/path on 5060 Ti)
//   - Fuses Gate + Up + SwiGLU + Down + Deterministic Weighted Unpermute + Optional Residual
//   - Lock-free 64-bit monotonic GPU grid barrier (0 cudaMemset, 100% CUDA Graph safe)
//   - Zero SMEM/register spills, zero global dynamic allocations
void moe_decode_nvfp4_grouped_fused(
    const __nv_bfloat16* x,                  // [H]
    const int* expert_ids,                   // [8] device pointer
    const float* expert_weights,             // [8] device pointer
    const float* shared_weight,              // [1] device pointer
    const MoeDecodeNvfp4Weights& weights,
    const __nv_bfloat16* residual,           // [H] optional (may be nullptr)
    __nv_bfloat16* y_out,                    // [H]
    void* workspace,
    int hidden_size,
    int intermediate_size,
    cudaStream_t stream = 0);

// =============================================================================
// Batch / Prefill NVFP4 W4A4 Tensor Core Grouped MoE
//   Uses Blackwell sm_120a native:
//     mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
// =============================================================================
struct MoeTileDesc {
    int expert_id;
    int row_start;   // starting row index in permuted activation tensor
    int row_count;   // valid rows in this M-tile (1..128)
};

constexpr int kGroupedGemmBM = 128;
constexpr int kGroupedGemmBN = 64;
constexpr int kGroupedGemmBK = 128;

// Build a uniform tile table for `num_groups` groups each having `m_per_group` rows
// (e.g., CUTLASS 79d benchmark shape: 8 x 512 x 512 x 2048).
void moe_build_uniform_tile_table(
    MoeTileDesc* tile_table_out,             // [num_groups * div_up(m_per_group, 128)]
    int* num_tiles_out,                      // [1]
    int num_groups,
    int m_per_group,
    cudaStream_t stream = 0);

// Native sm_120a NVFP4 W4A4 Grouped GEMM:
//   For each tile (expert e, rows [row_start .. row_start+row_count)):
//     Y[row, n] = alpha_e * (dequant(A_fp4[row, :], A_scales) . dequant(W_fp4[e, n, :], W_scales[e]))
//   - A_fp4:    [total_rows, K/2] packed E2M1 (low nibble = even k)
//   - A_scales: [total_rows, K/16] UE4M3
//   - W_fp4:    [num_experts, N, K/2] packed E2M1
//   - W_scales: [num_experts, N, K/16] UE4M3
//   - w_tensor_scales: [num_experts] FP32
//   - x_tensor_scale:  FP32 scalar
//   - Y_out:    [total_rows, N] BF16
//   Requires K % 128 == 0 and N % 64 == 0.
void moe_grouped_gemm_nvfp4_w4a4(
    const std::uint8_t* A_fp4,
    const std::uint8_t* A_scales,
    const std::uint8_t* W_fp4,
    const std::uint8_t* W_scales,
    const float* w_tensor_scales,
    float x_tensor_scale,
    __nv_bfloat16* Y_out,
    const MoeTileDesc* tile_table,
    const int* d_num_m_tiles,
    int max_m_tiles,
    int N,
    int K,
    cudaStream_t stream = 0);

// Token Permute + Routing Dispatch + Online NVFP4 Activation Quantization:
//   Given X[T, K] BF16 and topk_ids[T, top_k]:
//   - Counts tokens per expert (0..E-1), computes exclusive offsets, builds MoeTileDesc[]
//   - Permutes X into per-expert contiguous rows and quantizes per-16 to NVFP4 E2M1 + UE4M3
//   - Records perm_src_slot[perm_row] = token * top_k + k_idx for Unpermute!
struct MoePrefillWorkspace {
    int* expert_counts = nullptr;            // [E]
    int* expert_offsets = nullptr;           // [E + 1]
    int* expert_cursors = nullptr;           // [E]
    MoeTileDesc* tile_table = nullptr;       // [max_m_tiles]
    int* num_m_tiles = nullptr;              // [1]
    int* perm_src_slot = nullptr;            // [T * top_k] -> original (token * top_k + rank)
    int* slot_to_perm_row = nullptr;         // [T * top_k] -> permuted row index
    std::uint8_t* x_perm_fp4 = nullptr;      // [T * top_k, H / 2]
    std::uint8_t* x_perm_scales = nullptr;   // [T * top_k, H / 16]
    __nv_bfloat16* gate_up_buf = nullptr;    // [T * top_k, 2 * I]
    std::uint8_t* act_perm_fp4 = nullptr;    // [T * top_k, I / 2]
    std::uint8_t* act_perm_scales = nullptr; // [T * top_k, I / 16]
    __nv_bfloat16* down_perm_buf = nullptr;  // [T * top_k, H]
    // Shared expert scratch (1 group of T rows)
    MoeTileDesc* shared_tile_table = nullptr;  // [div_up(T, 128)]
    int* shared_num_m_tiles = nullptr;         // [1]
    std::uint8_t* x_shared_fp4 = nullptr;      // [T, H / 2]
    std::uint8_t* x_shared_scales = nullptr;   // [T, H / 16]
    __nv_bfloat16* shared_gu_buf = nullptr;    // [T, 2 * I]
    std::uint8_t* shared_act_fp4 = nullptr;    // [T, I / 2]
    std::uint8_t* shared_act_scales = nullptr; // [T, I / 16]
    __nv_bfloat16* shared_down_buf = nullptr;  // [T, H]
};

std::size_t moe_prefill_workspace_bytes(
    int max_tokens,
    int num_experts,
    int top_k,
    int hidden_size,
    int intermediate_size);

MoePrefillWorkspace moe_prefill_bind_workspace(
    void* base_ptr,
    int max_tokens,
    int num_experts,
    int top_k,
    int hidden_size,
    int intermediate_size);

void moe_dispatch_permute_quantize_nvfp4(
    const __nv_bfloat16* X,                  // [T, K]
    const int* topk_ids,                     // [T, top_k]
    MoePrefillWorkspace& ws,
    float x_tensor_scale,
    int num_tokens,
    int num_experts,
    int top_k,
    int K,
    cudaStream_t stream = 0);

// Fused SwiGLU + Online NVFP4 Quantization:
//   gate_up[row, 0..I-1] = gate, gate_up[row, I..2I-1] = up
//   act[row, i] = silu(gate) * up -> quantized to NVFP4 (act_fp4, act_scales)
void moe_swiglu_quantize_nvfp4(
    const __nv_bfloat16* gate_up,            // [num_rows, 2 * I]
    std::uint8_t* act_fp4,                   // [num_rows, I / 2]
    std::uint8_t* act_scales,                // [num_rows, I / 16]
    float act_tensor_scale,
    int num_rows,
    int intermediate_size,
    cudaStream_t stream = 0);

// Quantize contiguous BF16 matrix X[num_rows, K] to NVFP4 (used for shared expert / direct bench)
void moe_quantize_bf16_to_nvfp4(
    const __nv_bfloat16* X,                  // [num_rows, K]
    std::uint8_t* X_fp4,                     // [num_rows, K / 2]
    std::uint8_t* X_scales,                  // [num_rows, K / 16]
    float x_tensor_scale,
    int num_rows,
    int K,
    cudaStream_t stream = 0);

// Weighted Unpermute + Optional Shared Expert + Optional Residual -> Y_out[T, H]
void moe_unpermute_weighted_add(
    const __nv_bfloat16* down_perm,          // [T * top_k, H]
    const int* slot_to_perm_row,             // [T * top_k]
    const float* topk_weights,               // [T, top_k]
    const __nv_bfloat16* shared_down,        // [T, H] optional
    const float* shared_weights,             // [T] optional (or nullptr => 1.0f if shared_down != nullptr)
    const __nv_bfloat16* residual,           // [T, H] optional
    __nv_bfloat16* Y_out,                    // [T, H]
    int num_tokens,
    int top_k,
    int hidden_size,
    cudaStream_t stream = 0);

// Full End-to-End Qwen4 Prefill NVFP4 W4A4 Grouped MoE Layer (8 routed + 1 shared)
struct MoePrefillNvfp4Weights {
    const std::uint8_t* routed_gate_up_fp4 = nullptr;     // [E, 2*I, H/2]
    const std::uint8_t* routed_gate_up_scales = nullptr;  // [E, 2*I, H/16]
    const float* routed_gate_up_tensor_scales = nullptr;  // [E]
    const std::uint8_t* routed_down_fp4 = nullptr;        // [E, H, I/2]
    const std::uint8_t* routed_down_scales = nullptr;     // [E, H, I/16]
    const float* routed_down_tensor_scales = nullptr;     // [E]

    const std::uint8_t* shared_gate_up_fp4 = nullptr;     // [1, 2*I, H/2]
    const std::uint8_t* shared_gate_up_scales = nullptr;  // [1, 2*I, H/16]
    const float* shared_gate_up_tensor_scale = nullptr;   // [1] device ptr
    const std::uint8_t* shared_down_fp4 = nullptr;        // [1, H, I/2]
    const std::uint8_t* shared_down_scales = nullptr;     // [1, H, I/16]
    const float* shared_down_tensor_scale = nullptr;      // [1] device ptr
};

void moe_prefill_nvfp4_grouped(
    const __nv_bfloat16* X,                  // [T, H]
    const int* topk_ids,                     // [T, top_k]
    const float* topk_weights,               // [T, top_k]
    const float* shared_weights,             // [T] (optional, nullptr => 1.0)
    const MoePrefillNvfp4Weights& weights,
    const __nv_bfloat16* residual,           // [T, H] (optional)
    __nv_bfloat16* Y_out,                    // [T, H]
    MoePrefillWorkspace& ws,
    float x_tensor_scale,
    float act_tensor_scale,
    int num_tokens,
    int num_experts,
    int top_k,
    int hidden_size,
    int intermediate_size,
    cudaStream_t stream = 0);

// =============================================================================
// Milestone 5.2 ~ 5.5 — Full Qwen4-35B-A3B 4L/40L Engine, Q2_G32 16 GB Fit,
//                       Real O_DIRECT Engram N-gram Streamer & MTP State Rewind
// =============================================================================

// -----------------------------------------------------------------------------
// Compact 2.25 bpw Q2_G32 Format (2-bit symmetric {-3,-1,+1,+3} + per-32 UE4M3)
// Exact 0-error subset of NVFP4 E2M1 ({0xD, 0xA, 0x2, 0x5}), enabling:
//   - 40 layers x 256 UNIQUE routed experts = 8.44 GiB VRAM (fits 16 GB RTX 5060 Ti!)
//   - Decode: 288 B Tile-4x256 fused 8+1 persistent kernel (~2x less DRAM than 4.5 bpw)
//   - Prefill: zero-copy on-the-fly E2M1 unpack into sm_120a mxf4nvf4 Tensor Cores!
// -----------------------------------------------------------------------------
std::size_t moe_q2g32_gate_up_repacked_bytes(int intermediate_size, int hidden_size);
std::size_t moe_q2g32_down_repacked_bytes(int hidden_size, int intermediate_size);

struct MoeDecodeQ2G32Weights {
    const std::uint8_t* routed_gate_up_q2 = nullptr;       // [E, q2_gu_bytes]
    const std::uint8_t* routed_down_q2 = nullptr;          // [E, q2_down_bytes]
    const float* routed_gate_up_scale = nullptr;           // [E]
    const float* routed_down_scale = nullptr;              // [E]
    const std::uint8_t* shared_gate_up_nvfp4 = nullptr;    // NVFP4 Tile-4x256
    const std::uint8_t* shared_down_nvfp4 = nullptr;       // NVFP4 Tile-4x256
    float shared_gate_up_scale = 1.0f;
    float shared_down_scale = 1.0f;
    std::size_t routed_gate_up_stride_bytes = 0;
    std::size_t routed_down_stride_bytes = 0;
};

void moe_decode_q2g32_grouped_fused(
    const __nv_bfloat16* x,
    const int* expert_ids,
    const float* expert_weights,
    const float* shared_weight,
    const MoeDecodeQ2G32Weights& weights,
    const __nv_bfloat16* residual,
    __nv_bfloat16* y_out,
    void* workspace,
    int hidden_size,
    int intermediate_size,
    cudaStream_t stream = 0);

// Native sm_120a mxf4nvf4 Tensor Core Grouped GEMM reading Q2G32Tile4x256 directly!
void moe_grouped_gemm_q2g32_w4a4(
    const std::uint8_t* A_fp4,
    const std::uint8_t* A_scales,
    const std::uint8_t* W_q2_bank,           // [E, num_rg * num_kt * 288]
    const float* w_tensor_scales,            // [E]
    std::size_t expert_tile_stride_bytes,
    float x_tensor_scale,
    __nv_bfloat16* Y_out,
    const MoeTileDesc* tile_table,
    const int* d_num_m_tiles,
    int max_m_tiles,
    int N,
    int K,
    cudaStream_t stream = 0);

// Interleaved (gate[i], up[i]) SwiGLU + Online NVFP4 Quantization (matches Q2G32 Gate+Up layout)
void moe_swiglu_quantize_nvfp4_interleaved(
    const __nv_bfloat16* gate_up_interleaved, // [num_rows, 2 * I] where [2i]=gate, [2i+1]=up
    std::uint8_t* act_fp4,
    std::uint8_t* act_scales,
    float act_tensor_scale,
    int num_rows,
    int intermediate_size,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// Engine Glue & GPU-Direct PRNG Weight Synthesizers (0 MiB Host RAM!)
// -----------------------------------------------------------------------------
void engine_sigmoid_gate_bf16(
    const __nv_bfloat16* o,
    const __nv_bfloat16* z,
    __nv_bfloat16* out,
    int count,
    cudaStream_t stream = 0);

void engine_qsa_kv_append(
    const __nv_bfloat16* k_new,              // [H_kv, D]
    const __nv_bfloat16* v_new,              // [H_kv, D]
    __nv_bfloat16* k_cache,                  // [max_seq, H_kv, D]
    __nv_bfloat16* v_cache,                  // [max_seq, H_kv, D]
    int pos,
    int H_kv,
    int D,
    cudaStream_t stream = 0);

void engine_init_nvfp4_tiles_gpu(
    std::uint8_t* d_tiles,
    std::size_t num_tiles,
    std::uint64_t seed,
    cudaStream_t stream = 0);

void engine_init_nvfp4_raw_gpu(
    std::uint8_t* d_fp4,
    std::uint8_t* d_scales,
    int N,
    int K,
    std::uint64_t seed,
    cudaStream_t stream = 0);

void engine_init_q2g32_tiles_gpu(
    std::uint8_t* d_tiles,
    std::size_t num_tiles,
    std::uint64_t seed,
    cudaStream_t stream = 0);

void engine_init_bf16_gpu(
    __nv_bfloat16* d_buf,
    std::size_t count,
    float scale,
    std::uint64_t seed,
    cudaStream_t stream = 0);

void engine_init_f32_fill_gpu(
    float* d_buf,
    std::size_t count,
    float value,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// Milestone 5.2 — Qwen4 Layer Weights & Decode Closure (Zero cuBLAS, CUDA Graph)
// -----------------------------------------------------------------------------
struct Qwen4LayerWeights {
    bool is_qsa = false;
    bool use_q2g32_routed = false;           // false = pure NVFP4 (5.2), true = Q2_G32 (5.3/5.5 40L)

    // 4-Stream Hyper-Connections + RMSNorm (Attn & MoE)
    const __nv_bfloat16* gamma_attn = nullptr;  // [4, H]
    const float* H_res_attn = nullptr;          // [4, 4]
    const float* H_pre_attn = nullptr;          // [4]
    const float* H_post_attn = nullptr;         // [4]
    const __nv_bfloat16* gamma_moe = nullptr;   // [4, H]
    const float* H_res_moe = nullptr;           // [4, 4]
    const float* H_pre_moe = nullptr;           // [4]
    const float* H_post_moe = nullptr;          // [4]

    // GDN weights (valid when !is_qsa)
    const std::uint8_t* gdn_W_qkv_repacked = nullptr;  // [8192, 2048] NVFP4 repacked
    const std::uint8_t* gdn_W_z_repacked = nullptr;    // [4096, 2048] NVFP4 repacked
    const std::uint8_t* gdn_W_o_repacked = nullptr;    // [2048, 4096] NVFP4 repacked
    const std::uint8_t* gdn_W_qkv_fp4 = nullptr;       // optional canonical raw for Prefill
    const std::uint8_t* gdn_W_qkv_sc = nullptr;
    const std::uint8_t* gdn_W_z_fp4 = nullptr;
    const std::uint8_t* gdn_W_z_sc = nullptr;
    const std::uint8_t* gdn_W_o_fp4 = nullptr;
    const std::uint8_t* gdn_W_o_sc = nullptr;
    float gdn_W_qkv_ts = 1.0f;
    float gdn_W_z_ts = 1.0f;
    float gdn_W_o_ts = 1.0f;
    const __nv_bfloat16* gdn_W_a = nullptr;            // [32, 2048] BF16
    const __nv_bfloat16* gdn_W_b = nullptr;            // [32, 2048] BF16
    const float* gdn_A_log = nullptr;                  // [32] FP32
    const float* gdn_dt_bias = nullptr;                // [32] FP32
    const __nv_bfloat16* gdn_conv_w = nullptr;         // [4, 8192] BF16
    const __nv_bfloat16* gdn_conv_b = nullptr;         // [8192] BF16

    // QSA weights (valid when is_qsa)
    const std::uint8_t* qsa_W_q_repacked = nullptr;    // [4096, 2048] NVFP4 repacked
    const std::uint8_t* qsa_W_k_repacked = nullptr;    // [512, 2048] NVFP4 repacked
    const std::uint8_t* qsa_W_v_repacked = nullptr;    // [512, 2048] NVFP4 repacked
    const std::uint8_t* qsa_W_o_repacked = nullptr;    // [2048, 4096] NVFP4 repacked
    const std::uint8_t* qsa_W_q_fp4 = nullptr;         // optional canonical raw for Prefill
    const std::uint8_t* qsa_W_q_sc = nullptr;
    const std::uint8_t* qsa_W_k_fp4 = nullptr;
    const std::uint8_t* qsa_W_k_sc = nullptr;
    const std::uint8_t* qsa_W_v_fp4 = nullptr;
    const std::uint8_t* qsa_W_v_sc = nullptr;
    const std::uint8_t* qsa_W_o_fp4 = nullptr;
    const std::uint8_t* qsa_W_o_sc = nullptr;
    float qsa_W_q_ts = 1.0f;
    float qsa_W_k_ts = 1.0f;
    float qsa_W_v_ts = 1.0f;
    float qsa_W_o_ts = 1.0f;

    // MoE Router + Experts
    const __nv_bfloat16* W_router = nullptr;           // [256, 2048] BF16
    const float* d_shared_weight = nullptr;            // [1] FP32 device scalar
    MoeDecodeNvfp4Weights moe_nvfp4{};                 // used when !use_q2g32_routed
    MoeDecodeQ2G32Weights moe_q2g32{};                 // used when use_q2g32_routed
    // Shared expert canonical raw NVFP4 for Prefill (optional)
    const std::uint8_t* shared_gu_fp4 = nullptr;
    const std::uint8_t* shared_gu_sc = nullptr;
    const std::uint8_t* shared_d_fp4 = nullptr;
    const std::uint8_t* shared_d_sc = nullptr;
};

struct Qwen4DecodeScratch {
    __nv_bfloat16* R_mid = nullptr;          // [4, 2048]
    __nv_bfloat16* x_branch = nullptr;       // [2048]
    __nv_bfloat16* y_branch = nullptr;       // [2048]
    __nv_bfloat16* gdn_qkv_raw = nullptr;    // [8192]
    __nv_bfloat16* gdn_qkv_conv = nullptr;   // [8192]
    __nv_bfloat16* gdn_z = nullptr;          // [4096]
    __nv_bfloat16* gdn_a = nullptr;          // [32]
    __nv_bfloat16* gdn_b = nullptr;          // [32]
    __nv_bfloat16* gdn_o = nullptr;          // [4096]
    __nv_bfloat16* qsa_q = nullptr;          // [4096]
    __nv_bfloat16* qsa_k = nullptr;          // [512]
    __nv_bfloat16* qsa_v = nullptr;          // [512]
    __nv_bfloat16* qsa_o = nullptr;          // [4096]
    void* qsa_splitk_ws = nullptr;           // qsa_sparse_decode_workspace_bytes(16, 256, 18)
    float* router_logits = nullptr;          // [256]
    int* router_counter = nullptr;           // [1] (init 0 once; auto-reset)
    int* topk_ids = nullptr;                 // [8]
    float* topk_weights = nullptr;           // [8]
    void* moe_decode_ws = nullptr;           // moe_decode_workspace_bytes(2048, 512)
};

std::size_t qwen4_decode_scratch_bytes();
Qwen4DecodeScratch qwen4_bind_decode_scratch(void* base_ptr);

struct Qwen4LayerDebugTaps {
    __nv_bfloat16* attn_out = nullptr;       // [2048] optional
    __nv_bfloat16* moe_out = nullptr;        // [2048] optional
    int* topk_ids_out = nullptr;             // [8] optional
    float* router_logits_out = nullptr;      // [256] optional (allows dumping Top-12 safety margin)
};

// Execute 1 complete Qwen4 layer (GDN or QSA + MoE + HC + RMSNorm) in Decode mode (T=1).
// Strictly zero dynamic alloc; 100% CUDA Graph capturable!
void qwen4_layer_decode_step(
    const __nv_bfloat16* R_in,               // [4, 2048]
    __nv_bfloat16* R_out,                    // [4, 2048] (may alias R_in)
    const Qwen4LayerWeights& w,
    float* gdn_state,                        // [32, 128, 128] FP32 (ignored if QSA)
    __nv_bfloat16* gdn_conv_state,           // [4, 8192] BF16 (ignored if QSA)
    __nv_bfloat16* qsa_k_cache,              // [max_seq, 2, 256] BF16 (ignored if GDN)
    __nv_bfloat16* qsa_v_cache,              // [max_seq, 2, 256] BF16 (ignored if GDN)
    const int32_t* qsa_top_groups,           // optional [num_groups] (nullptr => dense up to kv_len)
    int ring_pos,
    int seq_pos,                             // position of current token (0-based; kv_valid_len = seq_pos + 1)
    int qsa_num_selected_groups,             // e.g., min(div_up(seq_pos + 1, 4), 512)
    Qwen4DecodeScratch& sc,
    const Qwen4LayerDebugTaps* taps = nullptr,
    cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// Milestone 5.3 — Real Linux O_DIRECT Async Engram (N-gram) Streamer + VRAM L1
// -----------------------------------------------------------------------------
struct EngramStats {
    bool o_direct_active = false;
    std::uint64_t file_size_bytes = 0;
    std::uint64_t table_rows = 0;
    std::uint64_t total_head_lookups = 0;
    std::uint64_t vram_l1_hits = 0;
    std::uint64_t vram_l1_misses = 0;
    std::uint64_t ssd_bytes_read = 0;
    double ssd_pread_us_total = 0.0;
    double critical_wait_us_total = 0.0;
    std::size_t vram_pool_bytes = 0;
};

class EngramDirectIoPool {
public:
    EngramDirectIoPool();
    ~EngramDirectIoPool();
    EngramDirectIoPool(const EngramDirectIoPool&) = delete;
    EngramDirectIoPool& operator=(const EngramDirectIoPool&) = delete;

    // Open real EXL3-v2 ngram_embedding.safetensors (read-only!) with O_DIRECT
    // and allocate VRAM L1 cache pool (default 262,144 slots x 256 B = 64 MiB VRAM).
    bool open(const char* safetensors_path, std::size_t l1_slots = 262144);
    void close_pool();

    // Compute exact Qwen4 16-head N-gram row IDs from 3-token context (tok_m2, tok_m1, tok_0).
    void compute_row_ids(int tok_m2, int tok_m1, int tok_0, std::uint32_t out_row_ids[16]) const;

    // Synchronous single-token lookup (for isolated SSD cold/warm latency benchmark).
    void lookup_sync(int tok_m2, int tok_m1, int tok_0, __nv_bfloat16* d_out_2048, cudaStream_t stream);

    // Asynchronous background O_DIRECT prefetch overlapped with Layer 0 & Layer 1 GPU compute.
    void prefetch_async(int tok_m2, int tok_m1, int tok_0);

    // Join async prefetch, upload misses via io_stream, and inject into Layer 2 R[4, 2048].
    void wait_and_inject_layer2(__nv_bfloat16* d_R_4xH, float scale, cudaStream_t compute_stream);

    void reset_stats();
    EngramStats stats() const;
    bool is_open() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// -----------------------------------------------------------------------------
// Milestone 5.4 — 30-Layer GDN State Snapshot & Rewind (Bit-Exact MTP Recovery)
// -----------------------------------------------------------------------------
constexpr int kQwen4GdnLayers = 30;
constexpr int kQwen4QsaLayers = 10;
constexpr int kQwen4TotalLayers = 40;

struct GdnStateBank30 {
    float* gdn_states = nullptr;             // [30, 32, 128, 128] FP32 = 60.0 MiB
    __nv_bfloat16* conv_states = nullptr;    // [30, 4, 8192] BF16      = 1.875 MiB
    float* snap_gdn_states = nullptr;        // [30, 32, 128, 128] FP32 = 60.0 MiB
    __nv_bfloat16* snap_conv_states = nullptr; // [30, 4, 8192] BF16    = 1.875 MiB
    int ring_pos = 0;
    int snap_ring_pos = 0;
};

std::size_t gdn_bank30_single_bytes();       // 61.875 MiB (live state size)
std::size_t gdn_bank30_total_bytes();        // 123.75 MiB (live + snapshot)
GdnStateBank30 gdn_bank30_bind(void* base_ptr);

void gdn_bank30_snapshot(GdnStateBank30& bank, cudaStream_t stream = 0);
void gdn_bank30_rewind(GdnStateBank30& bank, cudaStream_t stream = 0);

// -----------------------------------------------------------------------------
// Milestone 5.5 — Full 40-Layer Prefill Layer Step (100% Tensor Core Path)
// -----------------------------------------------------------------------------
struct Qwen4PrefillScratch {
    __nv_bfloat16* R_mid = nullptr;          // [T, 4, 2048]
    __nv_bfloat16* x_branch = nullptr;       // [T, 2048]
    __nv_bfloat16* y_branch = nullptr;       // [T, 2048]
    std::uint8_t* x_fp4 = nullptr;           // [T, 2048/2]
    std::uint8_t* x_sc = nullptr;            // [T, 2048/16]
    std::uint8_t* o_fp4 = nullptr;           // [T, 4096/2]
    std::uint8_t* o_sc = nullptr;            // [T, 4096/16]
    __nv_bfloat16* gdn_qkv_raw = nullptr;    // [T, 8192]
    __nv_bfloat16* gdn_qkv_conv = nullptr;   // [T, 8192]
    __nv_bfloat16* gdn_z = nullptr;          // [T, 4096]
    __nv_bfloat16* gdn_o = nullptr;          // [T, 4096]
    float* gdn_g = nullptr;                  // [T, 32]
    float* gdn_beta = nullptr;               // [T, 32]
    void* gdn_chunk_ws = nullptr;            // gdn_prefill_chunkwise_workspace_bytes(T, 16, 32)
    __nv_bfloat16* qsa_q = nullptr;          // [T, 4096]
    __nv_bfloat16* qsa_k = nullptr;          // [T, 512]
    __nv_bfloat16* qsa_v = nullptr;          // [T, 512]
    __nv_bfloat16* qsa_o = nullptr;          // [T, 4096]
    __nv_bfloat16* router_logits_bf16 = nullptr; // [T, 256]
    float* router_logits_f32 = nullptr;      // [T, 256]
    int* topk_ids = nullptr;                 // [T, 8]
    float* topk_weights = nullptr;           // [T, 8]
    float* H_res_bcast = nullptr;            // [T, 16]
    float* H_pre_bcast = nullptr;            // [T, 4]
    float* H_post_bcast = nullptr;           // [T, 4]
    float* shared_w_bcast = nullptr;         // [T]
    __nv_bfloat16* gdn_ab_buf = nullptr;     // [2 * T, 32]
    MoePrefillWorkspace moe_ws{};
};

std::size_t qwen4_prefill_scratch_bytes(int max_tokens);
Qwen4PrefillScratch qwen4_bind_prefill_scratch(void* base_ptr, int max_tokens);

void qwen4_layer_prefill_step(
    const __nv_bfloat16* R_in,               // [T, 4, 2048]
    __nv_bfloat16* R_out,                    // [T, 4, 2048] (may alias R_in)
    const Qwen4LayerWeights& w,
    float* gdn_state,                        // [32, 128, 128] FP32
    __nv_bfloat16* gdn_conv_state,           // [4, 8192] BF16
    int num_tokens,
    int pos_offset,
    Qwen4PrefillScratch& sc,
    cudaStream_t stream = 0);

}  // namespace qwen4::moe
