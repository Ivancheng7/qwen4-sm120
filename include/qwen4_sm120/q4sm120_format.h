#pragma once

// =============================================================================
// .q4sm120 v1 — Blackwell sm_120a Hardware-Native Binary Weight Format Contract
//
// Designed for 100% zero-cuBLAS, LUT-free, 128-bit coalesced execution on
// RTX 5060 Ti (sm_120a, 16 GB VRAM) and other Blackwell GPUs:
//   - Dense / Shared / LM-Head: NVFP4 (E2M1 + per-16 UE4M3, raw row-major
//     100% zero-copy compatible with `gemm_nvfp4_wb` 332 TF & v5 Decode).
//   - 256 MoE Routed Experts:   Hadamard-rotated LUT-free HQ2_G32 (2.50 bpw)
//     & HQ3_G32 (3.50 bpw, 2+1 coalesced bitplanes), pre-rotated along K by
//     orthonormal Walsh-Hadamard H_B (B = 32 or 64).
//   - Norms / Routers / Small:  BF16 / F32.
//   - Engram / PLE Sidecar:     4 KiB-aligned `.engram4k` for zero-copy
//     io_uring O_DIRECT reads.
//
// Every tensor payload section (data, aux/q_hi, scales) is aligned to
// Q4SM120_ALIGNMENT (4096 bytes) for direct mmap / O_DIRECT / DMA streaming.
// =============================================================================

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
namespace qwen4::fmt {
#endif

static constexpr char     Q4SM120_MAGIC[8]         = {'Q', '4', 'S', 'M', '1', '2', '0', '\0'};
static constexpr char     Q4SM120_ENGRAM_MAGIC[8]  = {'Q', '4', 'E', 'N', 'G', '4', 'K', '\0'};
static constexpr uint32_t Q4SM120_VERSION          = 1u;
static constexpr uint64_t Q4SM120_ALIGNMENT        = 4096ULL;
static constexpr uint32_t Q4SM120_NAME_MAX         = 128u;

// -----------------------------------------------------------------------------
// Quantization Dtypes (Hardware-Native sm_120a, Zero Legacy GGUF LUTs)
// -----------------------------------------------------------------------------
enum Q4sm120Dtype : uint32_t {
    Q4SM120_DTYPE_F32     = 0u,  // Raw row-major FP32 [rows, cols] (4 B/elem)
    Q4SM120_DTYPE_BF16    = 1u,  // Raw row-major BF16 [rows, cols] (2 B/elem)
    Q4SM120_DTYPE_F16     = 2u,  // Raw row-major FP16 [rows, cols] (2 B/elem)

    // NVFP4 (4.50 bpw) — 100% zero-copy compatible with `gemm_nvfp4_wb`:
    //   data   : [N, K/2]  uint8 packed E2M1 (low nibble = even k, high nibble = odd k)
    //   scales : [N, K/16] uint8 UE4M3 (positive E4M3FN byte per 16 K elements)
    //   tensor_scale: global FP32 multiplier stored in Q4sm120TensorEntry.tensor_scale
    //   dequant(w) = e2m1(nibble) * e4m3(scale) * tensor_scale
    Q4SM120_DTYPE_NVFP4   = 3u,

    // HQ2_G32 (2.50 bpw) — LUT-free Hadamard-rotated 2-bit symmetric per-32 group:
    //   data   : [N, K/4]  uint8 (4 x 2-bit codes q in {0,1,2,3}: bits [1:0]=k0 .. [7:6]=k3)
    //   scales : [N, K/32] uint16 (__half) per-32 scale s
    //   dequant(w) = (float(q) - 1.5f) * __half2float(s) * tensor_scale
    //   (Symmetric levels {-1.5, -0.5, +0.5, +1.5} * s; 1 FMA, 100% 128-bit coalesced!)
    Q4SM120_DTYPE_HQ2_G32 = 4u,

    // HQ3_G32 (3.50 bpw) — LUT-free Hadamard-rotated 3-bit symmetric per-32 group (2+1 bitplanes):
    //   data   : [N, K/4]  uint8 low 2 bits q_lo (bits [1:0]=k0 .. [7:6]=k3)
    //   aux    : [N, K/8]  uint8 high 1 bit q_hi (bit i = high bit of k_i, 8 weights/byte)
    //   scales : [N, K/32] uint16 (__half) per-32 scale s
    //   q      = ((q_lo >> (2*(k&3))) & 3) | (((q_hi >> (k&7)) & 1) << 2)   in {0..7}
    //   dequant(w) = (float(q) - 3.5f) * __half2float(s) * tensor_scale
    //   (Zero bit-straddling across 32-bit words; 100% 128-bit coalesced LDG.E.128!)
    Q4SM120_DTYPE_HQ3_G32 = 5u,

    // FP8_E4M3 (8.00 bpw) — Optional row-major FP8 E4M3FN with per-row FP32 scale
    Q4SM120_DTYPE_FP8_E4M3 = 6u,

    // E8P_G64 (2.125 bpw, v2 extension) — 2 KB SMEM learned 8-D sign-symmetric VQ (QuIP#-inspired) + WHT-64:
    //   data   : [N, K/8]  uint16 (lo byte = codebook idx 0..255, hi byte = 8 sign bits)
    //   scales : [N, K/64] uint8  UE4M3 (positive E4M3FN per 64 K elements)
    //   dequant(w) = (signed_cb(idx, sign) / 127.0f) * e4m3(scale) * tensor_scale
    Q4SM120_DTYPE_E8P_G64  = 7u,

    // Sidecar-only passthrough for 4 KiB-aligned IQ4_NL Engram table if unquantized
    Q4SM120_DTYPE_IQ4_NL   = 100u,
};

enum Q4sm120SourceKind : uint32_t {
    Q4SM120_SOURCE_UNKNOWN       = 0u,
    Q4SM120_SOURCE_LOCAL_GGUF    = 1u,
    Q4SM120_SOURCE_LOCAL_EXL3    = 2u,
    Q4SM120_SOURCE_OFFICIAL_FP8  = 3u,
    Q4SM120_SOURCE_OFFICIAL_BF16 = 4u,
};

// Tensor semantic flags
enum Q4sm120TensorFlags : uint32_t {
    Q4SM120_TFLAG_NONE            = 0u,
    Q4SM120_TFLAG_HADAMARD_K      = 1u << 0,  // Rows pre-rotated along K by orthonormal H_{wht_block}
    Q4SM120_TFLAG_EXPERT_STACKED  = 1u << 1,  // 3D stacked experts [E, N, K] (stride = expert_stride_bytes)
    Q4SM120_TFLAG_HOST_ONLY       = 1u << 2,  // Keep on SSD/Host (e.g. token_embd / Engram)
    Q4SM120_TFLAG_GPU_RESIDENT    = 1u << 3,  // Stream directly into GPU StaticArena
};

// -----------------------------------------------------------------------------
// Fixed 4096-byte File Header (offset 0, little-endian)
// -----------------------------------------------------------------------------
struct alignas(64) Q4sm120FileHeader {
    char     magic[8];              // "Q4SM120\0"
    uint32_t version;               // Q4SM120_VERSION (1)
    uint32_t header_bytes;          // 4096
    uint32_t num_tensors;           // Number of Q4sm120TensorEntry records
    uint32_t tensor_entry_bytes;    // sizeof(Q4sm120TensorEntry) == 256
    uint64_t table_offset;          // Byte offset of tensor directory (4096)
    uint64_t data_offset;           // 4096-aligned start of tensor payload region
    uint64_t total_file_bytes;      // Total size of .q4sm120 file
    uint64_t gpu_arena_bytes;       // Sum of aligned GPU-resident tensor bytes

    // Qwen4-35B-A3B Architecture Hyperparameters
    uint32_t num_layers;            // 40 (or 4 for dev pack)
    uint32_t hidden_size;           // 2048
    uint32_t num_experts;           // 256
    uint32_t top_k;                 // 8
    uint32_t moe_intermediate;      // 512
    uint32_t shared_intermediate;   // 512
    uint32_t full_attn_interval;    // 4 (layers 3, 7, 11, ..., 39 are QSA; others GDN)
    uint32_t hc_count;              // 4
    uint32_t hc_lowrank;            // 256
    uint32_t qsa_hq;                // 16
    uint32_t qsa_hkv;               // 2
    uint32_t qsa_head_dim;          // 256
    uint32_t gdn_hk;                // 16
    uint32_t gdn_hv;                // 32
    uint32_t gdn_head_dim;          // 128
    uint32_t gdn_conv_k;            // 4
    uint32_t ple_layer_id;          // 1 (0-indexed layer where Engram/PLE injects; config ple_layer_ids=[2] 1-based / il=1)
    uint32_t ple_heads;             // 16
    uint32_t vocab_size;            // 248320
    uint32_t default_wht_block;     // 32 or 64 (0 if unrotated)
    float    rms_norm_eps;          // 1e-6f
    float    rope_theta;            // 1e7f
    float    partial_rotary_factor; // 0.25f
    uint32_t source_kind;           // 1=local_gguf, 2=local_exl3, 3=official_fp8, 4=official_bf16
    uint8_t  reserved[4096 - 160];  // Pad header to exact 4096 bytes
};
static_assert(sizeof(Q4sm120FileHeader) == 4096, "Q4sm120FileHeader must be 4096 bytes");

// -----------------------------------------------------------------------------
// Fixed 256-byte Tensor Directory Entry (immediately at offset 4096)
// -----------------------------------------------------------------------------
struct alignas(64) Q4sm120TensorEntry {
    char     name[Q4SM120_NAME_MAX]; // Canonical name, e.g.:
                                     //   "L00.gdn.in_proj_qkvz", "L00.moe.routed.gate",
                                     //   "L03.qsa.q_proj", "lm_head.weight", "embed_tokens.weight"
    uint32_t dtype;                  // Q4sm120Dtype
    uint32_t flags;                  // Q4sm120TensorFlags bitmask
    int32_t  layer_id;               // 0..39, or -1 for global tensors (embed/lm_head/output_hc)
    uint32_t wht_block;              // Walsh-Hadamard block size on K: 0 (none), 32, or 64
    uint32_t group_size;             // Quant group size on K: 0 (dense), 16 (NVFP4), 32 (HQ2/HQ3)
    uint32_t ndim;                   // 1, 2, or 3
    uint32_t shape[4];               // [E, N, K, 1] (3D expert) or [N, K, 1, 1] (2D) or [N, 1, 1, 1] (1D)
    float    tensor_scale;           // Global FP32 tensor scale (1.0f if absorbed into block scales)
    uint32_t reserved0;

    // 4096-byte aligned file offsets and exact byte lengths for up to 3 split planes:
    uint64_t data_offset;            // Primary payload (FP32/BF16/F16, NVFP4 E2M1, HQ2 q2, HQ3 q_lo)
    uint64_t data_bytes;
    uint64_t aux_offset;             // Secondary payload (HQ3 q_hi bitplane; 0 if unused)
    uint64_t aux_bytes;
    uint64_t scale_offset;           // Scale payload (NVFP4 UE4M3, HQ2/HQ3 fp16 scales, FP8 row scales; 0 if unused)
    uint64_t scale_bytes;
    uint8_t  reserved1[24];          // Pad entry to exact 256 bytes
};
static_assert(sizeof(Q4sm120TensorEntry) == 256, "Q4sm120TensorEntry must be 256 bytes");

// -----------------------------------------------------------------------------
// 4 KiB-Aligned `.engram4k` Sidecar Header (Zero-Copy io_uring O_DIRECT)
//   - Offset 0..4095: Q4sm120EngramHeader
//   - Offset 4096.. : Contiguous rows [num_rows, row_bytes] where rows start on
//                     an exact 4096-byte page boundary for O_DIRECT DMA reads.
// -----------------------------------------------------------------------------
struct alignas(64) Q4sm120EngramHeader {
    char     magic[8];        // "Q4ENG4K\0"
    uint32_t version;         // 1
    uint32_t header_bytes;    // 4096
    uint32_t num_heads;       // 16
    uint32_t head_dim;        // 128
    uint32_t dtype;           // Q4sm120Dtype (BF16 or NVFP4 or IQ4_NL=100)
    uint32_t row_bytes;       // Exact bytes per row (e.g. 256 B BF16, 72 B NVFP4/IQ4)
    uint64_t num_rows;        // Total rows across all 16 heads
    uint64_t rows_per_head;   // Rows per head bank
    uint64_t data_offset;     // 4096 (page-aligned start of table)
    uint64_t data_bytes;      // Total payload bytes (padded to 4096 B)
    uint8_t  reserved[4096 - 64];
};
static_assert(sizeof(Q4sm120EngramHeader) == 4096, "Q4sm120EngramHeader must be 4096 bytes");

// -----------------------------------------------------------------------------
// Canonical Tensor Names (Row-Major [N, K] or Stacked Experts [E, N, K])
// -----------------------------------------------------------------------------
// Globals (layer_id = -1):
//   "embed_tokens.weight"          [248320, 2048]  HOST_ONLY (NVFP4 or BF16)
//   "lm_head.weight"               [248320, 2048]  NVFP4  (GPU_RESIDENT)
//   "output_hc.norm"               [8192]          F32    (GPU_RESIDENT)
//   "output_hc.down"               [256, 8192]     NVFP4  (GPU_RESIDENT)
//   "output_hc.up"                 [8192, 256]     NVFP4  (GPU_RESIDENT)
//
// Per-Layer Hyper-Connections (il = 00..39):
//   "L{il:02d}.hc_attn.norm"        [8192]         F32
//   "L{il:02d}.hc_attn.down_inject" [260, 8192]    NVFP4  (rows 0..255=down, 256..259=inject)
//   "L{il:02d}.hc_attn.up"          [8192, 256]    NVFP4
//   "L{il:02d}.hc_ffn.norm"         [8192]         F32
//   "L{il:02d}.hc_ffn.down_inject"  [260, 8192]    NVFP4
//   "L{il:02d}.hc_ffn.up"           [8192, 256]    NVFP4
//
// GDN Layers (il % 4 != 3; 30 layers):
//   "L{il:02d}.gdn.in_proj_qkvz"    [12288, 2048]  NVFP4  (concat QKV[8192] + Z[4096])
//   "L{il:02d}.gdn.in_proj_ba"      [64, 2048]     BF16   (concat beta[32] + alpha[32])
//   "L{il:02d}.gdn.conv1d"          [8192, 4]      F32
//   "L{il:02d}.gdn.ssm_a"           [32]           F32
//   "L{il:02d}.gdn.dt_bias"         [32]           F32
//   "L{il:02d}.gdn.norm"            [128]          F32
//   "L{il:02d}.gdn.out_proj"        [2048, 4096]   NVFP4
//
// PLE / Engram Projection (il = 01 only):
//   "L01.ple.key_proj"              [8192, 2048]   NVFP4
//   "L01.ple.value_proj"            [2048, 2048]   NVFP4
//   "L01.ple.conv1d"                [8192, 4]      F32
//   "L01.ple.norm_conv"             [8192]         F32
//   "L01.ple.norm_key"              [8192]         F32
//   "L01.ple.norm_query"            [8192]         F32
//
// QSA Layers (il % 4 == 3; 10 layers):
//   "L{il:02d}.qsa.q_proj"          [8192, 2048]   NVFP4  (Hq*D*2 = 16*256*2 w/ gate)
//   "L{il:02d}.qsa.k_proj"          [512, 2048]    NVFP4
//   "L{il:02d}.qsa.v_proj"          [512, 2048]    NVFP4
//   "L{il:02d}.qsa.o_proj"          [2048, 4096]   NVFP4
//   "L{il:02d}.qsa.q_norm"          [256]          F32
//   "L{il:02d}.qsa.k_norm"          [256]          F32
//   "L{il:02d}.qsa.indexer_q_proj"  [512, 2048]    NVFP4
//   "L{il:02d}.qsa.indexer_k_proj"  [128, 2048]    BF16
//   "L{il:02d}.qsa.indexer_q_norm"  [128]          F32
//   "L{il:02d}.qsa.indexer_k_norm"  [128]          F32
//
// MoE Block (all 40 layers):
//   "L{il:02d}.moe.router"          [256, 2048]    BF16
//   "L{il:02d}.moe.shared_gate_inp" [2048]         F32
//   "L{il:02d}.moe.shared.gate"     [512, 2048]    NVFP4
//   "L{il:02d}.moe.shared.up"       [512, 2048]    NVFP4
//   "L{il:02d}.moe.shared.down"     [2048, 512]    NVFP4
//   "L{il:02d}.moe.routed.gate"     [256, 512, 2048]  HQ2_G32 or HQ3_G32 (HADAMARD_K|EXPERT_STACKED)
//   "L{il:02d}.moe.routed.up"       [256, 512, 2048]  HQ2_G32 or HQ3_G32 (HADAMARD_K|EXPERT_STACKED)
//   "L{il:02d}.moe.routed.down"     [256, 2048, 512]  HQ2_G32 or HQ3_G32 (HADAMARD_K|EXPERT_STACKED)
//
// Orthonormal Walsh-Hadamard Contract (TFLAG_HADAMARD_K):
//   H_1 = [[1]], H_{2n} = [[H_n, H_n], [H_n, -H_n]] / sqrt(2).
//   Weight rows are pre-rotated along K in contiguous blocks of wht_block (32 or 64):
//     W_rot[n, b*B : (b+1)*B] = W[n, b*B : (b+1)*B] @ H_B
//   Since H_B is symmetric orthonormal (H_B^T = H_B, H_B @ H_B = I), online
//   inference computes x_rot = x @ H_B in registers via __shfl_xor_sync and
//   dots directly: (x @ H_B) . (w @ H_B) = x . w (ZERO inverse transform!).
// -----------------------------------------------------------------------------

// -----------------------------------------------------------------------------
// Helper Size Functions (Host & Device Safe)
// -----------------------------------------------------------------------------
#ifdef __CUDACC__
#define Q4SM120_HD __host__ __device__
#else
#define Q4SM120_HD
#endif

Q4SM120_HD inline const char* q4sm120_dtype_name(uint32_t dtype) {
    switch (dtype) {
        case Q4SM120_DTYPE_F32:      return "F32";
        case Q4SM120_DTYPE_BF16:     return "BF16";
        case Q4SM120_DTYPE_F16:      return "F16";
        case Q4SM120_DTYPE_NVFP4:    return "NVFP4";
        case Q4SM120_DTYPE_HQ2_G32:  return "HQ2_G32";
        case Q4SM120_DTYPE_HQ3_G32:  return "HQ3_G32";
        case Q4SM120_DTYPE_FP8_E4M3: return "FP8_E4M3";
        case Q4SM120_DTYPE_E8P_G64:  return "E8P_G64";
        case Q4SM120_DTYPE_IQ4_NL:   return "IQ4_NL";
        default:                     return "UNKNOWN";
    }
}

Q4SM120_HD inline uint64_t q4sm120_align_up(uint64_t n, uint64_t align = Q4SM120_ALIGNMENT) {
    return (n + align - 1ULL) & ~(align - 1ULL);
}

Q4SM120_HD inline uint64_t q4sm120_nvfp4_data_bytes(uint64_t rows, uint64_t K) { return rows * (K / 2ULL); }
Q4SM120_HD inline uint64_t q4sm120_nvfp4_scale_bytes(uint64_t rows, uint64_t K) { return rows * (K / 16ULL); }

Q4SM120_HD inline uint64_t q4sm120_hq2_data_bytes(uint64_t rows, uint64_t K) { return rows * (K / 4ULL); }
Q4SM120_HD inline uint64_t q4sm120_hq2_scale_bytes(uint64_t rows, uint64_t K) { return rows * (K / 32ULL) * 2ULL; }

Q4SM120_HD inline uint64_t q4sm120_hq3_lo_bytes(uint64_t rows, uint64_t K) { return rows * (K / 4ULL); }
Q4SM120_HD inline uint64_t q4sm120_hq3_hi_bytes(uint64_t rows, uint64_t K) { return rows * (K / 8ULL); }
Q4SM120_HD inline uint64_t q4sm120_hq3_scale_bytes(uint64_t rows, uint64_t K) { return rows * (K / 32ULL) * 2ULL; }

Q4SM120_HD inline uint64_t q4sm120_e8p_data_bytes(uint64_t rows, uint64_t K) { return rows * (K / 4ULL); }
Q4SM120_HD inline uint64_t q4sm120_e8p_scale_bytes(uint64_t rows, uint64_t K) { return rows * (K / 64ULL); }

// Exact per-expert byte strides for 3D stacked experts [E, N, K]
Q4SM120_HD inline uint64_t q4sm120_expert_data_stride(uint32_t dtype, uint64_t N, uint64_t K) {
    switch (dtype) {
        case Q4SM120_DTYPE_NVFP4:   return q4sm120_nvfp4_data_bytes(N, K);
        case Q4SM120_DTYPE_HQ2_G32: return q4sm120_hq2_data_bytes(N, K);
        case Q4SM120_DTYPE_HQ3_G32: return q4sm120_hq3_lo_bytes(N, K);
        case Q4SM120_DTYPE_E8P_G64: return q4sm120_e8p_data_bytes(N, K);
        default:                    return 0ULL;
    }
}

Q4SM120_HD inline uint64_t q4sm120_expert_aux_stride(uint32_t dtype, uint64_t N, uint64_t K) {
    return (dtype == Q4SM120_DTYPE_HQ3_G32) ? q4sm120_hq3_hi_bytes(N, K) : 0ULL;
}

Q4SM120_HD inline uint64_t q4sm120_expert_scale_stride(uint32_t dtype, uint64_t N, uint64_t K) {
    switch (dtype) {
        case Q4SM120_DTYPE_NVFP4:   return q4sm120_nvfp4_scale_bytes(N, K);
        case Q4SM120_DTYPE_HQ2_G32: return q4sm120_hq2_scale_bytes(N, K);
        case Q4SM120_DTYPE_HQ3_G32: return q4sm120_hq3_scale_bytes(N, K);
        case Q4SM120_DTYPE_E8P_G64: return q4sm120_e8p_scale_bytes(N, K);
        default:                    return 0ULL;
    }
}

Q4SM120_HD inline uint64_t q4sm120_entry_aligned_bytes(const Q4sm120TensorEntry& e) {
    uint64_t total = 0ULL;
    if (e.data_bytes)  total += q4sm120_align_up(e.data_bytes);
    if (e.aux_bytes)   total += q4sm120_align_up(e.aux_bytes);
    if (e.scale_bytes) total += q4sm120_align_up(e.scale_bytes);
    return total;
}

#undef Q4SM120_HD

#ifdef __cplusplus
}  // namespace qwen4::fmt
#endif
