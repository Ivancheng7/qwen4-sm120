#pragma once

#include "qwen4_sm120/common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace qwen4 {

// =============================================================================
// Qwen4-35B-A3B Fusion & Runtime Constants (from official qwen4_config.json)
// =============================================================================
namespace cfg {
constexpr int kHiddenSize = 2048;
constexpr int kNumLayers = 40;
constexpr int kHcCount = 4;
constexpr int kHcLowrank = 256;
constexpr int kNumExperts = 256;
constexpr int kTopK = 8;
constexpr int kMoeIntermediate = 512;
constexpr float kRmsNormEps = 1e-6f;
}  // namespace cfg

// =============================================================================
// 4.4 — Zero-Alloc Static GPU Memory Pool (StaticArena)
// Header-only, O(1) bump allocator. Allocates once at engine startup; strictly
// ZERO cudaMalloc / cudaMemset / cudaFree during inference & CUDA Graph capture.
// Reusable directly by Stage 5 (4-layer / 40-layer Qwen4 engine).
// =============================================================================
class StaticArena {
public:
    StaticArena() = default;

    explicit StaticArena(std::size_t capacity_bytes, std::size_t default_align = 256) {
        init(capacity_bytes, default_align);
    }

    ~StaticArena() { release(); }

    StaticArena(const StaticArena&) = delete;
    StaticArena& operator=(const StaticArena&) = delete;

    StaticArena(StaticArena&& other) noexcept
        : base_(other.base_),
          capacity_(other.capacity_),
          offset_(other.offset_),
          peak_offset_(other.peak_offset_),
          default_align_(other.default_align_),
          alloc_calls_(other.alloc_calls_) {
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
        other.peak_offset_ = 0;
        other.alloc_calls_ = 0;
    }

    StaticArena& operator=(StaticArena&& other) noexcept {
        if (this != &other) {
            release();
            base_ = other.base_;
            capacity_ = other.capacity_;
            offset_ = other.offset_;
            peak_offset_ = other.peak_offset_;
            default_align_ = other.default_align_;
            alloc_calls_ = other.alloc_calls_;
            other.base_ = nullptr;
            other.capacity_ = 0;
            other.offset_ = 0;
            other.peak_offset_ = 0;
            other.alloc_calls_ = 0;
        }
        return *this;
    }

    void init(std::size_t capacity_bytes, std::size_t default_align = 256) {
        release();
        default_align_ = (default_align >= 16 && ((default_align & (default_align - 1)) == 0))
                             ? default_align
                             : 256;
        capacity_ = align_up(capacity_bytes, default_align_);
        offset_ = 0;
        peak_offset_ = 0;
        alloc_calls_ = 0;
        if (capacity_ > 0) {
            CUDA_CHECK(cudaMalloc(&base_, capacity_));
            // Touch-zero once at initialization only (never during inference).
            CUDA_CHECK(cudaMemset(base_, 0, capacity_));
        }
    }

    void release() {
        if (base_ != nullptr) {
            cudaFree(base_);
            base_ = nullptr;
        }
        capacity_ = 0;
        offset_ = 0;
        peak_offset_ = 0;
        alloc_calls_ = 0;
    }

    // O(1) bump allocation (strictly zero CUDA runtime calls)
    void* alloc_bytes(std::size_t bytes, std::size_t align = 0) {
        const std::size_t a = (align == 0) ? default_align_ : align;
        const std::size_t aligned = align_up(offset_, a);
        if (aligned + bytes > capacity_) {
            std::fprintf(stderr,
                         "[StaticArena OOM] requested %zu B (align %zu) at offset %zu / %zu B\n",
                         bytes, a, aligned, capacity_);
            qwen4::set_last_cuda_error(cudaErrorMemoryAllocation);
            return nullptr;
        }
        void* ptr = static_cast<std::uint8_t*>(base_) + aligned;
        offset_ = aligned + bytes;
        if (offset_ > peak_offset_) {
            peak_offset_ = offset_;
        }
        ++alloc_calls_;
        return ptr;
    }

    template <typename T>
    T* alloc(std::size_t count, std::size_t align = 0) {
        return static_cast<T*>(alloc_bytes(count * sizeof(T), align));
    }

    std::size_t mark() const { return offset_; }

    void rewind(std::size_t saved_mark) {
        if (saved_mark <= offset_) {
            offset_ = saved_mark;
        }
    }

    void reset() { offset_ = 0; }

    bool valid() const { return base_ != nullptr; }
    std::size_t capacity() const { return capacity_; }
    std::size_t used() const { return offset_; }
    std::size_t peak_used() const { return peak_offset_; }
    std::size_t remaining() const { return capacity_ - offset_; }
    std::size_t alloc_calls() const { return alloc_calls_; }

    static constexpr std::size_t align_up(std::size_t val, std::size_t align) {
        return (val + align - 1u) & ~(align - 1u);
    }

private:
    void* base_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t offset_ = 0;
    std::size_t peak_offset_ = 0;
    std::size_t default_align_ = 256;
    std::size_t alloc_calls_ = 0;
};

}  // namespace qwen4

// =============================================================================
// General Building Blocks (Reusable in Stage 5 & Unfused Baselines)
// =============================================================================

// Vectorized 128-bit + Warp Shuffle RMSNorm:
//   y[t, d] = x[t, d] * rsqrt(mean_d(x[t, d]^2) + eps) * gamma[d]
//   x, y: [T, H] BF16, gamma: [H] BF16 (H divisible by 8; fast path H == 2048)
void rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    __nv_bfloat16* y,
    int T,
    int H,
    float eps = qwen4::cfg::kRmsNormEps,
    cudaStream_t stream = 0);

// Hyper-Connection Residual Inject (in-place):
//   R[t, s, d] += inject[t, s] * y[t, d]
//   R: [T, 4, H] BF16, y: [T, H] BF16, inject: [T, 4] FP32
void hc_residual_inject_bf16(
    __nv_bfloat16* R,
    const __nv_bfloat16* y,
    const float* inject,
    int T,
    int H,
    cudaStream_t stream = 0);

// =============================================================================
// 4.1 — Vertical Fusion: Hyper-Connections (hc=4, lowrank=256, H=2048) + RMSNorm
// =============================================================================
//
// 4.1A: Stream-Level Vertical Fusion (T tokens, hc_count = 4, H = 2048)
//   Rn[t, s, d]    = R_in[t, s, d] * rsqrt(mean_d(R_in[t, s, d]^2) + eps) * gamma[s, d]
//   R_out[t, s',d] = sum_{s=0..3} H_res[t, s', s] * Rn[t, s, d]
//   x_out[t, d]    = sum_{s=0..3} H_pre[t, s]     * Rn[t, s, d]
//
//   - Unfused: 3 separate kernels writing intermediate Rn[T, 4, H] to DRAM (2.33x traffic).
//   - Fused:   1 single kernel: 128-bit load ONCE into registers, Warp Shuffle RMSNorm,
//              register-level 4-stream HC mix + collapse, 128-bit store ONCE (1.00x traffic).

std::size_t hc_rmsnorm_mix_unfused_workspace_bytes(int T, int H);

void hc_rmsnorm_mix_unfused(
    const __nv_bfloat16* R_in,      // [T, 4, H]
    const __nv_bfloat16* gamma,     // [4, H]
    const float* H_res,             // [T, 4, 4]
    const float* H_pre,             // [T, 4]
    __nv_bfloat16* R_out,           // [T, 4, H]
    __nv_bfloat16* x_out,           // [T, H]
    __nv_bfloat16* workspace_Rn,    // [T, 4, H] intermediate DRAM buffer
    int T,
    int H,
    float eps = qwen4::cfg::kRmsNormEps,
    cudaStream_t stream = 0);

void hc_rmsnorm_mix_fused(
    const __nv_bfloat16* R_in,      // [T, 4, H]
    const __nv_bfloat16* gamma,     // [4, H]
    const float* H_res,             // [T, 4, 4]
    const float* H_pre,             // [T, 4]
    __nv_bfloat16* R_out,           // [T, 4, H]
    __nv_bfloat16* x_out,           // [T, H]
    int T,
    int H,
    float eps = qwen4::cfg::kRmsNormEps,
    cudaStream_t stream = 0);

// 4.1C (P2-1): Fused Post-Branch HC Residual Inject + Next-Subblock 4-Stream RMSNorm + HC Mix & Collapse
//   R_inj[t, s, d]      = bf16(R_in[t, s, d] + H_post_prev[t, s] * branch_out[t, d])
//   Rn[t, s, d]         = (R_inj[t, s, d] * rsqrt(mean_d(R_inj[t, s, d]^2) + eps)) * gamma_next[s, d]
//   R_out[t, s', d]     = sum_{s=0..3} H_res_next[t, s', s] * Rn[t, s, d]
//   x_branch_next[t, d] = sum_{s=0..3} H_pre_next[t, s]     * Rn[t, s, d]
//
//   - Bit-exact replacement for sequential hc_residual_inject_bf16 + hc_rmsnorm_mix_fused
//     (eliminates 1 launch + 1 full R[T, 4, H] round-trip per pair; 79 pairs across 40L Decode).
//   - Safe for BOTH out-of-place (R_in != R_out) and in-place (R_in == R_out) execution.
void hc_inject_rmsnorm_mix_fused(
    const __nv_bfloat16* R_in,          // [T, 4, H] BF16
    const __nv_bfloat16* branch_out,    // [T, H]    BF16
    const float* H_post_prev,           // [T, 4]    FP32
    const __nv_bfloat16* gamma_next,    // [4, H]    BF16
    const float* H_res_next,            // [T, 4, 4] FP32
    const float* H_pre_next,            // [T, 4]    FP32
    __nv_bfloat16* R_out,               // [T, 4, H] BF16 (may alias R_in)
    __nv_bfloat16* x_branch_next,       // [T, H]    BF16
    int T,
    int H,
    float eps = qwen4::cfg::kRmsNormEps,
    cudaStream_t stream = 0);

// 4.1B: Full Qwen4 Decode (T=1) Dynamic Low-Rank HC Pipeline (hc=4, lowrank=256, H=2048)
//   Rn[s, d]     = RMSNorm_s(R_in[s, d], gamma[s, d], eps)
//   m[r]         = SiLU((W_down[r, :] @ flat(Rn)) / 4.0)      (r in 0..255)
//   g_raw[0..19] = W_gate[20, 256] @ m[256]                   (16 H_res + 4 H_pre)
//   H_res[s',s]  = (s' == s ? 1.0 : 0.0) + 0.1 * tanh(g_raw[s'*4 + s])
//   H_pre[s]     = 0.25 * (1.0 + tanh(g_raw[16 + s]))
//   R_out, x_out = 4-stream HC mix & branch collapse of Rn
//
//   - Unfused: 6 kernel launches spilling Rn[8192], z[256], m[256], H_res[16], H_pre[4]
//   - Fused:   2 kernel launches:
//       (1) hc_lowrank_norm_down_silu_fused (fuses RMSNorm + W_down GEMV + SiLU/4)
//       (2) hc_lowrank_up_mix_fused         (fuses W_gate GEMV + tanh + RMSNorm-rescaled 4-stream mix)

struct HcLowrankWorkspace {
    __nv_bfloat16* Rn;      // [4 * 2048] (used by unfused only)
    __nv_bfloat16* z;       // [256]      (used by unfused only)
    float* m;               // [256]      (FP32 intermediate bottleneck)
    float* inv_rms;         // [4]        (FP32 per-stream inv_rms for fused)
    float* H_res;           // [16]       (used by unfused only)
    float* H_pre;           // [4]        (used by unfused only)
};

void hc_lowrank_pipeline_unfused(
    const __nv_bfloat16* R_in,      // [4, 2048]
    const __nv_bfloat16* gamma,     // [4, 2048]
    const __nv_bfloat16* W_down,    // [256, 8192] row-major
    const __nv_bfloat16* W_gate,    // [20, 256]   row-major
    __nv_bfloat16* R_out,           // [4, 2048]
    __nv_bfloat16* x_out,           // [2048]
    const HcLowrankWorkspace& ws,
    float eps = qwen4::cfg::kRmsNormEps,
    cudaStream_t stream = 0);

void hc_lowrank_pipeline_fused(
    const __nv_bfloat16* R_in,      // [4, 2048]
    const __nv_bfloat16* gamma,     // [4, 2048]
    const __nv_bfloat16* W_down,    // [256, 8192] row-major
    const __nv_bfloat16* W_gate,    // [20, 256]   row-major
    __nv_bfloat16* R_out,           // [4, 2048]
    __nv_bfloat16* x_out,           // [2048]
    const HcLowrankWorkspace& ws,
    float eps = qwen4::cfg::kRmsNormEps,
    cudaStream_t stream = 0);

// =============================================================================
// 4.2 — GEMV Epilogue Fusion (Bias + Scale + SwiGLU + Residual)
// =============================================================================
//
// 4.2A: MoE Gate & Up (N=512, K=2048, B >= 1 experts/batches)
//   g[b, i] = (W_gate[b, i, :] @ x[b, :]) * scale_gate[b, i] + bias_gate[b, i]
//   u[b, i] = (W_up[b, i, :]   @ x[b, :]) * scale_up[b, i]   + bias_up[b, i]
//   y[b, i] = SiLU(g[b, i]) * u[b, i]

void moe_gate_up_swiglu_unfused(
    const __nv_bfloat16* x,           // [B, K]
    const __nv_bfloat16* W_gate,      // [B, N, K]
    const __nv_bfloat16* W_up,        // [B, N, K]
    const float* scale_gate,          // [B, N]
    const float* bias_gate,           // [B, N]
    const float* scale_up,            // [B, N]
    const float* bias_up,             // [B, N]
    __nv_bfloat16* workspace_gate,    // [B, N] intermediate DRAM buffer
    __nv_bfloat16* workspace_up,      // [B, N] intermediate DRAM buffer
    __nv_bfloat16* y,                 // [B, N]
    int B,
    int N,
    int K,
    cudaStream_t stream = 0);

void moe_gate_up_swiglu_fused(
    const __nv_bfloat16* x,           // [B, K]
    const __nv_bfloat16* W_gate,      // [B, N, K]
    const __nv_bfloat16* W_up,        // [B, N, K]
    const float* scale_gate,          // [B, N]
    const float* bias_gate,           // [B, N]
    const float* scale_up,            // [B, N]
    const float* bias_up,             // [B, N]
    __nv_bfloat16* y,                 // [B, N]
    int B,
    int N,
    int K,
    cudaStream_t stream = 0);

// 4.2B: MoE Down + Scale + Bias + Residual (N=2048, K=512, B >= 1)
//   y_out[b, i] = residual[b, i] + alpha * ((W_down[b, i, :] @ h[b, :]) * scale[b, i] + bias[b, i])

void moe_down_residual_unfused(
    const __nv_bfloat16* h,           // [B, K]
    const __nv_bfloat16* W_down,      // [B, N, K]
    const float* scale,               // [B, N] (nullable)
    const float* bias,                // [B, N] (nullable)
    const __nv_bfloat16* residual,    // [B, N]
    float alpha,
    __nv_bfloat16* workspace_y,       // [B, N] intermediate DRAM buffer
    __nv_bfloat16* y_out,             // [B, N]
    int B,
    int N,
    int K,
    cudaStream_t stream = 0);

void moe_down_residual_fused(
    const __nv_bfloat16* h,           // [B, K]
    const __nv_bfloat16* W_down,      // [B, N, K]
    const float* scale,               // [B, N] (nullable)
    const float* bias,                // [B, N] (nullable)
    const __nv_bfloat16* residual,    // [B, N]
    float alpha,
    __nv_bfloat16* y_out,             // [B, N]
    int B,
    int N,
    int K,
    cudaStream_t stream = 0);

// =============================================================================
// 4.3 — Router + Softmax + Top-8 + Normalization Single-Kernel Fusion
// =============================================================================
//
// 4.3A: Batched Logits[T, 256] -> Numerically Stable Softmax -> Top-8 -> Renorm
//   - Unfused: 3 separate kernels writing intermediate probs[T, 256] & raw_w[T, 8]
//   - Fused:   1 single kernel (1 warp/token, 0 SMEM, 0 barriers, 0 spill!)

void moe_router_topk8_unfused(
    const float* logits,          // [T, 256] FP32
    float* workspace_probs,       // [T, 256] FP32
    float* workspace_raw_w,       // [T, 8]   FP32
    int* topk_ids,                // [T, 8]   int32 (sorted descending by prob, tie-break low ID)
    float* topk_weights,          // [T, 8]   FP32  (normalized to sum == 1.0)
    int T,
    cudaStream_t stream = 0);

void moe_router_topk8_fused(
    const float* logits,          // [T, 256] FP32
    int* topk_ids,                // [T, 8]   int32
    float* topk_weights,          // [T, 8]   FP32
    int T,
    cudaStream_t stream = 0);

// 4.3B: Decode T=1 Full Router: x[2048] @ W_router[256, 2048]^T -> Softmax -> Top-8 -> Renorm
//   - Unfused: 4 separate kernels (GEMV -> Softmax -> Top-8 -> Renorm)
//   - Fused:   1 single kernel launch (32 blocks stream W_router in parallel across 32 SMs;
//              self-resetting atomic last-block executes warp Softmax+Top-8+Renorm in L2!)
//              workspace_counter must be initialized to 0 once at startup; auto-reset per launch.

void moe_router_gemv_topk8_unfused(
    const __nv_bfloat16* x,         // [2048]
    const __nv_bfloat16* W_router,  // [256, 2048]
    float* workspace_logits,        // [256]
    float* workspace_probs,         // [256]
    float* workspace_raw_w,         // [8]
    int* topk_ids,                  // [8]
    float* topk_weights,            // [8]
    cudaStream_t stream = 0);

void moe_router_gemv_topk8_fused(
    const __nv_bfloat16* x,         // [2048]
    const __nv_bfloat16* W_router,  // [256, 2048]
    float* workspace_logits,        // [256] FP32
    int* workspace_counter,         // [1]   int32 (initialized to 0 once; auto-reset by last CTA)
    int* topk_ids,                  // [8]
    float* topk_weights,            // [8]
    cudaStream_t stream = 0);

// =============================================================================
// 4.5 — Blackwell sm_120a PDL (Programmatic Dependent Launch) & Persistent Kernel
// =============================================================================
//
// 16-Layer Low-Rank Residual Chain (H = 2048, rank = 256):
//   For each layer l in [0 .. num_layers - 1]:
//     x_norm = RMSNorm(x, gamma_l, eps)
//     h[256] = SiLU(W_down_l[256, 2048] @ x_norm)
//     x     += W_up_l[2048, 256] @ h
//
//   Compares 4 execution mechanisms with identical math:
//     (1) Standard Sequential Launches (3 * L launches, no PDL)
//     (2) Blackwell PDL (3 * L launches with cudaLaunchAttributeProgrammaticStreamSerialization
//         + griddepcontrol.launch_dependents + weight prefetch before griddepcontrol.wait)
//     (3) Blackwell PDL Anti-Pattern (entry-trigger on streaming kernels — verifies Infernix L7!)
//     (4) Persistent Cooperative Kernel (1 SINGLE launch resident on 36 SMs with grid.sync())

struct ChainLayerWeights {
    const __nv_bfloat16* gamma;   // [2048]
    const __nv_bfloat16* W_down;  // [256, 2048]
    const __nv_bfloat16* W_up;    // [2048, 256]
};

// Standard sequential multi-kernel launch (no PDL)
void chain_residual_sequential(
    const __nv_bfloat16* x_in,       // [2048]
    const ChainLayerWeights* layers, // host array of length num_layers
    int num_layers,
    __nv_bfloat16* x_buf,            // [2048] working state (= output)
    __nv_bfloat16* ws_norm,          // [2048]
    __nv_bfloat16* ws_mid,           // [256]
    float eps = qwen4::cfg::kRmsNormEps,
    cudaStream_t stream = 0);

// Blackwell sm_120a PDL launch (returns cudaSuccess if PDL attribute accepted)
//   early_streaming_trigger = false: optimal Blackwell policy (short producer triggers early;
//     streaming producers trigger after main loop; consumers prefetch W before griddepcontrol.wait)
//   early_streaming_trigger = true:  entry-trigger anti-pattern (reproduces Infernix L7 contention)
cudaError_t chain_residual_pdl(
    const __nv_bfloat16* x_in,       // [2048]
    const ChainLayerWeights* layers, // host array of length num_layers
    int num_layers,
    __nv_bfloat16* x_buf,            // [2048] working state (= output)
    __nv_bfloat16* ws_norm,          // [2048]
    __nv_bfloat16* ws_mid,           // [256]
    bool early_streaming_trigger,
    float eps = qwen4::cfg::kRmsNormEps,
    cudaStream_t stream = 0);

// Query whether device supports cooperative persistent launch & recommended CTA count
bool persistent_cooperative_supported(int* out_max_ctas = nullptr);

// Persistent Cooperative Multi-Layer Kernel: 1 SINGLE launch across all num_layers!
//   d_layers: device array of ChainLayerWeights[num_layers]
cudaError_t chain_residual_persistent_coop(
    const __nv_bfloat16* x_in,          // [2048]
    const ChainLayerWeights* d_layers,  // device array [num_layers]
    int num_layers,
    __nv_bfloat16* x_buf,               // [2048] working state (= output)
    __nv_bfloat16* ws_norm,             // [2048]
    __nv_bfloat16* ws_mid,              // [256]
    float eps = qwen4::cfg::kRmsNormEps,
    cudaStream_t stream = 0);

// 4.5B-2: Non-Cooperative Persistent Cross-Wave Kernel (always supported on any driver!)
//   Runs B = 8 active MoE experts' Gate&Up+SwiGLU (512 x 2048 each) with a fixed resident grid
//   of 72 CTAs (2 CTAs/SM on 36-SM RTX 5060 Ti) vs 8 sequential single-expert launches.
void moe_gate_up_swiglu_persistent(
    const __nv_bfloat16* x,           // [B, K]
    const __nv_bfloat16* W_gate,      // [B, N, K]
    const __nv_bfloat16* W_up,        // [B, N, K]
    const float* scale_gate,          // [B, N]
    const float* bias_gate,           // [B, N]
    const float* scale_up,            // [B, N]
    const float* bias_up,             // [B, N]
    __nv_bfloat16* y,                 // [B, N]
    int B,
    int N,
    int K,
    cudaStream_t stream = 0);
