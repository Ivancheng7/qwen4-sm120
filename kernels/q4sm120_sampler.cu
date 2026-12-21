#include "qwen4_sm120/sampler.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace qwen4::sampler {
namespace {

constexpr unsigned      kFullMask      = 0xFFFFFFFFu;
constexpr std::uint64_t kStreamSample  = 0x11111111ULL;
constexpr std::uint64_t kStreamAccept  = 0x22222222ULL;
constexpr std::uint64_t kStreamResample = 0x33333333ULL;
constexpr std::uint64_t kMassScaleU64  = (1ULL << 48);
constexpr double        kMassScaleF64  = static_cast<double>(kMassScaleU64);

__host__ __device__ __forceinline__ std::size_t align_up_256(std::size_t n) {
    return (n + 255ULL) & ~255ULL;
}

__device__ __forceinline__ unsigned float_to_sortable_u32(float x) {
    if (x == 0.0f) x = 0.0f;  // canonicalize -0.0f -> +0.0f
    const unsigned u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float sanitize_logit(float v) {
    return isfinite(v) ? v : -1.0e30f;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ unsigned long long warp_sum_u64(unsigned long long v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ int warp_scan_incl_i32(int v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int prev = __shfl_up_sync(kFullMask, v, off);
        if (lane >= off) v += prev;
    }
    return v;
}

__device__ __forceinline__ unsigned warp_scan_incl_u32(unsigned v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned prev = __shfl_up_sync(kFullMask, v, off);
        if (lane >= off) v += prev;
    }
    return v;
}

__device__ __forceinline__ unsigned long long warp_scan_incl_u64(unsigned long long v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned long long prev = __shfl_up_sync(kFullMask, v, off);
        if (lane >= off) v += prev;
    }
    return v;
}

__device__ __forceinline__ double warp_scan_incl_f64(double v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double prev = __shfl_up_sync(kFullMask, v, off);
        if (lane >= off) v += prev;
    }
    return v;
}

// =============================================================================
// Kernel 1: Fast Vectorized Greedy Argmax for BF16 Logits (1 CTA x 256 threads)
// =============================================================================
__global__ void __launch_bounds__(256, 2) sampler_argmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int V,
    int* __restrict__ out_token) {
    const int tid = static_cast<int>(threadIdx.x);
    float best_v  = -1.0e38f;
    int   best_i  = 0;

    // Vectorized 8-BF16 (128-bit) body when aligned
    const int vec_n = V >> 3;
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(logits) & 15u) == 0u;
    if (aligned16) {
        const uint4* vptr = reinterpret_cast<const uint4*>(logits);
        for (int vi = tid; vi < vec_n; vi += 256) {
            const uint4 raw = vptr[vi];
            const unsigned w[4] = {raw.x, raw.y, raw.z, raw.w};
            const int base_idx = vi << 3;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                __nv_bfloat162 h2;
                std::memcpy(&h2, &w[k], sizeof(h2));
                const float2 f2 = __bfloat1622float2(h2);
                const float v0 = sanitize_logit(f2.x);
                const int   i0 = base_idx + (k << 1);
                if (v0 > best_v || (v0 == best_v && i0 < best_i)) {
                    best_v = v0;
                    best_i = i0;
                }
                const float v1 = sanitize_logit(f2.y);
                const int   i1 = i0 + 1;
                if (v1 > best_v || (v1 == best_v && i1 < best_i)) {
                    best_v = v1;
                    best_i = i1;
                }
            }
        }
        for (int i = (vec_n << 3) + tid; i < V; i += 256) {
            const float v = sanitize_logit(__bfloat162float(logits[i]));
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            const float v = sanitize_logit(__bfloat162float(logits[i]));
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }

    __shared__ float sm_v[256];
    __shared__ int   sm_i[256];
    sm_v[tid] = best_v;
    sm_i[tid] = best_i;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float rv = sm_v[tid + stride];
            const int   ri = sm_i[tid + stride];
            if (rv > sm_v[tid] || (rv == sm_v[tid] && ri < sm_i[tid])) {
                sm_v[tid] = rv;
                sm_i[tid] = ri;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        *out_token = sm_i[0];
    }
}

// =============================================================================
// Kernel 2: Prepare FP32 Working Logits (BF16 or FP32) + Repetition Penalty
// =============================================================================
__global__ void __launch_bounds__(256, 4) sampler_copy_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int V) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < V) {
        dst[idx] = sanitize_logit(__bfloat162float(src[idx]));
    }
}

__global__ void __launch_bounds__(256, 4) sampler_copy_f32_sanitized_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int V) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < V) {
        dst[idx] = sanitize_logit(src[idx]);
    }
}

__global__ void __launch_bounds__(256, 4) sampler_apply_rep_penalty_kernel(
    float* __restrict__ logits_f32,
    const int* __restrict__ unique_recent_ids,
    int num_recent,
    int V,
    float penalty) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= num_recent) return;
    const int tok = unique_recent_ids[idx];
    if (tok < 0 || tok >= V) return;
    const float v = logits_f32[tok];
    logits_f32[tok] = (v > 0.0f) ? (v / penalty) : (v * penalty);
}

// =============================================================================
// Kernel 3: Exact Single-CTA Temperature + min_p + top_k + top_p + Draw
//           (512 threads, 0 B stack / 0 spill, 100% deterministic!)
// =============================================================================
__global__ void __launch_bounds__(512, 1) sampler_filter_and_draw_kernel(
    const float* __restrict__ logits_f32,
    float* __restrict__ work_probs,
    float* __restrict__ out_probs_opt,
    int* __restrict__ out_token,
    int V,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    std::uint64_t seed,
    std::uint64_t step_index) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;  // 0..15

    __shared__ float              sm_wval[16];
    __shared__ int                sm_widx[16];
    __shared__ double             sm_wf64[16];
    __shared__ double             sm_wf64_excl[16];
    __shared__ unsigned           sm_hist[256];
    __shared__ unsigned long long sm_mass[256];
    __shared__ unsigned           sm_wu32[16];
    __shared__ unsigned           sm_wu32_excl[16];
    __shared__ unsigned long long sm_wu64[16];
    __shared__ unsigned long long sm_wu64_excl[16];
    __shared__ float              sm_max_logit;
    __shared__ int                sm_argmax_idx;
    __shared__ unsigned           sm_prefix;
    __shared__ unsigned           sm_mask;
    __shared__ int                sm_rem_i32;
    __shared__ unsigned long long sm_rem_u64;
    __shared__ int                sm_blk_i32;
    __shared__ unsigned long long sm_blk_u64;
    __shared__ double             sm_total_f64;
    __shared__ int                sm_sampled_idx;
    __shared__ int                sm_last_nz_idx;

    // -------------------------------------------------------------------------
    // Step 1: Global max_logit & deterministic argmax (lower ID wins ties)
    // -------------------------------------------------------------------------
    float local_max = -1.0e38f;
    int   local_arg = 0;
    for (int i = tid; i < V; i += 512) {
        const float v = logits_f32[i];
        if (v > local_max || (v == local_max && i < local_arg)) {
            local_max = v;
            local_arg = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float rv = __shfl_xor_sync(kFullMask, local_max, off);
        const int   ri = __shfl_xor_sync(kFullMask, local_arg, off);
        if (rv > local_max || (rv == local_max && ri < local_arg)) {
            local_max = rv;
            local_arg = ri;
        }
    }
    if (lane == 0) {
        sm_wval[warp] = local_max;
        sm_widx[warp] = local_arg;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 16) ? sm_wval[lane] : -1.0e38f;
        int   a = (lane < 16) ? sm_widx[lane] : V;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float rv = __shfl_xor_sync(0xFFFFu, v, off);
            const int   ra = __shfl_xor_sync(0xFFFFu, a, off);
            if (rv > v || (rv == v && ra < a)) {
                v = rv;
                a = ra;
            }
        }
        if (lane == 0) {
            sm_max_logit  = v;
            sm_argmax_idx = a;
        }
    }
    __syncthreads();

    const float max_logit  = sm_max_logit;
    const int   argmax_idx = sm_argmax_idx;

    // Exact greedy path (supports repetition_penalty + optional one-hot prob dump)
    if (temperature <= 0.0f) {
        if (out_probs_opt != nullptr) {
            for (int i = tid; i < V; i += 512) {
                out_probs_opt[i] = (i == argmax_idx) ? 1.0f : 0.0f;
            }
        }
        if (tid == 0) {
            *out_token = argmax_idx;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Step 2: Optional Exact Top-K 4-Pass 8-Bit Radix Threshold
    // -------------------------------------------------------------------------
    const bool use_topk = (top_k > 0 && top_k < V);
    unsigned topk_thresh = 0u;
    int      topk_eq_quota = 0;

    if (use_topk) {
        if (tid == 0) {
            sm_prefix  = 0u;
            sm_mask    = 0u;
            sm_rem_i32 = top_k;
        }
        __syncthreads();

        for (int pass = 0; pass < 4; ++pass) {
            const int      shift  = 24 - pass * 8;
            const unsigned prefix = sm_prefix;
            const unsigned mask   = sm_mask;
            const int      rem    = sm_rem_i32;

            if (tid < 256) sm_hist[tid] = 0u;
            __syncthreads();

            for (int i = tid; i < V; i += 512) {
                const unsigned key = float_to_sortable_u32(logits_f32[i]);
                if ((key & mask) == prefix) {
                    const unsigned b = (key >> shift) & 0xFFu;
                    atomicAdd(&sm_hist[b], 1u);
                }
            }
            __syncthreads();

            unsigned orig = 0u, scan = 0u;
            if (tid < 256) {
                orig = sm_hist[255 - tid];
                scan = warp_scan_incl_u32(orig, lane);
                if (lane == 31) sm_wu32[warp] = scan;
            }
            __syncthreads();

            if (tid < 8) {
                const unsigned wo = sm_wu32[tid];
                unsigned ws = wo;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    const unsigned prev = __shfl_up_sync(0xFFu, ws, off);
                    if (tid >= off) ws += prev;
                }
                sm_wu32_excl[tid] = ws - wo;
            }
            __syncthreads();

            if (tid < 256) {
                const unsigned incl = scan + sm_wu32_excl[warp];
                const unsigned excl = incl - orig;
                if (excl < static_cast<unsigned>(rem) && incl >= static_cast<unsigned>(rem)) {
                    const unsigned b = static_cast<unsigned>(255 - tid);
                    sm_prefix  = prefix | (b << shift);
                    sm_mask    = mask | (0xFFu << shift);
                    sm_rem_i32 = rem - static_cast<int>(excl);
                }
            }
            __syncthreads();
        }
        topk_thresh   = sm_prefix;
        topk_eq_quota = sm_rem_i32;
    }

    // -------------------------------------------------------------------------
    // Step 3: Apply Top-K + min_p + Temperature Exp -> work_probs, sum in FP64
    // -------------------------------------------------------------------------
    const float inv_temp = 1.0f / temperature;
    // min_p: keep p_i >= min_p * p_max <=> (z_i - max_logit) / T >= log(min_p)
    const float min_p_logit_floor = (min_p > 0.0f) ? (max_logit + temperature * logf(min_p)) : -1.0e38f;

    double local_z_sum = 0.0;
    int    eq_seen     = 0;

    if (use_topk) {
        for (int base = 0; base < V; base += 512) {
            const int i = base + tid;
            int is_eq = 0;
            int is_gt = 0;
            float v = -1.0e38f;
            if (i < V) {
                v = logits_f32[i];
                const unsigned key = float_to_sortable_u32(v);
                is_gt = (key > topk_thresh) ? 1 : 0;
                is_eq = (key == topk_thresh) ? 1 : 0;
            }
            const int eq_scan = warp_scan_incl_i32(is_eq, lane);
            if (lane == 31) sm_wu32[warp] = static_cast<unsigned>(eq_scan);
            __syncthreads();

            if (tid < 16) {
                const unsigned wo = sm_wu32[tid];
                unsigned ws = wo;
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    const unsigned prev = __shfl_up_sync(0xFFFFu, ws, off);
                    if (tid >= off) ws += prev;
                }
                sm_wu32_excl[tid] = ws - wo;
                if (tid == 15) sm_blk_i32 = static_cast<int>(ws);
            }
            __syncthreads();

            if (i < V) {
                const int eq_rank = eq_seen + static_cast<int>(sm_wu32_excl[warp]) + (eq_scan - is_eq);
                const bool keep_k = (is_gt != 0) || (is_eq != 0 && eq_rank < topk_eq_quota);
                const bool keep_m = (v >= min_p_logit_floor) || (i == argmax_idx);
                float w = 0.0f;
                if (keep_k && keep_m) {
                    w = __expf((v - max_logit) * inv_temp);
                    if (!isfinite(w) || w < 0.0f) w = 0.0f;
                }
                work_probs[i] = w;
                local_z_sum += static_cast<double>(w);
            }
            eq_seen += sm_blk_i32;
            __syncthreads();
        }
    } else {
        for (int i = tid; i < V; i += 512) {
            const float v = logits_f32[i];
            float w = 0.0f;
            if (v >= min_p_logit_floor || i == argmax_idx) {
                w = __expf((v - max_logit) * inv_temp);
                if (!isfinite(w) || w < 0.0f) w = 0.0f;
            }
            work_probs[i] = w;
            local_z_sum += static_cast<double>(w);
        }
    }

    local_z_sum = warp_sum_f64(local_z_sum);
    if (lane == 0) sm_wf64[warp] = local_z_sum;
    __syncthreads();
    if (warp == 0) {
        double s = (lane < 16) ? sm_wf64[lane] : 0.0;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xFFFFu, s, off);
        }
        if (lane == 0) sm_total_f64 = s;
    }
    __syncthreads();

    double z_total = sm_total_f64;

    // -------------------------------------------------------------------------
    // Step 4: Optional Exact Top-P (Nucleus) Mass-Weighted 4-Pass Radix Cut
    // -------------------------------------------------------------------------
    const bool use_topp = (top_p > 0.0f && top_p < 1.0f && z_total > 0.0);
    if (use_topp) {
        const double inv_z = 1.0 / z_total;
        unsigned long long local_mass_tot = 0ULL;
        for (int i = tid; i < V; i += 512) {
            const float w = work_probs[i];
            if (w > 0.0f) {
                const float p = static_cast<float>(static_cast<double>(w) * inv_z);
                work_probs[i] = p;
                const unsigned long long mu = static_cast<unsigned long long>(
                    static_cast<double>(p) * kMassScaleF64 + 0.5);
                local_mass_tot += (mu > 0ULL) ? mu : 1ULL;
            }
        }
        local_mass_tot = warp_sum_u64(local_mass_tot);
        if (lane == 0) sm_wu64[warp] = local_mass_tot;
        __syncthreads();
        if (warp == 0) {
            unsigned long long s = (lane < 16) ? sm_wu64[lane] : 0ULL;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xFFFFu, s, off);
            }
            if (lane == 0) {
                const unsigned long long target = static_cast<unsigned long long>(
                    ceil(static_cast<double>(top_p) * kMassScaleF64));
                const unsigned long long clamped = (target < 1ULL) ? 1ULL : ((target > s) ? s : target);
                sm_prefix  = 0u;
                sm_mask    = 0u;
                sm_rem_u64 = clamped;
            }
        }
        __syncthreads();

        for (int pass = 0; pass < 4; ++pass) {
            const int                shift  = 24 - pass * 8;
            const unsigned           prefix = sm_prefix;
            const unsigned           mask   = sm_mask;
            const unsigned long long rem    = sm_rem_u64;

            if (tid < 256) sm_mass[tid] = 0ULL;
            __syncthreads();

            for (int i = tid; i < V; i += 512) {
                const float p = work_probs[i];
                if (p > 0.0f) {
                    const unsigned key = float_to_sortable_u32(p);
                    if ((key & mask) == prefix) {
                        const unsigned b = (key >> shift) & 0xFFu;
                        const unsigned long long mu = static_cast<unsigned long long>(
                            static_cast<double>(p) * kMassScaleF64 + 0.5);
                        atomicAdd(&sm_mass[b], (mu > 0ULL) ? mu : 1ULL);
                    }
                }
            }
            __syncthreads();

            unsigned long long orig = 0ULL, scan = 0ULL;
            if (tid < 256) {
                orig = sm_mass[255 - tid];
                scan = warp_scan_incl_u64(orig, lane);
                if (lane == 31) sm_wu64[warp] = scan;
            }
            __syncthreads();

            if (tid < 8) {
                const unsigned long long wo = sm_wu64[tid];
                unsigned long long ws = wo;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    const unsigned long long prev = __shfl_up_sync(0xFFu, ws, off);
                    if (tid >= off) ws += prev;
                }
                sm_wu64_excl[tid] = ws - wo;
            }
            __syncthreads();

            if (tid < 256) {
                const unsigned long long incl = scan + sm_wu64_excl[warp];
                const unsigned long long excl = incl - orig;
                if (excl < rem && incl >= rem) {
                    const unsigned b = static_cast<unsigned>(255 - tid);
                    sm_prefix  = prefix | (b << shift);
                    sm_mask    = mask | (0xFFu << shift);
                    sm_rem_u64 = rem - excl;
                }
            }
            __syncthreads();
        }

        const unsigned           topp_thresh = sm_prefix;
        const unsigned long long eq_rem_mass = sm_rem_u64;
        unsigned long long       eq_mass_seen = 0ULL;
        double                   final_z_local = 0.0;

        for (int base = 0; base < V; base += 512) {
            const int i = base + tid;
            float p = 0.0f;
            int is_gt = 0;
            int is_eq = 0;
            unsigned long long my_eq_mass = 0ULL;
            if (i < V) {
                p = work_probs[i];
                if (p > 0.0f) {
                    const unsigned key = float_to_sortable_u32(p);
                    is_gt = (key > topp_thresh) ? 1 : 0;
                    is_eq = (key == topp_thresh) ? 1 : 0;
                    if (is_eq) {
                        const unsigned long long mu = static_cast<unsigned long long>(
                            static_cast<double>(p) * kMassScaleF64 + 0.5);
                        my_eq_mass = (mu > 0ULL) ? mu : 1ULL;
                    }
                }
            }
            const unsigned long long eq_scan = warp_scan_incl_u64(my_eq_mass, lane);
            if (lane == 31) sm_wu64[warp] = eq_scan;
            __syncthreads();

            if (tid < 16) {
                const unsigned long long wo = sm_wu64[tid];
                unsigned long long ws = wo;
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    const unsigned long long prev = __shfl_up_sync(0xFFFFu, ws, off);
                    if (tid >= off) ws += prev;
                }
                sm_wu64_excl[tid] = ws - wo;
                if (tid == 15) sm_blk_u64 = ws;
            }
            __syncthreads();

            if (i < V) {
                const unsigned long long mass_before = eq_mass_seen + sm_wu64_excl[warp] + (eq_scan - my_eq_mass);
                const bool keep = (is_gt != 0) || (is_eq != 0 && mass_before < eq_rem_mass) || (i == argmax_idx);
                const float kept_p = keep ? p : 0.0f;
                work_probs[i] = kept_p;
                final_z_local += static_cast<double>(kept_p);
            }
            eq_mass_seen += sm_blk_u64;
            __syncthreads();
        }

        final_z_local = warp_sum_f64(final_z_local);
        if (lane == 0) sm_wf64[warp] = final_z_local;
        __syncthreads();
        if (warp == 0) {
            double s = (lane < 16) ? sm_wf64[lane] : 0.0;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xFFFFu, s, off);
            }
            if (lane == 0) sm_total_f64 = s;
        }
        __syncthreads();
        z_total = sm_total_f64;
    }

    // -------------------------------------------------------------------------
    // Step 5: Normalize, Optionally Store out_probs_opt, & Deterministic Draw
    // -------------------------------------------------------------------------
    if (z_total <= 0.0) {
        if (out_probs_opt != nullptr) {
            for (int i = tid; i < V; i += 512) {
                out_probs_opt[i] = (i == argmax_idx) ? 1.0f : 0.0f;
            }
        }
        if (tid == 0) *out_token = argmax_idx;
        return;
    }

    const double inv_z  = 1.0 / z_total;
    const double u_draw = static_cast<double>(deterministic_uniform_f32(seed, step_index, kStreamSample));

    if (tid == 0) {
        sm_sampled_idx = -1;
        sm_last_nz_idx = argmax_idx;
    }
    __syncthreads();

    double cdf_base = 0.0;
    for (int base = 0; base < V; base += 512) {
        const int i = base + tid;
        double p_norm = 0.0;
        if (i < V) {
            p_norm = static_cast<double>(work_probs[i]) * inv_z;
            if (out_probs_opt != nullptr) {
                out_probs_opt[i] = static_cast<float>(p_norm);
            }
        }
        const double scan = warp_scan_incl_f64(p_norm, lane);
        if (lane == 31) sm_wf64[warp] = scan;
        __syncthreads();

        if (tid < 16) {
            const double wo = sm_wf64[tid];
            double ws = wo;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const double prev = __shfl_up_sync(0xFFFFu, ws, off);
                if (tid >= off) ws += prev;
            }
            sm_wf64_excl[tid] = ws - wo;
            if (tid == 15) sm_total_f64 = ws;
        }
        __syncthreads();

        if (i < V && p_norm > 0.0) {
            const double incl = cdf_base + sm_wf64_excl[warp] + scan;
            const double excl = incl - p_norm;
            if (sm_sampled_idx < 0 && excl <= u_draw && u_draw < incl) {
                sm_sampled_idx = i;
            }
            atomicMax(&sm_last_nz_idx, i);
        }
        cdf_base += sm_total_f64;
        __syncthreads();
    }

    if (tid == 0) {
        *out_token = (sm_sampled_idx >= 0) ? sm_sampled_idx : sm_last_nz_idx;
    }
}

// =============================================================================
// Kernel 4: Lossless Speculative Rejection Verification + Exact Residual Draw
//           (512 threads, 1 CTA, handles both full draft probs & SAM delta!)
// =============================================================================
__global__ void __launch_bounds__(512, 1) sampler_spec_verify_kernel(
    const float* __restrict__ target_probs_KxV,   // [(K + 1), V] exact post-filter target probs
    const float* __restrict__ draft_probs_opt,    // [K, V] draft probs, or nullptr for SAM delta
    const int* __restrict__ draft_ids,            // [K]
    const int* __restrict__ target_bonus_tokens,  // [K + 1] pre-sampled target tokens
    int* __restrict__ out_packet,                 // [K + 2]: [0]=n_emit, [1..K+1]=emitted tokens
    int K,
    int V,
    bool is_greedy,
    std::uint64_t seed,
    std::uint64_t base_step_index) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ double sm_wf64[16];
    __shared__ double sm_wf64_excl[16];
    __shared__ double sm_total_f64;
    __shared__ int    sm_reject_slot;
    __shared__ int    sm_sampled_idx;
    __shared__ int    sm_last_nz_idx;

    if (tid == 0) {
        sm_reject_slot = -1;
        for (int j = 0; j < K; ++j) {
            const int d = draft_ids[j];
            if (is_greedy) {
                const int t_arg = target_bonus_tokens[j];
                if (t_arg == d) {
                    out_packet[1 + j] = d;
                } else {
                    out_packet[1 + j] = t_arg;
                    out_packet[0]     = j + 1;
                    sm_reject_slot    = j;
                    break;
                }
            } else {
                const float p_d = (d >= 0 && d < V)
                                      ? target_probs_KxV[static_cast<std::size_t>(j) * static_cast<std::size_t>(V) + d]
                                      : 0.0f;
                const float q_d = (draft_probs_opt != nullptr)
                                      ? ((d >= 0 && d < V)
                                             ? draft_probs_opt[static_cast<std::size_t>(j) * static_cast<std::size_t>(V) + d]
                                             : 0.0f)
                                      : 1.0f;
                const float accept_prob = (q_d > 0.0f) ? fminf(1.0f, p_d / q_d)
                                                       : ((p_d > 0.0f) ? 1.0f : 0.0f);
                const float r = deterministic_uniform_f32(
                    seed, base_step_index + static_cast<std::uint64_t>(j), kStreamAccept);
                if (r < accept_prob) {
                    out_packet[1 + j] = d;
                } else {
                    out_packet[0]  = j + 1;
                    sm_reject_slot = j;
                    break;
                }
            }
        }
        if (sm_reject_slot < 0) {
            // All K drafts accepted -> emit bonus token from slot K!
            out_packet[1 + K] = target_bonus_tokens[K];
            out_packet[0]     = K + 1;
        }
    }
    __syncthreads();

    // If greedy or all accepted, done!
    const int rej = sm_reject_slot;
    if (is_greedy || rej < 0) return;

    // Exact residual sampling at rejection slot `rej`:
    //   p_res(v) = max(0, p_target[rej](v) - q_draft[rej](v)) / Z_res
    const float* p_row = target_probs_KxV + static_cast<std::size_t>(rej) * static_cast<std::size_t>(V);
    const float* q_row = (draft_probs_opt != nullptr)
                             ? (draft_probs_opt + static_cast<std::size_t>(rej) * static_cast<std::size_t>(V))
                             : nullptr;
    const int d_rej = draft_ids[rej];

    double local_res = 0.0;
    for (int i = tid; i < V; i += 512) {
        const float pv = p_row[i];
        const float qv = (q_row != nullptr) ? q_row[i] : ((i == d_rej) ? 1.0f : 0.0f);
        const float rv = fmaxf(0.0f, pv - qv);
        local_res += static_cast<double>(rv);
    }
    local_res = warp_sum_f64(local_res);
    if (lane == 0) sm_wf64[warp] = local_res;
    __syncthreads();
    if (warp == 0) {
        double s = (lane < 16) ? sm_wf64[lane] : 0.0;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xFFFFu, s, off);
        }
        if (lane == 0) sm_total_f64 = s;
    }
    __syncthreads();

    const double z_res = sm_total_f64;
    if (z_res <= 1.0e-12) {
        if (tid == 0) {
            out_packet[1 + rej] = target_bonus_tokens[rej];
        }
        return;
    }

    const double inv_z = 1.0 / z_res;
    const double u_res = static_cast<double>(deterministic_uniform_f32(
        seed, base_step_index + static_cast<std::uint64_t>(rej), kStreamResample));

    if (tid == 0) {
        sm_sampled_idx = -1;
        sm_last_nz_idx = target_bonus_tokens[rej];
    }
    __syncthreads();

    double cdf_base = 0.0;
    for (int base = 0; base < V; base += 512) {
        const int i = base + tid;
        double r_norm = 0.0;
        if (i < V) {
            const float pv = p_row[i];
            const float qv = (q_row != nullptr) ? q_row[i] : ((i == d_rej) ? 1.0f : 0.0f);
            r_norm = static_cast<double>(fmaxf(0.0f, pv - qv)) * inv_z;
        }
        const double scan = warp_scan_incl_f64(r_norm, lane);
        if (lane == 31) sm_wf64[warp] = scan;
        __syncthreads();

        if (tid < 16) {
            const double wo = sm_wf64[tid];
            double ws = wo;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const double prev = __shfl_up_sync(0xFFFFu, ws, off);
                if (tid >= off) ws += prev;
            }
            sm_wf64_excl[tid] = ws - wo;
            if (tid == 15) sm_total_f64 = ws;
        }
        __syncthreads();

        if (i < V && r_norm > 0.0) {
            const double incl = cdf_base + sm_wf64_excl[warp] + scan;
            const double excl = incl - r_norm;
            if (sm_sampled_idx < 0 && excl <= u_res && u_res < incl) {
                sm_sampled_idx = i;
            }
            atomicMax(&sm_last_nz_idx, i);
        }
        cdf_base += sm_total_f64;
        __syncthreads();
    }

    if (tid == 0) {
        out_packet[1 + rej] = (sm_sampled_idx >= 0) ? sm_sampled_idx : sm_last_nz_idx;
    }
}

// Helper: deduplicate recent token window (+ optional extra prefix draft tokens) into ws.h_recent_pin
int prepare_unique_recent_tokens(
    const int* h_recent_tokens,
    int num_recent,
    const int* extra_tokens,
    int num_extra,
    int window,
    int vocab_size,
    SamplerWorkspace& ws) {
    int count = 0;
    const int cap = ws.max_recent_tokens;
    if (h_recent_tokens != nullptr && num_recent > 0) {
        const int start = (window > 0 && window < num_recent) ? (num_recent - window) : 0;
        for (int i = start; i < num_recent && count < cap; ++i) {
            const int tok = h_recent_tokens[i];
            if (tok >= 0 && tok < vocab_size) {
                ws.h_recent_pin[count++] = tok;
            }
        }
    }
    if (extra_tokens != nullptr && num_extra > 0) {
        for (int i = 0; i < num_extra && count < cap; ++i) {
            const int tok = extra_tokens[i];
            if (tok >= 0 && tok < vocab_size) {
                ws.h_recent_pin[count++] = tok;
            }
        }
    }
    if (count > 1) {
        std::sort(ws.h_recent_pin, ws.h_recent_pin + count);
        count = static_cast<int>(std::unique(ws.h_recent_pin, ws.h_recent_pin + count) - ws.h_recent_pin);
    }
    return count;
}

}  // namespace

// =============================================================================
// Public API Implementations
// =============================================================================

bool validate_sampler_params(const SamplerParams& params, const char** reason_out) {
    auto fail = [&](const char* msg) {
        if (reason_out != nullptr) *reason_out = msg;
        return false;
    };
    if (!std::isfinite(params.temperature) || params.temperature < 0.0f) {
        return fail("temperature must be finite and >= 0");
    }
    if (params.top_k < 0) {
        return fail("top_k must be >= 0");
    }
    if (!std::isfinite(params.top_p) || params.top_p <= 0.0f || params.top_p > 1.0f) {
        return fail("top_p must be finite and in (0, 1]");
    }
    if (!std::isfinite(params.min_p) || params.min_p < 0.0f || params.min_p > 1.0f) {
        return fail("min_p must be finite and in [0, 1]");
    }
    if (!std::isfinite(params.repetition_penalty) || params.repetition_penalty <= 0.0f) {
        return fail("repetition_penalty must be finite and > 0");
    }
    if (params.repetition_window < 0) {
        return fail("repetition_window must be >= 0");
    }
    if (reason_out != nullptr) *reason_out = nullptr;
    return true;
}

cudaError_t SamplerWorkspace::allocate(int vocab_sz, int max_k, int max_recent) {
    release();
    if (vocab_sz <= 0 || max_k < 0 || max_k > kMaxSpecDraftK || max_recent <= 0) {
        return cudaErrorInvalidValue;
    }
    vocab_size        = vocab_sz;
    max_draft_k       = max_k;
    max_recent_tokens = max_recent;

    const std::size_t V = static_cast<std::size_t>(vocab_size);
    const std::size_t K = static_cast<std::size_t>(max_draft_k);

    std::size_t off = 0;
    auto add = [&](std::size_t b) { off = align_up_256(off) + b; };
    add(V * sizeof(float));                     // d_logits_f32
    add(V * sizeof(float));                     // d_work_probs
    add((K + 1u) * V * sizeof(float));          // d_target_probs
    if (K > 0u) add(K * V * sizeof(float));     // d_draft_probs
    add(static_cast<std::size_t>(max_recent_tokens) * sizeof(int));
    add(std::max<std::size_t>(K, 1u) * sizeof(int));
    add((K + 2u) * sizeof(int));
    device_bytes = align_up_256(off);

    cudaError_t err = cudaMalloc(&d_buf, device_bytes);
    if (err != cudaSuccess) {
        release();
        return err;
    }

    auto* base = static_cast<std::uint8_t*>(d_buf);
    off = 0;
    auto slice = [&](std::size_t b) -> void* {
        off = align_up_256(off);
        void* p = base + off;
        off += b;
        return p;
    };
    d_logits_f32   = static_cast<float*>(slice(V * sizeof(float)));
    d_work_probs   = static_cast<float*>(slice(V * sizeof(float)));
    d_target_probs = static_cast<float*>(slice((K + 1u) * V * sizeof(float)));
    d_draft_probs  = (K > 0u) ? static_cast<float*>(slice(K * V * sizeof(float))) : nullptr;
    d_recent_ids   = static_cast<int*>(slice(static_cast<std::size_t>(max_recent_tokens) * sizeof(int)));
    d_draft_ids    = static_cast<int*>(slice(std::max<std::size_t>(K, 1u) * sizeof(int)));
    d_out_tokens   = static_cast<int*>(slice((K + 2u) * sizeof(int)));

    err = cudaHostAlloc(&h_recent_pin, static_cast<std::size_t>(max_recent_tokens) * sizeof(int), cudaHostAllocDefault);
    if (err != cudaSuccess) { release(); return err; }
    err = cudaHostAlloc(&h_draft_pin, std::max<std::size_t>(K, 1u) * sizeof(int), cudaHostAllocDefault);
    if (err != cudaSuccess) { release(); return err; }
    err = cudaHostAlloc(&h_out_pin, (K + 2u) * sizeof(int), cudaHostAllocDefault);
    if (err != cudaSuccess) { release(); return err; }

    return cudaSuccess;
}

void SamplerWorkspace::release() {
    if (d_buf != nullptr)        { cudaFree(d_buf);            d_buf        = nullptr; }
    if (h_recent_pin != nullptr) { cudaFreeHost(h_recent_pin); h_recent_pin = nullptr; }
    if (h_draft_pin != nullptr)  { cudaFreeHost(h_draft_pin);  h_draft_pin  = nullptr; }
    if (h_out_pin != nullptr)    { cudaFreeHost(h_out_pin);    h_out_pin    = nullptr; }
    d_logits_f32 = d_work_probs = d_target_probs = d_draft_probs = nullptr;
    d_recent_ids = d_draft_ids = d_out_tokens = nullptr;
    vocab_size = max_draft_k = 0;
    device_bytes = 0;
}

cudaError_t sample_token_bf16(
    const __nv_bfloat16* d_logits,
    int vocab_size,
    const SamplerParams& params,
    const int* h_recent_tokens,
    int num_recent,
    SamplerWorkspace& ws,
    int* h_out_token,
    float* d_out_probs_opt,
    cudaStream_t stream) {
    if (d_logits == nullptr || h_out_token == nullptr || vocab_size <= 0 ||
        vocab_size > ws.vocab_size || ws.d_buf == nullptr || !validate_sampler_params(params)) {
        return cudaErrorInvalidValue;
    }

    const bool has_rep = (params.repetition_penalty != 1.0f && h_recent_tokens != nullptr && num_recent > 0);
    if (params.temperature <= 0.0f && !has_rep && d_out_probs_opt == nullptr) {
        sampler_argmax_bf16_kernel<<<1, 256, 0, stream>>>(d_logits, vocab_size, ws.d_out_tokens);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(ws.h_out_pin, ws.d_out_tokens, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
        *h_out_token = ws.h_out_pin[0];
        return cudaSuccess;
    }

    const int blocks = qwen4::div_up(vocab_size, 256);
    sampler_copy_bf16_to_f32_kernel<<<blocks, 256, 0, stream>>>(d_logits, ws.d_logits_f32, vocab_size);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    if (has_rep) {
        const int n_uniq = prepare_unique_recent_tokens(
            h_recent_tokens, num_recent, nullptr, 0, params.repetition_window, vocab_size, ws);
        if (n_uniq > 0) {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                ws.d_recent_ids, ws.h_recent_pin, static_cast<std::size_t>(n_uniq) * sizeof(int),
                cudaMemcpyHostToDevice, stream));
            sampler_apply_rep_penalty_kernel<<<qwen4::div_up(n_uniq, 256), 256, 0, stream>>>(
                ws.d_logits_f32, ws.d_recent_ids, n_uniq, vocab_size, params.repetition_penalty);
            CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
    }

    sampler_filter_and_draw_kernel<<<1, 512, 0, stream>>>(
        ws.d_logits_f32, ws.d_work_probs, d_out_probs_opt, ws.d_out_tokens,
        vocab_size, params.temperature, params.top_k, params.top_p, params.min_p,
        params.seed, params.step_index);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(ws.h_out_pin, ws.d_out_tokens, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
    *h_out_token = ws.h_out_pin[0];
    return cudaSuccess;
}

cudaError_t sample_token_f32(
    const float* d_logits,
    int vocab_size,
    const SamplerParams& params,
    const int* h_recent_tokens,
    int num_recent,
    SamplerWorkspace& ws,
    int* h_out_token,
    float* d_out_probs_opt,
    cudaStream_t stream) {
    if (d_logits == nullptr || h_out_token == nullptr || vocab_size <= 0 ||
        vocab_size > ws.vocab_size || ws.d_buf == nullptr || !validate_sampler_params(params)) {
        return cudaErrorInvalidValue;
    }

    const int blocks = qwen4::div_up(vocab_size, 256);
    sampler_copy_f32_sanitized_kernel<<<blocks, 256, 0, stream>>>(d_logits, ws.d_logits_f32, vocab_size);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    const bool has_rep = (params.repetition_penalty != 1.0f && h_recent_tokens != nullptr && num_recent > 0);
    if (has_rep) {
        const int n_uniq = prepare_unique_recent_tokens(
            h_recent_tokens, num_recent, nullptr, 0, params.repetition_window, vocab_size, ws);
        if (n_uniq > 0) {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                ws.d_recent_ids, ws.h_recent_pin, static_cast<std::size_t>(n_uniq) * sizeof(int),
                cudaMemcpyHostToDevice, stream));
            sampler_apply_rep_penalty_kernel<<<qwen4::div_up(n_uniq, 256), 256, 0, stream>>>(
                ws.d_logits_f32, ws.d_recent_ids, n_uniq, vocab_size, params.repetition_penalty);
            CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
    }

    sampler_filter_and_draw_kernel<<<1, 512, 0, stream>>>(
        ws.d_logits_f32, ws.d_work_probs, d_out_probs_opt, ws.d_out_tokens,
        vocab_size, params.temperature, params.top_k, params.top_p, params.min_p,
        params.seed, params.step_index);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(ws.h_out_pin, ws.d_out_tokens, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
    *h_out_token = ws.h_out_pin[0];
    return cudaSuccess;
}

cudaError_t verify_speculative_rejection_bf16(
    const __nv_bfloat16* d_target_logits_TxV,
    const float* d_draft_probs_opt,
    const int* h_draft_tokens,
    int K,
    int vocab_size,
    const SamplerParams& params,
    const int* h_recent_tokens,
    int num_recent,
    SamplerWorkspace& ws,
    int* h_out_emitted,
    int* h_out_num_emitted,
    cudaStream_t stream) {
    if (d_target_logits_TxV == nullptr || h_draft_tokens == nullptr ||
        h_out_emitted == nullptr || h_out_num_emitted == nullptr ||
        K <= 0 || K > ws.max_draft_k || vocab_size <= 0 || vocab_size > ws.vocab_size ||
        ws.d_buf == nullptr || !validate_sampler_params(params)) {
        return cudaErrorInvalidValue;
    }

    const bool is_greedy = (params.temperature <= 0.0f);
    const bool has_rep   = (params.repetition_penalty != 1.0f &&
                            ((h_recent_tokens != nullptr && num_recent > 0) || K > 0));

    for (int j = 0; j < K; ++j) {
        ws.h_draft_pin[j] = h_draft_tokens[j];
    }
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
        ws.d_draft_ids, ws.h_draft_pin, static_cast<std::size_t>(K) * sizeof(int),
        cudaMemcpyHostToDevice, stream));

    // Fast pure-greedy path without repetition penalty
    if (is_greedy && !has_rep) {
        for (int j = 0; j <= K; ++j) {
            const __nv_bfloat16* row = d_target_logits_TxV +
                                       static_cast<std::size_t>(j) * static_cast<std::size_t>(vocab_size);
            sampler_argmax_bf16_kernel<<<1, 256, 0, stream>>>(row, vocab_size, ws.d_out_tokens + 1 + j);
            CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            ws.h_out_pin + 1, ws.d_out_tokens + 1,
            static_cast<std::size_t>(K + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));

        int n_emit = 0;
        for (int j = 0; j < K; ++j) {
            const int pred = ws.h_out_pin[1 + j];
            if (pred == h_draft_tokens[j]) {
                h_out_emitted[n_emit++] = h_draft_tokens[j];
            } else {
                h_out_emitted[n_emit++] = pred;
                *h_out_num_emitted = n_emit;
                return cudaSuccess;
            }
        }
        h_out_emitted[n_emit++] = ws.h_out_pin[1 + K];
        *h_out_num_emitted = n_emit;
        return cudaSuccess;
    }

    // General stochastic / repetition-penalized path: compute exact post-filter
    // target distributions p_target[0..K] + slot bonus tokens on GPU.
    const int blocks = qwen4::div_up(vocab_size, 256);
    for (int j = 0; j <= K; ++j) {
        const __nv_bfloat16* row = d_target_logits_TxV +
                                   static_cast<std::size_t>(j) * static_cast<std::size_t>(vocab_size);
        float* prob_dst = ws.d_target_probs +
                          static_cast<std::size_t>(j) * static_cast<std::size_t>(vocab_size);

        sampler_copy_bf16_to_f32_kernel<<<blocks, 256, 0, stream>>>(row, ws.d_logits_f32, vocab_size);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());

        if (has_rep) {
            // Synchronize before mutating pinned host buffer ws.h_recent_pin across loop iterations
            if (j > 0) {
                CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
            }
            // Slot j sees base history + prior speculative draft tokens [0..j-1]
            const int n_uniq = prepare_unique_recent_tokens(
                h_recent_tokens, num_recent, h_draft_tokens, j,
                params.repetition_window, vocab_size, ws);
            if (n_uniq > 0) {
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                    ws.d_recent_ids, ws.h_recent_pin, static_cast<std::size_t>(n_uniq) * sizeof(int),
                    cudaMemcpyHostToDevice, stream));
                sampler_apply_rep_penalty_kernel<<<qwen4::div_up(n_uniq, 256), 256, 0, stream>>>(
                    ws.d_logits_f32, ws.d_recent_ids, n_uniq, vocab_size, params.repetition_penalty);
                CUDA_RETURN_IF_ERROR(cudaGetLastError());
            }
        }

        sampler_filter_and_draw_kernel<<<1, 512, 0, stream>>>(
            ws.d_logits_f32, ws.d_work_probs, prob_dst, ws.d_out_tokens + 1 + j,
            vocab_size, params.temperature, params.top_k, params.top_p, params.min_p,
            params.seed, params.step_index + static_cast<std::uint64_t>(j));
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    // Run exact GPU rejection verification + residual distribution resampling
    // Note: use ws.d_recent_ids[0..K] as temporary copy of target_bonus_tokens
    // so out_packet[0..K+1] can be written cleanly without aliasing!
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
        ws.d_recent_ids, ws.d_out_tokens + 1, static_cast<std::size_t>(K + 1) * sizeof(int),
        cudaMemcpyDeviceToDevice, stream));

    sampler_spec_verify_kernel<<<1, 512, 0, stream>>>(
        ws.d_target_probs, d_draft_probs_opt, ws.d_draft_ids, ws.d_recent_ids,
        ws.d_out_tokens, K, vocab_size, is_greedy, params.seed, params.step_index);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
        ws.h_out_pin, ws.d_out_tokens, static_cast<std::size_t>(K + 2) * sizeof(int),
        cudaMemcpyDeviceToHost, stream));
    CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));

    const int n_emit = std::max(1, std::min(K + 1, ws.h_out_pin[0]));
    *h_out_num_emitted = n_emit;
    for (int i = 0; i < n_emit; ++i) {
        h_out_emitted[i] = ws.h_out_pin[1 + i];
    }
    return cudaSuccess;
}

}  // namespace qwen4::sampler
