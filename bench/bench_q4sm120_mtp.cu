#include "q4sm120_engine.cuh"
#include "q4sm120_mtp.cuh"
#include "qwen4_sm120/common.cuh"
#include "judge.cuh"
#include "qwen4_sm120/mtp_verify.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace qwen4::q4sm;
using namespace qwen4::q4sm_mtp;

struct HostMemInfo {
    double rss_mib = 0.0;
    double hwm_mib = 0.0;
};

HostMemInfo read_host_mem_info() {
    HostMemInfo info{};
#if defined(__linux__)
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            unsigned long kb = 0;
            std::sscanf(line.c_str() + 6, "%lu", &kb);
            info.rss_mib = static_cast<double>(kb) / 1024.0;
        } else if (line.rfind("VmHWM:", 0) == 0) {
            unsigned long kb = 0;
            std::sscanf(line.c_str() + 6, "%lu", &kb);
            info.hwm_mib = static_cast<double>(kb) / 1024.0;
        }
    }
#endif
    return info;
}

// Convert Q4sm120TensorView -> Nvfp4LinearView (zero copy)
Nvfp4LinearView to_nvfp4_view(const Q4sm120TensorView& tv) {
    Nvfp4LinearView v{};
    v.data         = static_cast<const std::uint8_t*>(tv.d_data);
    v.scales       = static_cast<const std::uint8_t*>(tv.d_scales);
    v.tensor_scale = tv.tensor_scale;
    v.wht_block    = static_cast<int>(tv.wht_block);
    return v;
}

// Convert Q4sm120LayerView -> Q4smMtpLayerDesc (decoupled from q4sm120_engine.cuh internals!)
Q4smMtpLayerDesc to_mtp_layer_desc(const Q4sm120LayerView& lv) {
    Q4smMtpLayerDesc d{};
    d.is_qsa = lv.is_qsa;

    d.hc_attn_norm        = static_cast<const float*>(lv.hc_attn_norm.d_data);
    d.hc_attn_down_inject = to_nvfp4_view(lv.hc_attn_down_inject);
    d.hc_attn_up          = to_nvfp4_view(lv.hc_attn_up);

    d.hc_ffn_norm         = static_cast<const float*>(lv.hc_ffn_norm.d_data);
    d.hc_ffn_down_inject  = to_nvfp4_view(lv.hc_ffn_down_inject);
    d.hc_ffn_up           = to_nvfp4_view(lv.hc_ffn_up);

    if (!lv.is_qsa) {
        d.gdn_in_proj_qkvz = to_nvfp4_view(lv.gdn_in_proj_qkvz);
        d.gdn_in_proj_ba   = static_cast<const __nv_bfloat16*>(lv.gdn_in_proj_ba.d_data);
        d.gdn_conv1d       = static_cast<const float*>(lv.gdn_conv1d.d_data);
        d.gdn_ssm_a        = static_cast<const float*>(lv.gdn_ssm_a.d_data);
        d.gdn_dt_bias      = static_cast<const float*>(lv.gdn_dt_bias.d_data);
        d.gdn_norm         = static_cast<const float*>(lv.gdn_norm.d_data);
        d.gdn_out_proj     = to_nvfp4_view(lv.gdn_out_proj);
    } else {
        d.qsa_q_proj = to_nvfp4_view(lv.qsa_q_proj);
        d.qsa_k_proj = to_nvfp4_view(lv.qsa_k_proj);
        d.qsa_v_proj = to_nvfp4_view(lv.qsa_v_proj);
        d.qsa_o_proj = to_nvfp4_view(lv.qsa_o_proj);
        d.qsa_q_norm = static_cast<const float*>(lv.qsa_q_norm.d_data);
        d.qsa_k_norm = static_cast<const float*>(lv.qsa_k_norm.d_data);
    }

    d.moe_router          = static_cast<const __nv_bfloat16*>(lv.moe_router.d_data);
    d.moe_shared_gate_inp = static_cast<const float*>(lv.moe_shared_gate_inp.d_data);
    d.moe_shared_gate     = to_nvfp4_view(lv.moe_shared_gate);
    d.moe_shared_up       = to_nvfp4_view(lv.moe_shared_up);
    d.moe_shared_down     = to_nvfp4_view(lv.moe_shared_down);
    d.moe_routed_gate     = lv.moe_routed_gate.as_hq_experts();
    d.moe_routed_up       = lv.moe_routed_up.as_hq_experts();
    d.moe_routed_down     = lv.moe_routed_down.as_hq_experts();
    return d;
}

// Deterministic [3, 8] expert routing with EXACT U unique experts in [8..24]
void make_topk_pattern_with_exact_unique(int target_u, std::uint32_t seed, int* ids_3x8, float* wts_3x8) {
    target_u = std::max(8, std::min(24, target_u));
    std::mt19937 rng(seed);
    std::vector<int> perm(256);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    // Token 0 gets perm[0..7]
    for (int k = 0; k < 8; ++k) ids_3x8[0 * 8 + k] = perm[k];

    // Extra unique experts to distribute across token 1 and token 2
    const int extra = target_u - 8;
    const int e1 = std::min(8, extra / 2 + (extra & 1));
    const int e2 = std::min(8, extra - e1);
    int next_new = 8;

    // Token 1: e1 new + (8 - e1) shared from token 0
    for (int k = 0; k < e1; ++k) ids_3x8[1 * 8 + k] = perm[next_new++];
    for (int k = e1; k < 8; ++k) ids_3x8[1 * 8 + k] = perm[k - e1];

    // Token 2: e2 new + (8 - e2) shared from perm[0..next_new-1]
    for (int k = 0; k < e2; ++k) ids_3x8[2 * 8 + k] = perm[next_new++];
    for (int k = e2; k < 8; ++k) ids_3x8[2 * 8 + k] = perm[(k - e2 + 2) % next_new];

    std::uniform_real_distribution<float> dist(0.15f, 1.0f);
    for (int t = 0; t < 3; ++t) {
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const float w = dist(rng);
            wts_3x8[t * 8 + k] = w;
            sum += w;
        }
        for (int k = 0; k < 8; ++k) wts_3x8[t * 8 + k] /= sum;
    }
}

__global__ void init_bf16_hash_kernel(__nv_bfloat16* dst, std::size_t n, float amp, std::uint64_t seed) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t str = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n; i += str) {
        std::uint64_t x = (i + 1ULL) * 0x9E3779B97F4A7C15ULL ^ seed;
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        const float u = static_cast<float>(x & 0xFFFFFFu) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
        dst[i] = __float2bfloat16_rn(u * amp);
    }
}

__global__ void init_f32_hash_kernel(float* dst, std::size_t n, float amp, float bias, std::uint64_t seed) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t str = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n; i += str) {
        std::uint64_t x = (i + 1ULL) * 0x9E3779B97F4A7C15ULL ^ seed;
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        const float u = static_cast<float>(x & 0xFFFFFFu) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
        dst[i] = u * amp + bias;
    }
}

__global__ void init_u8_hash_kernel(std::uint8_t* dst, std::size_t n, std::uint8_t mask, std::uint8_t or_val, std::uint64_t seed) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t str = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n; i += str) {
        std::uint64_t x = (i + 1ULL) * 0x9E3779B97F4A7C15ULL ^ seed;
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        dst[i] = static_cast<std::uint8_t>(((x >> 24) & mask) | or_val);
    }
}

__global__ void init_fp16_scales_kernel(std::uint16_t* dst, std::size_t n, float lo, float hi, std::uint64_t seed) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t str = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n; i += str) {
        std::uint64_t x = (i + 1ULL) * 0x9E3779B97F4A7C15ULL ^ seed;
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        const float u = static_cast<float>((x >> 16) & 0xFFFFu) * (1.0f / 65536.0f);
        dst[i] = __half_as_ushort(__float2half(lo + u * (hi - lo)));
    }
}

// 64 MiB L2 cold-flush helper
struct L2Flusher {
    std::uint32_t* buf = nullptr;
    std::size_t n_u32  = 16ULL * 1024ULL * 1024ULL;  // 64 MiB
    L2Flusher() { CUDA_CHECK(cudaMalloc(&buf, n_u32 * sizeof(std::uint32_t))); }
    ~L2Flusher() { if (buf) cudaFree(buf); }
    void flush(cudaStream_t s) const {
        CUDA_CHECK(cudaMemsetAsync(buf, 0x5A, n_u32 * sizeof(std::uint32_t), s));
    }
};

template <typename Fn>
double measure_cold_graph_ms(Fn fn, const L2Flusher& flusher, cudaStream_t stream, int warmup = 4, int reps = 20) {
    fn(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t g = nullptr;
    cudaGraphExec_t gx = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    fn(stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
    CUDA_CHECK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));

    for (int i = 0; i < warmup; ++i) {
        flusher.flush(stream);
        CUDA_CHECK(cudaGraphLaunch(gx, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> samples;
    samples.reserve(reps);
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < reps; ++i) {
        flusher.flush(stream);
        CUDA_CHECK(cudaEventRecord(e0, stream));
        CUDA_CHECK(cudaGraphLaunch(gx, stream));
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        samples.push_back(static_cast<double>(ms));
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaGraphExecDestroy(gx));
    CUDA_CHECK(cudaGraphDestroy(g));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

// =============================================================================
// Test 1: Zero-Copy Raw .q4sm120 NVFP4 T=3 GEMM vs 3x gemv_nvfp4_raw_bf16
// =============================================================================
bool run_test_1_nvfp4_raw_t3(const L2Flusher& flusher, cudaStream_t stream) {
    std::printf("\n================================================================================\n");
    std::printf("[Test 1] Zero-Copy Raw .q4sm120 NVFP4 T=3 GEMM vs 3x gemv_nvfp4_raw_bf16\n");
    std::printf("  Shapes: hc_down(260x8192), gdn_qkvz(12288x2048), qsa_q(8192x2048),\n");
    std::printf("          out_proj(2048x4096), lm_head(248320x2048) [WHT-0 & WHT-64]\n");
    std::printf("================================================================================\n");

    struct Shape { const char* name; int N; int K; int wht; };
    const Shape shapes[] = {
        {"hc_down",   260,    8192, 0},
        {"gdn_qkvz",  12288,  2048, 0},
        {"qsa_q",     8192,   2048, 64},
        {"out_proj",  2048,   4096, 0},
        {"lm_head",   248320, 2048, 0},
    };

    bool all_pass = true;
    for (const auto& s : shapes) {
        const std::size_t w_bytes  = static_cast<std::size_t>(s.N) * static_cast<std::size_t>(s.K / 2);
        const std::size_t sc_bytes = static_cast<std::size_t>(s.N) * static_cast<std::size_t>(s.K / 16);
        const float tscale         = 0.25f / std::sqrt(static_cast<float>(s.K));

        __nv_bfloat16* d_x = nullptr;
        std::uint8_t*  d_w = nullptr;
        std::uint8_t*  d_s = nullptr;
        __nv_bfloat16* d_y_ref = nullptr;
        __nv_bfloat16* d_y_t3  = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x,     3u * static_cast<std::size_t>(s.K) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_w,     w_bytes));
        CUDA_CHECK(cudaMalloc(&d_s,     sc_bytes));
        CUDA_CHECK(cudaMalloc(&d_y_ref, 3u * static_cast<std::size_t>(s.N) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y_t3,  3u * static_cast<std::size_t>(s.N) * sizeof(__nv_bfloat16)));

        init_bf16_hash_kernel<<<128, 256, 0, stream>>>(d_x, 3u * static_cast<std::size_t>(s.K), 0.75f, 0x1001ULL + s.N);
        init_u8_hash_kernel<<<256, 256, 0, stream>>>(d_w, w_bytes, 0xFFu, 0x00u, 0x2001ULL + s.N);
        // Valid positive E4M3 scales in [0x28..0x47] (0.125 .. 3.5)
        init_u8_hash_kernel<<<256, 256, 0, stream>>>(d_s, sc_bytes, 0x1Fu, 0x28u, 0x3001ULL + s.N);

        for (int t = 0; t < 3; ++t) {
            gemv_nvfp4_raw_bf16(
                d_x + static_cast<std::size_t>(t) * s.K, d_w, d_s, tscale,
                d_y_ref + static_cast<std::size_t>(t) * s.N, s.N, s.K, s.wht, stream);
        }
        gemm_nvfp4_raw_t3_bf16(d_x, d_w, d_s, tscale, d_y_t3, s.N, s.K, s.wht, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_ref(3u * s.N), h_got(3u * s.N);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_y_t3,  h_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<double> ref_d(h_ref.size());
        for (std::size_t i = 0; i < ref_d.size(); ++i) ref_d[i] = static_cast<double>(__bfloat162float(h_ref[i]));
        const auto acc = qwen4::judge::check_bf16_accuracy(h_got, ref_d, 0.99999, 0.02, 0.02);

        const double t1_ms = measure_cold_graph_ms([&](cudaStream_t st) {
            gemv_nvfp4_raw_bf16(d_x, d_w, d_s, tscale, d_y_ref, s.N, s.K, s.wht, st);
        }, flusher, stream);
        const double t3_ms = measure_cold_graph_ms([&](cudaStream_t st) {
            gemm_nvfp4_raw_t3_bf16(d_x, d_w, d_s, tscale, d_y_t3, s.N, s.K, s.wht, st);
        }, flusher, stream);
        const double w_gb = static_cast<double>(w_bytes + sc_bytes) * 1e-9;
        const double bw_t1 = w_gb / (t1_ms * 1e-3);
        const double bw_t3 = w_gb / (t3_ms * 1e-3);

        std::printf("  %-9s (%6dx%4d, WHT=%2d): cos=%.7f max_abs=%.6f [%s] | T=1: %6.3f ms (%5.1f GB/s) | T=3: %6.3f ms (%5.1f GB/s, %.2fx)\n",
                    s.name, s.N, s.K, s.wht, acc.cosine_similarity, acc.max_abs_err,
                    acc.pass ? "PASS" : "FAIL", t1_ms, bw_t1, t3_ms, bw_t3, t3_ms / t1_ms);
        all_pass = all_pass && acc.pass;

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_s));
        CUDA_CHECK(cudaFree(d_y_ref));
        CUDA_CHECK(cudaFree(d_y_t3));
    }
    return all_pass;
}

// =============================================================================
// Test 2: Deduplicated T=3 HQ2_G32 & HQ3_G32 MoE vs 3x T=1 Hadamard Decode MoE
// =============================================================================
__global__ void silu_mul_bf16_ref_kernel(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* out, int n) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (i < n) {
        const float gv = __bfloat162float(g[i]);
        const float uv = __bfloat162float(u[i]);
        out[i] = __float2bfloat16_rn((gv / (1.0f + __expf(-gv))) * uv);
    }
}

bool run_test_2_moe_t3_hq(const L2Flusher& flusher, cudaStream_t stream) {
    std::printf("\n================================================================================\n");
    std::printf("[Test 2] Deduplicated T=3 HQ2_G32 & HQ3_G32 MoE (WHT-64) vs 3x T=1 Reference\n");
    std::printf("  Verifies accuracy (cos >= 0.99999) + Cold-L2 speedup across U = 8, 14, 24\n");
    std::printf("================================================================================\n");

    constexpr int E = 256, H = 2048, I = 512, WHT = 64;
    bool all_pass = true;

    for (int mode = 0; mode < 2; ++mode) {
        const bool is_hq3 = (mode == 1);
        const std::uint32_t dtype = is_hq3 ? qwen4::fmt::Q4SM120_DTYPE_HQ3_G32 : qwen4::fmt::Q4SM120_DTYPE_HQ2_G32;
        const char* tag = is_hq3 ? "HQ3_G32 (3.5 bpw)" : "HQ2_G32 (2.5 bpw)";

        const std::size_t gu_dstride = static_cast<std::size_t>(I) * (H / 4u);
        const std::size_t gu_astride = is_hq3 ? static_cast<std::size_t>(I) * (H / 8u) : 0u;
        const std::size_t gu_sstride = static_cast<std::size_t>(I) * (H / 32u) * sizeof(std::uint16_t);
        const std::size_t dn_dstride = static_cast<std::size_t>(H) * (I / 4u);
        const std::size_t dn_astride = is_hq3 ? static_cast<std::size_t>(H) * (I / 8u) : 0u;
        const std::size_t dn_sstride = static_cast<std::size_t>(H) * (I / 32u) * sizeof(std::uint16_t);

        const std::size_t sh_gu_w = static_cast<std::size_t>(I) * (H / 2u);
        const std::size_t sh_gu_s = static_cast<std::size_t>(I) * (H / 16u);
        const std::size_t sh_dn_w = static_cast<std::size_t>(H) * (I / 2u);
        const std::size_t sh_dn_s = static_cast<std::size_t>(H) * (I / 16u);

        std::uint8_t *g_d = nullptr, *g_a = nullptr, *u_d = nullptr, *u_a = nullptr, *d_d = nullptr, *d_a = nullptr;
        std::uint16_t *g_s = nullptr, *u_s = nullptr, *d_s = nullptr;
        std::uint8_t *sg_w = nullptr, *sg_s = nullptr, *su_w = nullptr, *su_s = nullptr, *sd_w = nullptr, *sd_s = nullptr;
        CUDA_CHECK(cudaMalloc(&g_d, E * gu_dstride)); CUDA_CHECK(cudaMalloc(&g_s, E * gu_sstride));
        CUDA_CHECK(cudaMalloc(&u_d, E * gu_dstride)); CUDA_CHECK(cudaMalloc(&u_s, E * gu_sstride));
        CUDA_CHECK(cudaMalloc(&d_d, E * dn_dstride)); CUDA_CHECK(cudaMalloc(&d_s, E * dn_sstride));
        if (is_hq3) {
            CUDA_CHECK(cudaMalloc(&g_a, E * gu_astride));
            CUDA_CHECK(cudaMalloc(&u_a, E * gu_astride));
            CUDA_CHECK(cudaMalloc(&d_a, E * dn_astride));
        }
        CUDA_CHECK(cudaMalloc(&sg_w, sh_gu_w)); CUDA_CHECK(cudaMalloc(&sg_s, sh_gu_s));
        CUDA_CHECK(cudaMalloc(&su_w, sh_gu_w)); CUDA_CHECK(cudaMalloc(&su_s, sh_gu_s));
        CUDA_CHECK(cudaMalloc(&sd_w, sh_dn_w)); CUDA_CHECK(cudaMalloc(&sd_s, sh_dn_s));

        init_u8_hash_kernel<<<256, 256, 0, stream>>>(g_d, E * gu_dstride, 0xFFu, 0, 0x4100ULL + mode);
        init_u8_hash_kernel<<<256, 256, 0, stream>>>(u_d, E * gu_dstride, 0xFFu, 0, 0x4200ULL + mode);
        init_u8_hash_kernel<<<256, 256, 0, stream>>>(d_d, E * dn_dstride, 0xFFu, 0, 0x4300ULL + mode);
        init_fp16_scales_kernel<<<256, 256, 0, stream>>>(g_s, E * (gu_sstride / 2), 0.05f, 0.35f, 0x4400ULL + mode);
        init_fp16_scales_kernel<<<256, 256, 0, stream>>>(u_s, E * (gu_sstride / 2), 0.05f, 0.35f, 0x4500ULL + mode);
        init_fp16_scales_kernel<<<256, 256, 0, stream>>>(d_s, E * (dn_sstride / 2), 0.05f, 0.35f, 0x4600ULL + mode);
        if (is_hq3) {
            init_u8_hash_kernel<<<256, 256, 0, stream>>>(g_a, E * gu_astride, 0xFFu, 0, 0x4700ULL + mode);
            init_u8_hash_kernel<<<256, 256, 0, stream>>>(u_a, E * gu_astride, 0xFFu, 0, 0x4800ULL + mode);
            init_u8_hash_kernel<<<256, 256, 0, stream>>>(d_a, E * dn_astride, 0xFFu, 0, 0x4900ULL + mode);
        }
        init_u8_hash_kernel<<<128, 256, 0, stream>>>(sg_w, sh_gu_w, 0xFFu, 0, 0x4A00ULL);
        init_u8_hash_kernel<<<128, 256, 0, stream>>>(sg_s, sh_gu_s, 0x1Fu, 0x28u, 0x4B00ULL);
        init_u8_hash_kernel<<<128, 256, 0, stream>>>(su_w, sh_gu_w, 0xFFu, 0, 0x4C00ULL);
        init_u8_hash_kernel<<<128, 256, 0, stream>>>(su_s, sh_gu_s, 0x1Fu, 0x28u, 0x4D00ULL);
        init_u8_hash_kernel<<<128, 256, 0, stream>>>(sd_w, sh_dn_w, 0xFFu, 0, 0x4E00ULL);
        init_u8_hash_kernel<<<128, 256, 0, stream>>>(sd_s, sh_dn_s, 0x1Fu, 0x28u, 0x4F00ULL);

        HqExpertWeights gw{dtype, WHT, g_d, g_a, g_s, 0.08f, gu_dstride, gu_astride, gu_sstride};
        HqExpertWeights uw{dtype, WHT, u_d, u_a, u_s, 0.08f, gu_dstride, gu_astride, gu_sstride};
        HqExpertWeights dw{dtype, WHT, d_d, d_a, d_s, 0.10f, dn_dstride, dn_astride, dn_sstride};
        Nvfp4LinearView sh_g{sg_w, sg_s, 0.04f, 0};
        Nvfp4LinearView sh_u{su_w, su_s, 0.04f, 0};
        Nvfp4LinearView sh_d{sd_w, sd_s, 0.05f, 0};

        __nv_bfloat16 *d_x = nullptr, *d_y_ref = nullptr, *d_y_t3 = nullptr;
        __nv_bfloat16 *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_d = nullptr, *d_inter = nullptr;
        int* d_ids = nullptr;
        float *d_wts = nullptr, *d_sh_w = nullptr;
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x,     3u * H * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y_ref, 3u * H * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y_t3,  3u * H * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_g,  I * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_u,  I * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_d,  H * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_inter, 8u * I * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ids,   24u * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_wts,   24u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sh_w,  3u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ws,    moe_t3_hq_workspace_bytes(H, I)));

        init_bf16_hash_kernel<<<64, 256, 0, stream>>>(d_x, 3u * H, 0.7f, 0x5000ULL + mode);
        const float h_sh_w[3] = {0.35f, 0.42f, 0.28f};
        CUDA_CHECK(cudaMemcpyAsync(d_sh_w, h_sh_w, sizeof(h_sh_w), cudaMemcpyHostToDevice, stream));

        const int u_list[3] = {8, 14, 24};
        for (int U : u_list) {
            int h_ids[24];
            float h_wts[24];
            make_topk_pattern_with_exact_unique(U, 0x6000u + static_cast<std::uint32_t>(mode * 100 + U), h_ids, h_wts);
            CUDA_CHECK(cudaMemcpyAsync(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_wts, h_wts, sizeof(h_wts), cudaMemcpyHostToDevice, stream));

            // Reference: 3x T=1 Hadamard Decode MoE
            for (int t = 0; t < 3; ++t) {
                const __nv_bfloat16* xt = d_x + static_cast<std::size_t>(t) * H;
                gemv_nvfp4_raw_bf16(xt, sg_w, sg_s, sh_g.tensor_scale, d_sh_g, I, H, 0, stream);
                gemv_nvfp4_raw_bf16(xt, su_w, su_s, sh_u.tensor_scale, d_sh_u, I, H, 0, stream);
                silu_mul_bf16_ref_kernel<<<(I + 255) / 256, 256, 0, stream>>>(d_sh_g, d_sh_u, d_sh_g, I);
                gemv_nvfp4_raw_bf16(d_sh_g, sd_w, sd_s, sh_d.tensor_scale, d_sh_d, H, I, 0, stream);
                moe_decode_hq_gate_up_silu(xt, d_ids + t * 8, gw, uw, d_inter, 8, H, I, stream);
                moe_decode_hq_down_reduce(
                    d_inter, d_ids + t * 8, d_wts + t * 8, dw,
                    d_sh_d, d_sh_w + t, d_y_ref + static_cast<std::size_t>(t) * H, 8, H, I, stream);
            }

            // Ours: Deduplicated T=3 MoE
            moe_t3_hq_fused(
                d_x, d_ids, d_wts, d_sh_w, gw, uw, dw, sh_g, sh_u, sh_d,
                d_y_t3, nullptr, nullptr, d_ws, H, I, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> h_ref(3u * H), h_got(3u * H);
            CUDA_CHECK(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_y_t3,  h_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            std::vector<double> ref_d(h_ref.size());
            for (std::size_t i = 0; i < ref_d.size(); ++i) ref_d[i] = static_cast<double>(__bfloat162float(h_ref[i]));
            const auto acc = qwen4::judge::check_bf16_accuracy(h_got, ref_d, 0.99999, 0.02, 0.02);

            const double t1_ms = measure_cold_graph_ms([&](cudaStream_t st) {
                gemv_nvfp4_raw_bf16(d_x, sg_w, sg_s, sh_g.tensor_scale, d_sh_g, I, H, 0, st);
                gemv_nvfp4_raw_bf16(d_x, su_w, su_s, sh_u.tensor_scale, d_sh_u, I, H, 0, st);
                silu_mul_bf16_ref_kernel<<<(I + 255) / 256, 256, 0, st>>>(d_sh_g, d_sh_u, d_sh_g, I);
                gemv_nvfp4_raw_bf16(d_sh_g, sd_w, sd_s, sh_d.tensor_scale, d_sh_d, H, I, 0, st);
                moe_decode_hq_gate_up_silu(d_x, d_ids, gw, uw, d_inter, 8, H, I, st);
                moe_decode_hq_down_reduce(d_inter, d_ids, d_wts, dw, d_sh_d, d_sh_w, d_y_ref, 8, H, I, st);
            }, flusher, stream);
            const double t3_ms = measure_cold_graph_ms([&](cudaStream_t st) {
                moe_t3_hq_fused(
                    d_x, d_ids, d_wts, d_sh_w, gw, uw, dw, sh_g, sh_u, sh_d,
                    d_y_t3, nullptr, nullptr, d_ws, H, I, st);
            }, flusher, stream);

            std::printf("  %s U=%2d: cos=%.7f max_abs=%.6f [%s] | T=1: %6.3f ms | T=3: %6.3f ms (%.2fx of T=1, %.2fx tok/s)\n",
                        tag, U, acc.cosine_similarity, acc.max_abs_err, acc.pass ? "PASS" : "FAIL",
                        t1_ms, t3_ms, t3_ms / t1_ms, (3.0 * t1_ms) / t3_ms);
            all_pass = all_pass && acc.pass;
        }

        CUDA_CHECK(cudaFree(g_d)); CUDA_CHECK(cudaFree(g_s));
        CUDA_CHECK(cudaFree(u_d)); CUDA_CHECK(cudaFree(u_s));
        CUDA_CHECK(cudaFree(d_d)); CUDA_CHECK(cudaFree(d_s));
        if (is_hq3) { CUDA_CHECK(cudaFree(g_a)); CUDA_CHECK(cudaFree(u_a)); CUDA_CHECK(cudaFree(d_a)); }
        CUDA_CHECK(cudaFree(sg_w)); CUDA_CHECK(cudaFree(sg_s));
        CUDA_CHECK(cudaFree(su_w)); CUDA_CHECK(cudaFree(su_s));
        CUDA_CHECK(cudaFree(sd_w)); CUDA_CHECK(cudaFree(sd_s));
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y_ref)); CUDA_CHECK(cudaFree(d_y_t3));
        CUDA_CHECK(cudaFree(d_sh_g)); CUDA_CHECK(cudaFree(d_sh_u)); CUDA_CHECK(cudaFree(d_sh_d));
        CUDA_CHECK(cudaFree(d_inter)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
        CUDA_CHECK(cudaFree(d_sh_w)); CUDA_CHECK(cudaFree(d_ws));
    }
    return all_pass;
}

// =============================================================================
// Test 3: 30-Layer .q4sm120 GDN T=3 + 0-Bit-Diff Snapshot / Rewind / Replay
// =============================================================================
bool run_test_3_gdn30_rewind_0bit(const L2Flusher& flusher, cudaStream_t stream) {
    std::printf("\n================================================================================\n");
    std::printf("[Test 3] 30-Layer .q4sm120 GDN T=3 + 0-Bit-Diff Snapshot / Rewind / Replay\n");
    std::printf("  Checks exact bit-for-bit match across 15,728,640 GDN + 737,280 Conv floats!\n");
    std::printf("================================================================================\n");

    constexpr int kGdn = 30;
    const std::size_t gdn_floats  = static_cast<std::size_t>(kGdn) * 32u * 128u * 128u;
    const std::size_t conv_floats = static_cast<std::size_t>(kGdn) * 3u * 8192u;

    float *live_gdn = nullptr, *live_conv = nullptr, *snap_gdn = nullptr, *snap_conv = nullptr;
    float *ref_gdn  = nullptr, *ref_conv  = nullptr, *init_gdn = nullptr, *init_conv = nullptr;
    CUDA_CHECK(cudaMalloc(&live_gdn,  gdn_floats  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&live_conv, conv_floats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&snap_gdn,  gdn_floats  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&snap_conv, conv_floats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ref_gdn,   gdn_floats  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ref_conv,  conv_floats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&init_gdn,  gdn_floats  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&init_conv, conv_floats * sizeof(float)));

    void* tape_mem = nullptr;
    CUDA_CHECK(cudaMalloc(&tape_mem, q4sm_gdn_replay_tape_bytes(kGdn)));
    Q4smGdnReplayTape tape = q4sm_bind_gdn_replay_tape(tape_mem, kGdn);

    init_f32_hash_kernel<<<256, 256, 0, stream>>>(init_gdn,  gdn_floats,  0.15f, 0.0f, 0x7001ULL);
    init_f32_hash_kernel<<<128, 256, 0, stream>>>(init_conv, conv_floats, 0.25f, 0.0f, 0x7002ULL);
    init_bf16_hash_kernel<<<128, 256, 0, stream>>>(tape.q_tape,  static_cast<std::size_t>(kGdn) * 3u * 2048u, 0.6f, 0x7003ULL);
    init_bf16_hash_kernel<<<128, 256, 0, stream>>>(tape.k_tape,  static_cast<std::size_t>(kGdn) * 3u * 2048u, 0.6f, 0x7004ULL);
    init_bf16_hash_kernel<<<128, 256, 0, stream>>>(tape.v_tape,  static_cast<std::size_t>(kGdn) * 3u * 4096u, 0.6f, 0x7005ULL);
    init_bf16_hash_kernel<<<128, 256, 0, stream>>>(tape.raw_qkv, static_cast<std::size_t>(kGdn) * 3u * 8192u, 0.6f, 0x7006ULL);
    init_f32_hash_kernel<<<32, 256, 0, stream>>>(tape.g_tape,    static_cast<std::size_t>(kGdn) * 3u * 32u,   0.3f, -0.5f, 0x7007ULL);
    init_f32_hash_kernel<<<32, 256, 0, stream>>>(tape.beta_tape, static_cast<std::size_t>(kGdn) * 3u * 32u,   0.3f,  0.5f, 0x7008ULL);

    __nv_bfloat16* d_o_t3  = nullptr;
    __nv_bfloat16* d_o_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_o_t3,  3u * 4096u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o_ref, 3u * 4096u * sizeof(__nv_bfloat16)));

    // 3A. Verify single-layer T=3 fused GDN vs 3x gdn_decode_precomputed_gate!
    CUDA_CHECK(cudaMemcpyAsync(live_gdn, init_gdn, 32u * 128u * 128u * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ref_gdn,  init_gdn, 32u * 128u * 128u * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    for (int t = 0; t < 3; ++t) {
        qwen4::seq::gdn_decode_precomputed_gate(
            tape.q_tape + t * 2048, tape.k_tape + t * 2048, tape.v_tape + t * 4096,
            tape.g_tape + t * 32, tape.beta_tape + t * 32,
            ref_gdn, ref_gdn, d_o_ref + t * 4096,
            1, 16, 32, true, 0.0f, qwen4::seq::kGdnL2NormEps, stream);
    }
    q4sm_gdn_decode_tn_fused(
        tape.q_tape, tape.k_tape, tape.v_tape, tape.g_tape, tape.beta_tape,
        nullptr, nullptr, live_gdn, live_gdn, d_o_t3, 3, 1e-6f, qwen4::seq::kGdnL2NormEps, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> ho_ref(3u * 4096u), ho_got(3u * 4096u);
    CUDA_CHECK(cudaMemcpy(ho_ref.data(), d_o_ref, ho_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ho_got.data(), d_o_t3,  ho_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<double> ref_od(ho_ref.size());
    for (std::size_t i = 0; i < ref_od.size(); ++i) ref_od[i] = static_cast<double>(__bfloat162float(ho_ref[i]));
    const auto acc_gdn = qwen4::judge::check_bf16_accuracy(ho_got, ref_od, 0.999999, 0.005, 0.005);

    const double gdn_t1_ms = measure_cold_graph_ms([&](cudaStream_t st) {
        q4sm_gdn_decode_tn_fused(tape.q_tape, tape.k_tape, tape.v_tape, tape.g_tape, tape.beta_tape,
                                 nullptr, nullptr, live_gdn, live_gdn, d_o_t3, 1, 1e-6f, qwen4::seq::kGdnL2NormEps, st);
    }, flusher, stream);
    const double gdn_t3_ms = measure_cold_graph_ms([&](cudaStream_t st) {
        q4sm_gdn_decode_tn_fused(tape.q_tape, tape.k_tape, tape.v_tape, tape.g_tape, tape.beta_tape,
                                 nullptr, nullptr, live_gdn, live_gdn, d_o_t3, 3, 1e-6f, qwen4::seq::kGdnL2NormEps, st);
    }, flusher, stream);
    std::printf("  GDN T=3 vs 3x gdn_decode_precomputed_gate: cos=%.7f max_abs=%.6f [%s] | T=1: %.3f ms | T=3: %.3f ms (%.2fx)\n",
                acc_gdn.cosine_similarity, acc_gdn.max_abs_err, acc_gdn.pass ? "PASS" : "FAIL",
                gdn_t1_ms, gdn_t3_ms, gdn_t3_ms / gdn_t1_ms);

    // 3B. 30-Layer 0-Bit-Diff Snapshot + Speculative T=3 + Rewind & Replay for n_acc = 0, 1, 2
    Q4smGdnStateBank30 bank{live_gdn, live_conv, snap_gdn, snap_conv, kGdn};
    std::vector<std::uint32_t> h_live_g(gdn_floats), h_ref_g(gdn_floats);
    std::vector<std::uint32_t> h_live_c(conv_floats), h_ref_c(conv_floats);
    std::vector<float> h_init_c(conv_floats);
    std::vector<__nv_bfloat16> h_raw_qkv(static_cast<std::size_t>(kGdn) * 3u * 8192u);
    CUDA_CHECK(cudaMemcpy(h_init_c.data(), init_conv, conv_floats * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_raw_qkv.data(), tape.raw_qkv, h_raw_qkv.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    bool rewind_ok = acc_gdn.pass;
    for (int n_acc = 0; n_acc <= 2; ++n_acc) {
        // Initialize live and ref identically
        CUDA_CHECK(cudaMemcpyAsync(live_gdn,  init_gdn,  gdn_floats  * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(live_conv, init_conv, conv_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ref_gdn,   init_gdn,  gdn_floats  * sizeof(float), cudaMemcpyDeviceToDevice, stream));

        // 1) Snapshot 30L bank
        q4sm_gdn_bank_snapshot(bank, stream);
        // 2) Corrupt live state with full T=3 speculative execution across all 30 layers
        for (int l = 0; l < kGdn; ++l) {
            q4sm_gdn_decode_tn_fused(
                tape.q_tape + l * 3u * 2048u, tape.k_tape + l * 3u * 2048u, tape.v_tape + l * 3u * 4096u,
                tape.g_tape + l * 3u * 32u, tape.beta_tape + l * 3u * 32u,
                nullptr, nullptr,
                live_gdn + l * 32u * 128u * 128u, live_gdn + l * 32u * 128u * 128u,
                nullptr, 3, 1e-6f, qwen4::seq::kGdnL2NormEps, stream);
        }
        CUDA_CHECK(cudaMemsetAsync(live_conv, 0x33, conv_floats * sizeof(float), stream));

        // 3) Rewind & replay exact n_acc accepted tokens
        q4sm_gdn_bank_rewind_and_replay_accepted(bank, tape, n_acc, stream);

        // 4) Reference: exact n_acc sequential T=1 steps on ref_gdn
        for (int l = 0; l < kGdn; ++l) {
            for (int t = 0; t < n_acc; ++t) {
                q4sm_gdn_decode_tn_fused(
                    tape.q_tape + (l * 3u + t) * 2048u, tape.k_tape + (l * 3u + t) * 2048u,
                    tape.v_tape + (l * 3u + t) * 4096u, tape.g_tape + (l * 3u + t) * 32u,
                    tape.beta_tape + (l * 3u + t) * 32u,
                    nullptr, nullptr,
                    ref_gdn + l * 32u * 128u * 128u, ref_gdn + l * 32u * 128u * 128u,
                    nullptr, 1, 1e-6f, qwen4::seq::kGdnL2NormEps, stream);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaMemcpy(h_live_g.data(), live_gdn,  gdn_floats  * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ref_g.data(),  ref_gdn,   gdn_floats  * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_live_c.data(), live_conv, conv_floats * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));

        // Reference conv shift on host
        std::vector<float> h_ref_cf = h_init_c;
        for (int l = 0; l < kGdn; ++l) {
            const std::size_t off = static_cast<std::size_t>(l) * 3u * 8192u;
            for (int ch = 0; ch < 8192; ++ch) {
                float s0 = h_ref_cf[off + 0u * 8192u + ch];
                float s1 = h_ref_cf[off + 1u * 8192u + ch];
                float s2 = h_ref_cf[off + 2u * 8192u + ch];
                for (int t = 0; t < n_acc; ++t) {
                    const float x = __bfloat162float(h_raw_qkv[(l * 3u + t) * 8192u + ch]);
                    s0 = s1; s1 = s2; s2 = x;
                }
                h_ref_cf[off + 0u * 8192u + ch] = s0;
                h_ref_cf[off + 1u * 8192u + ch] = s1;
                h_ref_cf[off + 2u * 8192u + ch] = s2;
            }
        }
        std::memcpy(h_ref_c.data(), h_ref_cf.data(), conv_floats * sizeof(std::uint32_t));

        std::size_t gdn_bit_diffs = 0, conv_bit_diffs = 0;
        for (std::size_t i = 0; i < gdn_floats; ++i)  if (h_live_g[i] != h_ref_g[i]) ++gdn_bit_diffs;
        for (std::size_t i = 0; i < conv_floats; ++i) if (h_live_c[i] != h_ref_c[i]) ++conv_bit_diffs;
        const bool pass = (gdn_bit_diffs == 0 && conv_bit_diffs == 0);
        rewind_ok = rewind_ok && pass;
        std::printf("  30L Rewind+Replay (n_acc=%d): GDN bit_diffs=%zu / %zu | Conv bit_diffs=%zu / %zu [%s]\n",
                    n_acc, gdn_bit_diffs, gdn_floats, conv_bit_diffs, conv_floats, pass ? "PASS (0-BIT-DIFF!)" : "FAIL");
    }

    const double snap_ms = measure_cold_graph_ms([&](cudaStream_t st) { q4sm_gdn_bank_snapshot(bank, st); }, flusher, stream);
    const double rew1_ms = measure_cold_graph_ms([&](cudaStream_t st) {
        q4sm_gdn_bank_rewind_and_replay_accepted(bank, tape, 1, st);
    }, flusher, stream);
    const double rew2_ms = measure_cold_graph_ms([&](cudaStream_t st) {
        q4sm_gdn_bank_rewind_and_replay_accepted(bank, tape, 2, st);
    }, flusher, stream);
    std::printf("  30L Bank Timings (62.81 MiB FP32): Snapshot=%.3f ms | Replay(1)=%.3f ms | Replay(2)=%.3f ms\n",
                snap_ms, rew1_ms, rew2_ms);

    CUDA_CHECK(cudaFree(live_gdn)); CUDA_CHECK(cudaFree(live_conv));
    CUDA_CHECK(cudaFree(snap_gdn)); CUDA_CHECK(cudaFree(snap_conv));
    CUDA_CHECK(cudaFree(ref_gdn));  CUDA_CHECK(cudaFree(ref_conv));
    CUDA_CHECK(cudaFree(init_gdn)); CUDA_CHECK(cudaFree(init_conv));
    CUDA_CHECK(cudaFree(tape_mem)); CUDA_CHECK(cudaFree(d_o_t3)); CUDA_CHECK(cudaFree(d_o_ref));
    return rewind_ok;
}

// =============================================================================
// Test 4: REAL 4-Layer Dev Pack ($QWEN4_MODEL_DIR/qwen4_4l_dev.q4sm120)
//         T=3 Verify vs 3x Sequential T=1 Equivalence + Real-Weight Rewind!
// =============================================================================
bool run_test_4_real_4l_dev_pack(const std::string& dev_pack_path, cudaStream_t stream) {
    std::printf("\n================================================================================\n");
    std::printf("[Test 4] REAL 4-Layer .q4sm120 Dev Pack T=3 vs 3x T=1 Equivalence\n");
    std::printf("  File: %s\n", dev_pack_path.c_str());
    std::printf("================================================================================\n");

    Q4sm120Model model;
    if (!model.load_from_file(dev_pack_path)) {
        std::printf("  [ERROR] Failed to load %s\n", dev_pack_path.c_str());
        return false;
    }
    const int L = static_cast<int>(model.layers.size());
    std::vector<Q4smMtpLayerDesc> mtp_layers(L);
    int num_gdn = 0, num_qsa = 0;
    std::vector<int> gdn_idx(L, -1), qsa_idx(L, -1);
    for (int l = 0; l < L; ++l) {
        mtp_layers[l] = to_mtp_layer_desc(model.layers[l]);
        if (!model.layers[l].is_qsa) gdn_idx[l] = num_gdn++;
        else                         qsa_idx[l] = num_qsa++;
    }

    constexpr int kMaxSeq = 64;
    constexpr int kPos0   = 8;  // pre-populate 8 KV positions so QSA causal mask is non-trivial!

    Q4sm120Runtime rt_ref, rt_t3;
    rt_ref.allocate(model, 4, kMaxSeq);
    rt_t3.allocate(model,  4, kMaxSeq);

    // Initialize identical non-zero prior GDN/Conv/QSA KV states in both runtimes
    const std::size_t gdn_n  = static_cast<std::size_t>(num_gdn) * 32u * 128u * 128u;
    const std::size_t conv_n = static_cast<std::size_t>(num_gdn) * 3u * 8192u;
    const std::size_t kv_n   = static_cast<std::size_t>(num_qsa) * kMaxSeq * 512u;
    if (gdn_n > 0) {
        init_f32_hash_kernel<<<128, 256, 0, stream>>>(rt_ref.gdn_states, gdn_n, 0.05f, 0.0f, 0x8101ULL);
        init_f32_hash_kernel<<<64, 256, 0, stream>>>(rt_ref.gdn_conv_states, conv_n, 0.2f, 0.0f, 0x8102ULL);
        CUDA_CHECK(cudaMemcpyAsync(rt_t3.gdn_states, rt_ref.gdn_states, gdn_n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(rt_t3.gdn_conv_states, rt_ref.gdn_conv_states, conv_n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    if (kv_n > 0) {
        init_bf16_hash_kernel<<<128, 256, 0, stream>>>(rt_ref.qsa_k_cache, kv_n, 0.3f, 0x8103ULL);
        init_bf16_hash_kernel<<<128, 256, 0, stream>>>(rt_ref.qsa_v_cache, kv_n, 0.3f, 0x8104ULL);
        CUDA_CHECK(cudaMemcpyAsync(rt_t3.qsa_k_cache, rt_ref.qsa_k_cache, kv_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(rt_t3.qsa_v_cache, rt_ref.qsa_v_cache, kv_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }

    __nv_bfloat16 *d_R_in = nullptr, *d_R_ref = nullptr, *d_R_t3 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_R_in,  3u * 8192u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_R_ref, 3u * 8192u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_R_t3,  3u * 8192u * sizeof(__nv_bfloat16)));
    init_bf16_hash_kernel<<<64, 256, 0, stream>>>(d_R_in, 3u * 8192u, 0.5f, 0x8200ULL);
    CUDA_CHECK(cudaMemcpyAsync(d_R_ref, d_R_in, 3u * 8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_R_t3,  d_R_in, 3u * 8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));

    // Allocate T=3 verify scratch + snapshot bank
    void* sc_raw = nullptr;
    CUDA_CHECK(cudaMalloc(&sc_raw, q4sm_verify_t3_scratch_bytes(num_gdn)));
    CUDA_CHECK(cudaMemsetAsync(sc_raw, 0, q4sm_verify_t3_scratch_bytes(num_gdn), stream));
    Q4smVerifyT3Scratch sc = q4sm_bind_verify_t3_scratch(sc_raw, num_gdn);

    float *snap_g = nullptr, *snap_c = nullptr;
    CUDA_CHECK(cudaMalloc(&snap_g, std::max<std::size_t>(1, gdn_n) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&snap_c, std::max<std::size_t>(1, conv_n) * sizeof(float)));
    Q4smGdnStateBank30 bank{rt_t3.gdn_states, rt_t3.gdn_conv_states, snap_g, snap_c, num_gdn};
    q4sm_gdn_bank_snapshot(bank, stream);

    // 1) Reference: 3x sequential T=1 Q4sm120Engine forward_layers
    Q4sm120Engine eng_ref{&model, &rt_ref};
    for (int t = 0; t < 3; ++t) {
        eng_ref.forward_layers(d_R_ref + static_cast<std::size_t>(t) * 8192u, 1, kPos0 + t, stream);
    }

    // 2) Ours: 1x T=3 Verify pass across all L real layers (LIVE router, NO override!)
    const std::size_t kv_stride = static_cast<std::size_t>(kMaxSeq) * 512u;
    for (int l = 0; l < L; ++l) {
        float* gs = (!mtp_layers[l].is_qsa) ? (rt_t3.gdn_states + static_cast<std::size_t>(gdn_idx[l]) * 32u * 128u * 128u) : nullptr;
        float* gc = (!mtp_layers[l].is_qsa) ? (rt_t3.gdn_conv_states + static_cast<std::size_t>(gdn_idx[l]) * 3u * 8192u) : nullptr;
        __nv_bfloat16* qk = mtp_layers[l].is_qsa ? (rt_t3.qsa_k_cache + static_cast<std::size_t>(qsa_idx[l]) * kv_stride) : nullptr;
        __nv_bfloat16* qv = mtp_layers[l].is_qsa ? (rt_t3.qsa_v_cache + static_cast<std::size_t>(qsa_idx[l]) * kv_stride) : nullptr;
        q4sm_layer_verify_t3_step(
            d_R_t3, mtp_layers[l], gs, gc, qk, qv,
            kPos0, gdn_idx[l], sc, model.header.rms_norm_eps, model.header.rope_theta,
            nullptr, nullptr, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_ref(3u * 8192u), h_got(3u * 8192u);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_R_ref, h_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_R_t3,  h_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<double> ref_d(h_ref.size());
    for (std::size_t i = 0; i < ref_d.size(); ++i) ref_d[i] = static_cast<double>(__bfloat162float(h_ref[i]));
    const auto acc_R = qwen4::judge::check_bf16_accuracy(h_got, ref_d, 0.9999, 0.05, 0.05);

    std::printf("  Real %dL (%d GDN + %d QSA) R_out [3, 4, 2048] T=3 vs 3x T=1: cos=%.7f max_abs=%.6f [%s]\n",
                L, num_gdn, num_qsa, acc_R.cosine_similarity, acc_R.max_abs_err, acc_R.pass ? "PASS" : "FAIL");

    // Also check real LM Head logits if present in dev pack!
    bool lm_ok = true;
    if (model.lm_head.valid()) {
        constexpr int kVocab = 248320;
        __nv_bfloat16 *d_l_ref = nullptr, *d_l_t3 = nullptr, *d_x_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_l_ref, 3u * kVocab * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_l_t3,  3u * kVocab * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_x_out, 3u * 2048u  * sizeof(__nv_bfloat16)));
        for (int t = 0; t < 3; ++t) {
            eng_ref.forward_lm_head(d_R_ref + static_cast<std::size_t>(t) * 8192u,
                                    d_l_ref + static_cast<std::size_t>(t) * kVocab, stream);
        }
        if (model.output_hc_norm.valid() && model.output_hc_down.valid() && model.output_hc_up.valid()) {
            q4sm_output_hc_tn(
                d_R_t3, static_cast<const float*>(model.output_hc_norm.d_data),
                to_nvfp4_view(model.output_hc_down), to_nvfp4_view(model.output_hc_up),
                d_x_out, sc, 3, model.header.rms_norm_eps, stream);
        } else {
            for (int t = 0; t < 3; ++t) {
                CUDA_CHECK(cudaMemcpyAsync(d_x_out + t * 2048, d_R_t3 + t * 8192, 2048u * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, stream));
            }
        }
        const Nvfp4LinearView lm = to_nvfp4_view(model.lm_head);
        gemm_nvfp4_raw_t3_bf16(d_x_out, lm.data, lm.scales, lm.tensor_scale, d_l_t3, kVocab, 2048, lm.wht_block, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> hl_ref(3u * kVocab), hl_got(3u * kVocab);
        CUDA_CHECK(cudaMemcpy(hl_ref.data(), d_l_ref, hl_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hl_got.data(), d_l_t3,  hl_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<double> lref_d(hl_ref.size());
        for (std::size_t i = 0; i < lref_d.size(); ++i) lref_d[i] = static_cast<double>(__bfloat162float(hl_ref[i]));
        const auto acc_L = qwen4::judge::check_bf16_accuracy(hl_got, lref_d, 0.9998, 0.15, 0.15);
        int top1_match = 0;
        for (int t = 0; t < 3; ++t) {
            int arg_r = 0, arg_g = 0;
            float vr = -1e30f, vg = -1e30f;
            for (int v = 0; v < kVocab; ++v) {
                const float fr = __bfloat162float(hl_ref[t * kVocab + v]);
                const float fg = __bfloat162float(hl_got[t * kVocab + v]);
                if (fr > vr) { vr = fr; arg_r = v; }
                if (fg > vg) { vg = fg; arg_g = v; }
            }
            if (arg_r == arg_g) ++top1_match;
        }
        const bool lm_pass = acc_L.pass && (top1_match == 3);
        std::printf("  Real LM Head [3, 248320] Logits T=3 vs 3x T=1: cos=%.7f max_abs=%.6f Top-1=%d/3 [%s]\n",
                    acc_L.cosine_similarity, acc_L.max_abs_err, top1_match, lm_pass ? "PASS" : "FAIL");
        lm_ok = lm_pass;
        CUDA_CHECK(cudaFree(d_l_ref)); CUDA_CHECK(cudaFree(d_l_t3)); CUDA_CHECK(cudaFree(d_x_out));
    }

    // Verify Real-Weight 3-layer GDN rewind (n_acc = 1):
    //   (A) Exact 0-bit-diff self-consistency vs clean T=1 replay on real qwen4_4l_dev activations
    //   (B) Tight cross-engine parity vs Q4sm120Engine 1x T=1 across all 3 real GDN layers
    bool rew_real_ok = true;
    if (num_gdn > 0) {
        // Rewind rt_t3 to n_acc=1 from snapshot + replay tape
        q4sm_gdn_bank_rewind_and_replay_accepted(bank, sc.replay_tape, 1, stream);

        // (A) Exact 0-bit-diff check against 1x T=1 q4sm_gdn_decode_tn_fused from identical snapshot
        float* chk_g = nullptr;
        CUDA_CHECK(cudaMalloc(&chk_g, gdn_n * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(chk_g, snap_g, gdn_n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        for (int gi = 0; gi < num_gdn; ++gi) {
            q4sm_gdn_decode_tn_fused(
                sc.replay_tape.q_tape + static_cast<std::size_t>(gi) * 3u * 2048u,
                sc.replay_tape.k_tape + static_cast<std::size_t>(gi) * 3u * 2048u,
                sc.replay_tape.v_tape + static_cast<std::size_t>(gi) * 3u * 4096u,
                sc.replay_tape.g_tape + static_cast<std::size_t>(gi) * 3u * 32u,
                sc.replay_tape.beta_tape + static_cast<std::size_t>(gi) * 3u * 32u,
                nullptr, nullptr,
                chk_g + static_cast<std::size_t>(gi) * 32u * 128u * 128u,
                chk_g + static_cast<std::size_t>(gi) * 32u * 128u * 128u,
                nullptr, 1, model.header.rms_norm_eps, qwen4::seq::kGdnL2NormEps, stream);
        }

        // (B) Reset rt_ref to snapshot, run exactly 1x T=1 step on token 0 in Q4sm120Engine
        CUDA_CHECK(cudaMemcpyAsync(rt_ref.gdn_states, snap_g, gdn_n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(rt_ref.gdn_conv_states, snap_c, conv_n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_R_ref, d_R_in, 8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        eng_ref.forward_layers(d_R_ref, 1, kPos0, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::uint32_t> hb_got(gdn_n), hb_chk(gdn_n);
        CUDA_CHECK(cudaMemcpy(hb_got.data(), rt_t3.gdn_states, gdn_n * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hb_chk.data(), chk_g,            gdn_n * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
        std::size_t real_gdn_bit_diffs = 0;
        for (std::size_t i = 0; i < gdn_n; ++i) if (hb_got[i] != hb_chk[i]) ++real_gdn_bit_diffs;
        CUDA_CHECK(cudaFree(chk_g));

        std::vector<float> hg_ref(gdn_n), hg_got(gdn_n), hc_ref(conv_n), hc_got(conv_n);
        CUDA_CHECK(cudaMemcpy(hg_ref.data(), rt_ref.gdn_states, gdn_n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hg_got.data(), rt_t3.gdn_states,  gdn_n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hc_ref.data(), rt_ref.gdn_conv_states, conv_n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hc_got.data(), rt_t3.gdn_conv_states,  conv_n * sizeof(float), cudaMemcpyDeviceToHost));

        double max_gd = 0.0, max_cd = 0.0;
        double dot_g = 0.0, ng_r = 0.0, ng_g = 0.0;
        double dot_c = 0.0, nc_r = 0.0, nc_g = 0.0;
        for (std::size_t i = 0; i < gdn_n; ++i) {
            const double a = hg_ref[i], b = hg_got[i];
            max_gd = std::max(max_gd, std::fabs(a - b));
            dot_g += a * b; ng_r += a * a; ng_g += b * b;
        }
        for (std::size_t i = 0; i < conv_n; ++i) {
            const double a = hc_ref[i], b = hc_got[i];
            max_cd = std::max(max_cd, std::fabs(a - b));
            dot_c += a * b; nc_r += a * a; nc_g += b * b;
        }
        const double cos_g = dot_g / (std::sqrt(ng_r * ng_g) + 1e-30);
        const double cos_c = dot_c / (std::sqrt(nc_r * nc_g) + 1e-30);
        rew_real_ok = (real_gdn_bit_diffs == 0) && (cos_g >= 0.99999) && (cos_c >= 0.9999);
        std::printf("  Real 3-GDN-Layer Rewind(n_acc=1): bit_diffs=%zu/%zu | vs T=1 gdn_cos=%.7f (max=%.2e) conv_cos=%.7f (max=%.2e) [%s]\n",
                    real_gdn_bit_diffs, gdn_n, cos_g, max_gd, cos_c, max_cd,
                    rew_real_ok ? "PASS" : "FAIL");
    }

    CUDA_CHECK(cudaFree(d_R_in)); CUDA_CHECK(cudaFree(d_R_ref)); CUDA_CHECK(cudaFree(d_R_t3));
    CUDA_CHECK(cudaFree(sc_raw)); CUDA_CHECK(cudaFree(snap_g));  CUDA_CHECK(cudaFree(snap_c));
    return acc_R.pass && lm_ok && rew_real_ok;
}

// =============================================================================
// Test 5: Full 40-Layer .q4sm120 (mixed HQ3/HQ2, 12.36 GiB) E2E Adaptive MTP
// =============================================================================
bool run_test_5_40l_q4sm120_mtp(cudaStream_t stream) {
    using namespace qwen4::mtp;

    constexpr int kL      = 40;
    constexpr int kVocab  = 248320;
    constexpr int kDepth  = 512;
    constexpr int kMaxSeq = 640;

    std::printf("\n================================================================================\n");
    std::printf("[Test 5] FULL 40-Layer .q4sm120 (mixed HQ3/HQ2, 12.36 GiB) E2E Adaptive MTP\n");
    std::printf("  Real CUDA Graphs: 40L T=1 Base vs 40L T=3 Verify + 1L Draft + 30L Rewind\n");
    std::printf("================================================================================\n");

    const auto t0 = std::chrono::steady_clock::now();
    Q4sm120Model model;
    // mode=1 => mixed HQ3/HQ2 (8 edge layers HQ3 3.5 bpw, 32 mid layers HQ2 gate/up + HQ3 down = 12.36 GiB)
    if (!model.init_synthetic_40l(kL, /*policy_mode=*/1, /*wht_block=*/64)) {
        std::printf("  [ERROR] Failed to allocate 40L synthetic .q4sm120 model\n");
        return false;
    }

    std::vector<Q4smMtpLayerDesc> mtp_layers(kL);
    std::vector<int> gdn_idx(kL, -1), qsa_idx(kL, -1);
    int num_gdn = 0, num_qsa = 0;
    for (int l = 0; l < kL; ++l) {
        mtp_layers[l] = to_mtp_layer_desc(model.layers[l]);
        if (!model.layers[l].is_qsa) gdn_idx[l] = num_gdn++;
        else                         qsa_idx[l] = num_qsa++;
    }

    Q4sm120Runtime rt;
    rt.allocate(model, /*max_tok=*/1, kMaxSeq);
    Q4sm120Engine eng_t1{&model, &rt};

    // Allocate T=3 scratch + 30L snapshot bank + R/logits buffers
    void* sc_raw = nullptr;
    CUDA_CHECK(cudaMalloc(&sc_raw, q4sm_verify_t3_scratch_bytes(num_gdn)));
    CUDA_CHECK(cudaMemsetAsync(sc_raw, 0, q4sm_verify_t3_scratch_bytes(num_gdn), stream));
    Q4smVerifyT3Scratch sc = q4sm_bind_verify_t3_scratch(sc_raw, num_gdn);

    const std::size_t gdn_floats  = static_cast<std::size_t>(num_gdn) * 32u * 128u * 128u;
    const std::size_t conv_floats = static_cast<std::size_t>(num_gdn) * 3u * 8192u;
    float *snap_g = nullptr, *snap_c = nullptr;
    CUDA_CHECK(cudaMalloc(&snap_g, gdn_floats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&snap_c, conv_floats * sizeof(float)));
    Q4smGdnStateBank30 bank{rt.gdn_states, rt.gdn_conv_states, snap_g, snap_c, num_gdn};

    __nv_bfloat16 *d_R_t1 = nullptr, *d_R_t3 = nullptr, *d_lm_x3 = nullptr, *d_logits3 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_R_t1,    8192u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_R_t3,    3u * 8192u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_lm_x3,   3u * 2048u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_logits3, 3u * kVocab * sizeof(__nv_bfloat16)));
    init_bf16_hash_kernel<<<64, 256, 0, stream>>>(d_R_t1, 8192u, 0.5f, 0x9001ULL);
    init_bf16_hash_kernel<<<64, 256, 0, stream>>>(d_R_t3, 3u * 8192u, 0.5f, 0x9002ULL);

    // 4 Prompt Scenarios (Board #51 exact specs!)
    struct ScenarioSpec {
        const char* name;
        double alpha;
        int unique_experts;
    };
    const ScenarioSpec scenarios[4] = {
        {"Code/JSON",         0.80, 14},
        {"English Prose",     0.70, 16},
        {"Mixed CN/EN/Code",  0.55, 19},
        {"High-Entropy Math", 0.35, 22},
    };

    int* d_scen_ids = nullptr;
    float* d_scen_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scen_ids, 4u * kL * 24u * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_scen_wts, 4u * kL * 24u * sizeof(float)));
    {
        std::vector<int> h_ids(4u * kL * 24u);
        std::vector<float> h_wts(4u * kL * 24u);
        for (int s = 0; s < 4; ++s) {
            for (int l = 0; l < kL; ++l) {
                const std::size_t off = (static_cast<std::size_t>(s) * kL + l) * 24u;
                make_topk_pattern_with_exact_unique(
                    scenarios[s].unique_experts,
                    20268500u + static_cast<std::uint32_t>(s * 1000 + l * 13),
                    h_ids.data() + off, h_wts.data() + off);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_scen_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_scen_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto t1 = std::chrono::steady_clock::now();

    std::size_t free_vram = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    const double vram_used_gib = static_cast<double>(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
    const HostMemInfo mem_mounted = read_host_mem_info();
    std::printf("  [40L Mount — %.2f s] GPU VRAM Used=%.2f / %.2f GiB | Host VmRSS=%.1f MiB (HWM=%.1f MiB)\n",
                std::chrono::duration<double>(t1 - t0).count(),
                vram_used_gib, static_cast<double>(total_vram) / (1024.0 * 1024.0 * 1024.0),
                mem_mounted.rss_mib, mem_mounted.hwm_mib);

    const Nvfp4LinearView lm_view = to_nvfp4_view(model.lm_head);
    const Nvfp4LinearView ohc_dn  = to_nvfp4_view(model.output_hc_down);
    const Nvfp4LinearView ohc_up  = to_nvfp4_view(model.output_hc_up);
    const float* ohc_norm = static_cast<const float*>(model.output_hc_norm.d_data);
    const float rms_eps   = model.header.rms_norm_eps;
    const float theta     = model.header.rope_theta;
    const std::size_t kv_stride = static_cast<std::size_t>(kMaxSeq) * 512u;

    auto launch_40l_t1 = [&](cudaStream_t st) {
        eng_t1.forward_layers(d_R_t1, 1, kDepth, st);
        eng_t1.forward_lm_head(d_R_t1, d_logits3, st);
    };

    auto launch_1l_draft = [&](cudaStream_t st) {
        // 1L MTP Draft Head (Layer 3 QSA + MoE + Output HC + Shared NVFP4 LM Head!)
        eng_t1.forward_layer(3, d_R_t1, 1, kDepth, 0, qsa_idx[3], st);
        eng_t1.forward_lm_head(d_R_t1, d_logits3, st);
    };

    auto launch_40l_t3 = [&](int sc_idx, cudaStream_t st) {
        for (int l = 0; l < kL; ++l) {
            float* gs = (!mtp_layers[l].is_qsa) ? (rt.gdn_states + static_cast<std::size_t>(gdn_idx[l]) * 32u * 128u * 128u) : nullptr;
            float* gc = (!mtp_layers[l].is_qsa) ? (rt.gdn_conv_states + static_cast<std::size_t>(gdn_idx[l]) * 3u * 8192u) : nullptr;
            __nv_bfloat16* qk = mtp_layers[l].is_qsa ? (rt.qsa_k_cache + static_cast<std::size_t>(qsa_idx[l]) * kv_stride) : nullptr;
            __nv_bfloat16* qv = mtp_layers[l].is_qsa ? (rt.qsa_v_cache + static_cast<std::size_t>(qsa_idx[l]) * kv_stride) : nullptr;
            const std::size_t off = (static_cast<std::size_t>(sc_idx) * kL + l) * 24u;
            q4sm_layer_verify_t3_step(
                d_R_t3, mtp_layers[l], gs, gc, qk, qv,
                kDepth, gdn_idx[l], sc, rms_eps, theta,
                d_scen_ids + off, d_scen_wts + off, st);
        }
        q4sm_output_hc_tn(d_R_t3, ohc_norm, ohc_dn, ohc_up, d_lm_x3, sc, 3, rms_eps, st);
        gemm_nvfp4_raw_t3_bf16(d_lm_x3, lm_view.data, lm_view.scales, lm_view.tensor_scale,
                               d_logits3, kVocab, 2048, lm_view.wht_block, st);
    };

    auto capture_graph = [&](auto fn, cudaGraph_t& g, cudaGraphExec_t& gx) {
        fn(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        fn(stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
    };

    cudaGraph_t g_t1 = nullptr, g_draft = nullptr, g_snap = nullptr, g_rew1 = nullptr, g_rew2 = nullptr;
    cudaGraphExec_t gx_t1 = nullptr, gx_draft = nullptr, gx_snap = nullptr, gx_rew1 = nullptr, gx_rew2 = nullptr;
    cudaGraph_t g_t3[4] = {};
    cudaGraphExec_t gx_t3[4] = {};

    capture_graph(launch_40l_t1, g_t1, gx_t1);
    capture_graph(launch_1l_draft, g_draft, gx_draft);
    capture_graph([&](cudaStream_t st) { q4sm_gdn_bank_snapshot(bank, st); }, g_snap, gx_snap);
    // Warm up replay tape once via T=3 before capturing rewind+replay graphs
    launch_40l_t3(0, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    capture_graph([&](cudaStream_t st) {
        q4sm_gdn_bank_rewind_and_replay_accepted(bank, sc.replay_tape, 1, st);
    }, g_rew1, gx_rew1);
    capture_graph([&](cudaStream_t st) {
        q4sm_gdn_bank_rewind_and_replay_accepted(bank, sc.replay_tape, 2, st);
    }, g_rew2, gx_rew2);
    for (int s = 0; s < 4; ++s) {
        capture_graph([&](cudaStream_t st) { launch_40l_t3(s, st); }, g_t3[s], gx_t3[s]);
    }

    auto time_graph_ms = [&](cudaGraphExec_t gx, int warmup, int reps) -> double {
        for (int i = 0; i < warmup; ++i) CUDA_CHECK(cudaGraphLaunch(gx, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < reps; ++i) CUDA_CHECK(cudaGraphLaunch(gx, stream));
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        return static_cast<double>(ms) / static_cast<double>(reps);
    };

    const double t1_ms    = time_graph_ms(gx_t1,    6, 48);
    const double t1_toks  = 1000.0 / t1_ms;
    const double draft_ms = time_graph_ms(gx_draft, 6, 48);
    const double snap_ms  = time_graph_ms(gx_snap,  6, 48);
    const double rew1_ms  = time_graph_ms(gx_rew1,  6, 48);
    const double rew2_ms  = time_graph_ms(gx_rew2,  6, 48);
    double t3_ms[4] = {};
    for (int s = 0; s < 4; ++s) t3_ms[s] = time_graph_ms(gx_t3[s], 4, 36);

    std::printf("\n  [Measured 40L .q4sm120 Component Latencies at d=%d — Real CUDA Graphs on RTX 5060 Ti]\n", kDepth);
    std::printf("    40L Standard T=1 Decode          : %.3f ms/tok (%.2f tok/s)\n", t1_ms, t1_toks);
    std::printf("    1L MTP Draft (QSA+MoE+LMHead)    : %.3f ms/draft\n", draft_ms);
    std::printf("    30L GDN+Conv Snapshot (62.81 MiB): %.3f ms\n", snap_ms);
    std::printf("    30L Rewind + Replay(1) / (2)     : %.3f ms / %.3f ms\n", rew1_ms, rew2_ms);
    for (int s = 0; s < 4; ++s) {
        std::printf("    40L T=3 Verify (U=%2d, %-17s): %.3f ms (%.2fx of T=1 for 3.0x tokens!)\n",
                    scenarios[s].unique_experts, scenarios[s].name, t3_ms[s], t3_ms[s] / t1_ms);
    }

    // Real End-to-End 256-Token GPU Trace across all 4 Distributions!
    std::printf("\n  +-----------------------------------------------------------------------------------------------------+\n");
    std::printf("  | REAL 40-Layer .q4sm120 MTP Verification Benchmark (d=%d, 256+ tok/dist, RTX 5060 Ti, 0 cuBLAS)     |\n", kDepth);
    std::printf("  +-------------------+-------+----+------------+-------------+-------------+--------+------------------+\n");
    std::printf("  | Distribution      | alpha |  U | T=1 Base   | Forced K=2  | Adaptive K  | Gain   | Mode / Overhead  |\n");
    std::printf("  +-------------------+-------+----+------------+-------------+-------------+--------+------------------+\n");

    auto run_real_trace = [&](int sc_idx, bool use_adaptive, int target_tokens,
                              double& out_toks, double& out_k2_frac) {
        const double alpha = scenarios[sc_idx].alpha;
        std::mt19937 rng(20268550u + static_cast<std::uint32_t>(sc_idx * 97));
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        AdaptiveMtpController::Config cfg;
        cfg.probe_interval = 256;
        AdaptiveMtpController ctrl(cfg);

        if (use_adaptive) {
            int warm_tok = 0;
            while (warm_tok < 48) {
                if (ctrl.next_k() == 2) {
                    int acc_d = 0;
                    if (u01(rng) < alpha) { ++acc_d; if (u01(rng) < alpha) ++acc_d; }
                    ctrl.observe_k2_round(acc_d);
                    warm_tok += (1 + acc_d);
                } else {
                    ctrl.observe_k0_step();
                    warm_tok += 1;
                }
            }
        }

        struct StepPlan { int mode_k; int acc_drafts; };
        std::vector<StepPlan> plan;
        int produced = 0, k2_tokens = 0;
        while (produced < target_tokens) {
            const int k = use_adaptive ? ctrl.next_k() : 2;
            if (k == 2) {
                int acc_d = 0;
                if (u01(rng) < alpha) { ++acc_d; if (u01(rng) < alpha) ++acc_d; }
                if (use_adaptive) ctrl.observe_k2_round(acc_d);
                plan.push_back({2, acc_d});
                produced += (1 + acc_d);
                k2_tokens += (1 + acc_d);
            } else {
                ctrl.observe_k0_step();
                plan.push_back({0, 0});
                produced += 1;
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (const auto& st : plan) {
            if (st.mode_k == 2) {
                CUDA_CHECK(cudaGraphLaunch(gx_snap, stream));
                CUDA_CHECK(cudaGraphLaunch(gx_draft, stream));
                CUDA_CHECK(cudaGraphLaunch(gx_draft, stream));
                CUDA_CHECK(cudaGraphLaunch(gx_t3[sc_idx], stream));
                if (st.acc_drafts == 0)      CUDA_CHECK(cudaGraphLaunch(gx_rew1, stream));
                else if (st.acc_drafts == 1) CUDA_CHECK(cudaGraphLaunch(gx_rew2, stream));
            } else {
                CUDA_CHECK(cudaGraphLaunch(gx_t1, stream));
            }
        }
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, e0, e1));
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));

        out_toks    = (static_cast<double>(produced) * 1000.0) / static_cast<double>(total_ms);
        out_k2_frac = 100.0 * static_cast<double>(k2_tokens) / static_cast<double>(produced);
    };

    bool adaptive_ok = true;
    for (int s = 0; s < 4; ++s) {
        double forced_toks = 0.0, adapt_toks = 0.0;
        double fk2 = 0.0, ak2 = 0.0;
        run_real_trace(s, false, 256, forced_toks, fk2);
        run_real_trace(s, true,  256, adapt_toks,  ak2);

        const double gain = adapt_toks / t1_toks;
        char mode_buf[64];
        if (s == 3) {
            const double ovhd_pct = 100.0 * (1.0 - adapt_toks / t1_toks);
            std::snprintf(mode_buf, sizeof(mode_buf), "K=0 (%+.2f%% ovhd)", ovhd_pct);
            if (ovhd_pct > 1.0) adaptive_ok = false;
        } else {
            std::snprintf(mode_buf, sizeof(mode_buf), "%s (%.0f%% K2)",
                          (ak2 >= 50.0) ? "K=2" : "K=0", ak2);
        }
        std::printf("  | %-17s |  %.2f | %2d | %6.2f t/s |  %6.2f t/s |  %6.2f t/s | %5.2fx | %-16s |\n",
                    scenarios[s].name, scenarios[s].alpha, scenarios[s].unique_experts,
                    t1_toks, forced_toks, adapt_toks, gain, mode_buf);
    }
    std::printf("  +-------------------+-------+----+------------+-------------+-------------+--------+------------------+\n");

    // Regime Switch Sanity Test (Code 0.80 -> Math 0.35 -> Code 0.85)
    {
        AdaptiveMtpController::Config cfg;
        cfg.probe_interval = 32;
        AdaptiveMtpController ctrl(cfg);
        std::mt19937 rng(20269999u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        auto sim_phase = [&](double a, int steps) {
            int k2 = 0, k0 = 0;
            for (int i = 0; i < steps; ++i) {
                if (ctrl.next_k() == 2) {
                    ++k2;
                    int acc_d = 0;
                    if (u01(rng) < a) { ++acc_d; if (u01(rng) < a) ++acc_d; }
                    ctrl.observe_k2_round(acc_d);
                } else {
                    ++k0;
                    ctrl.observe_k0_step();
                }
            }
            return std::make_pair(k2, k0);
        };
        auto p1 = sim_phase(0.80, 40);  const int k1 = ctrl.active_k();
        auto p2 = sim_phase(0.35, 160); const int k2 = ctrl.active_k();
        auto p3 = sim_phase(0.85, 120); const int k3 = ctrl.active_k();
        const bool sw_ok = (k1 == 2 && k2 == 0 && k3 == 2);
        adaptive_ok = adaptive_ok && sw_ok;
        std::printf("  [Regime Switch] Code(K=%d, %d/%d) -> Math(K=%d, %d/%d) -> Code(K=%d, %d/%d) [%s]\n",
                    k1, p1.first, p1.second, k2, p2.first, p2.second, k3, p3.first, p3.second,
                    sw_ok ? "PASS" : "FAIL");
    }

    const HostMemInfo mem_end = read_host_mem_info();
    std::printf("  [Safety Check] GPU VRAM=%.2f GiB (<= 14.5 GiB) | Host VmRSS=%.1f MiB / HWM=%.1f MiB (<= 300 MiB)\n",
                vram_used_gib, mem_end.rss_mib, mem_end.hwm_mib);

    for (int s = 0; s < 4; ++s) {
        CUDA_CHECK(cudaGraphExecDestroy(gx_t3[s]));
        CUDA_CHECK(cudaGraphDestroy(g_t3[s]));
    }
    CUDA_CHECK(cudaGraphExecDestroy(gx_rew2));  CUDA_CHECK(cudaGraphDestroy(g_rew2));
    CUDA_CHECK(cudaGraphExecDestroy(gx_rew1));  CUDA_CHECK(cudaGraphDestroy(g_rew1));
    CUDA_CHECK(cudaGraphExecDestroy(gx_snap));  CUDA_CHECK(cudaGraphDestroy(g_snap));
    CUDA_CHECK(cudaGraphExecDestroy(gx_draft)); CUDA_CHECK(cudaGraphDestroy(g_draft));
    CUDA_CHECK(cudaGraphExecDestroy(gx_t1));    CUDA_CHECK(cudaGraphDestroy(g_t1));

    CUDA_CHECK(cudaFree(sc_raw)); CUDA_CHECK(cudaFree(snap_g)); CUDA_CHECK(cudaFree(snap_c));
    CUDA_CHECK(cudaFree(d_R_t1)); CUDA_CHECK(cudaFree(d_R_t3)); CUDA_CHECK(cudaFree(d_lm_x3));
    CUDA_CHECK(cudaFree(d_logits3)); CUDA_CHECK(cudaFree(d_scen_ids)); CUDA_CHECK(cudaFree(d_scen_wts));

    return adaptive_ok && (vram_used_gib <= 14.5) && (mem_end.hwm_mib <= 300.0);
}

}  // namespace

int main(int argc, char** argv) {
    bool run_unit = true;
    bool run_40l  = true;
    const char* env_model_dir = std::getenv("QWEN4_MODEL_DIR");
    std::string dev_pack = (env_model_dir && env_model_dir[0] != '\0')
        ? (std::string(env_model_dir) + "/qwen4_4l_dev.q4sm120")
        : std::string("./models/qwen4_4l_dev.q4sm120");
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--unit-only") run_40l = false;
        else if (arg == "--40l-only") run_unit = false;
        else if (arg == "--dev-pack" && i + 1 < argc) dev_pack = argv[++i];
    }

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("================================================================================\n");
    std::printf("qwen4-sm120 | .q4sm120 Real T=3 (K=2) Adaptive MTP Verification Suite\n");
    std::printf("  GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM) | Zero cuBLAS / Zero Spills\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("================================================================================\n");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    bool ok = true;
    if (run_unit) {
        {
            L2Flusher flusher;
            ok = run_test_1_nvfp4_raw_t3(flusher, stream) && ok;
            ok = run_test_2_moe_t3_hq(flusher, stream) && ok;
            ok = run_test_3_gdn30_rewind_0bit(flusher, stream) && ok;
        }
        ok = run_test_4_real_4l_dev_pack(dev_pack, stream) && ok;
    }
    if (run_40l) {
        ok = run_test_5_40l_q4sm120_mtp(stream) && ok;
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\n[OVERALL VERDICT] %s\n", ok ? "ALL TESTS PASSED!" : "FAILED!");
    return ok ? 0 : 1;
}
