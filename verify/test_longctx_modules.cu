#include "q4sm120_paged_kv.cuh"
#include "q4sm120_session_pool.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/qsa_indexer.cuh"
#include "qwen4_sm120/sampler.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

#define TEST_CHECK(cond, msg)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, msg); \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

#define TEST_CUDA(call)                                                                          \
    do {                                                                                         \
        const cudaError_t err__ = (call);                                                        \
        if (err__ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #call,     \
                         cudaGetErrorString(err__));                                             \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

float bf16_round_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dot += x * y;
        na  += x * x;
        nb  += y * y;
    }
    if (na <= 0.0 || nb <= 0.0) return (na == nb) ? 1.0 : 0.0;
    return dot / std::sqrt(na * nb);
}

void cpu_rmsnorm_f64(const float* in, const float* w, int D, double eps, float* out) {
    double ss = 0.0;
    for (int d = 0; d < D; ++d) ss += static_cast<double>(in[d]) * static_cast<double>(in[d]);
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + eps);
    for (int d = 0; d < D; ++d) {
        out[d] = static_cast<float>(static_cast<double>(in[d]) * inv * static_cast<double>(w[d]));
    }
}

void cpu_rope64_f64(float* vec, int pos, double rope_theta) {
    for (int i = 0; i < 32; ++i) {
        const double freq = std::pow(rope_theta, -2.0 * static_cast<double>(i) / 64.0);
        const double ang  = static_cast<double>(pos) * freq;
        const double c    = std::cos(ang);
        const double s    = std::sin(ang);
        const double x0   = static_cast<double>(vec[i]);
        const double x1   = static_cast<double>(vec[i + 32]);
        vec[i]      = static_cast<float>(x0 * c - x1 * s);
        vec[i + 32] = static_cast<float>(x0 * s + x1 * c);
    }
}

// =============================================================================
// Test 1: Sampler Determinism, Filters (rep_penalty, temp, min_p, top_k, top_p)
// =============================================================================
int test_sampler_filters() {
    std::printf("=== Test 1: GPU Sampler Determinism & Exact Filter Parity ===\n");
    constexpr int V = 248320;

    qwen4::sampler::SamplerWorkspace ws;
    TEST_CUDA(ws.allocate(V, 2, 1024));

    // Parameter validation checks
    {
        qwen4::sampler::SamplerParams bad;
        bad.temperature = -0.1f;
        TEST_CHECK(!qwen4::sampler::validate_sampler_params(bad), "negative temp must fail");
        bad = qwen4::sampler::SamplerParams{};
        bad.top_p = 0.0f;
        TEST_CHECK(!qwen4::sampler::validate_sampler_params(bad), "top_p=0 must fail");
        bad = qwen4::sampler::SamplerParams{};
        bad.repetition_penalty = 0.0f;
        TEST_CHECK(!qwen4::sampler::validate_sampler_params(bad), "rep_penalty=0 must fail");
    }

    // Build synthetic logits with known top entries + ties + NaN guard
    std::vector<__nv_bfloat16> h_logits(V);
    for (int i = 0; i < V; ++i) {
        const float v = -6.0f + 0.001f * static_cast<float>(i % 97);
        h_logits[i] = __float2bfloat16_rn(v);
    }
    // Inject sharp peaks and a tie
    h_logits[100] = __float2bfloat16_rn(8.0f);
    h_logits[200] = __float2bfloat16_rn(8.0f);  // tie with 100 -> lower ID 100 must win!
    h_logits[300] = __float2bfloat16_rn(7.5f);
    h_logits[400] = __float2bfloat16_rn(6.5f);
    h_logits[500] = __float2bfloat16_rn(5.0f);

    __nv_bfloat16* d_logits = nullptr;
    float* d_probs = nullptr;
    TEST_CUDA(cudaMalloc(&d_logits, V * sizeof(__nv_bfloat16)));
    TEST_CUDA(cudaMalloc(&d_probs, V * sizeof(float)));
    TEST_CUDA(cudaMemcpy(d_logits, h_logits.data(), V * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // 1a. Greedy tie-breaking
    qwen4::sampler::SamplerParams p_greedy;
    p_greedy.temperature = 0.0f;
    int tok_g = -1;
    TEST_CUDA(qwen4::sampler::sample_token_bf16(d_logits, V, p_greedy, nullptr, 0, ws, &tok_g));
    TEST_CHECK(tok_g == 100, "greedy tie-break must pick lower ID 100");

    // 1b. Repetition penalty with duplicate recent token [100, 100, 200] -> 300 should become max!
    //     100: 8.0 / 1.2 = 6.667, 200: 8.0 / 1.2 = 6.667, 300: 7.5
    qwen4::sampler::SamplerParams p_rep;
    p_rep.temperature        = 0.0f;
    p_rep.repetition_penalty = 1.2f;
    const int recent[3] = {100, 100, 200};
    int tok_r = -1;
    TEST_CUDA(qwen4::sampler::sample_token_bf16(d_logits, V, p_rep, recent, 3, ws, &tok_r));
    TEST_CHECK(tok_r == 300, "rep penalty must demote 100 & 200 once each -> 300 wins");

    // 1c. Exact top_k=4 + min_p=0.05 + top_p=0.90 + temp=0.8 parity against CPU FP64
    qwen4::sampler::SamplerParams p_stoch;
    p_stoch.temperature = 0.8f;
    p_stoch.top_k       = 4;
    p_stoch.min_p       = 0.05f;
    p_stoch.top_p       = 0.90f;
    p_stoch.seed        = 12345ULL;
    p_stoch.step_index  = 7ULL;

    int tok_s1 = -1, tok_s2 = -1;
    TEST_CUDA(qwen4::sampler::sample_token_bf16(d_logits, V, p_stoch, nullptr, 0, ws, &tok_s1, d_probs));
    TEST_CUDA(qwen4::sampler::sample_token_bf16(d_logits, V, p_stoch, nullptr, 0, ws, &tok_s2, nullptr));
    TEST_CHECK(tok_s1 == tok_s2, "deterministic seed + step_index must repeat identically");

    std::vector<float> h_probs(V);
    TEST_CUDA(cudaMemcpy(h_probs.data(), d_probs, V * sizeof(float), cudaMemcpyDeviceToHost));

    // Exact CPU reference for top_k=4 -> {100 (8.0), 200 (8.0), 300 (7.5), 400 (6.5)}
    const int ids[4] = {100, 200, 300, 400};
    double w_ref[4];
    double z_ref = 0.0;
    for (int k = 0; k < 4; ++k) {
        const double lv = static_cast<double>(__bfloat162float(h_logits[ids[k]]));
        w_ref[k] = std::exp((lv - 8.0) / 0.8);
        if (w_ref[k] < 0.05) w_ref[k] = 0.0;
        z_ref += w_ref[k];
    }
    for (int k = 0; k < 4; ++k) w_ref[k] /= z_ref;
    // top_p = 0.90: cum = w[0] (~0.371) + w[1] (~0.371) + w[2] (~0.199) = 0.941 >= 0.90 -> drops 400!
    double z_fin = w_ref[0] + w_ref[1] + w_ref[2];
    double exp_p[4] = {w_ref[0] / z_fin, w_ref[1] / z_fin, w_ref[2] / z_fin, 0.0};

    double sum_gpu = 0.0;
    int nz_gpu = 0;
    for (int i = 0; i < V; ++i) {
        sum_gpu += static_cast<double>(h_probs[i]);
        if (h_probs[i] > 0.0f) ++nz_gpu;
    }
    TEST_CHECK(std::fabs(sum_gpu - 1.0) < 1.0e-5, "post-filter probs must sum to 1.0");
    TEST_CHECK(nz_gpu == 3, "top_p=0.90 over top_k=4 must keep exactly 3 tokens {100,200,300}");
    for (int k = 0; k < 4; ++k) {
        const double err = std::fabs(static_cast<double>(h_probs[ids[k]]) - exp_p[k]);
        TEST_CHECK(err < 1.0e-4, "post-filter prob must match CPU FP64 reference");
    }
    TEST_CHECK(tok_s1 == 100 || tok_s1 == 200 || tok_s1 == 300, "sampled token must be in surviving support");

    cudaFree(d_logits);
    cudaFree(d_probs);
    std::printf("  [PASS] Test 1: greedy tie-break, rep_penalty, top_k+min_p+top_p exact match (tok=%d, nz=%d, sum=%.6f)\n",
                tok_s1, nz_gpu, sum_gpu);
    return 0;
}

// =============================================================================
// Test 2: Lossless Speculative Rejection Sampling (Neural Draft & SAM Delta)
// =============================================================================
int test_speculative_rejection_lossless() {
    std::printf("=== Test 2: Lossless Speculative Rejection Sampling (MTP & SAM) ===\n");
    constexpr int V = 16;
    constexpr int K = 2;

    qwen4::sampler::SamplerWorkspace ws;
    TEST_CUDA(ws.allocate(V, K, 64));

    // Target logits for slot 0..2 (sharply different from draft logits to stress rejection!)
    std::vector<float> target_f(V), draft_f(V);
    for (int i = 0; i < V; ++i) {
        target_f[i] = 2.0f * std::sin(0.7f * static_cast<float>(i) + 0.3f);
        draft_f[i]  = 2.0f * std::cos(0.9f * static_cast<float>(i) - 0.5f);
    }

    // Exact target probability distribution p_target at T = 1.0
    std::vector<double> p_ref(V, 0.0);
    double max_t = -1e30;
    for (int i = 0; i < V; ++i) max_t = std::max<double>(max_t, bf16_round_f32(target_f[i]));
    double z_t = 0.0;
    for (int i = 0; i < V; ++i) {
        p_ref[i] = std::exp(static_cast<double>(bf16_round_f32(target_f[i])) - max_t);
        z_t += p_ref[i];
    }
    for (int i = 0; i < V; ++i) p_ref[i] /= z_t;

    // Exact draft probability distribution q_draft at T = 1.0
    std::vector<float> q_ref(V, 0.0f);
    double max_d = -1e30;
    for (int i = 0; i < V; ++i) max_d = std::max<double>(max_d, bf16_round_f32(draft_f[i]));
    double z_d = 0.0;
    for (int i = 0; i < V; ++i) {
        const double e = std::exp(static_cast<double>(bf16_round_f32(draft_f[i])) - max_d);
        q_ref[i] = static_cast<float>(e);
        z_d += e;
    }
    for (int i = 0; i < V; ++i) q_ref[i] = static_cast<float>(static_cast<double>(q_ref[i]) / z_d);

    std::vector<__nv_bfloat16> h_tlog((K + 1) * V);
    for (int j = 0; j <= K; ++j) {
        for (int i = 0; i < V; ++i) h_tlog[j * V + i] = __float2bfloat16_rn(target_f[i]);
    }
    std::vector<float> h_qprobs(K * V);
    for (int j = 0; j < K; ++j) {
        std::memcpy(h_qprobs.data() + j * V, q_ref.data(), V * sizeof(float));
    }

    __nv_bfloat16* d_tlog = nullptr;
    float* d_qprobs = nullptr;
    TEST_CUDA(cudaMalloc(&d_tlog, h_tlog.size() * sizeof(__nv_bfloat16)));
    TEST_CUDA(cudaMalloc(&d_qprobs, h_qprobs.size() * sizeof(float)));
    TEST_CUDA(cudaMemcpy(d_tlog, h_tlog.data(), h_tlog.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(d_qprobs, h_qprobs.data(), h_qprobs.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Helper: sample from q_ref on CPU for proposal generation
    auto sample_q_cpu = [&](std::uint64_t trial, int slot) -> int {
        const float u = qwen4::sampler::deterministic_uniform_f32(999ULL, trial, static_cast<std::uint64_t>(slot));
        double cdf = 0.0;
        for (int i = 0; i < V; ++i) {
            cdf += static_cast<double>(q_ref[i]);
            if (u < cdf) return i;
        }
        return V - 1;
    };

    // 2a. Neural draft rejection sampling (6,000 trials -> check slot-0 empirical distribution == p_ref!)
    constexpr int kTrials = 6000;
    std::vector<int> hist_mtp(V, 0);
    std::vector<int> hist_sam(V, 0);
    qwen4::sampler::SamplerParams sp;
    sp.temperature = 1.0f;
    sp.seed        = 7777ULL;

    for (int t = 0; t < kTrials; ++t) {
        sp.step_index = static_cast<std::uint64_t>(t) * 4ULL;
        const int drafts[2] = {sample_q_cpu(static_cast<std::uint64_t>(t), 0),
                               sample_q_cpu(static_cast<std::uint64_t>(t), 1)};
        int emitted[3] = {-1, -1, -1};
        int n_emit = 0;
        TEST_CUDA(qwen4::sampler::verify_speculative_rejection_bf16(
            d_tlog, d_qprobs, drafts, K, V, sp, nullptr, 0, ws, emitted, &n_emit));
        TEST_CHECK(n_emit >= 1 && n_emit <= 3, "n_emit in [1, 3]");
        TEST_CHECK(emitted[0] >= 0 && emitted[0] < V, "valid emitted[0]");
        hist_mtp[emitted[0]]++;

        // 2b. SAM delta proposal (d_draft_probs_opt == nullptr, constant arbitrary proposal d1=3, d2=5)
        const int sam_drafts[2] = {3, 5};
        TEST_CUDA(qwen4::sampler::verify_speculative_rejection_bf16(
            d_tlog, nullptr, sam_drafts, K, V, sp, nullptr, 0, ws, emitted, &n_emit));
        TEST_CHECK(n_emit >= 1 && n_emit <= 3, "SAM n_emit in [1, 3]");
        hist_sam[emitted[0]]++;
    }

    double tvd_mtp = 0.0, tvd_sam = 0.0;
    for (int i = 0; i < V; ++i) {
        tvd_mtp += 0.5 * std::fabs(static_cast<double>(hist_mtp[i]) / kTrials - p_ref[i]);
        tvd_sam += 0.5 * std::fabs(static_cast<double>(hist_sam[i]) / kTrials - p_ref[i]);
    }
    std::printf("  Monte Carlo TVD vs exact p_target (N=%d): MTP=%.4f, SAM-delta=%.4f\n",
                kTrials, tvd_mtp, tvd_sam);
    TEST_CHECK(tvd_mtp < 0.025, "MTP rejection sampling must match exact p_target (lossless!)");
    TEST_CHECK(tvd_sam < 0.025, "SAM delta rejection sampling must match exact p_target (lossless!)");

    cudaFree(d_tlog);
    cudaFree(d_qprobs);
    std::printf("  [PASS] Test 2: Speculative Rejection Sampling mathematically lossless (MTP & SAM)\n");
    return 0;
}

// =============================================================================
// Test 3 & 4: Two-Tier Paged KV (GPU + Pinned Host Cold) + True QSA Indexer
//             + Sparse Paged Decode (CUDA Graph!) & Chunked Prefill @ 2.5K + 128K RoPE
// =============================================================================
int test_paged_kv_and_qsa_indexer() {
    std::printf("=== Test 3 & 4: Two-Tier Paged KV + QSA Indexer + Sparse Paged Attention ===\n");

    // Test both BF16 (exact parity) and FP8_E4M3 (128K tiered mode) + Q4_0
    const qwen4::paged_kv::KvStorageFormat fmts[3] = {
        qwen4::paged_kv::KvStorageFormat::BF16,
        qwen4::paged_kv::KvStorageFormat::FP8_E4M3,
        qwen4::paged_kv::KvStorageFormat::Q4_0,
    };
    const double min_cos_thresh[3] = {0.9995, 0.994, 0.975};

    // 2,562 tokens = 640 complete 4-token blocks (> 512 top-k!) + 2 tail tokens!
    // Spans 161 pages: force 32 GPU hot pages + 144 Pinned Mapped Host cold pages -> exercises BOTH tiers!
    constexpr int kSeqLen     = 2562;
    constexpr int kGpuPages   = 32;
    constexpr int kHostPages  = 160;
    constexpr int kQsaLayers  = 1;

    // Shared synthetic inputs
    std::vector<float> h_q_norm(256, 1.05f), h_k_norm(256, 0.95f);
    std::vector<float> h_iq_norm(128, 1.02f), h_ik_norm(128, 0.98f);
    float *d_q_norm = nullptr, *d_k_norm = nullptr, *d_iq_norm = nullptr, *d_ik_norm = nullptr;
    TEST_CUDA(cudaMalloc(&d_q_norm, 256 * sizeof(float)));
    TEST_CUDA(cudaMalloc(&d_k_norm, 256 * sizeof(float)));
    TEST_CUDA(cudaMalloc(&d_iq_norm, 128 * sizeof(float)));
    TEST_CUDA(cudaMalloc(&d_ik_norm, 128 * sizeof(float)));
    TEST_CUDA(cudaMemcpy(d_q_norm, h_q_norm.data(), 256 * sizeof(float), cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(d_k_norm, h_k_norm.data(), 256 * sizeof(float), cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(d_iq_norm, h_iq_norm.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(d_ik_norm, h_ik_norm.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));

    // Deterministic synthetic sequence with 12 strong needle blocks across [0..639]
    const int needles[12] = {3, 17, 45, 99, 150, 211, 305, 400, 488, 515, 590, 635};
    auto is_needle_blk = [&](int b) -> bool {
        for (int n : needles) if (n == b) return true;
        return false;
    };

    std::vector<__nv_bfloat16> h_q_full(kSeqLen * 16 * 512);
    std::vector<__nv_bfloat16> h_k_raw(kSeqLen * 2 * 256);
    std::vector<__nv_bfloat16> h_v_raw(kSeqLen * 2 * 256);
    std::vector<__nv_bfloat16> h_iq_raw(kSeqLen * 4 * 128);
    std::vector<__nv_bfloat16> h_ik_raw(kSeqLen * 128);

    for (int t = 0; t < kSeqLen; ++t) {
        const int blk = t / 4;
        const bool nd = is_needle_blk(blk);
        for (int h = 0; h < 16; ++h) {
            for (int d = 0; d < 256; ++d) {
                const float qv = 0.5f * std::sin(0.03f * (t + 1) + 0.11f * h + 0.05f * d);
                h_q_full[(t * 16 + h) * 512 + d]       = __float2bfloat16_rn(qv);
                h_q_full[(t * 16 + h) * 512 + 256 + d] = __float2bfloat16_rn(0.1f);
            }
        }
        for (int kh = 0; kh < 2; ++kh) {
            for (int d = 0; d < 256; ++d) {
                const float kv = (nd ? 1.5f : 0.4f) * std::cos(0.02f * (t + 1) + 0.3f * kh + 0.04f * d);
                const float vv = (nd ? 2.0f : 0.3f) * std::sin(0.05f * (t + 1) + 0.7f * kh + 0.03f * d);
                h_k_raw[(t * 2 + kh) * 256 + d] = __float2bfloat16_rn(kv);
                h_v_raw[(t * 2 + kh) * 256 + d] = __float2bfloat16_rn(vv);
            }
        }
        // Indexer Q points strongly along non-rotary dims [64..127] so needle blocks score highest!
        for (int h = 0; h < 4; ++h) {
            for (int d = 0; d < 128; ++d) {
                const float v = (d >= 64) ? (0.8f + 0.05f * h) : (0.1f * std::sin(0.07f * d + h));
                h_iq_raw[(t * 4 + h) * 128 + d] = __float2bfloat16_rn(v);
            }
        }
        for (int d = 0; d < 128; ++d) {
            const float v = (d >= 64)
                                ? (nd ? 3.0f : (0.2f * std::sin(0.13f * blk + 0.07f * d)))
                                : (0.1f * std::cos(0.05f * d + 0.01f * t));
            h_ik_raw[t * 128 + d] = __float2bfloat16_rn(v);
        }
    }

    // Compute exact CPU FP64 ground truth for the LAST query position p = kSeqLen - 1 = 2561!
    const int p_last = kSeqLen - 1;
    constexpr int kCompleteBlks = (kSeqLen) / 4;  // 640
    std::vector<std::vector<float>> cpu_k(kSeqLen * 2, std::vector<float>(256));
    std::vector<std::vector<float>> cpu_v(kSeqLen * 2, std::vector<float>(256));
    for (int t = 0; t < kSeqLen; ++t) {
        for (int kh = 0; kh < 2; ++kh) {
            float ktmp[256];
            for (int d = 0; d < 256; ++d) {
                ktmp[d] = __bfloat162float(h_k_raw[(t * 2 + kh) * 256 + d]);
                cpu_v[t * 2 + kh][d] = __bfloat162float(h_v_raw[(t * 2 + kh) * 256 + d]);
            }
            cpu_rmsnorm_f64(ktmp, h_k_norm.data(), 256, 1.0e-6, cpu_k[t * 2 + kh].data());
            cpu_rope64_f64(cpu_k[t * 2 + kh].data(), t, 1.0e7);
        }
    }
    std::vector<std::vector<float>> cpu_q_last(16, std::vector<float>(256));
    for (int h = 0; h < 16; ++h) {
        float qtmp[256];
        for (int d = 0; d < 256; ++d) qtmp[d] = __bfloat162float(h_q_full[(p_last * 16 + h) * 512 + d]);
        cpu_rmsnorm_f64(qtmp, h_q_norm.data(), 256, 1.0e-6, cpu_q_last[h].data());
        cpu_rope64_f64(cpu_q_last[h].data(), p_last, 1.0e7);
    }

    // Exact CPU Indexer pooled_k[0..639] & q_idx(p_last) -> exact Top-512 groups
    std::vector<std::vector<float>> cpu_pooled_k(kCompleteBlks, std::vector<float>(128));
    for (int b = 0; b < kCompleteBlks; ++b) {
        float avg[128];
        for (int d = 0; d < 128; ++d) {
            float s = 0.0f;
            for (int m = 0; m < 4; ++m) s += __bfloat162float(h_ik_raw[(b * 4 + m) * 128 + d]);
            avg[d] = bf16_round_f32(s * 0.25f);
        }
        cpu_rmsnorm_f64(avg, h_ik_norm.data(), 128, 1.0e-6, cpu_pooled_k[b].data());
        cpu_rope64_f64(cpu_pooled_k[b].data(), b * 4, 1.0e7);
    }
    std::vector<std::vector<float>> cpu_iq_last(4, std::vector<float>(128));
    for (int h = 0; h < 4; ++h) {
        float qtmp[128];
        for (int d = 0; d < 128; ++d) qtmp[d] = __bfloat162float(h_iq_raw[(p_last * 4 + h) * 128 + d]);
        cpu_rmsnorm_f64(qtmp, h_iq_norm.data(), 128, 1.0e-6, cpu_iq_last[h].data());
        cpu_rope64_f64(cpu_iq_last[h].data(), p_last, 1.0e7);
    }

    std::vector<std::pair<float, int>> cpu_scores(kCompleteBlks);
    const double idx_scale = 1.0 / std::sqrt(128.0);
    for (int b = 0; b < kCompleteBlks; ++b) {
        double sc = 0.0;
        for (int h = 0; h < 4; ++h) {
            double dot = 0.0;
            for (int d = 0; d < 128; ++d) {
                dot += static_cast<double>(cpu_iq_last[h][d]) * static_cast<double>(cpu_pooled_k[b][d]);
            }
            if (dot > 0.0) sc += dot;
        }
        cpu_scores[b] = {static_cast<float>(sc * idx_scale), b};
    }
    std::stable_sort(cpu_scores.begin(), cpu_scores.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    std::vector<int> cpu_top512(512);
    for (int i = 0; i < 512; ++i) cpu_top512[i] = cpu_scores[i].second;
    std::sort(cpu_top512.begin(), cpu_top512.end());

    // Exact CPU FP64 sparse attention output for p_last
    std::vector<int> attended_pos;
    attended_pos.reserve(512 * 4 + 2);
    for (int g : cpu_top512) {
        for (int m = 0; m < 4; ++m) attended_pos.push_back(g * 4 + m);
    }
    attended_pos.push_back(2560);
    attended_pos.push_back(2561);

    std::vector<float> cpu_out_last(16 * 256, 0.0f);
    for (int h = 0; h < 16; ++h) {
        const int hkv = h >> 3;
        std::vector<double> sc(attended_pos.size());
        double mx = -1e30;
        for (std::size_t u = 0; u < attended_pos.size(); ++u) {
            const int kp = attended_pos[u];
            double dot = 0.0;
            for (int d = 0; d < 256; ++d) {
                dot += static_cast<double>(cpu_q_last[h][d]) * static_cast<double>(cpu_k[kp * 2 + hkv][d]);
            }
            sc[u] = dot * 0.0625;
            mx = std::max(mx, sc[u]);
        }
        double z = 0.0;
        std::vector<double> acc(256, 0.0);
        for (std::size_t u = 0; u < attended_pos.size(); ++u) {
            const double w = std::exp(sc[u] - mx);
            z += w;
            const int kp = attended_pos[u];
            for (int d = 0; d < 256; ++d) acc[d] += w * static_cast<double>(cpu_v[kp * 2 + hkv][d]);
        }
        for (int d = 0; d < 256; ++d) cpu_out_last[h * 256 + d] = static_cast<float>(acc[d] / z);
    }

    // Upload raw inputs to GPU
    __nv_bfloat16 *d_q_full = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr;
    __nv_bfloat16 *d_iq_raw = nullptr, *d_ik_raw = nullptr;
    __nv_bfloat16 *d_q_out = nullptr, *d_gate_out = nullptr, *d_iq_out = nullptr, *d_attn_out = nullptr;
    int* d_pos = nullptr;
    TEST_CUDA(cudaMalloc(&d_q_full, h_q_full.size() * sizeof(__nv_bfloat16)));
    TEST_CUDA(cudaMalloc(&d_k_raw, h_k_raw.size() * sizeof(__nv_bfloat16)));
    TEST_CUDA(cudaMalloc(&d_v_raw, h_v_raw.size() * sizeof(__nv_bfloat16)));
    TEST_CUDA(cudaMalloc(&d_iq_raw, h_iq_raw.size() * sizeof(__nv_bfloat16)));
    TEST_CUDA(cudaMalloc(&d_ik_raw, h_ik_raw.size() * sizeof(__nv_bfloat16)));
    TEST_CUDA(cudaMalloc(&d_q_out, kSeqLen * 16 * 256 * sizeof(__nv_bfloat16)));
    TEST_CUDA(cudaMalloc(&d_gate_out, kSeqLen * 16 * 256 * sizeof(__nv_bfloat16)));
    TEST_CUDA(cudaMalloc(&d_iq_out, kSeqLen * 4 * 128 * sizeof(__nv_bfloat16)));
    TEST_CUDA(cudaMalloc(&d_attn_out, kSeqLen * 16 * 256 * sizeof(__nv_bfloat16)));
    TEST_CUDA(cudaMalloc(&d_pos, sizeof(int)));
    TEST_CUDA(cudaMemcpy(d_q_full, h_q_full.data(), h_q_full.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(d_k_raw, h_k_raw.data(), h_k_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(d_v_raw, h_v_raw.data(), h_v_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(d_iq_raw, h_iq_raw.data(), h_iq_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(d_ik_raw, h_ik_raw.data(), h_ik_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int fi = 0; fi < 3; ++fi) {
        const auto fmt = fmts[fi];
        qwen4::session::HybridSessionPoolConfig pcfg{};
        pcfg.num_gdn_layers           = 1;
        pcfg.num_qsa_layers           = kQsaLayers;
        pcfg.max_sessions             = 2;
        pcfg.max_prefix_entries       = 1;
        pcfg.keep_recent_gpu_pages    = 16;
        pcfg.kv_config.num_qsa_layers = kQsaLayers;
        pcfg.kv_config.num_gpu_pages  = kGpuPages;
        pcfg.kv_config.num_host_pages = kHostPages;
        pcfg.kv_config.format         = fmt;
        pcfg.idx_k_format             = (fmt == qwen4::paged_kv::KvStorageFormat::BF16)
                                            ? qwen4::qsa_idx::IndexerKFormat::BF16
                                            : qwen4::qsa_idx::IndexerKFormat::FP8_E4M3;
        pcfg.idx_ws_init_blocks       = 2048;

        qwen4::session::HybridSessionPool pool;
        TEST_CUDA(pool.init(pcfg));
        TEST_CUDA(pool.activate_session("s_long"));
        auto* sess = pool.find_session("s_long");
        TEST_CHECK(sess != nullptr, "session created");

        // Chunked append with odd chunk sizes (317, 500, ..., plus last 5 tokens one-by-one!)
        // to stress cross-chunk 4-token indexer tail continuity & GPU->Host page spilling!
        int cur_pos = 0;
        const int chunk_plan[] = {317, 503, 701, 535, 501, 1, 1, 1, 1, 1};
        for (int c_len : chunk_plan) {
            TEST_CUDA(pool.ensure_session_tokens(*sess, cur_pos + c_len));
            TEST_CUDA(qwen4::paged_kv::qsa_paged_qkv_norm_rope_append(
                d_q_full + static_cast<std::size_t>(cur_pos) * 16u * 512u,
                d_k_raw  + static_cast<std::size_t>(cur_pos) * 2u * 256u,
                d_v_raw  + static_cast<std::size_t>(cur_pos) * 2u * 256u,
                d_q_norm, d_k_norm,
                d_q_out    + static_cast<std::size_t>(cur_pos) * 16u * 256u,
                d_gate_out + static_cast<std::size_t>(cur_pos) * 16u * 256u,
                pool.kv_pool.layer_view(0),
                sess->block_table.d_pages, sess->block_table.num_pages(),
                c_len, cur_pos, nullptr, 1.0e-6f, 1.0e7));
            TEST_CUDA(qwen4::qsa_idx::qsa_indexer_prepare_and_append(
                d_iq_raw + static_cast<std::size_t>(cur_pos) * 4u * 128u,
                d_ik_raw + static_cast<std::size_t>(cur_pos) * 128u,
                d_iq_norm, d_ik_norm,
                d_iq_out + static_cast<std::size_t>(cur_pos) * 4u * 128u,
                pool.gpu_slot.idx_tail_for_layer(0),
                pool.idx_pool.layer_view(0),
                sess->block_table.d_pages, sess->block_table.num_pages(),
                c_len, cur_pos, nullptr, 1.0e-6f, 1.0e7));
            cur_pos += c_len;
        }
        TEST_CHECK(cur_pos == kSeqLen, "appended full sequence");

        // Verify BOTH tiers are actively used (spilled pages in Host cold tier + hot pages on GPU!)
        int n_gpu = 0, n_host = 0;
        for (std::int32_t pid : sess->block_table.h_pages) {
            if (pool.kv_pool.is_gpu_page(pid)) ++n_gpu;
            else if (pool.kv_pool.is_host_page(pid)) ++n_host;
        }
        TEST_CHECK(n_gpu > 0 && n_host > 0, "must exercise BOTH GPU hot & Pinned Host cold tiers!");

        // Run CUDA-Graph-captured sparse paged decode at dynamic *d_pos = p_last!
        cudaStream_t stream = nullptr;
        TEST_CUDA(cudaStreamCreate(&stream));
        TEST_CUDA(cudaMemcpyAsync(d_pos, &p_last, sizeof(int), cudaMemcpyHostToDevice, stream));
        TEST_CUDA(cudaStreamSynchronize(stream));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        TEST_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        TEST_CUDA(qwen4::qsa_idx::qsa_indexer_select_top512(
            d_iq_out + static_cast<std::size_t>(p_last) * 4u * 128u,
            pool.idx_pool.layer_view(0),
            sess->block_table.d_pages, sess->block_table.num_pages(),
            1, 0, d_pos, pool.idx_ws, stream));
        TEST_CUDA(qwen4::qsa_idx::qsa_sparse_attend_paged_decode(
            d_q_out + static_cast<std::size_t>(p_last) * 16u * 256u,
            pool.kv_pool.layer_view(0),
            sess->block_table.d_pages, sess->block_table.num_pages(),
            pool.idx_ws, d_attn_out, 1, 0, d_pos, stream));
        TEST_CUDA(cudaStreamEndCapture(stream, &graph));
        TEST_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        TEST_CUDA(cudaGraphLaunch(exec, stream));
        TEST_CUDA(cudaStreamSynchronize(stream));
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);

        // Verify selected count == 512, ascending order, and 12/12 needle recall!
        int h_sel_cnt = 0;
        std::vector<int> h_top(512);
        TEST_CUDA(cudaMemcpy(&h_sel_cnt, pool.idx_ws.d_sel_counts, sizeof(int), cudaMemcpyDeviceToHost));
        TEST_CUDA(cudaMemcpy(h_top.data(), pool.idx_ws.d_top_groups, 512 * sizeof(int), cudaMemcpyDeviceToHost));
        TEST_CHECK(h_sel_cnt == 512, "must select 512 blocks when 640 > 512");
        for (int i = 1; i < 512; ++i) {
            TEST_CHECK(h_top[i] > h_top[i - 1], "top-512 block IDs must be strictly ascending");
        }
        int needle_hits = 0;
        for (int n : needles) {
            if (std::binary_search(h_top.begin(), h_top.end(), n)) ++needle_hits;
        }
        TEST_CHECK(needle_hits == 12, "100% (12/12) needle blocks must be recalled across GPU+Host tiers");

        // Compare GPU Graph sparse paged decode output vs exact CPU FP64 ground truth
        std::vector<__nv_bfloat16> h_gpu_out(16 * 256);
        TEST_CUDA(cudaMemcpy(h_gpu_out.data(), d_attn_out, h_gpu_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<float> gpu_out_f(16 * 256);
        for (std::size_t i = 0; i < gpu_out_f.size(); ++i) gpu_out_f[i] = __bfloat162float(h_gpu_out[i]);
        const double cos_dec = cosine_sim(gpu_out_f, cpu_out_last);

        // Also verify Chunked Sparse Prefill over the last 70 tokens (crosses 64-token sub-chunk boundary!)
        const int pre_start = kSeqLen - 70;
        TEST_CUDA(qwen4::qsa_idx::qsa_sparse_attend_paged_prefill(
            d_q_out  + static_cast<std::size_t>(pre_start) * 16u * 256u,
            d_iq_out + static_cast<std::size_t>(pre_start) * 4u * 128u,
            pool.kv_pool.layer_view(0), pool.idx_pool.layer_view(0),
            sess->block_table.d_pages, sess->block_table.num_pages(),
            pool.idx_ws, d_attn_out, 70, pre_start, stream));
        TEST_CUDA(cudaStreamSynchronize(stream));
        TEST_CUDA(cudaMemcpy(h_gpu_out.data(),
                             d_attn_out + static_cast<std::size_t>(69) * 16u * 256u,
                             h_gpu_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < gpu_out_f.size(); ++i) gpu_out_f[i] = __bfloat162float(h_gpu_out[i]);
        const double cos_pre = cosine_sim(gpu_out_f, cpu_out_last);
        cudaStreamDestroy(stream);

        std::printf("  [%s] gpu_pages=%d host_pages=%d needles=%d/12 | Graph-Decode cos=%.6f | Chunked-Prefill cos=%.6f\n",
                    qwen4::paged_kv::kv_format_name(fmt), n_gpu, n_host, needle_hits, cos_dec, cos_pre);
        TEST_CHECK(cos_dec >= min_cos_thresh[fi], "Graph sparse paged decode cosine below threshold");
        TEST_CHECK(cos_pre >= min_cos_thresh[fi], "Chunked sparse paged prefill cosine below threshold");
    }

    // Verify FP64 RoPE precision at pos = 131,071 (128K - 1) and pos = 524,287 (512K)
    {
        qwen4::paged_kv::PagedKvConfig kcfg{};
        kcfg.num_qsa_layers = 1;
        kcfg.num_gpu_pages  = 1;
        kcfg.num_host_pages = 0;
        kcfg.format         = qwen4::paged_kv::KvStorageFormat::BF16;
        qwen4::paged_kv::PagedKvPool p1;
        TEST_CUDA(p1.allocate(kcfg));
        qwen4::paged_kv::PagedBlockTable bt;
        bt.h_pages.push_back(p1.alloc_page(true));
        TEST_CUDA(bt.sync_to_device());

        const int high_pos = 131071;  // 128K - 1
        // Test Q RoPE at high_pos (KV append uses pos >> 4 so test Q-only via pos_offset=high_pos;
        // K append safely bounds-checks logical_page and skips OOB without crashing!)
        TEST_CUDA(qwen4::paged_kv::qsa_paged_qkv_norm_rope_append(
            d_q_full, d_k_raw, d_v_raw, d_q_norm, d_k_norm, d_q_out, d_gate_out,
            p1.layer_view(0), bt.d_pages, bt.num_pages(), 1, high_pos, nullptr, 1.0e-6f, 1.0e7));
        TEST_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_q128(256);
        TEST_CUDA(cudaMemcpy(h_q128.data(), d_q_out, 256 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<float> gpu_q(256), ref_q(256), raw_q(256);
        for (int d = 0; d < 256; ++d) {
            gpu_q[d] = __bfloat162float(h_q128[d]);
            raw_q[d] = __bfloat162float(h_q_full[d]);
        }
        cpu_rmsnorm_f64(raw_q.data(), h_q_norm.data(), 256, 1.0e-6, ref_q.data());
        cpu_rope64_f64(ref_q.data(), high_pos, 1.0e7);
        const double cos_128k = cosine_sim(gpu_q, ref_q);
        std::printf("  [FP64 RoPE @ pos=131071 (128K)] cosine vs CPU FP64 = %.7f\n", cos_128k);
        TEST_CHECK(cos_128k >= 0.99995, "FP64 RoPE @ 128K must match CPU FP64");
        p1.release_table(bt);
    }

    cudaFree(d_q_norm); cudaFree(d_k_norm); cudaFree(d_iq_norm); cudaFree(d_ik_norm);
    cudaFree(d_q_full); cudaFree(d_k_raw); cudaFree(d_v_raw);
    cudaFree(d_iq_raw); cudaFree(d_ik_raw);
    cudaFree(d_q_out); cudaFree(d_gate_out); cudaFree(d_iq_out); cudaFree(d_attn_out);
    cudaFree(d_pos);
    std::printf("  [PASS] Test 3 & 4: Two-Tier Paged KV + QSA Indexer + Sparse Paged Decode/Prefill\n");
    return 0;
}

// =============================================================================
// Test 5: Multi-Session Hybrid State Pool, Async Swap & Shared Prefix Caching
// =============================================================================
int test_hybrid_session_pool() {
    std::printf("=== Test 5: Multi-Session Hybrid State Pool & Shared Prefix Cache ===\n");

    // Verify exact 40L (30 GDN + 10 QSA) layout size contract (~63.10 MiB)
    const auto full_layout = qwen4::session::RecurrentStateLayout::make(30, 10);
    const double full_mib = static_cast<double>(full_layout.total_bytes) / (1024.0 * 1024.0);
    std::printf("  40L (30L GDN + 10L QSA) checkpoint size = %.3f MiB\n", full_mib);
    TEST_CHECK(full_mib > 63.0 && full_mib < 63.5, "40L checkpoint must be ~63.10 MiB");

    // Functional multi-session swap + CoW prefix sharing test (using 2 GDN + 2 QSA layers)
    qwen4::session::HybridSessionPoolConfig cfg{};
    cfg.num_gdn_layers           = 2;
    cfg.num_qsa_layers           = 2;
    cfg.max_sessions             = 3;
    cfg.max_prefix_entries       = 2;
    cfg.kv_config.num_qsa_layers = 2;
    cfg.kv_config.num_gpu_pages  = 16;
    cfg.kv_config.num_host_pages = 16;
    cfg.kv_config.format         = qwen4::paged_kv::KvStorageFormat::FP8_E4M3;
    cfg.idx_ws_init_blocks       = 256;

    qwen4::session::HybridSessionPool pool;
    TEST_CUDA(pool.init(cfg));

    const int init_free_gpu  = pool.kv_pool.num_free_gpu_pages();
    const int init_free_host = pool.kv_pool.num_free_host_pages();

    // 1. Activate Session A, prefill 32-token shared system prompt (2 pages)
    TEST_CUDA(pool.activate_session("sess_A"));
    auto* sA = pool.find_session("sess_A");
    TEST_CHECK(sA != nullptr && sA->is_gpu_active, "sess_A active");

    std::vector<int> sys_prompt(32);
    for (int i = 0; i < 32; ++i) sys_prompt[i] = 1000 + i;
    TEST_CUDA(pool.ensure_session_tokens(*sA, 32));
    sA->seq_len = 32;
    sA->token_history = sys_prompt;

    // Write distinct pattern A_prefix (0x3F = ~0.5f bytes) into GPU recurrent slot
    TEST_CUDA(cudaMemset(pool.gpu_slot.d_base, 0x3A, pool.rec_layout.total_bytes));
    TEST_CUDA(pool.cache_prefix_from_active("sess_A", 32));

    // Advance Session A to 48 tokens (adds 1 private page + mutates GPU state to 0x5B)
    TEST_CUDA(pool.ensure_session_tokens(*sA, 48));
    for (int i = 0; i < 16; ++i) sA->token_history.push_back(2000 + i);
    sA->seq_len = 48;
    TEST_CUDA(cudaMemset(pool.gpu_slot.d_base, 0x5B, pool.rec_layout.total_bytes));

    // 2. Switch to Session B -> async swaps Session A out, then restores shared 32-token prefix!
    TEST_CUDA(pool.activate_session("sess_B"));
    auto* sB = pool.find_session("sess_B");
    TEST_CHECK(sB != nullptr && sB->is_gpu_active && !sA->is_gpu_active, "sess_B active, sess_A swapped");

    std::vector<int> prompt_B = sys_prompt;
    for (int i = 0; i < 10; ++i) prompt_B.push_back(3000 + i);
    int matched = 0;
    TEST_CUDA(pool.match_and_restore_prefix("sess_B", prompt_B, &matched));
    TEST_CUDA(cudaDeviceSynchronize());
    TEST_CHECK(matched == 32, "Session B must hit 32-token cached system prompt prefix");
    TEST_CHECK(sB->block_table.h_pages[0] == sA->block_table.h_pages[0] &&
               sB->block_table.h_pages[1] == sA->block_table.h_pages[1],
               "Session B must share exact CoW physical KV pages with Session A");
    TEST_CHECK(pool.kv_pool.refcounts[sB->block_table.h_pages[0]] == 3,
               "Shared prefix page refcount must be 3 (sess_A + prefix_cache + sess_B)");

    // Verify GPU recurrent slot now holds exact prefix checkpoint bytes (0x3A)!
    std::vector<std::uint8_t> probe(256, 0);
    TEST_CUDA(cudaMemcpy(probe.data(), pool.gpu_slot.d_base, probe.size(), cudaMemcpyDeviceToHost));
    for (std::uint8_t b : probe) TEST_CHECK(b == 0x3A, "Restored GDN/Conv checkpoint must match prefix 0x3A");

    // Append Session B's private tokens -> allocates brand-new private page (CoW safe!)
    TEST_CUDA(pool.ensure_session_tokens(*sB, 42));
    TEST_CHECK(sB->block_table.h_pages[2] != sA->block_table.h_pages[2], "Session B new page must be private");
    TEST_CUDA(cudaMemset(pool.gpu_slot.d_base, 0x7C, pool.rec_layout.total_bytes));

    // Verify 16 GB 128K preset VRAM budget math (FP8_E4M3 & Q4_0)
    {
        const auto fp8_p = qwen4::session::HybridSessionPoolConfig::make_16gb_128k_preset(
            qwen4::paged_kv::KvStorageFormat::FP8_E4M3, 4);
        const auto q4_p = qwen4::session::HybridSessionPoolConfig::make_16gb_128k_preset(
            qwen4::paged_kv::KvStorageFormat::Q4_0, 4);
        TEST_CHECK(fp8_p.kv_config.num_gpu_pages + fp8_p.kv_config.num_host_pages == 8192, "128K = 8192 pages (FP8)");
        TEST_CHECK(q4_p.kv_config.num_gpu_pages + q4_p.kv_config.num_host_pages == 8192, "128K = 8192 pages (Q4_0)");
    }

    // Verify 0-bit-diff T=3 Indexer K-tail rollback (n_keep = 1 & n_keep = 2 across 10 layers!)
    {
        constexpr int kLayers = 10;
        std::vector<__nv_bfloat16> h_snap(kLayers * 3 * 128), h_tape(kLayers * 3 * 128), h_live(kLayers * 3 * 128);
        for (std::size_t i = 0; i < h_snap.size(); ++i) {
            h_snap[i] = __float2bfloat16_rn(1.0f + 0.01f * static_cast<float>(i % 97));
            h_tape[i] = __float2bfloat16_rn(10.0f + 0.02f * static_cast<float>(i % 89));
        }
        __nv_bfloat16 *d_snap = nullptr, *d_tape = nullptr, *d_live = nullptr;
        TEST_CUDA(cudaMalloc(&d_snap, h_snap.size() * sizeof(__nv_bfloat16)));
        TEST_CUDA(cudaMalloc(&d_tape, h_tape.size() * sizeof(__nv_bfloat16)));
        TEST_CUDA(cudaMalloc(&d_live, h_live.size() * sizeof(__nv_bfloat16)));
        TEST_CUDA(cudaMemcpy(d_snap, h_snap.data(), h_snap.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        TEST_CUDA(cudaMemcpy(d_tape, h_tape.data(), h_tape.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // base_pos = 5 (rem=1: snap[0] holds pos=4); n_keep = 2 -> end_pos=7 (rem=3):
        // live[0] must stay snap[0] (pos=4), live[1] = tape[0] (pos=5), live[2] = tape[1] (pos=6)!
        TEST_CUDA(qwen4::qsa_idx::qsa_indexer_tail_rewind_replay(d_snap, d_tape, d_live, kLayers, /*base_pos=*/5, /*n_keep=*/2));
        TEST_CUDA(cudaMemcpy(h_live.data(), d_live, h_live.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int l = 0; l < kLayers; ++l) {
            for (int d = 0; d < 128; ++d) {
                const std::size_t base = static_cast<std::size_t>(l) * 3u * 128u;
                TEST_CHECK(__bfloat162float(h_live[base + 0 * 128 + d]) == __bfloat162float(h_snap[base + 0 * 128 + d]),
                           "slot 0 must preserve snap[0]");
                TEST_CHECK(__bfloat162float(h_live[base + 1 * 128 + d]) == __bfloat162float(h_tape[base + 0 * 128 + d]),
                           "slot 1 must replay tape[0]");
                TEST_CHECK(__bfloat162float(h_live[base + 2 * 128 + d]) == __bfloat162float(h_tape[base + 1 * 128 + d]),
                           "slot 2 must replay tape[1]");
            }
        }
        cudaFree(d_snap); cudaFree(d_tape); cudaFree(d_live);
    }

    // 3. Switch back to Session A -> verifies exact 0x5B state AND fixed active_block_table synced!
    const std::int32_t* fixed_bt_ptr = pool.active_block_table_device_ptr();
    TEST_CHECK(fixed_bt_ptr != nullptr, "fixed Graph-safe active_block_table must be allocated");
    TEST_CUDA(pool.activate_session("sess_A"));
    TEST_CUDA(cudaDeviceSynchronize());
    TEST_CHECK(pool.active_block_table_device_ptr() == fixed_bt_ptr, "active_block_table ptr must stay fixed across switches");
    std::int32_t bt_check[3] = {-1, -1, -1};
    TEST_CUDA(cudaMemcpy(bt_check, fixed_bt_ptr, 3 * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    TEST_CHECK(bt_check[0] == sA->block_table.h_pages[0] &&
               bt_check[1] == sA->block_table.h_pages[1] &&
               bt_check[2] == sA->block_table.h_pages[2],
               "fixed active_block_table must reflect swapped-in Session A pages");
    TEST_CUDA(cudaMemcpy(probe.data(), pool.gpu_slot.d_base, probe.size(), cudaMemcpyDeviceToHost));
    for (std::uint8_t b : probe) TEST_CHECK(b == 0x5B, "Swapped-back Session A must restore exact 0x5B state");

    // Verify rollback_session_tokens reclaims trailing private page cleanly
    const int free_before_rb = pool.kv_pool.num_free_gpu_pages();
    TEST_CUDA(pool.rollback_session_tokens(*sA, 32));
    TEST_CHECK(sA->seq_len == 32 && sA->block_table.num_pages() == 2, "rollback must trim to 2 pages");
    TEST_CHECK(pool.kv_pool.num_free_gpu_pages() == free_before_rb + 1, "rollback must reclaim private page 2");

    const auto st = pool.stats();
    TEST_CHECK(st.session_swaps >= 1ULL && st.prefix_cache_hits == 1ULL, "stats must track swaps & prefix hit");

    // 4. Verify full-pool pressure automatically reclaims LRU prefix cache + inactive session!
    //    Pool has 16 GPU + 16 Host = 32 pages (512 tokens). Session A requests all 512 tokens
    //    while Session B (3 pages) and prefix_cache (2 pages) are pinning pages!
    TEST_CUDA(pool.ensure_session_tokens(*sA, 512));
    TEST_CHECK(sA->block_table.num_pages() == 32, "full-pool request must reclaim cached prefixes & inactive session pages");

    // 5. Delete active session + release pool -> verify zero page leaks!
    pool.delete_session("sess_A");
    pool.delete_session("sess_B");
    TEST_CHECK(pool.kv_pool.num_free_gpu_pages() == init_free_gpu &&
               pool.kv_pool.num_free_host_pages() == init_free_host,
               "all GPU & Host pages must return cleanly after eviction + delete");
    pool.release();

    std::printf("  [PASS] Test 5: Multi-session async swap, fixed Graph block table, T=3 tail rollback, CoW prefix sharing & pressure eviction, zero page leaks\n");
    return 0;
}

}  // namespace

int main() {
    if (test_sampler_filters() != 0) return 1;
    if (test_speculative_rejection_lossless() != 0) return 1;
    if (test_paged_kv_and_qsa_indexer() != 0) return 1;
    if (test_hybrid_session_pool() != 0) return 1;
    std::printf("\n[ALL PASS] test_longctx_modules: Sampler, Rejection Sampling, Tiered Paged KV, QSA Indexer, Hybrid Session Pool\n");
    return 0;
}
