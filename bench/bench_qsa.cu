#include "judge.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/sequence.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using qwen4::judge::AccuracyReport;
using qwen4::judge::L2Flusher;
using qwen4::judge::TimingStats;

constexpr int kHq      = qwen4::seq::kQsaNumQHeads;      // 16
constexpr int kHkv     = qwen4::seq::kQsaNumKvHeads;     // 2 (GQA 8:1)
constexpr int kD       = qwen4::seq::kQsaHeadDim;        // 256
constexpr int kRotDim  = qwen4::seq::kQsaRotaryDim;      // 64
constexpr int kHidx    = qwen4::seq::kQsaIndexerHeads;   // 4
constexpr int kDidx    = qwen4::seq::kQsaIndexerHeadDim; // 128
constexpr int kRatio   = qwen4::seq::kQsaCompressRatio;  // 4
constexpr int kTopGrp  = qwen4::seq::kQsaTopGroups;      // 512
constexpr int kBudget  = qwen4::seq::kQsaBudgetTokens;   // 2048

// Exact FP64 CPU reference for QSA sparse decode over selected groups
void cpu_qsa_sparse_decode_ref(
    const std::vector<__nv_bfloat16>& h_q,
    const std::vector<__nv_bfloat16>& h_k,
    const std::vector<__nv_bfloat16>& h_v,
    const std::vector<int32_t>& top_groups,
    std::vector<double>& ref_out,
    int kv_valid_len,
    double scale) {
    ref_out.assign(static_cast<std::size_t>(kHq) * kD, 0.0);
    const int gqa_grp = kHq / kHkv;

    std::vector<int> tokens;
    tokens.reserve(top_groups.size() * kRatio);
    for (int32_t g : top_groups) {
        for (int sub = 0; sub < kRatio; ++sub) {
            const int t = g * kRatio + sub;
            if (t < kv_valid_len) tokens.push_back(t);
        }
    }

    std::vector<double> scores(tokens.size());
    for (int hq = 0; hq < kHq; ++hq) {
        const int hkv = hq / gqa_grp;
        double m_max  = -1.0e300;
        for (std::size_t idx = 0; idx < tokens.size(); ++idx) {
            const int tok          = tokens[idx];
            const std::size_t k_off = (static_cast<std::size_t>(tok) * kHkv + hkv) * kD;
            double dot              = 0.0;
            for (int d = 0; d < kD; ++d) {
                dot += static_cast<double>(__bfloat162float(h_q[static_cast<std::size_t>(hq) * kD + d])) *
                       static_cast<double>(__bfloat162float(h_k[k_off + d]));
            }
            scores[idx] = dot * scale;
            m_max       = std::max(m_max, scores[idx]);
        }
        double l_sum = 0.0;
        for (double& s : scores) {
            s = std::exp(s - m_max);
            l_sum += s;
        }
        for (int d = 0; d < kD; ++d) {
            double acc = 0.0;
            for (std::size_t idx = 0; idx < tokens.size(); ++idx) {
                const int tok           = tokens[idx];
                const std::size_t v_off = (static_cast<std::size_t>(tok) * kHkv + hkv) * kD;
                acc += scores[idx] * static_cast<double>(__bfloat162float(h_v[v_off + d]));
            }
            ref_out[static_cast<std::size_t>(hq) * kD + d] = (l_sum > 0.0) ? (acc / l_sum) : 0.0;
        }
    }
}

// Exact FP64 CPU causal attention reference for a list of query positions
void cpu_qsa_causal_prefill_ref_rows(
    const std::vector<__nv_bfloat16>& h_q,
    const std::vector<__nv_bfloat16>& h_k,
    const std::vector<__nv_bfloat16>& h_v,
    const std::vector<int>& q_rows,
    std::vector<double>& ref_rows,
    double scale) {
    ref_rows.assign(q_rows.size() * kHq * kD, 0.0);
    const int gqa_grp = kHq / kHkv;
    std::vector<double> scores;

    for (std::size_t ri = 0; ri < q_rows.size(); ++ri) {
        const int tq = q_rows[ri];
        scores.resize(static_cast<std::size_t>(tq + 1));
        for (int hq = 0; hq < kHq; ++hq) {
            const int hkv           = hq / gqa_grp;
            const std::size_t q_off = (static_cast<std::size_t>(tq) * kHq + hq) * kD;
            double m_max            = -1.0e300;
            for (int tk = 0; tk <= tq; ++tk) {
                const std::size_t k_off = (static_cast<std::size_t>(tk) * kHkv + hkv) * kD;
                double dot              = 0.0;
                for (int d = 0; d < kD; ++d) {
                    dot += static_cast<double>(__bfloat162float(h_q[q_off + d])) *
                           static_cast<double>(__bfloat162float(h_k[k_off + d]));
                }
                scores[static_cast<std::size_t>(tk)] = dot * scale;
                m_max                                = std::max(m_max, scores[static_cast<std::size_t>(tk)]);
            }
            double l_sum = 0.0;
            for (int tk = 0; tk <= tq; ++tk) {
                scores[static_cast<std::size_t>(tk)] = std::exp(scores[static_cast<std::size_t>(tk)] - m_max);
                l_sum += scores[static_cast<std::size_t>(tk)];
            }
            const std::size_t out_off = (ri * kHq + static_cast<std::size_t>(hq)) * kD;
            for (int d = 0; d < kD; ++d) {
                double acc = 0.0;
                for (int tk = 0; tk <= tq; ++tk) {
                    const std::size_t v_off = (static_cast<std::size_t>(tk) * kHkv + hkv) * kD;
                    acc += scores[static_cast<std::size_t>(tk)] *
                           static_cast<double>(__bfloat162float(h_v[v_off + d]));
                }
                ref_rows[out_off + d] = acc / l_sum;
            }
        }
    }
}

// =============================================================================
// Benchmark 3.4: QSA Indexer (4-Token Mean Compress + Scoring + GPU Top-512)
// =============================================================================
bool run_bench_3_4_indexer(const L2Flusher& flusher, cudaStream_t stream) {
    std::printf("\n========================================================================================================\n");
    std::printf("[3.4] QSA Indexer — 4-Token Mean Compress + %d-Head Scoring + Exact GPU Top-%d Radix Select (D=%d)\n",
                kHidx, kTopGrp, kDidx);
    std::printf("--------------------------------------------------------------------------------------------------------\n");

    const int seq_max    = 32768;
    const int grp_max    = seq_max / kRatio;  // 8192 groups
    const int seq_check  = 16384;
    const int grp_check  = seq_check / kRatio;  // 4096 groups

    std::mt19937 rng(3401u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_w(0.5f, 1.5f);

    std::vector<__nv_bfloat16> h_k_raw(static_cast<std::size_t>(seq_max) * kDidx);
    std::vector<__nv_bfloat16> h_q_idx(static_cast<std::size_t>(kHidx) * kDidx);
    std::vector<float> h_w(kHidx);
    for (auto& x : h_k_raw) x = __float2bfloat16(dist(rng));
    for (auto& x : h_q_idx) x = __float2bfloat16(dist(rng));
    for (auto& w : h_w) w = dist_w(rng);

    __nv_bfloat16 *d_k_raw = nullptr, *d_k_pool = nullptr, *d_q_idx = nullptr;
    float *d_w = nullptr, *d_scores = nullptr;
    int32_t* d_top = nullptr;

    const std::size_t ws_bytes = qwen4::seq::qsa_indexer_workspace_bytes(grp_max);
    CUDA_CHECK(cudaMalloc(&d_k_raw, h_k_raw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_k_pool, static_cast<std::size_t>(grp_max) * kDidx * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_q_idx, h_q_idx.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w, kHidx * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scores, ws_bytes));
    CUDA_CHECK(cudaMalloc(&d_top, static_cast<std::size_t>(kTopGrp) * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_k_raw, h_k_raw.data(), h_k_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_idx, h_q_idx.data(), h_q_idx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), kHidx * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = true;

    // 1. Verify 4-token mean pooling
    qwen4::seq::qsa_indexer_compress_keys(d_k_raw, d_k_pool, seq_check, kDidx, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> got_pool(static_cast<std::size_t>(grp_check) * kDidx);
    CUDA_CHECK(cudaMemcpy(got_pool.data(), d_k_pool, got_pool.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    std::vector<double> ref_pool(got_pool.size());
    for (int g = 0; g < grp_check; ++g) {
        for (int d = 0; d < kDidx; ++d) {
            double s = 0.0;
            for (int r = 0; r < kRatio; ++r) {
                s += static_cast<double>(__bfloat162float(
                    h_k_raw[static_cast<std::size_t>(g * kRatio + r) * kDidx + d]));
            }
            ref_pool[static_cast<std::size_t>(g) * kDidx + d] = 0.25 * s;
        }
    }
    const auto acc_pool = qwen4::judge::check_bf16_accuracy(got_pool, ref_pool, 0.9999, 0.015, 0.015);
    std::printf("  [Acc] 4-Token Mean Compress (16K) | %-4s (max=%.6f, cos=%.7f)\n",
                acc_pool.pass ? "PASS" : "FAIL", acc_pool.max_abs_err, acc_pool.cosine_similarity);
    ok &= acc_pool.pass;

    // 2. Verify Scoring + GPU Top-512 Radix Select (normal distribution)
    CUDA_CHECK(cudaMemset(d_scores, 0xFF, ws_bytes));
    CUDA_CHECK(cudaMemset(d_top, 0xFF, kTopGrp * sizeof(int32_t)));
    qwen4::seq::qsa_indexer_select_top_groups(
        d_q_idx, d_k_pool, d_w, d_top, d_scores, grp_check, kTopGrp, kHidx, kDidx, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> got_scores(grp_check);
    std::vector<int32_t> got_top(kTopGrp);
    CUDA_CHECK(cudaMemcpy(got_scores.data(), d_scores, grp_check * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_top.data(), d_top, kTopGrp * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Exact FP64 score reference (using pooled BF16 keys)
    const double idx_scale = 1.0 / std::sqrt(static_cast<double>(kDidx));
    double max_sc_err      = 0.0;
    for (int g = 0; g < grp_check; ++g) {
        double sc = 0.0;
        for (int h = 0; h < kHidx; ++h) {
            double dot = 0.0;
            for (int d = 0; d < kDidx; ++d) {
                dot += static_cast<double>(__bfloat162float(h_q_idx[static_cast<std::size_t>(h) * kDidx + d])) *
                       static_cast<double>(__bfloat162float(got_pool[static_cast<std::size_t>(g) * kDidx + d]));
            }
            sc += static_cast<double>(h_w[h]) * std::max(0.0, dot * idx_scale);
        }
        max_sc_err = std::max(max_sc_err, std::abs(sc - static_cast<double>(got_scores[g])));
    }

    // Exact CPU Top-512 from the same GPU FP32 scores (tie-break by lower group ID, output ascending)
    std::vector<int32_t> cpu_order(grp_check);
    std::iota(cpu_order.begin(), cpu_order.end(), 0);
    std::stable_sort(cpu_order.begin(), cpu_order.end(), [&](int32_t a, int32_t b) {
        return got_scores[a] > got_scores[b];
    });
    std::vector<int32_t> cpu_top(cpu_order.begin(), cpu_order.begin() + kTopGrp);
    std::sort(cpu_top.begin(), cpu_top.end());

    const bool exact_top_match = (got_top == cpu_top);
    const bool sc_ok           = (max_sc_err < 1.0e-4);
    std::printf("  [Acc] Indexer Score + Top-512     | Score: %-4s (max_err=%.2e) | Top-512 Exact Ascending: %s\n",
                sc_ok ? "PASS" : "FAIL", max_sc_err, exact_top_match ? "PASS (512/512 exact!)" : "FAIL");
    ok &= (sc_ok && exact_top_match);

    // 3. Adversarial tie test (many identical quantized scores + zeros across threshold)
    {
        // Construct k_pooled where every group is one of 8 identical rows -> massive threshold ties!
        std::vector<__nv_bfloat16> h_tied_pool(static_cast<std::size_t>(grp_check) * kDidx);
        for (int g = 0; g < grp_check; ++g) {
            const int pattern = (g * 37) % 8;
            std::memcpy(h_tied_pool.data() + static_cast<std::size_t>(g) * kDidx,
                        got_pool.data() + static_cast<std::size_t>(pattern) * kDidx,
                        kDidx * sizeof(__nv_bfloat16));
        }
        CUDA_CHECK(cudaMemcpy(d_k_pool, h_tied_pool.data(), h_tied_pool.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        qwen4::seq::qsa_indexer_select_top_groups(
            d_q_idx, d_k_pool, d_w, d_top, d_scores, grp_check, kTopGrp, kHidx, kDidx, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(got_scores.data(), d_scores, grp_check * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_top.data(), d_top, kTopGrp * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::iota(cpu_order.begin(), cpu_order.end(), 0);
        std::stable_sort(cpu_order.begin(), cpu_order.end(), [&](int32_t a, int32_t b) {
            return got_scores[a] > got_scores[b];
        });
        cpu_top.assign(cpu_order.begin(), cpu_order.begin() + kTopGrp);
        std::sort(cpu_top.begin(), cpu_top.end());
        const bool tie_ok = (got_top == cpu_top);
        std::printf("  [Acc] Adversarial Tie Top-512     | %s\n",
                    tie_ok ? "PASS (exact deterministic tie-break!)" : "FAIL");
        ok &= tie_ok;
        // Restore normal pooled keys for benchmarking
        qwen4::seq::qsa_indexer_compress_keys(d_k_raw, d_k_pool, seq_max, kDidx, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // 4. Cold L2 CUDA Graph benchmarks
    auto t_comp16k = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
        qwen4::seq::qsa_indexer_compress_keys(d_k_raw, d_k_pool, 16384, kDidx, s);
    }, flusher, stream, 8, 60);
    const double comp16k_b = (16384.0 + 4096.0) * kDidx * sizeof(__nv_bfloat16);
    std::printf("  [Perf] Compress 4-tok (seq=16384) | med=%6.2f us | min=%6.2f us | BW=%6.2f GB/s\n",
                t_comp16k.median_us, t_comp16k.min_us, (comp16k_b * 1e-9) / (t_comp16k.median_us * 1e-6));

    for (int seq_len : {8192, 16384, 32768}) {
        const int ng = seq_len / kRatio;
        auto t_sel = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
            qwen4::seq::qsa_indexer_select_top_groups(
                d_q_idx, d_k_pool, d_w, d_top, d_scores, ng, kTopGrp, kHidx, kDidx, s);
        }, flusher, stream, 8, 60);
        const double bytes = static_cast<double>(ng) * kDidx * sizeof(__nv_bfloat16);
        std::printf("  [Perf] Score+Top512 (seq=%5d -> %4d grps) | med=%6.2f us | min=%6.2f us | keyBW=%6.2f GB/s (0 H2D/D2H!)\n",
                    seq_len, ng, t_sel.median_us, t_sel.min_us, (bytes * 1e-9) / (t_sel.median_us * 1e-6));
    }

    CUDA_CHECK(cudaFree(d_top));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_q_idx));
    CUDA_CHECK(cudaFree(d_k_pool));
    CUDA_CHECK(cudaFree(d_k_raw));
    return ok;
}

// =============================================================================
// Benchmark 3.5: Partial RoPE + QSA Sparse FlashDecoding + Causal FlashPrefill
// =============================================================================
bool run_bench_3_5_attention(const L2Flusher& flusher, cudaStream_t stream) {
    std::printf("\n========================================================================================================\n");
    std::printf("[3.5] QSA Sparse FlashDecoding & Causal FlashAttention (Hq=%d, Hkv=%d, D=%d, RoPE=%d/%d, Budget=%d)\n",
                kHq, kHkv, kD, kRotDim, kD, kBudget);
    std::printf("--------------------------------------------------------------------------------------------------------\n");

    bool ok = true;
    std::mt19937 rng(3501u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    // -------------------------------------------------------------------------
    // Part 0: Partial RoPE (rotary_dim = 64 out of D = 256) accuracy check
    // -------------------------------------------------------------------------
    {
        const int T_r = 64;
        std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(T_r) * kHq * kD);
        for (auto& v : h_x) v = __float2bfloat16(dist(rng));

        std::vector<double> ref_rope(h_x.size());
        const int half_rot   = kRotDim / 2;
        const int pos_offset = 1024;
        for (int t = 0; t < T_r; ++t) {
            const double pos = static_cast<double>(pos_offset + t);
            for (int h = 0; h < kHq; ++h) {
                const std::size_t base = (static_cast<std::size_t>(t) * kHq + h) * kD;
                for (int i = 0; i < half_rot; ++i) {
                    const double inv_f = std::pow(static_cast<double>(qwen4::seq::kQsaRopeTheta),
                                                  -static_cast<double>(i) / static_cast<double>(half_rot));
                    const double ang   = pos * inv_f;
                    const double c     = std::cos(ang);
                    const double s     = std::sin(ang);
                    const double x0    = static_cast<double>(__bfloat162float(h_x[base + i]));
                    const double x1    = static_cast<double>(__bfloat162float(h_x[base + i + half_rot]));
                    ref_rope[base + i]            = x0 * c - x1 * s;
                    ref_rope[base + i + half_rot] = x0 * s + x1 * c;
                }
                for (int d = kRotDim; d < kD; ++d) {
                    ref_rope[base + d] = static_cast<double>(__bfloat162float(h_x[base + d]));
                }
            }
        }

        __nv_bfloat16* d_x = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        qwen4::seq::qsa_apply_partial_rope_inplace(
            d_x, T_r, kHq, kD, kRotDim, pos_offset, qwen4::seq::kQsaRopeTheta, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> got_x(h_x.size());
        CUDA_CHECK(cudaMemcpy(got_x.data(), d_x, got_x.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_x));

        const auto acc_rope = qwen4::judge::check_bf16_accuracy(got_x, ref_rope, 0.9999, 0.015, 0.015);
        bool pass_through_exact = true;
        for (int t = 0; t < T_r && pass_through_exact; ++t) {
            for (int h = 0; h < kHq && pass_through_exact; ++h) {
                const std::size_t base = (static_cast<std::size_t>(t) * kHq + h) * kD;
                for (int d = kRotDim; d < kD; ++d) {
                    if (std::memcmp(&got_x[base + d], &h_x[base + d], sizeof(__nv_bfloat16)) != 0) {
                        pass_through_exact = false;
                        break;
                    }
                }
            }
        }
        std::printf("  [Acc] Partial RoPE (64/256)       | %-4s (max=%.6f, cos=%.7f) | Dims[64..255] untouched: %s\n",
                    acc_rope.pass ? "PASS" : "FAIL", acc_rope.max_abs_err, acc_rope.cosine_similarity,
                    pass_through_exact ? "EXACT" : "FAIL");
        ok &= (acc_rope.pass && pass_through_exact);
    }

    // -------------------------------------------------------------------------
    // Part A: QSA Sparse FlashDecoding (kv_budget = 2048 selected out of 16384!)
    // -------------------------------------------------------------------------
    {
        const int kv_cache_len = 16384;
        const int total_groups = kv_cache_len / kRatio;  // 4096
        std::vector<__nv_bfloat16> h_q(kHq * kD);
        std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(kv_cache_len) * kHkv * kD);
        std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(kv_cache_len) * kHkv * kD);
        for (auto& x : h_q) x = __float2bfloat16(dist(rng));
        for (auto& x : h_k) x = __float2bfloat16(dist(rng));
        for (auto& x : h_v) x = __float2bfloat16(dist(rng));

        // Select 512 distinct sparse groups in ascending order (simulating Indexer output)
        std::vector<int32_t> perm(total_groups);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<int32_t> h_top_groups(perm.begin(), perm.begin() + kTopGrp);
        std::sort(h_top_groups.begin(), h_top_groups.end());

        const double scale = 1.0 / std::sqrt(static_cast<double>(kD));
        std::vector<double> ref_dec;
        cpu_qsa_sparse_decode_ref(h_q, h_k, h_v, h_top_groups, ref_dec, kv_cache_len, scale);

        __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
        int32_t* d_top     = nullptr;
        void* d_ws         = nullptr;
        const std::size_t max_ws = qwen4::seq::qsa_sparse_decode_workspace_bytes(kHq, kD, 64);

        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_top, h_top_groups.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ws, max_ws));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_top, h_top_groups.data(), h_top_groups.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> got_out(kHq * kD);
        auto check_dec = [&](const char* label, auto&& fn) -> bool {
            CUDA_CHECK(cudaMemset(d_out, 0xFF, h_q.size() * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemset(d_ws, 0xFF, max_ws));
            fn(stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const auto acc = qwen4::judge::check_bf16_accuracy(got_out, ref_dec, 0.9999, 0.015, 0.015);
            std::printf("  [Acc] %-28s | %-4s (max=%.6f, cos=%.7f)\n",
                        label, acc.pass ? "PASS" : "FAIL", acc.max_abs_err, acc.cosine_similarity);
            return acc.pass;
        };

        ok &= check_dec("QSA Decode Naive (16 CTAs)", [&](cudaStream_t s) {
            qwen4::seq::qsa_sparse_decode_naive(d_q, d_k, d_v, d_top, d_out, kTopGrp, kv_cache_len, kHq, kHkv, kD, 0.0f, s);
        });
        ok &= check_dec("QSA FlashDecode SplitK=18", [&](cudaStream_t s) {
            qwen4::seq::qsa_sparse_decode(d_q, d_k, d_v, d_top, d_out, d_ws, kTopGrp, kv_cache_len, kHq, kHkv, kD, 18, 0.0f, s);
        });
        ok &= check_dec("QSA FlashDecode SplitK=36", [&](cudaStream_t s) {
            qwen4::seq::qsa_sparse_decode(d_q, d_k, d_v, d_top, d_out, d_ws, kTopGrp, kv_cache_len, kHq, kHkv, kD, 36, 0.0f, s);
        });

        // Cold L2 CUDA Graph benchmarks (kv_budget = 2048 -> 2 * 2048 * 2 * 256 * 2 B = 4.194 MB KV + 16 KB Q/O)
        const double kv_bytes =
            (2.0 * kBudget * kHkv * kD + 2.0 * kHq * kD) * sizeof(__nv_bfloat16) +
            static_cast<double>(kTopGrp) * sizeof(int32_t);

        auto t_naive = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
            qwen4::seq::qsa_sparse_decode_naive(d_q, d_k, d_v, d_top, d_out, kTopGrp, kv_cache_len, kHq, kHkv, kD, 0.0f, s);
        }, flusher, stream, 6, 40);
        auto t_s18 = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
            qwen4::seq::qsa_sparse_decode(d_q, d_k, d_v, d_top, d_out, d_ws, kTopGrp, kv_cache_len, kHq, kHkv, kD, 18, 0.0f, s);
        }, flusher, stream, 10, 80);
        auto t_s36 = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
            qwen4::seq::qsa_sparse_decode(d_q, d_k, d_v, d_top, d_out, d_ws, kTopGrp, kv_cache_len, kHq, kHkv, kD, 36, 0.0f, s);
        }, flusher, stream, 10, 80);
        // Also measure contiguous dense kv=2048 (top_groups = nullptr) for apples-to-apples vs torch.compile / FlashInfer
        auto t_dense18 = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
            qwen4::seq::qsa_sparse_decode(d_q, d_k, d_v, nullptr, d_out, d_ws, kTopGrp, kBudget, kHq, kHkv, kD, 18, 0.0f, s);
        }, flusher, stream, 10, 80);
        auto t_dense36 = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
            qwen4::seq::qsa_sparse_decode(d_q, d_k, d_v, nullptr, d_out, d_ws, kTopGrp, kBudget, kHq, kHkv, kD, 36, 0.0f, s);
        }, flusher, stream, 10, 80);

        auto print_dec = [&](const char* label, const TimingStats& ts) {
            const double bw  = (kv_bytes * 1e-9) / (ts.median_us * 1e-6);
            const double mbu = (bw / qwen4::hw::kBwD2dMeasuredGbs) * 100.0;
            std::printf("  [Perf] %-28s | med=%6.2f us | min=%6.2f us | BW=%6.2f GB/s | MBU=%5.1f%% D2D\n",
                        label, ts.median_us, ts.min_us, bw, mbu);
        };
        print_dec("Decode Naive (16 CTAs)", t_naive);
        print_dec("Sparse Decode SplitK=18", t_s18);
        print_dec("Sparse Decode SplitK=36", t_s36);
        print_dec("Dense  Decode SplitK=18", t_dense18);
        print_dec("Dense  Decode SplitK=36", t_dense36);
        std::printf("  -> Speedup vs naive: %.2fx | Target (HANDOFF.md): torch.compile 17.33 us (243 GB/s) / FlashInfer 22.06 us\n",
                    t_naive.median_us / std::min(t_s18.median_us, t_s36.median_us));

        CUDA_CHECK(cudaFree(d_ws));
        CUDA_CHECK(cudaFree(d_top));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_v));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_q));
    }

    // -------------------------------------------------------------------------
    // Part B: QSA Causal FlashAttention Prefill (sm_120a MMA, D=256, seq=2048/4096)
    // -------------------------------------------------------------------------
    {
        const int seq_max = 4096;
        std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(seq_max) * kHq * kD);
        std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(seq_max) * kHkv * kD);
        std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(seq_max) * kHkv * kD);
        for (auto& x : h_q) x = __float2bfloat16(dist(rng));
        for (auto& x : h_k) x = __float2bfloat16(dist(rng));
        for (auto& x : h_v) x = __float2bfloat16(dist(rng));

        __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        const double scale = 1.0 / std::sqrt(static_cast<double>(kD));

        auto verify_prefill = [&](int seq_len, const std::vector<int>& check_rows, const char* tag) -> bool {
            const std::size_t out_bytes = static_cast<std::size_t>(seq_len) * kHq * kD * sizeof(__nv_bfloat16);
            CUDA_CHECK(cudaMemset(d_out, 0xFF, out_bytes));
            qwen4::seq::qsa_flash_prefill_causal(d_q, d_k, d_v, d_out, seq_len, kHq, kHkv, kD, 0.0f, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> got_all(static_cast<std::size_t>(seq_len) * kHq * kD);
            CUDA_CHECK(cudaMemcpy(got_all.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));

            std::vector<__nv_bfloat16> got_sub(check_rows.size() * kHq * kD);
            for (std::size_t ri = 0; ri < check_rows.size(); ++ri) {
                const int tq = check_rows[ri];
                std::memcpy(got_sub.data() + ri * kHq * kD,
                            got_all.data() + static_cast<std::size_t>(tq) * kHq * kD,
                            kHq * kD * sizeof(__nv_bfloat16));
            }
            std::vector<double> ref_sub;
            cpu_qsa_causal_prefill_ref_rows(h_q, h_k, h_v, check_rows, ref_sub, scale);
            const auto acc = qwen4::judge::check_bf16_accuracy(got_sub, ref_sub, 0.9995, 0.02, 0.02);
            std::printf("  [Acc] %-28s | %-4s (max=%.6f, cos=%.7f, %zu rows x %d heads)\n",
                        tag, acc.pass ? "PASS" : "FAIL", acc.max_abs_err, acc.cosine_similarity,
                        check_rows.size(), kHq);
            return acc.pass;
        };

        // 1. Complete 100% check on non-multiple-of-64 sequence (seq = 259)
        std::vector<int> all_259(259);
        std::iota(all_259.begin(), all_259.end(), 0);
        ok &= verify_prefill(259, all_259, "FlashPrefill seq=259 (all)");

        // 2. Stratified boundary+interior check on seq = 2048 (tile boundaries, start, middle, end)
        std::vector<int> rows_2048 = {
            0, 1, 7, 15, 16, 31, 32, 63, 64, 65, 127, 128, 255, 511, 512,
            1023, 1024, 1535, 1983, 1984, 2000, 2015, 2016, 2031, 2046, 2047};
        ok &= verify_prefill(2048, rows_2048, "FlashPrefill seq=2048 (FP64)");

        // 3. Cold L2 CUDA Graph benchmarks at seq = 2048 and seq = 4096
        for (int seq_len : {2048, 4096}) {
            auto ts = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
                qwen4::seq::qsa_flash_prefill_causal(d_q, d_k, d_v, d_out, seq_len, kHq, kHkv, kD, 0.0f, s);
            }, flusher, stream, 4, (seq_len == 2048) ? 30 : 16);

            // Standard causal FlashAttention FLOPs = 0.5 * 4 * H_q * seq^2 * D = 2 * H_q * seq^2 * D
            const double flops  = 2.0 * static_cast<double>(kHq) * static_cast<double>(seq_len) *
                                  static_cast<double>(seq_len) * static_cast<double>(kD);
            const double tflops = (flops * 1e-12) / (ts.median_us * 1e-6);
            const double mfu    = (tflops / qwen4::hw::kTflopsBf16CublasLt) * 100.0;
            std::printf("  [Perf] FlashPrefill seq=%4d (D=256) | med=%7.1f us | min=%7.1f us | %5.2f TF | MFU=%5.1f%% BF16 (0 N*N!)\n",
                        seq_len, ts.median_us, ts.min_us, tflops, mfu);
        }
        std::printf("  -> Target (HANDOFF.md seq=2048): torch_sdpa 890.3 us (38.60 TF) / FlashInfer 892.8 us (38.49 TF)\n");

        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_v));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_q));
    }

    return ok;
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== qwen4-sm120 Iron Judge: Stage 3 Milestone B — Qwen Sparse Attention (3.4 ~ 3.5) ===\n");
    std::printf("Device: %s | CC %d.%d | SMs: %d | L2: %.1f MiB | SMEM/SM: %.1f KiB\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                static_cast<double>(prop.sharedMemPerMultiprocessor) / 1024.0);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    L2Flusher flusher(96ULL * 1024ULL * 1024ULL);

    bool all_pass = true;
    all_pass &= run_bench_3_4_indexer(flusher, stream);
    all_pass &= run_bench_3_5_attention(flusher, stream);

    std::printf("\n========================================================================================================\n");
    std::printf("Milestone B (QSA 3.4 ~ 3.5) Overall Accuracy Gate: %s\n", all_pass ? "PASS" : "FAIL");
    std::printf("========================================================================================================\n");

    CUDA_CHECK(cudaStreamDestroy(stream));
    return all_pass ? 0 : 2;
}
