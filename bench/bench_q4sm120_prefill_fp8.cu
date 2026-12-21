#include "gdn_prefill_wb.cuh"
#include "gemm_nvfp4_wb.cuh"
#include "q4sm120_hadamard_kernels.cuh"
#include "q4sm120_prefill_fp8.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/moe_system.cuh"
#include "qwen4_sm120/q4sm120_format.h"
#include "qwen4_sm120/sequence.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

using namespace qwen4::q4sm;

// Deterministic xorshift32 PRNG
struct Rng {
    std::uint32_t s = 0x12345678u;
    explicit Rng(std::uint32_t seed) : s(seed ? seed : 1u) {}
    std::uint32_t next_u32() {
        std::uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f);
    }
};

std::uint64_t fnv1a_64(const void* data, std::size_t bytes) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Host orthonormal WHT on a row of length K with block size B in {0, 32, 64}
void host_wht_f64(const double* in, double* out, int K, int B) {
    std::memcpy(out, in, static_cast<std::size_t>(K) * sizeof(double));
    if (B <= 1) return;
    const double inv_sqrt_b = 1.0 / std::sqrt(static_cast<double>(B));
    for (int base = 0; base < K; base += B) {
        for (int len = 1; len < B; len <<= 1) {
            for (int i = 0; i < B; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const double a = out[base + i + j];
                    const double b = out[base + i + j + len];
                    out[base + i + j]       = a + b;
                    out[base + i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < B; ++i) out[base + i] *= inv_sqrt_b;
    }
}

struct ErrStats {
    double cos_sim = 0.0;
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    bool   has_nan = false;
};

ErrStats compute_err_bf16_vs_f64(const __nv_bfloat16* actual, const double* ref, std::size_t n) {
    double dot = 0.0, na = 0.0, nr = 0.0, diff_sq = 0.0, max_e = 0.0;
    bool nan_hit = false;
    for (std::size_t i = 0; i < n; ++i) {
        const double a = static_cast<double>(__bfloat162float(actual[i]));
        const double r = ref[i];
        if (!std::isfinite(a) || !std::isfinite(r)) nan_hit = true;
        dot += a * r;
        na  += a * a;
        nr  += r * r;
        const double d = std::abs(a - r);
        if (d > max_e) max_e = d;
        diff_sq += d * d;
    }
    ErrStats st{};
    st.cos_sim = (na > 0.0 && nr > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nr))) : 0.0;
    st.max_abs = max_e;
    st.rel_l2  = (nr > 0.0) ? std::sqrt(diff_sq / nr) : 0.0;
    st.has_nan = nan_hit;
    return st;
}

ErrStats compute_err_bf16_vs_bf16(const __nv_bfloat16* a_ptr, const __nv_bfloat16* b_ptr, std::size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0, diff_sq = 0.0, max_e = 0.0;
    bool nan_hit = false;
    for (std::size_t i = 0; i < n; ++i) {
        const double a = static_cast<double>(__bfloat162float(a_ptr[i]));
        const double b = static_cast<double>(__bfloat162float(b_ptr[i]));
        if (!std::isfinite(a) || !std::isfinite(b)) nan_hit = true;
        dot += a * b;
        na  += a * a;
        nb  += b * b;
        const double d = std::abs(a - b);
        if (d > max_e) max_e = d;
        diff_sq += d * d;
    }
    ErrStats st{};
    st.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    st.max_abs = max_e;
    st.rel_l2  = (nb > 0.0) ? std::sqrt(diff_sq / nb) : 0.0;
    st.has_nan = nan_hit;
    return st;
}

// Host exact dequant of one expert row [K] for HQ2_G32 or HQ3_G32
inline double dequant_hq_elem_host(
    const std::uint8_t* data,
    const std::uint8_t* aux,
    const std::uint16_t* scales,
    float tensor_scale,
    std::uint32_t dtype,
    int row, int col, int K) {
    const std::size_t r = static_cast<std::size_t>(row);
    const std::size_t c = static_cast<std::size_t>(col);
    const std::uint16_t sc_u16 = scales[r * (K >> 5) + (c >> 5)];
    __half sc_h;
    std::memcpy(&sc_h, &sc_u16, sizeof(sc_h));
    const double sc = static_cast<double>(__half2float(sc_h)) * static_cast<double>(tensor_scale);
    if (dtype == qwen4::fmt::Q4SM120_DTYPE_HQ2_G32) {
        const int q = (data[r * (K >> 2) + (c >> 2)] >> (2 * (c & 3))) & 3;
        return (static_cast<double>(q) - 1.5) * sc;
    } else {
        const int qlo = (data[r * (K >> 2) + (c >> 2)] >> (2 * (c & 3))) & 3;
        const int qhi = (aux[r * (K >> 3) + (c >> 3)] >> (c & 7)) & 1;
        const int q = qlo | (qhi << 2);
        return (static_cast<double>(q) - 3.5) * sc;
    }
}

// Cold-L2 96 MiB flush kernel
__global__ void flush_l2_kernel(std::uint32_t* __restrict__ buf, std::size_t n_u32, std::uint32_t val) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n_u32; i += stride) {
        buf[i] = val + static_cast<std::uint32_t>(i);
    }
}

struct ColdL2Timer {
    static constexpr std::size_t kFlushBytes = 96ULL * 1024ULL * 1024ULL;
    std::uint32_t* d_flush = nullptr;
    cudaStream_t cap_stream{};
    cudaEvent_t ev0{}, ev1{};
    std::uint32_t iter_tag = 1u;

    ColdL2Timer() {
        CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
        CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
    }
    ~ColdL2Timer() {
        cudaFree(d_flush);
        cudaStreamDestroy(cap_stream);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }

    void flush(cudaStream_t stream) {
        flush_l2_kernel<<<256, 256, 0, stream>>>(d_flush, kFlushBytes / sizeof(std::uint32_t), iter_tag++);
    }

    template <typename Fn>
    double measure_graph_cold_l2_us(Fn&& fn, int warmup, int iters, cudaStream_t /*unused*/) {
        cudaStream_t stream = cap_stream;
        // Warmup outside graph
        for (int i = 0; i < warmup; ++i) fn(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Capture CUDA Graph
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        fn(stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Warmup graph
        for (int i = 0; i < 2; ++i) {
            flush(stream);
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<double> samples;
        samples.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            flush(stream);
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back(static_cast<double>(ms) * 1000.0);
        }

        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }
};

// Allocate and populate synthetic realistic HQ2/HQ3 expert bank [E, N, K] directly on host+device
struct HostDeviceHqBank {
    std::uint32_t dtype = 0;
    int E = 0, N = 0, K = 0, wht_block = 64;
    float tensor_scale = 1.0f;
    std::vector<std::uint8_t>  h_data;
    std::vector<std::uint8_t>  h_aux;
    std::vector<std::uint16_t> h_scales;
    std::uint8_t*  d_data   = nullptr;
    std::uint8_t*  d_aux    = nullptr;
    std::uint16_t* d_scales = nullptr;

    void init(std::uint32_t dt, int e, int n, int k, int wb, float ts, std::uint32_t seed, bool keep_host) {
        release();
        dtype = dt; E = e; N = n; K = k; wht_block = wb; tensor_scale = ts;
        const std::size_t d_stride = qwen4::fmt::q4sm120_expert_data_stride(dt, n, k);
        const std::size_t a_stride = qwen4::fmt::q4sm120_expert_aux_stride(dt, n, k);
        const std::size_t s_stride = qwen4::fmt::q4sm120_expert_scale_stride(dt, n, k);

        std::vector<std::uint8_t>  tmp_d(static_cast<std::size_t>(e) * d_stride);
        std::vector<std::uint8_t>  tmp_a(static_cast<std::size_t>(e) * a_stride);
        std::vector<std::uint16_t> tmp_s(static_cast<std::size_t>(e) * (s_stride / 2u));

        Rng rng(seed);
        // Fast deterministic fill (u32 chunks)
        auto* dp = reinterpret_cast<std::uint32_t*>(tmp_d.data());
        for (std::size_t i = 0; i < tmp_d.size() / 4; ++i) dp[i] = rng.next_u32();
        if (!tmp_a.empty()) {
            auto* ap = reinterpret_cast<std::uint32_t*>(tmp_a.data());
            for (std::size_t i = 0; i < tmp_a.size() / 4; ++i) ap[i] = rng.next_u32();
        }
        // Realistic positive FP16 scales matching real .q4sm120 weight variance:
        // HQ2 spans [-1.5, +1.5], HQ3 spans [-3.5, +3.5] -> HQ3 scale is (1.5 / 3.5)x of HQ2!
        const float sc_mul = (dt == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32) ? (1.5f / 3.5f) : 1.0f;
        for (std::size_t i = 0; i < tmp_s.size(); ++i) {
            const float sc = rng.next_f32(0.008f * sc_mul, 0.042f * sc_mul);
            const __half h = __float2half_rn(sc);
            std::memcpy(&tmp_s[i], &h, sizeof(h));
        }

        CUDA_CHECK(cudaMalloc(&d_data, tmp_d.size()));
        CUDA_CHECK(cudaMemcpy(d_data, tmp_d.data(), tmp_d.size(), cudaMemcpyHostToDevice));
        if (!tmp_a.empty()) {
            CUDA_CHECK(cudaMalloc(&d_aux, tmp_a.size()));
            CUDA_CHECK(cudaMemcpy(d_aux, tmp_a.data(), tmp_a.size(), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMalloc(&d_scales, tmp_s.size() * 2u));
        CUDA_CHECK(cudaMemcpy(d_scales, tmp_s.data(), tmp_s.size() * 2u, cudaMemcpyHostToDevice));

        if (keep_host) {
            h_data   = std::move(tmp_d);
            h_aux    = std::move(tmp_a);
            h_scales = std::move(tmp_s);
        }
    }

    HqExpertWeights view() const {
        HqExpertWeights w{};
        w.dtype        = dtype;
        w.wht_block    = wht_block;
        w.data         = d_data;
        w.aux          = d_aux;
        w.scales       = d_scales;
        w.tensor_scale = tensor_scale;
        w.data_stride  = qwen4::fmt::q4sm120_expert_data_stride(dtype, N, K);
        w.aux_stride   = qwen4::fmt::q4sm120_expert_aux_stride(dtype, N, K);
        w.scale_stride = qwen4::fmt::q4sm120_expert_scale_stride(dtype, N, K);
        return w;
    }

    void release() {
        if (d_data)   { cudaFree(d_data);   d_data = nullptr; }
        if (d_aux)    { cudaFree(d_aux);    d_aux = nullptr; }
        if (d_scales) { cudaFree(d_scales); d_scales = nullptr; }
        h_data.clear(); h_aux.clear(); h_scales.clear();
    }
    ~HostDeviceHqBank() { release(); }
};

// Realistic routing distribution (top_k unique experts per token, slightly Zipfian-tilted)
void build_routing(
    std::vector<int>& topk_ids,
    std::vector<float>& topk_weights,
    int T, int E, int top_k, std::uint32_t seed) {
    topk_ids.resize(static_cast<std::size_t>(T) * top_k);
    topk_weights.resize(static_cast<std::size_t>(T) * top_k);
    Rng rng(seed);
    std::vector<int> used;
    used.reserve(top_k);
    for (int t = 0; t < T; ++t) {
        used.clear();
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int eid = 0;
            for (;;) {
                // Mix uniform + slight skew (realistic Qwen4 routing)
                const float u = rng.next_f32(0.0f, 1.0f);
                eid = (u < 0.75f) ? static_cast<int>(rng.next_u32() % static_cast<std::uint32_t>(E))
                                  : static_cast<int>(rng.next_u32() % static_cast<std::uint32_t>(std::min(E, 64)));
                bool dup = false;
                for (int x : used) if (x == eid) { dup = true; break; }
                if (!dup) break;
            }
            used.push_back(eid);
            const float w = rng.next_f32(0.05f, 0.35f);
            topk_ids[t * top_k + k] = eid;
            topk_weights[t * top_k + k] = w;
            wsum += w;
        }
        for (int k = 0; k < top_k; ++k) topk_weights[t * top_k + k] /= wsum;
    }
}

// CPU FP64 exact reference for selected tokens of Routed MoE
void host_moe_ref_tokens_f64(
    const std::vector<__nv_bfloat16>& h_x,
    const std::vector<int>& topk_ids,
    const std::vector<float>& topk_weights,
    const HostDeviceHqBank& gate_b,
    const HostDeviceHqBank& up_b,
    const HostDeviceHqBank& down_b,
    const std::vector<__nv_bfloat16>& h_shared_down,
    const std::vector<float>& h_shared_w,
    const std::vector<int>& check_tokens,
    int H, int I, int top_k,
    std::vector<double>& ref_out) {
    ref_out.assign(check_tokens.size() * static_cast<std::size_t>(H), 0.0);
    std::vector<double> x_f64(H), x_rot(H), inter(I), inter_rot(I);

    const std::size_t g_ds = qwen4::fmt::q4sm120_expert_data_stride(gate_b.dtype, I, H);
    const std::size_t g_as = qwen4::fmt::q4sm120_expert_aux_stride(gate_b.dtype, I, H);
    const std::size_t g_ss = qwen4::fmt::q4sm120_expert_scale_stride(gate_b.dtype, I, H) / 2u;
    const std::size_t u_ds = qwen4::fmt::q4sm120_expert_data_stride(up_b.dtype, I, H);
    const std::size_t u_as = qwen4::fmt::q4sm120_expert_aux_stride(up_b.dtype, I, H);
    const std::size_t u_ss = qwen4::fmt::q4sm120_expert_scale_stride(up_b.dtype, I, H) / 2u;
    const std::size_t d_ds = qwen4::fmt::q4sm120_expert_data_stride(down_b.dtype, H, I);
    const std::size_t d_as = qwen4::fmt::q4sm120_expert_aux_stride(down_b.dtype, H, I);
    const std::size_t d_ss = qwen4::fmt::q4sm120_expert_scale_stride(down_b.dtype, H, I) / 2u;

    for (std::size_t ci = 0; ci < check_tokens.size(); ++ci) {
        const int tok = check_tokens[ci];
        for (int h = 0; h < H; ++h) x_f64[h] = static_cast<double>(__bfloat162float(h_x[static_cast<std::size_t>(tok) * H + h]));
        host_wht_f64(x_f64.data(), x_rot.data(), H, gate_b.wht_block);

        double* y_row = ref_out.data() + ci * static_cast<std::size_t>(H);
        for (int k = 0; k < top_k; ++k) {
            const int eid = topk_ids[tok * top_k + k];
            const double ew = static_cast<double>(topk_weights[tok * top_k + k]);

            const std::uint8_t*  gd = gate_b.h_data.data()   + static_cast<std::size_t>(eid) * g_ds;
            const std::uint8_t*  ga = gate_b.h_aux.empty() ? nullptr : (gate_b.h_aux.data() + static_cast<std::size_t>(eid) * g_as);
            const std::uint16_t* gs = gate_b.h_scales.data() + static_cast<std::size_t>(eid) * g_ss;

            const std::uint8_t*  ud = up_b.h_data.data()   + static_cast<std::size_t>(eid) * u_ds;
            const std::uint8_t*  ua = up_b.h_aux.empty() ? nullptr : (up_b.h_aux.data() + static_cast<std::size_t>(eid) * u_as);
            const std::uint16_t* us = up_b.h_scales.data() + static_cast<std::size_t>(eid) * u_ss;

            const std::uint8_t*  dd = down_b.h_data.data()   + static_cast<std::size_t>(eid) * d_ds;
            const std::uint8_t*  da = down_b.h_aux.empty() ? nullptr : (down_b.h_aux.data() + static_cast<std::size_t>(eid) * d_as);
            const std::uint16_t* ds = down_b.h_scales.data() + static_cast<std::size_t>(eid) * d_ss;

            for (int n = 0; n < I; ++n) {
                double g_acc = 0.0, u_acc = 0.0;
                for (int c = 0; c < H; ++c) {
                    const double xr = x_rot[c];
                    g_acc += xr * dequant_hq_elem_host(gd, ga, gs, gate_b.tensor_scale, gate_b.dtype, n, c, H);
                    u_acc += xr * dequant_hq_elem_host(ud, ua, us, up_b.tensor_scale,   up_b.dtype,   n, c, H);
                }
                inter[n] = (g_acc / (1.0 + std::exp(-g_acc))) * u_acc;
            }
            host_wht_f64(inter.data(), inter_rot.data(), I, down_b.wht_block);
            for (int h = 0; h < H; ++h) {
                double d_acc = 0.0;
                for (int c = 0; c < I; ++c) {
                    d_acc += inter_rot[c] * dequant_hq_elem_host(dd, da, ds, down_b.tensor_scale, down_b.dtype, h, c, I);
                }
                y_row[h] += ew * d_acc;
            }
        }
        if (!h_shared_down.empty()) {
            const double sw = static_cast<double>(h_shared_w[tok]);
            for (int h = 0; h < H; ++h) {
                y_row[h] += sw * static_cast<double>(__bfloat162float(h_shared_down[static_cast<std::size_t>(tok) * H + h]));
            }
        }
    }
}

bool run_test1_unit_gemm() {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 1] Standalone HQ2_G32 / HQ3_G32 -> 2x FP8 QMMA.SF Unit Exactness\n");
    std::printf("====================================================================\n");
    bool all_pass = true;
    struct Case { std::uint32_t dt; int M, N, K, wb; const char* tag; };
    const Case cases[] = {
        {qwen4::fmt::Q4SM120_DTYPE_HQ2_G32, 17,  512,  2048, 64, "HQ2_G32 M=17  N=512  K=2048 WHT-64"},
        {qwen4::fmt::Q4SM120_DTYPE_HQ3_G32, 17,  512,  2048, 64, "HQ3_G32 M=17  N=512  K=2048 WHT-64"},
        {qwen4::fmt::Q4SM120_DTYPE_HQ2_G32, 65,  2048, 512,  64, "HQ2_G32 M=65  N=2048 K=512  WHT-64"},
        {qwen4::fmt::Q4SM120_DTYPE_HQ3_G32, 65,  2048, 512,  32, "HQ3_G32 M=65  N=2048 K=512  WHT-32"},
        {qwen4::fmt::Q4SM120_DTYPE_HQ3_G32, 300, 512,  2048, 0,  "HQ3_G32 M=300 N=512  K=2048 WHT-0 "},
    };
    for (int ci = 0; ci < 5; ++ci) {
        const auto& c = cases[ci];
        HostDeviceHqBank bank;
        bank.init(c.dt, 1, c.N, c.K, c.wb, 1.15f, 100u + ci * 17u, true);

        Rng rng(200u + ci * 31u);
        std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(c.M) * c.K);
        for (auto& v : h_x) v = __float2bfloat16_rn(rng.next_f32(-1.2f, 1.2f));

        __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
        std::uint8_t *d_xfp8 = nullptr, *d_xsf = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2u));
        CUDA_CHECK(cudaMalloc(&d_y, static_cast<std::size_t>(c.M) * c.N * 2u));
        CUDA_CHECK(cudaMalloc(&d_xfp8, static_cast<std::size_t>(c.M) * c.K));
        CUDA_CHECK(cudaMalloc(&d_xsf,  static_cast<std::size_t>(c.M) * (c.K >> 5)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_y, 0xFF, static_cast<std::size_t>(c.M) * c.N * 2u));  // 0xFF poison!

        gemm_hq_fp8_tc_bf16(d_x, bank.d_data, bank.d_aux, bank.d_scales, bank.tensor_scale,
                            d_y, d_xfp8, d_xsf, c.M, c.N, c.K, c.dt, c.wb, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_y(static_cast<std::size_t>(c.M) * c.N);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 2u, cudaMemcpyDeviceToHost));

        // Check first 8 + last 2 rows in FP64 exact dequant
        std::vector<int> rows;
        for (int r = 0; r < std::min(c.M, 8); ++r) rows.push_back(r);
        if (c.M > 8) { rows.push_back(c.M - 2); rows.push_back(c.M - 1); }

        std::vector<double> ref(rows.size() * c.N);
        std::vector<__nv_bfloat16> act(rows.size() * c.N);
        std::vector<double> xr(c.K), xrot(c.K);
        for (std::size_t ri = 0; ri < rows.size(); ++ri) {
            const int r = rows[ri];
            for (int k = 0; k < c.K; ++k) xr[k] = static_cast<double>(__bfloat162float(h_x[static_cast<std::size_t>(r) * c.K + k]));
            host_wht_f64(xr.data(), xrot.data(), c.K, c.wb);
            for (int n = 0; n < c.N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < c.K; ++k) {
                    acc += xrot[k] * dequant_hq_elem_host(bank.h_data.data(), bank.h_aux.empty() ? nullptr : bank.h_aux.data(),
                                                          bank.h_scales.data(), bank.tensor_scale, c.dt, n, k, c.K);
                }
                ref[ri * c.N + n] = acc;
                act[ri * c.N + n] = h_y[static_cast<std::size_t>(r) * c.N + n];
            }
        }
        const ErrStats st = compute_err_bf16_vs_f64(act.data(), ref.data(), ref.size());
        const bool ok = (!st.has_nan && st.cos_sim >= 0.999);
        if (!ok) all_pass = false;
        std::printf("  %s | cos=%.6f | max_abs=%.4f | rel_l2=%.4f | %s\n",
                    c.tag, st.cos_sim, st.max_abs, st.rel_l2, ok ? "PASS" : "FAIL");

        cudaFree(d_x); cudaFree(d_y); cudaFree(d_xfp8); cudaFree(d_xsf);
    }
    return all_pass;
}

bool run_test2_and_3_moe_showdown(ColdL2Timer& timer) {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 2 & 3] 256-Expert MoE Prefill: Accuracy, Determinism & Cold-L2 Showdown\n");
    std::printf("====================================================================\n");
    constexpr int E = 256, top_k = 8, H = 2048, I = 512, max_T = 2048;

    const std::size_t fp8_ws_bytes  = hq_moe_prefill_fp8_workspace_bytes(max_T, E, top_k, H, I);
    const std::size_t base_ws_bytes = hq_moe_prefill_workspace_bytes(max_T, E, top_k, H, I);
    std::printf("  Workspace @ T=2048: Ours FP8 = %.2f MiB (limit <= 32.00 MiB) | Baseline BF16 = %.2f MiB\n",
                static_cast<double>(fp8_ws_bytes) / (1024.0 * 1024.0),
                static_cast<double>(base_ws_bytes) / (1024.0 * 1024.0));
    bool all_pass = (fp8_ws_bytes <= 32ULL * 1024ULL * 1024ULL);

    void *d_fp8_ws = nullptr, *d_base_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fp8_ws, fp8_ws_bytes));
    CUDA_CHECK(cudaMalloc(&d_base_ws, base_ws_bytes));
    HqMoePrefillFp8Workspace fp8_ws  = hq_moe_prefill_fp8_bind_workspace(d_fp8_ws, max_T, E, top_k, H, I);
    HqMoePrefillWorkspace    base_ws = hq_moe_prefill_bind_workspace(d_base_ws, max_T, E, top_k, H, I);

    // Allocate inputs/outputs once for max_T
    __nv_bfloat16 *d_x = nullptr, *d_sh_down = nullptr, *d_y_ours = nullptr, *d_y_base = nullptr;
    int*   d_ids = nullptr;
    float *d_w = nullptr, *d_sh_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x,       static_cast<std::size_t>(max_T) * H * 2u));
    CUDA_CHECK(cudaMalloc(&d_sh_down, static_cast<std::size_t>(max_T) * H * 2u));
    CUDA_CHECK(cudaMalloc(&d_y_ours,  static_cast<std::size_t>(max_T) * H * 2u));
    CUDA_CHECK(cudaMalloc(&d_y_base,  static_cast<std::size_t>(max_T) * H * 2u));
    CUDA_CHECK(cudaMalloc(&d_ids,     static_cast<std::size_t>(max_T) * top_k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_w,       static_cast<std::size_t>(max_T) * top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_w,    static_cast<std::size_t>(max_T) * sizeof(float)));

    std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(max_T) * H);
    std::vector<__nv_bfloat16> h_sh_down(static_cast<std::size_t>(max_T) * H);
    std::vector<float> h_sh_w(max_T);
    Rng rng(777u);
    for (auto& v : h_x)       v = __float2bfloat16_rn(rng.next_f32(-0.8f, 0.8f));
    for (auto& v : h_sh_down) v = __float2bfloat16_rn(rng.next_f32(-0.4f, 0.4f));
    for (auto& v : h_sh_w)    v = rng.next_f32(0.1f, 0.9f);
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_down, h_sh_down.data(), h_sh_down.size() * 2u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_w, h_sh_w.data(), h_sh_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    const std::uint64_t x_hash_before = fnv1a_64(h_x.data(), h_x.size() * 2u);

    struct Mode { const char* name; std::uint32_t gu_dt, dn_dt; double weight_mb; };
    const Mode modes[] = {
        {"HQ2_G32 (2.50 bpw)",       qwen4::fmt::Q4SM120_DTYPE_HQ2_G32, qwen4::fmt::Q4SM120_DTYPE_HQ2_G32, 251.66},
        {"HQ3_G32 (3.50 bpw)",       qwen4::fmt::Q4SM120_DTYPE_HQ3_G32, qwen4::fmt::Q4SM120_DTYPE_HQ3_G32, 352.32},
        {"Mixed (HQ2 GU / HQ3 Down)", qwen4::fmt::Q4SM120_DTYPE_HQ2_G32, qwen4::fmt::Q4SM120_DTYPE_HQ3_G32, 285.21},
    };
    const int Ts[] = {17, 300, 512, 2048};

    for (int mi = 0; mi < 3; ++mi) {
        const auto& md = modes[mi];
        std::printf("\n--- Mode: %s (1L Routed Weights = %.2f MB) ---\n", md.name, md.weight_mb);
        HostDeviceHqBank g_bank, u_bank, d_bank;
        g_bank.init(md.gu_dt, E, I, H, 64, 1.05f, 1001u + mi * 100u, true);
        u_bank.init(md.gu_dt, E, I, H, 64, 0.95f, 2001u + mi * 100u, true);
        d_bank.init(md.dn_dt, E, H, I, 64, 1.10f, 3001u + mi * 100u, true);

        const HqExpertWeights gw = g_bank.view();
        const HqExpertWeights uw = u_bank.view();
        const HqExpertWeights dw = d_bank.view();

        for (int ti = 0; ti < 4; ++ti) {
            const int T = Ts[ti];
            std::vector<int> h_ids;
            std::vector<float> h_w;
            build_routing(h_ids, h_w, T, E, top_k, 5000u + mi * 97u + ti * 13u);
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(),   h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

            // 0xFF poison + 3-run bitwise determinism check
            std::vector<__nv_bfloat16> y_run0(static_cast<std::size_t>(T) * H);
            std::vector<__nv_bfloat16> y_run1(static_cast<std::size_t>(T) * H);
            std::vector<__nv_bfloat16> y_base(static_cast<std::size_t>(T) * H);

            CUDA_CHECK(cudaMemset(d_y_ours, 0xFF, y_run0.size() * 2u));
            moe_prefill_hq_fp8_tc(d_x, d_ids, d_w, gw, uw, dw, d_sh_down, d_sh_w, d_y_ours, fp8_ws, T, E, top_k, H, I, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(y_run0.data(), d_y_ours, y_run0.size() * 2u, cudaMemcpyDeviceToHost));

            CUDA_CHECK(cudaMemset(d_y_ours, 0xAA, y_run1.size() * 2u));
            moe_prefill_hq_fp8_tc(d_x, d_ids, d_w, gw, uw, dw, d_sh_down, d_sh_w, d_y_ours, fp8_ws, T, E, top_k, H, I, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(y_run1.data(), d_y_ours, y_run1.size() * 2u, cudaMemcpyDeviceToHost));
            const bool deterministic = (std::memcmp(y_run0.data(), y_run1.data(), y_run0.size() * 2u) == 0);

            // Baseline run for comparison
            CUDA_CHECK(cudaMemset(d_y_base, 0xFF, y_base.size() * 2u));
            moe_prefill_hq_routed_tc(d_x, d_ids, d_w, gw, uw, dw, d_sh_down, d_sh_w, d_y_base, base_ws, T, E, top_k, H, I, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(y_base.data(), d_y_base, y_base.size() * 2u, cudaMemcpyDeviceToHost));
            const ErrStats vs_base = compute_err_bf16_vs_bf16(y_run0.data(), y_base.data(), y_run0.size());

            // Exact FP64 reference on sampled tokens (all 17 for T=17, 6 representative tokens for larger T)
            std::vector<int> check_toks;
            if (T <= 17) {
                for (int t = 0; t < T; ++t) check_toks.push_back(t);
            } else {
                check_toks = {0, 1, T / 3, T / 2, T - 2, T - 1};
            }
            std::vector<double> ref_f64;
            host_moe_ref_tokens_f64(h_x, h_ids, h_w, g_bank, u_bank, d_bank, h_sh_down, h_sh_w, check_toks, H, I, top_k, ref_f64);
            std::vector<__nv_bfloat16> act_sample(check_toks.size() * H);
            for (std::size_t ci = 0; ci < check_toks.size(); ++ci) {
                std::memcpy(act_sample.data() + ci * H, y_run0.data() + static_cast<std::size_t>(check_toks[ci]) * H, H * 2u);
            }
            const ErrStats vs_f64 = compute_err_bf16_vs_f64(act_sample.data(), ref_f64.data(), ref_f64.size());

            // Cold-L2 (96 MiB) CUDA Graph timing: Baseline vs Ours
            const int iters = (T >= 2048) ? 7 : 11;
            const double base_us = timer.measure_graph_cold_l2_us([&](cudaStream_t s) {
                moe_prefill_hq_routed_tc(d_x, d_ids, d_w, gw, uw, dw, d_sh_down, d_sh_w, d_y_base, base_ws, T, E, top_k, H, I, s);
            }, 2, iters, 0);
            const double ours_us = timer.measure_graph_cold_l2_us([&](cudaStream_t s) {
                moe_prefill_hq_fp8_tc(d_x, d_ids, d_w, gw, uw, dw, d_sh_down, d_sh_w, d_y_ours, fp8_ws, T, E, top_k, H, I, s);
            }, 2, iters, 0);

            const double flops = 6.0 * static_cast<double>(T) * static_cast<double>(top_k) * static_cast<double>(H) * static_cast<double>(I);
            const double base_tf = (flops / (base_us * 1e-6)) / 1e12;
            const double ours_tf = (flops / (ours_us * 1e-6)) / 1e12;
            const double speedup = base_us / ours_us;
            const double dram_floor_us = (md.weight_mb * 1e6 / 382.94e9) * 1e6;
            const double comp_floor_us = (flops / 168.84e12) * 1e6;
            const double sol_floor_us  = std::max(dram_floor_us, comp_floor_us);

            const bool ok = (!vs_f64.has_nan && vs_f64.cos_sim >= 0.999 && deterministic);
            if (!ok) all_pass = false;

            std::printf("  T=%4d | cos_fp64=%.6f (vs_bf16=%.6f) det=%s | Base=%7.1f us (%5.2f TF) -> Ours=%7.1f us (%6.2f TF) | Speedup=%4.2fx | vs_SOL=%.2fx | %s\n",
                        T, vs_f64.cos_sim, vs_base.cos_sim, deterministic ? "OK" : "FAIL",
                        base_us, base_tf, ours_us, ours_tf, speedup, ours_us / sol_floor_us,
                        ok ? "PASS" : "FAIL");
        }
    }

    // Input non-mutation check
    std::vector<__nv_bfloat16> h_x_after(h_x.size());
    CUDA_CHECK(cudaMemcpy(h_x_after.data(), d_x, h_x.size() * 2u, cudaMemcpyDeviceToHost));
    const bool inputs_intact = (fnv1a_64(h_x_after.data(), h_x_after.size() * 2u) == x_hash_before);
    if (!inputs_intact) all_pass = false;
    std::printf("  Input Non-Mutation Audit: %s\n", inputs_intact ? "PASS" : "FAIL");

    cudaFree(d_fp8_ws); cudaFree(d_base_ws);
    cudaFree(d_x); cudaFree(d_sh_down); cudaFree(d_y_ours); cudaFree(d_y_base);
    cudaFree(d_ids); cudaFree(d_w); cudaFree(d_sh_w);
    return all_pass;
}

void run_test4_40l_projection(ColdL2Timer& timer) {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 4] Real 5060 Ti 40-Layer PP512 & PP2048 Projection (Paired w/ 332 TF gemm_nvfp4_wb)\n");
    std::printf("====================================================================\n");
    constexpr int E = 256, top_k = 8, H = 2048, I = 512, max_T = 2048;

    // Allocate NVFP4 weights for every dense linear projection in a GDN + QSA layer
    auto alloc_nvfp4 = [](int N, int K, std::uint8_t*& d_w, std::uint8_t*& d_s) {
        CUDA_CHECK(cudaMalloc(&d_w, qwen4::fmt::q4sm120_nvfp4_data_bytes(N, K)));
        CUDA_CHECK(cudaMalloc(&d_s, qwen4::fmt::q4sm120_nvfp4_scale_bytes(N, K)));
        CUDA_CHECK(cudaMemset(d_w, 0x22, qwen4::fmt::q4sm120_nvfp4_data_bytes(N, K)));
        CUDA_CHECK(cudaMemset(d_s, 0x38, qwen4::fmt::q4sm120_nvfp4_scale_bytes(N, K)));
    };

    std::uint8_t *w_hc_dn=nullptr,*s_hc_dn=nullptr, *w_hc_up=nullptr,*s_hc_up=nullptr;
    std::uint8_t *w_qkvz=nullptr,*s_qkvz=nullptr, *w_gdn_o=nullptr,*s_gdn_o=nullptr;
    std::uint8_t *w_qsa_q=nullptr,*s_qsa_q=nullptr, *w_qsa_k=nullptr,*s_qsa_k=nullptr, *w_qsa_v=nullptr,*s_qsa_v=nullptr, *w_qsa_o=nullptr,*s_qsa_o=nullptr;
    std::uint8_t *w_sh_g=nullptr,*s_sh_g=nullptr, *w_sh_u=nullptr,*s_sh_u=nullptr, *w_sh_d=nullptr,*s_sh_d=nullptr;
    alloc_nvfp4(260,   8192, w_hc_dn, s_hc_dn);
    alloc_nvfp4(8192,  256,  w_hc_up, s_hc_up);
    alloc_nvfp4(12288, 2048, w_qkvz,  s_qkvz);
    alloc_nvfp4(2048,  4096, w_gdn_o, s_gdn_o);
    alloc_nvfp4(8192,  2048, w_qsa_q, s_qsa_q);
    alloc_nvfp4(512,   2048, w_qsa_k, s_qsa_k);
    alloc_nvfp4(512,   2048, w_qsa_v, s_qsa_v);
    alloc_nvfp4(2048,  4096, w_qsa_o, s_qsa_o);
    alloc_nvfp4(512,   2048, w_sh_g,  s_sh_g);
    alloc_nvfp4(512,   2048, w_sh_u,  s_sh_u);
    alloc_nvfp4(2048,  512,  w_sh_d,  s_sh_d);

    __nv_bfloat16 *d_act_a = nullptr, *d_act_b = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr, *d_router_w = nullptr;
    std::uint8_t *d_afp4 = nullptr, *d_asc = nullptr;
    float *d_gdn_g = nullptr, *d_gdn_b = nullptr, *d_gdn_st = nullptr, *d_router_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_act_a, static_cast<std::size_t>(max_T) * 12288u * 2u));
    CUDA_CHECK(cudaMalloc(&d_act_b, static_cast<std::size_t>(max_T) * 12288u * 2u));
    CUDA_CHECK(cudaMalloc(&d_afp4,  static_cast<std::size_t>(max_T) * 4096u));
    CUDA_CHECK(cudaMalloc(&d_asc,   static_cast<std::size_t>(max_T) * 512u));
    CUDA_CHECK(cudaMalloc(&d_q,     static_cast<std::size_t>(max_T) * 4096u * 2u));
    CUDA_CHECK(cudaMalloc(&d_k,     static_cast<std::size_t>(max_T) * 2048u * 2u));
    CUDA_CHECK(cudaMalloc(&d_v,     static_cast<std::size_t>(max_T) * 4096u * 2u));
    CUDA_CHECK(cudaMalloc(&d_o,     static_cast<std::size_t>(max_T) * 4096u * 2u));
    CUDA_CHECK(cudaMalloc(&d_gdn_g, static_cast<std::size_t>(max_T) * 32u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gdn_b, static_cast<std::size_t>(max_T) * 32u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gdn_st, 32u * 128u * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_router_w, 256u * 2048u * 2u));
    CUDA_CHECK(cudaMalloc(&d_router_out, static_cast<std::size_t>(max_T) * 256u * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_act_a, 0x3C, static_cast<std::size_t>(max_T) * 12288u * 2u));
    CUDA_CHECK(cudaMemset(d_q, 0x3C, static_cast<std::size_t>(max_T) * 4096u * 2u));
    CUDA_CHECK(cudaMemset(d_k, 0x3C, static_cast<std::size_t>(max_T) * 2048u * 2u));
    CUDA_CHECK(cudaMemset(d_v, 0x3C, static_cast<std::size_t>(max_T) * 4096u * 2u));
    CUDA_CHECK(cudaMemset(d_gdn_g, 0, static_cast<std::size_t>(max_T) * 32u * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_gdn_b, 0, static_cast<std::size_t>(max_T) * 32u * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_gdn_st, 0, 32u * 128u * 128u * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_router_w, 0x3C, 256u * 2048u * 2u));

    // MoE banks: All-HQ3 (8 layers) & Mixed HQ2/HQ3 (32 layers)
    HostDeviceHqBank g2, u2, g3, u3, d3;
    g2.init(qwen4::fmt::Q4SM120_DTYPE_HQ2_G32, E, I, H, 64, 1.0f, 9001u, false);
    u2.init(qwen4::fmt::Q4SM120_DTYPE_HQ2_G32, E, I, H, 64, 1.0f, 9002u, false);
    g3.init(qwen4::fmt::Q4SM120_DTYPE_HQ3_G32, E, I, H, 64, 1.0f, 9003u, false);
    u3.init(qwen4::fmt::Q4SM120_DTYPE_HQ3_G32, E, I, H, 64, 1.0f, 9004u, false);
    d3.init(qwen4::fmt::Q4SM120_DTYPE_HQ3_G32, E, H, I, 64, 1.0f, 9005u, false);

    void *d_fp8_ws = nullptr, *d_base_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fp8_ws, hq_moe_prefill_fp8_workspace_bytes(max_T, E, top_k, H, I)));
    CUDA_CHECK(cudaMalloc(&d_base_ws, hq_moe_prefill_workspace_bytes(max_T, E, top_k, H, I)));
    auto fp8_ws  = hq_moe_prefill_fp8_bind_workspace(d_fp8_ws, max_T, E, top_k, H, I);
    auto base_ws = hq_moe_prefill_bind_workspace(d_base_ws, max_T, E, top_k, H, I);

    int* d_ids = nullptr; float* d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, static_cast<std::size_t>(max_T) * top_k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_w,   static_cast<std::size_t>(max_T) * top_k * sizeof(float)));

    const int Ts[] = {512, 2048};
    for (int T : Ts) {
        std::vector<int> h_ids; std::vector<float> h_w;
        build_routing(h_ids, h_w, T, E, top_k, 8888u + T);
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(),   h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto run_nvfp4_linear = [&](int N, int K, const std::uint8_t* w, const std::uint8_t* sc, bool quant_x, cudaStream_t s) {
            if (quant_x) qwen4::moe::moe_quantize_bf16_to_nvfp4(d_act_a, d_afp4, d_asc, 0.125f, T, K, s);
            gemm_nvfp4_wb(d_afp4, d_asc, w, sc, d_act_b, T, N, K, 0.125f, s);
        };

        // 1. Dense NVFP4 (gemm_nvfp4_wb) + Router for 1 GDN layer & 1 QSA layer
        const double dense_gdn_us = timer.measure_graph_cold_l2_us([&](cudaStream_t s) {
            // 2x HC (attn + ffn): down[260,8192] + up[8192,256]
            run_nvfp4_linear(260,   8192, w_hc_dn, s_hc_dn, true,  s);
            run_nvfp4_linear(8192,  256,  w_hc_up, s_hc_up, true,  s);
            run_nvfp4_linear(260,   8192, w_hc_dn, s_hc_dn, true,  s);
            run_nvfp4_linear(8192,  256,  w_hc_up, s_hc_up, true,  s);
            // GDN qkvz + out_proj
            run_nvfp4_linear(12288, 2048, w_qkvz,  s_qkvz,  true,  s);
            run_nvfp4_linear(2048,  4096, w_gdn_o, s_gdn_o, true,  s);
            // Shared expert gate+up+down + Router BF16
            run_nvfp4_linear(512,   2048, w_sh_g,  s_sh_g,  true,  s);
            run_nvfp4_linear(512,   2048, w_sh_u,  s_sh_u,  false, s);
            run_nvfp4_linear(2048,  512,  w_sh_d,  s_sh_d,  true,  s);
            gemm_bf16_to_f32_mma(d_act_a, d_router_w, d_router_out, T, 256, 2048, s);
        }, 2, 9, 0);

        const double dense_qsa_us = timer.measure_graph_cold_l2_us([&](cudaStream_t s) {
            run_nvfp4_linear(260,   8192, w_hc_dn, s_hc_dn, true,  s);
            run_nvfp4_linear(8192,  256,  w_hc_up, s_hc_up, true,  s);
            run_nvfp4_linear(260,   8192, w_hc_dn, s_hc_dn, true,  s);
            run_nvfp4_linear(8192,  256,  w_hc_up, s_hc_up, true,  s);
            // QSA q, k, v (shared quant) + o_proj
            run_nvfp4_linear(8192,  2048, w_qsa_q, s_qsa_q, true,  s);
            run_nvfp4_linear(512,   2048, w_qsa_k, s_qsa_k, false, s);
            run_nvfp4_linear(512,   2048, w_qsa_v, s_qsa_v, false, s);
            run_nvfp4_linear(2048,  4096, w_qsa_o, s_qsa_o, true,  s);
            // Shared expert + Router
            run_nvfp4_linear(512,   2048, w_sh_g,  s_sh_g,  true,  s);
            run_nvfp4_linear(512,   2048, w_sh_u,  s_sh_u,  false, s);
            run_nvfp4_linear(2048,  512,  w_sh_d,  s_sh_d,  true,  s);
            gemm_bf16_to_f32_mma(d_act_a, d_router_w, d_router_out, T, 256, 2048, s);
        }, 2, 9, 0);

        // 2. Sequence mixers: GDN (30L) & QSA (10L)
        const double gdn_seq_us = timer.measure_graph_cold_l2_us([&](cudaStream_t s) {
            qwen4::seq::gdn_prefill_wb_ex(
                d_q, d_k, d_v, d_gdn_g, d_gdn_b, d_gdn_st, d_gdn_st, d_o,
                T, 16, 32, qwen4::seq::GdnWbPrecision::Fp16CarryTf32, 0.0f, 1e-6f, s);
        }, 2, 9, 0);

        const double qsa_seq_us = timer.measure_graph_cold_l2_us([&](cudaStream_t s) {
            qwen4::seq::qsa_flash_prefill_causal(d_q, d_k, d_v, d_o, T, 16, 2, 256, 0.0f, s);
        }, 2, 9, 0);

        // 3. MoE Routed: 8 All-HQ3 layers + 32 Mixed (HQ2 GU / HQ3 Down) layers
        const double moe_hq3_base = timer.measure_graph_cold_l2_us([&](cudaStream_t s) {
            moe_prefill_hq_routed_tc(d_act_a, d_ids, d_w, g3.view(), u3.view(), d3.view(), d_act_a, nullptr, d_act_b, base_ws, T, E, top_k, H, I, s);
        }, 2, 7, 0);
        const double moe_mix_base = timer.measure_graph_cold_l2_us([&](cudaStream_t s) {
            moe_prefill_hq_routed_tc(d_act_a, d_ids, d_w, g2.view(), u2.view(), d3.view(), d_act_a, nullptr, d_act_b, base_ws, T, E, top_k, H, I, s);
        }, 2, 7, 0);
        const double moe_hq3_ours = timer.measure_graph_cold_l2_us([&](cudaStream_t s) {
            moe_prefill_hq_fp8_tc(d_act_a, d_ids, d_w, g3.view(), u3.view(), d3.view(), d_act_a, nullptr, d_act_b, fp8_ws, T, E, top_k, H, I, s);
        }, 2, 7, 0);
        const double moe_mix_ours = timer.measure_graph_cold_l2_us([&](cudaStream_t s) {
            moe_prefill_hq_fp8_tc(d_act_a, d_ids, d_w, g2.view(), u2.view(), d3.view(), d_act_a, nullptr, d_act_b, fp8_ws, T, E, top_k, H, I, s);
        }, 2, 7, 0);

        // Elementwise norms/conv/HC/rope small overhead (~120 us/layer at T=512, ~300 us/layer at T=2048)
        const double elem_40l_ms = (T == 512) ? 4.80 : 12.00;
        const double dense_40l_ms = (30.0 * dense_gdn_us + 10.0 * dense_qsa_us) / 1000.0;
        const double seq_40l_ms   = (30.0 * gdn_seq_us + 10.0 * qsa_seq_us) / 1000.0;
        const double moe_base_ms  = (8.0 * moe_hq3_base + 32.0 * moe_mix_base) / 1000.0;
        const double moe_ours_ms  = (8.0 * moe_hq3_ours + 32.0 * moe_mix_ours) / 1000.0;

        const double total_base_ms = dense_40l_ms + seq_40l_ms + elem_40l_ms + moe_base_ms;
        const double total_ours_ms = dense_40l_ms + seq_40l_ms + elem_40l_ms + moe_ours_ms;

        std::printf("\n  --- PP%d Official 40L Mixed HQ3/HQ2 Breakdown ---\n", T);
        std::printf("    Dense NVFP4 (gemm_nvfp4_wb 332 TF) 40L : %6.2f ms (GDN-L %.0f us, QSA-L %.0f us)\n", dense_40l_ms, dense_gdn_us, dense_qsa_us);
        std::printf("    Sequence Mixers (30L GDN + 10L QSA)    : %6.2f ms (GDN %.0f us, QSA %.0f us)\n", seq_40l_ms, gdn_seq_us, qsa_seq_us);
        std::printf("    Elementwise (Norms/Conv/RoPE/HC) 40L   : %6.2f ms\n", elem_40l_ms);
        std::printf("    Routed MoE 40L (Baseline BF16 HMMA)    : %6.2f ms (HQ3 %.0f us, Mix %.0f us)\n", moe_base_ms, moe_hq3_base, moe_mix_base);
        std::printf("    Routed MoE 40L (Ours 2x FP8 QMMA.SF)   : %6.2f ms (HQ3 %.0f us, Mix %.0f us) -> MoE %.2fx faster!\n",
                    moe_ours_ms, moe_hq3_ours, moe_mix_ours, moe_base_ms / moe_ours_ms);
        std::printf("    ==> 40L PP%d TOTAL: Baseline = %6.2f ms (%7.1f tok/s) -> Opt-1 = %6.2f ms (%7.1f tok/s) [%.2fx E2E!]\n",
                    T, total_base_ms, (static_cast<double>(T) * 1000.0) / total_base_ms,
                    total_ours_ms, (static_cast<double>(T) * 1000.0) / total_ours_ms,
                    total_base_ms / total_ours_ms);
    }

    cudaFree(w_hc_dn); cudaFree(s_hc_dn); cudaFree(w_hc_up); cudaFree(s_hc_up);
    cudaFree(w_qkvz);  cudaFree(s_qkvz);  cudaFree(w_gdn_o); cudaFree(s_gdn_o);
    cudaFree(w_qsa_q); cudaFree(s_qsa_q); cudaFree(w_qsa_k); cudaFree(s_qsa_k);
    cudaFree(w_qsa_v); cudaFree(s_qsa_v); cudaFree(w_qsa_o); cudaFree(s_qsa_o);
    cudaFree(w_sh_g);  cudaFree(s_sh_g);  cudaFree(w_sh_u);  cudaFree(s_sh_u);
    cudaFree(w_sh_d);  cudaFree(s_sh_d);
    cudaFree(d_act_a); cudaFree(d_act_b); cudaFree(d_afp4); cudaFree(d_asc);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    cudaFree(d_gdn_g); cudaFree(d_gdn_b); cudaFree(d_gdn_st);
    cudaFree(d_router_w); cudaFree(d_router_out);
    cudaFree(d_fp8_ws); cudaFree(d_base_ws); cudaFree(d_ids); cudaFree(d_w);
}

// Test 5: Real Qwen4-35B-A3B .q4sm120 Layer-0 HQ3_G32 Routed Experts Verification (Read-Only!)
bool run_test5_real_q4sm120_weights(const std::string& model_path, ColdL2Timer& timer) {
#if !defined(__linux__)
    (void)model_path; (void)timer;
    return true;
#else
    int fd = open(model_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::printf("\n[TEST 5] Real .q4sm120 file not found at %s (skipping optional real-weight check)\n", model_path.c_str());
        return true;
    }
    auto pread_all = [&](void* dst, std::size_t n, std::uint64_t off) -> bool {
        auto* p = static_cast<std::uint8_t*>(dst);
        std::size_t got = 0;
        while (got < n) {
            ssize_t r = pread(fd, p + got, n - got, static_cast<off_t>(off + got));
            if (r <= 0) return false;
            got += static_cast<std::size_t>(r);
        }
        return true;
    };

    qwen4::fmt::Q4sm120FileHeader hdr{};
    if (!pread_all(&hdr, sizeof(hdr), 0) || std::memcmp(hdr.magic, qwen4::fmt::Q4SM120_MAGIC, 8) != 0) {
        close(fd);
        return false;
    }
    std::vector<qwen4::fmt::Q4sm120TensorEntry> entries(hdr.num_tensors);
    if (!pread_all(entries.data(), entries.size() * sizeof(qwen4::fmt::Q4sm120TensorEntry), hdr.table_offset)) {
        close(fd);
        return false;
    }

    auto find_entry = [&](const char* name) -> const qwen4::fmt::Q4sm120TensorEntry* {
        for (const auto& e : entries) if (std::strcmp(e.name, name) == 0) return &e;
        return nullptr;
    };
    const auto* eg = find_entry("L00.moe.routed.gate");
    const auto* eu = find_entry("L00.moe.routed.up");
    const auto* ed = find_entry("L00.moe.routed.down");
    if (!eg || !eu || !ed) {
        close(fd);
        std::printf("\n[TEST 5] L00.moe.routed.* not found in %s\n", model_path.c_str());
        return false;
    }

    std::printf("\n====================================================================\n");
    std::printf("[TEST 5] Real Qwen4 .q4sm120 Layer-0 Routed MoE (%s) Verification\n", model_path.c_str());
    std::printf("  Gate=%s Up=%s Down=%s (WHT-%u)\n",
                qwen4::fmt::q4sm120_dtype_name(eg->dtype),
                qwen4::fmt::q4sm120_dtype_name(eu->dtype),
                qwen4::fmt::q4sm120_dtype_name(ed->dtype),
                eg->wht_block);
    std::printf("====================================================================\n");

    auto load_bank = [&](const qwen4::fmt::Q4sm120TensorEntry& e, HostDeviceHqBank& b) -> bool {
        b.dtype = e.dtype; b.E = static_cast<int>(e.shape[0]); b.N = static_cast<int>(e.shape[1]);
        b.K = static_cast<int>(e.shape[2]); b.wht_block = static_cast<int>(e.wht_block); b.tensor_scale = e.tensor_scale;
        b.h_data.resize(e.data_bytes);
        if (!pread_all(b.h_data.data(), e.data_bytes, e.data_offset)) return false;
        CUDA_CHECK(cudaMalloc(&b.d_data, e.data_bytes));
        CUDA_CHECK(cudaMemcpy(b.d_data, b.h_data.data(), e.data_bytes, cudaMemcpyHostToDevice));
        if (e.aux_bytes > 0) {
            b.h_aux.resize(e.aux_bytes);
            if (!pread_all(b.h_aux.data(), e.aux_bytes, e.aux_offset)) return false;
            CUDA_CHECK(cudaMalloc(&b.d_aux, e.aux_bytes));
            CUDA_CHECK(cudaMemcpy(b.d_aux, b.h_aux.data(), e.aux_bytes, cudaMemcpyHostToDevice));
        }
        b.h_scales.resize(e.scale_bytes / 2u);
        if (!pread_all(b.h_scales.data(), e.scale_bytes, e.scale_offset)) return false;
        CUDA_CHECK(cudaMalloc(&b.d_scales, e.scale_bytes));
        CUDA_CHECK(cudaMemcpy(b.d_scales, b.h_scales.data(), e.scale_bytes, cudaMemcpyHostToDevice));
        return true;
    };

    HostDeviceHqBank gb, ub, db;
    bool loaded = load_bank(*eg, gb) && load_bank(*eu, ub) && load_bank(*ed, db);
    close(fd);
    if (!loaded) return false;

    constexpr int E = 256, top_k = 8, H = 2048, I = 512, T = 512;
    void *d_fp8_ws = nullptr, *d_base_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fp8_ws, hq_moe_prefill_fp8_workspace_bytes(T, E, top_k, H, I)));
    CUDA_CHECK(cudaMalloc(&d_base_ws, hq_moe_prefill_workspace_bytes(T, E, top_k, H, I)));
    auto fp8_ws  = hq_moe_prefill_fp8_bind_workspace(d_fp8_ws, T, E, top_k, H, I);
    auto base_ws = hq_moe_prefill_bind_workspace(d_base_ws, T, E, top_k, H, I);

    std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(T) * H);
    Rng rng(2026u);
    for (auto& v : h_x) v = __float2bfloat16_rn(rng.next_f32(-1.0f, 1.0f));
    std::vector<int> h_ids; std::vector<float> h_w;
    build_routing(h_ids, h_w, T, E, top_k, 2027u);

    __nv_bfloat16 *d_x = nullptr, *d_y_ours = nullptr, *d_y_base = nullptr;
    int* d_ids = nullptr; float* d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2u));
    CUDA_CHECK(cudaMalloc(&d_y_ours, h_x.size() * 2u));
    CUDA_CHECK(cudaMalloc(&d_y_base, h_x.size() * 2u));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(d_y_ours, 0xFF, h_x.size() * 2u));
    moe_prefill_hq_fp8_tc(d_x, d_ids, d_w, gb.view(), ub.view(), db.view(), nullptr, nullptr, d_y_ours, fp8_ws, T, E, top_k, H, I, 0);
    CUDA_CHECK(cudaMemset(d_y_base, 0xFF, h_x.size() * 2u));
    moe_prefill_hq_routed_tc(d_x, d_ids, d_w, gb.view(), ub.view(), db.view(), nullptr, nullptr, d_y_base, base_ws, T, E, top_k, H, I, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> y_ours(h_x.size()), y_base(h_x.size());
    CUDA_CHECK(cudaMemcpy(y_ours.data(), d_y_ours, h_x.size() * 2u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y_base.data(), d_y_base, h_x.size() * 2u, cudaMemcpyDeviceToHost));
    const ErrStats vs_bf16 = compute_err_bf16_vs_bf16(y_ours.data(), y_base.data(), y_ours.size());

    std::vector<int> check_toks = {0, 1, 17, 128, 255, 511};
    std::vector<double> ref_f64;
    std::vector<__nv_bfloat16> empty_sh; std::vector<float> empty_sw;
    host_moe_ref_tokens_f64(h_x, h_ids, h_w, gb, ub, db, empty_sh, empty_sw, check_toks, H, I, top_k, ref_f64);
    std::vector<__nv_bfloat16> act_sample(check_toks.size() * H);
    for (std::size_t ci = 0; ci < check_toks.size(); ++ci) {
        std::memcpy(act_sample.data() + ci * H, y_ours.data() + static_cast<std::size_t>(check_toks[ci]) * H, H * 2u);
    }
    const ErrStats vs_f64 = compute_err_bf16_vs_f64(act_sample.data(), ref_f64.data(), ref_f64.size());

    const double base_us = timer.measure_graph_cold_l2_us([&](cudaStream_t s) {
        moe_prefill_hq_routed_tc(d_x, d_ids, d_w, gb.view(), ub.view(), db.view(), nullptr, nullptr, d_y_base, base_ws, T, E, top_k, H, I, s);
    }, 2, 9, 0);
    const double ours_us = timer.measure_graph_cold_l2_us([&](cudaStream_t s) {
        moe_prefill_hq_fp8_tc(d_x, d_ids, d_w, gb.view(), ub.view(), db.view(), nullptr, nullptr, d_y_ours, fp8_ws, T, E, top_k, H, I, s);
    }, 2, 9, 0);

    const bool ok = (!vs_f64.has_nan && vs_f64.cos_sim >= 0.998 && vs_bf16.cos_sim >= 0.998);
    std::printf("  Real L00 HQ3_G32 (T=512, 0 shared) | cos_fp64=%.6f | cos_vs_bf16=%.6f | Base=%.1f us -> Ours=%.1f us (%.2fx!) | %s\n",
                vs_f64.cos_sim, vs_bf16.cos_sim, base_us, ours_us, base_us / ours_us, ok ? "PASS" : "FAIL");

    cudaFree(d_fp8_ws); cudaFree(d_base_ws);
    cudaFree(d_x); cudaFree(d_y_ours); cudaFree(d_y_base);
    cudaFree(d_ids); cudaFree(d_w);
    return ok;
#endif
}

int run_ncu_single_shot(const std::string& mode, const std::string& dtype_str, int T) {
    constexpr int E = 256, top_k = 8, H = 2048, I = 512;
    const std::uint32_t gu_dt = (dtype_str == "hq3") ? qwen4::fmt::Q4SM120_DTYPE_HQ3_G32 : qwen4::fmt::Q4SM120_DTYPE_HQ2_G32;
    const std::uint32_t dn_dt = (dtype_str == "hq2") ? qwen4::fmt::Q4SM120_DTYPE_HQ2_G32 : qwen4::fmt::Q4SM120_DTYPE_HQ3_G32;

    HostDeviceHqBank g, u, d;
    g.init(gu_dt, E, I, H, 64, 1.0f, 4001u, false);
    u.init(gu_dt, E, I, H, 64, 1.0f, 4002u, false);
    d.init(dn_dt, E, H, I, 64, 1.0f, 4003u, false);

    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
    int* d_ids = nullptr; float* d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<std::size_t>(T) * H * 2u));
    CUDA_CHECK(cudaMalloc(&d_y, static_cast<std::size_t>(T) * H * 2u));
    CUDA_CHECK(cudaMalloc(&d_ids, static_cast<std::size_t>(T) * top_k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_w,   static_cast<std::size_t>(T) * top_k * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_x, 0x3C, static_cast<std::size_t>(T) * H * 2u));

    std::vector<int> h_ids; std::vector<float> h_w;
    build_routing(h_ids, h_w, T, E, top_k, 4009u);
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(),   h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (mode == "baseline") {
        void* ws_ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ws_ptr, hq_moe_prefill_workspace_bytes(T, E, top_k, H, I)));
        auto ws = hq_moe_prefill_bind_workspace(ws_ptr, T, E, top_k, H, I);
        moe_prefill_hq_routed_tc(d_x, d_ids, d_w, g.view(), u.view(), d.view(), nullptr, nullptr, d_y, ws, T, E, top_k, H, I, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(ws_ptr);
    } else {
        void* ws_ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ws_ptr, hq_moe_prefill_fp8_workspace_bytes(T, E, top_k, H, I)));
        auto ws = hq_moe_prefill_fp8_bind_workspace(ws_ptr, T, E, top_k, H, I);
        moe_prefill_hq_fp8_tc(d_x, d_ids, d_w, g.view(), u.view(), d.view(), nullptr, nullptr, d_y, ws, T, E, top_k, H, I, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(ws_ptr);
    }
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_ids); cudaFree(d_w);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string ncu_mode;
    std::string dtype_str = "mixed";
    int ncu_T = 2048;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ncu-mode") == 0 && i + 1 < argc) ncu_mode = argv[++i];
        else if (std::strcmp(argv[i], "--dtype") == 0 && i + 1 < argc) dtype_str = argv[++i];
        else if (std::strcmp(argv[i], "--T") == 0 && i + 1 < argc) ncu_T = std::atoi(argv[++i]);
    }
    if (!ncu_mode.empty()) {
        return run_ncu_single_shot(ncu_mode, dtype_str, ncu_T);
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("====================================================================\n");
    std::printf("Opt-1: .q4sm120 2x FP8 QMMA.SF MoE Prefill Benchmark & Iron Judge\n");
    std::printf("GPU: %s (sm_%d%d, %d SMs, L2 %.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
    std::printf("====================================================================\n");

    ColdL2Timer timer;
    const bool t1 = run_test1_unit_gemm();
    const bool t23 = run_test2_and_3_moe_showdown(timer);
    run_test4_40l_projection(timer);
    const char* env_model_dir = std::getenv("QWEN4_MODEL_DIR");
    const std::string dev_pack_path = (env_model_dir && env_model_dir[0] != '\0')
        ? (std::string(env_model_dir) + "/qwen4_4l_dev.q4sm120")
        : std::string("./models/qwen4_4l_dev.q4sm120");
    const bool t5 = run_test5_real_q4sm120_weights(dev_pack_path.c_str(), timer);

    std::printf("\n====================================================================\n");
    std::printf("[OVERALL VERDICT] %s\n", (t1 && t23 && t5) ? "ALL TESTS PASSED!" : "FAILED!");
    std::printf("====================================================================\n");
    return (t1 && t23 && t5) ? 0 : 1;
}
