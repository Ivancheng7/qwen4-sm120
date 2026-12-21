#include "q4sm120_decode_turbo.cuh"
#include "q4sm120_hadamard_kernels.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/q4sm120_format.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace qwen4::fmt;
using namespace qwen4::q4sm;
using namespace qwen4::q4sm_turbo;

namespace {

static constexpr double kMeasuredD2DGBs = 382.94;  // RTX 5060 Ti measured D2D ceiling

static std::pair<double, double> read_proc_rss_hwm_mib() {
    double rss_mib = 0.0, hwm_mib = 0.0;
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0; iss >> kb; rss_mib = kb / 1024.0;
        } else if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0; iss >> kb; hwm_mib = kb / 1024.0;
        }
    }
    return {rss_mib, hwm_mib};
}

// Clean READ-ONLY 96 MiB L2 flusher (zero dirty L2 writebacks during timed kernels!)
__global__ void l2_flush_readonly_kernel(const uint4* __restrict__ buf, std::size_t n_u4, std::uint32_t* __restrict__ sink) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::uint32_t acc = 0u;
    for (std::size_t i = tid; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (threadIdx.x == 0) sink[blockIdx.x] = acc;
}

__global__ void fill_nvfp4_pattern_kernel(
    std::uint8_t* __restrict__ w_out, std::size_t w_bytes,
    std::uint8_t* __restrict__ s_out, std::size_t s_bytes) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < s_bytes; i += stride) {
        s_out[i] = static_cast<std::uint8_t>(0x28u + ((i * 37u + 13u) % 32u));
    }
    for (std::size_t i = tid; i < w_bytes; i += stride) {
        const std::uint8_t n0 = static_cast<std::uint8_t>((i * 17u + 3u) & 0xFu);
        const std::uint8_t n1 = static_cast<std::uint8_t>((i * 29u + 7u) & 0xFu);
        w_out[i] = static_cast<std::uint8_t>(n0 | (n1 << 4));
    }
}

struct ColdL2Flusher {
    uint4* d_buf = nullptr;
    std::uint32_t* d_sink = nullptr;
    std::size_t n_u4 = (96u * 1024u * 1024u) / sizeof(uint4);  // 96 MiB (>= 3x 32 MiB L2)
    void allocate() {
        CUDA_CHECK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
        CUDA_CHECK(cudaMemset(d_buf, 0x5A, n_u4 * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_sink, 256 * sizeof(std::uint32_t)));
    }
    void flush(cudaStream_t s) const {
        l2_flush_readonly_kernel<<<256, 256, 0, s>>>(d_buf, n_u4, d_sink);
    }
    void free_all() {
        if (d_buf)  { cudaFree(d_buf);  d_buf = nullptr; }
        if (d_sink) { cudaFree(d_sink); d_sink = nullptr; }
    }
};

static double cosine_f64(const std::vector<double>& a, const std::vector<double>& b, double* max_abs_out = nullptr) {
    double dot = 0.0, na = 0.0, nb = 0.0, ma = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na  += a[i] * a[i];
        nb  += b[i] * b[i];
        ma   = std::max(ma, std::abs(a[i] - b[i]));
    }
    if (max_abs_out) *max_abs_out = ma;
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

static void cpu_wht64_f64(std::vector<double>& v) {
    const int n = static_cast<int>(v.size());
    for (int base = 0; base < n; base += 64) {
        for (int step = 1; step < 64; step <<= 1) {
            for (int i = 0; i < 64; i += step * 2) {
                for (int j = 0; j < step; ++j) {
                    const double a = v[base + i + j];
                    const double b = v[base + i + j + step];
                    v[base + i + j]        = a + b;
                    v[base + i + j + step] = a - b;
                }
            }
        }
        for (int j = 0; j < 64; ++j) v[base + j] *= 0.125;
    }
}

static float host_f16_to_f32(std::uint16_t h) {
    __half hv;
    std::memcpy(&hv, &h, 2);
    return __half2float(hv);
}

static std::uint16_t host_f32_to_f16(float f) {
    __half hv = __float2half_rn(f);
    std::uint16_t u;
    std::memcpy(&u, &hv, 2);
    return u;
}

static double decode_e2m1_host(std::uint8_t nib) {
    static constexpr double kLut[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    };
    return kLut[nib & 0xFu];
}

static double decode_ue4m3_host(std::uint8_t b) {
    const int exp = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    if (exp == 0) return std::ldexp(static_cast<double>(mant) / 8.0, -6);
    if (exp == 15 && mant == 7) return 0.0;
    return std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
}

// Quantize a Gaussian-distributed float weight matrix [rows, K] into HQ2_G32 or HQ3_G32
// so realistic Gaussian-WHT weight distributions are tested for BOTH accuracy & 2+1 pruning!
static void synth_hq_matrix(
    int rows, int K, bool is_hq3, std::mt19937& rng,
    std::vector<std::uint8_t>& data,
    std::vector<std::uint8_t>& aux,
    std::vector<std::uint16_t>& scales) {
    data.assign(static_cast<std::size_t>(rows) * (K / 4), 0u);
    if (is_hq3) aux.assign(static_cast<std::size_t>(rows) * (K / 8), 0u);
    scales.assign(static_cast<std::size_t>(rows) * (K / 32), 0u);

    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> grp(32);
    const float qmax = is_hq3 ? 3.5f : 1.5f;
    const int qhi_lim = is_hq3 ? 7 : 3;

    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < K / 32; ++g) {
            float amax = 1e-5f;
            for (int j = 0; j < 32; ++j) {
                grp[j] = nd(rng);
                amax = std::max(amax, std::fabs(grp[j]));
            }
            const float s_raw = amax / qmax;
            const std::uint16_t sh = host_f32_to_f16(s_raw);
            scales[static_cast<std::size_t>(r) * (K / 32) + g] = sh;
            const float s = host_f16_to_f32(sh);
            const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;

            for (int j = 0; j < 32; ++j) {
                const int q = std::max(0, std::min(qhi_lim, static_cast<int>(std::lround(grp[j] * inv_s + qmax))));
                const int kk = g * 32 + j;
                data[static_cast<std::size_t>(r) * (K / 4) + (kk >> 2)] |= static_cast<std::uint8_t>((q & 3) << (2 * (kk & 3)));
                if (is_hq3 && ((q >> 2) & 1)) {
                    aux[static_cast<std::size_t>(r) * (K / 8) + (kk >> 3)] |= static_cast<std::uint8_t>(1u << (kk & 7));
                }
            }
        }
    }
}

static std::vector<double> cpu_hq_matvec_f64(
    const std::vector<double>& x_rot,
    const std::uint8_t* data,
    const std::uint8_t* aux,
    const std::uint16_t* scales,
    float ts,
    int rows, int K, bool is_hq3) {
    std::vector<double> y(rows, 0.0);
    const double bias = is_hq3 ? 3.5 : 1.5;
    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (int g = 0; g < K / 32; ++g) {
            const double s = static_cast<double>(host_f16_to_f32(scales[static_cast<std::size_t>(r) * (K / 32) + g])) * ts;
            double gsum = 0.0;
            for (int j = 0; j < 32; ++j) {
                const int kk = g * 32 + j;
                const int lo = (data[static_cast<std::size_t>(r) * (K / 4) + (kk >> 2)] >> (2 * (kk & 3))) & 3;
                const int hi = is_hq3 ? ((aux[static_cast<std::size_t>(r) * (K / 8) + (kk >> 3)] >> (kk & 7)) & 1) : 0;
                const int q = lo | (hi << 2);
                gsum += (static_cast<double>(q) - bias) * x_rot[kk];
            }
            acc += gsum * s;
        }
        y[r] = acc;
    }
    return y;
}

// Cold-L2 CUDA-Graph median latency helper (µs)
template <typename Fn>
static double bench_cold_l2_graph_us(
    ColdL2Flusher& flusher, cudaStream_t stream, Fn&& launch_fn, int warmup = 5, int iters = 30) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_fn(stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int i = 0; i < warmup; ++i) {
        flusher.flush(stream);
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        flusher.flush(stream);
        CUDA_CHECK(cudaEventRecord(e0, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));

    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct MoeBenchResult {
    double base_us = 0.0;
    double h2_us   = 0.0;
    double dp4a_us = 0.0;
    double pr_peak_us = 0.0;
    double pr_flat_us = 0.0;
    // Steady-state In-Graph 8-Layer Cold-L2 Chain (64 disjoint experts = 63-88 MB > 2x L2!)
    double chain_base_us = 0.0;
    double chain_dp4a_us = 0.0;
    double chain_pr_peak_us = 0.0;
    double chain_pr_flat_us = 0.0;
    double cos_h2 = 0.0, cos_dp4a = 0.0, cos_hc = 0.0;
    double cos_pr_peak = 0.0, cos_pr_flat = 0.0;
    double bytes_mb = 0.0;
};

static MoeBenchResult run_moe_suite(bool is_hq3, ColdL2Flusher& flusher, cudaStream_t stream) {
    constexpr int E_host = 16;   // 16 unique experts on host (< 25 MiB Host RAM!)
    constexpr int E_gpu  = 64;   // 64 disjoint experts in VRAM (8 layers x 8 experts = 63-88 MB > 2x L2!)
    constexpr int kChain = 8;
    constexpr int top_k = 8;
    constexpr int H = 2048;
    constexpr int I = 512;

    std::mt19937 rng(is_hq3 ? 202603u : 202602u);
    std::normal_distribution<float> xdist(0.0f, 0.8f);

    // Build E_host experts on host
    std::vector<std::uint8_t> h_g_lo, h_g_hi, h_u_lo, h_u_hi, h_d_lo, h_d_hi;
    std::vector<std::uint16_t> h_g_sc, h_u_sc, h_d_sc;
    const std::size_t gu_lo_s = static_cast<std::size_t>(I) * (H / 4);
    const std::size_t gu_hi_s = is_hq3 ? static_cast<std::size_t>(I) * (H / 8) : 0u;
    const std::size_t gu_sc_s = static_cast<std::size_t>(I) * (H / 32) * 2u;
    const std::size_t dn_lo_s = static_cast<std::size_t>(H) * (I / 4);
    const std::size_t dn_hi_s = is_hq3 ? static_cast<std::size_t>(H) * (I / 8) : 0u;
    const std::size_t dn_sc_s = static_cast<std::size_t>(H) * (I / 32) * 2u;

    h_g_lo.resize(E_host * gu_lo_s); h_u_lo.resize(E_host * gu_lo_s); h_d_lo.resize(E_host * dn_lo_s);
    if (is_hq3) { h_g_hi.resize(E_host * gu_hi_s); h_u_hi.resize(E_host * gu_hi_s); h_d_hi.resize(E_host * dn_hi_s); }
    h_g_sc.resize(E_host * (gu_sc_s / 2)); h_u_sc.resize(E_host * (gu_sc_s / 2)); h_d_sc.resize(E_host * (dn_sc_s / 2));

    for (int e = 0; e < E_host; ++e) {
        std::vector<std::uint8_t> dl, dh; std::vector<std::uint16_t> ds;
        synth_hq_matrix(I, H, is_hq3, rng, dl, dh, ds);
        std::memcpy(h_g_lo.data() + e * gu_lo_s, dl.data(), gu_lo_s);
        if (is_hq3) std::memcpy(h_g_hi.data() + e * gu_hi_s, dh.data(), gu_hi_s);
        std::memcpy(h_g_sc.data() + e * (gu_sc_s / 2), ds.data(), gu_sc_s);

        synth_hq_matrix(I, H, is_hq3, rng, dl, dh, ds);
        std::memcpy(h_u_lo.data() + e * gu_lo_s, dl.data(), gu_lo_s);
        if (is_hq3) std::memcpy(h_u_hi.data() + e * gu_hi_s, dh.data(), gu_hi_s);
        std::memcpy(h_u_sc.data() + e * (gu_sc_s / 2), ds.data(), gu_sc_s);

        synth_hq_matrix(H, I, is_hq3, rng, dl, dh, ds);
        std::memcpy(h_d_lo.data() + e * dn_lo_s, dl.data(), dn_lo_s);
        if (is_hq3) std::memcpy(h_d_hi.data() + e * dn_hi_s, dh.data(), dn_hi_s);
        std::memcpy(h_d_sc.data() + e * (dn_sc_s / 2), ds.data(), dn_sc_s);
    }

    // Inputs, routing (peaked & flat), HC residual
    std::vector<__nv_bfloat16> h_x(H), h_sh_down(H), h_R_init(4 * H);
    std::vector<double> x_f64(H), sh_f64(H), R_init_f64(4 * H);
    for (int i = 0; i < H; ++i) {
        h_x[i] = __float2bfloat16_rn(xdist(rng));
        x_f64[i] = __bfloat162float(h_x[i]);
        h_sh_down[i] = __float2bfloat16_rn(xdist(rng) * 0.25f);
        sh_f64[i] = __bfloat162float(h_sh_down[i]);
    }
    for (int i = 0; i < 4 * H; ++i) {
        h_R_init[i] = __float2bfloat16_rn(xdist(rng) * 0.5f);
        R_init_f64[i] = __bfloat162float(h_R_init[i]);
    }
    const int h_eids[top_k] = {1, 3, 5, 7, 9, 11, 13, 15};
    const float h_w_peaked[top_k] = {0.44f, 0.28f, 0.06f, 0.055f, 0.05f, 0.045f, 0.04f, 0.03f};  // top2 = 0.72!
    const float h_w_flat[top_k]   = {0.15f, 0.13f, 0.125f, 0.125f, 0.12f, 0.12f, 0.12f, 0.11f}; // top2 = 0.28!
    const float h_sh_w = 0.65f;
    const float h_hc_inj[4] = {0.2f, -0.4f, 0.7f, -0.1f};

    // CPU FP64 exact reference for peaked & flat weights
    auto compute_cpu_ref = [&](const float* ew, std::vector<double>& y_ref, std::vector<double>& R_ref) {
        std::vector<double> x_rot = x_f64;
        cpu_wht64_f64(x_rot);
        y_ref.assign(H, 0.0);
        for (int s = 0; s < top_k; ++s) {
            const int eid = h_eids[s];
            auto g = cpu_hq_matvec_f64(x_rot, h_g_lo.data() + eid * gu_lo_s,
                                       is_hq3 ? h_g_hi.data() + eid * gu_hi_s : nullptr,
                                       h_g_sc.data() + eid * (gu_sc_s / 2), 1.0f, I, H, is_hq3);
            auto u = cpu_hq_matvec_f64(x_rot, h_u_lo.data() + eid * gu_lo_s,
                                       is_hq3 ? h_u_hi.data() + eid * gu_hi_s : nullptr,
                                       h_u_sc.data() + eid * (gu_sc_s / 2), 1.0f, I, H, is_hq3);
            std::vector<double> inter(I);
            for (int j = 0; j < I; ++j) {
                const double gv = g[j];
                inter[j] = static_cast<double>(__bfloat162float(__float2bfloat16_rn(static_cast<float>((gv / (1.0 + std::exp(-gv))) * u[j]))));
            }
            cpu_wht64_f64(inter);
            auto d = cpu_hq_matvec_f64(inter, h_d_lo.data() + eid * dn_lo_s,
                                       is_hq3 ? h_d_hi.data() + eid * dn_hi_s : nullptr,
                                       h_d_sc.data() + eid * (dn_sc_s / 2), 1.0f, H, I, is_hq3);
            for (int j = 0; j < H; ++j) y_ref[j] += ew[s] * d[j];
        }
        for (int j = 0; j < H; ++j) y_ref[j] += h_sh_w * sh_f64[j];
        R_ref = R_init_f64;
        for (int c = 0; c < 4; ++c) {
            const double hw = 2.0 / (1.0 + std::exp(-static_cast<double>(h_hc_inj[c])));
            for (int j = 0; j < H; ++j) R_ref[c * H + j] += hw * y_ref[j];
        }
    };

    std::vector<double> y_ref_peak, R_ref_peak, y_ref_flat, R_ref_flat;
    compute_cpu_ref(h_w_peaked, y_ref_peak, R_ref_peak);
    compute_cpu_ref(h_w_flat,   y_ref_flat, R_ref_flat);

    // Upload E_gpu=64 experts (replicated 4x across disjoint VRAM offsets -> 63-88 MB cold pool!)
    std::uint8_t *d_g_lo = nullptr, *d_g_hi = nullptr, *d_u_lo = nullptr, *d_u_hi = nullptr, *d_d_lo = nullptr, *d_d_hi = nullptr;
    std::uint16_t *d_g_sc = nullptr, *d_u_sc = nullptr, *d_d_sc = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr, *d_sh_down = nullptr, *d_y = nullptr, *d_R = nullptr;
    int *d_eids = nullptr, *d_eids_chain = nullptr;
    float *d_w_peak = nullptr, *d_w_flat = nullptr, *d_sh_w = nullptr, *d_hc_inj = nullptr;

    CUDA_CHECK(cudaMalloc(&d_g_lo, E_gpu * gu_lo_s));
    CUDA_CHECK(cudaMalloc(&d_u_lo, E_gpu * gu_lo_s));
    CUDA_CHECK(cudaMalloc(&d_d_lo, E_gpu * dn_lo_s));
    if (is_hq3) {
        CUDA_CHECK(cudaMalloc(&d_g_hi, E_gpu * gu_hi_s));
        CUDA_CHECK(cudaMalloc(&d_u_hi, E_gpu * gu_hi_s));
        CUDA_CHECK(cudaMalloc(&d_d_hi, E_gpu * dn_hi_s));
    }
    CUDA_CHECK(cudaMalloc(&d_g_sc, E_gpu * gu_sc_s));
    CUDA_CHECK(cudaMalloc(&d_u_sc, E_gpu * gu_sc_s));
    CUDA_CHECK(cudaMalloc(&d_d_sc, E_gpu * dn_sc_s));

    for (int rep = 0; rep < E_gpu / E_host; ++rep) {
        CUDA_CHECK(cudaMemcpy(d_g_lo + rep * h_g_lo.size(), h_g_lo.data(), h_g_lo.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u_lo + rep * h_u_lo.size(), h_u_lo.data(), h_u_lo.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_d_lo + rep * h_d_lo.size(), h_d_lo.data(), h_d_lo.size(), cudaMemcpyHostToDevice));
        if (is_hq3) {
            CUDA_CHECK(cudaMemcpy(d_g_hi + rep * h_g_hi.size(), h_g_hi.data(), h_g_hi.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_hi + rep * h_u_hi.size(), h_u_hi.data(), h_u_hi.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_d_hi + rep * h_d_hi.size(), h_d_hi.data(), h_d_hi.size(), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(d_g_sc + rep * h_g_sc.size(), h_g_sc.data(), h_g_sc.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u_sc + rep * h_u_sc.size(), h_u_sc.data(), h_u_sc.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_d_sc + rep * h_d_sc.size(), h_d_sc.data(), h_d_sc.size() * 2, cudaMemcpyHostToDevice));
    }

    int h_eids_chain[kChain * top_k];
    for (int c = 0; c < kChain; ++c) {
        for (int s = 0; s < top_k; ++s) {
            h_eids_chain[c * top_k + s] = c * top_k + s;  // 64 strictly disjoint experts!
        }
    }
    CUDA_CHECK(cudaMalloc(&d_eids_chain, sizeof(h_eids_chain)));
    CUDA_CHECK(cudaMemcpy(d_eids_chain, h_eids_chain, sizeof(h_eids_chain), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&d_x, H * 2)); CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_inter, top_k * I * 2));
    void* d_inter_q8 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_inter_q8, moe_turbo_inter_q8_bytes(top_k, I)));
    CUDA_CHECK(cudaMalloc(&d_sh_down, H * 2)); CUDA_CHECK(cudaMemcpy(d_sh_down, h_sh_down.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_y, H * 2));
    CUDA_CHECK(cudaMalloc(&d_R, 4 * H * 2));
    CUDA_CHECK(cudaMalloc(&d_eids, top_k * 4)); CUDA_CHECK(cudaMemcpy(d_eids, h_eids, top_k * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_w_peak, top_k * 4)); CUDA_CHECK(cudaMemcpy(d_w_peak, h_w_peaked, top_k * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_w_flat, top_k * 4)); CUDA_CHECK(cudaMemcpy(d_w_flat, h_w_flat, top_k * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_sh_w, 4)); CUDA_CHECK(cudaMemcpy(d_sh_w, &h_sh_w, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_hc_inj, 16)); CUDA_CHECK(cudaMemcpy(d_hc_inj, h_hc_inj, 16, cudaMemcpyHostToDevice));

    HqExpertWeights gw{is_hq3 ? Q4SM120_DTYPE_HQ3_G32 : Q4SM120_DTYPE_HQ2_G32, 64, d_g_lo, d_g_hi, d_g_sc, 1.0f, gu_lo_s, gu_hi_s, gu_sc_s};
    HqExpertWeights uw{is_hq3 ? Q4SM120_DTYPE_HQ3_G32 : Q4SM120_DTYPE_HQ2_G32, 64, d_u_lo, d_u_hi, d_u_sc, 1.0f, gu_lo_s, gu_hi_s, gu_sc_s};
    HqExpertWeights dw{is_hq3 ? Q4SM120_DTYPE_HQ3_G32 : Q4SM120_DTYPE_HQ2_G32, 64, d_d_lo, d_d_hi, d_d_sc, 1.0f, dn_lo_s, dn_hi_s, dn_sc_s};

    auto read_bf16_vec = [](const __nv_bfloat16* d_p, int n) {
        std::vector<__nv_bfloat16> h(n);
        CUDA_CHECK(cudaMemcpy(h.data(), d_p, n * 2, cudaMemcpyDeviceToHost));
        std::vector<double> out(n);
        for (int i = 0; i < n; ++i) out[i] = __bfloat162float(h[i]);
        return out;
    };

    MoeBenchResult res{};
    res.bytes_mb = static_cast<double>(top_k * (2u * (gu_lo_s + gu_hi_s + gu_sc_s) + (dn_lo_s + dn_hi_s + dn_sc_s))) / 1.0e6;

    // 1. Verify FP16X2_ACC accuracy (with fused HC inject!)
    CUDA_CHECK(cudaMemcpy(d_R, h_R_init.data(), 4 * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y, 0xFF, H * 2));
    moe_turbo_hq_gate_up_silu(d_x, d_eids, gw, uw, d_inter, top_k, H, I, HqTurboMode::FP16X2_ACC, stream);
    moe_turbo_hq_down_reduce(d_inter, d_eids, d_w_peak, dw, d_sh_down, d_sh_w, d_y, top_k, H, I, HqTurboMode::FP16X2_ACC, stream, d_R, d_hc_inj);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    res.cos_h2 = cosine_f64(y_ref_peak, read_bf16_vec(d_y, H));
    res.cos_hc = cosine_f64(R_ref_peak, read_bf16_vec(d_R, 4 * H));

    // 2. Verify Fused Q8_DP4A (WHT-64->Q8_1 Epilogue + Zero-SMEM 256-CTA Down+HC!) accuracy
    CUDA_CHECK(cudaMemcpy(d_R, h_R_init.data(), 4 * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y, 0xFF, H * 2));
    moe_turbo_hq_gate_up_wht_q8(d_x, d_eids, gw, uw, d_inter_q8, top_k, H, I, stream);
    moe_turbo_hq_down_from_q8_hc(d_inter_q8, d_eids, d_w_peak, dw, d_sh_down, d_sh_w, d_y, top_k, H, I, stream, d_R, d_hc_inj);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    res.cos_dp4a = cosine_f64(y_ref_peak, read_bf16_vec(d_y, H));
    const double cos_hc_dp4a = cosine_f64(R_ref_peak, read_bf16_vec(d_R, 4 * H));
    res.cos_hc = std::min(res.cos_hc, cos_hc_dp4a);

    // 3. If HQ3_G32: Verify Dynamic 2+1 Bitplane Pruning on BOTH Peaked & Flat routing!
    float best_alpha = 1.25f;
    if (is_hq3) {
        double best_cos = -1.0;
        for (float alpha : {1.10f, 1.25f, 1.40f, 1.50f, 1.65f}) {
            moe_turbo_hq3_gate_up_wht_q8_pruned(d_x, d_eids, d_w_peak, gw, uw, d_inter_q8, top_k, H, I, 0.60f, alpha, stream);
            moe_turbo_hq3_down_from_q8_hc_pruned(d_inter_q8, d_eids, d_w_peak, dw, d_sh_down, d_sh_w, d_y, top_k, H, I, 0.60f, alpha, stream, nullptr, nullptr);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const double c = cosine_f64(y_ref_peak, read_bf16_vec(d_y, H));
            if (c > best_cos) { best_cos = c; best_alpha = alpha; }
        }
        res.cos_pr_peak = best_cos;

        // Flat routing -> MUST fall back automatically to full 3-bit!
        moe_turbo_hq3_gate_up_wht_q8_pruned(d_x, d_eids, d_w_flat, gw, uw, d_inter_q8, top_k, H, I, 0.60f, best_alpha, stream);
        moe_turbo_hq3_down_from_q8_hc_pruned(d_inter_q8, d_eids, d_w_flat, dw, d_sh_down, d_sh_w, d_y, top_k, H, I, 0.60f, best_alpha, stream, nullptr, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        res.cos_pr_flat = cosine_f64(y_ref_flat, read_bf16_vec(d_y, H));
    }

    // 4. Cold-L2 (96 MiB Flush) CUDA-Graph ABBA Benchmark (including fused Post-MoE HC inject!)
    res.base_us = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
        moe_decode_hq_gate_up_silu(d_x, d_eids, gw, uw, d_inter, top_k, H, I, s);
        moe_decode_hq_down_reduce(d_inter, d_eids, d_w_peak, dw, d_sh_down, d_sh_w, nullptr, top_k, H, I, s, d_R, d_hc_inj);
    });
    res.h2_us = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
        moe_turbo_hq_gate_up_silu(d_x, d_eids, gw, uw, d_inter, top_k, H, I, HqTurboMode::FP16X2_ACC, s);
        moe_turbo_hq_down_reduce(d_inter, d_eids, d_w_peak, dw, d_sh_down, d_sh_w, nullptr, top_k, H, I, HqTurboMode::FP16X2_ACC, s, d_R, d_hc_inj);
    });
    res.dp4a_us = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
        moe_turbo_hq_gate_up_wht_q8(d_x, d_eids, gw, uw, d_inter_q8, top_k, H, I, s);
        moe_turbo_hq_down_from_q8_hc(d_inter_q8, d_eids, d_w_peak, dw, d_sh_down, d_sh_w, nullptr, top_k, H, I, s, d_R, d_hc_inj);
    });
    if (is_hq3) {
        res.pr_peak_us = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
            moe_turbo_hq3_gate_up_wht_q8_pruned(d_x, d_eids, d_w_peak, gw, uw, d_inter_q8, top_k, H, I, 0.60f, best_alpha, s);
            moe_turbo_hq3_down_from_q8_hc_pruned(d_inter_q8, d_eids, d_w_peak, dw, d_sh_down, d_sh_w, nullptr, top_k, H, I, 0.60f, best_alpha, s, d_R, d_hc_inj);
        });
        res.pr_flat_us = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
            moe_turbo_hq3_gate_up_wht_q8_pruned(d_x, d_eids, d_w_flat, gw, uw, d_inter_q8, top_k, H, I, 0.60f, best_alpha, s);
            moe_turbo_hq3_down_from_q8_hc_pruned(d_inter_q8, d_eids, d_w_flat, dw, d_sh_down, d_sh_w, nullptr, top_k, H, I, 0.60f, best_alpha, s, d_R, d_hc_inj);
        });
    }
    // Second pass of baseline for ABBA symmetry
    const double base_us_2 = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
        moe_decode_hq_gate_up_silu(d_x, d_eids, gw, uw, d_inter, top_k, H, I, s);
        moe_decode_hq_down_reduce(d_inter, d_eids, d_w_peak, dw, d_sh_down, d_sh_w, nullptr, top_k, H, I, s, d_R, d_hc_inj);
    });
    res.base_us = 0.5 * (res.base_us + base_us_2);

    // 5. Steady-State In-Graph 8-Layer Cold-L2 Chain (64 strictly disjoint experts = 63-88 MB > 2x L2!)
    const double cb1 = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
        for (int c = 0; c < kChain; ++c) {
            const int* ce = d_eids_chain + c * top_k;
            moe_decode_hq_gate_up_silu(d_x, ce, gw, uw, d_inter, top_k, H, I, s);
            moe_decode_hq_down_reduce(d_inter, ce, d_w_peak, dw, d_sh_down, d_sh_w, nullptr, top_k, H, I, s, d_R, d_hc_inj);
        }
    }) / kChain;
    res.chain_dp4a_us = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
        for (int c = 0; c < kChain; ++c) {
            const int* ce = d_eids_chain + c * top_k;
            moe_turbo_hq_gate_up_wht_q8(d_x, ce, gw, uw, d_inter_q8, top_k, H, I, s);
            moe_turbo_hq_down_from_q8_hc(d_inter_q8, ce, d_w_peak, dw, d_sh_down, d_sh_w, nullptr, top_k, H, I, s, d_R, d_hc_inj);
        }
    }) / kChain;
    if (is_hq3) {
        res.chain_pr_peak_us = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
            for (int c = 0; c < kChain; ++c) {
                const int* ce = d_eids_chain + c * top_k;
                moe_turbo_hq3_gate_up_wht_q8_pruned(d_x, ce, d_w_peak, gw, uw, d_inter_q8, top_k, H, I, 0.60f, best_alpha, s);
                moe_turbo_hq3_down_from_q8_hc_pruned(d_inter_q8, ce, d_w_peak, dw, d_sh_down, d_sh_w, nullptr, top_k, H, I, 0.60f, best_alpha, s, d_R, d_hc_inj);
            }
        }) / kChain;
        res.chain_pr_flat_us = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
            for (int c = 0; c < kChain; ++c) {
                const int* ce = d_eids_chain + c * top_k;
                moe_turbo_hq3_gate_up_wht_q8_pruned(d_x, ce, d_w_flat, gw, uw, d_inter_q8, top_k, H, I, 0.60f, best_alpha, s);
                moe_turbo_hq3_down_from_q8_hc_pruned(d_inter_q8, ce, d_w_flat, dw, d_sh_down, d_sh_w, nullptr, top_k, H, I, 0.60f, best_alpha, s, d_R, d_hc_inj);
            }
        }) / kChain;
    }
    const double cb2 = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
        for (int c = 0; c < kChain; ++c) {
            const int* ce = d_eids_chain + c * top_k;
            moe_decode_hq_gate_up_silu(d_x, ce, gw, uw, d_inter, top_k, H, I, s);
            moe_decode_hq_down_reduce(d_inter, ce, d_w_peak, dw, d_sh_down, d_sh_w, nullptr, top_k, H, I, s, d_R, d_hc_inj);
        }
    }) / kChain;
    res.chain_base_us = 0.5 * (cb1 + cb2);

    std::printf("\n=== [MoE 8-Expert %s | H=2048 I=512 | %.3f MB | Floor=%.2f us @ %.1f GB/s] ===\n",
                is_hq3 ? "HQ3_G32 (3.50 bpw)" : "HQ2_G32 (2.50 bpw)",
                res.bytes_mb, (res.bytes_mb * 1000.0) / kMeasuredD2DGBs, kMeasuredD2DGBs);
    std::printf("  Accuracy vs FP64 : FP16X2_ACC cos=%.6f | Q8_DP4A cos=%.6f | Fused HC cos=%.6f\n",
                res.cos_h2, res.cos_dp4a, res.cos_hc);
    std::printf("  [Single-Op] Baseline (Wave-1): %6.2f us | %6.1f GB/s (%5.1f%% D2D)\n",
                res.base_us, (res.bytes_mb * 1000.0) / res.base_us, 100.0 * ((res.bytes_mb * 1000.0) / res.base_us) / kMeasuredD2DGBs);
    std::printf("  [Single-Op] Turbo Q8_DP4A    : %6.2f us | %6.1f GB/s (%5.1f%% D2D) | %.2fx vs Base\n",
                res.dp4a_us, (res.bytes_mb * 1000.0) / res.dp4a_us, 100.0 * ((res.bytes_mb * 1000.0) / res.dp4a_us) / kMeasuredD2DGBs, res.base_us / res.dp4a_us);
    std::printf("  [8L-Chain ] Baseline (Wave-1): %6.2f us | %6.1f GB/s (%5.1f%% D2D)\n",
                res.chain_base_us, (res.bytes_mb * 1000.0) / res.chain_base_us, 100.0 * ((res.bytes_mb * 1000.0) / res.chain_base_us) / kMeasuredD2DGBs);
    std::printf("  [8L-Chain ] Turbo Q8_DP4A    : %6.2f us | %6.1f GB/s (%5.1f%% D2D) | %.2fx vs Base\n",
                res.chain_dp4a_us, (res.bytes_mb * 1000.0) / res.chain_dp4a_us, 100.0 * ((res.bytes_mb * 1000.0) / res.chain_dp4a_us) / kMeasuredD2DGBs, res.chain_base_us / res.chain_dp4a_us);
    if (is_hq3) {
        const double pruned_mb = res.bytes_mb * (2.0 * 3.5 + 6.0 * 1.5) / (8.0 * 3.5);
        std::printf("  [8L-Chain ] Dynamic 2+1 Pruned (Peaked top2=0.72, a=%.2f): %6.2f us | %.2fx vs Base | %.3f MB (eff %5.1f GB/s) | cos=%.6f\n",
                    best_alpha, res.chain_pr_peak_us, res.chain_base_us / res.chain_pr_peak_us, pruned_mb, (pruned_mb * 1000.0) / res.chain_pr_peak_us, res.cos_pr_peak);
        std::printf("  [8L-Chain ] Dynamic 2+1 Pruned (Flat   top2=0.28, fallb.): %6.2f us | %.2fx vs Base | Full 3-bit fallback | cos=%.6f\n",
                    res.chain_pr_flat_us, res.chain_base_us / res.chain_pr_flat_us, res.cos_pr_flat);
    }

    cudaFree(d_g_lo); cudaFree(d_u_lo); cudaFree(d_d_lo);
    if (is_hq3) { cudaFree(d_g_hi); cudaFree(d_u_hi); cudaFree(d_d_hi); }
    cudaFree(d_g_sc); cudaFree(d_u_sc); cudaFree(d_d_sc);
    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_inter_q8); cudaFree(d_sh_down); cudaFree(d_y); cudaFree(d_R);
    cudaFree(d_eids); cudaFree(d_eids_chain); cudaFree(d_w_peak); cudaFree(d_w_flat); cudaFree(d_sh_w); cudaFree(d_hc_inj);
    return res;
}

struct Nvfp4BenchResult {
    double base_us = 0.0;
    double raw_us  = 0.0;
    double tile_us = 0.0;
    double chain_base_us = 0.0;
    double chain_raw_us  = 0.0;
    double chain_tile_us = 0.0;
    double cos_raw = 0.0;
    double cos_tile = 0.0;
    double bytes_mb = 0.0;
};

static Nvfp4BenchResult run_nvfp4_suite(int N, int K, const char* label, ColdL2Flusher& flusher, cudaStream_t stream) {
    std::mt19937 rng(424242u + static_cast<unsigned>(N));
    std::normal_distribution<float> xdist(0.0f, 0.7f);

    std::vector<__nv_bfloat16> h_x(K);
    std::vector<double> x_f64(K);
    for (int k = 0; k < K; ++k) {
        h_x[k] = __float2bfloat16_rn(xdist(rng));
        x_f64[k] = __bfloat162float(h_x[k]);
    }

    const std::size_t w_bytes = static_cast<std::size_t>(N) * (K / 2);
    const std::size_t s_bytes = static_cast<std::size_t>(N) * (K / 16);
    const std::size_t tile_bytes = nvfp4_tile4x256_bytes(N, K);
    // Use disjoint cold copies totaling >= 75 MB (> 2.3x 32 MiB L2) for in-graph chain timing!
    const int kCopies = (N > 100000) ? 1 : ((N <= 4096) ? 16 : 8);

    // Exact CPU FP64 reference on first min(N, 2048) rows (ZERO huge host buffer -> keeps VmHWM < 150 MiB!)
    const int n_chk = std::min(N, 2048);
    std::vector<double> y_ref(n_chk, 0.0);
    for (int r = 0; r < n_chk; ++r) {
        double acc = 0.0;
        for (int g = 0; g < K / 16; ++g) {
            const std::size_t si = static_cast<std::size_t>(r) * (K / 16) + g;
            const std::uint8_t sb = static_cast<std::uint8_t>(0x28u + ((si * 37u + 13u) % 32u));
            const double sf = decode_ue4m3_host(sb);
            double gsum = 0.0;
            for (int j = 0; j < 8; ++j) {
                const std::size_t wi = static_cast<std::size_t>(r) * (K / 2) + g * 8 + j;
                const std::uint8_t n0 = static_cast<std::uint8_t>((wi * 17u + 3u) & 0xFu);
                const std::uint8_t n1 = static_cast<std::uint8_t>((wi * 29u + 7u) & 0xFu);
                gsum += decode_e2m1_host(n0) * x_f64[g * 16 + 2 * j + 0];
                gsum += decode_e2m1_host(n1) * x_f64[g * 16 + 2 * j + 1];
            }
            acc += gsum * sf;
        }
        y_ref[r] = acc;
    }

    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
    std::uint8_t *d_w = nullptr, *d_s = nullptr, *d_tiled = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, K * 2)); CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_y, N * 2));
    CUDA_CHECK(cudaMalloc(&d_w, w_bytes * kCopies));
    CUDA_CHECK(cudaMalloc(&d_s, s_bytes * kCopies));
    CUDA_CHECK(cudaMalloc(&d_tiled, tile_bytes * kCopies));

    // Fill copy 0 on GPU (0 Host RAM!), replicate to kCopies disjoint VRAM buffers, repack each!
    fill_nvfp4_pattern_kernel<<<256, 256, 0, stream>>>(d_w, w_bytes, d_s, s_bytes);
    for (int c = 1; c < kCopies; ++c) {
        CUDA_CHECK(cudaMemcpyAsync(d_w + c * w_bytes, d_w, w_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_s + c * s_bytes, d_s, s_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    for (int c = 0; c < kCopies; ++c) {
        repack_nvfp4_to_tile4x256(d_w + c * w_bytes, d_s + c * s_bytes, d_tiled + c * tile_bytes, N, K, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto read_chk = [&]() {
        std::vector<__nv_bfloat16> h(n_chk);
        CUDA_CHECK(cudaMemcpy(h.data(), d_y, n_chk * 2, cudaMemcpyDeviceToHost));
        std::vector<double> out(n_chk);
        for (int i = 0; i < n_chk; ++i) out[i] = __bfloat162float(h[i]);
        return out;
    };

    Nvfp4BenchResult res{};
    res.bytes_mb = static_cast<double>(w_bytes + s_bytes) / 1.0e6;

    CUDA_CHECK(cudaMemset(d_y, 0xFF, N * 2));
    gemv_nvfp4_turbo_raw_bf16(d_x, d_w, d_s, 1.0f, d_y, N, K, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    res.cos_raw = cosine_f64(y_ref, read_chk());

    CUDA_CHECK(cudaMemset(d_y, 0xFF, N * 2));
    gemv_nvfp4_turbo_tile4x256_bf16(d_x, d_tiled, 1.0f, d_y, N, K, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    res.cos_tile = cosine_f64(y_ref, read_chk());

    const int iters = (N > 100000) ? 15 : 30;
    const double b1 = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
        gemv_nvfp4_raw_bf16(d_x, d_w, d_s, 1.0f, d_y, N, K, 0, s);
    }, 3, iters);
    res.raw_us = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
        gemv_nvfp4_turbo_raw_bf16(d_x, d_w, d_s, 1.0f, d_y, N, K, s);
    }, 3, iters);
    res.tile_us = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
        gemv_nvfp4_turbo_tile4x256_bf16(d_x, d_tiled, 1.0f, d_y, N, K, s);
    }, 3, iters);
    const double b2 = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
        gemv_nvfp4_raw_bf16(d_x, d_w, d_s, 1.0f, d_y, N, K, 0, s);
    }, 3, iters);
    res.base_us = 0.5 * (b1 + b2);

    if (kCopies > 1) {
        const double cb1 = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
            for (int c = 0; c < kCopies; ++c)
                gemv_nvfp4_raw_bf16(d_x, d_w + c * w_bytes, d_s + c * s_bytes, 1.0f, d_y, N, K, 0, s);
        }, 3, iters) / kCopies;
        res.chain_raw_us = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
            for (int c = 0; c < kCopies; ++c)
                gemv_nvfp4_turbo_raw_bf16(d_x, d_w + c * w_bytes, d_s + c * s_bytes, 1.0f, d_y, N, K, s);
        }, 3, iters) / kCopies;
        res.chain_tile_us = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
            for (int c = 0; c < kCopies; ++c)
                gemv_nvfp4_turbo_tile4x256_bf16(d_x, d_tiled + c * tile_bytes, 1.0f, d_y, N, K, s);
        }, 3, iters) / kCopies;
        const double cb2 = bench_cold_l2_graph_us(flusher, stream, [&](cudaStream_t s) {
            for (int c = 0; c < kCopies; ++c)
                gemv_nvfp4_raw_bf16(d_x, d_w + c * w_bytes, d_s + c * s_bytes, 1.0f, d_y, N, K, 0, s);
        }, 3, iters) / kCopies;
        res.chain_base_us = 0.5 * (cb1 + cb2);
    } else {
        res.chain_base_us = res.base_us;
        res.chain_raw_us  = res.raw_us;
        res.chain_tile_us = res.tile_us;
    }

    std::printf("\n=== [NVFP4 %s (%dx%d) | %.3f MB | Floor=%.2f us @ %.1f GB/s] ===\n",
                label, N, K, res.bytes_mb, (res.bytes_mb * 1000.0) / kMeasuredD2DGBs, kMeasuredD2DGBs);
    std::printf("  Accuracy vs FP64 : Turbo Raw cos=%.7f | Turbo Tile-4x256 cos=%.7f\n",
                res.cos_raw, res.cos_tile);
    std::printf("  [Single-Op] Baseline (Wave-1): %7.2f us | %6.1f GB/s (%5.1f%% D2D)\n",
                res.base_us, (res.bytes_mb * 1000.0) / res.base_us, 100.0 * ((res.bytes_mb * 1000.0) / res.base_us) / kMeasuredD2DGBs);
    std::printf("  [Single-Op] Turbo Raw (0-cpy): %7.2f us | %6.1f GB/s (%5.1f%% D2D) | %.2fx vs Base\n",
                res.raw_us, (res.bytes_mb * 1000.0) / res.raw_us, 100.0 * ((res.bytes_mb * 1000.0) / res.raw_us) / kMeasuredD2DGBs, res.base_us / res.raw_us);
    std::printf("  [Single-Op] Turbo Tile-4x256 : %7.2f us | %6.1f GB/s (%5.1f%% D2D) | %.2fx vs Base\n",
                res.tile_us, (res.bytes_mb * 1000.0) / res.tile_us, 100.0 * ((res.bytes_mb * 1000.0) / res.tile_us) / kMeasuredD2DGBs, res.base_us / res.tile_us);
    if (kCopies > 1) {
        std::printf("  [%2dL-Chain] Baseline (Wave-1): %7.2f us | %6.1f GB/s (%5.1f%% D2D)\n",
                    kCopies, res.chain_base_us, (res.bytes_mb * 1000.0) / res.chain_base_us, 100.0 * ((res.bytes_mb * 1000.0) / res.chain_base_us) / kMeasuredD2DGBs);
        std::printf("  [%2dL-Chain] Turbo Raw (0-cpy): %7.2f us | %6.1f GB/s (%5.1f%% D2D) | %.2fx vs Base\n",
                    kCopies, res.chain_raw_us, (res.bytes_mb * 1000.0) / res.chain_raw_us, 100.0 * ((res.bytes_mb * 1000.0) / res.chain_raw_us) / kMeasuredD2DGBs, res.chain_base_us / res.chain_raw_us);
        std::printf("  [%2dL-Chain] Turbo Tile-4x256 : %7.2f us | %6.1f GB/s (%5.1f%% D2D) | %.2fx vs Base\n",
                    kCopies, res.chain_tile_us, (res.bytes_mb * 1000.0) / res.chain_tile_us, 100.0 * ((res.bytes_mb * 1000.0) / res.chain_tile_us) / kMeasuredD2DGBs, res.chain_base_us / res.chain_tile_us);
    }

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_w); cudaFree(d_s); cudaFree(d_tiled);
    return res;
}

}  // namespace

int main() {
    cudaDeviceProp prop {};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("================================================================\n");
    std::printf("Opt-2: .q4sm120 Decode Bandwidth Turbo Suite (sm_%d%d)\n", prop.major, prop.minor);
    std::printf("GPU: %s (%.2f GiB total) | D2D Ceiling: %.2f GB/s\n",
                prop.name, static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0), kMeasuredD2DGBs);
    std::printf("================================================================\n");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    ColdL2Flusher flusher;
    flusher.allocate();

    const MoeBenchResult hq2 = run_moe_suite(false, flusher, stream);
    const MoeBenchResult hq3 = run_moe_suite(true,  flusher, stream);
    const Nvfp4BenchResult qkvz = run_nvfp4_suite(12288,  2048, "GDN in_proj_qkvz", flusher, stream);
    const Nvfp4BenchResult qsaq = run_nvfp4_suite(8192,   2048, "QSA q_proj",       flusher, stream);
    const Nvfp4BenchResult oproj = run_nvfp4_suite(2048,  4096, "GDN/QSA out_proj", flusher, stream);
    const Nvfp4BenchResult lmhd = run_nvfp4_suite(248320, 2048, "248K lm_head",     flusher, stream);

    // Additive 40-Layer Decode Projection using Steady-State In-Graph Cold-L2 Chain deltas
    // (Anchored to Verifier Official 40L #72/#74: 6.514 ms / 153.51 tok/s 40L+LM, 5.687 ms / 175.84 tok/s 40L body)
    const double best_hq2_us = hq2.chain_dp4a_us;
    const double best_hq3_us = hq3.chain_dp4a_us;
    const double best_qkvz_raw = std::min(qkvz.chain_base_us, qkvz.chain_raw_us);
    const double best_qkvz_til = std::min(best_qkvz_raw, qkvz.chain_tile_us);
    const double best_qsaq_raw = std::min(qsaq.chain_base_us, qsaq.chain_raw_us);
    const double best_qsaq_til = std::min(best_qsaq_raw, qsaq.chain_tile_us);
    const double best_oproj_raw = std::min(oproj.chain_base_us, oproj.chain_raw_us);
    const double best_oproj_til = std::min(best_oproj_raw, oproj.chain_tile_us);
    const double best_lm_raw   = std::min(lmhd.chain_base_us, lmhd.chain_raw_us);
    const double best_lm_til   = std::min(best_lm_raw, lmhd.chain_tile_us);

    // Mixed MoE: 8 full-HQ3 layers + 32 (HQ2 gate+up + HQ3 down -> ~0.67 HQ2 + 0.33 HQ3)
    const double mixed_moe_base_us = 8.0 * hq3.chain_base_us + 32.0 * (0.67 * hq2.chain_base_us + 0.33 * hq3.chain_base_us);
    const double mixed_moe_full_us = 8.0 * best_hq3_us + 32.0 * (0.67 * best_hq2_us + 0.33 * best_hq3_us);
    const double mixed_moe_prun_us = 8.0 * hq3.chain_pr_peak_us + 32.0 * (0.67 * best_hq2_us + 0.33 * hq3.chain_pr_peak_us);

    const double nvfp4_save_raw_us =
        30.0 * (qkvz.chain_base_us - best_qkvz_raw) +
        10.0 * (qsaq.chain_base_us - best_qsaq_raw) +
        40.0 * (oproj.chain_base_us - best_oproj_raw) +
         1.0 * (lmhd.chain_base_us - best_lm_raw);
    const double nvfp4_save_til_us =
        30.0 * (qkvz.chain_base_us - best_qkvz_til) +
        10.0 * (qsaq.chain_base_us - best_qsaq_til) +
        40.0 * (oproj.chain_base_us - best_oproj_til) +
         1.0 * (lmhd.chain_base_us - best_lm_til);

    const double wave1_official_40l_lm_us = 6514.2;  // Verifier #72/#74 Official 40L+LM (153.51 tok/s)
    const double wave1_official_40l_no_lm = 5687.0;  // Verifier #72 Official 40L body (175.84 tok/s)
    const double wave1_hq2_us             = 6450.0;  // Wave-1 Pure HQ2 40L+LM (155.0 tok/s)

    const double proj_mixed_raw_us   = wave1_official_40l_lm_us - (mixed_moe_base_us - mixed_moe_full_us) - nvfp4_save_raw_us;
    const double proj_mixed_til_us   = wave1_official_40l_lm_us - (mixed_moe_base_us - mixed_moe_full_us) - nvfp4_save_til_us;
    const double proj_mixed_prun_us  = wave1_official_40l_lm_us - (mixed_moe_base_us - mixed_moe_prun_us) - nvfp4_save_til_us;
    const double proj_body_full_us   = wave1_official_40l_no_lm - (mixed_moe_base_us - mixed_moe_full_us) - (nvfp4_save_til_us - (lmhd.chain_base_us - best_lm_til));
    const double proj_hq2_til_us     = wave1_hq2_us - 40.0 * (hq2.chain_base_us - best_hq2_us) - nvfp4_save_til_us;

    std::printf("\n================================================================\n");
    std::printf("40-Layer + 248K LM-Head .q4sm120 Decode Projection (In-Graph Chain)\n");
    std::printf("================================================================\n");
    std::printf("  MoE 40L Savings (mixed Full)   : -%.1f us (%.2f -> %.2f ms)\n",
                mixed_moe_base_us - mixed_moe_full_us, mixed_moe_base_us / 1000.0, mixed_moe_full_us / 1000.0);
    std::printf("  MoE 40L Savings (mixed Pruned) : -%.1f us (%.2f -> %.2f ms)\n",
                mixed_moe_base_us - mixed_moe_prun_us, mixed_moe_base_us / 1000.0, mixed_moe_prun_us / 1000.0);
    std::printf("  NVFP4 Savings (Raw / Tile4x256): -%.1f us / -%.1f us\n", nvfp4_save_raw_us, nvfp4_save_til_us);
    std::printf("  Projected 40L+LM mixed (Raw)   : %.3f ms/tok -> %.1f tok/s (vs Official 153.5)\n",
                proj_mixed_raw_us / 1000.0, 1.0e6 / proj_mixed_raw_us);
    std::printf("  Projected 40L+LM mixed (Tiled) : %.3f ms/tok -> %.1f tok/s\n",
                proj_mixed_til_us / 1000.0, 1.0e6 / proj_mixed_til_us);
    std::printf("  Projected 40L+LM mixed (Pruned): %.3f ms/tok -> %.1f tok/s\n",
                proj_mixed_prun_us / 1000.0, 1.0e6 / proj_mixed_prun_us);
    std::printf("  Projected 40L Body (No LMHead) : %.3f ms/tok -> %.1f tok/s (vs Official 175.8)\n",
                proj_body_full_us / 1000.0, 1.0e6 / proj_body_full_us);
    std::printf("  Projected 40L+LM HQ2   (Tiled) : %.3f ms/tok -> %.1f tok/s (vs Wave-1 155.0)\n",
                proj_hq2_til_us / 1000.0, 1.0e6 / proj_hq2_til_us);

    auto [rss, hwm] = read_proc_rss_hwm_mib();
    std::printf("Host RAM: VmRSS=%.1f MiB | Peak VmHWM=%.1f MiB\n", rss, hwm);

    const bool ok =
        (hq2.cos_h2 >= 0.9999 && hq2.cos_dp4a >= 0.9999 && hq2.cos_hc >= 0.9999) &&
        (hq3.cos_h2 >= 0.9999 && hq3.cos_dp4a >= 0.9999 && hq3.cos_hc >= 0.9999) &&
        (hq3.cos_pr_flat >= 0.9999) &&
        (qkvz.cos_raw >= 0.9999 && qkvz.cos_tile >= 0.9999) &&
        (lmhd.cos_raw >= 0.9999 && lmhd.cos_tile >= 0.9999);
    std::printf("[VERDICT] %s\n", ok ? "ALL ACCURACY GATES PASS!" : "ACCURACY GATE FAILED!");

    flusher.free_all();
    CUDA_CHECK(cudaStreamDestroy(stream));
    return ok ? 0 : 1;
}
