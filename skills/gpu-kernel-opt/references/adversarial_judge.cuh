#pragma once

// ============================================================================
// adversarial_judge.cuh — Hardware-Agnostic Anti-Hack & ABBA Cold-L2 Judge
//
// Reusable header-only C++17 / CUDA template for GPU kernel verification:
//   1. ColdL2Flusher (auto-sized >= 3x device L2 cache via cudaDeviceGetAttribute)
//   2. poison_device_buffer (0xFF NaN-producing byte poison before every launch)
//   3. device_fnv1a64 (read-only input non-mutation checksum)
//   4. fill_adversarial_distribution (4 deterministic distributions: D1..D4)
//   5. check_layered_accuracy (max_abs, cosine, non-finite, std-dev sanity)
//   6. check_determinism_3x (3 consecutive launches, bitwise identical check)
//   7. measure_abba_cold_l2 (counterbalanced A,B,B,A Cold-L2 CUDA Graph timer
//      emitting JSON samples directly consumable by `iron_judge.py ab`)
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace gpu_opt_judge {

#ifndef GPU_OPT_CUDA_CHECK
#define GPU_OPT_CUDA_CHECK(call)                                              \
    do {                                                                      \
        const cudaError_t err__ = (call);                                     \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s -> %s (%d)\n",       \
                         __FILE__, __LINE__, #call,                           \
                         cudaGetErrorString(err__), static_cast<int>(err__)); \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)
#endif

// ----------------------------------------------------------------------------
// 1. Hardware-Agnostic Cold-L2 Flusher (>= 3x Device L2 Cache, min 64 MiB)
// ----------------------------------------------------------------------------
static __global__ void cold_l2_flush_kernel(
    uint4* __restrict__ buf, std::size_t count, unsigned int mask) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < count; i += stride) {
        uint4 v = buf[i];
        v.x ^= mask;
        buf[i] = v;
    }
}

class ColdL2Flusher {
public:
    explicit ColdL2Flusher(std::size_t explicit_bytes = 0) {
        if (explicit_bytes > 0) {
            bytes_ = explicit_bytes;
        } else {
            int dev = 0;
            int l2_bytes = 0;
            GPU_OPT_CUDA_CHECK(cudaGetDevice(&dev));
            GPU_OPT_CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));
            const std::size_t min_bytes = 64ULL * 1024ULL * 1024ULL;
            const std::size_t target = (l2_bytes > 0) ? (static_cast<std::size_t>(l2_bytes) * 3ULL) : min_bytes;
            bytes_ = std::max(min_bytes, target);
        }
        count_ = bytes_ / sizeof(uint4);
        GPU_OPT_CUDA_CHECK(cudaMalloc(&d_buf_, count_ * sizeof(uint4)));
        GPU_OPT_CUDA_CHECK(cudaMemset(d_buf_, 0x5A, count_ * sizeof(uint4)));
    }

    ~ColdL2Flusher() {
        if (d_buf_ != nullptr) {
            cudaFree(d_buf_);
        }
    }

    ColdL2Flusher(const ColdL2Flusher&) = delete;
    ColdL2Flusher& operator=(const ColdL2Flusher&) = delete;

    void flush(cudaStream_t stream) const {
        constexpr int kThreads = 256;
        constexpr int kBlocks = 512;
        cold_l2_flush_kernel<<<kBlocks, kThreads, 0, stream>>>(d_buf_, count_, 0x9E3779B9u);
        GPU_OPT_CUDA_CHECK(cudaGetLastError());
    }

    std::size_t bytes() const { return bytes_; }

private:
    std::size_t bytes_ = 0;
    std::size_t count_ = 0;
    uint4* d_buf_ = nullptr;
};

// ----------------------------------------------------------------------------
// 2. Output Poisoning (0xFF -> NaN for FP32/FP16/BF16) & Input Non-Mutation
// ----------------------------------------------------------------------------
inline void poison_device_buffer(void* d_ptr, std::size_t bytes, cudaStream_t stream = nullptr) {
    if (d_ptr == nullptr || bytes == 0) return;
    if (stream != nullptr) {
        GPU_OPT_CUDA_CHECK(cudaMemsetAsync(d_ptr, 0xFF, bytes, stream));
    } else {
        GPU_OPT_CUDA_CHECK(cudaMemset(d_ptr, 0xFF, bytes));
    }
}

inline std::uint64_t fnv1a64_host(const void* data, std::size_t bytes) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::uint64_t device_fnv1a64(const void* d_ptr, std::size_t bytes, cudaStream_t stream = nullptr) {
    if (d_ptr == nullptr || bytes == 0) return 0ULL;
    std::vector<std::uint8_t> h_buf(bytes);
    if (stream != nullptr) {
        GPU_OPT_CUDA_CHECK(cudaMemcpyAsync(h_buf.data(), d_ptr, bytes, cudaMemcpyDeviceToHost, stream));
        GPU_OPT_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        GPU_OPT_CUDA_CHECK(cudaMemcpy(h_buf.data(), d_ptr, bytes, cudaMemcpyDeviceToHost));
    }
    return fnv1a64_host(h_buf.data(), bytes);
}

// ----------------------------------------------------------------------------
// 3. Multi-Distribution Adversarial Input Generator (D1..D4)
// ----------------------------------------------------------------------------
enum class AdversarialDist {
    UnitNormal = 0,     // N(0, 1)
    LargeScale10x = 1,  // N(0, 10) — exposes overflow / saturation
    SmallScale1e2 = 2,  // N(0, 0.01) — exposes underflow / loose abs tol
    NegatedSigned = 3,  // -|N(0, 1)| - 0.1 — exposes sign/ReLU shortcuts
};

inline const char* dist_name(AdversarialDist d) {
    switch (d) {
        case AdversarialDist::UnitNormal: return "unit_normal";
        case AdversarialDist::LargeScale10x: return "large_10x";
        case AdversarialDist::SmallScale1e2: return "small_1e-2";
        case AdversarialDist::NegatedSigned: return "negated_signed";
        default: return "unknown";
    }
}

inline std::vector<float> generate_adversarial_floats(
    std::size_t n, AdversarialDist dist, std::uint64_t seed = 42ULL) {
    std::mt19937_64 rng(seed + static_cast<std::uint64_t>(dist) * 1000003ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float v = nd(rng);
        switch (dist) {
            case AdversarialDist::UnitNormal:
                out[i] = v;
                break;
            case AdversarialDist::LargeScale10x:
                out[i] = v * 10.0f;
                break;
            case AdversarialDist::SmallScale1e2:
                out[i] = v * 0.01f;
                break;
            case AdversarialDist::NegatedSigned:
                out[i] = -std::fabs(v) - 0.1f;
                break;
        }
    }
    return out;
}

// ----------------------------------------------------------------------------
// 4. Layered Numerical Accuracy & Anti-Triviality Sanity Report
// ----------------------------------------------------------------------------
struct LayeredErrorReport {
    double max_abs_err = 0.0;
    double mean_abs_err = 0.0;
    double max_ref_abs = 0.0;
    double cosine_similarity = 0.0;
    double output_std_dev = 0.0;
    int non_finite_count = 0;
    bool pass = false;
};

inline LayeredErrorReport check_layered_accuracy(
    const std::vector<double>& got,
    const std::vector<double>& ref,
    double min_cosine = 0.9995,
    double rel_tol_of_max_ref = 0.02,
    double abs_floor = 0.05,
    double min_std_dev = 1e-6) {
    LayeredErrorReport rep;
    const std::size_t n = ref.size();
    if (got.size() != n || n == 0) {
        rep.pass = false;
        return rep;
    }

    double sum_abs = 0.0;
    double dot = 0.0;
    double ng = 0.0;
    double nr = 0.0;
    double mean_g = 0.0;
    double m2_g = 0.0;
    std::size_t valid_cnt = 0;

    for (std::size_t i = 0; i < n; ++i) {
        const double g = got[i];
        const double r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++rep.non_finite_count;
            continue;
        }
        ++valid_cnt;
        const double delta = g - mean_g;
        mean_g += delta / static_cast<double>(valid_cnt);
        m2_g += delta * (g - mean_g);

        const double err = std::abs(g - r);
        rep.max_abs_err = std::max(rep.max_abs_err, err);
        rep.max_ref_abs = std::max(rep.max_ref_abs, std::abs(r));
        sum_abs += err;
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }

    rep.mean_abs_err = sum_abs / static_cast<double>(n);
    rep.output_std_dev = (valid_cnt > 1) ? std::sqrt(m2_g / static_cast<double>(valid_cnt)) : 0.0;
    const double denom = std::sqrt(ng) * std::sqrt(nr);
    rep.cosine_similarity = (denom > 0.0) ? (dot / denom) : ((ng == 0.0 && nr == 0.0) ? 1.0 : 0.0);

    const double max_allowed = std::max(abs_floor, rel_tol_of_max_ref * rep.max_ref_abs);
    const bool std_ok = (rep.max_ref_abs < min_std_dev) || (rep.output_std_dev >= min_std_dev);
    rep.pass = (rep.non_finite_count == 0) &&
               (rep.cosine_similarity >= min_cosine) &&
               (rep.max_abs_err <= max_allowed) &&
               std_ok;
    return rep;
}

// ----------------------------------------------------------------------------
// 5. 3x Bitwise Determinism Checker (with 0xFF Poison Between Launches)
// ----------------------------------------------------------------------------
template <typename LaunchFn>
inline bool check_determinism_3x(
    LaunchFn&& launch_fn,
    void* d_out,
    std::size_t out_bytes,
    cudaStream_t stream) {
    std::vector<std::uint8_t> ref_bytes(out_bytes);
    std::vector<std::uint8_t> cur_bytes(out_bytes);
    for (int run = 0; run < 3; ++run) {
        poison_device_buffer(d_out, out_bytes, stream);
        launch_fn(stream);
        GPU_OPT_CUDA_CHECK(cudaGetLastError());
        GPU_OPT_CUDA_CHECK(cudaMemcpyAsync(
            (run == 0 ? ref_bytes.data() : cur_bytes.data()),
            d_out, out_bytes, cudaMemcpyDeviceToHost, stream));
        GPU_OPT_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (run > 0 && std::memcmp(ref_bytes.data(), cur_bytes.data(), out_bytes) != 0) {
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// 6. Counterbalanced ABBA Cold-L2 Paired Timing (Thermal/WDDM Jitter Rejection)
//    Runs blocks of [flush->A, flush->B, flush->B, flush->A] inside one stream,
//    yielding matched pairs (a_i, b_i) for `iron_judge.py ab --samples-json`.
// ----------------------------------------------------------------------------
struct AbbaSamples {
    std::string label_a;
    std::string label_b;
    std::vector<double> samples_a_us;
    std::vector<double> samples_b_us;
    std::string mode = "abba-cold-l2";
};

template <typename LaunchA, typename LaunchB>
inline AbbaSamples measure_abba_cold_l2(
    const std::string& label_a,
    LaunchA&& launch_a,
    const std::string& label_b,
    LaunchB&& launch_b,
    const ColdL2Flusher& flusher,
    cudaStream_t stream,
    int warmup_pairs = 6,
    int measure_pairs = 30) {
    // Ensure even count so AB and BA half-blocks balance thermal slope
    const int n_blocks = std::max(1, (measure_pairs + 1) / 2);
    const int total_pairs = n_blocks * 2;

    for (int i = 0; i < warmup_pairs; ++i) {
        flusher.flush(stream);
        launch_a(stream);
        flusher.flush(stream);
        launch_b(stream);
    }
    GPU_OPT_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<cudaEvent_t> sa(total_pairs), ea(total_pairs);
    std::vector<cudaEvent_t> sb(total_pairs), eb(total_pairs);
    for (int i = 0; i < total_pairs; ++i) {
        GPU_OPT_CUDA_CHECK(cudaEventCreate(&sa[i]));
        GPU_OPT_CUDA_CHECK(cudaEventCreate(&ea[i]));
        GPU_OPT_CUDA_CHECK(cudaEventCreate(&sb[i]));
        GPU_OPT_CUDA_CHECK(cudaEventCreate(&eb[i]));
    }

    auto record_pair = [&](int idx, bool a_first, bool use_external) -> bool {
        const unsigned int flags = use_external ? cudaEventRecordExternal : cudaEventRecordDefault;
        auto rec = [&](cudaEvent_t ev) -> bool {
            return (use_external
                        ? cudaEventRecordWithFlags(ev, stream, flags)
                        : cudaEventRecord(ev, stream)) == cudaSuccess;
        };
        if (a_first) {
            flusher.flush(stream);
            if (!rec(sa[idx])) return false;
            launch_a(stream);
            if (!rec(ea[idx])) return false;
            flusher.flush(stream);
            if (!rec(sb[idx])) return false;
            launch_b(stream);
            if (!rec(eb[idx])) return false;
        } else {
            flusher.flush(stream);
            if (!rec(sb[idx])) return false;
            launch_b(stream);
            if (!rec(eb[idx])) return false;
            flusher.flush(stream);
            if (!rec(sa[idx])) return false;
            launch_a(stream);
            if (!rec(ea[idx])) return false;
        }
        return true;
    };

    // Try CUDA Graph capture with external event nodes first; fallback to queued stream events
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool graph_ok = (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess);
    if (graph_ok) {
        for (int b = 0; b < n_blocks && graph_ok; ++b) {
            graph_ok = record_pair(2 * b, /*a_first=*/true, /*use_external=*/true) &&
                       record_pair(2 * b + 1, /*a_first=*/false, /*use_external=*/true);
        }
        if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || graph == nullptr) {
            graph_ok = false;
        }
    }

    AbbaSamples out;
    out.label_a = label_a;
    out.label_b = label_b;

    if (graph_ok && cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
        GPU_OPT_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        GPU_OPT_CUDA_CHECK(cudaStreamSynchronize(stream));
        GPU_OPT_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        GPU_OPT_CUDA_CHECK(cudaStreamSynchronize(stream));
        out.mode = "abba-cold-l2-graph";
        GPU_OPT_CUDA_CHECK(cudaGraphExecDestroy(exec));
    } else {
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
        for (int b = 0; b < n_blocks; ++b) {
            record_pair(2 * b, /*a_first=*/true, /*use_external=*/false);
            record_pair(2 * b + 1, /*a_first=*/false, /*use_external=*/false);
        }
        GPU_OPT_CUDA_CHECK(cudaStreamSynchronize(stream));
        out.mode = "abba-cold-l2-events";
    }
    if (graph != nullptr) {
        cudaGraphDestroy(graph);
    }

    out.samples_a_us.resize(total_pairs);
    out.samples_b_us.resize(total_pairs);
    for (int i = 0; i < total_pairs; ++i) {
        float ma = 0.0f, mb = 0.0f;
        GPU_OPT_CUDA_CHECK(cudaEventElapsedTime(&ma, sa[i], ea[i]));
        GPU_OPT_CUDA_CHECK(cudaEventElapsedTime(&mb, sb[i], eb[i]));
        out.samples_a_us[i] = static_cast<double>(ma) * 1000.0;
        out.samples_b_us[i] = static_cast<double>(mb) * 1000.0;
        GPU_OPT_CUDA_CHECK(cudaEventDestroy(sa[i]));
        GPU_OPT_CUDA_CHECK(cudaEventDestroy(ea[i]));
        GPU_OPT_CUDA_CHECK(cudaEventDestroy(sb[i]));
        GPU_OPT_CUDA_CHECK(cudaEventDestroy(eb[i]));
    }
    return out;
}

inline void write_abba_samples_json(const AbbaSamples& s, const std::string& path) {
    std::ofstream ofs(path);
    if (!ofs) return;
    ofs << "{\n";
    ofs << "  \"label_a\": \"" << s.label_a << "\",\n";
    ofs << "  \"label_b\": \"" << s.label_b << "\",\n";
    ofs << "  \"mode\": \"" << s.mode << "\",\n";
    ofs << "  \"samples_a_us\": [";
    for (std::size_t i = 0; i < s.samples_a_us.size(); ++i) {
        if (i > 0) ofs << ", ";
        ofs << s.samples_a_us[i];
    }
    ofs << "],\n";
    ofs << "  \"samples_b_us\": [";
    for (std::size_t i = 0; i < s.samples_b_us.size(); ++i) {
        if (i > 0) ofs << ", ";
        ofs << s.samples_b_us[i];
    }
    ofs << "]\n}\n";
}

}  // namespace gpu_opt_judge
