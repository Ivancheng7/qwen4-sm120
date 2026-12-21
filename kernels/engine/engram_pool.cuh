#pragma once

#include "q4sm120_engine.cuh"
#include "qwen4_sm120/common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace qwen4::q4sm_final {

// Persistent 8-Thread Pool + Direct-Mapped Striped-Lock Host L1 Cache for .engram4k
// Overlaps asynchronous host PLE table lookups behind Layer-0 GPU CUDA Graph execution.
struct FinalEngramPoolL1 {
    static constexpr int kNumThreads = 8;
    static constexpr std::size_t kLockStripes = 256u;

    struct L1Slot {
        std::uint64_t tag_plus1;  // 0 = empty, else row_id + 1
        std::uint8_t  raw[72];    // Exact 72 B IQ4_NL row
    };

    qwen4::q4sm::Q4sm120EngramTable table;
    std::vector<L1Slot> l1_cache;
    std::array<std::mutex, kLockStripes> l1_locks;
    std::uint64_t l1_mask = 0;
    bool l1_enabled = false;

    __nv_bfloat16* h_pinned = nullptr;  // Pinned staging [max_batch, 2048] BF16
    int max_pinned_T = 0;

    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    bool stop_flag = false;
    std::uint64_t job_epoch = 0;
    int pending_workers = 0;

    struct RowJob {
        std::uint64_t row_id;
        int out_tok;
        int out_head;
    };
    std::vector<RowJob> jobs;
    std::atomic<int> next_job{0};
    std::atomic<std::uint64_t> l1_hits{0};
    std::atomic<std::uint64_t> l1_misses{0};
    std::atomic<std::uint64_t> io_errors{0};

    ~FinalEngramPoolL1() { close_pool(); }

    bool is_open() const { return table.is_open() && h_pinned != nullptr; }

    std::uint64_t take_io_errors() {
        return io_errors.exchange(0u, std::memory_order_acq_rel);
    }

    static bool pread_full(int fd_in, void* dst, std::size_t n, std::uint64_t off) {
#if defined(__linux__)
        std::size_t got = 0;
        auto* p = static_cast<std::uint8_t*>(dst);
        while (got < n) {
            const ssize_t r = pread(fd_in, p + got, n - got, static_cast<off_t>(off + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            got += static_cast<std::size_t>(r);
        }
        return true;
#else
        (void)fd_in; (void)dst; (void)n; (void)off;
        return false;
#endif
    }

    void close_pool() {
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop_flag = true;
            }
            cv_start.notify_all();
            for (auto& th : workers) {
                if (th.joinable()) th.join();
            }
            workers.clear();
        }
        if (h_pinned != nullptr) {
            cudaFreeHost(h_pinned);
            h_pinned = nullptr;
            max_pinned_T = 0;
        }
        l1_cache.clear();
        l1_cache.shrink_to_fit();
        l1_mask = 0;
        l1_enabled = false;
        table.close_table();
    }

    bool open_pool(const std::string& path, int l1_mib = 128, int max_batch_T = 512) {
        close_pool();
        if (!table.open_table(path)) return false;

        if (l1_mib > 0 && table.hdr.dtype == qwen4::fmt::Q4SM120_DTYPE_IQ4_NL && table.hdr.row_bytes == 72u) {
            const std::size_t target_bytes = static_cast<std::size_t>(l1_mib) * 1024u * 1024u;
            std::size_t slots = 1024u;
            while (slots * sizeof(L1Slot) * 2u <= target_bytes) slots <<= 1;
            l1_cache.assign(slots, L1Slot{});
            l1_mask = static_cast<std::uint64_t>(slots - 1u);
            l1_enabled = true;
        }

        max_pinned_T = std::max(max_batch_T, 16);
        const cudaError_t alloc_err = cudaHostAlloc(
            &h_pinned,
            static_cast<std::size_t>(max_pinned_T) * 2048u * sizeof(__nv_bfloat16),
            cudaHostAllocDefault);
        if (alloc_err != cudaSuccess || h_pinned == nullptr) {
            std::fprintf(stderr, "[CUDA ERROR] FinalEngramPoolL1 cudaHostAlloc failed: %s (%d)\n",
                         cudaGetErrorString(alloc_err), static_cast<int>(alloc_err));
            qwen4::set_last_cuda_error(alloc_err != cudaSuccess ? alloc_err : cudaErrorMemoryAllocation);
            close_pool();
            return false;
        }

        stop_flag = false;
        job_epoch = 0;
        pending_workers = 0;
        io_errors.store(0u, std::memory_order_relaxed);
        workers.reserve(kNumThreads);
        for (int wi = 0; wi < kNumThreads; ++wi) {
            workers.emplace_back([this]() { worker_loop(); });
        }
        return true;
    }

    void record_io_error(std::uint64_t row_id, std::size_t rb) {
        const std::uint64_t n_err = io_errors.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        if (n_err <= 8u) {
            std::fprintf(stderr,
                         "[ENGRAM_IO_ERROR] pread failed for row_id=%llu (row_bytes=%zu, err_count=%llu)\n",
                         static_cast<unsigned long long>(row_id), rb, static_cast<unsigned long long>(n_err));
            std::fflush(stderr);
        }
    }

    void process_one_row(const RowJob& j) {
        __nv_bfloat16* dst = h_pinned + (static_cast<std::size_t>(j.out_tok) * 16u + static_cast<std::size_t>(j.out_head)) * 128u;
        const std::size_t rb = static_cast<std::size_t>(table.hdr.row_bytes);

        if (l1_enabled) {
            const std::size_t sidx = static_cast<std::size_t>((j.row_id * 11400714819323198485ULL) >> 16) & static_cast<std::size_t>(l1_mask);
            std::mutex& stripe_mtx = l1_locks[sidx & (kLockStripes - 1u)];
            L1Slot& sl = l1_cache[sidx];

            bool hit = false;
            std::uint8_t local[72];
            {
                std::lock_guard<std::mutex> lk(stripe_mtx);
                if (sl.tag_plus1 == j.row_id + 1u) {
                    std::memcpy(local, sl.raw, 72u);
                    hit = true;
                }
            }
            if (hit) {
                qwen4::q4sm::Q4sm120EngramTable::dequant_iq4_nl_row_to_bf16(local, dst, 128);
                l1_hits.fetch_add(1u, std::memory_order_relaxed);
                return;
            }

            l1_misses.fetch_add(1u, std::memory_order_relaxed);
            std::uint8_t buf[72];
            const std::uint64_t off = table.hdr.data_offset + j.row_id * rb;
            if (pread_full(table.fd, buf, 72u, off)) {
                {
                    std::lock_guard<std::mutex> lk(stripe_mtx);
                    std::memcpy(sl.raw, buf, 72u);
                    sl.tag_plus1 = j.row_id + 1u;
                }
                qwen4::q4sm::Q4sm120EngramTable::dequant_iq4_nl_row_to_bf16(buf, dst, 128);
                return;
            }
            record_io_error(j.row_id, 72u);
            std::memset(dst, 0, 128u * sizeof(__nv_bfloat16));
            return;
        }

        std::uint8_t buf[256];
        if (rb <= sizeof(buf)) {
            const std::uint64_t off = table.hdr.data_offset + j.row_id * rb;
            if (pread_full(table.fd, buf, rb, off)) {
                if (table.hdr.dtype == qwen4::fmt::Q4SM120_DTYPE_IQ4_NL && rb == 72u) {
                    qwen4::q4sm::Q4sm120EngramTable::dequant_iq4_nl_row_to_bf16(buf, dst, 128);
                } else if (table.hdr.dtype == qwen4::fmt::Q4SM120_DTYPE_BF16 && rb == 256u) {
                    std::memcpy(dst, buf, 256u);
                } else {
                    record_io_error(j.row_id, rb);
                    std::memset(dst, 0, 128u * sizeof(__nv_bfloat16));
                }
                return;
            }
        }
        record_io_error(j.row_id, rb);
        std::memset(dst, 0, 128u * sizeof(__nv_bfloat16));
    }

    void worker_loop() {
        std::uint64_t seen_epoch = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_start.wait(lk, [&]() { return stop_flag || job_epoch != seen_epoch; });
                if (stop_flag) return;
                seen_epoch = job_epoch;
            }
            const int total = static_cast<int>(jobs.size());
            while (true) {
                const int idx = next_job.fetch_add(1, std::memory_order_relaxed);
                if (idx >= total) break;
                process_one_row(jobs[idx]);
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (--pending_workers == 0) cv_done.notify_one();
            }
        }
    }

    void prefetch_async(const int* all_tokens, int pos_offset, int T) {
        if (!is_open() || all_tokens == nullptr || T <= 0 || T > max_pinned_T) return;
        jobs.clear();
        jobs.reserve(static_cast<std::size_t>(T) * 16u);
        for (int t = 0; t < T; ++t) {
            const int pos = pos_offset + t;
            std::int64_t ctx[3];
            ctx[0] = all_tokens[pos];
            bool cut = false;
            for (int s = 1; s < 3; ++s) {
                const int prev_pos = pos - s;
                const int tok = (cut || prev_pos < 0) ? -1 : all_tokens[prev_pos];
                cut = cut || (tok < 0) || (tok == qwen4::q4sm::Q4sm120EngramTable::kPleEosTokenId);
                ctx[s] = cut ? static_cast<std::int64_t>(qwen4::q4sm::Q4sm120EngramTable::kPleEosTokenId)
                             : static_cast<std::int64_t>(tok);
            }
            for (int n = 2; n <= 3; ++n) {
                std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * qwen4::q4sm::Q4sm120EngramTable::kMultipliers[0];
                for (int j = 1; j < n; ++j) {
                    mixed ^= static_cast<std::uint64_t>(ctx[j]) * qwen4::q4sm::Q4sm120EngramTable::kMultipliers[j];
                }
                const int base = (n - 2) * 8;
                for (int g = 0; g < 8; ++g) {
                    const int h = base + g;
                    std::uint64_t r = (mixed % qwen4::q4sm::Q4sm120EngramTable::kHeadVocabSizes[h]) +
                                      qwen4::q4sm::Q4sm120EngramTable::kHeadOffsets[h];
                    if (r >= table.hdr.num_rows) r %= table.hdr.num_rows;
                    jobs.push_back(RowJob{r, t, h});
                }
            }
        }
        next_job.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mtx);
            pending_workers = kNumThreads;
            ++job_epoch;
        }
        cv_start.notify_all();
    }

    cudaError_t wait_and_h2d(__nv_bfloat16* d_ple_emb, int T, cudaStream_t stream) {
        if (!is_open() || T <= 0) return cudaSuccess;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return pending_workers == 0; });
        }
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            d_ple_emb, h_pinned, static_cast<std::size_t>(T) * 2048u * sizeof(__nv_bfloat16),
            cudaMemcpyHostToDevice, stream));
        return cudaSuccess;
    }

    double hit_rate_pct() const {
        const std::uint64_t h = l1_hits.load(std::memory_order_relaxed);
        const std::uint64_t m = l1_misses.load(std::memory_order_relaxed);
        return (h + m > 0) ? (100.0 * static_cast<double>(h) / static_cast<double>(h + m)) : 0.0;
    }
};

}  // namespace qwen4::q4sm_final
