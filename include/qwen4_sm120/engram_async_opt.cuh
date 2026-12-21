#pragma once

#include "qwen4_sm120/common.cuh"

#include <cstddef>
#include <cstdint>

namespace qwen4::moe {

// =============================================================================
// P1 — Optimized Real-Disk O_DIRECT Engram Async Streamer
//   - QD=16 Parallel O_DIRECT I/O (raw Linux io_uring OR 16-worker POSIX pool)
//   - Single Batched H2D Staging Packet (<= 4,240 B) + Quad-Buffered Pinned Ring
//   - Single Fused GPU Scatter-Gather-Inject Kernel (zero cross-stream waits!)
//   - Configurable VRAM L1 Pool (default 512 MiB = 2,097,152 slots, or 64 MiB)
//   - Zero external operator libraries (links libcudart + Threads ONLY)
// =============================================================================

enum class EngramIoBackend : int {
    Auto = 0,           // Automatically selects fastest verified parallel backend on Linux/WSL2
    IoUring = 1,        // Raw Linux io_uring syscalls (QD=16 single-syscall batch, zero liburing dep)
    PthreadPool16 = 2,  // Persistent 16-worker POSIX pthread pool + futex dispatch (QD=16 pread)
    Serial = 3          // Single-thread serial QD=1 O_DIRECT pread (reference/baseline mode)
};

const char* engram_io_backend_name(EngramIoBackend backend);

// Drop-in superset of EngramStats (identical field names & types for all core fields!)
struct EngramOptStats {
    bool o_direct_active = false;
    std::uint64_t file_size_bytes = 0;
    std::uint64_t table_rows = 0;
    std::uint64_t total_head_lookups = 0;
    std::uint64_t vram_l1_hits = 0;
    std::uint64_t vram_l1_misses = 0;
    std::uint64_t ssd_bytes_read = 0;
    double ssd_pread_us_total = 0.0;
    double critical_wait_us_total = 0.0;
    std::size_t vram_pool_bytes = 0;

    // Extended P1 telemetry
    EngramIoBackend active_backend = EngramIoBackend::Auto;
    std::size_t l1_slots = 0;
    std::uint64_t token_lookups = 0;
    std::uint64_t zero_miss_tokens = 0;
    std::uint64_t h2d_batches = 0;
    std::uint64_t h2d_bytes_total = 0;
    std::uint64_t cpu_sync_stalls = 0;
    double prefetch_submit_us_total = 0.0;
};

class EngramAsyncOpt {
public:
    static constexpr int kHeads = 16;
    static constexpr int kRowDim = 128;
    static constexpr std::size_t kSlotBytes = static_cast<std::size_t>(kRowDim) * sizeof(__nv_bfloat16);  // 256 B
    static constexpr std::size_t kDefaultL1Slots = 2097152u;  // 512 MiB VRAM L1 (131,072 slots/head)

    static constexpr std::size_t slots_for_vram_mib(std::size_t mib) {
        return (mib * 1024ULL * 1024ULL) / kSlotBytes;
    }

    EngramAsyncOpt();
    ~EngramAsyncOpt();
    EngramAsyncOpt(const EngramAsyncOpt&) = delete;
    EngramAsyncOpt& operator=(const EngramAsyncOpt&) = delete;

    // Open real EXL3-v2 ngram_embedding.safetensors (read-only!) with O_DIRECT
    // and allocate configurable VRAM L1 cache pool (default 512 MiB = 2,097,152 slots).
    // Note: l1_slots is rounded down to 16 * power_of_two (>= 256 slots) for disjoint per-head banks.
    bool open(
        const char* safetensors_path,
        std::size_t l1_slots = kDefaultL1Slots,
        EngramIoBackend backend = EngramIoBackend::Auto);

    void close_pool();

    // Compute exact Qwen4 16-head N-gram row IDs from 3-token context (tok_m2, tok_m1, tok_0).
    void compute_row_ids(int tok_m2, int tok_m1, int tok_0, std::uint32_t out_row_ids[16]) const;

    // Synchronous single-token lookup: QD=16 parallel O_DIRECT read -> single batched H2D ->
    // single fused GPU scatter+gather into d_out_2048[2048].
    void lookup_sync(int tok_m2, int tok_m1, int tok_0, __nv_bfloat16* d_out_2048, cudaStream_t stream);

    // Non-blocking asynchronous QD=16 O_DIRECT prefetch overlapped with Layer 0 & Layer 1 GPU compute.
    // Uses quad-buffered pinned staging so consecutive tokens incur zero CPU cudaEventSynchronize stalls.
    void prefetch_async(int tok_m2, int tok_m1, int tok_0);

    // Join async prefetch, issue ONE batched H2D copy (<= 4,240 B) on compute_stream,
    // and run ONE fused GPU kernel that scatters misses into VRAM L1 and injects all 16 heads into R[4, 2048].
    void wait_and_inject_layer2(__nv_bfloat16* d_R_4xH, float scale, cudaStream_t compute_stream);

    // Join async prefetch, issue ONE batched H2D copy, and scatter+gather into d_out_2048[2048].
    void wait_and_gather_out(__nv_bfloat16* d_out_2048, cudaStream_t compute_stream);

    // Reset VRAM L1 tag directory (useful for repeatable cold-miss benchmarks without reopening disk fd).
    void clear_l1_cache();

    void reset_stats();
    EngramOptStats stats() const;
    EngramIoBackend active_backend() const;
    bool is_open() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace qwen4::moe
