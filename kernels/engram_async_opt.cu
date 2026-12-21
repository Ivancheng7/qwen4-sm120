#include "qwen4_sm120/engram_async_opt.cuh"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__)
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#endif

namespace {

// =============================================================================
// Constants & Contiguous Single-DMA Staging Packet (<= 4.5 KiB)
// =============================================================================
constexpr int kHeads = 16;
constexpr int kRowDim = 128;
constexpr std::size_t kRowBytesOnDisk = 66u;
constexpr std::size_t kAlignBytes = 4096u;
constexpr std::size_t kSlotIoBufBytes = 2u * kAlignBytes;  // 8 KiB handles any cross-page 66B row
constexpr int kEosToken = 248044;
constexpr int kNumStagingBufs = 8;  // 8-deep ring (33.9 KiB total) eliminates CPU cudaEventSynchronize stalls!

struct alignas(16) EngramStagingPacket {
    std::uint32_t slot_ids[kHeads];            //   64 B: final L1 slot per head 0..15
    std::uint32_t miss_slots[kHeads];          //   64 B: destination L1 slot per miss 0..num_misses-1
    std::uint32_t num_misses;                  //    4 B: 0..16
    std::uint32_t pad[3];                      //   12 B: 16-byte alignment padding
    __nv_bfloat16 miss_rows[kHeads * kRowDim]; // 4096 B: decoded BF16 miss rows
};
static_assert(offsetof(EngramStagingPacket, miss_rows) == 144u, "Header must be 144 bytes (16B aligned)");
static_assert(sizeof(EngramStagingPacket) == 4240u, "EngramStagingPacket must be 4,240 bytes (<= 4.5 KiB)");

constexpr std::size_t align_up(std::size_t n, std::size_t a) {
    return (n + a - 1u) & ~(a - 1u);
}

__device__ __forceinline__ float2 bf16x2_u32_to_float2(std::uint32_t bits) {
    __nv_bfloat162 v;
    std::memcpy(&v, &bits, sizeof(v));
    return __bfloat1622float2(v);
}

// =============================================================================
// Single-Launch Fused GPU Scatter + Gather + Inject Kernels (0 spill!)
// =============================================================================
__global__ __launch_bounds__(256, 1) void engram_scatter_gather_inject_kernel(
    __nv_bfloat16* __restrict__ vram_l1_pool,     // [l1_slots, 128]
    const EngramStagingPacket* __restrict__ pkt,  // single contiguous H2D packet
    __nv_bfloat16* __restrict__ R_4xH,            // [4, 2048]
    float scale) {
    // 16 heads x 16 uint4 (= 128 BF16) = 256 threads in 1 CTA
    const int tid = threadIdx.x;
    const int head = tid >> 4;        // 0..15
    const int vec_in_head = tid & 15; // 0..15

    // Phase 1: Scatter decoded miss rows directly into per-head disjoint VRAM L1 slots
    const std::uint32_t nm = pkt->num_misses;
    if (static_cast<std::uint32_t>(head) < nm) {
        const std::uint32_t dst_slot = pkt->miss_slots[head];
        const uint4 mv = reinterpret_cast<const uint4*>(
            pkt->miss_rows + static_cast<std::size_t>(head) * kRowDim)[vec_in_head];
        reinterpret_cast<uint4*>(
            vram_l1_pool + static_cast<std::size_t>(dst_slot) * kRowDim)[vec_in_head] = mv;
    }
    // CTA-scope acquire-release barrier guarantees all scattered rows are visible in L1 to all 256 threads
    __syncthreads();

    // Phase 2: Gather all 16 heads from VRAM L1 and inject scaled embedding into all 4 HC streams
    const std::uint32_t slot = pkt->slot_ids[head];
    const uint4 ev = reinterpret_cast<const uint4*>(
        vram_l1_pool + static_cast<std::size_t>(slot) * kRowDim)[vec_in_head];
    const std::uint32_t ew[4] = {ev.x, ev.y, ev.z, ev.w};

    float ef[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = bf16x2_u32_to_float2(ew[i]);
        ef[2 * i + 0] = f.x * scale;
        ef[2 * i + 1] = f.y * scale;
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4* r_ptr = reinterpret_cast<uint4*>(
            R_4xH + static_cast<std::size_t>(s) * 2048u) + tid;
        const uint4 rv = *r_ptr;
        const std::uint32_t rw[4] = {rv.x, rv.y, rv.z, rv.w};
        std::uint32_t ow[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 rf = bf16x2_u32_to_float2(rw[i]);
            const __nv_bfloat162 b = __floats2bfloat162_rn(
                rf.x + ef[2 * i + 0], rf.y + ef[2 * i + 1]);
            std::memcpy(&ow[i], &b, sizeof(b));
        }
        *r_ptr = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

__global__ __launch_bounds__(256, 1) void engram_scatter_gather_out_kernel(
    __nv_bfloat16* __restrict__ vram_l1_pool,     // [l1_slots, 128]
    const EngramStagingPacket* __restrict__ pkt,  // single contiguous H2D packet
    __nv_bfloat16* __restrict__ out_2048) {       // [2048]
    const int tid = threadIdx.x;
    const int head = tid >> 4;
    const int vec_in_head = tid & 15;

    const std::uint32_t nm = pkt->num_misses;
    if (static_cast<std::uint32_t>(head) < nm) {
        const std::uint32_t dst_slot = pkt->miss_slots[head];
        const uint4 mv = reinterpret_cast<const uint4*>(
            pkt->miss_rows + static_cast<std::size_t>(head) * kRowDim)[vec_in_head];
        reinterpret_cast<uint4*>(
            vram_l1_pool + static_cast<std::size_t>(dst_slot) * kRowDim)[vec_in_head] = mv;
    }
    __syncthreads();

    const std::uint32_t slot = pkt->slot_ids[head];
    const uint4 ev = reinterpret_cast<const uint4*>(
        vram_l1_pool + static_cast<std::size_t>(slot) * kRowDim)[vec_in_head];
    reinterpret_cast<uint4*>(out_2048)[tid] = ev;
}

// =============================================================================
// Host Helpers: Monotonic Clock, Safetensors Parser, Exact Trellis Decode
// =============================================================================
double steady_now_us() {
#if defined(__linux__)
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
#else
    return 0.0;
#endif
}

bool parse_safetensors_offset(
    const std::string& hdr,
    const char* key,
    std::uint64_t& start_out,
    std::uint64_t& end_out) {
    const std::string dot_key = std::string(".") + key + "\"";
    std::size_t kpos = hdr.find(dot_key);
    std::size_t klen = dot_key.size();
    if (kpos == std::string::npos) {
        const std::string quoted_key = std::string("\"") + key + "\"";
        kpos = hdr.find(quoted_key);
        klen = quoted_key.size();
        if (kpos == std::string::npos) return false;
    }
    const std::size_t obj_end = hdr.find('}', kpos + klen);
    const std::size_t opos = hdr.find("\"data_offsets\"", kpos + klen);
    if (opos == std::string::npos || (obj_end != std::string::npos && opos > obj_end)) return false;
    const std::size_t lb = hdr.find('[', opos);
    const std::size_t comma = hdr.find(',', lb);
    const std::size_t rb = hdr.find(']', comma);
    if (lb == std::string::npos || comma == std::string::npos || rb == std::string::npos) return false;
    if (obj_end != std::string::npos && rb > obj_end) return false;
    start_out = std::strtoull(hdr.c_str() + lb + 1, nullptr, 10);
    end_out = std::strtoull(hdr.c_str() + comma + 1, nullptr, 10);
    return true;
}

// Exact bit-for-bit match with kernels/qwen4_engine.cu:1253
void decode_trellis_row_66b_to_bf16_128(const std::uint8_t* raw66, __nv_bfloat16* out128) {
    std::int16_t words[33];
    std::memcpy(words, raw66, 66);
    const float row_scale = (static_cast<float>(words[32] & 0x7FFF) / 32768.0f) * 0.05f + 0.005f;
    const float step = row_scale * 0.125f;
    for (int i = 0; i < 32; ++i) {
        const std::uint16_t w = static_cast<std::uint16_t>(words[i]);
        for (int s = 0; s < 4; ++s) {
            const int nib = static_cast<int>((w >> (4 * s)) & 0xFu) - 8;
            out128[i * 4 + s] = __float2bfloat16(static_cast<float>(nib) * step);
        }
    }
}

#if defined(__linux__)
bool pread_aligned_range(
    int fd,
    std::uint64_t file_size,
    std::uint64_t file_off,
    void* dst,
    std::size_t len) {
    if (len == 0) return true;
    if (file_off > file_size || len > file_size - file_off) return false;
    const std::uint64_t aligned_start = file_off & ~(static_cast<std::uint64_t>(kAlignBytes) - 1ULL);
    const std::size_t intra = static_cast<std::size_t>(file_off - aligned_start);
    const std::size_t aligned_len = align_up(intra + len, kAlignBytes);
    void* tmp = nullptr;
    if (posix_memalign(&tmp, kAlignBytes, aligned_len) != 0 || tmp == nullptr) {
        return false;
    }
    std::size_t total_got = 0;
    while (total_got < intra + len) {
        const ssize_t n = pread(
            fd,
            static_cast<std::uint8_t*>(tmp) + total_got,
            aligned_len - total_got,
            static_cast<off_t>(aligned_start + total_got));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        total_got += static_cast<std::size_t>(n);
    }
    const bool ok = (total_got >= intra + len);
    if (ok) {
        std::memcpy(dst, static_cast<const std::uint8_t*>(tmp) + intra, len);
    }
    std::free(tmp);
    return ok;
}

inline void futex_wait_u32(std::atomic<std::uint32_t>* addr, std::uint32_t expected) {
    static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t), "atomic<uint32_t> must be 4 bytes");
    (void)syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(addr), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
}

inline void futex_wake_u32(std::atomic<std::uint32_t>* addr, int count) {
    (void)syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(addr), FUTEX_WAKE_PRIVATE, count, nullptr, nullptr, 0);
}

// =============================================================================
// Minimal Zero-Dependency Raw Linux io_uring Wrapper (QD=32, no liburing dep!)
// =============================================================================
struct RawIoUring {
    int ring_fd = -1;
    void* sq_ring_ptr = MAP_FAILED;
    std::size_t sq_ring_sz = 0;
    void* cq_ring_ptr = MAP_FAILED;
    std::size_t cq_ring_sz = 0;
    bool single_mmap = false;
    struct io_uring_sqe* sqes = nullptr;
    std::size_t sqes_sz = 0;

    std::uint32_t* sq_head = nullptr;
    std::uint32_t* sq_tail = nullptr;
    std::uint32_t* sq_ring_mask = nullptr;
    std::uint32_t* sq_array = nullptr;

    std::uint32_t* cq_head = nullptr;
    std::uint32_t* cq_tail = nullptr;
    std::uint32_t* cq_ring_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;
    bool files_registered = false;
    bool bufs_registered = false;

    bool init(unsigned entries = 32u) {
        destroy();
        struct io_uring_params p{};
        // Prefer SINGLE_ISSUER + COOP_TASKRUN on Linux 6.6+ to eliminate kernel IPI/lock overhead
        p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
        long fd = syscall(__NR_io_uring_setup, entries, &p);
        if (fd < 0) {
            std::memset(&p, 0, sizeof(p));
            fd = syscall(__NR_io_uring_setup, entries, &p);
            if (fd < 0) return false;
        }
        ring_fd = static_cast<int>(fd);

        sq_ring_sz = p.sq_off.array + p.sq_entries * sizeof(std::uint32_t);
        cq_ring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        single_mmap = ((p.features & IORING_FEAT_SINGLE_MMAP) != 0u);
        if (single_mmap) {
            const std::size_t max_sz = std::max(sq_ring_sz, cq_ring_sz);
            sq_ring_sz = max_sz;
            cq_ring_sz = max_sz;
        }

        sq_ring_ptr = mmap(
            nullptr, sq_ring_sz, PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ring_ptr == MAP_FAILED) {
            destroy();
            return false;
        }
        if (single_mmap) {
            cq_ring_ptr = sq_ring_ptr;
        } else {
            cq_ring_ptr = mmap(
                nullptr, cq_ring_sz, PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ring_ptr == MAP_FAILED) {
                destroy();
                return false;
            }
        }

        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        void* sqe_map = mmap(
            nullptr, sqes_sz, PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqe_map == MAP_FAILED) {
            destroy();
            return false;
        }
        sqes = static_cast<struct io_uring_sqe*>(sqe_map);

        auto* sq_base = static_cast<std::uint8_t*>(sq_ring_ptr);
        auto* cq_base = static_cast<std::uint8_t*>(cq_ring_ptr);

        sq_head      = reinterpret_cast<std::uint32_t*>(sq_base + p.sq_off.head);
        sq_tail      = reinterpret_cast<std::uint32_t*>(sq_base + p.sq_off.tail);
        sq_ring_mask = reinterpret_cast<std::uint32_t*>(sq_base + p.sq_off.ring_mask);
        sq_array     = reinterpret_cast<std::uint32_t*>(sq_base + p.sq_off.array);

        cq_head      = reinterpret_cast<std::uint32_t*>(cq_base + p.cq_off.head);
        cq_tail      = reinterpret_cast<std::uint32_t*>(cq_base + p.cq_off.tail);
        cq_ring_mask = reinterpret_cast<std::uint32_t*>(cq_base + p.cq_off.ring_mask);
        cqes         = reinterpret_cast<struct io_uring_cqe*>(cq_base + p.cq_off.cqes);
        return true;
    }

    void register_resources(int target_fd, std::uint8_t* aligned_slab, int num_slots, std::size_t slot_bytes) {
        if (ring_fd < 0) return;
        int fds[1] = {target_fd};
        if (syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_FILES, fds, 1u) == 0) {
            files_registered = true;
        }
        struct iovec iovs[kHeads];
        const int n = std::min(num_slots, kHeads);
        for (int i = 0; i < n; ++i) {
            iovs[i].iov_base = aligned_slab + static_cast<std::size_t>(i) * slot_bytes;
            iovs[i].iov_len = slot_bytes;
        }
        if (syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_BUFFERS, iovs, static_cast<unsigned>(n)) == 0) {
            bufs_registered = true;
        }
    }

    void destroy() {
        files_registered = false;
        bufs_registered = false;
        if (sqes != nullptr) {
            munmap(sqes, sqes_sz);
            sqes = nullptr;
            sqes_sz = 0;
        }
        if (cq_ring_ptr != MAP_FAILED && !single_mmap) {
            munmap(cq_ring_ptr, cq_ring_sz);
        }
        cq_ring_ptr = MAP_FAILED;
        cq_ring_sz = 0;
        if (sq_ring_ptr != MAP_FAILED) {
            munmap(sq_ring_ptr, sq_ring_sz);
            sq_ring_ptr = MAP_FAILED;
            sq_ring_sz = 0;
        }
        single_mmap = false;
        if (ring_fd >= 0) {
            ::close(ring_fd);
            ring_fd = -1;
        }
    }

    bool valid() const { return ring_fd >= 0; }
};
#endif

}  // namespace

namespace qwen4::moe {

const char* engram_io_backend_name(EngramIoBackend backend) {
    switch (backend) {
        case EngramIoBackend::Auto:          return "Auto";
        case EngramIoBackend::IoUring:       return "IoUring(QD=16)";
        case EngramIoBackend::PthreadPool16: return "PthreadPool16(QD=16)";
        case EngramIoBackend::Serial:        return "Serial(QD=1)";
        default:                             return "Unknown";
    }
}

struct EngramAsyncOpt::Impl {
    struct ShardRange {
        std::uint64_t file_offset = 0;
        std::uint64_t row_start = 0;
        std::uint64_t num_rows = 0;
    };

    struct MissJob {
        std::uint64_t aligned_off = 0;
        std::uint32_t read_len = 0;
        std::uint32_t intra = 0;
        std::uint32_t bytes_read = 0;
        bool valid_offset = false;
    };

    struct alignas(64) WorkerSlot {
        std::atomic<std::uint32_t> wake_seq{0};
#if defined(__linux__)
        pthread_t tid{};
        bool started = false;
#endif
        int worker_id = 0;
        Impl* owner = nullptr;
    };

    int fd = -1;
    bool o_direct = false;
    EngramIoBackend backend = EngramIoBackend::PthreadPool16;
    std::uint64_t file_size = 0;
    std::uint64_t total_rows = 0;
    std::uint64_t uniform_shard_rows = 0;
    std::vector<ShardRange> shards;

    std::int64_t head_offsets[kHeads] = {};
    std::int64_t head_vocab_sizes[kHeads] = {};
    std::int64_t layer_mults[3] = {};

    // Per-head disjoint direct-mapped VRAM L1 pool
    std::size_t l1_slots = 0;
    std::size_t slots_per_head = 0;
    std::size_t head_slot_mask = 0;
    std::vector<std::uint32_t> host_tags;
    __nv_bfloat16* d_vram_l1 = nullptr;

    // 16 x 8 KiB = 128 KiB 4 KiB-aligned O_DIRECT scratch buffers (1 per head/worker)
    std::uint8_t* aligned_io_slab = nullptr;

    // Quad-buffered contiguous pinned host + device staging packets (16.96 KiB total)
    EngramStagingPacket* h_staging_ring = nullptr;
    EngramStagingPacket* d_staging_ring = nullptr;
    cudaEvent_t h2d_done_ev[kNumStagingBufs] = {};
    bool buf_in_flight[kNumStagingBufs] = {};
    int cur_buf = 0;

    // Active prefetch job state
    int active_buf = 0;
    int active_num_misses = 0;
    bool prefetch_pending = false;
    double prefetch_start_us = 0.0;
    MissJob jobs[kHeads] = {};

#if defined(__linux__)
    RawIoUring uring{};
    WorkerSlot workers[kHeads];
    alignas(64) std::atomic<std::uint32_t> jobs_remaining{0};
    alignas(64) std::atomic<std::uint32_t> done_seq{0};
    std::atomic<bool> stop_workers{false};
    std::uint32_t expected_done_seq = 0;
#endif

    EngramOptStats stats{};

    bool resolve_row_file_offset(std::uint32_t rid, std::uint64_t& out_off) const {
        if (shards.empty() || static_cast<std::uint64_t>(rid) >= total_rows) {
            return false;
        }
        if (uniform_shard_rows > 0) {
            const std::size_t idx = static_cast<std::size_t>(rid / uniform_shard_rows);
            if (idx < shards.size()) {
                const ShardRange& sr = shards[idx];
                if (rid >= sr.row_start && (static_cast<std::uint64_t>(rid) - sr.row_start) < sr.num_rows) {
                    out_off = sr.file_offset + (static_cast<std::uint64_t>(rid) - sr.row_start) * kRowBytesOnDisk;
                    return (out_off + kRowBytesOnDisk <= file_size);
                }
            }
        }
        std::size_t lo = 0, hi = shards.size();
        while (lo < hi) {
            const std::size_t mid = lo + ((hi - lo) >> 1);
            const ShardRange& sr = shards[mid];
            if (static_cast<std::uint64_t>(rid) < sr.row_start) {
                hi = mid;
            } else if (static_cast<std::uint64_t>(rid) >= sr.row_start + sr.num_rows) {
                lo = mid + 1;
            } else {
                out_off = sr.file_offset + (static_cast<std::uint64_t>(rid) - sr.row_start) * kRowBytesOnDisk;
                return (out_off + kRowBytesOnDisk <= file_size);
            }
        }
        return false;
    }

    void compute_ids(int tok_m2, int tok_m1, int tok_0, std::uint32_t out_row_ids[kHeads]) const {
        const std::uint64_t c0 = static_cast<std::uint64_t>(tok_0 >= 0 ? tok_0 : kEosToken);
        const bool closed1 = (tok_m1 == kEosToken);
        const std::uint64_t c1 = static_cast<std::uint64_t>(closed1 ? kEosToken : (tok_m1 >= 0 ? tok_m1 : kEosToken));
        const bool closed2 = closed1 || (tok_m2 == kEosToken);
        const std::uint64_t c2 = static_cast<std::uint64_t>(closed2 ? kEosToken : (tok_m2 >= 0 ? tok_m2 : kEosToken));

        const std::uint64_t m0 = static_cast<std::uint64_t>(layer_mults[0]);
        const std::uint64_t m1 = static_cast<std::uint64_t>(layer_mults[1]);
        const std::uint64_t m2 = static_cast<std::uint64_t>(layer_mults[2]);

        const std::uint64_t mix2 = (c0 * m0) ^ (c1 * m1);
        for (int j = 0; j < 8; ++j) {
            const std::uint64_t sz = static_cast<std::uint64_t>(head_vocab_sizes[j]);
            const std::uint64_t off = static_cast<std::uint64_t>(head_offsets[j]);
            out_row_ids[j] = static_cast<std::uint32_t>((mix2 % sz) + off);
        }
        const std::uint64_t mix3 = mix2 ^ (c2 * m2);
        for (int j = 8; j < 16; ++j) {
            const std::uint64_t sz = static_cast<std::uint64_t>(head_vocab_sizes[j]);
            const std::uint64_t off = static_cast<std::uint64_t>(head_offsets[j]);
            out_row_ids[j] = static_cast<std::uint32_t>((mix3 % sz) + off);
        }
    }

    // Ensure host staging slot `b` is safe for CPU writes (non-blocking query in common case!)
    void acquire_staging_slot(int b) {
        if (!buf_in_flight[b]) return;
        const cudaError_t q = cudaEventQuery(h2d_done_ev[b]);
        if (q == cudaSuccess) {
            buf_in_flight[b] = false;
            return;
        }
        if (q == cudaErrorNotReady) {
            CUDA_CHECK(cudaEventSynchronize(h2d_done_ev[b]));
            buf_in_flight[b] = false;
            stats.cpu_sync_stalls++;
            return;
        }
        CUDA_CHECK(q);
    }

    // Execute a single miss job (pread + trellis decode) into active packet slot `m`
    void execute_single_pread_job(int m, EngramStagingPacket* pkt) {
        MissJob& jb = jobs[m];
        __nv_bfloat16* dst_row = pkt->miss_rows + static_cast<std::size_t>(m) * kRowDim;
        bool read_ok = false;
        jb.bytes_read = 0u;
#if defined(__linux__)
        if (jb.valid_offset) {
            std::uint8_t* io_buf = aligned_io_slab + static_cast<std::size_t>(m) * kSlotIoBufBytes;
            std::size_t got = 0;
            while (got < static_cast<std::size_t>(jb.intra) + kRowBytesOnDisk) {
                const ssize_t n = pread(
                    fd,
                    io_buf + got,
                    static_cast<std::size_t>(jb.read_len) - got,
                    static_cast<off_t>(jb.aligned_off + got));
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) break;
                got += static_cast<std::size_t>(n);
            }
            if (got >= static_cast<std::size_t>(jb.intra) + kRowBytesOnDisk) {
                decode_trellis_row_66b_to_bf16_128(io_buf + jb.intra, dst_row);
                jb.bytes_read = static_cast<std::uint32_t>(got);
                read_ok = true;
            }
        }
#endif
        if (!read_ok) {
            std::memset(dst_row, 0, kRowDim * sizeof(__nv_bfloat16));
        }
    }

#if defined(__linux__)
    static void* worker_entry(void* arg) {
        auto* slot = static_cast<WorkerSlot*>(arg);
        Impl* self = slot->owner;
        const int w = slot->worker_id;
        std::uint32_t seen = 0;
        while (true) {
            std::uint32_t cur = slot->wake_seq.load(std::memory_order_acquire);
            while (cur == seen) {
                futex_wait_u32(&slot->wake_seq, seen);
                cur = slot->wake_seq.load(std::memory_order_acquire);
            }
            seen = cur;
            if (self->stop_workers.load(std::memory_order_acquire)) {
                return nullptr;
            }
            EngramStagingPacket* pkt = &self->h_staging_ring[self->active_buf];
            self->execute_single_pread_job(w, pkt);
            if (self->jobs_remaining.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                self->done_seq.fetch_add(1u, std::memory_order_release);
                futex_wake_u32(&self->done_seq, 1);
            }
        }
    }

    void submit_uring_jobs(int num_misses) {
        const std::uint32_t sq_mask = *uring.sq_ring_mask;
        std::uint32_t tail = *uring.sq_tail;
        int submitted = 0;
        const bool use_fixed_file = uring.files_registered;
        const bool use_fixed_buf = uring.bufs_registered;
        for (int m = 0; m < num_misses; ++m) {
            const MissJob& jb = jobs[m];
            if (!jb.valid_offset) {
                std::memset(
                    h_staging_ring[active_buf].miss_rows + static_cast<std::size_t>(m) * kRowDim,
                    0, kRowDim * sizeof(__nv_bfloat16));
                continue;
            }
            const std::uint32_t idx = tail & sq_mask;
            struct io_uring_sqe& sqe = uring.sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = use_fixed_buf ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe.flags = use_fixed_file ? IOSQE_FIXED_FILE : 0u;
            sqe.fd = use_fixed_file ? 0 : fd;
            sqe.off = jb.aligned_off;
            sqe.addr = reinterpret_cast<std::uint64_t>(
                aligned_io_slab + static_cast<std::size_t>(m) * kSlotIoBufBytes);
            sqe.len = jb.read_len;
            sqe.buf_index = use_fixed_buf ? static_cast<std::uint16_t>(m) : 0u;
            sqe.user_data = static_cast<std::uint64_t>(m);
            uring.sq_array[idx] = idx;
            tail++;
            submitted++;
        }
        if (submitted > 0) {
            __atomic_store_n(uring.sq_tail, tail, __ATOMIC_RELEASE);
            long ret = 0;
            do {
                ret = syscall(
                    __NR_io_uring_enter,
                    uring.ring_fd,
                    static_cast<unsigned>(submitted),
                    0u,
                    0u,
                    nullptr,
                    0u);
            } while (ret < 0 && errno == EINTR);
        }
    }

    void reap_uring_jobs(int num_misses) {
        EngramStagingPacket* pkt = &h_staging_ring[active_buf];
        int expected = 0;
        for (int m = 0; m < num_misses; ++m) {
            if (jobs[m].valid_offset) expected++;
        }
        int completed = 0;
        const std::uint32_t cq_mask = *uring.cq_ring_mask;

        while (completed < expected) {
            std::uint32_t head = *uring.cq_head;
            const std::uint32_t ctail = __atomic_load_n(uring.cq_tail, __ATOMIC_ACQUIRE);
            if (head == ctail) {
                const unsigned min_comp = static_cast<unsigned>(expected - completed);
                const long ret = syscall(
                    __NR_io_uring_enter,
                    uring.ring_fd,
                    0u,
                    min_comp,
                    IORING_ENTER_GETEVENTS,
                    nullptr,
                    0u);
                if (ret < 0 && errno == EINTR) continue;
                if (ret < 0) break;
                continue;
            }
            while (head != ctail) {
                const struct io_uring_cqe& cqe = uring.cqes[head & cq_mask];
                const int m = static_cast<int>(cqe.user_data);
                const std::int32_t res = cqe.res;
                head++;
                completed++;

                if (m >= 0 && m < num_misses) {
                    MissJob& jb = jobs[m];
                    __nv_bfloat16* dst_row = pkt->miss_rows + static_cast<std::size_t>(m) * kRowDim;
                    const std::uint8_t* io_buf = aligned_io_slab + static_cast<std::size_t>(m) * kSlotIoBufBytes;
                    if (res >= static_cast<std::int32_t>(jb.intra + kRowBytesOnDisk)) {
                        decode_trellis_row_66b_to_bf16_128(io_buf + jb.intra, dst_row);
                        jb.bytes_read = static_cast<std::uint32_t>(res);
                    } else {
                        // Rare short-read fallback via synchronous pread
                        execute_single_pread_job(m, pkt);
                    }
                }
            }
            __atomic_store_n(uring.cq_head, head, __ATOMIC_RELEASE);
        }
    }
#endif

    // Prepare staging packet for (tok_m2, tok_m1, tok_0) and dispatch I/O asynchronously
    void start_fetch(int tok_m2, int tok_m1, int tok_0) {
        if (prefetch_pending) {
            finish_fetch();
        }
        const double t_sub0 = steady_now_us();

        const int b = cur_buf;
        acquire_staging_slot(b);
        active_buf = b;
        EngramStagingPacket* pkt = &h_staging_ring[b];

        std::uint32_t row_ids[kHeads];
        compute_ids(tok_m2, tok_m1, tok_0, row_ids);

        int nm = 0;
        stats.token_lookups++;
        for (int h = 0; h < kHeads; ++h) {
            const std::uint32_t rid = row_ids[h];
            const std::uint32_t local_slot = static_cast<std::uint32_t>((rid * 2654435761u) & head_slot_mask);
            const std::uint32_t slot = static_cast<std::uint32_t>(h) * static_cast<std::uint32_t>(slots_per_head) + local_slot;
            pkt->slot_ids[h] = slot;
            stats.total_head_lookups++;
            if (host_tags[slot] == rid) {
                stats.vram_l1_hits++;
            } else {
                stats.vram_l1_misses++;
                host_tags[slot] = rid;
                pkt->miss_slots[nm] = slot;

                MissJob& jb = jobs[nm];
                jb.bytes_read = 0u;
                std::uint64_t file_off = 0;
                if (resolve_row_file_offset(rid, file_off)) {
                    const std::uint64_t aligned_off = file_off & ~(static_cast<std::uint64_t>(kAlignBytes) - 1ULL);
                    const std::uint32_t intra = static_cast<std::uint32_t>(file_off - aligned_off);
                    const std::uint32_t read_len =
                        (intra + kRowBytesOnDisk <= kAlignBytes)
                            ? static_cast<std::uint32_t>(kAlignBytes)
                            : static_cast<std::uint32_t>(2u * kAlignBytes);
                    jb.aligned_off = aligned_off;
                    jb.intra = intra;
                    jb.read_len = read_len;
                    jb.valid_offset = true;
                } else {
                    jb.aligned_off = 0;
                    jb.intra = 0;
                    jb.read_len = 0;
                    jb.valid_offset = false;
                }
                nm++;
            }
        }
        pkt->num_misses = static_cast<std::uint32_t>(nm);
        active_num_misses = nm;
        prefetch_pending = true;

        if (nm == 0) {
            stats.zero_miss_tokens++;
            const double t_sub1 = steady_now_us();
            stats.prefetch_submit_us_total += (t_sub1 - t_sub0);
            return;
        }

        prefetch_start_us = steady_now_us();
#if defined(__linux__)
        if (backend == EngramIoBackend::IoUring && uring.valid()) {
            submit_uring_jobs(nm);
        } else if (backend == EngramIoBackend::PthreadPool16) {
            expected_done_seq = done_seq.load(std::memory_order_relaxed) + 1u;
            jobs_remaining.store(static_cast<std::uint32_t>(nm), std::memory_order_release);
            for (int w = 0; w < nm; ++w) {
                workers[w].wake_seq.fetch_add(1u, std::memory_order_release);
            }
            for (int w = 0; w < nm; ++w) {
                futex_wake_u32(&workers[w].wake_seq, 1);
            }
        } else {
            // Serial QD=1 fallback/reference mode
            for (int m = 0; m < nm; ++m) {
                execute_single_pread_job(m, pkt);
            }
        }
#else
        for (int m = 0; m < nm; ++m) {
            execute_single_pread_job(m, pkt);
        }
#endif
        const double t_sub1 = steady_now_us();
        stats.prefetch_submit_us_total += (t_sub1 - t_sub0);
    }

    // Wait for in-flight I/O to complete and accumulate exact I/O stats
    void finish_fetch() {
        if (!prefetch_pending) return;
        const int nm = active_num_misses;
        if (nm > 0) {
            const double w0 = steady_now_us();
#if defined(__linux__)
            if (backend == EngramIoBackend::IoUring && uring.valid()) {
                reap_uring_jobs(nm);
            } else if (backend == EngramIoBackend::PthreadPool16) {
                while (done_seq.load(std::memory_order_acquire) < expected_done_seq) {
                    const std::uint32_t cur = done_seq.load(std::memory_order_acquire);
                    if (cur >= expected_done_seq) break;
                    futex_wait_u32(&done_seq, cur);
                }
            }
#endif
            const double w1 = steady_now_us();
            stats.critical_wait_us_total += (w1 - w0);

            std::uint64_t bytes_this = 0;
            for (int m = 0; m < nm; ++m) {
                bytes_this += jobs[m].bytes_read;
            }
            if (bytes_this > 0) {
                stats.ssd_bytes_read += bytes_this;
                stats.ssd_pread_us_total += (w1 - prefetch_start_us);
            }
        }
        prefetch_pending = false;
    }

    // Issue ONE batched H2D copy on compute_stream and return pointer to device staging packet
    const EngramStagingPacket* upload_active_packet(cudaStream_t stream) {
        const int b = active_buf;
        const EngramStagingPacket* h_pkt = &h_staging_ring[b];
        EngramStagingPacket* d_pkt = &d_staging_ring[b];

        const std::size_t copy_bytes =
            offsetof(EngramStagingPacket, miss_rows) +
            static_cast<std::size_t>(h_pkt->num_misses) * kRowDim * sizeof(__nv_bfloat16);

        CUDA_CHECK(cudaMemcpyAsync(d_pkt, h_pkt, copy_bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(h2d_done_ev[b], stream));
        buf_in_flight[b] = true;
        cur_buf = (b + 1) & (kNumStagingBufs - 1);

        stats.h2d_batches++;
        stats.h2d_bytes_total += copy_bytes;
        return d_pkt;
    }
};

EngramAsyncOpt::EngramAsyncOpt() = default;
EngramAsyncOpt::~EngramAsyncOpt() { close_pool(); }

bool EngramAsyncOpt::open(
    const char* safetensors_path,
    std::size_t l1_slots,
    EngramIoBackend requested_backend) {
    close_pool();
    auto* im = new Impl();

    // Round slots_per_head down to power of 2 (>= 16) so 16 heads have disjoint VRAM L1 banks
    std::size_t per_head = 16u;
    while ((per_head << 1) * static_cast<std::size_t>(kHeads) <= l1_slots) {
        per_head <<= 1;
    }
    im->slots_per_head = per_head;
    im->head_slot_mask = per_head - 1u;
    im->l1_slots = per_head * static_cast<std::size_t>(kHeads);

#if defined(__linux__)
    int flags = O_RDONLY;
#ifdef O_DIRECT
    im->fd = ::open(safetensors_path, flags | O_DIRECT);
    if (im->fd >= 0) {
        im->o_direct = true;
    } else {
        im->fd = ::open(safetensors_path, flags);
        im->o_direct = false;
    }
#else
    im->fd = ::open(safetensors_path, flags);
    im->o_direct = false;
#endif
    if (im->fd < 0) {
        delete im;
        return false;
    }

    struct stat st{};
    if (fstat(im->fd, &st) != 0 || st.st_size < 16) {
        ::close(im->fd);
        delete im;
        return false;
    }
    im->file_size = static_cast<std::uint64_t>(st.st_size);

    std::uint64_t hdr_len = 0;
    if (!pread_aligned_range(im->fd, im->file_size, 0ULL, &hdr_len, sizeof(hdr_len)) ||
        hdr_len == 0 || hdr_len > (16ULL * 1024ULL * 1024ULL) || (8ULL + hdr_len) > im->file_size) {
        ::close(im->fd);
        delete im;
        return false;
    }

    std::string hdr_str(static_cast<std::size_t>(hdr_len), '\0');
    if (!pread_aligned_range(im->fd, im->file_size, 8ULL, &hdr_str[0], static_cast<std::size_t>(hdr_len))) {
        ::close(im->fd);
        delete im;
        return false;
    }
    const std::uint64_t data_base = 8ULL + hdr_len;

    std::uint64_t ho_s = 0, ho_e = 0, hv_s = 0, hv_e = 0, lm_s = 0, lm_e = 0;
    const bool meta_ok =
        parse_safetensors_offset(hdr_str, "ngram_embedding.head_offsets", ho_s, ho_e) &&
        parse_safetensors_offset(hdr_str, "ngram_embedding.head_vocab_sizes", hv_s, hv_e) &&
        parse_safetensors_offset(hdr_str, "ngram_embedding.layer_multipliers", lm_s, lm_e) &&
        (ho_e >= ho_s) && ((ho_e - ho_s) == sizeof(im->head_offsets)) &&
        (hv_e >= hv_s) && ((hv_e - hv_s) == sizeof(im->head_vocab_sizes)) &&
        (lm_e >= lm_s) && ((lm_e - lm_s) == sizeof(im->layer_mults));

    if (!meta_ok ||
        !pread_aligned_range(im->fd, im->file_size, data_base + ho_s, im->head_offsets, sizeof(im->head_offsets)) ||
        !pread_aligned_range(im->fd, im->file_size, data_base + hv_s, im->head_vocab_sizes, sizeof(im->head_vocab_sizes)) ||
        !pread_aligned_range(im->fd, im->file_size, data_base + lm_s, im->layer_mults, sizeof(im->layer_mults))) {
        ::close(im->fd);
        delete im;
        return false;
    }

    for (int j = 0; j < kHeads; ++j) {
        if (im->head_vocab_sizes[j] <= 0 || im->head_offsets[j] < 0) {
            ::close(im->fd);
            delete im;
            return false;
        }
    }

    std::uint64_t running_rows = 0;
    bool all_uniform = true;
    std::uint64_t first_shard_rows = 0;
    for (int s = 0; s < 1024; ++s) {
        const std::string key = "ngram_embedding.shard_" + std::to_string(s) + ".trellis";
        std::uint64_t sh_s = 0, sh_e = 0;
        if (!parse_safetensors_offset(hdr_str, key.c_str(), sh_s, sh_e)) {
            break;
        }
        if (sh_e <= sh_s || (data_base + sh_e) > im->file_size) {
            ::close(im->fd);
            delete im;
            return false;
        }
        const std::uint64_t nbytes = sh_e - sh_s;
        const std::uint64_t nrows = nbytes / kRowBytesOnDisk;
        if (nrows == 0) break;
        if (s == 0) first_shard_rows = nrows;
        else if (nrows != first_shard_rows) all_uniform = false;

        Impl::ShardRange sr{};
        sr.file_offset = data_base + sh_s;
        sr.row_start = running_rows;
        sr.num_rows = nrows;
        im->shards.push_back(sr);
        running_rows += nrows;
    }
    if (im->shards.empty() || running_rows == 0) {
        ::close(im->fd);
        delete im;
        return false;
    }
    im->total_rows = running_rows;
    im->uniform_shard_rows = all_uniform ? first_shard_rows : 0ULL;

    void* io_ptr = nullptr;
    if (posix_memalign(&io_ptr, kAlignBytes, static_cast<std::size_t>(kHeads) * kSlotIoBufBytes) != 0 || io_ptr == nullptr) {
        ::close(im->fd);
        delete im;
        return false;
    }
    im->aligned_io_slab = static_cast<std::uint8_t*>(io_ptr);

    // Initialize requested parallel I/O backend with automatic zero-dep fallback
    EngramIoBackend chosen = requested_backend;
    if (chosen == EngramIoBackend::Auto) {
        if (im->uring.init(32u)) {
            im->uring.register_resources(im->fd, im->aligned_io_slab, kHeads, kSlotIoBufBytes);
            chosen = EngramIoBackend::IoUring;
        } else {
            chosen = EngramIoBackend::PthreadPool16;
        }
    } else if (chosen == EngramIoBackend::IoUring) {
        if (im->uring.init(32u)) {
            im->uring.register_resources(im->fd, im->aligned_io_slab, kHeads, kSlotIoBufBytes);
        } else {
            chosen = EngramIoBackend::PthreadPool16;
        }
    }

    if (chosen == EngramIoBackend::PthreadPool16) {
        bool all_ok = true;
        for (int w = 0; w < kHeads; ++w) {
            im->workers[w].worker_id = w;
            im->workers[w].owner = im;
            if (pthread_create(&im->workers[w].tid, nullptr, &Impl::worker_entry, &im->workers[w]) == 0) {
                im->workers[w].started = true;
            } else {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) {
            im->stop_workers.store(true, std::memory_order_release);
            for (int w = 0; w < kHeads; ++w) {
                if (im->workers[w].started) {
                    im->workers[w].wake_seq.fetch_add(1u, std::memory_order_release);
                    futex_wake_u32(&im->workers[w].wake_seq, 1);
                    pthread_join(im->workers[w].tid, nullptr);
                    im->workers[w].started = false;
                }
            }
            chosen = EngramIoBackend::Serial;
        }
    }
    im->backend = chosen;
#else
    (void)safetensors_path;
    (void)requested_backend;
    delete im;
    return false;
#endif

    im->host_tags.assign(im->l1_slots, 0xFFFFFFFFu);
    const std::size_t vram_bytes = im->l1_slots * kRowDim * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMalloc(&im->d_vram_l1, vram_bytes));
    CUDA_CHECK(cudaMemset(im->d_vram_l1, 0, vram_bytes));

    const std::size_t ring_bytes = static_cast<std::size_t>(kNumStagingBufs) * sizeof(EngramStagingPacket);
    CUDA_CHECK(cudaMallocHost(&im->h_staging_ring, ring_bytes));
    CUDA_CHECK(cudaMalloc(&im->d_staging_ring, ring_bytes));
    std::memset(im->h_staging_ring, 0, ring_bytes);
    for (int b = 0; b < kNumStagingBufs; ++b) {
        CUDA_CHECK(cudaEventCreateWithFlags(&im->h2d_done_ev[b], cudaEventDisableTiming));
        im->buf_in_flight[b] = false;
    }

    im->stats.o_direct_active = im->o_direct;
    im->stats.file_size_bytes = im->file_size;
    im->stats.table_rows = im->total_rows;
    im->stats.vram_pool_bytes = vram_bytes;
    im->stats.active_backend = im->backend;
    im->stats.l1_slots = im->l1_slots;

    impl_ = im;
    return true;
}

void EngramAsyncOpt::close_pool() {
    if (impl_ == nullptr) return;
    if (impl_->prefetch_pending) {
        impl_->finish_fetch();
    }
#if defined(__linux__)
    impl_->stop_workers.store(true, std::memory_order_release);
    for (int w = 0; w < kHeads; ++w) {
        if (impl_->workers[w].started) {
            impl_->workers[w].wake_seq.fetch_add(1u, std::memory_order_release);
            futex_wake_u32(&impl_->workers[w].wake_seq, 1);
            pthread_join(impl_->workers[w].tid, nullptr);
            impl_->workers[w].started = false;
        }
    }
    impl_->uring.destroy();
#endif
    for (int b = 0; b < kNumStagingBufs; ++b) {
        if (impl_->buf_in_flight[b] && impl_->h2d_done_ev[b] != nullptr) {
            (void)cudaEventSynchronize(impl_->h2d_done_ev[b]);
            impl_->buf_in_flight[b] = false;
        }
        if (impl_->h2d_done_ev[b] != nullptr) {
            cudaEventDestroy(impl_->h2d_done_ev[b]);
            impl_->h2d_done_ev[b] = nullptr;
        }
    }
    if (impl_->d_staging_ring != nullptr) cudaFree(impl_->d_staging_ring);
    if (impl_->h_staging_ring != nullptr) cudaFreeHost(impl_->h_staging_ring);
    if (impl_->d_vram_l1 != nullptr) cudaFree(impl_->d_vram_l1);
    if (impl_->aligned_io_slab != nullptr) std::free(impl_->aligned_io_slab);
#if defined(__linux__)
    if (impl_->fd >= 0) ::close(impl_->fd);
#endif
    delete impl_;
    impl_ = nullptr;
}

void EngramAsyncOpt::compute_row_ids(int tok_m2, int tok_m1, int tok_0, std::uint32_t out_row_ids[16]) const {
    if (impl_ != nullptr) {
        impl_->compute_ids(tok_m2, tok_m1, tok_0, out_row_ids);
    }
}

void EngramAsyncOpt::lookup_sync(int tok_m2, int tok_m1, int tok_0, __nv_bfloat16* d_out_2048, cudaStream_t stream) {
    if (impl_ == nullptr) return;
    impl_->start_fetch(tok_m2, tok_m1, tok_0);
    impl_->finish_fetch();
    const EngramStagingPacket* d_pkt = impl_->upload_active_packet(stream);
    engram_scatter_gather_out_kernel<<<1, 256, 0, stream>>>(impl_->d_vram_l1, d_pkt, d_out_2048);
    CUDA_CHECK(cudaGetLastError());
}

void EngramAsyncOpt::prefetch_async(int tok_m2, int tok_m1, int tok_0) {
    if (impl_ == nullptr) return;
    impl_->start_fetch(tok_m2, tok_m1, tok_0);
}

void EngramAsyncOpt::wait_and_inject_layer2(__nv_bfloat16* d_R_4xH, float scale, cudaStream_t compute_stream) {
    if (impl_ == nullptr) return;
    if (impl_->prefetch_pending && impl_->active_num_misses > 0) {
        // Critical WDDM/WSL2 optimization: flush queued Layer 0-1 GPU work to hardware
        // BEFORE blocking CPU on NVMe I/O so GPU Layers 0-1 truly overlap with NVMe QD=16 reads!
        (void)cudaStreamQuery(compute_stream);
    }
    impl_->finish_fetch();
    const EngramStagingPacket* d_pkt = impl_->upload_active_packet(compute_stream);
    engram_scatter_gather_inject_kernel<<<1, 256, 0, compute_stream>>>(
        impl_->d_vram_l1, d_pkt, d_R_4xH, scale);
    CUDA_CHECK(cudaGetLastError());
}

void EngramAsyncOpt::wait_and_gather_out(__nv_bfloat16* d_out_2048, cudaStream_t compute_stream) {
    if (impl_ == nullptr) return;
    if (impl_->prefetch_pending && impl_->active_num_misses > 0) {
        (void)cudaStreamQuery(compute_stream);
    }
    impl_->finish_fetch();
    const EngramStagingPacket* d_pkt = impl_->upload_active_packet(compute_stream);
    engram_scatter_gather_out_kernel<<<1, 256, 0, compute_stream>>>(
        impl_->d_vram_l1, d_pkt, d_out_2048);
    CUDA_CHECK(cudaGetLastError());
}

void EngramAsyncOpt::clear_l1_cache() {
    if (impl_ == nullptr) return;
    if (impl_->prefetch_pending) {
        impl_->finish_fetch();
    }
    std::fill(impl_->host_tags.begin(), impl_->host_tags.end(), 0xFFFFFFFFu);
}

void EngramAsyncOpt::reset_stats() {
    if (impl_ == nullptr) return;
    impl_->stats.total_head_lookups = 0;
    impl_->stats.vram_l1_hits = 0;
    impl_->stats.vram_l1_misses = 0;
    impl_->stats.ssd_bytes_read = 0;
    impl_->stats.ssd_pread_us_total = 0.0;
    impl_->stats.critical_wait_us_total = 0.0;
    impl_->stats.token_lookups = 0;
    impl_->stats.zero_miss_tokens = 0;
    impl_->stats.h2d_batches = 0;
    impl_->stats.h2d_bytes_total = 0;
    impl_->stats.cpu_sync_stalls = 0;
    impl_->stats.prefetch_submit_us_total = 0.0;
}

EngramOptStats EngramAsyncOpt::stats() const {
    return (impl_ != nullptr) ? impl_->stats : EngramOptStats{};
}

EngramIoBackend EngramAsyncOpt::active_backend() const {
    return (impl_ != nullptr) ? impl_->backend : EngramIoBackend::Auto;
}

bool EngramAsyncOpt::is_open() const {
    return impl_ != nullptr;
}

}  // namespace qwen4::moe
