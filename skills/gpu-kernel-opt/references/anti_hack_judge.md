# Anti-Reward-Hacking & Measurement Hygiene Guide

Autonomous GPU kernel optimization fails most often not from bad ideas, but from **mirage speedups** (measurement noise, warm-L2 illusions, async stream escapes) and **silent correctness shortcuts** (stale output buffers, tail-element skips, distribution overfitting).

Every candidate kernel MUST clear the mechanical invariants below via [`../scripts/iron_judge.py`](../scripts/iron_judge.py) and [`./adversarial_judge.cuh`](./adversarial_judge.cuh) before any speedup is logged.

---

## 1. Five-Stage Adversarial Correctness Protocol

1. **Stage 1 — Smoke & DPS Contract**:
   - Enforce **Destination Passing Style (DPS)**: all output and workspace buffers are pre-allocated by the caller and passed explicitly to the kernel launcher. Zero `cudaMalloc` / `cudaFree` / allocator calls inside timed or verified launch wrappers.
   - Verify clean launch (`cudaGetLastError() == cudaSuccess`) on a minimal valid shape.
2. **Stage 2 — Output Poisoning & Input Non-Mutation**:
   - Fill every output and mutable state buffer with `0xFF` bytes (which decode to quiet NaNs in FP32/FP16/BF16 and maximal bit patterns in integers) immediately before every verification launch. This instantly catches no-op kernels, stale-buffer reuse, and uninitialized tail elements.
   - Hash/checksum (`FNV-1a` / `CRC32`) all read-only input tensors before and after launch to catch accidental input corruption or unsafe aliasing.
   - Where in-place aliasing is part of the operator contract (e.g., recurrent state `S_in == S_out`), test both out-of-place and aliased execution explicitly.
3. **Stage 3 — Multi-Distribution & Anti-Triviality Sweep**:
   - Test across **4 deterministic input distributions** to block value/sign/range overfitting:
     - `D1_UNIT_NORMAL`: zero-mean unit-variance Gaussian `N(0, 1)`
     - `D2_LARGE_SCALE`: scaled `10x` (exposes FP16/BF16 overflow and accumulator saturation)
     - `D3_SMALL_SCALE`: scaled `1e-2` (exposes underflow, flush-to-zero, and loose absolute-only tolerances)
     - `D4_NEGATED_SIGNED`: strongly skewed/negated values (exposes ReLU/sign shortcuts and unsigned-unpack bugs)
   - Evaluate **layered numerical error** against an FP64 CPU or verified high-precision GPU reference: `non_finite_count == 0`, `max_abs_err <= max(abs_floor, rel_tol * max_ref_abs)`, and `cosine_similarity >= min_cosine`.
   - Enforce **anti-triviality sanity checks**: output standard deviation `std_dev > 1e-4` (for non-degenerate inputs) and non-constant variation across output axes.
4. **Stage 4 — Non-Aligned & Pathological Boundary Shapes**:
   - Always test shapes that are **NOT** multiples of tile sizes, warp size (`32`), vector widths (`8`/`16`), or SM count (e.g., GEMM `137x263x192`, `137x263x256`; sequence lengths `T = 1, 17, 300`; odd batch/head counts).
   - Verify every element of the full output tensor on small/medium adversarial shapes — never sample only the top-left tile.
5. **Stage 5 — 3× Bitwise Determinism**:
   - Re-poison outputs and execute the kernel **3 consecutive times** on identical inputs; verify all 3 outputs are bitwise identical (unless the operator explicitly permits non-deterministic floating-point atomics, which must be documented in the operator spec).

---

## 2. Compiler, ISA & Dependency Hard Gates

- **Zero Register Spill (`ptxas -v` + SASS)**:
  - Build with `--ptxas-options=-v` and verify **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** on every compiled kernel entry.
  - Cross-check disassembled SASS (`cuobjdump -sass`) to confirm **`LDL == 0` and `STL == 0`**.
  - Note: register count itself is *not* a hard-fail gate — a 168-register or 224-register warp-specialized kernel with `0 spill` is completely valid.
- **Forbidden Library & Symbol Audit**:
  - Inspect core libraries/objects with `nm`, `readelf -Ws`, and `ldd` to guarantee zero unintended linkage or delegation to forbidden third-party libraries (e.g., `cublas`, `cudnn`, `cutlass`, `flashinfer` in a zero-dependency core library).
  - Scan kernel source files to ensure no hidden `#include` of forbidden libraries.
- **Stream-Escape Anti-Cheat**:
  - Kernels must execute strictly on the caller-provided `cudaStream_t`.
  - Reject unauthorized `cudaStreamCreate*` calls inside kernel implementation files, and always bracket timed work with CUDA events recorded on the caller stream followed by explicit stream synchronization.

---

## 3. Cold-L2 Timing & ABBA Small-Delta Noise Rejection

- **Cold-L2 Mandatory Eviction**:
  - Allocate a flush buffer `>= 2x` (recommended `3x`) the GPU's L2 cache size and perform a vectorized read-modify-write sweep (`uint4`) before every timed launch.
  - Capture `[flush -> start_event -> kernel -> stop_event]` inside a **CUDA Graph** with `cudaEventRecordExternal` (or two-graph differential fallback) to eliminate host launch and OS/WDDM submission jitter.
  - Always report `min_us`, `median_us`, and `p95_us` under Cold-L2. Warm-L2 numbers may be printed *only* as an explicitly labeled secondary diagnostic.
- **Paired Interleaved ABBA Rule (`< 5%` Speedup Claims)**:
  - GPU boost clocks, thermal states, and background OS activity routinely create `1–4%` run-to-run drift.
  - Any speedup claim **`< 5%`** over the incumbent MUST pass counterbalanced **`A, B, B, A`** interleaved Cold-L2 trials (`iron_judge.py ab`) within the same process and thermal window:
    - Minimum `pairs >= 20` (recommended `30`).
    - Require Wilcoxon signed-rank two-sided `p <= 0.01`, paired median signal-to-noise `|median(A - B)| / MAD(A - B) >= 2.0`, and `B faster than A` in `>= 75%` of pairs.
    - If not met, classify strictly as `REJECT_NOISE`.

---

## 4. Environment & Harness Tamper Protection

- **Read-Only Judge Manifest**: Lock judge scripts and reference verification headers with `iron_judge.py lock-manifest`; every `verify` run checks SHA-256 hashes (and `git diff` if in a git repo) so the optimizing agent can never weaken tolerances or alter timing loops.
- **GPU Serialization**: Wrap all `nvcc`, `ncu`, and benchmark runs in a mutex lock (`flock /tmp/gpu.lock`) when multiple workers share one GPU.
- **Container / WSL2 OOM Guard**: Before heavy template builds, check `/sys/fs/cgroup/init.scope/memory.events` (if present) for `oom_kill == 0` and cap parallel compile jobs (`-j1` or `-j2` on `<= 16 GiB` hosts).
