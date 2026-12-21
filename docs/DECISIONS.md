# Architectural Decisions Log (`qwen4-sm120`)

Concise record of settled architectural decisions and engineering invariants so contributors and cross-session agents do not re-litigate resolved trade-offs.

---

## ADR-001: Zero Third-Party Compute Libraries in Core Runtime
- **Status**: Accepted & Enforced
- **Decision**: `libqwen4_sm120`, `libqwen4_sm120_capi.so`, and all flagship inference/verifier executables (`run_q4sm120_final`, `run_qwen4_real_opt`, `verify_q4sm120_cuda`, `test_longctx_modules`) link **only `CUDA::cudart` and `Threads::Threads`**. `cuBLAS`, `cuBLASLt`, `cuDNN`, `CUTLASS`, `FlashInfer`, `ggml`, and `PyTorch` are strictly forbidden in `include/` and `kernels/`.
- **Rationale**: Preserves white-box control over `sm_120a` instruction schedules, zero-spill register budgets, binary size, and clean-room MIT licensing. `cuBLASLt` and `PyTorch` remain isolated in optional referee benchmarks (`bench/`, gated by `QWEN4_BUILD_CUBLAS_JUDGES`) and offline verification/packing scripts (`verify/`, `scripts/`).
- **Enforcement**: `scripts/check_repo_harness.py`, `scripts/lint_all.sh`, `scripts/ci_check_ptxas_and_symbols.py`, and `.github/workflows/ci.yml`.

---

## ADR-002: Consumer Blackwell `sm_120a` Execution Model (No `tcgen05` / `wgmma`)
- **Status**: Accepted & Enforced
- **Decision**: Target `-arch=sm_120a` with `CUDA 12.8` (`nvcc 12.8.93`) and `g++-14` (`CMAKE_CUDA_STANDARD=17` to avoid the `cudafe++` + libstdc++ C++20 `stl_construct.h` ICE while host CXX stays C++20). Use warp-level `mma.sync` (`kind::mxf4nvf4` NVFP4, `kind::mxf8f6f4` 2× FP8, BF16 `m16n8k16`), `ldmatrix`, `cp.async`, and TMA (`UTMALDG`).
- **Rationale**: Consumer Blackwell (`sm_120`) lacks datacenter TMEM and rejects `tcgen05` (UMMA) and Hopper `wgmma` at `ptxas`. Every production kernel must compile with `0 B stack frame / 0 spill`.

---

## ADR-003: Single-User Multi-Session (2–4 Sessions) & 128K-Native (1M-Capable) Hybrid Long Context
- **Status**: Accepted
- **Decision**: Optimize for a single local user running 2–4 concurrent or interleaved sessions up to **128K active context** on 16 GB VRAM (with zero hardcoded sequence caps so the same structures scale to 256K–1M):
  1. **30L Gated DeltaNet**: Constant-size FP32 recurrent state (~60 MiB total across 30 layers, independent of sequence length) with async GPU↔Pinned-Host session swap (~5 ms) and prefix checkpoints.
  2. **10L QSA Sparse Attention**: True Qwen4 QSA Indexer (`H=4`, `Hkv=1`, `D=128`, 4:1 compressed-K cache ~41 MiB @ 128K in FP8 on GPU, Top-512 block selection = 2048 token budget) paired with tiered **GPU hot-page + Pinned Host RAM cold-page** FP8/Q4 Paged KV (`kKvPageTokens = 16`, 4 indexer blocks/page, refcounted CoW pages for shared System Prompt prefix caching).
  3. **Long-Context RoPE**: Full FP64 inverse frequency and FP64 Cody-Waite range reduction (`rope_sincos_theta_f64` in `include/qwen4_sm120/common.cuh`) across QSA, Indexer, and MTP `blk.40`, maintaining phase accuracy up to 1M positions at `rope_theta = 1e7`.
- **Rationale**: Dense BF16 KV at 128K blows past 16 GB VRAM (where model weights occupy ~14.4 GiB and Windows WDDM desktop reserves ~1.5–2.2 GiB), triggering silent WDDM Shared GPU Memory paging. Qwen4's native 30L GDN + 10L sparse QSA geometry makes 128K fit cleanly within <=1 GiB GPU KV headroom.

---

## ADR-004: Daemon Wire Protocol v2 -> Stable Public C ABI Transition
- **Status**: Accepted
- **Decision**:
  1. **Immediate Hardening (`proto=2`)**: Upgrade `run_q4sm120_final --daemon` ↔ `scripts/q4sm120_chat_server.py` with:
     - Handshake `READY proto=2 max_seq=<N> features=sampling,cancel,sessions` (backward-compatible with plain `READY`).
     - Single-terminal framing: every `REQ`/`REQV2` emits **exactly one** terminal line (`DONE ... finish_reason=<stop|length|cancelled>` OR `ERROR <code> [k=v ...]`, never trailing `DONE` after `ERROR`).
     - Extended request `REQV2 <compact_json_meta> -- <csv_ids>` carrying sampling parameters (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed`) and `session_id`.
     - Out-of-band `CANCEL` handled by a dedicated stdin reader thread (`std::atomic<bool>`) so mid-stream SSE client disconnects never poison subsequent requests.
  2. **Long-Term Interface (`include/qwen4_sm120/q4sm120_api.h`)**: Introduce a clean C ABI over modular headers (`kernels/engine/`) so C++ CLI, Python bindings, and third-party frontends can call the engine directly without brittle text pipes.

---

## ADR-005: Dual-Track 6-Dimension Benchmarking & Long-Context Quality Gates
- **Status**: Accepted
- **Decision**: Benchmark against `ik_llama.cpp`, `llama.cpp`, and `ExLlamaV3` along two explicit tracks so kernel efficiency and quantization quality are never conflated:
  - **Same-File Track**: Identical `UD-IQ2_XS` GGUF (`run_qwen4_real_opt` vs `ik_llama.cpp`/`llama.cpp`).
  - **Iso-Quality Track**: Production `.q4sm120 v2.3` + `.engram4k` + `blk.40` MTP (`run_q4sm120_final`) vs OSS servers.
  - **6 Mandatory Dimensions**: (1) Throughput (PP/TG across context lengths & P:D ratios), (2) Tail latency (cold start, TTFT p50/p95, ITL p50/p95/p99 & CV), (3) Energy efficiency (`W`, `tok/J`), (4) Memory footprint (VRAM resident/peak, WDDM shared-memory paging probe, Host RSS), (5) Quality & long-context gates (4K–128K NIAH, long-gen anti-repetition, arithmetic/code regression, prefill-vs-decode equivalence), (6) 10-minute sustained thermal soak.

---

## ADR-006: `FP8_W4A16` Default Prefill & `.q4sm120 v2.3` Quantization Policy
- **Status**: Accepted
- **Decision**:
  - Prefer `FP8_W4A16` (W4A16 BF16 dense projections + exact FP32 GDN + 2× FP8 MoE) over `FP8_FAST` (W4A4 dense with static `kActScale = 1/8` + FP16-carry GDN) as the accuracy-safe default prefill path; keep `FP8_FAST` strictly opt-in.
  - Standardize 16 GB production weight packs on `.q4sm120 v2.3` (protecting `L00..L06` + `L33..L39` + all `down` projections in `HQ3_G32` with 4-domain multilingual `imatrix-E8P` on middle layers).
- **Rationale**: Root-cause audit confirmed `FP8_FAST` subnormal collapse on static `kActScale = 1/8` + FP16-carry GDN caused the 81.25% `L4_equiv` Top-1 divergence, while `v2.2`'s demotion of `L04..L06` gate/up caused its `3/4` arithmetic smoke failure (`v2.3` restores `4/4` PASS and improves `L5 Top-1` to `84.93%` / `Top-5 98.17%`).

---

## ADR-007: Canonical Windows Source Tree <-> WSL2 Build/GPU Lock & Memory Safety
- **Status**: Accepted & Enforced
- **Decision**:
  - The Windows workspace (`<repo-root>`) is the **sole canonical source of truth**. The Linux/WSL2 ext4 mirror (`$QWEN4_ROOT`) holds compiled `build*` trees and large local model files (`models/`). Never edit source files directly in the WSL2 mirror; sync Windows -> `$QWEN4_ROOT` before builds.
  - Serialize all `nvcc` builds (`-j2` max) and GPU runs (1 active GPU process at a time) under a single Build/GPU lock.
  - Never modify external read-only benchmark baselines (`$QWEN4_BENCH_DIR`).
- **Rationale**: WSL2 Host RAM is capped at `15 GiB`; triggering `init.scope` `oom_kill=1` causes `systemd` to terminate the entire WSL2 session after 90s. Simultaneous GPU runs on a 16 GB WDDM GPU corrupt timing and risk VRAM exhaustion / WDDM paging.

---

## ADR-008: Executable Repo Harness & Ratcheted Code Hygiene
- **Status**: Accepted & Enforced
- **Decision**: Convert prose rules into fast, zero-flakiness deterministic checks (`scripts/check_repo_harness.py`, wired into `scripts/lint_all.sh`, `scripts/install_git_hooks.sh`, and `.github/workflows/ci.yml`) where every failure emits exact `file:line` plus a concrete `Fix:` instruction:
  - Ban process jargon (`Phase 1/2/3/4`, `P0/P1/P2`, `Wave 1/2`) in all new/hardened code, filenames, comments, and identifiers (using a shrinking ratchet cap on untouched legacy Stage 1–5 files).
  - Enforce `CMakeLists.txt` core link boundaries, zero `exit()`/`abort()` in `include/`/`kernels/` (strict 0 across all core headers/kernels), runtime GPU hardware querying (`query_sm_count`/`query_l2_bytes`), checked CUDA allocations (`CUDA_RETURN_IF_ERROR`/`CUDA_TRY_CLEANUP`), and Repo Map / cross-tool shim (`AGENTS.md`/`ARCHITECTURE.md`/`CLAUDE.md`) synchronization + `docs/archive/` isolation.

---

## ADR-009: GPU-Resident `Q4_0` 128K KV Preset & 2-Tier LRU Prefix/Session Page Reclamation
- **Status**: Accepted & Verified on RTX 5060 Ti (`#56`)
- **Decision**:
  1. **GPU-Resident 128K in `Q4_0`**: Raise the GPU KV pool budget to `768 MiB` while enforcing a strict `420 MiB` WDDM safety reserve, and auto-select `Q4_0` in `libqwen4_sm120_capi.so` when `max_seq > 65536` (overridable via `QWEN4_KV_FORMAT=q4_0|fp8_e4m3|bf16`). Reserve `>= 2048` Pinned Host spillover pages when `max_seq > 16384` (~188 MiB host RAM) for seamless multi-session overflow.
  2. **2-Tier LRU Page Reclamation**: Under pool pressure in `HybridSessionPool::ensure_session_tokens` and `LongCtxSessionAdapter::ensure_tokens_prefer_gpu`, reclaim pages in strict priority order before returning `cudaErrorMemoryAllocation`: (1) evict oldest LRU `prefix_cache` entries first, (2) reclaim cold pages held by LRU inactive background sessions second.
  3. **Honest 16 GB VRAM Trade-Off**: Without `mtp40`, 40L `v2.3` + `Q4_0` 128K holds all `8,448` pages GPU-resident (`15,162 MiB` used / `889 MiB` free at `125,222` tokens, zero WDDM paging). Combining `mtp40` (`234 MiB`) + full 128K `Q4_0` simultaneously pushes total allocation into WDDM shared memory (`+590 MiB` shared delta); disable `mtp40` or lower GPU KV budget when targeting >64K context on 16 GB cards.
- **Rationale**: Verified in `docs/whitebox/SIX_DIM_AND_128K_VERIFICATION_REPORT.md`: eliminates PCIe spill latency at 128K, passing `9/9` NIAH (`4K–125K`, `915.5 tok/s` PP & `73.7 tok/s` HTTP decode at `125,222` tok) with zero page leaks across 57+ live requests.
