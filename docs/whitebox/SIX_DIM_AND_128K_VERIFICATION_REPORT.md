# 6-Dimension Apples-to-Apples & 128K Long-Context Verification Report

Date: 2026-12-20  
Referee: Independent Verification Referee (`@verifier`)  
Hardware: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a`, 36 SMs, 32 MiB L2, 16,311 MiB VRAM, 180 W TDP, Driver `610.88`)  
Host: WSL2 Ubuntu 26.04 (15 GiB RAM), CUDA 12.8 (`nvcc 12.8.93`), `g++-14`

---

## 1. Hard Mechanical & Static Guardrail Gates

| Gate | Scope | Result |
|---|---|---|
| `ptxas -v` zero-spill audit (`ci_check_ptxas_and_symbols.py`) | Full build (`562` kernels) + final 128K rebuild (`61` kernels) | **PASS** (`0 B stack`, `0 B spill stores`, `0 B spill loads`) |
| Zero third-party kernel libs (`nm -u` & `ldd`) | `libqwen4_sm120.a`, `libqwen4_sm120_capi.so`, `run_q4sm120_final`, `run_qwen4_real_opt`, `test_longctx_modules` | **PASS** (`libcudart` + `pthread` only; 0 cuBLAS/cuDNN/CUTLASS/FlashInfer/ggml) |
| Strict zero `exit()` / `abort()` in core libs | `libqwen4_sm120.a`, `libqwen4_sm120_capi.so`, all 64 `include/` & `kernels/` files | **PASS** (0 `exit`/`_exit`/`quick_exit`/`abort` symbols) |
| `bash scripts/lint_all.sh` (`[1/6]..[6/6]`) | Python AST/LF, Shell `bash -n`/LF, 0 3rd-party, 0 privacy/path leaks, OSS files, 7/7 `check_repo_harness.py` guardrails | **PASS** (0 failures, 0 warnings) |
| Standalone GPU module suite (`./build/test_longctx_modules`, `CUDA_LAUNCH_BLOCKING=1`) | Sampler FP64 parity, MTP & SAM rejection sampling TVD, 2-tier Paged KV (BF16/FP8/Q4_0), QSA Indexer 12/12 needles + 128K FP64 RoPE (`cos=0.9999988`), Multi-Session async swap + CoW prefix sharing + full-pool pressure eviction | **PASS** (**5/5 ALL PASS**, zero page leaks) |
| Host Sanitizers (`g++-14` ASan/UBSan & TSan) | `include/qwen4_sm120/cpu_suffix_drafter.hpp` (overflow, reset, 128K sizing, 4-thread) | **PASS** (0 ASan/UBSan errors, 0 TSan races) |

---

## 2. Live 40-Layer 128K Long-Context & Quality Verification (`verify/eval_long_context.py`)

Measured live against `q4sm120_chat_server.py --backend capi` (`libqwen4_sm120_capi.so`, `qwen4-35b-a3b.v2.3.q4sm120` + `engram4k`, `--max-seq 131072`, auto `Q4_0` GPU-resident Paged KV + True 10L QSA Indexer, `--prefill-mode fp8_w4a16`, `--spec sam`):

### A. Needle-in-a-Haystack (4K to 125K Tokens — **9/9 = 100.0% PASS**)
| Context Tier | Prompt Tokens | Needle Depths Tested | Exact Passkey Accuracy | TTFT (s) | Prefill Speed | Post-Run VRAM Used / Free |
|---|---:|---|---:|---:|---:|---|
| **4K** | ~4,096 | `0%`, `50%`, `100%` | **3/3 (100%)** | `3.36 – 3.76 s` | ~`1,200 tok/s` | `15,081 / 970 MiB` |
| **16K** | ~16,416 | `0%`, `50%`, `100%` | **3/3 (100%)** | `15.34 – 15.91 s` | ~`1,060 tok/s` | `15,081 / 970 MiB` |
| **32K** | `32,794` | `50%` | **1/1 (100%)** | `24.60 s` | `1,333 tok/s` | `15,100 / 951 MiB` |
| **64K** | `65,675` | `50%` | **1/1 (100%)** | `59.52 s` | `1,103 tok/s` | `15,138 / 913 MiB` |
| **125K (128K tier)** | **`125,222`** | `50%` (`VEGA-7839-D050`) | **1/1 (100%)** | **`136.78 s`** | **`915.5 tok/s`** | **`15,162 / 889 MiB`** (`48 C`, `73.7 tok/s` HTTP decode) |

### B. Long Generation, Arithmetic/Code Regression & Prefill-vs-Decode Equivalence
| Gate | Measured Result | Details |
|---|---|---|
| **Arithmetic & Code Regression** | **8/8 (100.0%) PASS** | 6/6 multi-digit arithmetic (`347*29=10063`, `1234+5678=6912`, `9876-4321=5555`, `(48*17)+125=941`, `2^16=65536`, `17*23=391`) + 2/2 sandboxed Python code (`binary_search`, `is_balanced`) |
| **Long Generation (`1,536` tok)** | **2/3 cases PASS** | `long_technical_prose`: **PASS** (`0.0%` n-gram repeat, no loop); `structured_json_generation` (16 objects): **PASS** (`json_valid=True`, `0.0%` repeat); `tool_call_validity`: FAIL (model emitted prose/alternate format rather than strict OpenAI/tag schema) |
| **Prefill-vs-Decode Equivalence (`fp8_w4a16`)** | `93.75%` (16 tok) / `92.19%` (64 tok) | 16-tok `min_cos=0.9916`, `max_err=3.23`; 64-tok `min_cos=0.9750`, `gdn_state_cos=0.9975` (up from legacy `fp8` default `62.50%` Top-1, `min_cos=0.9334`) |

### C. Multi-Session Hybrid State Pool & Live HTTP Protocol Soak
- **Live 40L Multi-Session + Shared Prefix Caching (`--max-seq 131072`)**:
  - `sessB` sharing 64-token system prompt achieved `prefix_matched=64` (`158.04 tok/s` decode); `sessA` swap-back continuation achieved `prefix_matched=79` (TTFT `237.89 -> 35.25 ms`, **6.7x faster**, `153.39 tok/s` decode).
- **Live GPU HTTP Soak (`verify/test_server_protocol.py --live-url`, `--backend capi`, 30 rounds, 4 concurrent/switching sessions)**:
  - **5/5 PASS**: `health_ready`, `validation_400_422` (`400`/`422`), `stop_sequence_trim`, `sse_disconnect_isolation` (3 rounds, zero token bleed), `live_soak` (`p50=72.6 ms`, `p95=138.33 ms`, `session_swaps=26`, `0 errors`).
- **CPU Mock Protocol & Soak Suite (`verify/test_server_protocol.py`)**: **11/11 PASS** (incl. `capi_ctypes_adapter` + 1,000-round soak in `1.18 s`, `p50=1.14 ms`, `p99=1.52 ms`, RSS delta `+0.25 MiB`).

---

## 3. 6-Dimension Apples-to-Apples Benchmark Comparison

### Track A: Same-File GGUF (`Qwen4-35B-A3B-UD-IQ2_XS`, 2-shard 23 GiB GGUF)
| Engine & Commit | Explicit Flags | `pp512` (tok/s) | `pp2048` (tok/s) | `pp4096` (tok/s) | `tg128` (tok/s) | Cold Boot (ms) | Pure Decode Energy | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`qwen4_real_opt`** (zero-cuBLAS) | `--model shard1 --ple shard2 --ignore-eos` | **1,553.8** | **2,301.5** | 2,162.1 | 98.4 GPU / 97.0 wall | ~5,500 | ~`1.1–1.2 tok/J` | **13,677 MiB** (`169.8 MiB` Host HWM) |
| **`ik_llama.cpp`** (`03a2ac05`) | `-ngl 999 -fa 1 -fmoe 1 -dple -b 2048 -ub 512` | 1,234.6 | 2,098.7 | 2,241.7 | **102.0** (`tg512`: `100.2`) | — *(1M default ctx OOMs without `-c`)* | **`1.253 tok/J`** (`79.98 W`) | 14,297 MiB |
| **`llama.cpp`** (`221f47fe`) | `-ngl 99 -fa 1 -b 2048 -ub 512` | **2,655.9** | **2,719.1** | **2,770.1** | 84.5 | 12,327 | — | ~14,200 MiB |

### Track B: Iso-Quality Flagship (`qwen4-sm120` `v2.3` + `Engram4K` + `MTP40`, Live HTTP/SSE via `bench_six_dim.py`)
| Dimension | Metric | Measured Result (`qwen4_sm120_v23_hybrid`) | Notes |
|---|---|---:|---|
| **1. Throughput** | Short `282->128` (HTTP/SSE) | **PP `711.8` / TG `193.7 tok/s`** | **1.90x** faster decode than `ik_llama.cpp` native `tg128` (`102.0 tok/s`) |
| | Medium `2.8K->128` (HTTP/SSE) | **PP `1,154.6` / TG `137.8 tok/s`** | TTFT `2,402.6 ms` |
| | Long `10K->128` (HTTP/SSE) | **PP `1,085.8` / TG `131.2 tok/s`** | TTFT `9,256.5 ms`; flat decode across 10K via QSA Indexer |
| | Native CLI Cold-L2 TG32 (`d=512..543`) | **`158.29 tok/s`** (`T=3 SAM`: `349.85 max tok/s`) | `ITL p50=6.212 / p95=6.751 / p99=6.873 ms` |
| **2. Tail Latency** | Cold Server Boot / TTFT / ITL | Boot **`4,834.7 ms`**, TTFT `p50=704.1 / p95=719.7 ms` | ITL `p50=0.34 ms`, `p95=18.17 ms`, `p99=20.57 ms`, `CV=1.099` (speculative T=3 burst pattern) |
| **3. Energy** | Mean / Peak Power & Decode `tok/J` | `114.8 W` mean / `127.6 W` peak; Short **`2.213 tok/J`** | Thermal soak mean power `105.7 W` |
| **4. Memory** | VRAM Peak / Host HWM / WDDM | `15,384 MiB` peak (with MTP40 + 128K Q4_0), Host `970 MiB` | Without MTP40 (`--backend capi --spec sam`): **`15,162 MiB` VRAM / `889 MiB FREE`** even at `125,222` tokens. With MTP40 + 128K Q4_0 simultaneously, WDDM probe recorded `590.5 MiB` shared-memory delta (host pinned spillover + WDDM margin). |
| **5. Quality** | `eval_long_context.py` v1.0 | **NIAH 100% (9/9, 4K–125K)**, **Regression 100% (8/8)** | Long-Gen `2/3` (`0.0%` repeat, valid 16-obj JSON), Prefill/Decode Top-1 `92.19%` |
| **6. Thermal Soak** | `120.8 s` Sustained Soak (`30 s` buckets) | Start **`125.5` -> Steady `130.3 tok/s`** (**`-3.87%` decay**) | Peak temp **`47.0 C`**, steady SM **`2,883 MHz`**, **`0` errors** |

---

## 4. Known Limitations & Transparent Notes

1. **`compute-sanitizer` on WSL2 WDDM**: Both CUDA 12.8 (`2025.1.0.0`) and CUDA 13.1 (`2025.4.1.0`) `compute-sanitizer` require a one-time Windows Administrator execution of NVIDIA's `EnableDebuggerInterface.bat` to unlock the WDDM debugger interface. Until enabled on the host, hardware verification relies on `CUDA_LAUNCH_BLOCKING=1`, `ptxas -v` 0-stack/0-spill checks, strict `cudaError_t` propagation, Host ASan/UBSan/TSan, and Nsight Systems/Compute (`nsys` + `ncu`, both verified working natively on WDDM).
2. **Tool-Call Schema Formatting**: In `eval_long_context.py` `long_gen`, the 1K technical prose and 16-object JSON generation both passed with `0.0%` repetition, while the strict `tool_call_validity` check did not match expected `<tool_call>` / native `tool_calls` JSON wrapper on this prompt; tuning the Qwen4 tool-calling system prompt template in `q4sm120_chat_server.py` is a clean follow-up.
3. **128K + MTP40 VRAM Headroom**: Running 128K GPU-resident `Q4_0` KV (`~805 MiB`) together with `mtp40` (`234 MiB`) peaks at `15,384 MiB` on a 16 GB WDDM desktop (showing `590.5 MiB` WDDM shared delta); dropping `kMaxGpuKvBudget` slightly when `mtp40` is loaded (or keeping `mtp40` off for 128K sessions, where VRAM stays `15,162 MiB` / `889 MiB` free) eliminates shared-memory spillover cleanly.
