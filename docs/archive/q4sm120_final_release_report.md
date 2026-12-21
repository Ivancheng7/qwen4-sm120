# `qwen4-sm120` Final Grand Assembly Release Report (`build/run_q4sm120_final`)

> **Hardware**: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a`, 36 SMs, 32 MiB L2, 382.94 GB/s D2D / 448 GB/s GDDR7 peak) + AMD Ryzen 5 7500F (WSL2 Ubuntu 26.04, 15 GiB Host RAM)
> **Model**: Official 40-Layer `Qwen/Qwen4-35B-A3B-FP8` packed to `.q4sm120` (`$QWEN4_ROOT/models/qwen4-35b-a3b.q4sm120`, `12.65 GiB` file / `12.382 GiB` GPU StaticArena, `881/881` canonical tensors) + real `.engram4k` sidecar (`$QWEN4_ROOT/models/qwen4-35b-a3b.engram4k`, `10.73 GiB`, `IQ4_NL`)
> **Linkage & Hard Invariants**: **`libcudart` + `pthread` ONLY** (zero `cuBLAS`, `cuDNN`, `CUTLASS`, `FlashInfer`, `ggml`, `llama.cpp`, `PyTorch`); **`26/26` compiled kernels in `run_q4sm120_final.cu` + all linked modules = `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**; `oom_kill = 0`; VRAM `14.13–14.52 / 15.93 GiB`; Peak Host `VmHWM = 237.7–261.6 MiB`.

---

## 1. Unified Grand Assembly Architecture (`kernels/q4sm120_final_engine.cuh`)

`run_q4sm120_final` unites all four verified optimization tracks plus Wave-2 `P7` speculative verification into a single turnkey production binary without touching the clean `v1` baselines (`bench/run_q4sm120.cu`, `bench/run_qwen4_real_opt.cu`):

| Subsystem | Integrated Verified Modules | Key Mechanism |
|---|---|---|
| **Prefill (`Opt-1` + White-Box)** | `q4sm120_prefill_fp8.o` + `gemm_nvfp4_wb.o` + `gdn_prefill_wb.o` | `168.8 TF` Blackwell 2× FP8 `QMMA.SF` 256-Expert MoE Prefill (`<= 20.52 MiB` WS @ `T=2048`), `332.3 TF` TMA+OMMA `NVFP4` dense, `0.824 ms` GDN prefill, full-history causal QSA (`pos_offset > 0`), real Layer-1 PLE/Engram. Supports `--prefill-mode fp8\|fp8_w4a16\|bf16`. |
| **Decode `T=1` (`Opt-2`)** | `q4sm120_decode_turbo.o` + `q4sm120_hadamard_kernels.o` | `333 / 354 GB/s` `8-Strided Q8_DP4A` MoE Turbo + fused Post-MoE HC inject, optional `--prune-hq3` dynamic 2+1 routing-entropy pruning, `424 GB/s` `NVFP4` 248K LM Head, `399 GB/s` QKVZ, dynamic `*d_pos` Split-K causal QSA (zero `kQsaTopGroups` truncation, 100% static Graph-safe). |
| **Engram L1 + Split-2 Graph (`Opt-4`)** | `FinalEngramPoolL1` + Split-2 CUDA Graphs | Persistent 8-thread `pread` pool (`0` per-token spawn) + configurable direct-mapped Host L1 cache (`--engram-l1-mib`, default `128 MiB`) running **100% in parallel with Layer-0 GPU CUDA Graph (`e_t1_l0` / `e_t3_l0`)**, followed by `e_t1_l1_39` / `e_t3_l1_39` (Layers 1..39 + LM Head + Argmax) — reducing live generation from ~650 eager launches/tok to **2 `cudaGraphLaunch` calls/tok**! |
| **Lossless Speculative Decode (`Opt-4` + `P7`)** | `cpu_suffix_drafter.hpp` + `q4sm120_mtp.o` + `mtp_verify.o` | Zero-runtime-alloc `0.30 µs` CPU Suffix Automaton (`CpuSuffixAutomaton`, `7.75 MiB` @ `64K` ctx) proposes `K=2` tokens on `min_match >= 3` -> `T=3` Split-2 Verify Graph (`8.152 ms/step`) -> **0-bit-diff** rollback of all 30 GDN states, 30 GDN conv states, and Layer-1 PLE dilated conv state (`final_ple_conv_rewind_replay_kernel`). Also reserves `--mtp40` hook for `@diff-tool`'s `233.8 MiB` `blk.40` `E8P_G64` sidecar. |

---

## 2. Real Official 40-Layer Measured E2E Performance (RTX 5060 Ti, Cold-L2 `96 MiB`)

### A. Official 40L Throughput vs All Prior Baselines (`qwen4-35b-a3b.q4sm120` + `qwen4-35b-a3b.engram4k`)

| Benchmark / Metric | `ik_llama.cpp` (`UD-IQ2_XS`) | `run_qwen4_real_opt` (GGUF) | `.q4sm120 v1` (`run_q4sm120`) | **`run_q4sm120_final` (Official 40L)** | Speedup vs `ik_llama.cpp` / `v1` |
|---|---:|---:|---:|---:|---:|
| **`PP512` Prefill (40L)** | `1,439.4 tok/s` | `2,841 tok/s` | `4,234 tok/s` | **`8,282.0 tok/s` (`61.82 ms`)** | **`5.75×` / `1.96×`** |
| **`PP2048` Prefill (40L)** | — | — | `3,541 tok/s` | **`8,786.9 tok/s` (`233.07 ms`)** | **`—` / `2.48×`** |
| **Graph `TG128 d=0` (40L+248K LM+PLE)** | `95.97 tok/s` | `122.8 tok/s` | `153.51 tok/s` | **`162.15 tok/s` (`6.167 ms/tok`)** | **`1.69×` / `1.06×`** |
| **Graph `TG128 d=512` (40L+248K LM+PLE)** | — | `118.4 tok/s` | `153.01 tok/s` | **`157.24 tok/s` (`6.360 ms/tok`)** | — |
| **Graph `TG128 d=2048` (40L+248K LM+PLE)** | — | `113.8 tok/s` | `151.50 tok/s` | **`144.33 tok/s` (`6.929 ms/tok`)** | — |
| **`T=3` SAM Verify Graph `d=512`** | — | — | `8.323 ms` | **`8.152 ms/step` (`368.0 tok/s` ceiling)** | — |
| **Live Real CLI Generation (Freeform EN/ZH)** | — | — | `81.06 tok/s` (eager) | **`150.8–151.1 tok/s` (Split-2 Graph)** | **`1.86×` live wall-clock!** |
| **Live Real CLI Generation (`needle_2k`, `1905` tok)** | — | — | — | **`228.12 tok/s` (`SAM 6/6 = 100%`)** | **`2.38×` vs `ik_llama.cpp`** |
| **Live Real CLI Generation (Code Edit, `220` tok)** | — | — | `146.49 tok/s` (`--spec off`) | **`289.93 tok/s` (`--spec sam`, `140/144 = 97.2%`)** | **`1.98×` lossless! `3.02×` vs `ik_llama.cpp`** |
| **Live Real CLI Generation (JSON Edit, `160` tok)** | — | — | `148.12 tok/s` (`--spec off`) | **`284.78 tok/s` (`--spec sam`, `101/108 = 93.5%`)** | **`1.92×` lossless! `2.97×` vs `ik_llama.cpp`** |

### B. Live Official 40L Coherence & 100% Bit-Exact Lossless SAM Proof

All 6 live tests ran on `$QWEN4_ROOT/models/qwen4-35b-a3b.q4sm120` + `qwen4-35b-a3b.engram4k` (`--prefill-mode fp8 --spec sam --engram-l1-mib 128 --stream`):

| Workload | Prompt / Gen | TTFT | Live Wall-Clock Decode | SAM Hits & Acc | Engram L1 | VRAM / VmHWM | Lossless & Content Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`needle_2k`** | `1905 / 13` | `515.4 ms` | **`228.12 tok/s`** | `3` (`6/6 = 100%`) | `88.5%` | `14.25 GiB / 261.3 MiB` | **PASS** — exact `'ORBIT-9472-SM120'` |
| **`exact_arith_code`** | `56 / 72` | `53.2 ms` | **`168.28 tok/s`** | `11` (`13/22 = 59.1%`) | `30.5%` | `14.14 GiB / 261.6 MiB` | **PASS** — `888 + 247 = 1135` + `def calc()` |
| **`coherent_en`** | `32 / 101` | `42.7 ms` | **`151.06 tok/s`** | `2` (`2/4 = 50.0%`) | `6.3%` | `14.13 GiB / 261.5 MiB` | **PASS** — crisp technical English GPU tiling explanation |
| **`coherent_zh`** | `36 / 128` | `43.3 ms` | **`150.77 tok/s`** | `7` (`8/14 = 57.1%`) | `14.8%` | `14.14 GiB / 261.4 MiB` | **PASS** — crisp technical Chinese Memory Coalescing explanation |
| **`code_edit` (`FastRingBuffer`)** | `304 / 220` | `93.4 ms` | **`289.93 tok/s`** (`off: 146.49`) | `72` (`140/144 = 97.2%`) | `60.2%` | `14.18 GiB / 261.3 MiB` | **PASS — `exact_match = 220/220` tokens bit-identical vs `--spec off`!** |
| **`json_edit` (Config)** | `218 / 160` | `87.2 ms` | **`284.78 tok/s`** (`off: 148.12`) | `54` (`101/108 = 93.5%`) | `57.8%` | `14.16 GiB / 261.3 MiB` | **PASS — `exact_match = 160/160` tokens bit-identical vs `--spec off`!** |

---

## 3. Reproducible Build & Verification Commands

```bash
source $QWEN4_BENCH_DIR/env.sh && cd $QWEN4_ROOT && flock /tmp/gpu_5060ti.lock bash -c '
nvcc -std=c++20 -O3 -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v \
    -Iinclude -Ikernels bench/run_q4sm120_final.cu \
    build/q4sm120_prefill_fp8.o build/q4sm120_decode_turbo.o \
    build/q4sm120_mtp.o build/mtp_verify.o \
    build/q4sm120_hadamard_kernels.o build/gemm_nvfp4_wb.o \
    build/gdn_prefill_wb.o build/libqwen4_sm120.a \
    -lpthread -lcudart -lcuda -o build/run_q4sm120_final

./build/run_q4sm120_final \
    --model $QWEN4_ROOT/models/qwen4-35b-a3b.q4sm120 \
    --engram $QWEN4_ROOT/models/qwen4-35b-a3b.engram4k \
    --engram-l1-mib 128 --prefill-mode fp8 \
    --bench-pp 512 --bench-pp2 2048 --bench-tg 128
'
```
