# 40-Layer System Timeline (`nsys`) & Whitebox Kernel (`ncu`) Profile Report

Date: 2026-12-20  
Auditor: Independent Verification Referee (`@verifier`)  
GPU: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a`, 36 SMs, 32 MiB L2, 448 GB/s GDDR7, Driver `610.88`)  
Tools: Nsight Systems `2025.5.2` (CUDA 13.1), Nsight Compute `2025.4.1` (CUDA 12.8/13.1), `g++-14` ASan/UBSan/TSan

---

## 1. 40-Layer End-to-End System Timeline (`nsys`, `v2.3` + `engram4k` + `mtp40`, `hybrid`)

Captured with `nsys profile --trace=cuda,osrt --cuda-graph-trace=node` on `qwen4-35b-a3b.v2.3.q4sm120` + `engram4k` + `mtp40` (`prompt=32`, `gen=32`, `prefill=fp8_w4a16`, `spec=hybrid`, `TTFT=112.89 ms`, `Decode=148.32 tok/s`, `VRAM=14.16 GiB`, `VmHWM=859 MiB`):

| Timeline Metric | Measured Value | Diagnostic Insight |
|---|---:|---|
| First-to-last kernel wall span | `311.83 ms` | Excludes initial `13.29 GB` model H2D weight load |
| GPU kernel active time | `210.72 ms` (**67.6%**) | 13,368 kernel launches (`12,195` CUDA Graph nodes, `1,173` direct) |
| GPU idle / host gap time | `101.11 ms` (**32.4%**) | `103` gaps > 50 us (`94.33 ms` sum); `167` gaps 5–50 us (`0.97 ms`) |
| Largest initial gaps (Graph capture + instantiate) | `26.32 ms`, `19.21 ms` | `cudaGraphInstantiate` took `18.54 ms` across 6 graphs (one-time startup) |
| Steady-state per-step host gaps | `1.30 – 1.61 ms` / step | Driven by implicit host sync inside `cudaMemcpyAsync` (`190.46 ms` total, `n=283`, avg `673 us`) waiting on prior graph completion & Engram prefetch |
| `MEMCPY` during inference span | H2D `1.20 MB` (`0.22 ms`), D2H `0.00 MB` (`0.03 ms`), **D2D `927.20 MB` (`5.87 ms`)** | D2D dominated by `62.9 MiB` 30L FP32 GDN state snapshots for speculative rollback (`102` copies) |
| Speculative GDN replay kernel | `3.02 ms` (`377.6 us` x 8) | `q4sm_gdn_bank30_replay_state_kernel` on rejected draft tokens |
| Single-token argmax kernel | `3.89 ms` (**`129.8 us`** x 30) | `argmax_bf16_t1_kernel` reads 0.49 MB at ~3.8 GB/s; multi-CTA 2-stage argmax can cut ~10x |

### Top GPU Kernels in 40-Layer Hybrid Run
| Kernel | Total GPU Time | Share | Launches | Avg Latency |
|---|---:|---:|---:|---:|
| `gemm_nvfp4_raw_tn_single_chunk_kernel` (T=3 dense NVFP4) | `48.83 ms` | 23.2% | 1,442 | `33.86 us` |
| `gemv_nvfp4_turbo_raw_kernel` (T=1 dense NVFP4) | `27.07 ms` | 12.8% | 194 | `139.52 us` |
| `gemm_nvfp4_w4a16_mma_bf16_kernel` (Prefill W4A16) | `20.30 ms` | 9.6% | 307 | `66.11 us` |
| `q4sm_moe_t3_e8p_gate_up_kernel` (T=3 E8P MoE) | `14.46 ms` | 6.9% | 364 | `39.71 us` |
| `q4sm_moe_t3_down_kernel` (T=3 MoE Down) | `14.21 ms` | 6.7% | 560 | `25.38 us` |
| `moe_prefill_fp8_gate_up_silu_kernel` (Prefill MoE) | `11.89 ms` | 5.6% | 40 | `297.19 us` |
| `q4sm_moe_t3_gate_up_kernel` (T=3 HQ3 MoE) | `10.37 ms` | 4.9% | 196 | `52.91 us` |
| `moe_prefill_fp8_down_strip_kernel` (Prefill MoE Down) | `7.98 ms` | 3.8% | 40 | `199.57 us` |

---

## 2. Whitebox Kernel Microarchitecture Audit (`ncu` on RTX 5060 Ti `sm_120a`)

Nsight Compute (`ncu 2025.4.1`) operates natively on WDDM for kernel-level profiling (unlike `compute-sanitizer`, which requires the Windows Admin WDDM debugger interface). Representative cold-L2 launches across core kernel families:

| Kernel Family & Name | Time | DRAM % Peak | DRAM Bytes | L2 Hit | SM % Peak | Occ % | SMEM Bank Conf (LD / ST) | Top Warp Stalls (cycles/issue) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Decode Turbo NVFP4** `gemv_nvfp4_turbo_raw_kernel<8,4>` | `36.5 us` | **88.1%** | `14.17 MB` | `6.7%` | `16.6%` | `57.3%` | `295,661` / `0` | `long_sb=31.7`, `wait=1.84`, `short_sb=1.66` |
| **Decode Turbo MoE GU** `moe_decode_hq_gate_up_silu<0,0,8>` | `22.5 us` | `53.2%` | `5.27 MB` | `4.8%` | `32.4%` | `45.0%` | **`459,876`** / `0` | `long_sb=8.22`, `short_sb=1.96`, `wait=1.21` |
| **Decode Turbo MoE Down** `moe_decode_hq_down_reduce_i512<0,8>` | `22.0 us` | **27.6%** | `2.67 MB` | `11.7%` | `16.6%` | `30.5%` | **`917,925`** / `0` | `long_sb=9.87`, **`short_sb=7.02`**, `wait=1.19` |
| **Prefill FP8 MoE GU** `moe_prefill_fp8_gate_up_silu<0,0,16>` | `215.5 us` | `75.1%` | `71.36 MB` | `15.8%` | `27.9%` | **16.3%** | **`1,204,672`** / `171,218` | `wait=1.91`, `bar=1.55`, `short_sb=0.76` |
| **Prefill FP8 MoE Down** `moe_prefill_fp8_down_strip<0,16>` | `20.8 us` | `45.0%` | `4.11 MB` | `5.9%` | `20.9%` | **15.7%** | `75,296` / `4,537` | `long_sb=2.89`, `wait=1.77`, `bar=1.69` |
| **MTP T=3 NVFP4** `gemm_nvfp4_raw_tn_single_chunk<3,4,8,8>` | `48.0 us` | `67.2%` | `14.20 MB` | `16.6%` | `33.2%` | `48.9%` | `4,790` / **`111,001`** | `long_sb=13.38`, `wait=1.22`, `short_sb=0.70` |
| **MTP T=3 MoE GU** `q4sm_moe_t3_gate_up<0,0>` | `33.3 us` | `44.3%` | `6.50 MB` | `14.0%` | `40.1%` | `33.7%` | `84` / **`115,712`** | `long_sb=3.32`, `short_sb=2.40`, `wait=1.81` |
| **MTP T=3 MoE Down** `q4sm_moe_t3_down<0>` | `19.9 us` | `37.5%` | `3.28 MB` | `28.2%` | `33.6%` | `38.8%` | `269` / **`57,856`** | `long_sb=5.15`, `short_sb=2.40`, `wait=1.80` |
| **MTP T=3 HC Reduce** `q4sm_moe_t3_reduce_hc` | `4.0 us` | `13.4%` | `0.23 MB` | `16.2%` | `2.3%` | `16.4%` | `0` / `0` | **`bar=17.61`**, `long_sb=14.62` |

### Actionable Whitebox Optimization Takeaways
1. **Shared-Memory Bank Conflicts Are the #1 Hidden Bottleneck in MoE Decode & T=3 MTP**:
   - `moe_decode_hq_down_reduce_i512` incurs **917,925 SMEM load bank conflicts**, pushing `short_scoreboard` to `7.02` and pinning DRAM bandwidth to `27.6%` (`121 GB/s`). Padding or XOR-swizzling the shared activation/reduction tile removes the `short_scoreboard` wall directly.
   - All three T=3 MTP kernels (`gemm_nvfp4_raw_tn_single_chunk`, `q4sm_moe_t3_gate_up`, `q4sm_moe_t3_down`) show **58K–116K SMEM store bank conflicts** from strided T=3 staging writes.
2. **FP8 MoE Prefill Occupancy Floor (16%)**:
   - Both `moe_prefill_fp8_gate_up_silu` and `moe_prefill_fp8_down_strip` run at **~16% achieved occupancy** (1 CTA/SM due to shared-memory + register footprint) with >1.2M SMEM load bank conflicts and `barrier=1.55–1.72`. Swizzling SMEM tiles and shrinking per-CTA SMEM below 48 KiB unlocks 2 CTAs/SM.
3. **Host Sync & Argmax Overhead**:
   - Ensuring all per-step D2H/H2D scalar transfers use pinned host buffers and replacing single-CTA `argmax_bf16_t1_kernel` (`129.8 us`) with a 2-stage multi-CTA argmax (matching `sampler_argmax_bf16_kernel`) reduces per-token overhead by ~0.12 ms/tok.

---

## 3. Host Sanitizer Audit & OSS Benchmark Baseline Provenance

### Host ASan / UBSan / TSan Verification
Compiled `include/qwen4_sm120/cpu_suffix_drafter.hpp` standalone with `g++-14 -std=c++20 -O2 -g` under both `-fsanitize=address,undefined` and `-fsanitize=thread`:
- Tested capacity overflow (`1500` tokens into `1024`-token SAM), `reset()`, 131,072-token (128K) arena allocation, and 4-thread concurrent execution: **0 ASan errors, 0 UBSan errors, 0 TSan data races**.

### Read-Only OSS Baselines Verified in `$QWEN4_BENCH_DIR`
| Engine | Git Commit | Date | Optimal Full-Speed Flags for 6-Dimension Comparison |
|---|---|---|---|
| `ik_llama.cpp` | `03a2ac05f5547401749bb2989a2feec9455bdf1c` | 2026-12-14 | `-ngl 999 -fa 1 -fmoe 1 -dple -b 2048 -ub 512` (CUDA graphs enabled by default) |
| `llama.cpp` | `221f47fe6e5871505825470cbd5ed77cf2100f75` | 2026-12-14 | `-ngl 99 -fa on -b 2048 -ub 512` (`-lm dio -lzm on` for PLE/mmap) |
| `exllamav3` | `813d9d3f13379770e260b9178a465fcb75ddf6fc` | 2026-12-13 | `v1.7.4`, `EXL3-v2-16GB`, `ngram_stream_from_disk=True`, `GreedySampler` |
