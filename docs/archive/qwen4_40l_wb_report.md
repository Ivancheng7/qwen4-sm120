# Track 1A Report: Upgraded 40-Layer Qwen4-35B-A3B White-Box Breakthrough Engine (`sm_120a`)

> **Target Hardware**: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a`, 36 SMs, 32 MiB L2, 15.93 GiB VRAM, WSL2 Ubuntu 26.04, 15 GiB Host RAM)  
> **Model Geometry**: Full 40-layer `Qwen4-35B-A3B` (`30× GDN [Hk=16, Hv=32, D=128, conv=4]` + `10× QSA [Hq=16, Hkv=2, D=256, RoPE=0.25]` + `40× MoE [256 UNIQUE Q2_G32 routed experts, top-8 + 1 NVFP4 shared, I=512, H=2048]` + `4-stream HC` + `248,320 LM Head` + real `9.835 GiB O_DIRECT` SSD Engram)  
> **Core Engineering Invariants**: **Zero 3rd-party GPU operator libs (`libcudart` only)**, **`0 B stack frame / 0 spills`** across every kernel, **`oom_kill = 0`**, existing Stage 5 (`5.5`) baseline untouched.

---

## 1. What Was Integrated

Both white-box SASS+NCU breakthrough kernels are wired into a clean, header-only 40-layer engine glue (`kernels/qwen4_40l_wb.cuh`) that supports both GPU-direct synthetic benchmarking (`bench/bench_qwen4_40l_wb.cu`) and external real-weight execution (`Qwen4Engine40LWbView`, optional QSA prefill KV cache writeback for `@real-weights`):

1. **`qwen4::seq::gdn_prefill_wb_ex`** (`kernels/gdn_prefill_wb.{cuh,cu}`, `0.82 ms` @ 8K, **0 B workspace**):
   - Replaces `3.3 gdn_prefill_chunkwise` across all **30 GDN layers**.
   - Eliminates `32.25 MiB` (`T=2048`) / `129.00 MiB` (`T=8192`) of prefill workspace VRAM, cleanly unlocking `T_chunk = 2048` full-width prefill inside the 16 GB VRAM budget.
2. **`gemm_nvfp4_wb`** (`kernels/gemm_nvfp4_wb.{cuh,cu}`, `332.3 TF` TMA+OMMA):
   - Replaces `gemm_nvfp4_v7_mxf4` across **all 210 dense NVFP4 projections per 40-layer prefill pass**:
     - `30× GDN`: `QKV [T, 8192, 2048]`, `Z [T, 4096, 2048]`, `O [T, 2048, 4096]` (`90` GEMMs)
     - `10× QSA`: `Q [T, 4096, 2048]`, `K [T, 512, 2048]`, `V [T, 512, 2048]`, `O [T, 2048, 4096]` (`40` GEMMs)
     - `40× MoE Shared Expert`: `Gate+Up [T, 1024, 2048]`, `Down [T, 2048, 512]` (`80` GEMMs)

---

## 2. Hard Invariants & Consistency Verification

### Compilation (`ptxas -v`) & Linkage Audit
- **Linkage (`ldd` + `nm -u`)**: Zero `cuBLAS` / `cuDNN` / `CUTLASS` / `FlashInfer` symbols or shared libraries (`libcudart` + standard C/C++/pthread only).
- **`ptxas -v` Resource Summary** (all compiled `-arch=sm_120a -ccbin /usr/bin/g++-14 -O3`):
  - `gdn_prefill_wb_fused_kernel` (`E0/E1/E2`): `168 regs`, `2 barriers`, **`0 B stack, 0 spill stores, 0 spill loads`**
  - `gemm_nvfp4_wb_tma_kernel` (`SF=16/32`) & `fallback`: `168/168/166 regs`, **`0 B stack, 0 spill stores, 0 spill loads`**
  - All 5 glue kernels in `qwen4_40l_wb.cuh` (`wb_broadcast_hc_params`, `wb_compute_gdn_gates`, `wb_split_qkv`, `wb_bf16_to_f32`, `wb_qsa_kv_copy`): `10–40 regs`, **`0 B stack, 0 spill stores, 0 spill loads`**
- **WSL2 Health**: `/sys/fs/cgroup/init.scope/memory.events` -> `oom 0`, `oom_kill 0`.

### Numerical Consistency vs Existing Stage 5.5 Baseline (`qwen4_layer_prefill_step`)

| Test Case (Identical Weights & Initial State) | `R_out` Cosine | `R_out` Max Abs Err | `GDN_S` Cosine | `GDN_S` Max Abs Err | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Layer 3 QSA Only (`T = 512`, `WB` vs `5.5`)** | **`1.0000000`** | **`0.00000`** (bit-exact!) | `1.0000000` | `0.00000` | **PASS** |
| **4L Super-Block (`3×GDN + 1×QSA`, `T = 300` tail)** | **`1.0000000`** | `0.00781` | **`0.9999998`** | `0.00008` | **PASS** |
| **4L Super-Block (`3×GDN + 1×QSA`, `T = 512` full)** | **`1.0000000`** | `0.01562` | **`0.9999998`** | `0.00007` | **PASS** |

---

## 3. End-to-End 40-Layer Benchmark Results (RTX 5060 Ti 16 GB)

### Memory & Mount Footprint (`40` Unique Layers = `10,240` Unique Routed Experts)
- **GPU-Direct Init Time**: `0.22 s` (`0 MiB` host staging for weights)
- **VRAM**: StaticArena peak `10.71 GiB` | Engine VRAM delta `11.99 GiB` | Total GPU used **`13.12 / 15.93 GiB`** (`2.81 GiB` headroom under WDDM)
- **Prefill Scratch (`T_chunk = 2048`)**: **`324.3 MiB`** (`0 B` GDN workspace) vs `356.5 MiB` baseline (`-32.2 MiB` saved)
- **Host RAM (WSL2)**: `VmRSS = 173.5 MiB` | **`Peak VmHWM = 173.5 MiB`** (**`8.3×` lower** than `llama.cpp dio`'s `1,438 MiB`!)

### Prefill Scoreboard (`PP512`, `PP2048`, `PP8192` + Single-Variable Ablation)

| Workload | Engine Variant | Chunking | Median Time (ms) | Min Time (ms) | Throughput (tok/s) | Speedup vs `5.5` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`PP512`** | Stage 5.5 Baseline | `1 × 512` | `93.80 ms` | `93.61 ms` | `5,458.6 tok/s` | `1.00×` |
| **`PP512`** | **WB Engine (`GDN+NVFP4`)** | `1 × 512` | **`85.93 ms`** | `85.40 ms` | **`5,958.1 tok/s`** | **`1.09×`** |
| **`PP2048`** | Stage 5.5 Baseline (orig `5.5` chunk) | `4 × 512` | `375.28 ms` | `374.55 ms` | `5,457.3 tok/s` | `1.00×` |
| **`PP2048`** | **WB Engine (`GDN+NVFP4`)** | `4 × 512` | **`341.27 ms`** | `341.20 ms` | **`6,001.0 tok/s`** | **`1.10×`** |
| **`PP2048`** | Stage 5.5 Baseline (`T=2048`) | `1 × 2048` | `200.77 ms` | `200.58 ms` | `10,200.9 tok/s` | `1.00×` |
| **`PP2048`** | Ablation: `+WB-GDN only` | `1 × 2048` | `179.75 ms` | `179.41 ms` | `11,393.9 tok/s` | `1.12×` (`-21.02 ms`) |
| **`PP2048`** | Ablation: `+WB-NVFP4 only` | `1 × 2048` | `189.90 ms` | `189.26 ms` | `10,784.8 tok/s` | `1.06×` (`-10.87 ms`) |
| **`PP2048`** | **WB Engine (`+BOTH WB`)** | **`1 × 2048`** | **`168.52 ms`** | **`168.40 ms`** | **`12,153.1 tok/s`** | **`1.19×`** (`2.23×` vs `4×512`) |
| **`PP8192`** | Stage 5.5 Baseline | `4 × 2048` | `803.54 ms` | `803.41 ms` | `10,194.9 tok/s` | `1.00×` |
| **`PP8192`** | **WB Engine (`+BOTH WB`)** | **`4 × 2048`** | **`673.61 ms`** | **`673.28 ms`** | **`12,161.4 tok/s`** | **`1.19×`** (`-129.9 ms`!) |

> Note the **100% clean additivity** in the `PP2048` single-variable ablation: `-21.02 ms` (`gdn_prefill_wb`) + `-10.87 ms` (`gemm_nvfp4_wb`) = `-31.89 ms` predicted vs `-32.25 ms` measured!

### Decode `TG128` Scoreboard (4× CUDA Graphs & Real `9.835 GiB O_DIRECT` SSD Engram)

| Mode | Context Depth | Latency (ms/tok) | Throughput (tok/s) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`TG128` (40L + 248k LM Head)** | `d = 0` | `5.26 ms/tok` | **`190.02 tok/s`** | 4× CUDA Graph replay, 0 regression |
| **`TG128` (40L + 248k LM Head)** | `d = 512` | `5.33 ms/tok` | **`187.46 tok/s`** | 4× CUDA Graph replay |
| **`TG128` (40L + 248k LM Head)** | `d = 2048` | `5.53 ms/tok` | **`180.67 tok/s`** | Full QSA top-512 sparse budget |
| **`TG128 + REAL O_DIRECT Engram`** | `d = 512` | `9.45 ms/tok` | **`105.86 tok/s`** | Per-tok sync, 2-Graph split, real `9.835 GiB` NVMe `O_DIRECT` (`8.01 MiB` read, `1.2%` cold L1, `3.99 ms/tok` host wait) |

---

## 4. Where Time Now Goes — 40-Layer Prefill Breakdown (`T = 2048`) & Next Amdahl Targets

Measured across all 40 layers with per-component CUDA event timers (`Qwen4WbBreakdown`):

| 40-Layer Component | Baseline `5.5` (ms / %) | **WB Engine (ms / %)** | Speedup / Delta |
| :--- | :---: | :---: | :---: |
| **`30× GDN Core` (`gdn_prefill_wb`)** | `28.00 ms` (`13.8%`) | **`6.79 ms` (`3.9%`)** | **`4.12×` (`-21.21 ms`!)** |
| `30× GDN Proj + Gates` (`QKV/Z/a/b`) | `20.32 ms` (`10.0%`) | **`14.11 ms` (`8.1%`)** | **`1.44×` (`-6.21 ms`)** |
| `30× GDN Conv1D + Split` | `10.64 ms` (`5.2%`) | `10.86 ms` (`6.2%`) | `0.98×` (BW-bound `369 GB/s`) |
| `30× GDN Gate + O-Proj` | `8.23 ms` (`4.0%`) | **`6.49 ms` (`3.7%`)** | **`1.27×` (`-1.74 ms`)** |
| **Subtotal: `30× GDN`** | **`67.19 ms` (`33.0%`)** | **`38.25 ms` (`21.9%`)** | **`1.76×` (`-28.94 ms`)** |
| `10× QSA FlashAttention Prefill` | `9.03 ms` (`4.4%`) | `9.09 ms` (`5.2%`) | `0.99×` |
| `10× QSA QKV+RoPE` + `O-Proj` | `5.46 ms` (`2.7%`) | **`3.88 ms` (`2.2%`)** | **`1.41×` (`-1.58 ms`)** |
| **Subtotal: `10× QSA`** | **`14.48 ms` (`7.1%`)** | **`12.96 ms` (`7.4%`)** | **`1.12×` (`-1.52 ms`)** |
| `40× MoE Routed Q2_G32` (Perm+GGEMM+Unp) | `82.46 ms` (`40.6%`) | `83.65 ms` (`47.9%`) | **NEW #1 BOTTLENECK (`47.9%`!)** |
| `40× MoE Shared NVFP4` (`GateUp+Down`) | `5.10 ms` (`2.5%`) | **`4.37 ms` (`2.5%`)** | **`1.17×` (`-0.73 ms`)** |
| `40× MoE Router + Top-8` | `3.25 ms` (`1.6%`) | `3.36 ms` (`1.9%`) | `0.97×` |
| **Subtotal: `40× MoE`** | **`90.81 ms` (`44.7%`)** | **`91.38 ms` (`52.4%`)** | `0.99×` |
| **`40× HC + RMSNorm` (`80` calls)** | `30.86 ms` (`15.2%`) | `31.85 ms` (`18.3%`) | **NEW #2 BOTTLENECK (`18.3%`!)** |
| **Total Summed (`40L`, `T = 2048`)** | **`203.35 ms`** | **`174.45 ms`** | **`1.17×` (un-instrumented: `168.52 ms`, `1.19×`)** |

### Clear Next Amdahl Priorities (For Future White-Box Rounds)
Now that **30× GDN Core has been crushed from `28.00 ms` (`13.8%`) down to `6.79 ms` (`3.9%`)** and all **210 dense NVFP4 GEMMs run at up to `332 TF`**, **66.2% of the entire 40-layer prefill time** now sits in just two remaining targets:
1. **`40× MoE Routed Q2_G32` (`83.65 ms`, `47.9%`)**: Upgrading `moe_grouped_gemm_q2g32_w4a4` with TMA + warp-specialized `BK=256` (mirroring `gemm_nvfp4_wb`) and fusing `Permute+Quant` / `Unpermute+HC` is the single largest lever to push 40L prefill past **`16,000+ tok/s`**.
2. **`40× HC + RMSNorm` (`31.85 ms`, `18.3%`)**: Fusing `broadcast_hc_params` (avoiding `[T, 16]` DRAM materialization) directly into `hc_rmsnorm_mix_fused` + online NVFP4 quantization eliminates redundant `32 MiB × 80` `[T, 4, 2048]` DRAM passes.

---

## 5. Reproducible Build & Run Command

```bash
source $QWEN4_BENCH_DIR/env.sh && cd $QWEN4_ROOT
nvcc -std=c++17 -O3 -lineinfo -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v -Iinclude -Ikernels -c kernels/gdn_prefill_wb.cu -o build/gdn_prefill_wb.o
nvcc -std=c++17 -O3 -lineinfo -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v -Iinclude -Ikernels -c kernels/gemm_nvfp4_wb.cu -o build/gemm_nvfp4_wb.o
nvcc -std=c++17 -O3 -lineinfo -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v -Iinclude -Ibench -Ikernels bench/bench_qwen4_40l_wb.cu build/gdn_prefill_wb.o build/gemm_nvfp4_wb.o build/libqwen4_sm120.a -lpthread -o build/bench_qwen4_40l_wb
./build/bench_qwen4_40l_wb
```
