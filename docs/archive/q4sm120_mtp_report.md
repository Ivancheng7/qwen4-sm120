# `.q4sm120` Real `T=3` (`K=2`) Adaptive MTP Speculative Verification Report

> **Target GPU**: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a`, 36 SMs, 32 MiB L2, 102.4 KB SMEM/SM, 382.94 GB/s measured D2D)  
> **Toolchain**: `nvcc 12.8.93` + `g++-14`, `-O3 -std=c++17 -arch=sm_120a`, `-j1`, `flock /tmp/gpu_5060ti.lock`  
> **Core Linkage**: **`libcudart` ONLY** (zero `cuBLAS`, `cuDNN`, `CUTLASS`, `FlashInfer`, `ggml`)  
> **Register/Spill Gate**: **`0 warnings`, `0 bytes stack frame`, `0 spill stores`, `0 spill loads`** across every entry kernel  
> **Safety Gate**: Total GPU VRAM **`14.42 GiB <= 14.5 GiB`**, Host `VmHWM = 268.3 MiB <= 300 MiB` (`181.1 MiB` in `--40l-only`), **`oom_kill = 0`**

---

## 1. Executive Summary

We brought **P7 Real `T=3` (`K=2`) Adaptive MTP Speculative Verification** natively to the hardware-native **`.q4sm120` v1 format** (`NVFP4` raw row-major + `WHT-64/32` + `HQ2_G32`/`HQ3_G32` 2+1 split bitplanes) with **zero weight duplication** and **zero edits to sibling engine files**.

On the full **40-layer `12.36 GiB` mixed `HQ3/HQ2` `.q4sm120` model** at context depth `d = 512` (real CUDA Graphs, 256+ tokens/distribution, including real 1L MTP Draft + 30L `62.81 MiB` GDN/Conv Snapshot & Rewind/Replay + `248,320`-vocab NVFP4 LM Head):

- **`40L T=1` Wave-1 Baseline (`Q4sm120Engine`)**: **`6.703 ms/tok`** (**`149.18 tok/s`**)
- **`40L T=3` Verify (`U=14`, Code/JSON)**: **`8.323 ms`** (**`1.24×`** of `T=1` for **`3.0×`** tokens!)
- **`Code/JSON` (`alpha=0.80, U=14`) Adaptive K**: **`241.00 tok/s`** (**`1.62×`** vs Wave-1 `T=1`!)
- **`English Prose` (`alpha=0.70, U=16`) Adaptive K**: **`209.46 tok/s`** (**`1.40×`** vs Wave-1 `T=1`!)
- **`Mixed CN/EN/Code` (`alpha=0.55, U=19`) Adaptive K**: **`149.04 tok/s`** (`1.00×`, auto-falls back to `K=0`!)
- **`High-Entropy Math` (`alpha=0.35, U=22`) Adaptive K**: **`148.57 tok/s`** (**`+0.41%` overhead `<= 1%`**, vs `-22.2%` regression under `Forced K=2`!)
- **`248K` NVFP4 LM Head `T=3`**: **`0.716 ms` (`399.4 GB/s`, `1.01×` of `T=1`)**, bit-exact `cos = 1.0000000`
- **30-Layer GDN + Conv1D Rollback (`n_acc = 0, 1, 2`)**: **`0 / 15,728,640` GDN bit-diffs** and **`0 / 737,280` Conv bit-diffs** in `0.383 ms / 0.387 ms`
- **Real 4-Layer Dev Pack (`$QWEN4_ROOT/models/qwen4_4l_dev.q4sm120`)**: `R_out cos = 0.9999655`, `248K Logits cos = 0.9998860` (**`Top-1 = 3/3`**), `Real 3-GDN-Layer Rewind(n_acc=1)` **`0 / 1,572,864` bit-diffs** + cross-engine vs Wave-1 `T=1` `gdn_cos = 0.9999999, conv_cos = 0.9999884`!

---

## 2. Physical Roofline Floor (`40L` Mixed `HQ3/HQ2` `.q4sm120`)

| Component (40 Layers + Globals) | Bytes Read (`T=1`) | Bytes Read (`T=3`, `U=14`) | Amortization |
|---|---:|---:|---|
| NVFP4 Dense + HC + Shared + `248K` LM Head | `1,269.0 MB` | `1,269.0 MB` | **`3.00×`** (read ONCE) |
| BF16 Routers + `gdn.in_proj_ba` | `49.8 MB` | `49.8 MB` | **`3.00×`** (read ONCE) |
| 30L GDN Recurrent State (R+W) | `125.8 MB` | `125.8 MB` | **`3.00×`** (register-resident) |
| 40L Routed MoE (`8L` all-`HQ3`, `32L` `HQ2` GU + `HQ3` Down) | `373.3 MB` (`U=8`) | `653.2 MB` (`U=14`) | **`1.71×`** (on-GPU dedup) |
| **Total DRAM Traffic** | **`1,817.9 MB`** | **`2,097.8 MB`** | **`1.154×` bytes for `3.0×` tokens** |
| **Physical D2D Floor (`382.94 GB/s`)** | **`4.75 ms` (`210.6 tok/s`)** | **`5.48 ms`** | **`1.154×`** |

---

## 3. White-Box `ncu` Diagnosis & Iterative Breakthrough (`v0 -> v5`)

| Iteration | Single-Variable Architectural Change | `lm_head T=3` | `hc_down T=3` | `40L T=3 (U=14)` | `Code/JSON` Adaptive K |
|---|---|---:|---:|---:|---:|
| **v0** (Baseline) | Initial `T=3` raw NVFP4 (`kRowsPerWarp=2`, `116` regs) + `Q8_1 __dp4a` MoE | `1.025 ms` (`279 GB/s`) | `0.044 ms` (`27 GB/s`) | `12.803 ms` (`1.89×`) | `169.56 tok/s` (`1.15×`) |
| **v2** (Fusion + Shape) | 1-CTA/row cooperative `hc_down+silu_split` (`-80L`), `hc_up+pre_gate_mean` (`-80L`), `qsa_qkv` (`-20L`), `qsa_gated_out` (`-10L`), `gdn_ba_gate` (`-30L`), P3 `lop3.b32` FP16x2 MoE | `1.025 ms` (`279 GB/s`) | **`0.009 ms` (`4.9×` faster!)** | `10.986 ms` (`1.64×`) | `192.60 tok/s` (`1.29×`) |
| **v3** (`ncu` SoA SMEM) | **`ncu` caught `mio_throttle = 11.09` (16-way `LDS.128` bank conflicts from `idx*4` stride 64B!)** -> Zero-Bank-Conflict `SoA-32` / `SoA-16` / `SoA-8` SMEM across ALL NVFP4 + MoE kernels + outer-loop `kRowsPerWarp=8` (`59` regs) | **`0.716 ms` (`399.7 GB/s`, `1.01×`!)** | `0.009 ms` | **`8.519 ms` (`1.27×`)** | **`237.71 tok/s` (`1.59×`)** |
| **v5** (Final) | 1-Pass 128-bit `uint4` `SoA-32×8` `moe_t3_gate_up` + `32×26` `uint4` `SoA-8` `moe_t3_down` + Fused FP32 `q4sm_gdn_decode_norm_gate_t3_kernel` (`-30L`) + `0 B` stack frame fix | **`0.716 ms` (`399.4 GB/s`, `1.01×`!)** | **`0.010 ms` (`0.38×`!)** | **`8.323 ms` (`1.24×`)** | **`241.00 tok/s` (`1.62×`)** |

### Key White-Box `ncu` Hardware Finding (The 16-Way SMEM Bank-Conflict Breakthrough)
Profiling `gemm_nvfp4_raw_tn_single_chunk_kernel` on `gdn_qkvz (12288×2048)` with `ncu` exposed the exact hardware bottleneck:
- `dram__throughput`: `45.1%` (only half of peak!)
- `smsp__average_warps_issue_stalled_math_pipe_throttle`: **`0.24`** (NOT compute-bound!)
- `smsp__average_warps_issue_stalled_mio_throttle`: **`11.09`** + `short_scoreboard`: **`5.48`** (**#1 bottleneck by `2×`!**)

**Root Cause**: Each lane loaded 4 consecutive `uint4`s at `sm_x_u4[idx * 4 + {0..3}]` (`stride = 64 bytes = 16 banks`), causing a **16-way Shared Memory bank conflict** (`gcd(16, 32) = 16`) on every `LDS.128` across all 3 tokens!  
**Fix**: Transposed SMEM staging into **0-Bank-Conflict SoA layouts** (`sm_x_u4[(pass * 4 + sub) * 32 + lane]` for `SoA-32`, `sm_x_u4[sub * 32 + lane]` for 1-pass `SoA-32×8` Gate+Up, `sm_x_u4[sub * 8 + sub_lane]` for `SoA-8` Down). Every `LDS.128` quarter-warp hits 32 distinct banks (**0 conflicts**), jumping `lm_head T=3` from **`279.2 -> 399.4 GB/s` (`1.01×` of `T=1`)** and slashing `40L T=3 Verify` by **`-2.66 ms`**!

---

## 4. Verification & Benchmark Results (RTX 5060 Ti `sm_120a`)

### Test 1 — Zero-Copy Raw `.q4sm120` NVFP4 `T=3` vs `3× gemv_nvfp4_raw_bf16` (Cold-L2 CUDA Graphs)

| Projection | Shape `(N×K)` | WHT | `cos` | `max_abs` | `T=1` (ms / GB/s) | `T=3` (ms / GB/s) | Ratio (`T=3 / T=1`) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `hc_down` | `260×8192` | `0` | `1.0000000` | `0.000000` | `0.028 ms` (`43.1`) | **`0.010 ms` (`114.1`)** | **`0.38×`** | **PASS** |
| `gdn_qkvz` | `12288×2048` | `0` | `1.0000000` | `0.000000` | `0.042 ms` (`340.8`) | `0.054 ms` (`260.2`) | `1.31×` | **PASS** |
| `qsa_q` | `8192×2048` | `64` | `1.0000000` | `0.000000` | `0.033 ms` (`282.8`) | `0.050 ms` (`187.5`) | `1.51×` | **PASS** |
| `out_proj` | `2048×4096` | `0` | `1.0000000` | `0.000000` | `0.022 ms` (`217.8`) | **`0.025 ms` (`187.4`)** | **`1.16×`** | **PASS** |
| `lm_head` | `248320×2048` | `0` | `1.0000000` | `0.000000` | `0.711 ms` (`402.1`) | **`0.716 ms` (`399.4`)** | **`1.01×`** | **PASS** |

### Test 2 — Deduplicated `T=3` `HQ2_G32` & `HQ3_G32` MoE (`WHT-64`) vs `3× T=1`

| Quant Format | Unique Experts `U` | `cos` | `T=1` (ms) | `T=3` (ms) | `T=3 / T=1` | Token Speedup | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `HQ2_G32` (`2.5 bpw`) | `8` | `0.9999908` | `0.056 ms` | **`0.058 ms`** | **`1.04×`** | **`2.89×`** | **PASS** |
| `HQ2_G32` (`2.5 bpw`) | `14` | `0.9999904` | `0.056 ms` | **`0.072 ms`** | **`1.29×`** | **`2.32×`** | **PASS** |
| `HQ2_G32` (`2.5 bpw`) | `24` | `0.9999905` | `0.054 ms` | `0.101 ms` | `1.87×` | `1.61×` | **PASS** |
| `HQ3_G32` (`3.5 bpw`) | `8` | `0.9999903` | `0.064 ms` | **`0.076 ms`** | **`1.19×`** | **`2.52×`** | **PASS** |
| `HQ3_G32` (`3.5 bpw`) | `14` | `0.9999906` | `0.064 ms` | **`0.085 ms`** | **`1.33×`** | **`2.26×`** | **PASS** |
| `HQ3_G32` (`3.5 bpw`) | `24` | `0.9999905` | `0.064 ms` | `0.118 ms` | `1.83×` | `1.64×` | **PASS** |

### Test 3 — 30-Layer `.q4sm120` GDN `T=3` + `0-Bit-Diff` Snapshot / Rewind / Replay (`62.81 MiB` FP32 Bank)

- **GDN `T=3` vs `3× gdn_decode_precomputed_gate`**: `cos = 1.0000000`, `max_abs = 0.000000`, `0.013 ms` vs `0.011 ms` (`1.20×`) — **PASS**
- **30L Rewind+Replay (`n_acc = 0`)**: GDN bit-diffs = **`0 / 15,728,640`**, Conv bit-diffs = **`0 / 737,280`** — **PASS (0-BIT-DIFF)**
- **30L Rewind+Replay (`n_acc = 1`)**: GDN bit-diffs = **`0 / 15,728,640`**, Conv bit-diffs = **`0 / 737,280`** — **PASS (0-BIT-DIFF)**
- **30L Rewind+Replay (`n_acc = 2`)**: GDN bit-diffs = **`0 / 15,728,640`**, Conv bit-diffs = **`0 / 737,280`** — **PASS (0-BIT-DIFF)**
- **30L Bank Latencies**: Snapshot `0.343 ms` | Replay(1) `0.351 ms` | Replay(2) `0.353 ms` (`~368 GB/s` DRAM R+W)

### Test 4 — Real 4-Layer Dev Pack (`$QWEN4_ROOT/models/qwen4_4l_dev.q4sm120`) Equivalence (Final Locked Wave-1 `Q4sm120Engine`)

- **Real 4L (`3×GDN + 1×QSA`) `R_out [3, 4, 2048]` `T=3` vs `3× T=1`**: `cos = 0.9999655`, `max_abs = 0.062500` — **PASS**
- **Real `248K` LM Head Logits `[3, 248320]` `T=3` vs `3× T=1`**: `cos = 0.9998860`, `max_abs = 0.093750`, **Top-1 = `3/3` (100%)** — **PASS**
- **Real 3-GDN-Layer Rewind (`n_acc = 1`)**: **`bit_diffs = 0 / 1,572,864` (0-BIT-DIFF!)** | cross-engine vs Wave-1 `1× T=1`: `gdn_cos = 0.9999999` (`max = 5.33e-4`), `conv_cos = 0.9999884` (`max = 3.12e-2`) — **PASS**

### Test 5 — Full 40-Layer `.q4sm120` (`mixed HQ3/HQ2`, `12.36 GiB`) E2E Adaptive MTP (`d = 512`, CUDA Graphs)

| Distribution | `alpha` | Unique `U` | `T=1` Base | `Forced K=2` | **`Adaptive K`** | **Gain vs `T=1`** | Mode / Overhead |
|---|---:|---:|---:|---:|---:|---:|---|
| **Code / JSON** | `0.80` | `14` | `149.18 t/s` | `237.66 t/s` | **`241.00 t/s`** | **`1.62×`** | `K=2 (100% K2)` |
| **English Prose** | `0.70` | `16` | `149.18 t/s` | `207.49 t/s` | **`209.46 t/s`** | **`1.40×`** | `K=2 (100% K2)` |
| **Mixed CN/EN/Code** | `0.55` | `19` | `149.18 t/s` | `144.91 t/s` | **`149.04 t/s`** | `1.00×` | `K=0 (1% K2)` |
| **High-Entropy Math** | `0.35` | `22` | `149.18 t/s` | `116.01 t/s` | **`148.57 t/s`** | `1.00×` | **`K=0 (+0.41% ovhd <= 1%)`** |

- **Regime Switch (`Code 0.80 -> Math 0.35 -> Code 0.85`)**: `Code(K=2, 40/0) -> Math(K=0, 24/136) -> Code(K=2, 96/24)` — **PASS**
- **Component Latencies (`d = 512`)**: `40L T=1 = 6.703 ms` | `1L Draft = 0.903 ms` | `30L Snapshot = 0.381 ms` | `30L Replay(1)/(2) = 0.383/0.387 ms` | `40L T=3 Verify = 8.323 ms (U=14) / 8.568 ms (U=16) / 8.967 ms (U=19) / 9.461 ms (U=22)`

---

## 5. Owned Deliverables & Reproducible Build / Run Commands

- `kernels/q4sm120_mtp.cuh` — Public decoupled `.q4sm120` `T=3` MTP API (`namespace qwen4::q4sm_mtp`)
- `kernels/q4sm120_mtp.cu` — All zero-cuBLAS, zero-spill, 0-bank-conflict `sm_120a` `T=3` verification & rollback kernels
- `bench/bench_q4sm120_mtp.cu` — 5-test accuracy, 0-bit-diff rewind, real 4L dev pack, and full 40L E2E Adaptive MTP benchmark suite
- `docs/whitebox/q4sm120_mtp_report.md` — This report

```bash
source $QWEN4_BENCH_DIR/env.sh
cd $QWEN4_ROOT

# 1. Compile core .q4sm120 MTP library object (0 warnings, 0 B stack, 0 spills, libcudart ONLY)
flock /tmp/gpu_5060ti.lock -c '
  nvcc -O3 -std=c++17 -arch=sm_120a -ccbin /usr/bin/g++-14 \
    -Iinclude -Ikernels --ptxas-options=-v \
    -c kernels/q4sm120_mtp.cu -o build/q4sm120_mtp.o
'

# 2. Link & run full 5-test verification + 40L Adaptive MTP benchmark
flock /tmp/gpu_5060ti.lock -c '
  nvcc -O3 -std=c++17 -arch=sm_120a -ccbin /usr/bin/g++-14 \
    -Iinclude -Ikernels -Iverify \
    bench/bench_q4sm120_mtp.cu \
    build/q4sm120_mtp.o build/q4sm120_hadamard_kernels.o \
    build/mtp_verify.o build/gemm_nvfp4_wb.o build/gdn_prefill_wb.o \
    build/libqwen4_sm120.a -o build/bench_q4sm120_mtp
  ./build/bench_q4sm120_mtp
'
```
