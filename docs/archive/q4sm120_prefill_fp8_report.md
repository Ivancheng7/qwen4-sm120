# Opt-1 White-Box Report: `.q4sm120` 2× FP8 `QMMA.SF` Grouped 256-Expert MoE Prefill (`sm_120a`)

**Target GPU**: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a`, 36 SMs, 32.0 MiB L2, 102.4 KB SMEM/SM, `382.94 GB/s` D2D ceiling, `48.97 TF` BF16/FP16 `HMMA`, `168.84 TF` 2× FP8 `QMMA.SF`, `332.3 TF` NVFP4 `OMMA`)
**Toolchain**: `nvcc 12.8.93` + `g++-14` + `-arch=sm_120a` | **Linkage**: **`libcudart` ONLY** (zero `cuBLAS` / `cuDNN` / `CUTLASS` / `FlashInfer`)
**Status**: **ALL 5 TESTS & HARD INVARIANT GATES PASSED** (`27/27` kernels `0 B stack / 0 spill`, `oom_kill = 0`, `20.52 MiB <= 32 MiB` scratch @ `T=2048`)

---

## 1. Executive Summary

Upgrading `.q4sm120` 256-Expert `HQ2_G32`/`HQ3_G32` MoE Prefill from the Wave-1 BF16/FP16 `HMMA.16816.F32` baseline (`48.97 TF` ceiling) to Blackwell `sm_120a` hardware block-scaled 2× FP8 **`QMMA.SF.16832.F32.E4M3.E4M3.E8`** (`168.84 TF` ceiling) with on-the-fly `PRMT.B32` register-LUT weight decoding, coalesced `BK_OUTER=256` `cp.async.cg.16`, 8-warp (256-thread) occupancy, and L2-resident `8 MiB` N-stripped Down projections delivers:

| Workload (RTX 5060 Ti, Cold-L2 `96 MiB` CUDA Graphs) | Baseline (BF16 `HMMA`) | Opt-1 v3 (2× FP8 `QMMA.SF`) | Speedup |
|---|---:|---:|---:|
| **1L Routed MoE `HQ2_G32` (`T=512` / `T=2048`)** | `3,502.2 us` / `9,054.7 us` (`11.38 TF`) | **`934.4 us` (`27.58 TF`) / `1,530.5 us` (`67.35 TF`)** | **`3.75×` / `5.92×`** |
| **1L Routed MoE `HQ3_G32` (`T=512` / `T=2048`)** | `7,156.6 us` / `11,465.0 us` (`8.99 TF`) | **`1,154.2 us` (`22.33 TF`) / `1,760.0 us` (`58.57 TF`)** | **`6.20×` / `6.51×`** |
| **1L Routed MoE `Mixed` (`HQ2` GU / `HQ3` Down, `T=512` / `T=2048`)** | `3,600.2 us` / `10,066.4 us` (`10.24 TF`) | **`984.8 us` (`26.17 TF`) / `1,614.9 us` (`63.83 TF`)** | **`3.66×` / `6.23×`** |
| **Real Qwen4 `.q4sm120` Layer-0 `HQ3_G32` (`T=512`, `0` shared)** | `5,442.7 us` | **`1,207.6 us`** (`cos_fp64 = 0.998474`) | **`4.51×`** |
| **40L Official Mixed `PP512` (Paired w/ `332.3 TF` `gemm_nvfp4_wb`)** | `185.21 ms` (**`2,764.5 tok/s`**) | **`59.91 ms` (`8,546.6 tok/s`)** | **`3.09×` E2E (`4.08×` MoE)** |
| **40L Official Mixed `PP2048` (Paired w/ `332.3 TF` `gemm_nvfp4_wb`)** | `465.31 ms` (**`4,401.4 tok/s`**) | **`136.56 ms` (`14,997.2 tok/s`)** | **`3.41×` E2E (`6.05×` MoE)** |
| **Temporary MoE Scratch @ `T=2048` (`E=256, top_k=8`)** | `208.14 MiB` | **`20.52 MiB`** (`<= 32 MiB` gate!) | **`10.1×` smaller** |

---

## 2. Beat 1 — Physical Speed-of-Light Roofline & Baseline White-Box Diagnosis

### 2.1 Hardware Floor (`Qwen4-35B-A3B` 1-Layer Routed MoE: `E=256, top_k=8, H=2048, I=512`)
- **Algorithmic FLOPs per layer**: `6 * T * 8 * 2048 * 512 = 50.33 MFLOPs/tok` -> `25.77 GFLOPs` (`T=512`), `103.08 GFLOPs` (`T=2048`).
- **Logical Weight Bytes (256 experts touched)**:
  - `HQ2_G32` (`2.50 bpw`): `251.66 MB` -> DRAM floor @ `382.94 GB/s` = **`657.2 us`**.
  - `HQ3_G32` (`3.50 bpw`): `352.32 MB` -> DRAM floor @ `382.94 GB/s` = **`920.0 us`**.
  - `Mixed` (`HQ2` Gate/Up + `HQ3` Down): `285.21 MB` -> DRAM floor = **`744.8 us`**.
- **Compute Roofline (`T=2048`, `103.08 GFLOPs`)**:
  - BF16/FP16 `HMMA` (`48.97 TF`): `2,105.0 us` (**compute-bound wall**).
  - 2× FP8 `QMMA.SF` (`168.84 TF`): `610.5 us` (falls BELOW the `657–920 us` DRAM floor!).

### 2.2 White-Box SASS+NCU Diagnosis of Wave-1 BF16 `HMMA` Baseline (`q4sm120_hadamard_kernels.cu`)
Profiling `moe_prefill_hq_gate_up_silu_mma_kernel` & `moe_prefill_hq_down_mma_kernel` (`T=2048`, Mixed) exposed 4 structural bottlenecks:
1. **Low-Throughput Pipe & Tiny MMA Density**: Only `0.89%` (`16 / 1808`) `HMMA.16816.F32` in Gate+Up and `0.55%` (`8 / 1464`) in Down; `0` `LDSM`, `0` `LDGSTS`, `0` `LDG.128`.
2. **`8×–32×` Redundant Inline WHT-64**: `SHFL.BFLY = 144`, `FADD = 152`, `FSEL = 128` inside every K-tile of every N-block (>55% of all instructions wasted re-rotating `X_perm` and `inter_perm`!).
3. **`4×` Weight Reloads & `1.64 GB` Total DRAM Traffic**: Fixed `BM = 16` reloaded every expert's weights `4×` at `T=2048` (`Gate+Up` read `1,095.8 MB` vs `167.8 MB` logical = **`6.53×` amplification**; `Down` read `398.6 MB` vs `117.4 MB` = **`3.39×`**!).
4. **`208.14 MiB` Workspace Thrashing L2**: Materializing `x_perm` (`64 MiB` BF16) + `down_perm` (`128 MiB` FP32) caused `198 MB` of extra DRAM round-trips (`gather = 148.6 us`, `unpermute = 340.1 us`).

---

## 3. Core Algorithmic & Microarchitectural Innovations

### 3.1 Exact Scale Split & `PRMT.B32` Register-LUT Weight Decompression (`HQ2_G32`/`HQ3_G32` -> `FP8 E4M3 + UE8M0`)
Every per-32 FP16 weight scale $s_w = 2^e \cdot m$ ($m \in [1, 2)$) decomposes cleanly because IEEE-754 FP32 exponent bias (`127`) equals Blackwell `UE8M0` bias (`127`) for every non-zero FP16 (even FP16 subnormals have $e_{\text{f32}} \in [103, 142]$):
- Exact power-of-two factor $2^e$ goes directly into hardware **`UE8M0`** (`sfb`) with **0 rounding error**.
- Mantissa $m \in [1, 2)$ scales the 2 positive `HQ2` levels $\{0.5m, 1.5m\}$ (**1** `cvt.rn.satfinite.e4m3x2.f32`) or 4 positive `HQ3` levels $\{0.5m, 1.5m, 2.5m, 3.5m\}$ (**2** `cvt.rn.satfinite.e4m3x2.f32`) into a 1-register (`lut_lo` for `HQ2`) or 2-register (`{lut_lo, lut_hi}` for `HQ3`) FP8 byte table!
- **Vectorized 16-Weight `PRMT.B32` Unpack**: Packs all 16 2-bit/3-bit codes in `uint32` into 4 nibble selectors via 2 vectorized shift/mask passes + 4 `PRMT.B32` (`__byte_perm`), decoding **4 scaled FP8 weights per `PRMT.B32` instruction** straight into 64B-swizzled SMEM (`STS.128`, 0 bank conflicts) for `ldmatrix.x4` -> `QMMA.SF.16832.F32.E4M3.E4M3.E8`!

### 3.2 Zero-`x_perm`, Inline WHT-64 MXFP8 Epilogue & Deterministic `8 MiB` L2-Resident `Down` Strips
1. **Single-Pass `WHT-64 + Dynamic Per-32 MXFP8` on `X[T, H]`**: Quantizes `T` tokens ONCE (8× less work than rotating `T*8` permuted slots!), producing `X_fp8[T, 2048]` (`<= 4.13 MiB`, L2-resident). `Gate+Up` gathers `X_fp8` directly via SMEM-cached `tok_id` using `cp.async.cg.16` (**eliminating `64 MiB` `x_perm`**).
2. **Dual-Matrix Single-Sync `Gate+Up+SiLU` (`BN = 64` = 1 exact `WHT-64` block)**: Loads `Gate[64,64]` & `Up[64,64]` simultaneously into SMEM (only **1 `__syncthreads()` per `BK=64` step** vs 4 in baseline!), then reuses SMEM in the epilogue to run `SiLU(G)*U -> WHT-64 -> per-32 MXFP8`, writing `inter_fp8` (`8.25 MiB`) directly for `Down`.
3. **Deterministic L2-Resident `8 MiB` `down_strip_bf16`**: Strips `Down` (`H=2048`) in chunks of `strip_n` (`2048` for `T<=256`, `1024` for `T=512`, `256` for `T=2048`) so `down_strip_bf16 <= 8 MiB` and total scratch **`= 20.52 MiB <= 32 MiB`** even at `T=2048` — with **0 redundant weight reads** and **100% bitwise determinism** (zero `atomicAdd`!).

---

## 4. Iterative 4-Beat White-Box Optimization Trajectory (`v0 -> v1 -> v2 -> v3`)

| Iteration | Architectural Change | `HQ3` Gate+Up DRAM Bytes (Logical `234.9 MB`) | `OCC` / `WAIT` / `TC` (`HQ2` `T=2048`) | 1L `HQ3` `T=512` / `T=2048` | 1L `HQ2` `T=2048` | 40L `PP512` / `PP2048` |
|---|---|---:|---|---:|---:|---:|
| **Baseline** | BF16 `HMMA`, `BM=16`, inline WHT | `1,095.8 MB` (Mix `6.53×`) | `49.6%` / `8.6%` / `31.2%` | `7,157` / `11,465 us` | `9,055 us` (`11.4 TF`) | `2,765` / `4,401 tok/s` |
| **v1** | 2× FP8 `QMMA.SF`, `BM=16/32/64`, 4-warp strided `B` (`L2::256B`), inline WHT epilogue | `962.3 MB` (**`4.10×` amp!**) | `24.6%` / `29.5%` / `47.6%` | `3,842` / `3,441 us` | `2,044 us` (`50.4 TF`) | `4,736` / `11,981 tok/s` |
| **v2** | **Coalesced `BK_OUTER=256` `cp.async.cg.16`** compressed `B` (`100%` sector util) + 16-weight vec `PRMT` + 1-warp scan (`31 -> 3.5 us`) | **`274.3 MB` (`1.17×`! `-3.51×`)** | `16.5%` / `36.7%` / `42.3%` | `1,222` / `2,015 us` | `1,756 us` (`58.7 TF`) | `8,204` / `13,965 tok/s` |
| **v3 (Final)** | **256-thread (8-warp) `MMA_M=1`**, 1 grp32 decode/thread (regs `191 -> 127`), `8 MiB` L2 `down_strip` + `uint4` unpermute | **`269.8 MB` (`1.15×`!)** | **`33.1%` / `24.1%` / `47.6%`** | **`1,154` / `1,760 us`** (`1.25×` SOL @ 512!) | **`1,531 us` (`67.4 TF`)** | **`8,547` / `14,997 tok/s`** |

### Key White-Box Telemetry Findings Across Beats
- **v1 -> v2 (The `4.10×` DRAM Sector Smoking Gun)**: NCU `dram__bytes.sum` immediately caught that 1-thread-per-row strided `LDG` + `.L2::256B` amplified `HQ3` Gate+Up DRAM traffic to `962.3 MB` (`4.10×` of `234.9 MB`). Switching to `BK_OUTER=256` 2-stage compressed `cp.async.cg.16` (4 consecutive threads loading `64 B` `w_lo`, 2 consecutive threads loading `32 B` `w_hi`) slashed DRAM traffic `3.51×` to `274.3 MB` (`1.17×`) and jumped `HQ3 T=512` **`3.14×`** in one shot (`3,842 -> 1,222 us`).
- **v2 -> v3 (The `16.5%` Occupancy / `36.7%` `WAIT` Smoking Gun)**: NCU showed v2's 4-warp CTA hit `191` regs and `49 KB` SMEM (`2 CTAs/SM` = only `2` warps/scheduler -> `WAIT = 36.7%`). Refactoring `BM=32/64` to **256 threads (8 warps, `MMA_M=1`)** dropped registers to **`127`** (0 spills), doubled occupancy to **`33.1%` (`4` warps/scheduler)**, halved per-thread decode ALU to 1 group of 32 weights, cut `WAIT` from `36.7% -> 24.1%`, and pushed 40L `PP2048` to **`14,997.2 tok/s`** (`15.0K tok/s`)!

---

## 5. Hard Invariant Gates & SASS Proof (`v3` Final)

- **`ptxas -v` Zero-Spill Gate**: **`27 / 27`** compiled kernels in `build/q4sm120_prefill_fp8.o` = **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`0` warnings, `127` regs max on `BM=64`, `96–120` regs on `BM=32`).
- **Forbidden-Library Gate**: `nm -u build/q4sm120_prefill_fp8.o` & `ldd build/bench_q4sm120_prefill_fp8` = **`libcudart` ONLY** (zero `cuBLAS`/`cuDNN`/`CUTLASS`/`FlashInfer`).
- **SASS Proof (`whitebox_diff.py sass`)**:
  - `moe_prefill_fp8_gate_up_silu_kernel<true, true, 64>`: **`QMMA.SF.16832.F32.E4M3.E4M3.E8 = 64`** (`2.17%`), `LDGSTS = 13`, `LDSM = 40`, `PRMT = 223`, `STS.128 = 40`, `LDL = 0`, `STL = 0`.
  - `moe_prefill_fp8_down_strip_kernel<true, 64>`: **`QMMA.SF.16832.F32.E4M3.E4M3.E8 = 64`** (`3.70%`), `LDGSTS = 11`, `LDSM = 40`, `PRMT = 115`, `STS.128 = 16`, `LDL = 0`, `STL = 0`.
- **Correctness, `0xFF` Poison, Non-Mutation & Determinism (`Tests 1, 2, 5`)**:
  - **Test 1 (Standalone GEMM vs FP64)**: 5/5 PASS (`HQ2/HQ3`, `WHT-64/32/0`, odd `M=17, 65, 300`, `cos = 0.999297–0.999358`).
  - **Test 2 (256-Expert MoE vs FP64)**: 12/12 PASS across `HQ2`, `HQ3`, `Mixed` × `T=17, 300, 512, 2048` (`cos_fp64 = 0.999527–0.999846`, `cos_vs_bf16 = 0.999533–0.999801`, **`100%` bitwise deterministic `memcmp == 0`**, `0xFF` output poison PASS, input FNV-1a non-mutation PASS).
  - **Test 5 (Real Qwen4 `.q4sm120` Layer-0 `HQ3_G32` `qwen4_4l_dev.q4sm120`, `T=512`, `0` shared)**: `cos_fp64 = 0.998474`, `cos_vs_bf16 = 0.998396`, **`5,442.7 us -> 1,207.6 us` (`4.51×`)** — PASS.
- **Safety**: `oom_kill = 0` (`/proc/vmstat`), Host `VmHWM = 500.5 MiB` (includes host FP64 reference buffers in benchmark harness), MoE GPU scratch = **`20.52 MiB <= 32 MiB`**.

---

## 6. Paired 40-Layer `PP512` & `PP2048` End-to-End Projection (RTX 5060 Ti, Official Mixed `HQ3/HQ2`)

All components measured directly on RTX 5060 Ti with `96 MiB` Cold-L2 CUDA Graphs (`30` GDN layers + `10` QSA layers; `8` All-`HQ3` MoE layers + `32` Mixed `HQ2/HQ3` MoE layers):

| 40-Layer Component | `PP512` Baseline | `PP512` Opt-1 v3 | `PP2048` Baseline | `PP2048` Opt-1 v3 |
|---|---:|---:|---:|---:|
| Dense NVFP4 (`gemm_nvfp4_wb` 332.3 TF) + Router | `11.76 ms` | `11.76 ms` | `44.51 ms` | `44.51 ms` |
| Sequence Mixers (`30L` `gdn_prefill_wb_ex` + `10L` `qsa_flash_prefill_causal`) | `2.66 ms` | `2.66 ms` | `14.96 ms` | `14.96 ms` |
| Elementwise (HC / Norms / Conv1D / RoPE) | `4.80 ms` | `4.80 ms` | `12.00 ms` | `12.00 ms` |
| **Routed MoE 40L (`8` HQ3 + `32` Mixed)** | `165.98 ms` | **`40.68 ms` (`4.08×`)** | `393.84 ms` | **`65.09 ms` (`6.05×`)** |
| **40-Layer Total Latency** | `185.21 ms` | **`59.91 ms`** | `465.31 ms` | **`136.56 ms`** |
| **40-Layer Throughput (`tok/s`)** | `2,764.5 tok/s` | **`8,546.6 tok/s` (`3.09×`)** | `4,401.4 tok/s` | **`14,997.2 tok/s` (`3.41×`)** |

---

## 7. Reproducible Build & Verification Command

```bash
source $QWEN4_BENCH_DIR/env.sh && cd $QWEN4_ROOT && flock /tmp/gpu_5060ti.lock -c '
nvcc -std=c++17 -O3 -arch=sm_120a -ccbin /usr/bin/g++-14 -Iinclude -Ikernels --ptxas-options=-v \
  -c kernels/q4sm120_prefill_fp8.cu -o build/q4sm120_prefill_fp8.o && \
nvcc -std=c++17 -O3 -arch=sm_120a -ccbin /usr/bin/g++-14 -Iinclude -Ikernels \
  bench/bench_q4sm120_prefill_fp8.cu \
  build/q4sm120_prefill_fp8.o \
  build/q4sm120_hadamard_kernels.o \
  build/gemm_nvfp4_wb.o \
  build/gdn_prefill_wb.o \
  build/libqwen4_sm120.a \
  -o build/bench_q4sm120_prefill_fp8 && \
./build/bench_q4sm120_prefill_fp8'
```
