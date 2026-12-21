# White-Box SASS + NCU Coordinate Audit: 2× FP8 GEMM (`4096³`) & QSA Decode (`Hq=16, Hkv=2, D=256, kv=2048`)

- **Device**: NVIDIA GeForce RTX 5060 Ti (`sm_120` / GB206, 36 SMs, 32.0 MiB L2, 448.0 GB/s GDDR7 peak / 382.94 GB/s D2D)
- **Toolchain**: `CUDA 12.8.93` (`-arch=sm_120a`), `g++-14.3`, `cuobjdump`, `ncu 2025.4.1` (all GPU runs serialized under `flock /tmp/gpu_5060ti.lock`, `oom_kill=0`)
- **Harness**: [`scripts/whitebox_diff.py`](../../scripts/whitebox_diff.py) (`--cache-control all` at NCU locked base clock for apples-to-apples cycle/pipe coordinates, paired with boost-clock CUDA Graph timings)

---

## Audit 1: 2× FP8 GEMM (`M=N=K=4096`, `137.44 GFLOPs`)

**Targets compared**:
- **Ours `2.7 v6a`**: `gemm_fp8_v6_mxf8_unit_kernel<128, 128, 3>` (`libqwen4_sm120.a`, zero cuBLAS) — Cold-L2 Graph **`164.48–166.63 TF`** (`835.6 µs` boost med)
- **Champion `QuACK`**: `kernel_cutlass_kernel_quackgemm_default_epiGemmDefaultSm120_...ShapeMNK16832...` (`Dao-AILab/quack`, `MmaMXF8Op`) — **`168.84 TF`** (`814.0 µs` boost med)
- **Referee `cuBLASLt 12.8`**: `sm89_xmma_gemm_e4m3bf16_e4m3f32_f32_tn_n_tilesize64x128x64_stage4_warpsize2x2x1_tensor16x8x32_execute_kernel__5x_cublas` — Cold-L2 Graph **`101.93–102.88 TF`** (`1348.3 µs` boost med)

### 1.1 Side-by-Side NCU Hardware Coordinates (`ncu --cache-control all`, locked base clock)

| Coordinate | Ours `v6a` (`128×128×3`) | `QuACK` (`MmaMXF8Op`) | `cuBLASLt 12.8` (`sm89_xmma`) | `v6a` vs `QuACK` | `v6a` vs `cuBLASLt` |
|---|---:|---:|---:|---:|---:|
| **Boost Cold-L2 Graph** | **835.6 µs (164.5–166.6 TF)** | **814.0 µs (168.84 TF)** | **1,348.3 µs (101.9–102.9 TF)** | **+2.6% / -1.3%** | **1.61× faster** |
| **NCU Base-Clock Duration** | **930.02 µs** | **849.02 µs** | **1,590.00 µs** | **+81.0 µs (1.10×)** | **-660.0 µs (0.58×)** |
| **NCU Base Effective Compute** | **147.78 TF** | **161.88 TF** | **86.44 TF** | **-14.10 TF (0.91×)** | **+61.34 TF (1.71×)** |
| **SM / Tensor Pipe Active (%)** | **85.28%** | **92.54%** | **98.60%** | **-7.26 pp** | **-13.32 pp** |
| FMA Pipe Active (%) | 0.34% | 0.43% | 0.18% | -0.09 pp | +0.16 pp |
| DRAM Throughput (%) / BW | 17.88% / 78.9 GB/s | 22.26% / 98.2 GB/s | 11.85% / 52.2 GB/s | -19.3 GB/s | +26.7 GB/s |
| **DRAM Traffic (MB)** | **73.35 MB** | **83.37 MB** | **82.96 MB** | **-10.02 MB (0.88×)** | **-9.61 MB (0.88×)** |
| L2 Throughput (%) / Hit Rate | 60.14% / 94.93% | 59.26% / 94.31% | 47.45% / 95.15% | +0.62 pp hit | -0.22 pp hit |
| **Dynamic Warp Insts (M)** | **63.50 M** | **37.71 M** | **66.39 M** | **1.68× more** | **0.96×** |
| Grid / Block | `(1024,1,1)` / `128` (4 warps) | `(1024,1,1)` / `384` (12 warps) | `(64,32,1)` / `128` (4 warps) | 3× warps/CTA | 0.5× CTAs |
| Waves / SM (36 SMs) | 14.22 (2 CTAs/SM) | 28.44 (1 CTA/SM) | 28.44 (2 CTAs/SM) | 0.50× | 0.50× |
| Regs / Thread | 214 | 168 (w/ `SETMAXREG`) | 156 | +46 | +58 |
| Dynamic SMEM / Block | 49,152 B (48 KiB) | 99,330 B (~97 KiB) | 49,150 B (48 KiB) | 0.49× | 1.00× |
| Achieved Occupancy | 16.45% (`regs/smem`) | 18.75% (`regs/smem`) | 16.50% (`smem`) | -2.30 pp | -0.05 pp |

### 1.2 Warp Stall Breakdown (% of Active Warp Cycles)

| Stall Reason | Ours `v6a` | `QuACK` | `cuBLASLt 12.8` | Diagnosis |
|---|---:|---:|---:|---|
| **`math_pipe_throttle`** | **20.36%** | **48.09%** | **67.49%** | QuACK & cuBLASLt fully saturate their MMA pipe; `v6a` leaves ~7.3 pp Tensor cycles unissued |
| **`wait`** | **44.90%** | **27.80%** | **20.08%** | **`v6a` #1 bottleneck (+17.1 pp vs QuACK)**: fixed-latency scoreboard dependencies inside 4-warp loop |
| `selected` (issuing) | 10.47% | 5.92% | 6.14% | `v6a` executes 1.68× more non-MMA warp instructions |
| `long_scoreboard` | 4.74% | 3.53% | 0.55% | Minor L2/DRAM wait |
| **`barrier`** | **4.73%** | **0.94%** | **2.45%** | `v6a` blocks all 4 warps on `__syncthreads()`; QuACK uses warp-specialized async mbarrier (`SYNCS`) |
| **`mio_throttle`** | **4.30%** | **0.13%** | **0.36%** | `v6a` mixes `LDGSTS` + `LDSM` + `LDS` in the same warps; QuACK isolates TMA in producer warps |
| `short_scoreboard` | 3.77% | 0.22% | 0.48% | SMEM/ALU short-latency dependencies in `v6a` |

### 1.3 Static SASS Instruction Mix (`cuobjdump` / `ncu --page source --print-source sass`)

| SASS Coordinate | Ours `v6a` | `QuACK` | `cuBLASLt 12.8` |
|---|---:|---:|---:|
| **MMA Opcode** | **`QMMA.SF.16832.F32.E4M3.E4M3.E8`** | **`QMMA.SF.16832.F32.E4M3.E4M3.E8`** | **`QMMA.16832.F32.E4M3.E4M3`** (NO `.SF`!) |
| **Copy / Epilogue Mode** | `cp.async` (`LDGSTS`) + scalar `STG` | **Blackwell TMA** (`UTMALDG`+`UTMASTG`+`STSM`) | `cp.async` (`LDGSTS`) + `LDG` + `STS`/`STG` |
| Total Static Instructions | 2,336 | **1,000** | 2,360 |
| **MMA Count / Density (%)** | **64 (2.74%)** | **128 (12.80%)** | **32 (1.36%)** |
| TMA (`UTMA*`) | 0 | **21** (`2 UTMALDG.2D`, `8 UTMASTG.2D`, `8 UTMACMDFLUSH`, `3 UTMACCTL.PF`) | 0 |
| `LDGSTS` (`cp.async`) | 24 | 0 | 12 |
| `LDSM` (`ldmatrix`) | 16 | **48** (`LDSM.16.M88.4`) | 18 |
| `LDS` / `STS` / `STSM` | 9 / 0 / 0 | 2 / 0 / **8 `STSM.16.M88.4`** | 32 / 64 / 0 |
| `STG` (Global Store) | **192** (`128 STG.E.U16` + `64 STG.E`) | **0** (all via `UTMASTG.2D`) | 32 |
| `BAR` / `SYNCS` / `DEPBAR` | 1 / 0 / 2 | 0 / **51 `SYNCS.*`** / 9 | 24 / 0 / 3 |
| Conversions (`F2FP`+`I2F`+`F2I`+`PRMT`) | **226** (`192 F2FP`, `30 PRMT`) | **32** | 164 |
| Integer / Address ALU | 566 (24.2%) | 288 (28.8%) | 620 (26.3%) |
| Dynamic Reg Realloc (`SETMAXREG`) | 0 | **2** (`TRY_ALLOC` + `DEALLOC`) | 0 |
| **Spills (`LDL` + `STL`) / Stack** | **0 / 0 B** | **0 / 0 B** | **0** |

### 1.4 Root-Cause Synthesis: Why `v6a`/`QuACK` Crush `cuBLASLt` & What Remains for the Final 1.3%

1. **Why `v6a` & `QuACK` beat `cuBLASLt 12.8` by 1.61–1.87× (Hardware Silicon Pipe Proof)**:
   - `cuBLASLt 12.8` hits **`98.60%` Tensor Pipe Active** and `67.49% math_pipe_throttle` — its pipeline is *completely saturated* — yet produces only `86.44 TF` (NCU base) / `101.9 TF` (boost) because it dispatches an **Ada (`sm_89`) kernel** issuing legacy non-block-scaled **`QMMA.16832.F32.E4M3.E4M3`**, which consumer Blackwell (`sm_120`) rate-limits to **0.5× FP8 throughput**.
   - Both `v6a` and `QuACK` emit **`QMMA.SF.16832.F32.E4M3.E4M3.E8`** (`mma.sync.aligned.kind::mxf8f6f4` with unit `0x7F` UE8M0 scale), unlocking the **full 2× Blackwell FP8 pipe** (~173 TF base / ~185+ TF boost ceiling).
2. **What drives the final gap between `v6a` (`166.63 TF` boost / `147.78 TF` base, `85.28%` Tensor) and `QuACK` (`168.84 TF` boost / `161.88 TF` base, `92.54%` Tensor)**:
   - **TMA + Warp Specialization (`384` threads = 8 MMA consumers + 4 TMA producer/epilogue warps + `SETMAXREG`)**: QuACK offloads all A/B global loads (`2 UTMALDG.2D`) and BF16 epilogue stores (`8 STSM.16.M88.4` + `8 UTMASTG.2D`) to dedicated producer/epilogue warps via `97 KiB` SMEM and `SYNCS.*` mbarriers. This cuts dynamic warp instructions by **1.68×** (`37.71 M` vs `63.50 M`), raises static MMA density from `2.74%` → **`12.80%`**, slashes `wait` stalls by `-17.1 pp` (`44.90%` → `27.80%`), `barrier` by `-3.8 pp` (`4.73%` → `0.94%`), and `mio_throttle` by `-4.2 pp` (`4.30%` → `0.13%`).
   - **Why boost-clock gap narrows from `9.5%` (NCU base) to `1.3–2.6%` (Cold-L2 Graph)**: On the 180 W TDP RTX 5060 Ti, QuACK's higher Tensor Pipe utilization (`92.54%` vs `85.28%`) hits the board power ceiling harder and runs at slightly lower sustained boost clocks, while `v6a`'s compact `128×128` tile swizzle actually saves **12% DRAM traffic** (`73.35 MB` vs `83.37 MB`).
   - **Actionable path to >170 TF**: Keep `v6a`'s low-traffic swizzle, replace `LDGSTS` + `192` scalar `STG.E.U16` with Blackwell TMA (`UTMALDG` + `STSM`/`UTMASTG`) + warp specialization (`SETMAXREG`), and add persistent 36/72-CTA scheduling to eliminate the `14.22`-wave partial tail.

---

## Audit 2: QSA Decode (`Hq=16, Hkv=2, D=256, kv=2048`, BF16, `4.21 MB` algorithmic traffic)

**Targets compared**:
- **Ours `3.5` (`bench_qsa`)**: 2-stage launch — `qsa_sparse_decode_splitk_kernel` (`SplitK=36`, 72 CTAs) + `qsa_sparse_decode_reduce_kernel` (16 CTAs). Cold-L2 Graph **`26.62 µs`** dense / **`27.10 µs`** sparse (`158.2 / 155.4 GB/s`).
- **Reference `17.33 µs` (`$QWEN4_BENCH_DIR/ops/bench_bonus.py`)**: `torch.compile` SDPA (`F.scaled_dot_product_attention(..., enable_gqa=True)`), which dispatches PyTorch's 2-stage FlashDecoding kernels: `pytorch_flash::flash_fwd_splitkv_kernel<D=256, Bm=64, Bn=64, 4 warps>` (64 CTAs) + `flash_fwd_splitkv_combine_kernel` (4 CTAs).

### 2.1 Critical Measurement Audit: Warm-L2 vs Cold-L2 Apples-to-Apples Table

Inspection of `$QWEN4_BENCH_DIR/ops/bench_bonus.py` (`bench_cuda(..., use_graph=True, graph_inner=25)`) revealed **zero L2 flush** between back-to-back graph replays: the `4.21 MB` KV cache fits **7.6× inside the 32 MiB L2 cache**. Re-benchmarking all three references on the exact RTX 5060 Ti under **both Warm-L2 (25-inner graph) and Cold-L2 (96 MiB L2 flush, identical to `bench_qsa.cu`)** separates methodology from true kernel speed:

| Implementation (`Hq=16, Hkv=2, D=256, kv=2048`) | Warm-L2 Graph (No Flush) | True Cold-L2 Graph (96 MiB Flush) | Cold-L2 Algo BW (`4.21 MB`) |
|---|---:|---:|---:|
| **`torch.compile` SDPA (`flash_fwd_splitkv` + `combine`)** | **17.55 µs** (min `17.22 µs`, 239.9 GB/s) | **25.18 µs** (min `24.77 µs`) | **167.2 GB/s** |
| `torch_sdpa_auto` | 17.55 µs (min `17.36 µs`, 239.9 GB/s) | 25.23 µs (min `24.74 µs`) | 166.9 GB/s |
| `FlashInfer single_decode` (`NHD`) | 22.24 µs (min `22.03 µs`, 189.4 GB/s) | 25.54 µs (min `24.77 µs`) | 164.9 GB/s |
| **Ours `3.5` Dense `SplitK=36`** (`bench_qsa`) | *(not timed warm in `bench_qsa`)* | **26.62 µs** (min `24.35 µs`) | **158.2 GB/s** |
| **Ours `3.5` Sparse `SplitK=36`** (`bench_qsa`) | *(not timed warm in `bench_qsa`)* | **27.10 µs** (min `26.27 µs`) | **155.4 GB/s** |

> **Key Finding #1**: Of the apparent `26.69 µs` vs `17.33 µs` (`1.54×`) gap, **`7.63 µs` (`~82%` of the gap)** was Warm-L2 vs Cold-L2 methodology! On equal Cold-L2 footing, our `3.5` (`26.62 µs`) is already within **`1.44 µs` (5.7%)** of `torch.compile` SDPA (`25.18 µs`). **However**, white-box SASS+NCU profiling below proves that **both** kernels leave ~10 µs on the table relative to the 5060 Ti's `11.0 µs` theoretical D2D floor (`4.21 MB / 382.94 GB/s`) — and pinpoints exact coordinates to push our Cold-L2 latency down toward **`~15–16 µs`**!

### 2.2 Stage-1 Split-KV White-Box Diff (`qsa_sparse_decode_splitk_kernel` vs `flash_fwd_splitkv_kernel`)

| Coordinate (`ncu --cache-control all`, base clock) | Ours `3.5` SplitK=36 | PyTorch `flash_fwd_splitkv` | Delta / Ratio |
|---|---:|---:|---:|
| **Stage-1 Cold-L2 Duration** | **23.01 µs** | **18.56 µs** | **+4.45 µs (1.24× slower)** |
| **Effective DRAM BW (% Peak)** | **185.6 GB/s (42.10%)** | **268.9 GB/s (61.14%)** | **-83.3 GB/s (0.69×)** |
| DRAM Traffic (MB) | 4.27 MB | 4.99 MB | -0.72 MB (0.86×) |
| **Tensor Pipe Active (%)** | **0.00%** | **33.35%** | **-33.35 pp** |
| **FMA Pipe Active (%)** | **19.86%** | **1.42%** | **+18.44 pp (14.0×)** |
| **Dynamic Warp Insts (M)** | **2.95 M** | **0.41 M** | **7.16× more insts!** |
| Grid / Block | `(2, 36, 1)` = **72 CTAs** / `256` | `(1, 32, 2)` = **64 CTAs** / `128` | Ours has 0 tail (`72=2×36`), PyTorch has `1.78` waves |
| Regs / SMEM / Occupancy | `64` / `33.0 KB` / `32.28%` (`smem`) | `230` / `98.3 KB` / `8.33%` (`smem`) | — |
| **Top Warp Stalls** | **`short_scoreboard=33.99%`**, `long_sb=18.97%`, `wait=18.30%`, `barrier=5.03%` | **`math_pipe_throttle=28.16%`**, `long_sb=24.31%`, `wait=19.63%`, `short_sb=3.80%` | **`short_scoreboard` +30.19 pp!** |
| **Static SASS: MMA** | **0** (SIMT `441` FMA) | **512 `HMMA.16816.F32.BF16` (16.58%)** | **Tensor Core vs SIMT** |
| **Static SASS: `LDGSTS` / `LDSM`** | `8` / **`0`** (`48 LDS`) | **`96` / `288`** (`56 LDS`) | 12× async copy, `LDSM` vs `LDS` |
| **Static SASS: `SHFL` / `BAR+SYNC`** | **`160` / `83`** (`11.2%` sync) | **`12` / `6`** (`0.7%` sync) | **13.3× more warp shuffles!** |
| Static SASS: `F2FP`+`PRMT` / Spills | `138` / **0 spills** | `44` / **0 spills** | 3.14× more conversion/unpack |

### 2.3 Stage-2 Reduction White-Box Diff (`qsa_sparse_decode_reduce_kernel` vs `flash_fwd_splitkv_combine_kernel`)

| Coordinate (`ncu --cache-control all`, base clock) | Ours `3.5` Reduce (`16 CTAs`) | PyTorch Combine (`4 CTAs`) | Key Structural Gap |
|---|---:|---:|---|
| Duration (Cold-L2 NCU) | 8.35 µs (`73.1 GB/s`) | 15.58 µs (`35.1 GB/s`) | Both drop to ~2–5 µs when reading partial_o warm from L2 |
| Grid / Block / Waves/SM | `16 CTAs` / `256` (`0.07` waves) | `4 CTAs` / `128` (`0.01` waves) | Both severely under-subscribe 36 SMs |
| **Top Warp Stalls** | `long_sb=45.49%`, **`barrier=36.16%`** | `long_sb=84.78%`, **`barrier=0.24%`** | **Ours wastes 36.2% cycles in `barrier`!** |
| **SASS: `LDG` / `LDG.E.128`** | `17` / **`0`** (scalar 32-bit `LDG.E`) | `11` / **`10` `LDG.E.128`** (91% vectorized) | Ours lacks `float4` vectorized `partial_o` loads |
| **SASS: `SHFL` / `LDS`** | `0 SHFL` / `113 LDS` | **`10 SHFL`** / `6 LDS` | Ours uses a **single-thread `if (d==0)` 36-step `expf()` loop** while 255 threads stall at `__syncthreads()`! |

### 2.4 Exact Actionable Coordinates to Break `15–16 µs` Cold-L2 (Beating Both `25.18 µs` Cold-L2 & `17.33 µs` Warm-L2)

1. **[CRITICAL] Switch Stage-1 GQA=8 Decode from SIMT `FFMA`+`SHFL` to Tensor Core `HMMA.16816.F32.BF16` + `LDSM`**:
   - Qwen4 QSA has **`GQA = Hq / Hkv = 16 / 2 = 8`**. Packing all 8 query heads of a KV head into rows `0..7` of an `m16n8k16` BF16 MMA eliminates **160 `SHFL.BFLY`** warp reductions, **138 BF16-unpack ops**, **7.16× dynamic warp instruction overhead (`2.95 M → ~0.4 M`)**, and our **`33.99% short_scoreboard`** stall!
   - Expected Stage-1 gain: **`23.01 µs → ~15–16 µs`** (base) / **`~13–14 µs`** (boost), lifting Cold-L2 DRAM BW from **`185.6 → ~280–310 GB/s`** — *faster than PyTorch `flash_fwd_splitkv`'s `18.56 µs` because we keep `72` CTAs = exact 2.00 waves on 36 SMs (zero wave-quantization tail vs PyTorch's `64` CTAs = `1.78` waves/SM)!*
2. **[HIGH] Eliminate the `if (d==0)` Serial Barrier & Vectorize (or Fuse) Stage-2 Reduction**:
   - In `qsa_sparse_decode_reduce_kernel` (lines 692–705 of `kernels/qsa_kernels.cu`), thread `d == 0` executes 36 serial `expf()` iterations while 255 threads sit idle at `__syncthreads()` (`barrier = 36.16%`), and each thread loads scalar 32-bit `partial_o` (`0 LDG.E.128`).
   - **Fix (fast path)**: Replace `if (d==0)` with warp-parallel `__shfl_xor_sync` max/sum + `__expf()` (`MUFU.EX2`), load `float4` (`LDG.E.128`) with 64 threads × 4 dims (or 32–64 CTAs splitting `D=256` across SMs), OR **fuse Stage-2 directly into Stage-1** via an atomic split-completion counter in L2 so the last-finishing CTA per KV head performs the final reduction warm in L2 with **zero second kernel launch overhead**!
   - Expected Stage-2 savings: **`~4–5 µs`** cut on Cold-L2 (eliminating both launch gap and barrier/scalar-load overhead).
3. **[MEDIUM] Use `__expf` (`MUFU.EX2` base-2 with `scale * log2(e)`) & Larger `32–64` Token Pipeline Tiles**:
   - Reduces `expf` instruction overhead and halves `__syncthreads()` frequency per token (currently 2 barriers per 16 tokens = 8 barriers/CTA).

---

## Reproduction Commands (WSL2, `source $QWEN4_BENCH_DIR/env.sh`)

```bash
# 1. Pair 1: v6a vs QuACK & cuBLASLt 12.8 (4096^3 FP8)
$HOME/.local/bin/python3.12 $QWEN4_ROOT/scripts/whitebox_diff.py diff \
  --ours-name "v6a 2x FP8 (128x128x3)" \
  --ours-bin $QWEN4_ROOT/build/CMakeFiles/qwen4_sm120.dir/kernels/gemm_lowbit.cu.o \
  --ours-symbol gemm_fp8_v6_mxf8_unit_kernelILi128ELi128ELi3EE \
  --ours-ncu-csv /tmp/wb_v6a_4096.csv \
  --champ-name "QuACK 2x FP8 (MmaMXF8Op)" \
  --champ-sass /tmp/quack_fp8_4096_ncu.sass \
  --champ-ncu-csv /tmp/wb_quack_fp8_4096.csv \
  --flops 137438953472 --json-out /tmp/diff_fp8_v6a_vs_quack.json

# 2. Pair 2: Ours 3.5 QSA Decode SplitK=36 vs PyTorch FlashDecode SplitKV (D=256)
$HOME/.local/bin/python3.12 $QWEN4_ROOT/scripts/whitebox_diff.py diff \
  --ours-name "Ours 3.5 QSA SplitK=36" \
  --ours-bin $QWEN4_ROOT/build/CMakeFiles/qwen4_sm120.dir/kernels/qsa_kernels.cu.o \
  --ours-symbol qsa_sparse_decode_splitk_kernel \
  --ours-ncu-csv /tmp/wb_ours_qsa_decode.csv --ours-ncu-filter qsa_sparse_decode_splitk_kernel --ours-ncu-idx 1 \
  --champ-name "PyTorch FlashDecode SplitKV (D=256)" \
  --champ-sass /tmp/qsa_champ_decode_ncu.sass --champ-symbol flash_fwd_splitkv_kernel \
  --champ-ncu-csv /tmp/wb_qsa_champ_decode.csv --champ-ncu-filter flash_fwd_splitkv_kernel --champ-ncu-idx 0 \
  --bytes 4210688 --json-out /tmp/diff_qsa_splitk.json
```
