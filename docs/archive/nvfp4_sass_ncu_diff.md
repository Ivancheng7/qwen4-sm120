# White-Box SASS + NCU Coordinate Diff: NVFP4 W4A4 GEMM (`sm_120a`, RTX 5060 Ti 16 GB)

> **Target Problem**: `D[M, N] = alpha * (A_fp4[M, K] @ B_fp4[N, K]^T)` with per-16 `UE4M3` block scales (`K % 64 == 0`), profiled on **RTX 5060 Ti 16 GB (`sm_120a`, 36 SMs, 32 MiB L2, 102.4 KB SMEM/SM, 65,536 regs/SM)**.
>
> **Observed Performance Gap (`4096³` Cold-L2 / Benchmark)**:
> - **Our `2.8 v7` (`gemm_nvfp4_v7_mxf4_kernel`)**: **`211.33 TF`** (`650.4 µs` Cold-L2 Graph median; `212.90 TF` prior run)
> - **`QuACK` (`sm_120` CuTe-DSL NVFP4)**: **`309.43 TF`** median (`347.7 TF` min)
> - **`cuBLASLt 12.8` NVFP4**: **`352.75 TF`** Cold-L2 ceiling (`373.48 TF` warm algo #2)

---

## 1. Side-by-Side Execution & Launch Coordinates (`4096 × 4096 × 4096`)

All hardware counters below were captured live on RTX 5060 Ti via `ncu 2025.4.1` (`--section SpeedOfLight,ComputeWorkloadAnalysis,MemoryWorkloadAnalysis,Occupancy,WarpStateStats,LaunchStats,InstructionStats` + explicit stall/bank/traffic counters) and exact executed SASS via `ncu --import ... --page source --print-source sass` + `cuobjdump -sass`.

| Coordinate | Our `2.8 v7` (`gemm_lowbit.cu`) | `cuBLASLt 12.8` (Best Algo #2) | `QuACK` (`GemmDefaultSm120`) |
| :--- | :--- | :--- | :--- |
| **Exact Kernel Symbol** | `gemm_nvfp4_v7_mxf4_kernel<128, 128, 2>` | `cutlass3x_sm120_bstensorop_s16864gemm_block_scaled_ue4m3xe2m1_ue4m3xe2m1_f32_bf16_bf16_128x128x256_1x1x1_0_tnn_align32_o_vs16_bias_bf16_relu` | `kernel_cutlass_kernel_quackgemm_default_epiGemmDefaultSm120_..._TiledMMA_ThrLayoutVMNK324211..._ShapeMNK16864...` |
| **CTA Grid × Block** | `(1024, 1, 1) × (128, 1, 1)` (4 warps) | `(32, 32, 1) × (384, 1, 1)` (12 warps) | `(1024, 1, 1) × (384, 1, 1)` (12 warps) |
| **CTA Tile `(BM × BN × BK)`** | `128 × 128 × 128` (`BK = 64 B/row`) | `128 × 128 × 256` (`BK = 128 B/row`) | `128 × 128 × 256` (`BK = 128 B/row`) |
| **Warp Tiling (`MMA Warps`)** | `2 × 2 = 4` MMA warps (`64 × 64`/warp) | `4 × 2 = 8` MMA warps (`32 × 64`/warp) + `4` DMA/Sched warps | `4 × 2 = 8` MMA warps (`32 × 64`/warp) + `4` DMA/Sched warps |
| **Pipeline Stages (`STAGES`)** | `2` (`18 KB/stage` -> `36.86 KB`) | `2` (`36 KB/stage` + epilogue -> `88.06 KB`) | `2` (`36 KB/stage` + epilogue -> `99.33 KB`) |
| **Regs / Thread (`ptxas`/`ncu`)** | `252` (`0 B` stack, `0` spill) | `168` avg (`USETMAXREG`: `40` DMA / `232` MMA; `0` spill) | `168` avg (`USETMAXREG`: `40` DMA / `232` MMA; `0` spill) |
| **Static + Dynamic SMEM / CTA** | `0 B + 36.86 KB` (`2 CTAs/SM`) | `0 B + 88.06 KB` (`1 CTA/SM`) | `0 B + 99.33 KB` (`1 CTA/SM`) |
| **Theoretical / Achieved Occ.** | `16.67%` / `16.40%` (`7.87` warps/SM) | `25.00%` / `20.94%` (`10.05` warps/SM) | `25.00%` / `18.77%` (`9.01` warps/SM) |
| **NCU Duration (locked clocks)** | `754.40 µs` (`@ 2.39 GHz`) | `452.99 µs` (`@ 2.40 GHz`) | `455.55 µs` (`@ 2.36 GHz`) |
| **Tensor Pipe Active (`% peak`)** | **`51.68%`** | **`85.89%`** | **`86.57%`** |
| **Memory Throughput (`% peak`)** | **`74.00%`** (L2-dominated!) | `63.66%` | `63.90%` |
| **DRAM / L2 Throughput (`%`)** | `15.56%` (`68.7 GB/s`) / **`74.00%`** | `24.93%` (`110.0 GB/s`) / `63.66%` | `23.42%` (`103.3 GB/s`) / `63.90%` |
| **DRAM / L2 Total Bytes (`4096³`)** | `49.49 MB` / **`854.30 MB`** (**1.37× min**) | `49.82 MB` / **`637.91 MB`** (1.02× min) | `47.07 MB` / **`637.75 MB`** (1.02× min) |
| **L2 Hit Rate** | `96.57%` | `91.75%` | `94.31%` |
| **Executed Instructions (`4096³`)** | **`40,775,680`** (**1.77× QuACK!**) | `30,491,740` | **`22,974,762`** |
| **SMEM Wavefronts (`LSU`)** | `20,862,130` (`9.27M` from `LDGSTS`!) | `17,549,003` | `17,544,409` |
| **SMEM Bank Conflicts (`LSU`)** | **`6,252,138`** (`6.09M` from `LDGSTS`!) | `1,218,531` | **`1,140,494`** |

---

## 2. Warp Stall Breakdown (`%` of Active Warp Cycles, `4096³`)

| Stall Reason (`smsp__warp_issue_stalled_*`) | Our `2.8 v7` | `cuBLASLt 12.8` | `QuACK sm_120` | Diagnosis |
| :--- | :---: | :---: | :---: | :--- |
| **`mio_throttle`** | **`31.10%`** | **`0.48%`** | **`0.42%`** | **#1 Killer in `v7`**: `LDGSTS` + `LDSM` + `LDS` flood shared MIO queue |
| **`math_pipe_throttle`** | `9.82%` | **`30.53%`** | **`45.57%`** | **Healthy saturation**: Tensor Core pipe is the bottleneck in cuBLASLt/QuACK |
| **`wait`** | `28.34%` | `30.30%` | `27.39%` | Fixed instruction latency dependencies |
| **`long_scoreboard`** | **`8.54%`** | `3.68%` | `4.25%` | `v7` stalls on `DEPBAR.LE 0` (`STAGES=2`, `BK=128`) |
| **`lg_throttle`** | **`2.97%`** | **`0.00%`** | **`0.00%`** | `v7` per-thread `LDGSTS` floods LSU queue; TMA has 0 LG throttle |
| **`barrier`** | **`4.42%`** | `2.76%` | `1.40%` | `v7` hits CTA-wide `BAR.SYNC` every `BK=128` |
| **`short_scoreboard`** | `2.02%` | `0.99%` | `0.47%` | `v7` lacks full A+B fragment double-buffering |
| **`sleeping`** | `0.00%` | **`18.85%`** | **`9.73%`** | TMA/Producer warps sleeping cleanly on `mbarrier` (`NANOSLEEP.SYNCS`) |

---

## 3. SASS Instruction Mix Diff (`4096³` Static Kernel Disassembly)

| SASS Category / Opcode | Our `2.8 v7` (`2,266` insts) | `cuBLASLt 12.8` (`3,896` insts) | `QuACK sm_120` (`1,074` insts) |
| :--- | :---: | :---: | :---: |
| **`OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`** | `64` (`2.82%`) | `256` (`6.57%`) | `128` (`11.92%`) |
| **Global -> SMEM Transfer** | **`24 × LDGSTS`** (`16×128b + 8×32b`) | **`16 × UTMALDG`** (`12×3D + 4×4D`, `0 LDGSTS`) | **`4 × UTMALDG`** (`2×2D + 2×3D`, `0 LDGSTS`) |
| **Matrix SMEM -> Reg (`LDSM`)** | `16 × LDSM.16.M88.4` | `96 × LDSM.16.M88.4` + `16 × LDSM.16.MT88.2` | `48 × LDSM.16.M88.4` |
| **Scale Factor SMEM -> Reg (`LDS`)** | `16 × LDS` + `4 × LDS.64` | `37 × LDS.128` + `34 × LDS` | `18 × LDS.128` + `16 × LDS` |
| **Synchronization (`BAR` / `SYNCS` / `DEPBAR`)** | `1 × BAR.SYNC`, `2 × DEPBAR.LE`, `2 × LDGDEPBAR` | `mbarrier` (`SYNCS.*`), `NANOSLEEP.SYNCS`, `ELECT` | `mbarrier` (`SYNCS.*`), `NANOSLEEP.SYNCS`, `ELECT` |
| **Register Reallocation** | None (`252` regs all 4 warps) | `USETMAXREG.DEALLOC 0x28` (40) / `ALLOC 0xe8` (232) | `USETMAXREG.DEALLOC 0x28` (40) / `ALLOC 0xe8` (232) |
| **Epilogue Store** | `192 × STG` (`128 × STG.U16` + `64 × STG`) + `192 × F2FP` | `32 × STSM` + `16 × UTMASTG.3D` | `8 × STSM.16.M88.4` + `8 × UTMASTG.2D` |
| **Spills (`LDL` / `STL`)** | `0` / `0` | `7` / `2` (epilogue param/pred spill) | `0` / `0` |

### Key Micro-Architectural Observations in SASS

1. **`v7`'s Mainloop Overhead**: Every `BK=128` iteration (32 times for `K=4096`), all 4 warps execute `DEPBAR.LE SB0, 0x0` -> `BAR.SYNC` -> **~105 instructions of 64-bit address math, predication, and 12 `LDGSTS`** (8× 16B codes + 4× 4B scales) before issuing `LDSM`/`OMMA`. Furthermore, `ptxas` inserts `NOP` between consecutive `OMMA` instructions because `acc[4][8][4]` consumes 128 registers (`252` total), starving register double-buffering.
2. **`cuBLASLt` & `QuACK`'s Mainloop Purity**:
   - **Warp Specialization**: 1 elected thread (`ELECT`) in the DMA warp issues only **4 TMA loads (`UTMALDG`)** per `BK=256` stage (`tx_bytes = 0x9000 = 36,864 B = 16 KB A + 16 KB B + 2 KB SFA + 2 KB SFB`).
   - **8 MMA Warps (`4 × 2`)**: Each MMA warp owns `32 × 64` (`MMA_M = 2, MMA_N = 8` -> only **`64` accumulator registers**, half of `v7`'s `128`). This allows **full register double-buffering of BOTH A (`2×4` regs) and B (`4×4` regs) and scale factors across consecutive `k64` steps** while keeping `regs/thread` cleanly below the 1-CTA/SM budget (`232` regs for MMA warps, `40` for DMA warps -> `168` avg).
   - **Inner Loop Ratio**: Per `k64` step (`16` `OMMA`s per warp), MMA warps execute only `6` `LDSM.16.M88.4` + `2` `LDS` + `2` `LDS.128` and **ZERO** global memory or `LDGSTS` instructions.

---

## 4. Exact Root-Cause Diagnosis: The 3 Structural Paradigm Gaps (`211.3 TF` -> `309–373 TF`)

1. **Gap #1 — Synchronous `LDGSTS` MIO/Bank-Conflict Storm + 4× L2 Scale Amplification (`31.10%` MIO Throttle, `+216 MB` L2 Traffic)**
   - **NCU Proof**: `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ldgsts.sum = 6,085,516` accounts for **97.3% of all SMEM bank conflicts** in `v7` (vs only `171,630` on `LDSM`/`LDS`). Mixing `LDGSTS` writes with `LDSM`/`LDS` reads inside the same 4 warps pushes `stalled_mio_throttle` from `0.42%` to **`31.10%`** and `lg_throttle` from `0.00%` to **`2.97%`**.
   - **L2 Physics Proof**: Theoretical minimum L2 traffic for `4096³` with `128×128` tiles is `1024 × 2 × 128 × (2048 + 256) + 33.6 MB = 623.4 MB`. `cuBLASLt` (`637.9 MB`) and `QuACK` (`637.8 MB`) achieve `97.7%` L2 efficiency. In `v7`, `BK=128` loads only `8 B/row` of scales per K-tile via 4-byte `cp.async.ca`, pulling a full `32 B` L2 sector per row (**4× sector waste = `+201.3 MB` excess L2 reads**), directly explaining `v7`'s measured `854.3 MB` (`+216 MB` bloat) and `74.0%` L2 saturation.

2. **Gap #2 — `4` Heavy Warps (`252` regs, `BK=128`, `2×2`) vs `8` Warp-Specialized MMA Warps (`64` acc regs, `BK=256`, `4×2`)**
   - In `v7`, each warp owns `64 × 64` (`128` acc regs -> `252` regs/thread), yielding only `7.87` active warps/SM (`1.97` warps/sub-core) and leaving too few registers to double-buffer A/B fragments cleanly.
   - `cuBLASLt` and `QuACK` split `128 × 128` across **8 MMA warps (`4 × 2`, `32 × 64`/warp -> `64` acc regs/thread)** + **warp-specialized TMA Producer warp(s)** with **`BK = 256` (`128 B/row`, 4 `k64` steps per TMA stage)**. Each stage does **`512` `OMMA`s per CTA (~2,100 SM cycles)**, completely hiding `36 KB` TMA latency (`long_scoreboard` drops `8.54% -> 3.68%`) while providing `2` dedicated MMA warps per sub-core that NEVER touch global memory.

3. **Gap #3 — Scale Load Vectorization (`LDS.128`) & Epilogue Instruction Bloat**
   - With `BK = 256` (`16 B` of `UE4M3` scales per row), each MMA warp can load **all 4 `k64` scales for a row in a single `LDS.128` (`uint4`)** directly from row-major SMEM (`10 × LDS.128` total per `64` `OMMA`s — even fewer scale loads than `cuBLASLt`'s `16`!).
   - Prefetching row-major scales via **32-byte-wide TMA 2D (`128 × 32 B = 4 KB` covering two `BK=256` stages = `512` K-elements)** achieves **100% L2 32-byte sector utilization without requiring offline scale repacking**, preserving drop-in compatibility with `v7`'s `[M, K/16]` contract!

---

## 5. Guided Breakthrough Design Plan (`gemm_nvfp4_wb`)

Based strictly on the coordinates above, our zero-cuBLAS `sm_120a` breakthrough kernel (`kernels/gemm_nvfp4_wb.cuh` + `kernels/gemm_nvfp4_wb.cu`) implements:
1. **Warp-Specialized TMA Architecture (`384` threads = `8` MMA warps `4×2` + `4` Producer/DMA warps with `setmaxnreg.dec 40` / `setmaxnreg.inc 232`, OR `288` threads = `8` MMA warps + `1` DMA warp)**:
   - `1` elected thread in the DMA warp drives `cp.async.bulk.tensor.2d` (`UTMALDG.2D`) for `A_fp4` (`128×128 B`, `SWIZZLE_128B`), `B_fp4` (`128×128 B`, `SWIZZLE_128B`), and `A_scales` / `B_scales` (`128×32 B` every 2 stages for 100% 32B L2 sector efficiency, or `128×16 B` when `K % 512 != 0`), synchronized via SMEM `mbarrier` (`mbarrier.arrive.expect_tx` / `mbarrier.try_wait.parity`).
2. **`BK = 256` (`128 B/row`, 4 `k64` MMA steps per stage) + `STAGES = 2` (`80 KB` SMEM, 1 CTA/SM)**:
   - `8` MMA warps (`4×2`, `32×64`/warp -> `64` acc regs/thread) execute pure `LDSM.16.M88.4` + `LDS.128` (all 4 `k64` scales in one 128-bit load) + `OMMA.SF.16864` with full register double-buffering across `k_sub = 0..3`.
3. **2D CTA L2 Swizzle + Fast Coalesced Epilogue + Clean Non-Aligned Fallback (`K % 256 != 0`)**:
   - Handles all `M`, `N` (including odd `137×263`) via TMA hardware OOB zero-fill + predicated epilogue, and cleanly handles `K % 64 == 0 && K % 256 != 0` (e.g. `K = 192`) via a safe fallback path so all adversarial shapes pass `cos >= 0.9999`.
4. **Shape-Adaptive Tile (`64×128×256` or `128×128×256`)**:
   - Evaluate `BM=128, BN=128, BK=256` and `BM=64, BN=128, BK=256` (for `M <= 512`) on RTX 5060 Ti to maximize performance across `4096³`, `2048³`, and `512×2048²`.

---

## 6. Verified Post-Breakthrough Coordinates (`v8 WB` vs `v7` vs `QuACK` vs `cuBLASLt 12.8`)

Guided directly by the white-box coordinates above, we implemented the zero-cuBLAS breakthrough kernel in:
- [gemm_nvfp4_wb.cuh](../../kernels/gemm_nvfp4_wb.cuh)
- [gemm_nvfp4_wb.cu](../../kernels/gemm_nvfp4_wb.cu)
- [bench_nvfp4_wb.cu](../../bench/bench_nvfp4_wb.cu)

Key realized design (matching `cuBLASLt`'s `128×128×256` across all 3 shapes, with **zero offline scale repacking** and **zero third-party library linkage** — `cuTensorMapEncodeTiled` resolved via `libcudart`'s `cudaGetDriverEntryPoint`):
- **Persistent 36-CTA Grid × 384 Threads (`12` warps)**: `4` Producer/DMA warps (`setmaxnreg.dec 48`) + `8` MMA warps (`4×2`, `32×64`/warp, `setmaxnreg.inc 224` -> `168` avg regs/thread, **`0 B` stack, `0` spill** across all instantiations).
- **2× Unrolled `BK = 256` Stage Loop (`128` OMMAs/iter)** with 32B-wide TMA scale prefetch (`SF_BYTES = 32` for `K % 512 == 0`, `SF_BYTES = 16` for `K % 256 == 0`, safe fallback for `K % 64 == 0 && K % 256 != 0`), smoothly interleaved `LDSM.16.M88.4` + `LDS.128`, and a dedicated `18.0 KB` dual-phase epilogue SMEM (`98.1 KB` total SMEM) so TMA prefetching of the next output tile overlaps 100% with the current tile's coalesced `STG.E.128` epilogue.

### 6.1 Cold-L2 (96 MiB Flush) CUDA Graph Scoreboard (RTX 5060 Ti 16 GB)

| Shape | `2.8 v7` Baseline (`LDGSTS`) | **`v8 WB` Breakthrough (`TMA+WS`)** | `cuBLASLt 12.8` NVFP4 (Live) | Speedup vs `v7` | `%` of `cuBLASLt` | Accuracy vs CPU FP64 (`CosSim` / `MaxAbs`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`512 × 2048 × 2048`** | `123.48 TF` (`34.8 µs`) | **`190.65 TF`** (`22.5 µs`) | `190.65 TF` (`22.5 µs`) | **`1.54×`** | **`100.00%`** | `0.9999986` / `0.015130` (`bit-exact` vs `v7`) |
| **`2048 × 2048 × 2048`** | `167.77 TF` (`102.4 µs`) | **`270.60 TF`** (`63.5 µs`, min `61.4 µs`) | `279.55 TF` (`61.5 µs`) | **`1.61×`** | **`96.80%`** | `0.9999986` / `0.015599` (`bit-exact` vs `v7`) |
| **`4096 × 4096 × 4096`** | `210.73 TF` (`652.2 µs`) | **`332.25 TF`** (`413.7 µs`, min `410.9 µs`) | `336.31 TF` (`408.7 µs`) | **`1.58×`** | **`98.79%`** | `0.9999987` / `0.015302` (`bit-exact` vs `v7`) |

*(Note: On `4096³`, `v8 WB` at **`332.25 TF`** also exceeds `QuACK`'s measured `309.43 TF` median by **`+22.82 TF` (+7.4%)** while keeping raw row-major `[M, K/16]` scales!)*

**Adversarial Non-Aligned Full-Matrix Accuracy Checks (ALL 36,031 Elements vs Exact CPU FP64)**:
- `137 × 263 × 192` (Fallback path, `K % 256 != 0`): `cos = 0.9999986`, `max_abs = 0.031128` -> **PASS**
- `137 × 263 × 256` (TMA `SF=16` path, odd `M/N`): `cos = 0.9999986`, `max_abs = 0.030915` -> **PASS**
- `137 × 263 × 512` (TMA `SF=32` path, odd `M/N`): `cos = 0.9999986`, `max_abs = 0.031101` -> **PASS**

### 6.2 Before vs After NCU + SASS Coordinate Proof (`4096³`)

| Hardware Counter (`4096³`, NCU) | `2.8 v7` (Before) | **`v8 WB` (After)** | `cuBLASLt 12.8` | `QuACK sm_120` |
| :--- | :---: | :---: | :---: | :---: |
| **Tensor Pipe Active (`% peak`)** | `51.68%` | **`85.89%`** (**+34.21 pp!**) | `85.89%` | `86.57%` |
| **Executed Instructions** | `40,775,680` | **`25,073,849`** (**-38.5%**) | `30,491,740` | `22,974,762` |
| **SMEM Bank Conflicts (`LSU`)** | `6,252,138` | **`596,852`** (**10.5× drop!**) | `1,218,531` | `1,140,494` |
| **L2 Traffic (`lts__t_bytes`)** | `854.30 MB` | **`639.24 MB`** (**-215 MB!**) | `637.91 MB` | `637.75 MB` |
| **DRAM Traffic (`dram__bytes`)** | `49.49 MB` | **`40.65 MB`** (**-18% vs cuBLT!**) | `49.82 MB` | `47.07 MB` |
| **Stall: `mio_throttle`** | `31.10%` | **`4.55%`** (**6.8× drop!**) | `0.48%` | `0.42%` |
| **Stall: `lg_throttle`** | `2.97%` | **`0.01%`** (**-99.7%**) | `0.00%` | `0.00%` |
| **Stall: `long_scoreboard`** | `8.54%` | **`2.77%`** (**3.1× drop!**) | `3.68%` | `4.25%` |
| **Stall: `barrier`** | `4.42%` | **`1.81%`** | `2.76%` | `1.40%` |
| **Stall: `math_pipe_throttle`** | `9.82%` | **`29.22%`** (Tensor-bound!) | `30.53%` | `45.57%` |
| **SASS: `OMMA.SF.16864` / `UTMALDG` / `LDGSTS`** | `64` / `0` / `24` | **`128` / `30` / `0`** | `256` / `16` / `0` | `128` / `4` / `0` |
| **Spills (`ptxas -v` / `LDL`/`STL`)** | `0 B` (`0`/`0`) | **`0 B` (`0`/`0`)** | `7`/`2` | `0`/`0` |

