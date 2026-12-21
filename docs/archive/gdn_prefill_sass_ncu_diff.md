# White-Box SASS + NCU Coordinate Diff: Qwen4 GDN 8K Prefill (`3.3`) vs Infernix (`sm_120a`)

> **Target Hardware**: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a`, 36 SMs, 32 MiB L2, 100 KiB SMEM/SM, 448.0 GB/s peak GDDR7 / 382.94 GB/s measured D2D)  
> **Workload Contract**: Qwen4-35B-A3B asymmetric GVA Gated DeltaNet Prefill (`H_k = 16`, `H_v = 32`, `D_k = D_v = 128`, `T = 8192`, BF16 `Q/K/V/O`, FP32 `g/beta/S`)  
> **Binaries Inspected (Strictly Read-Only for Infernix)**:
> - Baseline (`3.3`): `$QWEN4_ROOT/build/bench_gdn` (`kernels/gdn_kernels.cu`)
> - Reference (`Infernix`): `$QWEN4_BENCH_DIR/engines-niche/Infernix/build-probe128/infernix_gated_delta_net_bench` (`src/ops/linear_attention/gated_delta_net/chunked/{launch.h,prepare.cuh,prepare.cu,recurrence.cu}`)

---

## 1. Executive Summary & Per-Stage Wall-Time Breakdown (`T = 8192`)

All end-to-end timings below were measured directly on the RTX 5060 Ti with **Cold-L2 CUDA Graph replay** (`96 MiB` flush for `bench_gdn`, `256 MiB` flush for `Infernix`). Per-kernel durations were measured directly via `ncu --clock-control none` (boost clocks) and Infernix's `--breakdown` mode.

| Implementation | Launch Count | Stage 1: WY Prepare (µs / Share) | Stage 2: Scan / Recurrence (µs / Share) | E2E Cold-L2 Graph Median (µs) | E2E Min (µs) | Throughput (Mtok/s) | Workspace (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline `3.3` (`BT=64, DV=32`)** | 2 | **2,525.9 µs** (`70.8%`) | **1,039.6 µs** (`29.2%`) | **3,571.0 µs** | **3,540.0 µs** | **2.29 Mtok/s** | 129.00 MiB |
| **Infernix `compensated` (`BT=16, DV=64`)** | 2 | **429.1 µs** (`26.9%`) | **1,164.1 µs** (`73.1%`) | **1,571.2 µs** | **1,562.2 µs** | **5.21 Mtok/s** | 100.03 MiB |
| **Infernix `fp16acc` (`BT=16, DV=64`)** | 2 | **427.8 µs** (`38.7%`) | **677.0 µs** (`61.3%`) | **1,096.5 µs** | **1,088.6 µs** | **7.47 Mtok/s** | 100.03 MiB |

> **Key Surprise Exposed by NCU**: Before white-box profiling, it was easy to assume the `2.27×` gap (`3.571 ms` vs `1.571 ms`) lived mainly in the inter-chunk scan/recurrence kernel. NCU proves the exact opposite: **70.8% (`2.526 ms`) of our `3.3` baseline runtime is consumed by Stage 1 (`gdn_chunk64_wy_prepare_kernel`), which is `5.9×` slower than Infernix's `prepare_kernel` (`429 µs`)**! Meanwhile, our Stage 2 scan (`1,040 µs`) is already slightly faster than Infernix `compensated` (`1,164 µs`), yet `1.54×` slower than Infernix `fp16acc` (`677 µs`) due to zero inter-chunk pipelining, half-rate `HMMA.16816.F32`, and `4×` workspace read replication at `DV = 32`.

---

## 2. Algorithmic & Dataflow Coordinate Diff

| Coordinate | Baseline `3.3` (`gdn_kernels.cu`) | Infernix `compensated` (`BT=16`) | Infernix `fp16acc` (`BT=16`) |
| :--- | :--- | :--- | :--- |
| **Chunk Size `BT`** | `64` (`128` chunks @ 8K) | `16` (`512` chunks @ 8K) | `16` (`512` chunks @ 8K) |
| **Prepare Grid / Block** | `(128, 16) = 2048` CTAs × `128` thr (4 warps) | `8192` CTAs × `256` thr (8 warps) | `8192` CTAs × `256` thr (8 warps) |
| **Prepare SMEM / Regs** | `67,328 B` (dyn) / `96` regs (**1 CTA/SM**) | `25,856 B` (static) / `80` regs (**3 CTAs/SM**) | `25,856 B` (static) / `80` regs (**3 CTAs/SM**) |
| **Prepare Gram `KK/QK`** | `64×64×128` (`128` `HMMA.F32`/CTA; `4×` FLOPs/tok) | `16×16×128` (`16` `HMMA.F32`/CTA; `1×` FLOPs/tok) | `16×16×128` (`16` `HMMA.F32`/CTA; `1×` FLOPs/tok) |
| **Prepare Triangular Solve** | `64×64` in **SMEM**, serial over 2 `h_v` heads; **warp 0 runs 2,016 dependent SMEM FMAs** while warps 2–3 stall at `BAR.SYNC` | `16×16` in **registers (`column[16]`)**, parallel across `kHeadWarps=4` warps (`120` FMAs/head, 0 SMEM loop traffic) | Same (`120` FMAs/head in registers) |
| **Q/K Scaling** | Normalized directly to FP16 (`q_norm`, `k_norm`) | Power-of-two exact scaling into FP16 (`p = 2^floor(log2(1/||x||))`); residual norm factor folded into `key_prefix`/`query_prefix`/`suffix` in FP32 | Same exact power-of-two FP16 scaling |
| **Recurrence `DV` Stripe** | `DV = 32` (`128` CTAs = `4` CTAs/`h_v`; `2` waves `72+56` @ 2 CTAs/SM) | `DV = 64` (`64` CTAs = `2` CTAs/`h_v`; `2` waves `36+28` @ 1 CTA/SM) | `DV = 64` (`64` CTAs = `2` CTAs/`h_v`; `2` waves `36+28` @ 1 CTA/SM) |
| **Recurrence Block / Roles** | `128` thr (`4` homogeneous warps; load + compute synchronously) | `288` thr (`8` consumer warps + `1` dedicated producer warp) | `288` thr (`8` consumer warps + `1` dedicated producer warp) |
| **Recurrence SMEM / Regs** | `38,144 B` / **`240` regs** (0 spills) | `51,456 B` / **`130` regs** (0 spills) | `51,456 B` / **`118` regs** (0 spills) |
| **Inter-Chunk Pipeline** | **None (1-stage synchronous)**: `cp.async.wait_group 0` + `4× BAR.SYNC` per chunk | **4-stage `mbarrier` ring buffer** (`SYNCS.EXCH.64` / `PHASECHK.TRYWAIT`), **0 `BAR.SYNC` in loop** | **4-stage `mbarrier` ring buffer**, **0 `BAR.SYNC` in loop** |
| **Tensor Core Precision** | `HMMA.16816.F32` (half-rate on `sm_120`) for all 5 matmuls | Split-FP16 `(high + low*2^-8)`: `HMMA.16816.F32` (high) + `HMMA.16816.F16` (low) + FP32 `SHFL+FFMA` control product | `HMMA.16816.F16` (2× rate, FP32 carry every 2 k16 steps) + `HMMA.1688.F32.TF32` control product |
| **Fused Prepare+Recurrence** | Not implemented | Guarded by `stripes < capacity`; disabled on 36 SMs (`64 >= 36`) | Disabled on 36 SMs (`64 >= 36`) |

---

## 3. SASS Instruction Mix Diff (`cuobjdump -sass`, `sm_120a`)

### Stage 1: Prepare Kernels

| Static SASS Metric | Baseline `gdn_chunk64_wy_prepare_kernel` (`1,520` insts) | Infernix `prepare_kernel<true>` (`1,280` insts) | Hardware Implication |
| :--- | :---: | :---: | :--- |
| `HMMA.16816.F32` | `128` (`8.4%`) | `16` (`1.2%`) | `8×` fewer static MMA ops per CTA; `4×` fewer dynamic Tensor ops (`1.05M` vs `262K`) |
| `LDSM` (`M88.2` + `M88.4`) | `144` (`9.5%`) | `24` (`1.9%`) | `6×` fewer SMEM matrix loads per chunk |
| `LDS` / `STS` | `121` / `47` | `118` / `42` (`43` are `LDS.128`) | Baseline loops `r=1..63, j=0..r-1` over `LDS`/`STS` in SMEM (`22.4M` dynamic LSU insts vs `4.26M`!) |
| `FFMA` / `FMUL` / `FADD` | `72` / `75` / `55` | `136` / `111` / `33` | Infernix fully unrolls `16×16` solve in registers (`10.26M` dynamic FMA vs Baseline `33.90M` = `3.3×` less!) |
| `BAR.SYNC` | **`7`** (`0.5%`) | **`3`** (`0.2%`) | Baseline barriers inside per-`h_v` serial loop stall idle warps (`40.1%` barrier stall) |
| `STG.E.128` | `5` | `15` | Infernix bursts 128-bit coalesced packet writes (`86%` DRAM utilization) |
| `REG` / `STACK` | `96` / `0 B` | `80` / `8 B` | Note: Infernix `prepare_kernel` actually has `8 B` stack; our target keeps strict `0 B` stack / `0` spills |

### Stage 2: Scan / Recurrence Kernels

| Static SASS Metric | Baseline `gdn_chunk64_fused_scan_output_kernel` (`1,432` insts) | Infernix `compensated` (`1,096` insts) | Infernix `fp16acc` (`736` insts) |
| :--- | :---: | :---: | :---: |
| `HMMA.16816.F32` (half-rate) | **`116`** (`8.1%`) | `24` (`2.2%`) | **`0`** |
| `HMMA.16816.F16` (**2× rate**) | **`0`** | `16` (`1.5%`) | **`24`** (`3.3%`) |
| `HMMA.1688.F32.TF32` | `0` | `0` | `4` (`0.5%`) |
| `FFMA` | `84` (`5.9%`) | `180` (`16.4%`, FP32 ctrl matmul) | `36` (`4.9%`, FP32 carry only) |
| `SHFL.IDX` | `0` | `64` (`5.8%`, FP32 ctrl gather) | `0` |
| `MOVM.16.MT88` (`movmatrix`) | `40` (`2.8%`) | `36` (`3.3%`) | `26` (`3.5%`) |
| `LDSM` (`M88.4` + `MT88.4`) | `116` (`8.1%`) | `24` (`2.2%`) | `24` (`3.3%`) |
| `LDGSTS.E.BYPASS.128` | `26` (`1.8%`) | `25` (`2.3%`) | `25` (`3.4%`) |
| `BAR.SYNC` vs `SYNCS` (`mbarrier`) | **`4` `BAR.SYNC`**, `0` `SYNCS` | **`1` `BAR.SYNC`**, **`13` `SYNCS`** | **`1` `BAR.SYNC`**, **`13` `SYNCS`** |
| `REG` / `STACK` | **`240`** / `0 B` | **`130`** / `0 B` | **`118`** / `0 B` |

---

## 4. NCU Hardware Counter Diff (`T = 8192`, RTX 5060 Ti `sm_120a`)

*Note: Duration & DRAM bytes measured with `--clock-control none` (boost clocks matching wall-clock Cold-L2 Graph); pipe active %, occupancy, and stall breakdown measured under default NCU deterministic replay.*

### Stage 1: Prepare Kernels

| NCU Metric | Baseline `wy_prepare` (`BT=64`) | Infernix `prepare` (`BT=16`) | Ratio / Diagnosis |
| :--- | :---: | :---: | :--- |
| **Duration (Boost / Locked)** | **`2,525.9 µs`** / `5,304.3 µs` | **`417.8 µs`** / `423.5 µs` | **6.05× slower** (12.5× at locked base clocks) |
| **DRAM Traffic (Read + Write)** | **`218.3 MB`** (`81.7 R + 136.7 W`) | **`158.9 MB`** (`69.2 R + 89.7 W`) | Baseline writes `136.7 MB` vs `89.7 MB` (+52%) |
| **L2 Traffic (`lts__t_bytes`)** | `236.7 MB` (hit `4.53%`) | `184.4 MB` (hit `5.55%`) | Streaming write-mostly stage |
| **DRAM Throughput % Peak** | **`16.07%`** | **`86.03%`** | Infernix saturates GDDR7; baseline is stall-bound |
| **Active Warps % (Occupancy)** | **`8.34%`** (4 warps/SM) | **`48.90%`** (24 warps/SM) | **5.86× occupancy collapse** from 67 KB SMEM |
| **Dynamic Insts (FMA / LSU / TC)** | `33.90M` / `22.43M` / `1.05M` | `10.26M` / `4.26M` / `262K` | `3.3×` FMA, `5.3×` LSU, `4.0×` TC bloat |
| **Top Warp Stalls** | Barrier `40.09%`, Wait `21.38%`, LongSB `12.41%` | Barrier `49.31%`, LongSB `29.19%`, Wait `7.05%` | Baseline stalls on 1-warp serial `64×64` solve |

### Stage 2: Scan / Recurrence Kernels

| NCU Metric | Baseline `fused_scan` (`BT=64, DV=32`) | Infernix `compensated` (`BT=16, DV=64`) | Infernix `fp16acc` (`BT=16, DV=64`) |
| :--- | :---: | :---: | :---: |
| **Duration (Boost / Locked)** | **`1,039.6 µs`** / `1,202.0 µs` | **`1,194.1 µs`** / `1,310.4 µs` | **`690.5 µs`** / `770.8 µs` |
| **DRAM Traffic (Read + Write)** | **`265.3 MB`** (`204.7 R + 60.5 W`) | **`233.4 MB`** (`174.1 R + 59.3 W`) | **`233.8 MB`** (`174.3 R + 59.5 W`) |
| **L2 Traffic (`lts__t_bytes`)** | **`987.5 MB`** (hit `76.94%`) | **`548.4 MB`** (hit `64.25%`) | **`548.0 MB`** (hit `64.74%`) |
| **DRAM Throughput % Peak** | `50.37%` | `43.03%` | **`71.13%`** |
| **Tensor Pipe Cycles Active %** | `66.66%` (half-rate `F32`) | `64.21%` (mixed `F32`+`F16`) | `57.26%` (**2× rate `F16`**) |
| **FMA Pipe Cycles Active %** | `5.21%` | `26.91%` (`101.8M` insts) | `18.83%` (`41.3M` insts) |
| **SM Throughput % Peak** | `61.19%` | `72.47%` | `56.02%` (approaching DRAM wall) |
| **Active Warps % (Occupancy)** | `14.79%` (`240` regs) | `18.65%` (`130` regs) | `18.66%` (`118` regs) |
| **Stall: Long Scoreboard** | **`28.63%`** (NO pipelining!) | **`2.86%`** (4-stage ring!) | **`4.93%`** (4-stage ring!) |
| **Stall: Math Pipe Throttle** | **`27.85%`** (half-rate `HMMA.F32`) | `14.44%` | **`7.11%`** (2× rate `HMMA.F16`) |
| **Stall: Barrier** | `3.85%` (`4× BAR.SYNC`/chunk) | **`0.01%`** | **`0.02%`** |
| **Stall: Wait / ShortSB / MIO** | `17.90%` / `3.45%` / `3.95%` | `19.12%` / `10.09%` / `12.28%` | `25.55%` / `13.93%` / `10.62%` |

### Theoretical Minimum DRAM Traffic Analysis (`T = 8192, Hk = 16, Hv = 32, D = 128`)

- **Logical Problem I/O Floor (Zero Workspace)**:
  - Read `Q` (`32 MiB`) + `K` (`32 MiB`) + `V` (`64 MiB`) + `g` (`1 MiB`) + `beta` (`1 MiB`) + `S_in` (`2 MiB`, optional) = **`130 MiB`** (`136.3 MB`)
  - Write `O` (`64 MiB`) + `S_out` (`2 MiB`) = **`66 MiB`** (`69.2 MB`)
  - **Absolute Minimum Total DRAM = `196 MiB` (`205.5 MB`) -> at `382.94 GB/s` D2D ceiling = `537 µs`!**
- **Why Both Baseline (`483.6 MB`) and Infernix (`395.0 MB`) Pay `~2×` Extra DRAM**:
  - Splitting into 2 kernels forces `Prepare` to materialize `QkChunk` (`64 MiB`) + `ControlChunk` (`36–64 MiB`) to DRAM and `Recurrence` to read them all back from DRAM (`+190 to +280 MB` unnecessary DRAM traffic!).

---

## 5. Exact 3 Structural Paradigm Changes to Smash `3.571 ms` -> Beat Infernix (`1.563 ms` & `1.096 ms`!)

Guided strictly by the SASS + NCU coordinates above, closing — and **surpassing** — Infernix requires **3 surgical paradigm shifts**:

1. **Paradigm Shift #1 — Shrink Chunk Size `BT = 64 -> BT = 16` + Register-Resident Triangular Solve**:
   - Cuts Gram matrix Tensor Core FLOPs by **`4×`**, cuts triangular solve FLOPs/token by **`16×`** (`120` register FMAs vs `2,016` SMEM FMAs), cuts control-matrix size by `4×` per token, and collapses Recurrence live register pressure from `240` regs down to `~128–152` regs (`0 B stack / 0 spills`).
   - Uses exact power-of-two FP16 scaling for `Q/K` rows (exact for BF16 mantissas!) so residual normalization factors fold into FP32 `key_prefix`/`query_prefix`/`suffix` without FP16 underflow/precision loss.

2. **Paradigm Shift #2 — Single-Kernel Zero-Workspace In-CTA Producer-Consumer Fusion (`DV = 128`, `32 CTAs` = 1 Wave on 36 SMs!)**:
   - **Eliminates Infernix's `2`-kernel workspace round-trip (`~200 MB` DRAM saved!) AND Infernix's `2`-wave tail on 36 SMs (`64 CTAs = 36 + 28` -> `32 CTAs = 1 single wave`!)**.
   - Launch **1 single kernel** with `Grid = H_v = 32` CTAs (`DV = 128`, 1 CTA per value head!), **`12` warps/CTA (`384` threads)**:
     - **4 Producer Warps** (warps `8..11`, synced privately via named `bar.sync 1, 128`): continuously stream `Q, K, V, g, beta` into a **4-stage `mbarrier` SMEM ring buffer**, compute L2-norm + power-of-two FP16 swizzled `Q/K` + `KK/QK` (`8 HMMA.F32`/warp) + register-resident `16×16` WY solve (`solve`, `mqk`) **entirely in SMEM**, and arrive on `sm.full[slot]`.
     - **8 Consumer Warps** (warps `0..7`): each warp owns **`16` V-columns (`2` N-tiles of 8) × `128` K-rows** (`state[8][2][4]` = 64 FP32 regs), sharing every `LDSM` of `Q, K, solve, mqk` across **2 N-tiles (`2×` SMEM reuse!)**, with **0 `BAR.SYNC`** inside the 512-chunk loop!
     - Because all `32` value heads execute in lockstep across 32 of 36 SMs, sibling heads (`h_v = 2*h_k` and `2*h_k + 1`) hit **L2 cache** on `Q` and `K` (`64 MB` DRAM read once instead of twice), driving total DRAM traffic down to **`~205 MB` (`~1.0×` theoretical minimum!)** and **0 bytes of workspace allocation**!

3. **Paradigm Shift #3 — `sm_120` 2×-Rate `HMMA.16816.F16` Partial-Carry Tensor Pipeline + Precision-Preserving FP32 Control/State**:
   - Replace half-rate `HMMA.16816.F32` on the `128`-deep key contractions (`K @ S^T`, `Q @ S^T`, `K^T @ delta`) with **`sm_120` 2×-rate `HMMA.16816.F16` (`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`)** with FP32 carry every 2 `k16` steps (`kFp16Carry = 2`) — slashing `stalled_math_pipe_throttle` by `4×` while keeping master state `S` in FP32 and `solve`/`mqk` contractions in TF32 `HMMA.1688.F32.TF32` (or exact FP32 FMA) so `cosine >= 0.99999` is preserved across `T = 300, 1000, 2048, 8192`.
   - *(We will benchmark both `F16-carry` and `F32-acc` modes on the 5060 Ti and verify both accuracy and NCU counters before finalizing.)*

---

## 6. Closed-Loop Breakthrough Validation (`gdn_prefill_wb`, RTX 5060 Ti `sm_120a`)

Implementing the 3 structural shifts above (plus a second white-box NCU iteration on `gdn_prefill_wb` itself!) produced a **4.34× speedup over our `3.3` baseline**, beating both **Infernix `compensated` (`1.563 ms`) by `1.91×`** and **Infernix `fp16acc` (`1.096 ms`) by `1.34×`**, with **0 bytes of workspace**, **0 bytes stack frame**, **0 spills**, and **zero third-party libraries** (`libcudart` only):

### Iterative White-Box Progression (`T = 8192`, `H_k = 16, H_v = 32, D = 128`, Cold-L2 CUDA Graph)

| Version / Implementation | Launch Nodes | Workspace | Cold-L2 Median (`8K`) | Throughput (`8K`) | Speedup vs `3.3` | DRAM Traffic (NCU) | L2 Traffic (NCU) | Regs / Stack / Spills | Key NCU Bottleneck Eliminated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline `3.3` (`BT=64, DV=32`)** | 2 | 129.00 MiB | **3.546 ms** | 2.310 Mtok/s | 1.00× | 483.6 MB | 1,224.2 MB | 96 & 240 / 0 B / 0 | `2.53 ms` BT=64 prepare; 28.6% longSB; 988 MB scan L2 |
| **Infernix `compensated` (`BT=16, DV=64`)** | 2 | 100.03 MiB | **1.571 ms** (`min 1.562`) | 5.214 Mtok/s | 2.26× | 392.3 MB | 732.8 MB | 80 & 130 / 8 & 0 B / 0 | Reference champion (2 waves on 36 SMs + 100 MiB WS) |
| **Infernix `fp16acc` (`BT=16, DV=64`)** | 2 | 100.03 MiB | **1.096 ms** (`min 1.089`) | 7.474 Mtok/s | 3.24× | 395.0 MB | 733.7 MB | 80 & 118 / 8 & 0 B / 0 | 2×-rate `HMMA.F16`, still 2 launches + 2 waves + 100 MiB WS |
| **`gdn_prefill_wb` v1 (4-stage, sync Q/K LDG)** | **1** | **0 B** | **1.182 ms** (`min 1.176`) | 6.933 Mtok/s | 3.00× | **206.3 MB** | **291.8 MB** | 161 / **0 B / 0** | Hit 100.4% DRAM floor; NCU exposed `30.5%` sleep + `12.2%` longSB |
| **`gdn_prefill_wb` v2 (3-stage Async Fetch + 5-ring)** | **1** | **0 B** | **0.862 ms** (`min 0.859`) | 9.502 Mtok/s | 4.11× | **197.0 MB** | **288.4 MB** | 168 / **0 B / 0** | Decoupled Warp-8 pure `cp.async` Fetcher + Warps 9–10 in-SMEM Prep; longSB `12.2% -> 3.3%`, barrier `10.7% -> 2.9%`; SASS exposed `144 FMNMX` |
| **`gdn_prefill_wb` v3 (`F2FP.SATFINITE`, Final)** | **1** | **0 B** | **0.817 ms** (`min 0.815`) | **10.025 Mtok/s** | **4.34×** | **202.7 MB** | **289.9 MB** | 168 / **0 B / 0** | Replaced 144 `FMNMX` with single-inst `cvt.rn.satfinite.f16x2.f32`; breaks **10 Mtok/s**! |

### Final Precision & Sequence Length Matrix (`gdn_prefill_wb` v3, `0 B` Workspace, `0 B` Stack, `0` Spills)

- **`T = 2048` Cold-L2 Graph**:
  - `3.3` Baseline: `0.935 ms` (`2.191 Mtok/s`)
  - **`WB-F16Carry-TF32` (default)**: **`0.213 ms`** (`min 0.211 ms`, **`9.612 Mtok/s`**, **`4.39×`** vs `3.3`, **`1.76×`** vs Infernix `compensated` `0.376 ms`, **`1.19×`** vs Infernix `fp16acc` `0.253 ms`)
  - `WB-F32Acc-TF32`: `0.219 ms` (`9.346 Mtok/s`, `4.27×`)
  - `WB-F32Acc-ExactF32`: `0.256 ms` (`8.000 Mtok/s`, `3.65×`)
- **`T = 8192` Cold-L2 Graph**:
  - **`WB-F16Carry-TF32` (default)**: **`0.817 ms`** (`min 0.815 ms`, **`10.025 Mtok/s`**, **`4.34×`** vs `3.3`, **`1.91×`** vs Infernix `1.563 ms`)
  - `WB-F32Acc-TF32`: `0.838 ms` (`9.780 Mtok/s`, `4.23×`)
  - `WB-F32Acc-ExactF32`: `0.975 ms` (`8.403 Mtok/s`, `3.64×`, `State cos = 1.0000000`, `max = 0.000067`)
- **Strict Accuracy Gate (`cosine >= 0.99999` on BOTH `O` and `S`)**:
  - `T = 1`, `T = 17`, `T = 300` (tail + non-zero `init_state` + in-place `S` alias), `T = 1000` (tail + `init_state`), `T = 2048` vs exact CPU FP64, and `T = 8192` vs exact GPU FP32 recurrent: **ALL PASS** (`Out cos = 0.9999972–0.9999986`, `max_abs_err <= 0.000244`; `State cos = 0.9999999–1.0000000`, `max_abs_err <= 0.000279`).
