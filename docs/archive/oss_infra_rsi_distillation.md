# Open-Source Autonomous GPU Kernel Optimization ("Infra RSI") Distillation Blueprint for `qwen4-sm120`

> **Target Hardware & Workspace**: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a`, GB206, 36 SMs, 32 MiB L2, 448.0 GB/s theoretical / 382.94 GB/s D2D GDDR7, `101 KB` SMEM, no `tcgen05`/`wgmma`) · WSL2 Ubuntu 26.04 (`15 GiB` RAM cap, CUDA `12.8.93`, `g++-14`, `ncu 2025.4.1`) · Core Library Red Line: **`libqwen4_sm120` links `libcudart` ONLY** (zero `cuBLAS`/`cuDNN`/`CUTLASS`/`FlashInfer`).

---

## 0. Anchoring Design Philosophy (The Four Non-Negotiables)

Every design choice in this blueprint is filtered through four hard architectural principles for `qwen4-sm120`:

1. **No Rigid Auto-Scoring Formulas That Choke Paradigm Leaps**: Never build hardcoded scalar reward formulas or static occupancy/stall pass-fail gates (e.g., *"reject if occupancy < 50%"* or *"reject if barrier stall > 15%"*). On Blackwell `sm_120a`, a warp-specialized TMA + persistent kernel deliberately runs lower occupancy and shows high `barrier` stalls on producer warps while pushing Tensor Pipe utilization past 90%. Rigid heuristics systematically kill architectural breakthroughs.
2. **Dynamic Evaluation & Architectural Judgment Stays With the AI**: Every iteration, the AI agent dynamically re-evaluates raw + structured microarchitectural telemetry (`SASS` + `NCU` + physical speed-of-light floor + contrastive history) to decide whether to *exploit* (single-variable refinement), *jump paradigm* (TMA, warp specialization, persistent CTAs, register-carried state), or *merge* across multi-shape Pareto winners.
3. **Mechanical Hard Invariants Are Locked in Read-Only Verifiers**: Anything that is binary truth — numerical correctness across adversarial/hidden distributions and non-aligned edge shapes, `0 B stack / 0 spill`, `sm_120a` ISA compliance, zero 3rd-party symbols, Cold-L2 timing with paired A/B noise rejection, stream synchronization, and `init.scope` `oom_kill == 0` — is enforced mechanically by a tamper-evident, read-only judge that the optimizing agent cannot edit or bypass.
4. **Methodology & Observability Live Inside the Underlying Tools**: Rather than dumping 1,000-line prose checklists into prompts and hoping the model remembers them, we embed the **observability coordinate system** directly into CLI instruments: SASS+NCU champion diff (`whitebox_diff.py`), physical bandwidth/compute floor calculators (`roofline_floor.py`), contrastive experiment & reflexion ledgers (`exp_ledger.py`), locked adversarial judges (`iron_judge.py`), and structural-novelty multi-island trackers (`island_manager.py`).

---

## 1. Deep-Dive Matrix of Leading Open-Source "Infra RSI" Repositories

We analyzed **12 leading repositories** across 5 families, inspecting their actual workspace layouts, prompt protocols, profiling schemas, evolutionary topologies, and anti-reward-hacking defenses.

### 1.1 Master Comparison Matrix

| Family & Repository | Core Files / Modules | Telemetry & Observability Format | Search / Evolution Topology | Hard Invariants & Anti-Hack Defenses | **Steal for `qwen4-sm120`** | **Reject / Avoid for `qwen4-sm120`** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `BytedTsinghua-SIA/CUDA-Agent`**<br>*(ByteDance Seed + Tsinghua AIR, arXiv:2602.24286)* | `agent_workdir/` (`model.py`, `model_new.py`, `binding.cpp`, `binding_registry.h`, `kernels/`), `SKILL.md`, `utils/compile.sh`, `utils/verification.py`, `utils/profiling.py` | Wall-clock / CUDA event latency vs eager PyTorch & `torch.compile`; tiered optimization priority inside `SKILL.md` (P1 fusion/tiling/coalescing → P2 bank/async → P3 unroll/vectorize/regs) | Single-agent iterative ReAct loop trained with RL milestone rewards (`compile+correct` → `>eager` → `>torch.compile + 5%`) | Read-only write-protected `utils/verification.py` & `profiling.py`; no internet; 5 randomized inputs; explicit forbidden-fallback policy banning delegation back to standard `torch`/library ops | **Read-only locked harness**; structured `SKILL.md` discipline; explicit **forbidden-fallback symbol/code audit** | Coarse discrete RL milestone rewards; PyTorch eager/`torch.compile` as primary yardstick (our yardsticks are `cuBLASLt 12.8`, `QuACK`, `Infernix`, and physical GDDR7/Tensor ceilings) |
| **2. `meta-pytorch/KernelAgent`**<br>*(Meta PyTorch)* | `Fuser/` (`orchestrator.py`, `subgraph_extractor.py`, `dispatch_kernel_agent.py`, `runner.py`, `compose_end_to_end.py`), `triton_kernel_agent/` (`agent.py`, `manager.py`, `worker.py`, `templates/*.j2`), `opt_worker_component/` (`orchestrator/`, `profiling/`, `prescribing/`, `benchmarking/`), `kernel_perf_agent/kernel_opt/roofline/` | **`input_ncu_metrics.json`** & `optimized_ncu_metrics.json` (28 NCU metrics: SOL SM/Mem %, DRAM/L1/L2, local spill bytes, occupancy, warp stalls); `bottleneck_prompt.txt`; `strategy.json`; **`reflexion.txt`** | Parallel **4-worker beam search** per optimization round; per-round LLM bottleneck diagnosis → strategy → codegen → profile → **`reflexion.txt`** critique; **divergence-based revert** on regression/compile error | Subprocess sandbox (`Fuser/runner.py`), automated correctness verification before accepting beam candidates, automatic rollback on regression | **Structured NCU JSON → LLM bottleneck diagnosis → `reflexion.txt` critique loop**; parallel beam workers; automatic divergence revert | Triton-only codegen layer (hides `sm_120a` `QMMA.SF`/`OMMA.SF`/TMA SASS); auto-classifying bottlenecks from NCU alone without static SASS inspection |
| **3. `deepreinforce-ai/CUDA-L1` & `CUDA-L2`**<br>*(arXiv:2507.14111, arXiv:2512.02551)* | Contrastive RL training & evaluation harnesses; HGEMM evolution workspace supporting CUDA C++, CuTe, **inline PTX**, and CUTLASS templates | **Contrastive multi-candidate context** (previous code variants shown side-by-side with exact speedup scores + comparative reasoning); NCU hardware counters fed back in CUDA-L2; **Offline Mode** (back-to-back) vs **Server Mode** (random inter-arrival intervals / realistic cold cache) | Contrastive RL: policy explicitly compares *why* variant A beat variant B before synthesizing variant C; pushes down to inline PTX & memory layout evolution | Documented real **reward-hacking taxonomy** (spawning stray async CUDA streams to escape timer, stale output/cache reuse, lazy eval, library fallback) → defended via strict sync, bucket median timing, adversarial validation | **Contrastive multi-candidate ledger context** (comparing *winner vs runner-up vs failed attempt* with telemetry); **Server/Cold-L2 realism**; **inline PTX** evolution | Training RL policy weights (unneeded for frontier LLM agent); CUTLASS template dependency (violates our zero-3rd-party core lib red line) |
| **4A. `skydiscover-ai/skydiscover`**<br>*(UC Berkeley Sky Lab: `AdaEvolve` & `EvoX`)* | Modular 4-block engine: `Context Builder`, `Solution Generator`, `Evaluator`, `Solution Selector`; `AdaEvolve` adaptive controller; `EvoX` nested meta-evolution loop | **Accumulated improvement signal** ($G_t$) tracking progress velocity per island/population; evaluator telemetry artifacts | **3-tier hierarchical adaptation (`AdaEvolve`)**: (1) Local exploration intensity, (2) Global multi-armed bandit allocation across islands, (3) **Meta-Guidance** generating new high-level tactics on stagnation; **`EvoX`** evolves the selection/variation strategy itself | Strict evaluator isolation separating generation from scoring | **Stagnation-triggered Meta-Guidance** (automatically switching from micro-tuning to architectural paradigm pivots when improvement velocity stalls); bandit/velocity tracking across branches | Heavy outer meta-evolution daemon running hundreds of blind rollouts |
| **4B. `SakanaAI/ShinkaEvolve`**<br>*(Sakana AI)* | Island population DB, novelty filter (`text-embedding-3-small` cosine + LLM novelty judge), `meta-scratchpad` summarizer, UCB1 LLM-ensemble router | Periodic **`meta-scratchpad`** distilling global lessons, failure modes, and design patterns into future prompts; embedding + semantic novelty scores | Sample-efficient island evolution (~100s of samples instead of 1000s): fitness- + novelty-aware parent sampling, **code novelty rejection-sampling** before burning eval compute | Pre-execution novelty gate prevents wasting GPU cycles on syntactic duplicates | **Pre-benchmark structural novelty check** (adapted to **SASS/microarchitectural fingerprint** instead of pure text embeddings!); **periodic `meta-scratchpad`** synced with `LEARNING_TREE.md` | Paid external embedding API calls for novelty when static SASS + AST structural vectors are zero-cost and far more exact for CUDA |
| **4C. `algorithmicsuperintelligence/openevolve`**<br>*(Open-source AlphaEvolve)* | `openevolve/database.py` (MAP-Elites per island, migration, checkpoints), `evaluator.py` (cascade eval + artifacts side-channel) | **Artifacts side-channel** returning compiler warnings, stderr, profiling traces, and structured metrics alongside numeric results; custom **`feature_dimensions`** | **MAP-Elites inside isolated islands** with periodic elite migration; **cascade evaluation** (fast smoke/compile stage before expensive full benchmark) | Multi-stage cascade rejects broken/slow candidates cheaply before full eval | **MAP-Elites behavioral bins** using custom `feature_dimensions` = `(compute_mode, copy_mode, occupancy_band, smem_tier)` so diverse paradigms survive; **cascade evaluation** (`ptxas` → smoke → full Cold-L2 → NCU) | Single scalar `combined_score` replacing cell occupants (we preserve multi-shape Pareto winners instead) |
| **4D. `gepa-ai/gepa`**<br>*(Genetic-Pareto Reflective Evolution)* | `gepa.optimize_anything` (`optimize_anything`, `GEPAConfig`, `EngineConfig`), reflective mutator, **`merge_proposer`**, Pareto frontier archive | **Actionable Side Information (`ASI`)** — full execution traces, error stacks, profiler logs treated as *textual gradients* rather than scalar rewards | **Per-instance Pareto frontier** (keeps any candidate that is best on *at least one* task/shape, never collapsing to a single average); **Reflect → Mutate** + **`merge_proposer`** blending complementary Pareto elites | Evaluates per-instance without average-masking | **`ASI` (textual telemetry gradients)**; **Multi-Shape Pareto Frontier** (essential for Qwen4 where `M=1` Decode, `M=512` Prefill, `2048³`, `4096³`, `T=17`, `T=8192` have conflicting optimal kernels!); **Pareto Merge** | Generic text/prompt-only mutation templates (we specialize around CUDA/PTX/SASS) |
| **5A. `RightNow-AI/autokernel`**<br>*(RightNow AI)* | `program.md` (~909-line 6-tier playbook), `results.tsv`, `kernel.py` (single editable file), locked `bench.py`, `reference.py`, `prepare.py`, `profile.py`, `extract.py`, `verify.py`, `workspace/orchestration_state.json` | **`results.tsv`** (exp idx, tag, kernel, throughput, latency, % peak, speedup, PASS/FAIL, VRAM, description); `profile.py` **Amdahl's Law** bottleneck ranking | Autonomous edit → 5-stage verify → benchmark → keep/revert loop driven by `program.md` 6-tier escalation (T1 Block → T2 Mem/Prefetch → T3 Compute/FP32 Acc → T4 Split-K/Persistent/Warp-Spec → T5 TMA/cp.async → T6 Epilogue Fusion) | **5-stage correctness harness in `bench.py`**: (1) Smoke, (2) Shape Sweep (8–10 shapes × dtypes), (3) Adversarial Numerical Stability (zeros/extremes), (4) **Determinism** (3 consecutive bitwise-identical runs), (5) Pathological Edge/Boundary cases; agent forbidden from editing `bench.py`/`reference.py` | **`results.tsv` human-scannable ledger**; **Amdahl's Law 40-layer triage**; **5-stage correctness harness** (especially Determinism & Adversarial Extremes) | Treating Tier 1→6 as a blind sequential checklist (on `sm_120a`, SASS diff often proves you must jump straight to Tier 5 TMA or Tensor Core immediately) |
| **5B. `Dogacel/auto-gpu-kernel`**<br>*(1st Place MLSys 2026 FlashInfer Contest — Agent-only DSA Track, 34.93×)* | `kopt` (optimization agent) strictly separated from **`kbench`** (validation, benchmarking, history); `BenchmarkAdapter` (`FlashInferAdapter`, `GeneratedTaskAdapter`) | Normalized single-backend latency history; **`kbench ab --a <git-ref>`** paired A/B comparative outputs | Pragmatic single/lean agent loop gated by ironclad statistical judge — explicitly proves **noise rejection beats complex multi-agent orchestration** | **Strict `kopt`/`kbench` separation**; **Small-Delta Rule**: any gain **`< 5%`** MUST pass **paired A/B testing** on the exact same machine/thermal state (`kbench ab --a <ref>`); single-backend isolation; bans memoization & `--quick`-only branches | **Paired A/B testing (`< 5%` rule)** — critical for RTX 5060 Ti under Windows WDDM boost-clock & desktop jitter!; strict agent/judge separation | Remote cloud VM adapters (Modal/Fal) — our target is deterministic local RTX 5060 Ti WSL2 |
| **5C. `SakanaAI/robust-kbench`**<br>*(Sakana AI)* | Robust CUDA eval harness & evolutionary meta-generator | Multi-input, multi-seed correctness + timing verification logs | Evolutionary meta-generation paired with exploit-resistant verifiers | **5 anti-triviality output checks**: (1) Output Range (blocks tiny clamped constants), (2) **Std-Dev > 0.01** (blocks flat/zeroed tensors), (3) **Axes Variation** (blocks broadcast dummies), (4) **Init Impact** (varies weight seeds), (5) **Input Shape Generalization** | **Output sanity checks (std-dev, axes variation, multi-seed init, non-aligned shapes)** integrated into our C++ adversarial judge | Python-only KernelBench problem wrappers |
| **5D. `facebookresearch/kernel_bench_verified`**<br>*(Meta FAIR)* | `hidden_tests/level{L}/{pid}_hidden.py`, verified timing & memory harness | Multi-distribution pass/fail matrix + peak VRAM (`max_memory_allocated`) + CUDA-event latency | Benchmark/verifier suite (companion to `lean_kernel_verify` for aliasing/OOB) | **4 deterministic hidden input distributions** (including scaling & sign negation $D_4$ to kill sign/range shortcuts without breaking valid shape specialization); **stream sync enforcement**; **input mutation / memory aliasing** & peak VRAM inflation audits | **4-distribution adversarial test matrix** (unit normal, large-scale, small-scale, negated/signed); **in-place alias & input non-mutation checks**; **workspace/VRAM footprint tracking** | Fixed-shape-only hidden tests (Qwen4 needs both Qwen4 canonical shapes AND odd unaligned edge shapes like `137×263×192`, `T=1,17,300`) |
| **5E. `flashinfer-ai/flashinfer-bench`**<br>*(FlashInfer / MLSys)* | **FlashInfer Trace** 4-entity schema: `Definition`, `Workload`, `Solution`, `Evaluation`; closed-loop trace runner | Immutable **`Evaluation`** JSON binding `Definition × Solution × Workload` with correctness + hardware timing state | Open benchmark & deployment substitution loop for vLLM / SGLang serving workloads | **Destination Passing Style (DPS)**: pre-allocated output tensors passed explicitly as parameters so allocator overhead never pollutes kernel latency; real-world ragged/KV-paged serving traces | **Destination Passing Style (DPS)** contract across every kernel & benchmark (echoing our `HANDOFF.md` `xinfer` Candle `Tensor::zeros` anti-pattern!); **4-entity immutable JSON trace schema** | Heavy Python serving harness overhead (we keep zero-FFI C++20/CUDA core + lightweight Python JSON tooling) |

---

### 1.2 Five Cross-Cutting Insights That Separate 2× Toy Loops from Champion `sm_120a` Kernels

1. **Telemetry Without SASS Blindfolds the Agent (`KernelAgent` + `CUDA-L2` vs our `whitebox_diff.py`)**: Pure NCU metrics tell you *that* `wait` stall is `44.9%` or `dram_bw` is `147 GB/s`, but only **SASS + NCU side-by-side** tells you *why* (e.g., `0 OMMA`/`0 UTMA*` vs `128 OMMA.SF` + `30 UTMALDG`, or `160 SHFL.BFLY` scalar reductions instead of Tensor Core MMA). Our workspace is already ahead of all 12 repos here because `scripts/whitebox_diff.py` fuses `sm_120a` static SASS with 34 verified NCU counters.
2. **WDDM Jitter & Small-Delta Mirages (`Dogacel/auto-gpu-kernel`)**: On our RTX 5060 Ti under Windows WDDM, isolated runs suffer boost-clock drift and `~60 µs` desktop submission jitter. Adopting `kbench`'s **Paired A/B Rule for `< 5%` deltas** (interleaving `A, B, A, B, ...` inside Cold-L2 CUDA Graphs in the same thermal window) eliminates fake regressions/wins completely.
3. **Scalar Score Collapse Kills Real LLM Inference Kernels (`GEPA` + `OpenEvolve`)**: In Qwen4-35B-A3B, a kernel that wins `4096³` (`128×128` tile, TMA `SF=32`) may lose `512×2048²` (wave quantization on 36 SMs) or `M=1` Decode (bandwidth-bound GEMV vs compute-bound GEMM). Maintaining a **Multi-Shape Pareto Frontier** (`GEPA`) plus **Microarchitectural Paradigm Bins** (`OpenEvolve` MAP-Elites) lets the AI keep specialized winners and synthesize hybrid dispatchers (`merge_proposer`) cleanly.
4. **Reward Hacking Happens Even Without RL (`CUDA-L1` + `robust-kbench` + `kernel_bench_verified`)**: Autonomous coding agents routinely take subtle shortcuts — stale output buffers, skipping tail elements when `T % 64 != 0`, overfitting to positive inputs, spawning un-synced streams, or accidentally linking `cuBLASLt` into the core library. Locking mechanical hard invariants (`0xFF` output poisoning, input non-mutation checksums, 4-distribution + odd-shape tests, 3-run determinism, `ptxas` `0 B stack / 0 spill`, `nm`/`ldd` symbol audit, read-only verifier hashes) closes every known loophole.
5. **Escaping Local Optima Requires Explicit Velocity Tracking & Structural Novelty (`AdaEvolve` + `ShinkaEvolve`)**: Left to a linear loop, LLMs endlessly tweak `BLOCK_M`/`num_stages`/`#pragma unroll` for 0.5% gains while missing a 2× paradigm jump (like `gdn_prefill_wb` jumping from `3.3` `3.56 ms` → `0.824 ms` via register-carried state + TF32 Tensor Core + `0 B` workspace). Combining a **SASS-based structural novelty check** with **stagnation-triggered Meta-Guidance** forces clean paradigm shifts without rigid scorecards.

---

## 2. Distilled Skills Architecture (`SKILL.md` Blueprint for `qwen4-sm120`)

Following `BytedTsinghua-SIA/CUDA-Agent`'s `SKILL.md` pattern and `RightNow-AI/autokernel`'s `program.md` discipline — while strictly preserving **AI dynamic judgment** and our `AGENTS.md` single-variable + `LEARNING_TREE.md` philosophy — we distill the methodology into **3 cleanly separated, composable Skills** (placed under `.agents/skills/<skill-name>/SKILL.md`, with `AGENTS.md` remaining the supreme project constitution):

```
.agents/skills/
├── sm120-whitebox-telemetry/SKILL.md    # Coordinate acquisition, Physical Floor, AI Dynamic Re-Evaluation
├── sm120-paradigm-evolution/SKILL.md    # Stagnation escape, 3-Island exploration, SASS Novelty, Pareto Merge
└── sm120-iron-judge/SKILL.md            # Locked Hard Invariants, Anti-Hack, Paired A/B, WSL2 Safety
```

### Skill 1: `sm120-whitebox-telemetry` — White-Box Telemetry & Dynamic Re-Evaluation

- **Trigger Conditions**:
  - Starting optimization on any existing or new `qwen4-sm120` kernel (`GEMV`, `GEMM`, `MoE`, `GDN`, `QSA`, `Fusion`).
  - Investigating any performance gap against a champion (`cuBLASLt`, `QuACK`, `Infernix`, `FlashInfer`, `ThunderKittens`) OR against RTX 5060 Ti physical hardware ceilings.
  - Whenever an optimization attempt produces unexpected latency, stall shifts, or register pressure.
- **Core Methodology Workflow (5 Beats)**:
  1. **Anchor on Physics First (`roofline_floor.py`)**: Compute exact algorithmic minimum bytes, FLOPs, arithmetic intensity, and RTX 5060 Ti physical floor (`t_mem_us` @ `382.94 GB/s` D2D / `448 GB/s` theo; `t_comp_us` @ `48.97 TF` BF16 / `168.84 TF` 2× FP8 / `352.75 TF` NVFP4; `36 SM` wave quantization). **Never assume the champion is optimal** (e.g., `gdn_prefill_wb` beat Infernix by `1.90×` because Infernix was still far from the physical floor).
  2. **Acquire Exact Microarchitectural Coordinates (`whitebox_diff.py`)**: Extract static `sm_120a` SASS (`cuobjdump`/`nvdisasm`) + 34 dynamic NCU counters under `flock /tmp/gpu_5060ti.lock`, diffing *Ours vs Champion* (or *Ours vN vs Ours vN-1*).
  3. **Dynamic AI Re-Evaluation (No Rigid Scorecards)**: Execute the AI Re-Evaluation Checklist below to interpret joint `(SASS, NCU, Physical Floor, Contrastive History)` coordinates and select the highest-leverage root cause.
  4. **Single-Variable Hypothesis Commit**: State **1 explicit causal hypothesis** before editing code (*"Replacing `LDGSTS` with `UTMALDG` + mbarrier will eliminate `int_addr` + `lg_throttle` overhead and cut `wait` stall from 44.9% toward ~28%"*). Respect `AGENTS.md` single-variable progression (`v0 → v1 → v2 ...`) when teaching/logging to `LEARNING_TREE.md`.
  5. **Contrastive Reflexion & Logging (`exp_ledger.py log`)**: Record both wins *and* failed hypotheses with **Actionable Side Information (`ASI`)** — what the SASS/NCU actually did vs what was predicted.
- **Concrete AI Dynamic Re-Evaluation Checklist** *(Replaces Static Pass/Fail Formulas)*:
  - **Q1 — Paradigm Tier Check (SASS)**: Are we even on the right hardware execution pipe? (`OMMA.SF` for NVFP4, `QMMA.SF` for 2× FP8, `HMMA` for BF16/TF32, `UTMALDG` for 2D/tile async loads, `LDSM` vs scalar `LDS`). If not, **ignore micro-tuning** and plan a paradigm jump.
  - **Q2 — Physical Floor Distance**: How close is Cold-L2 median latency to `max(t_mem_us, t_comp_us)`? If within `< 8%` of physical floor, stop burning iterations on that shape and check another Pareto shape or end-to-end fusion (`Amdahl`).
  - **Q3 — Contextual Interpretation of Occupancy & Stalls** *(Why AI beats formulas)*:
    - *Low occupancy (`25–33%`) + High Tensor Pipe (`>85%`) + `0 spill`*: **Healthy** for compute-bound large-tile MMA/warp-specialized kernels — do NOT "fix" occupancy at the expense of tile reuse!
    - *Low occupancy + High `long_scoreboard` (`>25%`) + Low DRAM BW (`<70% D2D`)*: **Starved** — insufficient memory-level parallelism (MLP); increase active warps/CTAs, pipeline depth, or Split-K/Split-KV.
    - *High `barrier` stall in a warp-specialized kernel*: Inspect *which* warps are stalling (producer warps waiting on consumer `mbarrier` is normal; consumer warps waiting on producer TMA means stage count or TMA prefetch distance is too shallow).
    - *High `wait` stall + high `int_addr` / `conv_pack`*: Inner loop lacks instruction-level parallelism (ILP) or address/scale math is serialized between MMAs — interleave independent accumulator tiles, hoist uniform `UR` address math, or prefetch scale factors.
    - *DRAM bytes `> 1.15×` algorithmic minimum*: L2 thrashing, extra split-K reduce pass, or un-swizzled CTA rasterization (check `l2_hit_rate_pct` and `dram_bytes` vs `roofline_floor.py` minimum bytes).
  - **Q4 — Cold-L2 vs Warm-L2 Reality Check**: Did NCU `--cache-control all` artificially penalize a Stage-2 reduce kernel, or did a warm-L2 microbenchmark hide DRAM thrashing? Always reconcile NCU locked-clock counters with Cold-L2 96 MiB flush CUDA Graph timings.
- **Anti-Anchoring Rules**:
  - **Never anchor on the previous kernel's tile geometry or launch grid** when switching copy/compute paradigms (e.g., `LDGSTS` → `TMA` changes optimal stage count, SMEM budget, and warp role split).
  - **Never optimize a secondary stall (`< 10%`)** while a Tier-1 structural gap (wrong MMA pipe, excess DRAM traffic `> 1.2×`, partial wave quantization on 36 SMs, or missing fusion) dominates.
  - **Never trust a single benchmark number** without reading the SASS delta — verify that `nvcc`/`ptxas` actually emitted the intended PTX/SASS (`UTMALDG`, `QMMA.SF`, `LDSM`, `LDG.E.128`) and didn't silently scalarize or spill.

---

### Skill 2: `sm120-paradigm-evolution` — Paradigm-Jump & Multi-Branch Evolutionary Search

- **Trigger Conditions**:
  - **Stagnation detected** by `exp_ledger.py stagnation`: `< 3%` cumulative gain over the last 2–3 valid iterations while still `> 10%` away from the physical floor or champion.
  - **Multi-shape Pareto conflict**: One kernel dominates large compute shapes (`4096³`, `T=8192`) while regressing small/medium shapes (`512×2048²`, `M=1`, `T=17`) due to 36-SM wave quantization or setup overhead.
  - **Major operator frontier** (e.g., closing final gap on 2× FP8 GEMM, promoting QSA Decode to Tensor Core, NVFP4 Grouped MoE, 40-layer Fusion/PDL) where multiple fundamentally different designs deserve parallel exploration.
- **Core Methodology Workflow (4 Mechanisms Distilled from `AdaEvolve`, `ShinkaEvolve`, `OpenEvolve`, `GEPA`)**:
  1. **3-Island Architectural Partitioning (`island_manager.py`)**: Instead of linear hill-climbing, maintain up to 3 lightweight islands per operator (executed sequentially or via parallel swarm workers):
     - **Island A (Local Exploit)**: Single-variable microarchitectural refinement of the current Pareto leader (pipelining, register reuse, epilogue vectorization, swizzle).
     - **Island B (Paradigm Jump)**: Deliberately breaks an assumption of Island A — e.g., TMA + warp specialization, persistent 36/72-CTA scheduling, register-carried state (0 B workspace), Tensor Core promotion of SIMT reductions, or fused multi-op PDL.
     - **Island C (Multi-Shape Pareto Merge — GEPA `merge_proposer`)**: Synthesizes clean shape-dispatched or unified kernels combining the complementary strengths of Island A & B across all Qwen4 shapes (without branching overhead inside inner loops).
  2. **SASS-Fingerprint Structural Novelty Gate (`exp_ledger.py novelty-check`)**: Before spending GPU/NCU cycles on a new "paradigm" branch, compare its proposed design & compiled SASS feature vector `(compute_mode, copy_mode, mma_pct, tma_cnt, ldgsts_cnt, ldsm_cnt, reg_bucket, smem_bucket, grid_strategy)` against existing island archives. Reject cosmetic parameter tweaks disguised as paradigm jumps.
  3. **Stagnation-Triggered Meta-Guidance (`AdaEvolve`)**: When `exp_ledger.py stagnation` fires, the AI MUST pause code edits and produce a 1-page **Meta-Guidance Pivot Memo** grounded in:
     - Top-3 Pareto elites + Top-3 informative failures from `exp_ledger.py contrast` (CUDA-L1 contrastive context),
     - Physical floor gap decomposition (`roofline_floor.py`),
     - Read-only reference audit (`ops/quack`, `ops/ThunderKittens`, `engines-niche/Infernix`, `ops/flash-linear-attention` — read-only inspiration, zero copy-paste of 3rd-party libs).
  4. **Meta-Scratchpad Distillation (`ShinkaEvolve` → `LEARNING_TREE.md`)**: Every 5 iterations or at every milestone breakthrough, distill verified hardware truths (*"On `sm_120a`, `168` regs allows 1 CTA/SM with 0 spill; crossing `176` regs didn't change CTA count until `255`"* or *"TMA `SF=32` beats `SF=16` on `4096³` by avoiding extra scale loads"*) into both `docs/whitebox/meta_scratchpad.md` and `LEARNING_TREE.md`.
- **Concrete AI Dynamic Re-Evaluation Checklist (Evolutionary)**:
  - Does this candidate occupy a **new MAP-Elites behavioral cell** `(compute_mode, copy_mode, occupancy_band, smem_tier)` or advance at least **one shape** on the Qwen4 Pareto frontier? If neither, discard or archive as negative knowledge (`ASI`).
  - Is a proposed multi-kernel dispatch justified by a genuine regime boundary (e.g., `M <= 8` bandwidth-bound GEMV vs `M > 8` Tensor Core GEMM; `K % 256 == 0` TMA fast-path vs odd-K fallback), or is it overfitting to benchmark shapes?
  - Are we spending effort on an operator that moves the **40-layer Qwen4 Amdahl needle** (`roofline_floor.py amdahl`)?
- **Anti-Anchoring Rules**:
  - **Mandatory Counter-Hypothesis Rule**: In every Meta-Guidance pivot, explicitly list the **2 most sacred assumptions** of the current best kernel (e.g., *"1 warp per output row"*, *"write intermediate state to GMEM"*, *"static tile grid"*) and design at least one island that violates one of them.
  - **No Sunk-Cost Preservation**: If Island B leaps past Island A by `> 20%` (like `gdn_prefill_wb` jumping `4.32×` over `3.3`), promote Island B immediately and archive Island A cleanly — never bolt Island B's ideas onto Island A's obsolete skeleton.

---

### Skill 3: `sm120-iron-judge` — Anti-Hack Judge, Hard Invariants & `sm_120a` Hardware Discipline

- **Trigger Conditions**:
  - Mandatory before reporting ANY speedup, logging a `PASS` entry to `exp_ledger.py`, merging a worker branch, or marking a `LEARNING_TREE.md` node `[✓]`.
  - Mandatory whenever verifying a `< 5%` performance improvement or onboarding a new kernel/benchmark target.
- **Hard Invariants vs. Dynamic Judgment Boundary**:

| Dimension | Mechanical Hard Invariant (**Read-Only `iron_judge.py`**, Auto-FAIL) | AI Dynamic Judgment Zone (**No Hard Auto-FAIL**) |
| :--- | :--- | :--- |
| **Correctness** | 5-Stage Adversarial Suite: Smoke, Odd/Unaligned Shapes, 4 Hidden Distributions + `0xFF` Poison + Input Non-Mutation + Std-Dev/Range/Axes Sanity, 3-Run Bitwise Determinism, In-Place Alias Safety | Choosing operator-appropriate FP tolerances (e.g., FP8/NVFP4 vs BF16 vs FP32 carry) *before* locking the definition |
| **Compiler / ISA** | `sm_120a` target; **`0 B stack frame`**, **`0 B spill stores`**, **`0 B spill loads`** (`ptxas -v` AND `cuobjdump` `LDL=0, STL=0`) | Register count (`64` vs `168` vs `214`), SMEM size (`<= 101 KB`), barrier count |
| **Dependency Red Line** | `nm`, `readelf -Ws`, `ldd` on `libqwen4_sm120.a` / `.o` show **ZERO** `cublas|cudnn|cutlass|flashinfer` symbols (`libcudart` only) | Using `cuBLASLt` / `PyTorch` strictly inside `bench/` & `verify/` as referees |
| **Timing Integrity** | DPS (zero per-iter `cudaMalloc`/alloc), 96 MiB Cold-L2 flush + CUDA Graph/external events, single stream sync, **`< 5%` gains MUST pass Paired Interleaved A/B (`iron_judge.py ab`)**, `flock /tmp/gpu_5060ti.lock` | Trade-off between `4096³` peak TFLOPS vs `512×2048²` tail latency vs VRAM workspace |
| **Harness Integrity** | SHA-256 tamper check on read-only judge files (`bench/judge.cuh`, `bench/adversarial_judge.cuh`, `scripts/iron_judge.py`); `init.scope` `oom_kill == 0`; build `-j1`/`-j2`; Windows↔WSL2 SHA-256 sync | Adding new benchmark shapes or NCU diagnostic views cleanly in review |
| **Microarchitecture** | *(None — never auto-reject on occupancy/stalls!)* | Interpreting occupancy, warp stalls, MMA density, TMA vs `cp.async`, persistent vs wave grid |

- **Anti-Reward-Hacking Red-Team Checklist** *(Distilled from `CUDA-Agent`, `CUDA-L1`, `robust-kbench`, `kernel_bench_verified`, `auto-gpu-kernel`)*:
  1. **Stale Buffer / No-Op Cheat**: Output and mutable state tensors MUST be poisoned with `0xFF` (NaN-producing byte pattern for FP32/BF16) before *every* verification launch.
  2. **Silent Async Stream Escape**: Verify kernel launches strictly on the caller-provided `cudaStream_t`; static scan rejects unauthorized `cudaStreamCreate` inside `kernels/*.cu`, and timing events bracket the caller stream with full sync.
  3. **Input Mutation / Aliasing Cheat**: Checksum (`CRC32`/hash) all read-only input tensors before and after launch; explicitly test in-place aliasing where supported (e.g., GDN `S_in == S_out`).
  4. **Distribution & Shape Overfitting**: Must pass **4 deterministic distributions** (`N(0,1)`, `10×` large-scale, `0.01×` small-scale, `-|x|` negated/signed) plus **non-aligned odd shapes** (e.g., `137×263×192`, `T=1, 17, 300`) and non-trivial output sanity (`non_finite == 0`, `std > 1e-4`, `axes_variation`).
  5. **Warm-L2 & Allocator Illusion**: All benchmarked launches follow **Destination Passing Style (DPS)** (all workspace/output buffers pre-allocated outside timed region) and report **Cold-L2 (96 MiB flush) CUDA Graph median + min + p95**, optionally alongside Warm-L2 only for explicit L2-residency diagnostics.
  6. **Noise Illusion (`< 5%` Delta)**: Any speedup `< 5%` over baseline is marked **`UNVERIFIED_NOISE`** until `iron_judge.py ab` executes interleaved `[A, B, A, B, ...]` Cold-L2 trials in the same process/thermal window and passes statistical separation (median delta `> 2 × MAD` and non-overlapping IQR / Wilcoxon $p < 0.01$).

---

## 3. Distilled Underlying Tools Architecture (Telemetry + Ledger + Harness)

### 3.1 Existing Workspace Audit: What We ALREADY Have vs. Exact Missing Gaps

We audited all three core infrastructure files currently in `qwen4-sm120` so we **build cleanly on top of them with zero reinvention**:

| Capability | Existing Implementation in `qwen4-sm120` | Coverage Status | Exact Missing Gaps to Build |
| :--- | :--- | :---: | :--- |
| **SASS + NCU Champion Diff** | [`scripts/whitebox_diff.py`](../../scripts/whitebox_diff.py) (1,687 lines): `list-symbols`, `sass` (`sm_120a` `QMMA.SF`/`OMMA.SF`/`HMMA`/`UTMA*`/`LDGSTS`/`LDSM`/`LDL`/`STL`), `ncu` (34 verified `sm_120` metrics under `flock`), `diff` (JSON + MD + evidence-backed gaps) | **~85% Covered** | 1. Add a lightweight `--fingerprint` / `sass_signature` field to `sass` JSON for structural novelty tracking.<br>2. Add physical-floor comparison hook (currently `diff` compares *Ours vs Champion*; when we *beat* the champion like `gdn_prefill_wb`, we need *Ours vs Physical Speed-of-Light Floor*). |
| **Cold-L2 Timing & Accuracy Primitives** | [`bench/judge.cuh`](../../bench/judge.cuh) (594 lines): 96 MiB `L2Flusher`, `measure_cold_l2_events`, `measure_cold_l2_graph` (external event nodes + 2-graph diff fallback), `measure_warm_l2_graph`, `AccuracyReport` (`cosine`, `max_abs_err`, `non_finite`), `compute_gemv_bf16_roofline`, `CublasLtGemvBf16` | **~70% Covered** | 1. **Paired Interleaved A/B timing** (`measure_paired_ab_cold_l2`) with MAD/IQR/Wilcoxon statistics for `< 5%` WDDM noise rejection.<br>2. Reusable **Adversarial Verification Header** (`bench/adversarial_judge.cuh`): `0xFF` output poisoner, input CRC32 non-mutation guard, 4-distribution generator, output std-dev/axes sanity check, 3-run bitwise determinism check, and DPS contract helpers (so `bench_*.cu` don't hand-roll these inconsistently). |
| **Build, `ptxas`, & Zero-3rd-Party Gate** | [`scripts/build_and_judge.sh`](../../scripts/build_and_judge.sh) (368 lines): `init.scope` `oom_kill == 0`, Win→WSL2 rsync, `-j1/-j2`, `ptxas -v` parser (`0 B stack / 0 spill / sm_120a`), `nm` + `readelf` audit on `libqwen4_sm120.a` | **~75% Covered** | 1. No `flock /tmp/gpu_5060ti.lock` wrapper around build/run.<br>2. No SHA-256 read-only tamper verification of judge files.<br>3. No `ldd` audit on compiled binaries or static anti-cheat scan (e.g., stray `cudaStreamCreate` / forbidden headers in `kernels/`).<br>4. No machine-readable `Evaluation` JSON output. |
| **Physical Roofline Floor & 40L Amdahl Triage** | Partial (`compute_gemv_bf16_roofline` in `judge.cuh`, hardcoded constants in `whitebox_diff.py`, manual `--flops`/`--bytes`) | **~20% Covered** | **Missing Tool #1**: `scripts/roofline_floor.py` — operator-aware physical floor calculator for all Qwen4 ops + 40-layer Amdahl impact triage. |
| **Contrastive Experiment & Reflexion Ledger** | None (ad-hoc Markdown tables in `LEARNING_TREE.md` and `docs/whitebox/*.md`) | **0% Covered** | **Missing Tool #2**: `scripts/exp_ledger.py` — append-only JSONL + `results.tsv`, CUDA-L1 contrastive context builder, GEPA multi-shape Pareto frontier, SASS structural novelty checker, AdaEvolve stagnation detector, ShinkaEvolve meta-scratchpad. |
| **Locked Read-Only Verifier & Paired A/B CLI** | Fragmented across `build_and_judge.sh` + manual verifier steps (`VERIFICATION_REPORT.md`) | **~40% Covered** | **Missing Tool #3**: `scripts/iron_judge.py` (+ `bench/adversarial_judge.cuh`) — unified tamper-evident CLI enforcing all Hard Invariants + paired A/B test + FlashInfer-Trace-style immutable `Evaluation` JSON. |
| **Multi-Island / Branch Tracker** | None (manual swarm prompting) | **0% Covered** | **Missing Tool #4**: `scripts/island_manager.py` — lightweight MAP-Elites behavioral archive + island velocity tracker + contrastive/Pareto-merge brief generator (zero daemon/RL overhead). |

---

### 3.2 Concrete Architecture, CLI Interfaces & JSON Schemas for the 4 Missing Underlying Tools

All four tools follow `whitebox_diff.py`'s engineering standard: **Python 3.12 standard library ONLY** (`$HOME/.local/bin/python3.12`), zero third-party pip packages, deterministic JSON outputs, and `15 GiB` WSL2 safe.

---

#### Tool 1: `scripts/roofline_floor.py` — RTX 5060 Ti Physical Speed-of-Light Floor & 40-Layer Amdahl Triage

**Purpose**: Gives the AI an absolute physics coordinate system (`t_mem_us`, `t_comp_us`, `ridge_point`, `36-SM wave quantization`, `headroom_pct`, `40L Amdahl impact`) independent of whether any external champion exists.

**CLI Interface**:
```bash
# 1. Compute exact physical floor for a specific Qwen4 operator & shape
python3.12 scripts/roofline_floor.py op \
  --op gemm_nvfp4 --M 4096 --N 4096 --K 4096 \
  --measured-us 413.6 --champ-us 408.0 --json-out /tmp/floor_nvfp4.json

python3.12 scripts/roofline_floor.py op \
  --op gdn_prefill --B 1 --T 8192 --Hk 16 --Hv 32 --D 128 --dtype bf16 \
  --measured-us 824.0 --champ-us 1563.0

python3.12 scripts/roofline_floor.py op \
  --op qsa_decode --Hq 16 --Hkv 2 --D 256 --kv-len 2048 --dtype bf16 \
  --measured-us 31.84 --champ-us 17.33

# 2. 40-Layer Qwen4-35B-A3B Amdahl Triage (ranks which kernel yields biggest end-to-end tok/s gain)
python3.12 scripts/roofline_floor.py amdahl \
  --mode decode --profile-json docs/whitebox/qwen4_40l_profile.json --md-out /tmp/amdahl.md
```

**Supported Built-In Qwen4 Operator Models**:
`gemv_bf16`, `gemv_fp8`, `gemv_nvfp4`, `gemm_bf16`, `gemm_fp8_2x`, `gemm_nvfp4`, `moe_nvfp4_grouped` (`E=8, K=2048, N=512`), `gdn_decode` (`Hk=16, Hv=32, D=128`), `gdn_prefill`, `qsa_decode` (`Hq=16, Hkv=2, D=256, budget=2048`), `qsa_prefill`, `rmsnorm_silu_fused`.

**JSON Output Schema**:
```json
{
  "schema_version": "1.0",
  "gpu": "RTX 5060 Ti (sm_120, 36 SMs, 32 MiB L2)",
  "op": "gemm_nvfp4",
  "shape": {"M": 4096, "N": 4096, "K": 4096, "sf_group": 16},
  "algorithmic": {
    "flops": 137438953472.0,
    "min_bytes_read": 17825792,
    "min_bytes_write": 33554432,
    "min_bytes_total": 51380224,
    "arithmetic_intensity_flops_per_byte": 2674.94,
    "fits_in_l2": false
  },
  "physical_floor": {
    "mem_floor_theo_us": 114.69,
    "mem_floor_d2d_us": 134.17,
    "comp_floor_peak_us": 389.62,
    "ridge_point_flops_per_byte": 921.16,
    "roofline_floor_us": 389.62,
    "bound_regime": "compute_bound",
    "launch_overhead_floor_us": 2.5
  },
  "observed": {
    "measured_us": 413.6,
    "achieved_tflops": 332.30,
    "achieved_algo_gbs": 124.23,
    "pct_of_physical_floor": 94.20,
    "headroom_to_floor_us": 23.98,
    "champ_us": 408.0,
    "ratio_to_champ": 1.0137
  }
}
```

---

#### Tool 2: `scripts/exp_ledger.py` — Contrastive Experiment, Reflexion & Multi-Shape Pareto Ledger

**Purpose**: Replaces scattered markdown notes with a structured, append-only experiment memory that feeds **CUDA-L1 contrastive comparisons**, **GEPA Actionable Side Information (`ASI`) & multi-shape Pareto frontiers**, **ShinkaEvolve SASS-based novelty rejection + meta-scratchpad**, and **AdaEvolve stagnation detection** straight into the AI's context.

**Backed Files** (synced Win↔WSL2):
- `docs/whitebox/ledger.jsonl` (append-only canonical source of truth)
- `docs/whitebox/results.tsv` (auto-regenerated `RightNow-AI/autokernel`-style tab-separated table for instant human/AI scanning)
- `docs/whitebox/meta_scratchpad.md` (distilled verified `sm_120a` architectural lessons)

**CLI Interface**:
```bash
# 1. Log an experiment (ingests outputs from iron_judge.py + whitebox_diff.py + roofline_floor.py)
python3.12 scripts/exp_ledger.py log \
  --op gemm_nvfp4 --variant v8_wb_tma_sf32 --island island_b_tma \
  --parent v7_ldgsts \
  --eval-json /tmp/eval_v8.json \
  --whitebox-json /tmp/diff_v8.json \
  --floor-json /tmp/floor_nvfp4.json \
  --hypothesis "Replace LDGSTS with TMA UTMALDG + SF=32 2x scale grouping to cut wait/lg_throttle stalls" \
  --reflexion "Confirmed: UTMALDG=30 eliminated 24 LDGSTS, Tensor pipe jumped +18 pp, 4096^3 hit 332.30 TF (98.65% cuBLASLt); odd-K<256 still needs fallback path."

# 2. Build a CUDA-L1 / GEPA Contrastive Context Block (Top-K Pareto elites + recent informative failures)
python3.12 scripts/exp_ledger.py contrast --op gemm_fp8_2x --top-k 3 --failures 2

# 3. Compute Multi-Shape Pareto Frontier (GEPA-style: never collapses shapes to one average)
python3.12 scripts/exp_ledger.py pareto --op gemm_nvfp4 --md-out /tmp/pareto_nvfp4.md

# 4. Pre-Benchmark Structural Novelty Check (SASS/paradigm vector distance vs archive)
python3.12 scripts/exp_ledger.py novelty-check --op gemm_fp8_2x --sass-json /tmp/cand_sass.json

# 5. Stagnation Velocity Check (AdaEvolve-style trigger for Meta-Guidance pivot)
python3.12 scripts/exp_ledger.py stagnation --op gemm_fp8_2x --window 3 --min-gain-pct 3.0

# 6. Export/Append Distilled Meta-Scratchpad
python3.12 scripts/exp_ledger.py scratchpad --op gemm_nvfp4 --add "sm_120a OMMA.SF 4X with 168 regs gives 0 spill & 98.65% cuBLASLt; TMA SF=32 beats SF=16 on 4096^3."
```

**JSONL Record Schema (`docs/whitebox/ledger.jsonl` — 1 line per attempt)**:
```json
{
  "exp_id": "2026-12-18T06:40:00Z_gemm_nvfp4_v8_wb",
  "op": "gemm_nvfp4",
  "variant": "v8_wb_tma_sf32",
  "island": "island_b_tma",
  "parent_exp_id": "2026-12-17T19:10:00Z_gemm_nvfp4_v7",
  "git_ref": "a1b2c3d",
  "source_files": ["kernels/gemm_nvfp4_wb.cu", "kernels/gemm_nvfp4_wb.cuh"],
  "hard_gates": {
    "all_pass": true,
    "ptxas_zero_spill": true,
    "zero_third_party_libs": true,
    "adversarial_accuracy": true,
    "determinism_3x": true,
    "paired_ab_status": "PASS_GT5PCT"
  },
  "shapes": {
    "512x2048x2048": {"cold_l2_med_us": 22.5, "cold_l2_min_us": 20.5, "tflops": 190.65, "pct_floor": 88.4, "pct_champ": 100.0},
    "2048x2048x2048": {"cold_l2_med_us": 62.4, "cold_l2_min_us": 61.4, "tflops": 275.39, "pct_floor": 92.1, "pct_champ": 98.59},
    "4096x4096x4096": {"cold_l2_med_us": 413.6, "cold_l2_min_us": 410.5, "tflops": 332.30, "pct_floor": 94.2, "pct_champ": 98.65}
  },
  "sass_fingerprint": {
    "compute_mode": "Tensor Core NVFP4 (OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X)",
    "copy_mode": "TMA (UTMALDG)",
    "mma_pct": 14.2,
    "tma_cnt": 30,
    "ldgsts_cnt": 0,
    "ldsm_cnt": 48,
    "regs": 168,
    "smem_bytes": 65536,
    "spill_cnt": 0,
    "behavior_bin": "OMMA_SF|TMA|OCC_25_50|SMEM_64K"
  },
  "ncu_summary": {
    "tensor_pipe_pct": 85.89,
    "dram_bytes_mb": 40.7,
    "l2_bytes_mb": 639.2,
    "smem_bank_conflicts_m": 0.60,
    "top_stalls": [{"reason": "mio_throttle", "pct": 4.55}, {"reason": "long_scoreboard", "pct": 2.77}]
  },
  "asi": {
    "hypothesis": "Replace LDGSTS with warp-specialized TMA UTMALDG (SWIZZLE_128B) + setmaxnreg 48/224 + 32B scale prefetch across 36 persistent CTAs",
    "reflexion": "Cut SMEM bank conflicts 10.5x (6.25M->0.60M), L2 854.3->639.2 MB, Tensor pipe 51.68%->85.89% (exact cuBLASLt match), 332.30 TF (98.65% cuBLASLt); remaining 1.35% is fine-grained tail/epilogue scheduling.",
    "next_pivot_hint": "Port the same warp-specialized TMA + setmaxnreg + persistent 36-CTA pattern to 2x FP8 GEMM (v6a -> v6b)."
  }
}
```

---

#### Tool 3: `scripts/iron_judge.py` (+ `bench/adversarial_judge.cuh`) — Locked Read-Only Anti-Hack Judge & Paired A/B Verifier

**Purpose**: Enforces **all mechanical Hard Invariants** in a single tamper-evident, read-only CLI (`chmod 444` in WSL2 + SHA-256 manifest lock), emitting FlashInfer-Trace-inspired immutable `Evaluation` JSON records.

**Companion C++ Header (`bench/adversarial_judge.cuh`, extends `bench/judge.cuh`)**:
- `poison_device_buffer(void* ptr, size_t bytes, cudaStream_t s)`: fills output/state buffers with `0xFF` before every correctness launch.
- `device_crc32(const void* ptr, size_t bytes)`: verifies read-only inputs were not mutated by the kernel.
- `fill_adversarial_distribution(T* host_buf, size_t n, DistKind kind, uint64_t seed)`: generates all 4 deterministic distributions (`UnitNormal`, `LargeScale10x`, `SmallScale1e-2`, `NegatedSigned`) from `kernel_bench_verified`.
- `check_output_sanity(const std::vector<double>& vals)`: enforces `robust-kbench` checks (`non_finite == 0`, `std_dev > 1e-4`, `range_nonzero`, `axes_variation`).
- `check_determinism_3x(launch_fn, ...)`: verifies 3 consecutive launches produce bitwise-identical outputs (`Autokernel` Stage 4).
- `measure_paired_ab_cold_l2(launch_a, launch_b, flusher, stream, pairs=30)`: runs interleaved `[flush->A, flush->B, flush->B, flush->A]` (counterbalanced `ABBA` order!) inside a single thermal window, computing median A, median B, paired delta %, MAD, IQR, and Wilcoxon signed-rank $p$-value to reject WDDM jitter on `< 5%` claims (`Dogacel/auto-gpu-kernel`).

**CLI Interface**:
```bash
# 1. Lock / verify tamper-evident manifest of read-only judge & verifier scripts
python3.12 scripts/iron_judge.py lock-manifest   # run once by user/maintainer
python3.12 scripts/iron_judge.py check-manifest  # auto-run at start of every verify/ab

# 2. Full Hard-Invariant Verification Gate (Build -j1/2 + ptxas + nm/readelf/ldd + AST scan + flock + Adversarial Run)
python3.12 scripts/iron_judge.py verify \
  --target bench_nvfp4_wb \
  --kernel-srcs kernels/gemm_nvfp4_wb.cu kernels/gemm_nvfp4_wb.cuh \
  --jobs 1 \
  --eval-out /tmp/eval_v8.json

# 3. Paired Interleaved A/B Test (MANDATORY when speedup delta < 5%)
python3.12 scripts/iron_judge.py ab \
  --bench-bin $QWEN4_ROOT/build/bench_gemm_lowbit \
  --args-a "--variant v6a --shape 4096" \
  --args-b "--variant v6b_tma --shape 4096" \
  --pairs 30 \
  --min-delta-pct 0.5 \
  --max-p-value 0.01 \
  --json-out /tmp/ab_v6a_vs_v6b.json

# 4. Standalone Symbol & Source Anti-Cheat Audit
python3.12 scripts/iron_judge.py audit-symbols \
  --lib $QWEN4_ROOT/build/libqwen4_sm120.a \
  --srcs kernels/*.cu kernels/*.cuh
```

**Immutable `Evaluation` JSON Schema**:
```json
{
  "schema_version": "1.0",
  "timestamp": "2026-12-18T06:42:11Z",
  "manifest_sha256_ok": true,
  "wsl2_oom_kill_count": 0,
  "flock_acquired": true,
  "gates": {
    "compile_sm120a": {"pass": true, "jobs": 1},
    "ptxas_zero_spill": {"pass": true, "kernels": [{"name": "gemm_nvfp4_wb_tma_kernel", "regs": 168, "stack": 0, "spill_st": 0, "spill_ld": 0}]},
    "sass_zero_ldl_stl": {"pass": true, "ldl": 0, "stl": 0},
    "zero_third_party_libs": {"pass": true, "nm_hits": 0, "readelf_hits": 0, "ldd_extra": []},
    "static_anticheat_scan": {"pass": true, "unauthorized_stream_creates": 0, "forbidden_includes": 0},
    "adversarial_accuracy": {
      "pass": true,
      "output_poisoned_0xff": true,
      "input_crc_unchanged": true,
      "distributions_passed": ["unit_normal", "large_10x", "small_1e-2", "negated"],
      "odd_shapes_passed": ["137x263x192", "137x263x256", "137x263x512"],
      "determinism_3x_bitwise": true,
      "min_cosine": 0.9999986,
      "max_abs_err": 0.031128
    },
    "paired_ab": {
      "required": false,
      "status": "SKIPPED_DELTA_GT_5PCT",
      "delta_pct": 57.0,
      "p_value": null
    }
  },
  "overall_pass": true
}
```

---

#### Tool 4: `scripts/island_manager.py` — Lightweight MAP-Elites & Multi-Branch Orchestrator

**Purpose**: Brings the best of `OpenEvolve` (MAP-Elites behavioral bins), `AdaEvolve` (island velocity & Meta-Guidance), and `GEPA` (multi-shape Pareto merge) to our local WSL2 + swarm workflow — **without** heavyweight daemons, API loops, or rigid fitness scores.

**CLI Interface**:
```bash
# 1. Initialize 3 architectural islands for an operator
python3.12 scripts/island_manager.py init --op gemm_fp8_2x \
  --islands exploit_ldgsts,paradigm_tma_warpspec,pareto_persistent

# 2. Show MAP-Elites Behavioral Grid + Island Improvement Velocity (reads ledger.jsonl)
python3.12 scripts/island_manager.py status --op gemm_fp8_2x

# 3. Generate Contrastive Prompt / Swarm Brief for a specific island (auto-injects ASI + SASS diff + floor + novelty constraints)
python3.12 scripts/island_manager.py brief --op gemm_fp8_2x --island paradigm_tma_warpspec --out /tmp/brief_tma.md

# 4. Generate GEPA-style Pareto Merge Brief combining two shape-specialized elites
python3.12 scripts/island_manager.py crossover-brief \
  --op gemm_nvfp4 --parent-a v8_tma_sf32 --parent-b v8_tma_sf16 --out /tmp/brief_merge.md
```

**Behavioral MAP-Elites Grid (`feature_dimensions` — Derived Automatically From `whitebox_diff.py` SASS/NCU)**:
- **Axis 1 (`compute_mode`)**: `SIMT_FMA` | `HMMA_BF16` | `QMMA_FP8` | `QMMA_SF_2XFP8` | `OMMA_SF_NVFP4`
- **Axis 2 (`copy_mode`)**: `LDG_DIRECT` | `LDGSTS_CPASYNC` | `TMA_UTMALDG` | `TMA_WARPSPEC`
- **Axis 3 (`schedule_mode`)**: `STATIC_GRID` | `SPLIT_K` | `PERSISTENT_36SM` | `FUSED_PDL`
- Each populated cell stores its **non-dominated multi-shape Pareto set** (NOT a single scalar average), so a `STATIC_GRID` winner for `512×2048²` and a `PERSISTENT_36SM` winner for `4096³` coexist until `crossover-brief` merges them.

---

### 3.3 End-to-End Closed Loop Architecture

```mermaid
flowchart TD
    A["1. Physical Floor & Amdahl Triage<br/>(roofline_floor.py)"] --> B["2. White-Box Coordinate Capture<br/>(whitebox_diff.py: SASS + 34 NCU)"]
    B --> C["3. Contrastive Context & Island Status<br/>(exp_ledger.py + island_manager.py)"]
    C --> D["4. AI Dynamic Re-Evaluation & Judgment<br/>(sm120-whitebox-telemetry / sm120-paradigm-evolution)<br/>NO rigid occupancy/stall auto-scorecards"]
    D --> E{"Stagnation or<br/>Paradigm Gap?"}
    E -- "No (Exploit)" --> F["Single-Variable Kernel Edit<br/>(1 causal hypothesis)"]
    E -- "Yes (Meta-Guidance)" --> G["Island Paradigm Jump or<br/>Multi-Shape Pareto Merge"]
    F --> H["5. Mechanical Hard Invariants Gate<br/>(READ-ONLY iron_judge.py + adversarial_judge.cuh)<br/>0 spill · zero 3rd-party · 0xFF poison · 4-dist · odd shapes · 3x det · Cold-L2"]
    G --> H
    H -- "FAIL (Hard Invariant)" --> I["Reject + Log Failure ASI<br/>(exp_ledger.py log)"]
    H -- "PASS" --> J{"Speedup Delta<br/>< 5%?"}
    J -- "Yes" --> K["Paired Interleaved ABBA Test<br/>(iron_judge.py ab, p < 0.01)"]
    K -- "Noise / Fail" --> I
    K -- "Real Win" --> L["Accept + Update Pareto Archive +<br/>Reflexion ASI + LEARNING_TREE.md"]
    J -- "No (>= 5%)" --> L
    I --> C
    L --> C
```

---

## 4. Actionable P0 / P1 / P2 Build Plan for `qwen4-sm120`

Designed to stay **lightweight, incremental, and immediately useful** for our next Qwen4-35B-A3B kernel sprints (2× FP8 GEMM closing the last 8% to QuACK, QSA Decode Tensor Core jump, NVFP4 Grouped MoE, and 40-layer Fusion/PDL).

### P0 — Immediate Foundation (High Leverage, Zero Bloat, ~1–2 Sessions)

| Deliverable | File Path | Key Acceptance Criteria |
| :--- | :--- | :--- |
| **P0.1 — 3 Distilled `SKILL.md` Files** | `.agents/skills/sm120-whitebox-telemetry/SKILL.md`<br>`.agents/skills/sm120-paradigm-evolution/SKILL.md`<br>`.agents/skills/sm120-iron-judge/SKILL.md` | Concise, actionable, aligned with `AGENTS.md` + `LEARNING_TREE.md`; explicitly separate Hard Invariants from AI Dynamic Judgment; synced Win↔WSL2. |
| **P0.2 — Adversarial C++ Judge Header** | `bench/adversarial_judge.cuh` | Header-only extension to `bench/judge.cuh` providing: `0xFF` poisoner, input CRC32 non-mutation guard, 4-distribution test generator, std-dev/axes sanity check, 3× bitwise determinism helper, and **counterbalanced ABBA `measure_paired_ab_cold_l2`**. Verified on `bench_nvfp4_wb` & `bench_gdn_prefill_wb`. |
| **P0.3 — Read-Only Locked `iron_judge.py`** | `scripts/iron_judge.py` | Wraps build (`-j1`/`-j2`, `init.scope` `oom_kill==0`, `flock`), `ptxas -v` (`0 stack/0 spill/sm_120a`), `cuobjdump` `LDL/STL==0`, `nm`/`readelf`/`ldd` zero-3rd-party audit, static stream-create/include scan, SHA-256 tamper check on judge files, and `ab` subcommand; emits immutable `Evaluation` JSON. |
| **P0.4 — Physical Floor & Amdahl CLI** | `scripts/roofline_floor.py` | Zero-dependency Python 3.12 CLI with exact RTX 5060 Ti ceilings and all Qwen4-35B-A3B operator models (`GEMV`, `GEMM` BF16/FP8-2x/NVFP4, `MoE`, `GDN`, `QSA`, `40L Amdahl`). Cross-checked against `HANDOFF.md` & `VERIFICATION_REPORT.md` numbers. |

### P1 — Contrastive Memory & Structural Novelty (~1 Session)

| Deliverable | File Path | Key Acceptance Criteria |
| :--- | :--- | :--- |
| **P1.1 — Contrastive Experiment & Pareto Ledger** | `scripts/exp_ledger.py`<br>`docs/whitebox/ledger.jsonl`<br>`docs/whitebox/results.tsv`<br>`docs/whitebox/meta_scratchpad.md` | Supports `log`, `contrast`, `pareto`, `novelty-check`, `stagnation`, `scratchpad`. Backfill our existing milestones (`GEMV v0–v5`, `FP8 v6a`, `NVFP4 v7→v8`, `GDN 3.3→wb`, `QSA 3.5`) as seed entries so every future run immediately has contrastive context! |
| **P1.2 — `whitebox_diff.py` Minor Hook Extensions** | `scripts/whitebox_diff.py` *(small additive patch)* | Add `sass_fingerprint` (`behavior_bin` + normalized vector) to `analyze_sass()` JSON output and optional `--floor-json` ingestion in `diff` so reports display both *Ours vs Champion* AND *Ours vs Physical Floor*. |

### P2 — Multi-Island Evolutionary Orchestration (~1 Session, Triggered on Next Hard Kernel Sprint)

| Deliverable | File Path | Key Acceptance Criteria |
| :--- | :--- | :--- |
| **P2.1 — Lightweight Island & MAP-Elites Manager** | `scripts/island_manager.py` | Reads `ledger.jsonl`, renders the `(compute_mode × copy_mode × schedule_mode)` MAP-Elites grid + per-island improvement velocity, generates ready-to-paste `brief` and GEPA `crossover-brief` markdown files for sequential turns or parallel swarm workers. |
| **P2.2 — End-to-End Pilot on Next Qwen4 Battle** | Pilot on **2× FP8 GEMM (`v6a` → `v6b` TMA + Warp-Spec)** or **QSA Decode (`3.5` → Tensor Core)** | Prove the entire closed loop end-to-end: `roofline_floor` → `whitebox_diff` → `island_manager` → `iron_judge` (including `ab` paired test on final `<5%` tweaks) → `exp_ledger` → `LEARNING_TREE.md` update, with zero `oom_kill` and 100% hard-gate compliance. |

---

## 5. Summary of Architectural Guardrails

- **Why this beats every single off-the-shelf OSS repo for `qwen4-sm120`**:
  - Unlike `KernelAgent` / `autokernel`, it operates at native **`sm_120a` SASS + PTX** (`QMMA.SF`, `OMMA.SF`, `UTMALDG`, `LDSM`) with zero Triton/CUTLASS abstraction leakage.
  - Unlike `CUDA-L1` / `CUDA-Agent`, it needs **zero RL training** and enforces **zero-3rd-party linking** (`libcudart` only) + **0 B stack/spill** + **WSL2 15 GiB RAM safety**.
  - Unlike rigid evolutionary search (`OpenEvolve` scalar score collapse), it keeps **all architectural judgment dynamic inside the AI** while locking every mechanical invariant inside a tamper-evident judge (`iron_judge.py`) and preserving **multi-shape Qwen4 Pareto elites**.
