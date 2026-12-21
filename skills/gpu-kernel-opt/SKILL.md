---
name: gpu-kernel-opt
description: >-
  Hardware-agnostic autonomous GPU kernel optimization workflow combining physical roofline
  floors, locked mechanical hard invariants, bilateral SASS+NCU white-box telemetry, AI dynamic
  re-evaluation, and contrastive evolutionary reflexion. Use whenever writing, profiling,
  debugging, verifying, or optimizing CUDA, PTX, or Triton GPU kernels on any NVIDIA GPU.
---

# Universal GPU Kernel Optimization (`gpu-kernel-opt`)

This skill establishes a rigorous, hardware-agnostic optimization loop for high-performance GPU kernels. It pairs **tamper-evident mechanical verification** with **white-box microarchitectural telemetry** while keeping all architectural judgment dynamic inside the AI.

---

## Core Boundary Principle

Separate every evaluation signal into two strict zones:

| Zone | Owner | What Lives Here | Policy |
| :--- | :--- | :--- | :--- |
| **Mechanical Hard Invariants** | Read-only [`iron_judge.py`](./scripts/iron_judge.py) & C++ harness | Correctness on adversarial & non-aligned shapes, `0xFF` output poisoning, input non-mutation, determinism, `0 B stack / 0 spill` (`ptxas -v` + SASS `LDL/STL == 0`), forbidden-library & stream-escape audit, Cold-L2 timing, ABBA `<5%` noise rejection, judge tamper check | **Strict binary PASS/FAIL** — never relax or bypass |
| **Architectural Judgment** | **AI Dynamic Re-Evaluation** every iteration | Interpreting occupancy, warp stalls, register count, SMEM usage, MMA pipe density, TMA vs `cp.async`, persistent grids, and multi-shape Pareto trade-offs | **NO rigid auto-scoring formulas** — evaluate telemetry in paradigm context |

> **Why no static occupancy/stall scorecards?** A warp-specialized TMA persistent kernel deliberately runs lower occupancy and shows high `barrier` stalls on producer warps while driving Tensor Core active cycles past 85–90%. Hardcoded occupancy/stall thresholds falsely kill paradigm leaps.

---

## The 4-Beat Optimization Loop

Execute every iteration strictly through four beats. Never tune blindly from wall-clock timing alone.

### Beat 1 — Compute the Physical Speed-of-Light Floor First

Before touching code or anchoring on an existing reference library, establish the **hardware physics floor** for the target GPU and operator:

```bash
python3 ./scripts/whitebox_diff.py floor \
  --auto-gpu --op gemm --m 4096 --n 4096 --k 4096 --dtype fp8 \
  --actual-us <current_us> --json-out /tmp/floor.json
```

- Use `--hw-profile <profile.json>` or a named preset (see [`references/hardware_profiles.md`](./references/hardware_profiles.md)) when probing offline or overriding measured bandwidth/compute ceilings.
- Read `t_mem_us`, `t_comp_us`, `t_floor_us = max(t_mem_us, t_comp_us)`, `ridge_point`, `regime` (`memory_bound` vs `compute_bound`), and `actual_us / t_floor_us`.
- **Rule**: Never assume an external champion library is optimal. Beat the champion *and* measure distance to the physical floor. If `actual_us / t_floor_us <= 1.08`, stop micro-tuning that shape and shift to another shape or kernel fusion.

### Beat 2 — Enforce Mechanical Hard Invariants

Every candidate MUST pass [`iron_judge.py`](./scripts/iron_judge.py) before its speed counts (see [`references/anti_hack_judge.md`](./references/anti_hack_judge.md) and [`references/adversarial_judge.cuh`](./references/adversarial_judge.cuh)):

```bash
python3 ./scripts/iron_judge.py verify \
  --build-cmd "<build command with --ptxas-options=-v>" \
  --audit-lib <core_lib.a> --audit-srcs <kernel_files> \
  --forbidden-libs "cublas,cudnn,cutlass,flashinfer" \
  --tamper-check <protected_judge_files> \
  --run-cmd "<adversarial_bench_cmd>" \
  --json-out /tmp/eval.json
```

- **Small-Delta ABBA Rule (`< 5%`)**: Whenever a candidate claims a speedup `< 5%` over the baseline, single-run timing is invalid due to boost-clock/OS jitter. Run counterbalanced `A, B, B, A` interleaved Cold-L2 timing in the same thermal window:

```bash
python3 ./scripts/iron_judge.py ab \
  --samples-json /tmp/abba_samples.json \
  --min-delta-pct 0.5 --max-p-value 0.01 --json-out /tmp/ab.json
```

### Beat 3 — Bilateral White-Box SASS+NCU Telemetry & AI Dynamic Re-Evaluation

Capture exact static **SASS** and dynamic **NCU** counters and diff against the champion (or previous best) *alongside* the physical floor:

```bash
python3 ./scripts/whitebox_diff.py diff \
  --ours-name "Candidate" --ours-bin <ours.o> --ours-symbol <sym> --ours-ncu-csv <ours.csv> \
  --champ-name "Champion" --champ-sass <champ.sass> --champ-symbol <sym> --champ-ncu-csv <champ.csv> \
  --floor-json /tmp/floor.json \
  --json-out /tmp/diff.json --md-out /tmp/diff.md
```

**AI Dynamic Re-Evaluation Checklist** (re-run fresh every iteration):
1. **Execution Pipe Tier (SASS)**: Is the kernel on the right hardware pipe (e.g., block-scaled MMA / `wgmma` / `tcgen05` / `mma.sync` vs SIMT `FFMA`; TMA `UTMALDG` vs `LDGSTS` vs scalar `LDG`; `LDSM` vs `LDS`)? If not, **do not micro-tune** — jump paradigm immediately.
2. **Traffic Amplification**: Compare NCU `dram_bytes` against Beat 1 `logical_bytes`. If `actual_bytes / logical_bytes > 1.15`, fix L2 reuse (tile swizzling, persistent tiles, epilogue/pass fusion, wider scale loads) before touching ALU scheduling.
3. **Contextual Stall & Occupancy Interpretation**:
   - Low occupancy + high Tensor/DRAM SOL (`> 85%`) + `0 spill` → **healthy**; preserve register/SMEM budget.
   - Low occupancy + high `long_scoreboard` + low DRAM BW → **memory-starved**; increase MLP (stages, Split-K, warps/CTAs).
   - High `mio_throttle` → SMEM bank conflicts (add swizzle, use `LDSM.4`/vectorized `LDS.128`) or redundant shared reloads.
   - High `wait` + high `int_addr`/`conv_pack` → serialize-bound inner loop; interleave independent accumulators, hoist uniform address math, or prefetch scales.
   - High `barrier` in warp-specialized code → check whether producer warps are waiting (healthy) vs consumer warps waiting on shallow TMA/async pipeline (increase stages/prefetch).
4. **Wave Quantization**: Check `grid_size` vs GPU `sm_count` and `waves_per_sm`. Partial tail waves (`1.05–1.35` waves/SM) call for persistent CTA scheduling or tile resizing.
5. **State 1 Explicit Causal Hypothesis** before editing code.

### Beat 4 — Contrastive Reflexion, Pareto Archive & Anti-Anchoring Paradigm Jump

Record **every** attempt (wins, reverts, and hard-gate failures) into the append-only ledger using [`exp_ledger.py`](./scripts/exp_ledger.py):

```bash
python3 ./scripts/exp_ledger.py record \
  --ledger ledger.jsonl --op <op> --variant <name> --parent <parent> \
  --eval-json /tmp/eval.json --whitebox-json /tmp/diff.json --floor-json /tmp/floor.json \
  --hypothesis "<1-line causal hypothesis>" \
  --diagnosis "<AI telemetry interpretation>" \
  --reflexion "<what actually happened vs predicted>"
```

Before starting the next iteration, pull contrastive context and check structural novelty:

```bash
python3 ./scripts/exp_ledger.py contrast --ledger ledger.jsonl --op <op>
python3 ./scripts/exp_ledger.py pareto   --ledger ledger.jsonl --op <op>
python3 ./scripts/exp_ledger.py novelty  --ledger ledger.jsonl --op <op> --sass-json /tmp/cand_sass.json
```

**Anti-Anchoring Paradigm-Jump Rule**:
- When `contrast` flags **stagnation** (`< 3%` gain across the last 2–3 valid attempts while `> 10%` above physical floor) OR `novelty` flags repeated `COSMETIC_MICRO_TWEAK` (unchanged `sass_fingerprint` signature), **forbid further tile/unroll/stage parameter sweeps**.
- Explicitly name the **2 most sacred assumptions** of the current best kernel (e.g., *static grid*, *intermediate GMEM workspace*, *synchronous producer/consumer warps*, *1 warp per row*) and launch an orthogonal paradigm branch (or parallel branches) that breaks one of them.
- Preserve **Multi-Shape Pareto Elites** (`exp_ledger.py pareto`): never discard a variant that wins small/decode shapes just because another variant wins large/prefill shapes; synthesize clean regime dispatchers instead.

---

## Tooling & References

- **Tool 1 (Telemetry & Floor)**: [`scripts/whitebox_diff.py`](./scripts/whitebox_diff.py) — `floor`, `list-symbols`, `sass` (with `sass_fingerprint`), `ncu`, `diff`.
- **Tool 2 (Hard Invariants & ABBA)**: [`scripts/iron_judge.py`](./scripts/iron_judge.py) — `verify`, `ab`, `audit-ptxas`, `audit-symbols`, `lock-manifest`, `check-manifest`.
- **Tool 3 (Contrastive Ledger & Novelty)**: [`scripts/exp_ledger.py`](./scripts/exp_ledger.py) — `record`, `contrast`, `pareto`, `novelty`, `scratchpad`.
- **Anti-Hack & Measurement Hygiene**: [`references/anti_hack_judge.md`](./references/anti_hack_judge.md)
- **GPU Architecture Profiles**: [`references/hardware_profiles.md`](./references/hardware_profiles.md)
- **Reusable C++/CUDA Judge Header**: [`references/adversarial_judge.cuh`](./references/adversarial_judge.cuh)
