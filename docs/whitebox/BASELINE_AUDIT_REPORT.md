# Baseline Hardware, Hygiene & Verification Audit Report

Date: 2026-12-20  
Auditor: Independent Verification Referee (`@verifier`)  
Target Hardware: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a`, 16,311 MiB VRAM, 14,227 MiB free under WDDM)  
Host Environment: WSL2 Ubuntu 26.04 (15 GiB RAM, 4 GiB swap), CUDA 12.8 (`nvcc 12.8.93`), `g++-14`, Driver `610.88`

---

## 1. Repository & Toolchain Verification Summary

| Gate | Status | Measured Result |
|---|---|---|
| `scripts/lint_all.sh` (Windows & WSL trees) | **PASS** | 0 failures, 0 warnings (Python AST/LF, Shell `bash -n`/LF, zero 3rd-party kernel refs, zero private-path/secret leaks, OSS metadata) |
| `scripts/ci_check_ptxas_and_symbols.py` (`nm -u`, `ldd`) | **PASS** | `libqwen4_sm120.a`, `run_q4sm120_final`, `run_qwen4_real_opt`, `run_q4sm120`, `verify_q4sm120_cuda`: 0 forbidden libraries, 0 `exit()` calls in static library |
| `ptxas -v` 0-stack / 0-spill audit (existing logs) | **PASS** | `ptxas_build.log` (116 kernels), `ptxas_q4sm120_prefill_fp8_final.log` (27 kernels), `ptxas_q4sm120_mtp_final.log` (23 kernels): **0 B stack, 0 B spill stores/loads** |
| `CUDA_LAUNCH_BLOCKING=1` 4L & 40L (`v2.3`) smoke | **PASS** | Exit code 0; 4L (`VRAM=2.73 GiB`, `VmHWM=178 MiB`), 40L (`VRAM=13.84 GiB`, `VmHWM=189 MiB`) |
| `compute-sanitizer` (`memcheck` / `synccheck` / `racecheck`) | **BLOCKED (Host WDDM)** | Both CUDA 12.8 (`2025.1.0.0`) and CUDA 13.1 (`2025.4.1.0`) report `Failed to initialize WDDM debugger interface. Please run EnableDebuggerInterface.bat as an administrator` + `Device not supported`. Requires one-time Windows Administrator host opt-in. |
| Profiling tools (`nsys`, `ncu`) | **INSTALLED** | `nsys 2024.6.2`, `ncu 2025.4.1` present on system |

### Repo Copy Synchronization Finding
The Windows working copy and WSL native working tree (`$QWEN4_ROOT`) reside on separate filesystems and are **not** symlinked. All source edits must happen strictly in the canonical Windows workspace and be synchronized via `rsync` into `$QWEN4_ROOT` prior to any WSL build or GPU run (preserving large local `models/`, `build/`, and `verify/golden_ref_ud_iq2xs.npz`).

---

## 2. Baseline Prefill-vs-Decode Equivalence Audit (`run_q4sm120_final --dump-equiv`)

Measured on `qwen4-35b-a3b.v2.3.q4sm120` with 16 real tokens from `verify/golden_corpus.json` (`CUDA_LAUNCH_BLOCKING=1`):

| Prefill Mode | Top-1 Match Rate | Min Logit Cosine Sim | Max Logit Abs Error | Assessment |
|---|---:|---:|---:|---|
| `fp8` (current default `FP8_FAST`) | **62.50%** | `0.933418` | `5.9449` | **FAIL** — severe divergence from W4A4 static activation scale + FP16-carry GDN |
| `fp8_w4a16` | **93.75%** | `0.991579` | `3.2266` | **PASS** — aligns with W4A16 dense + FP32 GDN decode path; recommended default |
| `bf16` | **87.50%** | `0.992292` | `2.2311` | **INVESTIGATE** — higher cosine (`0.9923`) and lower max error (`2.23`) than `fp8_w4a16`, yet lower Top-1 on this 16-token slice (near-tie argmax flips or MoE rounding difference) |

Live 64-token `verify/eval_long_context.py --suite prefill_decode_equiv` check on `qwen4-35b-a3b.v2.3.q4sm120` (`fp8_w4a16`):
- `top1_match_rate = 93.75%` (`60/64`), `min_cosine_sim = 0.980083`, `max_abs_err = 3.2266`, `gdn_state_max_abs_err = 0.096541`, `gdn_state_cosine_sim = 0.997469`.

Additional 4-layer dev model (`qwen4_4l_dev.q4sm120`) observation on prompt `1..8`:
- `--prefill-mode fp8` -> `OUT_IDS: 133777,89799,65666,98425`
- `--prefill-mode bf16` -> `OUT_IDS: 70848,38502,55241,114789`

---

## 3. Legacy Clutter & Refactoring Hit-List

### A. Four Overlapping Inference Engines
1. **Synthetic Stage Engine**: `kernels/qwen4_engine.cu` (2,677 LOC), `kernels/qwen4_40l_wb.cuh`, `bench/bench_qwen4_40l_wb.cu`.
2. **Raw GGUF Engine**: `kernels/qwen4_real_loader.cuh` (955 LOC), `kernels/qwen4_real_kernels.cu` (2,515 LOC), `kernels/qwen4_real_decode_opt.cu/.cuh` (1,901 LOC), `kernels/qwen4_real_prefill_opt.cu/.cuh` (2,117 LOC), `bench/run_qwen4_real_opt.cu` (1,143 LOC), plus orphaned `bench/run_qwen4_real.cu` and `bench/bench_real_prefill_opt.cu`.
3. **Legacy `.q4sm120` v1 Engine**: `kernels/q4sm120_engine.cuh` (2,513 LOC), `bench/run_q4sm120.cu` (1,669 LOC).
4. **Flagship `.q4sm120` Final Engine**: `kernels/q4sm120_final_engine.cuh` (2,591 LOC monolith), `bench/run_q4sm120_final.cu` (1,625 LOC).

### B. Oversized Monolithic Files (>2,000 LOC)
- `kernels/q4sm120_mtp.cu` (3,299 LOC)
- `kernels/q4sm120_hadamard_kernels.cu` (2,788 LOC)
- `kernels/qwen4_engine.cu` (2,677 LOC)
- `kernels/mtp_verify.cu` (2,663 LOC)
- `scripts/pack_q4sm120.py` (2,650 LOC)
- `kernels/fusion_kernels.cu` (2,639 LOC)
- `kernels/q4sm120_final_engine.cuh` (2,591 LOC — priority split into `kernels/engine/`)
- `kernels/qwen4_real_kernels.cu` (2,515 LOC)
- `kernels/q4sm120_engine.cuh` (2,513 LOC)

### C. Orphaned Sources, Stale Artifacts & Comment Hygiene
- **Orphaned benchmarks not referenced by `CMakeLists.txt`**: `bench/bench_engram_opt.cu`, `bench/bench_mtp_verify.cu`, `bench/bench_real_prefill_opt.cu`, `bench/bench_sequence.cu`, `bench/run_qwen4_real.cu`, `scripts/pack_q4sm120_v2_proto.py`.
- **Stale build directories in WSL tree**: `build_engram_opt`, `build_verify_fusion`, `build_verify_mtp`, `build_verify_mtp2`, `build_verify_mtp_final`, `build_verify_p1`, `build_verify_seq`.
- **Stranded log file in Windows root**: `main.log` (98 KiB).
- **Historical milestone markers in comments** (83 lines across `include/`, `kernels/`, `bench/`, `scripts/`): roadmap shorthand labels in `engram_async_opt.cuh`, `sequence.cuh`, `fusion.cuh`, `q4sm120_hadamard_kernels.cuh`, `q4sm120_engine.cuh`, `q4sm120_final_engine.cuh` to be cleaned as modules are refactored.

---

## 4. Available Independent Verification Tooling

- `verify/eval_long_context.py`: New unified verification suite covering NIAH (4K-128K x 0%-100% depth), 1K-2K long generation anti-repetition & JSON/tool-call validity, arithmetic/code regression, and strict `--dump-equiv` Prefill-vs-Decode logits + GDN state parity.
- Read-only baselines in `$QWEN4_BENCH_DIR`: `ik_llama.cpp` (`llama-bench`, `llama-cli`), `llama.cpp` (`llama-bench`, `llama-completion`), `exllamav3`, and reference checkpoints (`Qwen4-35B-A3B-UD-IQ2_XS`, `Qwen4-35B-A3B-EXL3-v2-16GB`, `qwen4_config.json`).
