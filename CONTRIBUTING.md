# Contributing to `qwen4-sm120`

Thank you for contributing to `qwen4-sm120`! This project enforces strict **zero-third-party-kernel**, **zero-spill**, **runtime hardware portability**, and **white-box measurement** discipline on consumer Blackwell (`sm_120a`). See [`AGENTS.md`](AGENTS.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), and [`docs/DECISIONS.md`](docs/DECISIONS.md) for full governance and architectural decisions.

---

## 1. Hard Engineering Red Lines

Every pull request touching `include/` or `kernels/` MUST satisfy all of the following gates:

1. **Zero Third-Party Compute Libraries in Core Kernels**:
   - `libqwen4_sm120` and all pure inference executables (`run_q4sm120_final`, `run_qwen4_real_opt`, `verify_q4sm120_cuda`) link **only `libcudart`** (and `pthread` for async host I/O).
   - **Never** `#include` or link `cuBLAS`, `cuBLASLt`, `cuDNN`, `CUTLASS`, `FlashInfer`, `ggml`, or `PyTorch` inside `include/` or `kernels/`.
   - `cuBLASLt` and `PyTorch` are isolated strictly to optional referee judges in `bench/` (guarded by `QWEN4_BUILD_CUBLAS_JUDGES`), `verify/`, and offline weight-packing scripts in `scripts/`.
2. **Zero Register Spills (`0 B stack / 0 spill`)**:
   - All production CUDA kernels compile under `-arch=sm_120a -Xptxas -v -Xcompiler=-Wall,-Wextra` with `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`.
3. **Blackwell `sm_120a` & Runtime Hardware Portability**:
   - Consumer Blackwell (`sm_120`) lacks datacenter `tcgen05` (UMMA) and Hopper `wgmma`. Use warp-level `mma.sync` (`kind::mxf4nvf4`, `kind::mxf8f6f4`, `m16n8k16`), `ldmatrix`, `cp.async`, and TMA (`UTMALDG`).
   - Query SM count and L2 size at runtime via `qwen4::hw::query_sm_count()` / `query_l2_bytes()` in `include/qwen4_sm120/common.cuh`; never hardcode `36` SMs or `32 MiB` L2.
   - Zero `exit()` / `abort()` calls in `include/` and `kernels/`; propagate CUDA errors explicitly via `CUDA_RETURN_IF_ERROR` / `CUDA_TRY_CLEANUP`.
   - Do **not** blindly run `clang-format` over inline PTX `asm volatile(...)` blocks — wrap them with `// clang-format off` / `// clang-format on`.
4. **Honest Benchmarks, Code Hygiene & Privacy**:
   - Performance claims require **Cold-L2 flushing (`>= 3x L2`, `>= 64–96 MiB`)** and median/CUDA-Graph timing on real hardware.
   - Never introduce milestone/sprint jargon in filenames, identifiers, or comments; use domain semantics.
   - Never commit model weights (`*.q4sm120`, `*.engram4k`, `*.gguf`, `*.safetensors`, `*.npz`), build artifacts, secrets, or personal local paths.

---

## 2. White-Box Optimization Workflow (`skills/gpu-kernel-opt/`)

1. **Physical Roofline Floor**: `python3 scripts/whitebox_diff.py floor --auto-gpu --bytes <DRAM_bytes> --flops <FLOPs>`
2. **Bilateral SASS + NCU Telemetry**: `python3 scripts/whitebox_diff.py sass ...` and `python3 scripts/whitebox_diff.py ncu ...`
3. **Single-Variable Iteration**: Change one architectural variable per iteration, verify accuracy + `0xFF` buffer poisoning + odd shapes first, then confirm Cold-L2 speedup.
4. **Experiment Ledger**: Log kept and discarded attempts with `scripts/exp_ledger.py`.

---

## 3. Mandatory Pre-PR Verification Checklist

```bash
# 0. Optional: install local pre-commit hook backed by scripts/check_repo_harness.py
bash scripts/install_git_hooks.sh

# 1. Full lint, zero-cuBLAS audit, privacy leak scan & deterministic Repo Harness gate
bash scripts/lint_all.sh

# 2. Clean CMake build (-j2 max on 15 GiB WSL2; verify 0 warnings & 0 spills)
cmake -B build_check -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 -DQWEN4_BUILD_CUBLAS_JUDGES=OFF
cmake --build build_check -j2 --target qwen4_sm120 run_q4sm120_final run_qwen4_real_opt verify_q4sm120_cuda 2>&1 | tee build_check/ptxas.log
python3 scripts/ci_check_ptxas_and_symbols.py --ptxas-log build_check/ptxas.log \
  --lib build_check/libqwen4_sm120.a --bin build_check/run_q4sm120_final --bin build_check/run_qwen4_real_opt

# 3. CPU-only self-tests (codebook, synthetic .q4sm120 smoke, server protocol, long-context harness)
python3 scripts/gen_e8p_codebook.py --verify
python3 scripts/make_smoke_q4sm120.py --verify
python3 scripts/q4sm120_chat_server.py --self-test
python3 verify/eval_long_context.py --self-test

# 4. If modifying engine / weight format, run CUDA bitwise twin + 6-layer deterministic gate
python3 verify/verify_q4sm120.py twin --cuda-bin build_check/verify_q4sm120_cuda --json
bash scripts/run_q4sm120_6layer_gate.sh \
  --model ./models/qwen4-35b-a3b.q4sm120 \
  --engram ./models/qwen4-35b-a3b.engram4k \
  --run-bin ./build_check/run_q4sm120_final --expect-layers 40
```

---

## 4. Code Style & Documentation

- **Python** (`scripts/`, `verify/`, `bench/*.py`): LF line endings, `pyproject.toml` (`ruff`), Python 3.12+, stdlib-first for serving/CLI tools, portable paths via `Path(__file__).resolve()` and env vars (`QWEN4_MODEL_DIR`, `QWEN4_ROOT`).
- **C++ / CUDA** (`include/`, `kernels/`, `bench/`): Follow `.clang-format` for host code; keep inline PTX blocks manually aligned.
- **Bilingual Docs**: Mirror headline benchmark or CLI changes between `README.md` and `README_CN.md`.
