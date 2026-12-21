# `.q4sm120` 6-Layer Zero-Trust Deterministic Verifier Guide

> **Purpose**: Guarantee zero silent bit-flips, layout/alignment bugs, Walsh-Hadamard (WHT) sign/scale mismatches, Prefill/Decode divergences, or quantization quality regressions anywhere in the `.q4sm120` v1 pipeline (`include/qwen4_sm120/q4sm120_format.h`).

---

## 1. Architecture: The 6-Layer Verification Pyramid

Every layer is independently executable via [`verify/verify_q4sm120.py`](../../verify/verify_q4sm120.py) (stdlib-first Python 3.10+, optional `numpy`), backed by our `libcudart`-only, `0 B stack / 0 spill` CUDA twin verifier [`verify/verify_q4sm120_cuda.cu`](../../verify/verify_q4sm120_cuda.cu).

| Layer | Subcommand | What It Proves (Zero-Trust Invariant) | Failure Mode Caught |
| :---: | :--- | :--- | :--- |
| **L1** | `contract` | Bit-level binary contract: `Q4SM120\0` / `Q4ENG4K\0` magic & v1 header (`4096 B`), `256 B` directory entries, strict `4096 B` alignment on every `data`/`aux`/`scale` plane, zero overlapping byte ranges, exact file size, streaming CRC32 + SHA-256 sidecar verification, bijective canonical Qwen4 tensor-set completeness (`4L = 98` or `40L = 881` tensors), zero NaN/Inf across all F32/BF16/F16/UE4M3/FP16 planes. | Truncated packs, misaligned O_DIRECT/mmap offsets, overlapping planes, missing/misnamed tensors, `0x7F` UE4M3 NaN scales, silent bit-flips. |
| **L2** | `twin` | Cross-language **Python ↔ CUDA Exact Bitwise Twin (`max_abs == 0.0`)** for `NVFP4`, `HQ2_G32`, and `HQ3_G32` across 5 adversarial matrices (Identity, Single Impulse, Extreme Outliers `1000.0 + 1e-4`, All-Negative, Odd/Non-Aligned `37×192`) + GPU WHT mathematical invariants (`WHT(WHT(x)) == x`, Parseval energy `||WHT(x)||_2 == ||x||_2`, and **Cross-Language Dot Invariance `dot(WHT_cuda(x), WHT_py(w)) == dot(x, w)`** for `wht_block=32` & `64`). | Nibble/bitplane packing bugs (`q_lo`/`q_hi` swap), E2M1/UE4M3/FP16 scale decode bugs, WHT butterfly sign or `1/sqrt(B)` scaling mismatch between packer and CUDA kernel. |
| **L3** | `sqnr` | Per-layer activation output quality: compares `Y_ref = X_calib @ W_orig^T` against `Y_q = WHT(X_calib) @ dequant(W_q)^T`, emitting `output_cos`, `SQNR_dB`, and deterministic auto-promotion flags (`PROMOTE_TO_HQ3` / `PROMOTE_TO_NVFP4`) when `output_cos < 0.990` or `SQNR_dB < 18.0 dB`. | Sensitive expert/projection weights crushed by 2.5 bpw `HQ2_G32` that require automatic promotion to 3.5 bpw `HQ3_G32` or 4.5 bpw `NVFP4`. |
| **L4** | `equiv` | Prefill vs Decode mathematical equivalence: compares `Prefill(T)` vs `T × Decode(1)` logits & 30-layer GDN recurrent states (`cos >= 0.9999`), pinpointing the exact first divergent token or GDN layer. | Prefill/Decode WHT parity bugs, Conv1D causal shift bugs, partial RoPE `0.25` offset bugs, GDN state carry discrepancies. |
| **L5** | `golden` | Golden reference comparison: exact FP64 PPL (`ref_ppl`, `ours_ppl`, `rel_ppl_pct`), mean & max `KL(P_ref || P_ours)`, Top-1 / Top-5 token agreement, and **40-layer Router Overlap@8 curve** pinpointing the exact first divergent layer. | Subtle quantization drift, MoE router weight mispacking, cascading hidden-state divergence across 40 layers. |
| **L6** | `smoke` | Zero-temperature (`temp=0`) behavioral sanity: deterministic 4/6/8-gram repetition-collapse detector + degenerate character-run guard + Needle-in-a-Haystack / exact-answer verification (English & Chinese). | Repetition loops, degenerate token collapse, silent brain-damage missed by coarse cosine metrics. |

---

## 2. Build Command (`verify_q4sm120_cuda`, Strictly `libcudart`-Only)

```bash
source $QWEN4_BENCH_DIR/env.sh
cd $QWEN4_ROOT
flock /tmp/gpu_5060ti.lock -c '
  nvcc -std=c++17 -O3 -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v \
       -Iinclude verify/verify_q4sm120_cuda.cu -o build/verify_q4sm120_cuda
'
```

Audit hard invariants immediately with `iron_judge.py`:
```bash
$HOME/.local/bin/python3.12 scripts/iron_judge.py verify \
  --ptxas-log /tmp/verify_q4sm120_ptxas.log --require-arch sm_120a \
  --audit-bin build/verify_q4sm120_cuda --audit-srcs verify/verify_q4sm120_cuda.cu
```

---

## 3. CLI Reference (All 6 Layers + End-to-End `self-test`)

```bash
PY=$HOME/.local/bin/python3.12

# Layer 1: Binary Contract & Completeness Gate (4L dev pack or 40L full pack + optional .engram4k)
$PY verify/verify_q4sm120.py contract $QWEN4_ROOT/models/qwen4_4l_dev.q4sm120 \
  --expect-layers auto --engram $QWEN4_ROOT/models/qwen4.engram4k --json

# Layer 2: Cross-Language Python <-> CUDA Exact Bitwise Twin + WHT Invariants (RTX 5060 Ti)
$PY verify/verify_q4sm120.py twin --cuda-bin build/verify_q4sm120_cuda --json

# Layer 3: Per-Layer Activation Output SQNR & Auto-Promotion Gate
$PY verify/verify_q4sm120.py sqnr --bundle-npz /tmp/calib_sqnr.npz \
  --min-cos 0.990 --min-sqnr-db 18.0 --json

# Layer 4: Prefill(64) vs 64xDecode(1) Equivalence Gate (Logits + 30L GDN States)
$PY verify/verify_q4sm120.py equiv \
  --prefill-npz /tmp/prefill64.npz --decode-npz /tmp/decode64.npz --min-cos 0.9999 --json

# Layer 5: Golden Logits PPL + KL-Divergence + 40L Router Top-8 Overlap Curve
$PY verify/verify_q4sm120.py golden \
  --ref-npz /tmp/golden_ref.npz --ours-npz /tmp/q4sm120_ours.npz \
  --max-mean-kl 0.05 --max-rel-ppl-pct 5.0 --min-top1-pct 85.0 --min-router-overlap 0.75 --json

# Layer 6: Zero-Temp Behavioral & Anti-Repetition Gate
$PY verify/verify_q4sm120.py smoke --cases-json /tmp/smoke_outputs.json --json

# Full 6-Layer Self-Test (synthesizes canonical 4L fixture + runs real CUDA Layer 2 on GPU)
$PY verify/verify_q4sm120.py self-test --cuda-bin build/verify_q4sm120_cuda --json
```

---

## 4. Verified RTX 5060 Ti (`sm_120a`) Self-Test & Real 4L Audit Results

- **Compiler & Linkage (`verify_q4sm120_cuda`, `iron_judge.py verify` PASS)**:
  - `nvcc 12.8.93 -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** across all 6 kernels (`dequant_nvfp4`: `18` regs, `dequant_hq2_g32`: `18` regs, `dequant_hq3_g32`: `20` regs, `wht32`: `20` regs, `wht64`: `20` regs, `wht_dot`: `29` regs; `0` barriers).
  - `ldd`: ONLY `libstdc++`, `libgcc_s`, `libc`, `libm` (+ static `libcudart`); ZERO 3rd-party libs; `oom_kill = 0`.
- **Layer 1 (`contract`) on REAL `$QWEN4_ROOT/models/qwen4_4l_dev.q4sm120`** (`1,966,567,424 B`):
  - **PASS** — `98/98` canonical 4L Qwen4 tensors (0 missing, 0 extra, 0 shape/layer_id mismatches), `0` overlapping byte ranges, `gpu_arena_bytes = 1,680,461,824 B` exact match, **`0` NaN/Inf** across all F32/BF16/F16/UE4M3/FP16 planes, sidecar SHA-256 exact match (`860035b1...`, CRC32 `60ad79d7`). Synthetic 4L + `.engram4k` sidecar also **PASS**.
- **Layer 2 (`twin`) Live on RTX 5060 Ti**:
  - **Exact Bitwise Dequant Identity**: **`15/15` PASS (`max_abs == 0.0`, `non_finite == 0`)** across all 5 adversarial matrices (`identity`, `single_impulse`, `extreme_outliers`, `all_negative`, `odd_nonaligned_37x192`) × all 3 dtypes (`NVFP4`, `HQ2_G32`, `HQ3_G32`).
  - **WHT-32 (`37×192`)**: Involution `max_abs = 7.15e-7`, Parseval rel err `1.4e-8`, Py↔CUDA `max_abs = 9.54e-7`, Cross-Language Dot Invariance `dot(WHT_cuda(x), WHT_py(w)) == dot(x, w)` rel err = **`1.87e-7`** (**PASS**).
  - **WHT-64 (`37×192`)**: Involution `max_abs = 7.15e-7`, Parseval rel err **`1.0e-9`**, Py↔CUDA `max_abs = 9.54e-7`, Cross-Language Dot Invariance rel err = **`2.04e-7`** (**PASS**).
- **Layers 3–6 Self-Tests**:
  - **L3 (`sqnr`)**: Clean WHT-64 `HQ3_G32` (`output_cos = 0.992132`, `SQNR = 18.043 dB` → `OK`) + degraded `HQ2_G32` deterministically flagged `PROMOTE_TO_NVFP4` (**PASS**).
  - **L4 (`equiv`)**: Clean `16`-token + `30`-layer GDN equivalence (`cos = 1.0`) + injected Layer-11 GDN divergence localized cleanly (`first_divergent_gdn_layer = 11`) (**PASS**).
  - **L5 (`golden`)**: Clean PPL/KL/Top-1/40L Router Overlap@8 (`1.0`) + injected Layer-17 router divergence localized cleanly (`first_divergent_layer = 17`) (**PASS**).
  - **L6 (`smoke`)**: English & Chinese Needle-in-a-Haystack exact checks PASS + 8× N-gram repetition collapse deterministically caught (**PASS**).
