# Independent Open-Source Readiness Review — `qwen4-sm120`

- **Reviewer**: `claude-reviewer` (read-only; this file is the only file written)
- **Scope**: core kernels, public headers, loader/daemon/server host code, `CMakeLists.txt`, `scripts/lint_all.sh`, `README.md` / `README_CN.md` / `CONTRIBUTING.md`, privacy and license hygiene, and benchmark claims checked against `docs/whitebox/VERIFICATION_REPORT.md`, `fp8_qsa_diff.md`, `http_serving_vs_oss_report.md` and `q4sm120_final_release_report.md`.
- **Inputs**: final state after `oss-distill` (#106), `sass-gdn` (#107) and `diff-tool` (#105) posted `[done]`. I ran no GPU jobs. Evidence comes from static reading, `git add -n .`, and grep scans.
- **Ground rule respected**: zero cuBLAS/CUTLASS/FlashInfer in the core is a design goal. It is not counted against the project anywhere in this review.

---

## 1. Executive Verdict

### Open-Source Readiness Score: **6.0 / 10** at first pass → **8.5 / 10** after the fix passes (all 6 P0 closed; see §7 Second-Pass Re-Audit)

**What deserves respect (and will earn it from GPU-MODE readers):**
- This is real `sm_120a` engineering, not a wrapper. It includes a persistent warp-specialized TMA + `mma.sync.kind::mxf4nvf4` NVFP4 GEMM with `setmaxnreg` 48/224 producer/consumer split and an mbarrier full/empty ring. It also has a single-launch chunked Gated-DeltaNet prefill with a cp.async fetcher warp, an in-SMEM WY-solve prep warpgroup and register-carried state; on-the-fly HQ2/HQ3→E4M3 decode through `PRMT` register LUTs feeding `QMMA.SF`; and DP4A Q8 decode GEMVs. The kernel work is genuinely frontier.
- The measurement culture is better than in most OSS inference repos: cold-L2 flushes, CUDA-Graph medians, `0xFF` output poisoning, odd/adversarial shapes, `ptxas -v` zero-spill gates, SASS instruction-mix audits, and a 6-layer verifier pyramid with injected-fault tests.
- The headline micro-kernel numbers hold up on their own terms. NVFP4 reaches `332.3 TF`, which is `98.65 %` of a native cuBLASLt kernel on the same shape, bit-exact vs `v7`. GDN 8K prefill runs in `0.824 ms` at `cos ≥ 0.99999`.
- On the same `UD-IQ2_XS` GGUF file, decode/prefill beats `ik_llama.cpp`. That is the most defensible apples-to-apples result in the repo.

**What will get the launch torn apart if shipped as-is:**
1. Private paths and the Windows user ID still sit in files that `git add .` will commit. `lint_all.sh` reports green only because it never scans `docs/` or the root markdown files.
2. ggml's `IQ2_XS` / `IQ2_S` / `IQ3_XXS` grid tables are copied verbatim into 3 files with no MIT notice. The `E8P` codebook is an opaque base64 blob with no stated origin.
3. Three README framings are apples-to-oranges, and r/LocalLLaMA will spot them within minutes:
   - "**162 % of cuBLASLt**" FP8. The referee was an **`sm89_xmma` Ada fallback kernel**.
   - TTFT vs **cold-process CLI** runs.
   - Decode tok/s **with lossless SAM speculation on** vs baselines without it, plus a statistically meaningless Top-1 "win" (n = 438).

---

## 2. Frontier GPU Infra Code Review

### 2.1 Genuine strengths (cite these proudly)

| Area | Evidence | Why it is good |
| :--- | :--- | :--- |
| NVFP4 persistent WS-TMA GEMM | `kernels/gemm_nvfp4_wb.cu:285-660` | Clean producer/consumer roles: one elected TMA thread, 8 MMA warps, `empty` arrive count = 8 warps with one elected lane each. The phase bookkeeping stays consistent across persistent tiles. Scale-factor slots double-buffer at half the code rate (`SF_BYTES==32`), and the slot-reuse safety follows from in-order per-warp `empty` arrivals. The register budget is exactly legal (128×48 + 256×224 = 63 488 ≤ 64 K). The epilogue is serialized through named `bar.sync 1, 256`, so the 4 exiting producer warps never deadlock a `__syncthreads`. |
| Driver-free TMA descriptors | `gemm_nvfp4_wb.cu:31-45` | `cuTensorMapEncodeTiled` is resolved through `cudaGetDriverEntryPoint`, so there is no `-lcuda` link. Good engineering for the libcudart-only rule. |
| Tail-safe dispatch | `gemm_nvfp4_wb.cu:935-965` | `K%512` → SF32 TMA, `K%256` → SF16 TMA, `K%64` → cp.async fallback. The even-k-tile invariant needed by the 2×-unrolled consumer (`:566`) is enforced on the host. |
| GDN WB prefill | `kernels/gdn_prefill_wb.cu:389-654` | 5-stage ring with `cp.async.mbarrier.arrive.noinc`. The decay math is fully chunk-local (`exp(g_r − g_c)`, `exp(G_last − G_i)` ≤ 1, `:594-640`), so there is no overflow. Tails are masked mathematically (zero-fill + `q/k_factor=0` + `beta=0`), with no branches in the hot loop. Q/K go through pow2-scaled FP16, which is lossless on the exponent. |
| Hadamard contract | `include/qwen4_sm120/q4sm120_format.h:245-251` | Orthonormal, symmetric `H_B` gives `(xH)·(wH) = x·w` with zero inverse transform. Documented in the format header itself. |
| FP8 grouped MoE prefill | `kernels/q4sm120_prefill_fp8.cu:155-301, 344-424` | Register `PRMT` LUT decode of 2/3-bit codes straight to E4M3, with UE8M0 split of the fp16 group scale. Warp-scan tile builder. Per-row results do not depend on the atomic scatter order, which is why the "bitwise deterministic" claim survives the `atomicAdd` permutation at `:421`. |
| CPU SAM drafter | `include/qwen4_sm120/cpu_suffix_drafter.hpp:47-308` | Correct online suffix-automaton construction (clone + redirect). The flat arena has no runtime allocation. Every stored `last_pos/prev_pos` is a genuine end position, so proposals are always exact substring continuations. The "lossless" claim is sound under greedy verification. |
| Format contract | `q4sm120_format.h:98-186` | Fixed 4 KiB header, 256 B entries, `static_assert`ed sizes, 4 KiB-aligned planes for O_DIRECT. The Python packer's `struct` layouts (`scripts/pack_q4sm120.py:681,731`) match. |

### 2.2 Subtle technical risks (none block launch by themselves; all show up in a serious code review)

| # | Location | Finding | Severity |
| :-- | :--- | :--- | :--- |
| R1 | `kernels/q4sm120_final_engine.cuh:456-480` | **Real C++ data race (UB) in the Engram L1 cache.** The direct-mapped `L1Slot{tag_plus1, raw[72]}` is read and written by 8 worker threads with plain non-atomic loads/stores. The "double tag check" (`:460`/`:463`) is a seqlock with no atomics or fences, so the compiler may fold the second load. Two distinct rows that hash to the same slot, or the same row appearing twice in a prefill batch, can produce a **torn 72 B row**: silent embedding corruption, not a crash. The comment "benign race-free" is wrong. Fix: `std::atomic<uint64_t>` tag with acquire/release seqlock (version before/after), or per-thread slot partitioning. | P1 |
| R2 | `q4sm120_final_engine.cuh:482,504` | `pread` failure silently zero-fills the Engram row (`memset`). An I/O error shows up as quality degradation, not as an error. At minimum count and log it; better, fail the request. | P1 |
| R3 | `kernels/q4sm120_engine.cuh:1008-1082` | **Model loader trusts the file.** No bound on `num_tensors` (`entries.resize(header.num_tensors)` can request terabytes). No check that `*_offset + *_bytes ≤ file size`. No check that `data_bytes` matches `shape × dtype`. No guaranteed NUL in `name[128]`, so `strcmp(e.name, …)` at `:1027` and `std::string(e.name)` at `:1082` can read out of bounds. Kernels then trust `shape`, which can lead to GPU OOB. GGUF loaders have had CVEs for exactly this class of bug, and anyone who downloads a third-party `.q4sm120` is exposed. | P1 |
| R4 | `bench/run_q4sm120_final.cu:242-246` | **Silent prompt truncation.** When `P ≥ max_seq−4` the daemon keeps only the trailing `max_seq−64` tokens. That drops the system prompt and ChatML header without telling the OpenAI client. Return an error, or at least emit a warning field. | P1 |
| R5 | `q4sm120_final_engine.cuh:83-86` | RoPE uses `__sincosf(pos * freq)`. The fast intrinsic's error grows with the argument, and at `pos ≥ 4K`, `freq = 1` the angle is thousands of radians. This is fine for the advertised 2–4K context but degrades for long context. Use `sincosf` (full range reduction) or reduce the angle with `fmodf(angle, 2π)` computed in higher precision. | P1 (before any long-context claim) |
| R6 | `q4sm120_prefill_fp8.cu:172-186` | The FP8 prefill path re-quantizes the weight levels `{0.5,1.5,2.5,3.5}·m` (`m ∈ [1,2)`) to E4M3 (3-bit mantissa, roughly 3 % worst-case relative rounding per level). It also quantizes activations to MXFP8 with power-of-2 UE8M0 scales (`:276-301`), losing up to ~1 bit of headroom. Decode uses the exact `(q−1.5)·s`. **Prefill and decode therefore see different weights.** That is a plausible contributor to the `L4_equiv` result (`mean_cos 0.9918`, `top1 92.2 %`), which `VERIFICATION_REPORT.md §10.2` attributes only to MoE routing-boundary flips. Run `L4_equiv` with `--prefill-mode fp8` vs `bf16` and publish both. | P1 |
| R7 | `gemm_nvfp4_wb.cu:147-159`, `gdn_prefill_wb.cu:145-160` | Unbounded `mbarrier.try_wait` spin loops. Any tx-byte mismatch introduced by a future edit becomes a silent GPU hang (and under WDDM, a TDR). Add an opt-in debug build (`-DQWEN4_DEBUG_HANG`) that `trap`s after N iterations and prints block/stage/phase. | P2 |
| R8 | `include/qwen4_sm120/common.cuh:11-20`; `gemm_nvfp4_wb.cu:38-41,936-939` | The library calls `std::exit()` on errors (`CUDA_CHECK`, bad `K`, TMA encode failure), which is unacceptable for an embeddable library or a long-running server. Return `cudaError_t` or status codes from public entry points and keep `exit` in `bench/`. | P1 |
| R9 | `gemm_nvfp4_wb.cu:32,48,895`; `gdn_prefill_wb.cu:961` | Function-local `static` caches (`pfn`, `sm_count`, `configured`) are neither thread-safe nor per-device. `cudaFuncSetAttribute` and the SM count are per device, so multi-GPU or multi-threaded hosts break. The TMA descriptors are also re-encoded on the host for every GEMM call; cache them by `(ptr, M, N, K)`. | P2 |
| R10 | `gemm_nvfp4_wb.cu:35` | `cudaGetDriverEntryPoint` is **deprecated in CUDA 13** in favour of `cudaGetDriverEntryPointByVersion(sym, &fn, 12000, …)`. A one-line fix that future-proofs the "CUDA 12.8+" claim. | P1 |
| R11 | `include/qwen4_sm120/cpu_suffix_drafter.hpp:143` | The clone edge copy silently `break`s when the arena is full, which would leave a corrupt SAM. The theoretical 3N−4 bound makes this unreachable, but the global guard at `:115` (`edge_count_ + 64`) does not cover a clone with more than 64 out-edges. Assert instead of truncating. Also: `reset()` has two identical branches (`:99-105`); the EMA initial values differ between the constructor (`0.70/0.70`, `:401-402`) and `reset()` (`0.80/0.72`, `:336-337`); `ema_sam_alpha_` is never used for a decision; the header claims C++20 but builds as C++17 via CUDA. | P2 |
| R12 | `q4sm120_format.h:24-26,134,162` | The `#ifdef __cplusplus` namespace guard suggests the header is C-compatible, but it uses `constexpr`, `alignas`, `static_assert` and references, so it is C++-only. Comments claim `reserved[4096-160]` / `reserved1[24]` pad to the exact size, but the real field sums are 152 B / 248 B; `alignas(64)` silently supplies 8 bytes of implicit padding in each struct. It is correct today because the packer zero-pads, but the "exact" comments are wrong. Make the padding explicit so any compiler or language binding reproduces it. | P2 |
| R13 | `scripts/q4sm120_chat_server.py:478,485,587,522,531` | `Access-Control-Allow-Origin: *` with no auth. Any web page the user visits can drive the local GPU through text/plain "simple" POSTs. `Content-Length` and `max_tokens` are unbounded. `temperature`, `top_p` and `stop` are silently ignored (greedy only). User `content` containing `<|im_start|>` is tokenized as real special tokens, which allows role injection. `/health` exposes the binary path (`:499`). | P1 |
| R14 | `scripts/q4sm120_chat_server.py:118-125` | When `tokenizers` is not installed, every request spawns a Python subprocess and passes the whole prompt as one `argv` string. Linux caps a single argument at 128 KiB (`MAX_ARG_STRLEN`), so long prompts fail with `E2BIG`. Pass the text over stdin, or make `tokenizers` a hard requirement. | P2 |

---

## 3. `[P0 Must-Fix Before Public git push]` — **6 blockers**

### P0-1 — Privacy leaks in files that **will** be committed, plus a false-green lint
`git add -n .` (165 files) **includes** `env.sh`, `AGENTS.md`, `HANDOFF.md`, `LEARNING_TREE.md`, `LEARNING_GRAPH.html`, all of `docs/whitebox/*.md` and `verify/golden_corpus.json`. Remaining hits for the Windows user ID / Windows home-directory paths / WSL `/mnt/c` home mounts / the private bench tree / the private reference repo name (patterns intentionally not reproduced here so this report does not leak them itself; `lint_all.sh` gate [4] already holds the regexes):
- `env.sh:5`: `export QWEN4_WIN_ROOT="<wsl-mount-of-windows-home>/Desktop/qwen4-sm120"` (real Windows user ID in the file).
- `docs/whitebox/VERIFICATION_REPORT.md` (9 hits, e.g. `:8` contains the full Windows home-directory path), `http_serving_vs_oss_report.md` (9), `q4sm120_engine_report.md` (5), `q4sm120_format_spec.md` (4), `qwen4_real_opt_report.md` (4), and 15 more docs files. `docs/decode_opt_verification.md` (2). `HANDOFF.md` (8). `AGENTS.md` (1). `verify/golden_corpus.json` (1).
- C++ defaults: `include/qwen4_sm120/moe_system.cuh:12`, plus legacy `bench/*.cu` (`run_qwen4_real.cu`, `bench_cpu_suffix_drafter.cu`, `bench_q4sm120_mtp.cu`, …). `lint_all.sh` only *warns* on these.
- **Root cause**: `scripts/lint_all.sh:268-297` limits the strict scan to `scripts/ verify/ skills/ bench/*.py` and 6 root files. `docs/`, `HANDOFF.md`, `AGENTS.md`, `LEARNING_*` and `env.sh` (warn-only) are not strict-scanned, so "`0 leaks`" is a scope artifact.
- **Fix**: (a) sanitize docs with sed (private bench-tree root → `$QWEN4_BENCH_DIR`, private repo roots → `<repo>`). (b) Decide what happens to the personal and teaching files. Recommendation: exclude `AGENTS.md`, `HANDOFF.md` and `env.sh` (or ship a sanitized `env.example.sh`), and move `LEARNING_TREE.md` + `docs/visuals/` under `docs/learning/` only if they are sanitized and intended to be public. (c) Make the leak scan strict over **every tracked text file** (drive it from `git ls-files`), not a hand-picked list.

### P0-2 — Verbatim ggml tables shipped without the MIT notice
- `kernels/qwen4_real_kernels.cu:24,155,414`, `kernels/qwen4_real_decode_opt.cu:21,152,411` (plus sign/mask tables at `:446,684,753`) and `kernels/qwen4_real_prefill_opt.cu:30,161,420` contain the `iq2xs_grid[512]`, `iq2s_grid[1024]` and `iq3xxs_grid[256]` constants (`0x0808080808080808ULL, …`) **copied verbatim from ggml** (`ggml-common.h`, MIT, © The ggml authors).
- MIT requires the copyright and permission notice in "all copies or substantial portions". README §7 (`README.md:241`) only says the project "implements standard public GGUF/GGML block layouts", which does not satisfy that.
- **Fix**: add `THIRD_PARTY_NOTICES.md` with ggml's MIT text, add a header comment above each table (`// Derived from ggml (MIT), https://github.com/ggml-org/ggml — see THIRD_PARTY_NOTICES.md`), and credit llama.cpp's Q8_1 + DP4A MMVQ design used in `q4sm120_decode_turbo.cu:204-315`.

### P0-3 — `E8P_G64` codebook provenance is undocumented
- `kernels/q4sm120_e8p_v2.cuh:33-35` and `scripts/pack_q4sm120_v2_proto.py:28-35` embed a 2 048 B codebook as a zlib+base64 blob, with a SHA but **no generator and no origin**.
- The name and the "idx + 8 sign bits" structure come from **QuIP#**. The QuIP# reference code (`quip-sharp`) is GPL-3.0. If any part of this table was derived from that code, it cannot ship under MIT.
- "Spherical lattice" is also unverifiable for a `uint8 ∈ [10..127]` table: E8P proper is built from E8 half-integer lattice points.
- **Fix**: commit the script that produced the codebook (k-means or lattice enumeration plus seed) and state clean-room provenance in `THIRD_PARTY_NOTICES.md`. Otherwise, rename it to something like "learned 8-D sign-symmetric VQ (QuIP#-inspired)".

### P0-4 — "2× FP8 GEMM = **162 %** of cuBLASLt" compares against an Ada fallback kernel
- `README.md:64`: `166.63 TF`, "`162%` live `cuBLASLt` (`102.88 TF`)".
- `docs/whitebox/fp8_qsa_diff.md:14` shows the referee ran `sm89_xmma_gemm_e4m3bf16_e4m3f32_…_cublas`, an **Ada (sm_89) kernel without the block-scaled `mxf8f6f4` path**. The 1.6× is a hardware-path difference, not kernel quality.
- The same doc shows the fair reference: **QuACK `168.84 TF` boost / `161.88 TF` base**. So v6a is **98.7 % of QuACK at boost and 91.3 % at base clocks** (`147.78 TF`). `166.63` is also a boost-clock number, while the NVFP4 row uses cold-L2 graph medians.
- HN will say "you beat a fallback kernel".
- **Fix**: rewrite the row as "`166.6 TF` boost / `147.8 TF` base = **98.7 % / 91 % of QuACK (CuTe-DSL)**; cuBLASLt 12.8 dispatches an sm_89 FP8 kernel on sm_120 (`102.9 TF`)". The same fix applies to `README_CN.md`.

### P0-5 — Headline serving table (Table A) mixes regimes
`README.md:30-44`:
1. **TTFT vs cold-process CLI.** `ik_llama.cpp` shows `444–654 ms` TTFT on 32–256-token prompts, yet its own `PP512` is `1 439 tok/s`, so the true prefill is about 20–180 ms. Footnote 2 admits that CLI TTFT "includes first-eval warmup". Each `llama-cli` run is a fresh process (`bench/bench_http_vs_oss.py:445-517`) compared against a warm persistent daemon. **Fix**: rerun with `llama-server` / `ik_llama.cpp` server through the *same* `bench_http_vs_oss.py client`, or remove TTFT for the CLI engines.
2. **Speculative decoding is not disclosed in the decode column.** The server runs with `--spec sam` (`README.md:158`), and `cpp_refactor 258.3 tok/s` is mostly the SAM effect (`89.7 %` acceptance). The CLI baselines ran without llama.cpp's own `--lookup`/n-gram speculation. **Fix**: label the column "decode (Ours: lossless SAM spec ON)" and add a `--spec off` row. The verified spec-off figure is `149.91 tok/s` (`VERIFICATION_REPORT.md:415`).
3. **Warm L1 numbers are bold; independently verified cold numbers sit in parentheses.** The verifier reproduced `50.2–56.6 ms / 130.7–138.9 tok/s` cold and `179.6 ms / 255.9`, `620.4 ms / 201.9` (`VERIFICATION_REPORT.md:442-445`). The bold `76.6 ms / 258.3` and `511.9 ms / 203.2` come from a single author run in `http_serving_vs_oss_report.md:22`. Lead with the independently verified numbers.
4. **Host RAM**: `ik_llama.cpp 11.7 GiB` is mostly mmap'd file pages counted in RSS. Either rerun with `--no-mmap` or footnote it as file-backed. Otherwise the "8.8× lower host RAM" framing is attackable.

### P0-6 — Quality parity is missing or spun
- Table A compares tok/s across **three different quantizations** (`.q4sm120 v1` at PPL `5.790`, EXL3 ~3.35 bpw at unknown PPL, `UD-IQ2_XS` at PPL `5.042`) with **no quality row**. Add PPL/KL on the same corpus for every engine, or at least bpw and file size.
- `README.md:230` (and `:57`) bolds "**higher ground-truth Top-1 (`65.30 %` vs `64.61 %`)**". On n = 438 tokens that difference is **3 tokens**. The 95 % CI is ±4.5 points (√(0.65·0.35/438) ≈ 2.3 %). It is not significant and reads as spin next to a **+14.8 % PPL regression**. Drop it, or print it with its CI.
- `README.md:230`: "Pure-PyTorch FP32 cross-verification … **proved zero engine bugs**". It actually proved router agreement on L0–L20 for one corpus. Say exactly that.
- `README.md:69,230`: the E8P "`+0.76–0.80 dB`" was measured on `blk.40` **Q4_K-requantized** weights (`VERIFICATION_REPORT.md:353`), not the official FP8 routed experts. Add that caveat.
- A 438-token golden corpus is far too small for PPL claims. At minimum, add a ≥100 K-token wikitext-2/C4 PPL in the follow-up (P1).

---

## 4. `[P1 High-Value Polish]` (biggest gains for stars and outside reproducibility)

1. **CPU-only GitHub Actions CI** (no GPU needed). Run `bash scripts/lint_all.sh`, `q4sm120_chat_server.py --self-test`, and `cmake --build` inside `nvidia/cuda:12.8.x-devel-ubuntu24.04` with a ptxas `0 spill` parser and an `nm -u` forbidden-symbol gate. A green badge on a zero-cuBLAS repo is very persuasive. Turn on `-Werror` once the remaining GCC-14 warnings reported in #107 are fixed (`-Wrestrict`, `-Wclass-memaccess`, `-Wcomment`).
2. **Tiny synthetic `.q4sm120` generator** (random weights, 2 layers, small vocab) so anyone can run the engine, verifier and server end-to-end in under a minute without 25 GB of downloads.
3. **Make the Engram dependency explicit in the Quickstart.** Even the "official FP8" path (`README.md:138-141`) needs the **Unsloth `UD-IQ2_XS` GGUF shard 2** to build `.engram4k`. Say whether the engine runs without it, and how. "Lossless `IQ4_NL`" (`README.md:84`) is lossless only relative to that GGUF; vs the official weights it is a ~4.5-bit quantization. Better still, pack the PLE table from the official checkpoint.
4. **Fix Quickstart inaccuracies.**
   - `README.md:112` says CMake **3.24+**, but `CMakeLists.txt:1` requires **3.28**.
   - `README.md:111` lists **RTX 5070**, which has **12 GB**, under "≥ 16 GB".
   - State "tested only on RTX 5060 Ti 16 GB". 5070 Ti/5080/5090 are untested, and their 70/84/170 SMs change the persistent-grid and tile heuristics.
   - `README_CN.md` has no GPU list; keep the two READMEs in parity.
5. **Benchmark consistency.**
   - Decode range `160.5–166.3` (`README.md:54`) omits the verified `d=2048 = 147.17 tok/s`.
   - `ik_llama.cpp` decode is `95.97` in Table B but `82.5–89.2` in Table A; explain why (llama-bench `TG128` vs CLI prompts).
   - GDN "1.90× vs Infernix" should also state "1.33× vs Infernix fp16-acc (`1.096 ms`)".
   - "`111.1 %` D2D" (`README.md:67`) needs a footnote: D2D is a copy (read + write), so a read-only stream can exceed it.
   - "SAM + `T=3` MTP" (`README.md:68`): make clear that no trained MTP head is wired into the shipped path yet (the roadmap says so).
6. Implement the code-risk fixes **R1 (Engram race), R3 (loader hardening), R4 (silent truncation), R8 (no `exit` in the library), R10 (CUDA 13 entry point) and R13 (server CORS/auth/limits)**.
7. **Run `L4_equiv` in both `--prefill-mode fp8` and `bf16`** (R6) and publish the delta.
8. **`.gitattributes`** (`* text=auto eol=lf`, `*.sh eol=lf`, `*.cu linguist-language=CUDA`). The canonical tree is a Windows checkout (`git init` with zero commits, WSL copy not a repo). Without this, `core.autocrlf` can corrupt `.sh` files on the first push.
9. **Golden reference reproducibility.** `verify/golden_ref_ud_iq2xs.npz` is ignored by `*.npz`. Either ship it via a Release asset with a SHA, or state that `L5_golden` uses only the compact JSON.
10. **Curate the repository surface.** There are 14 Stage 1–5 learning kernels (`gemv_bf16_v0…v4`, …), 3 engine binaries (`run_qwen4_real`, `run_q4sm120`, `run_q4sm120_final`) and 25 TUs in one static library. Mark one flagship path in the README and move the teaching ladder to `learn/`; it is excellent material but it confuses first-time readers.
11. `CONTRIBUTING.md:63`: `… && exit 1 || echo "CLEAN"` closes the contributor's interactive shell. Use `! nm -u … | grep -qiE '…'`.
12. `README.md:102` says linkage is "verified automatically by `scripts/lint_all.sh` and `nm -u`/`ldd`". `lint_all.sh` does only a regex include/symbol scan (`:189-242`). Either add the `nm`/`ldd` step to lint/CI or reword.

---

## 5. `[P2 Future / Roadmap]`

- Continuous batching / multi-stream daemon with a paged QSA KV cache; real sampling (`temperature`, `top_p`, `stop`) with SAM verification generalized to rejection sampling.
- A stable C API (`q4sm_status_t`) plus thin Python bindings, so the engine can be embedded without the stdin/stdout daemon protocol.
- Debug-hang watchdog for mbarrier waits (R7); per-device, thread-safe kernel config and TMA descriptor caches (R9).
- Make the `.q4sm120` padding explicit and add a `header_crc32` / `file_sha256` field to the header (R12).
- Long-context work: accurate RoPE (R5), QSA KV sizing beyond 4K, chunked-prefill scheduling.
- Per-SKU tuning tables for 5070 Ti/5080/5090 (SM count, L2 size) and an `sm_121` (GB10) feasibility note.
- Standard evals: wikitext-2 PPL, a small `lm-eval` subset, and KL vs the official FP8 model on ≥100 K tokens, for v1 and v2.
- Publish the full v2 (`E8P_G64` + promoted `HQ3` + `blk.40` MTP) repack with an end-to-end PPL table before claiming the v2 quality fix.

---

## 6. Launch & Positioning Advice

1. **Lead with the craft, not the leaderboard.** Title idea: *"A from-scratch, libcudart-only Qwen-MoE engine for consumer Blackwell (sm_120a): NVFP4 TMA GEMM at 98.7 % of cuBLASLt, single-launch GatedDeltaNet prefill, all kernels 0-spill."* GPU-MODE and HN reward white-box depth. Link the SASS/NCU diff reports and the verifier pyramid in the first paragraph.
2. **Put your most defensible comparison first.** That is the *same-file* `UD-IQ2_XS` GGUF vs `ik_llama.cpp` (decode `~114–123` vs `96`, PP512 `~2.6–2.8 K` vs `1.4 K`). Same weights, same GPU: nobody can call it apples-to-oranges.
3. **Present `.q4sm120` as a quality/speed trade-off, with the quality cost up front.** For example: "`+14.8 %` PPL vs UD-IQ2_XS in v1 for 1.4× faster decode and 3× faster prefill; v2 targets the gap." r/LocalLLaMA forgives a disclosed trade-off and punishes a hidden one.
4. **Report speculative and non-speculative decode separately, every time.** Call SAM what it is: prompt-lookup-style lossless drafting that shines on code edits and RAG copy-through and gives about 1.0× on prose (`VERIFICATION_REPORT.md:346`).
5. **Use server-vs-server for TTFT**: `llama-server` and `ik_llama.cpp` server through the identical client and prompts, publishing the exact command lines and commit hashes of every baseline.
6. **Name the hardware scope bluntly**: "Tested only on RTX 5060 Ti 16 GB, CUDA 12.8, WSL2 / Linux. Other sm_120 cards are expected to work but untested." Invite reports from 5070 Ti/5080/5090 owners. That turns a limitation into community engagement.
7. **Credit generously**: ggml/llama.cpp (IQ grids, Q8_1 + DP4A), QuIP# (E8P idea), QuACK and Infernix (referees), FLA (chunked GDN formulation), and the Qwen team (model and license). Generous credit is the cheapest credibility you can buy.
8. **Ship an asciinema or GIF** of `curl -N` streaming at roughly 150 tok/s on a 5060 Ti, next to `nvidia-smi` showing a 14.4 GiB footprint. Concrete beats tables.

---

---

## 7. Second-Pass Re-Audit (after fix passes #119 `oss-distill`, #120 `sass-gdn`, #121 `diff-tool`)

### Revised Score: **8.5 / 10**. All 6 P0 blockers are **closed**.

| P0 | Status | Evidence I checked myself (read-only) |
| :-- | :---: | :--- |
| P0-1 Privacy | **CLOSED** | I re-ran `bash scripts/lint_all.sh` in WSL2: `LINT_ALL_PASS (0 failures, 0 warnings)`, 168 files strict-scanned. My own grep over all non-ignored files finds no Windows user ID, no Windows home paths and no `/mnt/c` home mounts. The only remaining hits are the *relative sibling-directory default* (`$REPO/../<bench-dir>`) behind `$QWEN4_BENCH_DIR` (e.g. `env.sh:7`, `scripts/q4sm120_chat_server.py:39`). That is not a leak. `git add -n .` = 170 files, with no models, builds, logs or `experiments/`. |
| P0-2 ggml notice | **CLOSED** | `THIRD_PARTY_NOTICES.md §1` carries the verbatim MIT text. Its copyright line `2023-2026 The ggml authors` matches upstream `llama.cpp/LICENSE` (I checked independently). `sass-gdn` reports attribution comments above every grid table in the 3 `qwen4_real_*.cu` files. |
| P0-3 E8P provenance | **CLOSED** | The old opaque blob was replaced. `scripts/gen_e8p_codebook.py --verify` (deterministic float64 NumPy, `default_rng(120)`, Lloyd-Max from a `{1,3,5,7}^8` init) reproduces **SHA `e5eeb029…`** byte-for-byte in all 3 copies (`.cuh`, `.cu`, `pack_q4sm120_v2_proto.py`). I ran it myself and got PASS ×3. The dependent numbers were re-measured (`+0.763/0.781/0.798 dB`, `34.53 µs`, `1.398×`). |
| P0-4 FP8 framing | **CLOSED** | `README.md:76` now reads 98.7 % boost / 91.3 % base of QuACK and discloses the cuBLASLt `sm89_xmma` fallback. |
| P0-5 Serving table | **CLOSED** | HTTP/SSE (B1) and bare CLI (B2) are separate tables, and CLI TTFT is omitted. "Lossless SAM Spec ON" is in the column header, with the `--spec off 149.91` CLI reference correctly labelled (`README.md:58`). The verifier's cold-L1 numbers are bold and warm runs are in parentheses. The mmap RSS footnote is there. The same-file GGUF comparison now leads §1. |
| P0-6 Quality | **CLOSED** | PPL is shown in-table (`README.md:32-36,49`). Top-1 is described as "statistically tied, ±4.5 % CI", and the "proved zero engine bugs" phrase was replaced with the exact measured facts. The `blk.40 Q4_K` SQNR caveat is present (`README.md:84`). |

**Code-risk fixes I spot-checked:**
- R1 Engram race: a 256-way `std::mutex` stripe indexed by the slot index, so the same slot always maps to the same lock. It is held only across the tag check and the 72 B copy, never across `pread` (`q4sm120_final_engine.cuh:365-374,498-524`). Correct.
- R2 I/O errors are now counted and propagated as `ERROR engram_io_error`.
- R3 loader hardening has 3/3 negative tests reported.
- R4 overlong prompts now return `ERROR prompt_too_long`.
- R13: CORS is opt-in, request body capped at 2 MiB, `max_tokens ≤ 4096`, ChatML injection stripped, a decoding notice is sent, and `/health` no longer exposes the binary path. I re-ran `--self-test` myself: PASS.
- `.gitattributes` enforces LF. `make_smoke_q4sm120.py` is present.
- `README.md` fixes: CMake 3.28+, a "tested only on RTX 5060 Ti" scope statement, and an explicit Engram sidecar requirement (`README.md:126-148`).

### Residual items (none block a push; fix within the first week)
1. **`THIRD_PARTY_NOTICES.md §3` is now inaccurate.** It says the codebook is "generated … from mathematical E₈ lattice shells (D₈ ∪ (D₈ + ½·1))". The generator actually uses a `{1,3,5,7}^8` odd-integer init followed by Lloyd-Max on `|N(0, I₈)|` samples. The result is a *learned sign-symmetric 8-D VQ*, not E₈ lattice points. `README.md:81` already words it correctly. Align §3 with it, and consider dropping "lattice" from the `E8P` comment at `q4sm120_format.h:68`.
2. **Stale docs after the codebook swap.** `docs/whitebox/q4sm120_v2_e8p_mtp_spec.md:21,30,79` and `VERIFICATION_REPORT.md:357,389` still cite the old SHA `615ceb03…` and `1.342× / 35.97 µs`. Add an erratum line pointing to the re-measured values.
3. **Personal teaching files are still in the commit set.** `AGENTS.md`, `HANDOFF.md`, `LEARNING_TREE.md`, `LEARNING_GRAPH.html` and `env.sh` are sanitized but still personal collaboration files. Keeping them is the owner's call; moving the learning material under `docs/learning/` would read cleaner for outsiders.
4. **`gen_e8p_codebook.py --verify` needs `numpy`**, which the system `python3` lacks on the reference WSL2 box. The README says so (`README.md:127`), but Step 1 calls it a "zero-download" smoke test. Suggest a `requirements-dev.txt`.
5. **The CLI table PPL label is ambiguous.** "`438t` Golden PPL `5.042`" next to `ik_llama.cpp`/`llama.cpp` (`README.md:62`) was computed by *our* same-file runner on that GGUF. Label it as such.
6. Still-open P1 items from §4: CPU-only GitHub Actions CI, R5 RoPE range reduction, R6 fp8-vs-bf16 `L4_equiv`, R8 removing `std::exit` from the library, R10 `cudaGetDriverEntryPointByVersion`, `llama-server` server-vs-server TTFT, and wikitext-scale PPL.

*Review complete. Read-only constraint honoured: no source, script, build or README file was modified.*
