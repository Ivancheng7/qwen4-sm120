# Qwen4-35B-A3B Live OpenAI HTTP/SSE Serving vs Out-of-the-Box OSS Engines (RTX 5060 Ti 16 GB, `sm_120a`)

**Date:** 2026-12-18  
**Hardware / OS:** NVIDIA GeForce RTX 5060 Ti 16 GB (`16,311 MiB` VRAM, driver `610.88`, idle desktop+WSL2 baseline `1,561 MiB`), WSL2 Ubuntu 26.04 (`15 GiB` host RAM ceiling, `oom_kill = 0` throughout).  
**Our Server:** `scripts/q4sm120_chat_server.py --backend final` (persistent `--daemon` over `build/run_q4sm120_final`, zero-cuBLAS `libcudart`-only SM120a engine, `--engram-l1-mib 128 --spec sam --prefill-mode fp8`).  
**Benchmark Harness:** `bench/bench_http_vs_oss.py` (serialized under `flock /tmp/gpu_5060ti.lock`, strictly 1 engine process alive at a time, zero edits to `$QWEN4_BENCH_DIR`).

---

## 1. Executive Summary

Upgrading `scripts/q4sm120_chat_server.py` from per-request subprocess spawning to a **persistent `--daemon` protocol** (`READY` / `PING`→`PONG` / `REQ`→`TTFT`→`TOKEN`→`DONE` / `QUIT`) plus an O(1) streaming `IncrementalUtf8Decoder` eliminates the ~8 s cold weight reload per request and reduces HTTP/SSE serving overhead to **1.99–2.98 ms TTFT** on interactive prompts with **99.0%–100.0% decode throughput retention**.

Across all 4 identical real-world prompts (`en_technical`, `zh_technical`, `cpp_refactor`, `needle_2k`), every engine achieved **`4/4 PASS`**, and **our zero-cuBLAS persistent OpenAI HTTP/SSE server** outperforms every installed OSS baseline on the same RTX 5060 Ti 16 GB GPU:

| Metric | **Ours: `q4sm120` HTTP/SSE (`--backend final --daemon`)** | **ExLlamaV3 v1.7.4 HTTP/SSE (`EXL3-v2-16GB`)** | **`ik_llama.cpp` CLI (`UD-IQ2_XS`, `-dple`, Fused MoE)** | **`llama.cpp` CLI (`UD-IQ2_XS`, `-lm dio -lzm on`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Serving Path** | **Live Persistent OpenAI HTTP/SSE** | **Live Persistent OpenAI HTTP/SSE** | Pre-built CLI (`llama-cli`)<sup>1</sup> | Pre-built CLI (`llama-completion`)<sup>1</sup> |
| **Quantization / Precision** | **NVFP4 dense + mixed HQ3_G32/HQ2_G32 routed MoE with FP8 QMMA.SF prefill + Engram-4K** | EXL3-v2 (~3.35 bpw) + Disk N-gram | **2-bit `UD-IQ2_XS`** | **2-bit `UD-IQ2_XS`** |
| **`en_technical` TTFT / Speed** | **33.7 ms / 146.0 tok/s** (`PASS`) | 114.0 ms / 60.0 tok/s (`PASS`) | 475.2 ms / 86.6 tok/s (`PASS`) | 596.9 ms / 81.1 tok/s (`PASS`) |
| **`zh_technical` TTFT / Speed** | **33.2 ms / 151.0 tok/s** (`PASS`) | 104.7 ms / 59.1 tok/s (`PASS`) | 444.2 ms / 86.2 tok/s (`PASS`) | 531.8 ms / 79.3 tok/s (`PASS`) |
| **`cpp_refactor` TTFT / Speed** | **76.6 ms / 258.3 tok/s** (`PASS`) | 345.8 ms / 71.0 tok/s (`PASS`) | 653.9 ms / 89.2 tok/s (`PASS`) | 625.4 ms / 82.1 tok/s (`PASS`) |
| **`needle_2k` (1,905 tok) TTFT / Speed** | **511.9 ms / 203.2 tok/s** (`PASS`) | 627.8 ms / 74.3 tok/s (`PASS`) | 1,137.6 ms / 82.5 tok/s (`PASS`) | 1,344.5 ms / 70.2 tok/s (`PASS`) |
| **Total GPU VRAM Used (Delta)** | `14,778 MiB` (`+13,217 MiB` / `14.43 GiB`) | `14,510 MiB` (`+12,949 MiB` / `14.17 GiB`) | `14,032 MiB` (`+12,471 MiB` / `13.70 GiB`) | `14,061 MiB` (`+12,500 MiB` / `13.73 GiB`) |
| **Host RAM Peak (`VmHWM` / Max RSS)** | **`404.7 MiB`** (`VmRSS 394.7 MiB`)<sup>2</sup> | `3,571.3 MiB` (`VmRSS 3,570.7 MiB`) | `11,978.3 MiB` (`11.70 GiB`) | `1,330.0 MiB` (`1.30 GiB`) |
| **Correctness (`4/4` Corpus)** | **`4/4 PASS`** | **`4/4 PASS`** | **`4/4 PASS`** | **`4/4 PASS`** |
| **WSL2 `oom_kill`** | **`0`** | **`0`** | **`0`** | **`0`** |

<sup>1</sup> *Transparency note on OSS server binaries:* Neither `llama.cpp` nor `ik_llama.cpp` had `llama-server` pre-built inside read-only `$QWEN4_BENCH_DIR/engines-main/*/build/bin/` (only `llama-cli`/`llama-bench` and `llama-completion`/`llama-bench` are installed). Respecting the read-only boundary, we ran `ExLlamaV3 v1.7.4` as a **live persistent OpenAI HTTP/SSE server** (`bench/bench_http_vs_oss.py serve-exl3`, 1 warmup turn) for true HTTP/SSE-vs-HTTP/SSE parity, and benchmarked `ik_llama.cpp` and `llama.cpp` on the **exact same 4 formatted prompts** via their native CLI binaries reporting internal `prompt eval time` (TTFT) and `eval time` (decode tok/s) **without** HTTP/SSE framing overhead. Note that per-prompt CLI invocations include first-eval warmup in short-prompt `prompt eval time`, while `needle_2k` (1,905 prompt tokens) reflects steady-state prefill throughput (`3,722 tok/s` our HTTP E2E vs `1,675 tok/s` `ik_llama.cpp` vs `1,417 tok/s` `llama.cpp dio`).  
<sup>2</sup> *Process-tree Host RAM:* Combined `VmRSS`/`VmHWM` summed across **both** the Python HTTP server (`q4sm120_chat_server.py`) and the resident C++ CUDA daemon (`run_q4sm120_final --daemon`).

### Head-to-Head Speedup & Footprint Ratios (Ours vs OSS)

- **vs ExLlamaV3 v1.7.4 (Live Persistent HTTP/SSE vs Live Persistent HTTP/SSE):**
  - **HTTP SSE Decode Speed:** **`2.43× – 3.64×` faster** (`146.0–258.3 tok/s` vs `59.1–74.3 tok/s`).
  - **HTTP TTFT Latency:** **`1.23× – 4.51×` lower** (`33.2–511.9 ms` vs `104.7–627.8 ms`).
  - **Host RAM (`VmHWM`):** **`8.82×` lower** (`404.7 MiB` vs `3,571.3 MiB`).
- **vs `ik_llama.cpp` (`UD-IQ2_XS`, `-dple`, Fused MoE ON — bare CLI):**
  - **Decode Speed (even including our HTTP/SSE layer):** **`1.69× – 2.90×` faster** (`146.0–258.3 tok/s` vs `82.5–89.2 tok/s`).
  - **Prefill (`needle_2k`, 1,905 tok):** **`2.22×` faster** (`511.9 ms` HTTP TTFT vs `1,137.6 ms` CLI prompt eval).
  - **Host Peak RAM:** **`29.60×` lower** (`404.7 MiB` vs `11,978.3 MiB`).
- **vs `llama.cpp` (`UD-IQ2_XS`, `-lm dio -lzm on` — bare CLI):**
  - **Decode Speed (even including our HTTP/SSE layer):** **`1.80× – 3.15×` faster** (`146.0–258.3 tok/s` vs `70.2–82.1 tok/s`).
  - **Prefill (`needle_2k`, 1,905 tok):** **`2.63×` faster** (`511.9 ms` HTTP TTFT vs `1,344.5 ms` CLI prompt eval).
  - **Host Peak RAM:** **`3.29×` lower** (`404.7 MiB` vs `1,330.0 MiB`).

---

## 2. Our Persistent `--daemon` HTTP/SSE Overhead Audit

Every response from `q4sm120_chat_server.py --backend final` reports both client-observed wall-clock HTTP/SSE metrics and the daemon's internal CUDA timings (`engine_timings`), proving that the Python HTTP/SSE + incremental UTF-8 BPE layer adds negligible latency and zero steady-state decode bottleneck:

| Prompt | Prompt Tok | Gen Tok | Engine TTFT (ms) | HTTP TTFT (ms) | **HTTP TTFT Overhead** | Engine Decode (tok/s) | HTTP SSE (tok/s) | **Decode Retention** | SAM Accept (`acc/tot`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `en_technical` | 32 | 100 | `30.70` | `33.68` | **`+2.98 ms`** | `147.41` | `145.99` | **`99.0%`** | `2 / 4` (50.0%) |
| `zh_technical` | 36 | 128 | `31.26` | `33.25` | **`+1.99 ms`** | `151.01` | `151.01` | **`100.0%`** | `8 / 14` (57.1%) |
| `cpp_refactor` | 256 | 180 | `74.13` | `76.64` | **`+2.51 ms`** | `258.21` | `258.32` | **`100.0%`** | `104 / 116` (**89.7%**) |
| `needle_2k` | 1,905 | 12 | `502.21` | `511.86` | **`+9.65 ms`**<sup>*</sup> | `220.34` (13 tok) | `203.21` (12 chunks) | **`92.2%`**<sup>*</sup> | `6 / 6` (**100.0%**) |

<sup>*</sup> On `needle_2k`, the `+9.65 ms` TTFT delta is Python HF `tokenizers` encoding the 1,905-token prompt + JSON serialization, and the `203.21` vs `220.34 tok/s` difference is simply 12 visible SSE text chunks vs 13 generated tokens (the 13th token is `<|im_end|>` EOS, emitted as `finish_reason: "stop"` rather than a content delta).

### Key Architectural Improvements Landed in `scripts/q4sm120_chat_server.py`
1. **Persistent `--daemon` Engine Manager (`PersistentFinalDaemon`)**:
   - Launches `build/run_q4sm120_final --daemon --model ... --engram ... --engram-l1-mib 128 --spec sam --prefill-mode fp8` once at server startup, reads `READY` (holding weights, CUDA graphs, KV/GDN workspace, and 128 MiB Engram L1 cache permanently hot in VRAM).
   - Asynchronously drains daemon `stderr` via a background thread (preventing pipe-buffer stalls), supports `/health` reporting `persistent_daemon: true` + `daemon_pid`, verifies liveness via `PING`/`PONG`, and shuts down cleanly via `QUIT` on `atexit`.
   - Default enabled for `--backend final` (opt-out `--no-daemon` retained for fallback/debugging).
2. **O(1) Streaming BPE UTF-8 Decoder (`IncrementalUtf8Decoder`)**:
   - Replaces O(N²) full-history `decode()` on every token with per-token incremental decoding that buffers incomplete multi-byte UTF-8 sequences (CJK / emoji, up to 6 tokens) until valid UTF-8 completes. Verified clean on `zh_technical` (zero replacement glyphs `\ufffd`).

---

## 3. Exact 4-Prompt Corpus & Live Verification Excerpts

All 4 engines received the exact same Qwen4 ChatML format (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`), greedy decoding (`temperature=0`), and automated pass/fail assertions (`bench/bench_http_vs_oss.py`):

1. **`en_technical`** (`max_tokens=128`, prompt 32 tok) — *Explain shared memory tiling in GPU matmul in 3 sentences.*  
   - **Ours (`q4sm120_final_http`, `PASS`):**
     > Shared memory tiling accelerates GPU matrix multiplication by dividing large matrices into smaller blocks that fit in fast on-chip shared memory, avoiding repeated slow accesses to global memory. Each thread block loads one tile of the operands into shared memory, where all threads in the block can reuse that data many times, dramatically raising the arithmetic-to-memory-access ratio. Because the computation is compute-bound rather than memory-bound, the kernel achieves much higher throughput than a naive version that reads operands from global memory for every multiply.
2. **`zh_technical`** (`max_tokens=128`, prompt 36 tok) — *用简明清晰的中文解释 GPU 内存合并访问为何能大幅提升带宽利用率。*  
   - **Ours (`q4sm120_final_http`, `PASS`):**
     > GPU 上合并内存访问（Memory Coalescing）能显著提升带宽利用率，核心原因在于**它最大化了单次内存事务（Transaction）的有效载荷（Payload）**。
     > 简单来说，GPU 的显存带宽是固定的，但如果访问模式不“合并”，大量的总线带宽就会被浪费在传输无效数据上。
     > 以下是简明清晰的解释：
     > ### 1. 核心机制：从“多次零散请求”到“一次批量请求”
     > GPU 的内存控制器是按“块”（Block/Sector）工作的。显存通常以 32 字节（Bytes）甚至更宽的数据块为单位
3. **`cpp_refactor`** (`max_tokens=180`, prompt 256 tok) — *Refactor `TensorArena` from 64-byte to 256-byte alignment and add `void reset()`. Checks: `TensorArena`, `255`, `void reset()`.*  
   - **Ours (`q4sm120_final_http`, `258.3 tok/s` HTTP SSE, `sam_acc=104/116`, `PASS`):**
     ```cpp
     #include <cstddef>
     #include <cstdint>

     class TensorArena {
     public:
         TensorArena(uint8_t* base, size_t capacity)
             : base_(base), capacity_(capacity), offset_(0) {}
     ... // 256-byte alignment using (offset_ + 255ULL) & ~255ULL + void reset()
     ```
4. **`needle_2k`** (`max_tokens=32`, prompt 1,905 tok, vault needle buried in ~2K context) — *Checks exact string `ORBIT-9472-SM120`.*  
   - **Ours (`q4sm120_final_http`, `PASS`):** `ORBIT-9472-SM120`
   - **ExLlamaV3 (`PASS`):** `ORBIT-9472-SM120`
   - **`ik_llama.cpp` (`PASS`):** `ORBIT-9472-SM120`
   - **`llama.cpp dio` (`PASS`):** `ORBIT-9472-SM120`

---

## 4. Exact Reproducible Commands

### Self-Test (CPU-Only, Mock + Persistent `--daemon` Protocol Verification)
```bash
$QWEN4_BENCH_DIR/venvs/ops/bin/python3.12 $QWEN4_ROOT/scripts/q4sm120_chat_server.py --self-test
```

### Launch Our Persistent OpenAI-Compatible HTTP/SSE Server
```bash
$QWEN4_BENCH_DIR/venvs/ops/bin/python3.12 $QWEN4_ROOT/scripts/q4sm120_chat_server.py \
  --backend final \
  --model $QWEN4_ROOT/models/qwen4-35b-a3b.q4sm120 \
  --engram $QWEN4_ROOT/models/qwen4-35b-a3b.engram4k \
  --engram-l1-mib 128 --spec sam --prefill-mode fp8 \
  --host 127.0.0.1 --port 18090
```

### Run the 4-Engine Apples-to-Apples Showdown (`flock`-Serialized)
```bash
# [1/4] Ours (HTTP/SSE client against port 18090)
$QWEN4_BENCH_DIR/venvs/ops/bin/python3.12 $QWEN4_ROOT/bench/bench_http_vs_oss.py client \
  --url http://127.0.0.1:18090 --name q4sm120_final_http --model-name qwen4-35b-a3b-q4sm120 \
  --json-out /tmp/showdown_q4sm120_http.json

# [2/4] ExLlamaV3 v1.7.4 persistent HTTP/SSE server + identical client
$QWEN4_BENCH_DIR/venvs/main/bin/python $QWEN4_ROOT/bench/bench_http_vs_oss.py serve-exl3 \
  --port 18091 --cache-size 4096
$QWEN4_BENCH_DIR/venvs/ops/bin/python3.12 $QWEN4_ROOT/bench/bench_http_vs_oss.py client \
  --url http://127.0.0.1:18091 --name exllamav3_http --model-name exllamav3 \
  --json-out /tmp/showdown_exl3_http.json

# [3/4] ik_llama.cpp (-dple, Fused MoE ON)
$QWEN4_BENCH_DIR/venvs/ops/bin/python3.12 $QWEN4_ROOT/bench/bench_http_vs_oss.py bench-gguf \
  --engine ik_llama --json-out /tmp/showdown_ik_llama.json

# [4/4] llama.cpp (-lm dio -lzm on --perf)
$QWEN4_BENCH_DIR/venvs/ops/bin/python3.12 $QWEN4_ROOT/bench/bench_http_vs_oss.py bench-gguf \
  --engine llama_dio --json-out /tmp/showdown_llama_dio.json

# [Optional Server-vs-Server TTFT Parity when llama-server is built]
# Note: Read-only $QWEN4_BENCH_DIR ships only llama-cli / llama-completion / llama-bench (no prebuilt
# llama-server binary). On any machine with llama-server built, run the identical HTTP/SSE client:
python3 $QWEN4_ROOT/bench/bench_http_vs_oss.py bench-llama-server \
  --server-bin /path/to/llama-server \
  --name llama_server_http \
  --gguf $QWEN4_BENCH_DIR/models/Qwen4-35B-A3B-UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --extra-args -lm dio -lzm on \
  --json-out /tmp/showdown_llama_server_http.json
```
