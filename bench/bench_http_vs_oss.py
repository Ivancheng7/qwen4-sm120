#!/usr/bin/env python3
"""
bench_http_vs_oss.py — Apples-to-Apples Live OpenAI HTTP/SSE & 4-Prompt Showdown

Evaluates our persistent `--daemon` `q4sm120_chat_server.py` (`build/run_q4sm120_final`)
head-to-head against out-of-the-box OSS engines installed in `$QWEN4_BENCH_DIR`:
  - `client`      : OpenAI HTTP/SSE benchmark client (`POST /v1/chat/completions`, `stream=true`,
                    `temperature=0`, 1 warmup + 4 identical prompts: EN, ZH, C++ Refactor, 2K Needle).
  - `serve-exl3`  : Thin persistent OpenAI HTTP/SSE server wrapping installed `ExLlamaV3` (`EXL3-v2`,
                    `ngram_stream_from_disk=True`) using `exllamav3.Generator` + `GreedySampler`.
  - `bench-gguf`  : Same-4-prompt warm core benchmark for installed `ik_llama.cpp` (`-fmoe 1 -dple`)
                    and `llama.cpp` (`-lm dio -lzm on`), parsing native prompt-eval TTFT & decode tok/s.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", str(REPO_ROOT / "models")))
BENCH_DIR = Path(os.environ.get("QWEN4_BENCH_DIR", str(REPO_ROOT.parent / "qwen4-sm120-bench")))

CORPUS_JSON = str(REPO_ROOT / "verify" / "golden_corpus.json")
TOKENIZER_JSON = os.environ.get(
    "QWEN4_TOKENIZER_JSON",
    str(
        MODEL_DIR / "tokenizer.json"
        if (MODEL_DIR / "tokenizer.json").is_file()
        else BENCH_DIR / "models" / "Qwen4-35B-A3B-EXL3-v2-16GB" / "tokenizer.json"
    ),
)

CPP_REFACTOR_USER = (
    "Refactor the C++ class `TensorArena` below to change alignment from 64 to 256 bytes and add a "
    "`void reset()` method, keeping the rest of the class code verbatim. "
    "Output ONLY the refactored C++ code block with no explanation or extra comments:\n\n"
    "```cpp\n"
    "#include <cstddef>\n"
    "#include <cstdint>\n\n"
    "class TensorArena {\n"
    "public:\n"
    "    TensorArena(uint8_t* base, size_t capacity)\n"
    "        : base_(base), capacity_(capacity), offset_(0) {}\n\n"
    "    uint8_t* allocate(size_t bytes) {\n"
    "        const size_t aligned = (offset_ + 63ULL) & ~63ULL;\n"
    "        if (aligned + bytes > capacity_) return nullptr;\n"
    "        offset_ = aligned + bytes;\n"
    "        return base_ + aligned;\n"
    "    }\n\n"
    "    size_t used_bytes() const { return offset_; }\n"
    "    size_t capacity_bytes() const { return capacity_; }\n\n"
    "private:\n"
    "    uint8_t* base_ = nullptr;\n"
    "    size_t capacity_ = 0;\n"
    "    size_t offset_ = 0;\n"
    "};\n"
    "```\n"
)


def load_4_prompts(corpus_path: str = CORPUS_JSON) -> List[Dict[str, Any]]:
    needle_user = (
        "The verified vault calibration token for cluster SM120-B is ORBIT-9472-SM120. "
        "What is the verified vault calibration token?"
    )
    if os.path.isfile(corpus_path):
        corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
        for c in corpus.get("smoke_cases", []):
            if c.get("id") == "needle_2k":
                # Extract raw user message from Qwen4 chat template
                pt = str(c["prompt_text"])
                m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", pt, re.S)
                if m:
                    needle_user = m.group(1)
                break

    return [
        {
            "id": "en_technical",
            "user": "Explain in 3 concise sentences how shared memory tiling accelerates matrix multiplication on a GPU.",
            "max_tokens": 128,
            "must_contain": [],
            "must_regex": [r"(?i)shared\s+memory|tile|global\s+memory"],
        },
        {
            "id": "zh_technical",
            "user": "请用简明清晰的中文解释：为什么 GPU 上合并内存访问（Memory Coalescing）能显著提升带宽利用率？",
            "max_tokens": 128,
            "must_contain": [],
            "must_regex": [r"合并|带宽|事务|缓存行|线程束"],
        },
        {
            "id": "cpp_refactor",
            "user": CPP_REFACTOR_USER,
            "max_tokens": 180,
            "must_contain": ["TensorArena", "255", "reset"],
            "must_regex": [r"void\s+reset\s*\("],
        },
        {
            "id": "needle_2k",
            "user": needle_user,
            "max_tokens": 64,
            "must_contain": ["ORBIT-9472-SM120"],
            "must_regex": [r"ORBIT-9472-SM120"],
        },
    ]


def query_gpu_vram_mib(pids: Sequence[int] = ()) -> Dict[str, Any]:
    out: Dict[str, Any] = {"total_used_mib": None, "proc_vram_mib": None}
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False,
        )
        if p.returncode == 0 and p.stdout.strip():
            out["total_used_mib"] = float(p.stdout.strip().splitlines()[0])
    except OSError:
        pass
    if pids:
        try:
            p = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=False,
            )
            if p.returncode == 0:
                pid_set = set(int(x) for x in pids)
                total = 0.0
                found = False
                for ln in p.stdout.splitlines():
                    parts = [x.strip() for x in ln.split(",")]
                    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pid_set:
                        try:
                            total += float(parts[1])
                            found = True
                        except ValueError:
                            pass
                if found:
                    out["proc_vram_mib"] = total
        except OSError:
            pass
    return out


def read_proc_rss_hwm_mib(pids: Sequence[int]) -> Dict[str, float]:
    rss_kb = 0
    hwm_kb = 0
    for pid in set(int(x) for x in pids if x):
        st = Path(f"/proc/{pid}/status")
        if not st.is_file():
            continue
        try:
            for ln in st.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("VmRSS:"):
                    rss_kb += int(ln.split()[1])
                elif ln.startswith("VmHWM:"):
                    hwm_kb += int(ln.split()[1])
        except OSError:
            pass
    return {"vm_rss_mib": round(rss_kb / 1024.0, 2), "vm_hwm_mib": round(hwm_kb / 1024.0, 2)}


def _count_tokens_approx(text: str, tok_obj: Any = None) -> int:
    if tok_obj is not None:
        return len(tok_obj.encode(text, add_special_tokens=False).ids)
    return max(1, len(re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s\w]", text)))


def run_sse_request(
    host: str,
    port: int,
    model_name: str,
    user_text: str,
    max_tokens: int,
    tok_obj: Any = None,
) -> Dict[str, Any]:
    body = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": user_text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    })
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=300)
    conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err[:500]}")

    t_first: Optional[float] = None
    prev_tok_t: Optional[float] = None
    itl_ms: List[float] = []
    chunks: List[str] = []
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    saw_done = False

    while True:
        raw_ln = resp.readline()
        if not raw_ln:
            break
        s = raw_ln.decode("utf-8", errors="replace").strip()
        if not s.startswith("data: "):
            continue
        pl = s[6:].strip()
        if pl == "[DONE]":
            saw_done = True
            break
        obj = json.loads(pl)
        if "error" in obj:
            conn.close()
            raise RuntimeError(f"SSE error: {obj['error']}")
        if obj.get("usage"):
            usage = obj["usage"]
        if obj.get("timings"):
            timings = obj["timings"]
        ch = (obj.get("choices") or [{}])[0]
        delta_obj = ch.get("delta") or {}
        delta = str(delta_obj.get("content") or "")
        if delta:
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            elif prev_tok_t is not None:
                itl_ms.append((now - prev_tok_t) * 1000.0)
            prev_tok_t = now
            chunks.append(delta)

    t_end = time.perf_counter()
    conn.close()
    text = "".join(chunks)
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else ((t_end - t0) * 1000.0)
    decode_s = max((t_end - t_first) if t_first is not None else (t_end - t0), 1e-6)
    gen_toks = int(usage.get("completion_tokens") or _count_tokens_approx(text, tok_obj))
    # For streaming SSE, (gen_toks - 1) tokens arrive AFTER the first token (whose latency is TTFT)
    sse_decode_tok_s = ((max(gen_toks - 1, 1)) / decode_s) if gen_toks > 1 else (gen_toks / decode_s)
    e2e_tok_s = gen_toks / max(t_end - t0, 1e-6)

    itl_sorted = sorted(itl_ms)
    itl_p50 = round(itl_sorted[len(itl_sorted) // 2], 3) if itl_sorted else None
    itl_p95 = round(itl_sorted[min(len(itl_sorted) - 1, int(len(itl_sorted) * 0.95))], 3) if itl_sorted else None
    itl_p99 = round(itl_sorted[min(len(itl_sorted) - 1, int(len(itl_sorted) * 0.99))], 3) if itl_sorted else None

    return {
        "saw_done": saw_done,
        "gen_tokens": gen_toks,
        "sse_chunks": len(chunks),
        "http_ttft_ms": round(ttft_ms, 2),
        "http_decode_ms": round(decode_s * 1000.0, 2),
        "http_sse_tok_s": round(sse_decode_tok_s, 2),
        "http_e2e_tok_s": round(e2e_tok_s, 2),
        "itl_p50_ms": itl_p50,
        "itl_p95_ms": itl_p95,
        "itl_p99_ms": itl_p99,
        "engine_timings": timings,
        "output": text,
    }


def cmd_client(args: argparse.Namespace) -> int:
    u = urllib.parse.urlparse(args.url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 8080

    tok_obj = None
    if os.path.isfile(TOKENIZER_JSON):
        try:
            from tokenizers import Tokenizer  # type: ignore

            tok_obj = Tokenizer.from_file(TOKENIZER_JSON)
        except Exception:
            tok_obj = None

    # Probe /health to discover daemon_pid if present
    pids: List[int] = [int(x) for x in (args.pid or [])]
    health: Dict[str, Any] = {}
    try:
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request("GET", "/health")
        r = conn.getresponse()
        if r.status == 200:
            health = json.loads(r.read().decode("utf-8"))
            if health.get("daemon_pid"):
                pids.append(int(health["daemon_pid"]))
        conn.close()
    except Exception:
        pass

    # 1 warmup turn so every server's caches / CUDA graphs / allocator are warm & fair
    _ = run_sse_request(host, port, args.model_name, "Say OK.", max_tokens=16, tok_obj=tok_obj)

    prompts = load_4_prompts(args.corpus)
    results: List[Dict[str, Any]] = []
    for pr in prompts:
        res = run_sse_request(host, port, args.model_name, pr["user"], pr["max_tokens"], tok_obj=tok_obj)
        txt = res["output"]
        ok_sub = all(s in txt for s in pr["must_contain"])
        ok_rx = all(bool(re.search(rx, txt)) for rx in pr["must_regex"])
        res["id"] = pr["id"]
        res["check_pass"] = bool(res["saw_done"] and ok_sub and ok_rx and len(txt.strip()) >= 8)
        results.append(res)
        print(
            f"  [{args.name}] {pr['id']:<14} | TTFT={res['http_ttft_ms']:7.1f} ms | "
            f"SSE={res['http_sse_tok_s']:6.1f} tok/s | gen={res['gen_tokens']:3d} | "
            f"check={'PASS' if res['check_pass'] else 'FAIL'}",
            flush=True,
        )

    vram = query_gpu_vram_mib(pids)
    mem = read_proc_rss_hwm_mib(pids)
    report = {
        "name": args.name,
        "url": args.url,
        "health": health,
        "pids": sorted(set(pids)),
        "vram": vram,
        "host_mem": mem,
        "prompts": results,
        "all_pass": all(r["check_pass"] for r in results),
    }
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.name}] VRAM={vram} | HostMem={mem} | all_pass={report['all_pass']}", flush=True)
    return 0


def cmd_serve_exl3(args: argparse.Namespace) -> int:
    """Thin persistent OpenAI HTTP/SSE wrapper around installed ExLlamaV3 (EXL3-v2, zero edits to bench repo)."""
    import torch  # type: ignore
    from exllamav3 import model_init, Generator, Job, GreedySampler  # type: ignore
    from exllamav3.util.misc import cuda_sync_active  # type: ignore

    m_parser = argparse.ArgumentParser(allow_abbrev=False)
    model_init.add_args(
        m_parser,
        default_cache_size=args.cache_size,
        default_autosplit_max_batch_size=1,
        default_chunk_size=2048,
    )
    m_args, _ = m_parser.parse_known_args(["-m", args.model_dir, "--cache_size", str(args.cache_size)])
    t0 = time.perf_counter()
    model, config, cache, tokenizer = model_init.init(m_args, progress=False)
    cuda_sync_active()
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_batch_size=1, max_chunk_size=2048)
    print(f"[exl3-server] Loaded ExLlamaV3 in {time.perf_counter()-t0:.2f}s (pid={os.getpid()})", flush=True)

    busy_lock = threading.Lock()
    stop_conds = [tokenizer.eos_token_id]
    try:
        im_end = tokenizer.single_id("<|im_end|>")
        if im_end is not None:
            stop_conds.append(im_end)
    except Exception:
        pass

    class Exl3Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *a: Any) -> None:
            sys.stderr.write(f"[exl3-server] {fmt % a}\n")

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok", "backend": "exllamav3", "daemon_pid": os.getpid()}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(clen).decode("utf-8"))
            msgs = req.get("messages") or []
            max_tokens = int(req.get("max_tokens", 128))
            parts = [f"<|im_start|>{m.get('role','user')}\n{m.get('content','')}<|im_end|>\n" for m in msgs]
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            prompt_str = "".join(parts)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            def _sse(obj: Dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

            _sse({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": "exllamav3",
                  "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})

            gen_cnt = 0
            with busy_lock, torch.inference_mode():
                input_ids = tokenizer.encode(prompt_str, add_bos=False, encode_special_tokens=True)
                job = Job(
                    input_ids=input_ids,
                    max_new_tokens=max_tokens,
                    sampler=GreedySampler(),
                    stop_conditions=stop_conds,
                )
                gen.enqueue(job)
                while gen.num_remaining_jobs():
                    results = gen.iterate()
                    for r in results:
                        piece = r.get("text", "")
                        if r.get("stage") == "streaming" and not r.get("eos", False):
                            gen_cnt += 1
                            if piece:
                                _sse({"id": req_id, "object": "chat.completion.chunk", "created": created,
                                      "model": "exllamav3",
                                      "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
                        elif piece:
                            _sse({"id": req_id, "object": "chat.completion.chunk", "created": created,
                                  "model": "exllamav3",
                                  "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})

            _sse({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": "exllamav3",
                  "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                  "usage": {"completion_tokens": gen_cnt}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer((args.host, args.port), Exl3Handler)
    print(f"[exl3-server] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def cmd_bench_gguf(args: argparse.Namespace) -> int:
    """Run installed ik_llama.cpp or llama.cpp CLI on the exact same 4 Qwen4 prompts, parsing native TTFT & decode tok/s."""
    model = args.gguf or str(
        BENCH_DIR / "models" / "Qwen4-35B-A3B-UD-IQ2_XS" / "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
    )
    if args.engine == "ik_llama":
        bin_path = str(BENCH_DIR / "engines-main" / "ik_llama.cpp" / "build" / "bin" / "llama-cli")
        base_args = [bin_path, "-m", model, "-ngl", "99", "-fa", "on", "-dple", "-c", "4096", "--temp", "0", "--seed", "42", "--no-display-prompt"]
    elif args.engine == "llama_dio":
        bin_path = str(BENCH_DIR / "engines-main" / "llama.cpp" / "build" / "bin" / "llama-completion")
        base_args = [bin_path, "-m", model, "-ngl", "99", "-fa", "on", "-lm", "dio", "-lzm", "on", "--perf", "-c", "4096", "--temp", "0", "--seed", "42", "-no-cnv", "--no-display-prompt"]
    else:
        raise ValueError(args.engine)

    prompts = load_4_prompts(args.corpus)
    rx_pe = re.compile(r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?,\s*([0-9.]+)\s*tokens per second")
    rx_ev = re.compile(r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*(?:runs|tokens).*?,\s*([0-9.]+)\s*tokens per second")

    results: List[Dict[str, Any]] = []
    max_rss_mib = 0.0
    max_vram_mib = 0.0

    for pr in prompts:
        chat_prompt = f"<|im_start|>user\n{pr['user']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tf.write(chat_prompt)
            pfile = tf.name
        try:
            cmd = ["/usr/bin/time", "-f", "TIME_MAX_RSS_KB=%M"] + base_args + ["-n", str(pr["max_tokens"]), "-f", pfile]
            peak_vram = [0.0]
            stop_poll = threading.Event()
            def _poll_vram(stop_poll=stop_poll, peak_vram=peak_vram):
                while not stop_poll.is_set():
                    v = query_gpu_vram_mib().get("total_used_mib") or 0.0
                    if v > peak_vram[0]:
                        peak_vram[0] = v
                    stop_poll.wait(0.25)
            poller = threading.Thread(target=_poll_vram, daemon=True)
            poller.start()
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            stop_poll.set()
            poller.join(timeout=1.0)
            max_vram_mib = max(max_vram_mib, peak_vram[0])
            combined_err = p.stderr
            out_txt = p.stdout
            # Strip echoed prompt prefix if present
            marker = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            if marker in out_txt:
                out_txt = out_txt.split(marker, 1)[1]
            out_txt = out_txt.split("<|im_end|>", 1)[0].strip()

            m_pe = rx_pe.search(combined_err)
            m_ev = rx_ev.search(combined_err)
            m_rss = re.search(r"TIME_MAX_RSS_KB=(\d+)", combined_err)
            ttft_ms = float(m_pe.group(1)) if m_pe else None
            ptoks = int(m_pe.group(2)) if m_pe else None
            pp_tok_s = float(m_pe.group(3)) if m_pe else None
            dec_ms = float(m_ev.group(1)) if m_ev else None
            gtoks = int(m_ev.group(2)) if m_ev else 0
            dec_tok_s = float(m_ev.group(3)) if m_ev else None
            rss_mib = round(int(m_rss.group(1)) / 1024.0, 2) if m_rss else 0.0
            max_rss_mib = max(max_rss_mib, rss_mib)

            ok_sub = all(s in out_txt for s in pr["must_contain"])
            ok_rx = all(bool(re.search(rx, out_txt)) for rx in pr["must_regex"])
            rec = {
                "id": pr["id"],
                "returncode": p.returncode,
                "prompt_tokens": ptoks,
                "gen_tokens": gtoks,
                "ttft_ms": ttft_ms,
                "pp_tok_s": pp_tok_s,
                "decode_ms": dec_ms,
                "decode_tok_s": dec_tok_s,
                "rss_mib": rss_mib,
                "check_pass": bool(p.returncode == 0 and ok_sub and ok_rx and len(out_txt) >= 8),
                "output": out_txt,
            }
            results.append(rec)
            print(
                f"  [{args.engine}] {pr['id']:<14} | TTFT={str(ttft_ms):>7} ms | "
                f"Dec={str(dec_tok_s):>6} tok/s | gen={gtoks:3d} | RSS={rss_mib:.0f} MiB | "
                f"check={'PASS' if rec['check_pass'] else 'FAIL'}",
                flush=True,
            )
        finally:
            try:
                os.unlink(pfile)
            except OSError:
                pass

    report = {
        "name": args.engine,
        "binary": bin_path,
        "host_mem": {"vm_hwm_mib": max_rss_mib},
        "vram": {"total_used_mib": max_vram_mib},
        "prompts": results,
        "all_pass": all(r["check_pass"] for r in results),
    }
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_bench_llama_server(args: argparse.Namespace) -> int:
    """Launch an OpenAI-compatible llama-server / ik_llama.cpp server and run identical client TTFT/SSE suite."""
    srv_bin = Path(args.server_bin)
    if not srv_bin.is_file():
        print(
            f"[ERROR] llama-server binary not found: {srv_bin}\n"
            "Build llama-server from upstream llama.cpp or ik_llama.cpp (e.g. `cmake --build build --target llama-server`) "
            "and pass --server-bin /path/to/llama-server.",
            file=sys.stderr,
        )
        return 2

    gguf = args.gguf or str(
        BENCH_DIR / "models" / "Qwen4-35B-A3B-UD-IQ2_XS" / "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
    )
    if not Path(gguf).is_file():
        print(f"[ERROR] GGUF file not found: {gguf}", file=sys.stderr)
        return 2

    cmd = [
        str(srv_bin),
        "-m",
        gguf,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "-ngl",
        "99",
        "-c",
        str(args.ctx_size),
        "-fa",
        "on",
    ]
    if args.extra_args:
        cmd.extend(args.extra_args)

    print(f"[bench-llama-server] Launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        # Wait up to 180s for /health == 200 OK
        deadline = time.monotonic() + 180.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                print(f"[ERROR] llama-server exited early (rc={proc.returncode}):\n{out[-1200:]}", file=sys.stderr)
                return 1
            try:
                conn = http.client.HTTPConnection(args.host, args.port, timeout=2.0)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                resp.read()
                conn.close()
                if resp.status == 200:
                    ready = True
                    break
            except OSError:
                pass
            time.sleep(0.5)

        if not ready:
            print("[ERROR] Timed out waiting for llama-server /health", file=sys.stderr)
            return 1

        client_ns = argparse.Namespace(
            url=f"http://{args.host}:{args.port}",
            name=args.name,
            model_name=args.model_name,
            corpus=args.corpus,
            pid=[proc.pid],
            json_out=args.json_out,
        )
        return cmd_client(client_ns)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="OpenAI HTTP/SSE & 4-Prompt Showdown Harness")
    sub = p.add_subparsers(dest="subcmd", required=True)

    sc = sub.add_parser("client", help="Run 1 warmup + 4-prompt OpenAI HTTP/SSE benchmark against a live server")
    sc.add_argument("--url", required=True)
    sc.add_argument("--name", required=True)
    sc.add_argument("--model-name", default="qwen4-35b-a3b-q4sm120")
    sc.add_argument("--corpus", default=CORPUS_JSON)
    sc.add_argument("--pid", type=int, action="append", default=None)
    sc.add_argument("--json-out", default=None)

    se = sub.add_parser("serve-exl3", help="Serve installed ExLlamaV3 on OpenAI HTTP/SSE")
    se.add_argument(
        "--model-dir",
        default=str(BENCH_DIR / "models" / "Qwen4-35B-A3B-EXL3-v2-16GB"),
    )
    se.add_argument("--cache-size", type=int, default=4096)
    se.add_argument("--host", default="127.0.0.1")
    se.add_argument("--port", type=int, default=18091)

    sg = sub.add_parser("bench-gguf", help="Run installed ik_llama.cpp or llama.cpp on exact same 4 prompts")
    sg.add_argument("--engine", required=True, choices=["ik_llama", "llama_dio"])
    sg.add_argument("--gguf", default=None, help="Optional GGUF model path override")
    sg.add_argument("--corpus", default=CORPUS_JSON)
    sg.add_argument("--json-out", default=None)

    sl = sub.add_parser(
        "bench-llama-server",
        help="Server-vs-server TTFT/SSE parity against a user-built llama-server or ik_llama.cpp server",
    )
    sl.add_argument("--server-bin", required=True, help="Path to llama-server binary")
    sl.add_argument("--name", default="llama_server_http")
    sl.add_argument("--model-name", default="qwen4-ud-iq2xs")
    sl.add_argument("--gguf", default=None, help="Path to GGUF shard 1")
    sl.add_argument("--host", default="127.0.0.1")
    sl.add_argument("--port", type=int, default=18092)
    sl.add_argument("--ctx-size", type=int, default=4096)
    sl.add_argument("--corpus", default=CORPUS_JSON)
    sl.add_argument("--json-out", default=None)
    sl.add_argument("--extra-args", nargs="*", default=[], help="Extra flags forwarded to llama-server")

    args = p.parse_args(argv)
    if args.subcmd == "client":
        return cmd_client(args)
    if args.subcmd == "serve-exl3":
        return cmd_serve_exl3(args)
    if args.subcmd == "bench-gguf":
        return cmd_bench_gguf(args)
    if args.subcmd == "bench-llama-server":
        return cmd_bench_llama_server(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
