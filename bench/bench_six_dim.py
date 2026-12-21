#!/usr/bin/env python3
"""
bench_six_dim.py — Production 6-Dimension Apples-to-Apples Inference Benchmark Harness

Evaluates `q4sm120` head-to-head against OSS engines (`ik_llama.cpp`, `llama.cpp`, `ExLlamaV3`,
or any OpenAI-compatible HTTP/SSE server) across both Same-File and Iso-Quality tracks:

  1. Throughput         : PP / TG across short, medium, long context & Prefill:Decode ratios
  2. Tail Latency       : Cold start, TTFT p50/p95, per-token ITL p50/p95/p99 & CV
  3. Energy Efficiency  : Mean/peak power (W), total energy (J), tok/J via `nvidia-smi` telemetry
  4. Memory Footprint   : VRAM resident/peak + Windows WDDM Shared GPU Memory paging probe + Host RSS/HWM
  5. Quality Deviation  : Direct ingestion of `verify/eval_long_context.py` JSON reports
  6. Thermal Soak       : 10-minute sustained throughput decay %, SM/mem clock, temp & power curve

Subcommands:
  run        Benchmark a single engine (already running `--url` or launched via `--launch-cmd`)
  compare    Render publication-ready side-by-side Markdown + combined JSON across 2+ run reports
  self-test  CPU-only end-to-end verification of all 6 dimensions + comparison renderer
"""

from __future__ import annotations

import argparse
import datetime
import http.client
import json
import math
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", str(REPO_ROOT / "models")))
BENCH_DIR = Path(os.environ.get("QWEN4_BENCH_DIR", str(REPO_ROOT.parent / "qwen4-sm120-bench")))
CORPUS_JSON = REPO_ROOT / "verify" / "golden_corpus.json"

SCHEMA_VERSION = "1.0"

# Throughput scenario presets: (id, target_prompt_tokens, max_new_tokens, label)
THROUGHPUT_PRESETS: Dict[str, List[Tuple[str, int, int, str]]] = {
    "full": [
        ("short_128_128", 128, 128, "Short 1:1 (128->128)"),
        ("short_128_512", 128, 512, "Decode-Heavy 1:4 (128->512)"),
        ("med_2k_128", 2048, 128, "Prefill-Heavy 16:1 (2K->128)"),
        ("med_2k_256", 2048, 256, "Medium 8:1 (2K->256)"),
        ("long_8k_256", 8192, 256, "Long 8K (8K->256)"),
        ("long_32k_128", 32768, 128, "Long 32K (32K->128)"),
        ("long_128k_64", 131072, 64, "Long 128K (128K->64)"),
    ],
    "quick": [
        ("short_128_128", 128, 128, "Short 1:1 (128->128)"),
        ("med_2k_128", 2048, 128, "Medium 16:1 (2K->128)"),
        ("long_8k_128", 8192, 128, "Long 8K (8K->128)"),
    ],
    "mock": [
        ("short_32_16", 32, 16, "Mock Short (32->16)"),
        ("med_128_16", 128, 16, "Mock Medium (128->16)"),
    ],
}


# =============================================================================
# Math & Statistics Helpers
# =============================================================================

def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    xs = sorted(values)
    idx = (len(xs) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(xs) - 1)
    frac = idx - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def summarize_dist(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
            "std": None,
            "cv": None,
        }
    mean_v = statistics.fmean(values)
    std_v = statistics.pstdev(values) if len(values) > 1 else 0.0
    cv_v = (std_v / mean_v) if mean_v > 1e-12 else 0.0
    return {
        "count": len(values),
        "min": round(min(values), 3),
        "p50": round(percentile(values, 50) or 0.0, 3),
        "p95": round(percentile(values, 95) or 0.0, 3),
        "p99": round(percentile(values, 99) or 0.0, 3),
        "max": round(max(values), 3),
        "mean": round(mean_v, 3),
        "std": round(std_v, 3),
        "cv": round(cv_v, 4),
    }


def fmt_num(val: Optional[float], digits: int = 2, suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "N/A"
    return f"{val:.{digits}f}{suffix}"


# =============================================================================
# Hardware, Git Provenance, Memory & WDDM Shared GPU Memory Probes
# =============================================================================

def probe_git_info(repo_dir: Path) -> Dict[str, Any]:
    if not repo_dir.is_dir():
        return {"path": str(repo_dir), "available": False}
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
            capture_output=True, text=True, check=False, timeout=5,
        )
        branch = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, check=False, timeout=5,
        )
        dirty = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True, text=True, check=False, timeout=5,
        )
        if sha.returncode != 0:
            return {"path": str(repo_dir), "available": False}
        return {
            "path": repo_dir.name,
            "available": True,
            "commit": sha.stdout.strip(),
            "branch": branch.stdout.strip() if branch.returncode == 0 else None,
            "dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
        }
    except Exception:
        return {"path": repo_dir.name, "available": False}


def probe_hardware_env() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "is_wsl": "microsoft" in platform.release().lower(),
        "gpu": None,
    }
    try:
        p = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, check=False, timeout=5,
        )
        if p.returncode == 0 and p.stdout.strip():
            parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                info["gpu"] = {
                    "name": parts[0],
                    "driver_version": parts[1],
                    "vram_total_mib": float(parts[2]),
                    "power_limit_w": float(parts[3]) if parts[3] not in ("[N/A]", "N/A", "") else None,
                }
    except Exception:
        pass
    return info


def read_proc_rss_hwm_mib(pids: Sequence[int]) -> Dict[str, Optional[float]]:
    rss_kb = 0
    hwm_kb = 0
    found = False
    for pid in sorted(set(int(x) for x in pids if x)):
        st = Path(f"/proc/{pid}/status")
        if st.is_file():
            try:
                for ln in st.read_text(encoding="utf-8", errors="replace").splitlines():
                    if ln.startswith("VmRSS:"):
                        rss_kb += int(ln.split()[1])
                        found = True
                    elif ln.startswith("VmHWM:"):
                        hwm_kb += int(ln.split()[1])
                        found = True
            except OSError:
                pass
        elif os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                handle = ctypes.windll.kernel32.OpenProcess(0x0400 | 0x0010, False, int(pid))
                if handle:
                    try:
                        pmc = PROCESS_MEMORY_COUNTERS()
                        pmc.cb = ctypes.sizeof(pmc)
                        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                            rss_kb += pmc.WorkingSetSize // 1024
                            hwm_kb += pmc.PeakWorkingSetSize // 1024
                            found = True
                    finally:
                        ctypes.windll.kernel32.CloseHandle(handle)
            except Exception:
                pass
    if not found:
        return {"vm_rss_mib": None, "vm_hwm_mib": None}
    return {"vm_rss_mib": round(rss_kb / 1024.0, 2), "vm_hwm_mib": round(hwm_kb / 1024.0, 2)}


def query_gpu_vram_mib(pids: Sequence[int] = ()) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {"total_used_mib": None, "proc_vram_mib": None}
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False, timeout=5,
        )
        if p.returncode == 0 and p.stdout.strip():
            out["total_used_mib"] = float(p.stdout.strip().splitlines()[0])
    except Exception:
        pass
    if pids:
        try:
            p = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=False, timeout=5,
            )
            if p.returncode == 0:
                pid_set = {int(x) for x in pids}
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
                    out["proc_vram_mib"] = round(total, 2)
        except Exception:
            pass
    return out


def probe_wddm_shared_gpu_memory_mib() -> Dict[str, Any]:
    """Probe Windows host WDDM Shared GPU Memory usage (detects silent VRAM->RAM spillover)."""
    ps_bin = shutil.which("powershell.exe") or shutil.which("powershell")
    if not ps_bin:
        return {"available": False, "shared_used_mib": None, "dedicated_used_mib": None, "reason": "no_powershell"}
    ps_script = (
        "$a = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -ErrorAction SilentlyContinue; "
        "if (-not $a) { Write-Output 'NONE'; exit 0 }; "
        "$sh = ($a | Measure-Object -Property SharedUsage -Sum).Sum; "
        "$dd = ($a | Measure-Object -Property DedicatedUsage -Sum).Sum; "
        "Write-Output (\"$sh,$dd\")"
    )
    try:
        p = subprocess.run(
            [ps_bin, "-NoProfile", "-NonInteractive", "-Command", ps_script],
            capture_output=True, text=True, check=False, timeout=8,
        )
        out = (p.stdout or "").strip().splitlines()
        if p.returncode != 0 or not out or out[-1].strip() == "NONE":
            return {"available": False, "shared_used_mib": None, "dedicated_used_mib": None, "reason": "counter_unavailable"}
        parts = [x.strip() for x in out[-1].split(",")]
        if len(parts) == 2:
            sh_mib = round(float(parts[0]) / (1024.0 * 1024.0), 2)
            dd_mib = round(float(parts[1]) / (1024.0 * 1024.0), 2)
            return {"available": True, "shared_used_mib": sh_mib, "dedicated_used_mib": dd_mib, "reason": None}
    except Exception as exc:
        return {"available": False, "shared_used_mib": None, "dedicated_used_mib": None, "reason": str(exc)}
    return {"available": False, "shared_used_mib": None, "dedicated_used_mib": None, "reason": "parse_failed"}


# =============================================================================
# Persistent `nvidia-smi` Background Telemetry Sampler
# =============================================================================

class GpuTelemetrySampler:
    """Streams GPU power, temp, SM/mem clocks, and VRAM from a single `nvidia-smi` process."""

    def __init__(self, interval_ms: int = 200, mock: bool = False) -> None:
        self.interval_ms = max(100, int(interval_ms))
        self.mock = mock
        self._samples: List[Dict[str, float]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._thread: Optional[threading.Thread] = None
        self.available = False

    def start(self) -> None:
        self._stop.clear()
        if self.mock:
            self.available = True
            self._thread = threading.Thread(target=self._mock_loop, daemon=True)
            self._thread.start()
            return
        if not shutil.which("nvidia-smi"):
            self.available = False
            return
        cmd = [
            "nvidia-smi",
            "--query-gpu=power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
            f"-lms={self.interval_ms}",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            self.available = True
            self._thread = threading.Thread(target=self._read_loop, daemon=True)
            self._thread.start()
        except OSError:
            self.available = False

    def _mock_loop(self) -> None:
        t0 = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            dt = now - t0
            sample = {
                "t": now,
                "power_w": 132.0 + 4.0 * math.sin(dt),
                "temp_c": 58.0 + min(6.0, dt * 0.5),
                "sm_mhz": 2610.0,
                "mem_mhz": 14001.0,
                "vram_mib": 14820.0,
                "util_pct": 94.0,
            }
            with self._lock:
                self._samples.append(sample)
            self._stop.wait(self.interval_ms / 1000.0)

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for raw in self._proc.stdout:
            if self._stop.is_set():
                break
            parts = [x.strip() for x in raw.strip().split(",")]
            if len(parts) < 6:
                continue
            vals: List[Optional[float]] = []
            for p in parts[:6]:
                try:
                    vals.append(float(p))
                except ValueError:
                    vals.append(None)
            if vals[0] is None and vals[4] is None:
                continue
            sample = {
                "t": time.perf_counter(),
                "power_w": vals[0] if vals[0] is not None else 0.0,
                "temp_c": vals[1] if vals[1] is not None else 0.0,
                "sm_mhz": vals[2] if vals[2] is not None else 0.0,
                "mem_mhz": vals[3] if vals[3] is not None else 0.0,
                "vram_mib": vals[4] if vals[4] is not None else 0.0,
                "util_pct": vals[5] if vals[5] is not None else 0.0,
            }
            with self._lock:
                self._samples.append(sample)

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                self._proc.kill()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def slice_window(self, t_start: float, t_end: float) -> List[Dict[str, float]]:
        with self._lock:
            return [s for s in self._samples if t_start <= s["t"] <= t_end]

    def integrate_window(self, t_start: float, t_end: float) -> Dict[str, Optional[float]]:
        samples = self.slice_window(t_start, t_end)
        dur = max(t_end - t_start, 1e-6)
        if not samples:
            # Fallback to nearest bracketing sample(s) when window is shorter than polling interval
            with self._lock:
                all_s = list(self._samples)
            before = [s for s in all_s if s["t"] <= t_start]
            after = [s for s in all_s if s["t"] >= t_end]
            bracketing: List[Dict[str, float]] = []
            if before:
                bracketing.append(before[-1])
            if after:
                bracketing.append(after[0])
            samples = bracketing
        if not samples:
            return {
                "samples": 0,
                "duration_s": round(dur, 3),
                "mean_power_w": None,
                "peak_power_w": None,
                "energy_j": None,
                "peak_vram_mib": None,
                "mean_temp_c": None,
                "peak_temp_c": None,
                "mean_sm_mhz": None,
                "mean_mem_mhz": None,
            }
        # Trapezoidal integration across window; clamp endpoints with first/last sample
        if len(samples) == 1:
            energy_j = samples[0]["power_w"] * dur
        elif samples[-1]["t"] <= t_start or samples[0]["t"] >= t_end or (
            samples[0]["t"] < t_start and samples[-1]["t"] > t_end and len(samples) == 2
        ):
            energy_j = statistics.fmean(s["power_w"] for s in samples) * dur
        else:
            energy_j = samples[0]["power_w"] * max(0.0, samples[0]["t"] - t_start)
            for a, b in zip(samples, samples[1:]):
                dt = max(0.0, b["t"] - a["t"])
                energy_j += 0.5 * (a["power_w"] + b["power_w"]) * dt
            energy_j += samples[-1]["power_w"] * max(0.0, t_end - samples[-1]["t"])

        powers = [s["power_w"] for s in samples]
        temps = [s["temp_c"] for s in samples]
        vrams = [s["vram_mib"] for s in samples]
        sms = [s["sm_mhz"] for s in samples]
        mems = [s["mem_mhz"] for s in samples]
        return {
            "samples": len(samples),
            "duration_s": round(dur, 3),
            "mean_power_w": round(energy_j / dur, 2),
            "peak_power_w": round(max(powers), 2),
            "energy_j": round(energy_j, 2),
            "peak_vram_mib": round(max(vrams), 2),
            "mean_temp_c": round(statistics.fmean(temps), 2),
            "peak_temp_c": round(max(temps), 2),
            "mean_sm_mhz": round(statistics.fmean(sms), 1),
            "mean_mem_mhz": round(statistics.fmean(mems), 1),
        }


# =============================================================================
# Prompt Builder & OpenAI SSE Client with Exact Per-Token ITL Timestamps
# =============================================================================

def _load_optional_tokenizer(tok_path: Optional[str]) -> Any:
    if not tok_path or not os.path.isfile(tok_path):
        return None
    try:
        from tokenizers import Tokenizer  # type: ignore

        return Tokenizer.from_file(tok_path)
    except Exception:
        return None


def _count_tokens(text: str, tok_obj: Any = None) -> int:
    if tok_obj is not None:
        return len(tok_obj.encode(text, add_special_tokens=False).ids)
    return max(1, len(re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s\w]", text)))


def build_calibrated_prompt(target_tokens: int, trial_tag: str, tok_obj: Any = None) -> str:
    """Build deterministic realistic technical prompt calibrated near `target_tokens`."""
    base_para = (
        "Modern consumer Blackwell GPUs combine warp-level block-scaled tensor instructions, "
        "TMA asynchronous shared-memory pipelines, and hybrid Gated DeltaNet plus sparse attention "
        "layers to serve 35B-parameter Mixture-of-Experts models inside 16 GB of VRAM without "
        "triggering host memory paging. "
    )
    if CORPUS_JSON.is_file():
        try:
            corpus = json.loads(CORPUS_JSON.read_text(encoding="utf-8"))
            txt = str(corpus.get("ppl_corpus_text") or "").strip()
            if txt:
                base_para = txt + "\n\n"
        except Exception:
            pass

    header = f"[Run {trial_tag}] Technical briefing document:\n\n"
    footer = (
        "\n\nTask: Provide a concise technical summary of the memory-hierarchy constraints "
        "and roofline bottlenecks discussed above."
    )
    budget = max(16, target_tokens - _count_tokens(header + footer, tok_obj))
    para_toks = max(1, _count_tokens(base_para, tok_obj))
    reps = max(1, (budget + para_toks - 1) // para_toks)
    blocks = [f"[Section {i + 1} / {trial_tag}]\n{base_para}" for i in range(reps)]
    body = "\n".join(blocks)

    # Trim coarsely to target token budget
    if tok_obj is not None:
        ids = tok_obj.encode(body, add_special_tokens=False).ids
        if len(ids) > budget:
            body = tok_obj.decode(ids[:budget], skip_special_tokens=True)
    else:
        words = body.split()
        # ~1.3 tokens per whitespace word on technical English prose
        max_words = max(8, int(budget / 1.3))
        if len(words) > max_words:
            body = " ".join(words[:max_words])
    return header + body + footer


def run_sse_timed_request(
    host: str,
    port: int,
    model_name: str,
    user_text: str,
    max_tokens: int,
    tok_obj: Any = None,
    session_id: Optional[str] = None,
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": user_text}],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": True,
    }
    if session_id:
        payload["session_id"] = session_id

    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err[:400]}")

    t_first: Optional[float] = None
    prev_tok_t: Optional[float] = None
    itl_ms_list: List[float] = []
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
        delta = str(delta_obj.get("content") or delta_obj.get("reasoning_content") or "")
        if delta:
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            elif prev_tok_t is not None:
                itl_ms_list.append((now - prev_tok_t) * 1000.0)
            prev_tok_t = now
            chunks.append(delta)

    t_end = time.perf_counter()
    conn.close()

    text = "".join(chunks)
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = max((t_end - t_first) if t_first is not None else (t_end - t0), 1e-6)
    e2e_s = max(t_end - t0, 1e-6)

    prompt_toks = int(usage.get("prompt_tokens") or _count_tokens(user_text, tok_obj))
    gen_toks = int(usage.get("completion_tokens") or _count_tokens(text, tok_obj))
    pp_tok_s = prompt_toks / max(ttft_s, 1e-6)
    tg_tok_s = (max(gen_toks - 1, 1) / decode_s) if gen_toks > 1 else (gen_toks / decode_s)
    e2e_tok_s = gen_toks / e2e_s

    return {
        "t_start": t0,
        "t_first": t_first or t_end,
        "t_end": t_end,
        "saw_done": saw_done,
        "prompt_tokens": prompt_toks,
        "completion_tokens": gen_toks,
        "sse_chunks": len(chunks),
        "ttft_ms": round(ttft_s * 1000.0, 3),
        "decode_ms": round(decode_s * 1000.0, 3),
        "e2e_ms": round(e2e_s * 1000.0, 3),
        "pp_tok_s": round(pp_tok_s, 2),
        "tg_tok_s": round(tg_tok_s, 2),
        "e2e_tok_s": round(e2e_tok_s, 2),
        "itl_ms": itl_ms_list,
        "engine_timings": timings,
    }


# =============================================================================
# Dimension 5: Quality Ingestion Hook (`verify/eval_long_context.py`)
# =============================================================================

def load_quality_report(quality_json_path: Optional[str]) -> Dict[str, Any]:
    if not quality_json_path:
        return {"available": False, "source": None}
    p = Path(quality_json_path)
    if not p.is_file():
        return {"available": False, "source": str(p), "error": "file_not_found"}
    raw = json.loads(p.read_text(encoding="utf-8"))
    summary = raw.get("summary") or {}
    gates = raw.get("gates") or {}
    niah = gates.get("niah") or {}
    long_gen = gates.get("long_gen") or {}
    reg = gates.get("regression") or {}
    equiv = gates.get("prefill_decode_equiv") or {}
    return {
        "available": True,
        "source": str(p),
        "schema_version": raw.get("schema_version"),
        "overall_pass": raw.get("overall_pass"),
        "niah_accuracy": summary.get("niah_accuracy", niah.get("accuracy")),
        "niah_by_length": niah.get("by_length"),
        "long_gen_pass_rate": summary.get("long_gen_pass_rate", long_gen.get("pass_rate")),
        "regression_accuracy": summary.get("regression_accuracy"),
        "arithmetic_accuracy": reg.get("arithmetic_accuracy"),
        "code_accuracy": reg.get("code_accuracy"),
        "prefill_decode_top1_rate": summary.get("prefill_decode_top1_rate", equiv.get("top1_match_rate")),
        "prefill_decode_min_cosine": equiv.get("min_cosine_sim"),
        "prefill_decode_max_abs_err": equiv.get("max_abs_err"),
    }


# =============================================================================
# Optional Server Launcher for Cold-Start Measurement
# =============================================================================

def launch_server_and_wait_ready(
    launch_cmd: str,
    host: str,
    port: int,
    timeout_s: float = 180.0,
) -> Tuple[subprocess.Popen[str], float, List[str]]:
    argv = shlex.split(launch_cmd, posix=(os.name != "nt"))
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    tail: List[str] = []

    def _drain() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            tail.append(ln.rstrip("\n"))
            if len(tail) > 80:
                del tail[:20]

    threading.Thread(target=_drain, daemon=True).start()

    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Launched server exited early (rc={proc.returncode}):\n" + "\n".join(tail[-20:]))
        for probe_path in ("/ready", "/health"):
            try:
                conn = http.client.HTTPConnection(host, port, timeout=2.0)
                conn.request("GET", probe_path)
                r = conn.getresponse()
                _ = r.read()
                conn.close()
                if r.status == 200:
                    return proc, round((time.perf_counter() - t0) * 1000.0, 2), tail
            except OSError:
                pass
        time.sleep(0.15)
    proc.terminate()
    raise RuntimeError(f"Timed out waiting {timeout_s:.0f}s for server ready on {host}:{port}")


# =============================================================================
# Core 6-Dimension Runner (`run` subcommand)
# =============================================================================

def run_six_dim_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    u = urllib.parse.urlparse(args.url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 8080

    tok_obj = _load_optional_tokenizer(args.tokenizer)
    wddm_before = probe_wddm_shared_gpu_memory_mib() if not args.mock_telemetry else {"available": False, "shared_used_mib": None}
    vram_baseline = query_gpu_vram_mib().get("total_used_mib") if not args.mock_telemetry else 1800.0

    launched_proc: Optional[subprocess.Popen[str]] = None
    cold_boot_ms: Optional[float] = args.cold_start_ms
    cold_first_tok_ms: Optional[float] = None
    pids: List[int] = [int(x) for x in (args.pid or [])]

    sampler = GpuTelemetrySampler(interval_ms=args.telemetry_ms, mock=args.mock_telemetry)
    try:
        if args.launch_cmd:
            launched_proc, cold_boot_ms, _ = launch_server_and_wait_ready(
                args.launch_cmd, host, port, timeout_s=args.startup_timeout_s
            )
            pids.append(launched_proc.pid)

        # Probe /health to collect daemon_pid and server metadata
        health: Dict[str, Any] = {}
        try:
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
            conn.request("GET", "/health")
            r = conn.getresponse()
            if r.status == 200:
                health = json.loads(r.read().decode("utf-8"))
                if health.get("daemon_pid"):
                    pids.append(int(health["daemon_pid"]))
            conn.close()
        except Exception:
            pass

        sampler.start()
        time.sleep(0.25)

        # Cold/first request warmup
        warm = run_sse_timed_request(
            host, port, args.model_name, "Reply with OK.", max_tokens=16, tok_obj=tok_obj, session_id="bench-warmup"
        )
        if cold_boot_ms is not None:
            cold_first_tok_ms = round(cold_boot_ms + warm["ttft_ms"], 2)

        vram_resident = query_gpu_vram_mib(pids) if not args.mock_telemetry else {"total_used_mib": 14650.0, "proc_vram_mib": 12850.0}
        host_mem_start = read_proc_rss_hwm_mib(pids)

        # --- Dimension 1: Throughput across context tiers & P:D ratios ---
        scenarios = THROUGHPUT_PRESETS[args.preset]
        dim1_rows: List[Dict[str, Any]] = []
        energy_windows: List[Tuple[float, float, int, int]] = []  # (t0, t1, gen_toks, e2e_toks)
        dim1_all_t0 = time.perf_counter()

        for sc_id, p_toks, g_toks, label in scenarios:
            if args.max_ctx and p_toks + g_toks > args.max_ctx:
                dim1_rows.append({
                    "id": sc_id,
                    "label": label,
                    "skipped": True,
                    "reason": f"exceeds max_ctx={args.max_ctx}",
                })
                continue
            prompt = build_calibrated_prompt(p_toks, sc_id, tok_obj=tok_obj)
            res = run_sse_timed_request(
                host, port, args.model_name, prompt, max_tokens=g_toks, tok_obj=tok_obj, session_id=f"d1-{sc_id}"
            )
            win = sampler.integrate_window(res["t_start"], res["t_end"])
            energy_windows.append((res["t_start"], res["t_end"], res["completion_tokens"], res["prompt_tokens"] + res["completion_tokens"]))
            tok_per_j = (
                round(res["completion_tokens"] / win["energy_j"], 3)
                if (win["energy_j"] and win["energy_j"] > 0)
                else None
            )
            row = {
                "id": sc_id,
                "label": label,
                "skipped": False,
                "target_prompt_tokens": p_toks,
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "ttft_ms": res["ttft_ms"],
                "decode_ms": res["decode_ms"],
                "pp_tok_s": res["pp_tok_s"],
                "tg_tok_s": res["tg_tok_s"],
                "e2e_tok_s": res["e2e_tok_s"],
                "mean_power_w": win["mean_power_w"],
                "decode_tok_per_j": tok_per_j,
            }
            dim1_rows.append(row)
            print(
                f"  [Dim1:{args.name}] {sc_id:<15} | PP={row['pp_tok_s']:7.1f} tok/s | "
                f"TG={row['tg_tok_s']:6.1f} tok/s | TTFT={row['ttft_ms']:7.1f} ms",
                flush=True,
            )

        dim1_all_t1 = time.perf_counter()

        # --- Dimension 2: Tail Latency (Cold Start, TTFT p50/p95, Per-Token ITL p50/p95/p99 & CV) ---
        ttft_samples: List[float] = []
        all_itl_ms: List[float] = []
        lat_t0 = time.perf_counter()
        lat_gen_tokens = 0
        for trial in range(args.latency_trials):
            prompt = build_calibrated_prompt(args.latency_prompt_tokens, f"lat-{trial}", tok_obj=tok_obj)
            res = run_sse_timed_request(
                host,
                port,
                args.model_name,
                prompt,
                max_tokens=args.latency_max_tokens,
                tok_obj=tok_obj,
                session_id=f"d2-t{trial % 4}",
            )
            ttft_samples.append(res["ttft_ms"])
            all_itl_ms.extend(res["itl_ms"])
            lat_gen_tokens += res["completion_tokens"]
        lat_t1 = time.perf_counter()

        ttft_stats = summarize_dist(ttft_samples)
        itl_stats = summarize_dist(all_itl_ms)
        dim2 = {
            "trials": args.latency_trials,
            "prompt_tokens_target": args.latency_prompt_tokens,
            "max_tokens": args.latency_max_tokens,
            "cold_boot_ms": cold_boot_ms,
            "cold_first_token_ms": cold_first_tok_ms,
            "ttft_ms": ttft_stats,
            "itl_ms": itl_stats,
        }
        print(
            f"  [Dim2:{args.name}] TTFT p50={fmt_num(ttft_stats['p50'], 1, 'ms')} p95={fmt_num(ttft_stats['p95'], 1, 'ms')} | "
            f"ITL p50={fmt_num(itl_stats['p50'], 2, 'ms')} p99={fmt_num(itl_stats['p99'], 2, 'ms')} CV={fmt_num(itl_stats['cv'], 3)}",
            flush=True,
        )

        # --- Dimension 3: Energy Efficiency (aggregated over active Dim1 + Dim2 windows) ---
        active_win = sampler.integrate_window(dim1_all_t0, lat_t1)
        total_gen_toks = sum(r.get("completion_tokens", 0) for r in dim1_rows if not r.get("skipped")) + lat_gen_tokens
        total_all_toks = sum(
            r.get("prompt_tokens", 0) + r.get("completion_tokens", 0) for r in dim1_rows if not r.get("skipped")
        ) + lat_gen_tokens
        energy_j = active_win["energy_j"]
        dim3 = {
            "telemetry_available": sampler.available,
            "active_duration_s": active_win["duration_s"],
            "mean_power_w": active_win["mean_power_w"],
            "peak_power_w": active_win["peak_power_w"],
            "total_energy_j": energy_j,
            "decode_tokens_measured": total_gen_toks,
            "decode_tok_per_j": round(total_gen_toks / energy_j, 3) if (energy_j and energy_j > 0) else None,
            "e2e_tok_per_j": round(total_all_toks / energy_j, 3) if (energy_j and energy_j > 0) else None,
        }

        # --- Dimension 4: Memory Footprint (VRAM + WDDM Shared Paging + Host RSS/HWM) ---
        wddm_after = probe_wddm_shared_gpu_memory_mib() if not args.mock_telemetry else {"available": False, "shared_used_mib": None}
        host_mem_peak = read_proc_rss_hwm_mib(pids)
        wddm_delta: Optional[float] = None
        wddm_paging: Optional[bool] = None
        if wddm_before.get("available") and wddm_after.get("available"):
            wddm_delta = round(float(wddm_after["shared_used_mib"]) - float(wddm_before["shared_used_mib"]), 2)
            wddm_paging = (wddm_delta > 128.0)

        # Refresh /health after active benchmark to collect session_metrics & KV telemetry
        health_after: Dict[str, Any] = {}
        try:
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
            conn.request("GET", "/health")
            r = conn.getresponse()
            if r.status == 200:
                health_after = json.loads(r.read().decode("utf-8"))
            conn.close()
        except Exception:
            pass

        dim4 = {
            "vram_baseline_mib": vram_baseline,
            "vram_resident_mib": vram_resident.get("total_used_mib"),
            "vram_peak_mib": active_win["peak_vram_mib"] or vram_resident.get("total_used_mib"),
            "proc_vram_mib": vram_resident.get("proc_vram_mib"),
            "host_rss_start_mib": host_mem_start.get("vm_rss_mib"),
            "host_rss_end_mib": host_mem_peak.get("vm_rss_mib"),
            "host_hwm_mib": host_mem_peak.get("vm_hwm_mib"),
            "wddm_shared_available": bool(wddm_after.get("available")),
            "wddm_shared_baseline_mib": wddm_before.get("shared_used_mib"),
            "wddm_shared_peak_mib": wddm_after.get("shared_used_mib"),
            "wddm_shared_delta_mib": wddm_delta,
            "wddm_paging_detected": wddm_paging,
            "session_metrics": health_after.get("session_metrics") or health.get("session_metrics"),
        }

        # --- Dimension 5: Quality Deviation Hook ---
        dim5 = load_quality_report(args.quality_json)

        # --- Dimension 6: Sustained Thermal Soak (default 600s = 10 min) ---
        dim6: Dict[str, Any] = {"enabled": args.soak_duration_s > 0, "duration_target_s": args.soak_duration_s}
        if args.soak_duration_s > 0:
            soak_t0 = time.perf_counter()
            soak_deadline = soak_t0 + args.soak_duration_s
            bucket_s = max(0.5, float(args.soak_bucket_s))
            buckets: List[Dict[str, Any]] = []
            cur_bucket_t0 = soak_t0
            cur_bucket_toks = 0
            cur_bucket_reqs = 0
            total_soak_toks = 0
            total_soak_reqs = 0
            soak_errors = 0
            req_idx = 0
            soak_prompt = build_calibrated_prompt(args.soak_prompt_tokens, "soak", tok_obj=tok_obj)

            while time.perf_counter() < soak_deadline:
                try:
                    r = run_sse_timed_request(
                        host,
                        port,
                        args.model_name,
                        soak_prompt,
                        max_tokens=args.soak_max_tokens,
                        tok_obj=tok_obj,
                        session_id=f"d6-s{req_idx % 4}",
                    )
                    cur_bucket_toks += r["completion_tokens"]
                    total_soak_toks += r["completion_tokens"]
                    cur_bucket_reqs += 1
                    total_soak_reqs += 1
                except Exception:
                    soak_errors += 1
                req_idx += 1

                now = time.perf_counter()
                if now - cur_bucket_t0 >= bucket_s or now >= soak_deadline:
                    dt_b = max(now - cur_bucket_t0, 1e-6)
                    b_win = sampler.integrate_window(cur_bucket_t0, now)
                    buckets.append({
                        "elapsed_s": round(now - soak_t0, 1),
                        "tok_s": round(cur_bucket_toks / dt_b, 2),
                        "requests": cur_bucket_reqs,
                        "mean_power_w": b_win["mean_power_w"],
                        "mean_temp_c": b_win["mean_temp_c"],
                        "mean_sm_mhz": b_win["mean_sm_mhz"],
                        "mean_mem_mhz": b_win["mean_mem_mhz"],
                    })
                    cur_bucket_t0 = now
                    cur_bucket_toks = 0
                    cur_bucket_reqs = 0

            soak_t1 = time.perf_counter()
            soak_win = sampler.integrate_window(soak_t0, soak_t1)
            tok_series = [b["tok_s"] for b in buckets if b["tok_s"] > 0]
            start_tok_s = tok_series[0] if tok_series else None
            steady_slice = tok_series[max(0, int(len(tok_series) * 0.8)):] if tok_series else []
            steady_tok_s = round(statistics.fmean(steady_slice), 2) if steady_slice else None
            decay_pct = (
                round(((start_tok_s - steady_tok_s) / start_tok_s) * 100.0, 2)
                if (start_tok_s and steady_tok_s is not None and start_tok_s > 0)
                else None
            )
            temps_b = [b["mean_temp_c"] for b in buckets if b["mean_temp_c"] is not None]
            sms_b = [b["mean_sm_mhz"] for b in buckets if b["mean_sm_mhz"] is not None]
            dim6.update({
                "duration_actual_s": round(soak_t1 - soak_t0, 2),
                "requests_completed": total_soak_reqs,
                "total_tokens": total_soak_toks,
                "error_count": soak_errors,
                "start_tok_s": start_tok_s,
                "steady_tok_s": steady_tok_s,
                "throughput_decay_pct": decay_pct,
                "temp_start_c": temps_b[0] if temps_b else None,
                "temp_peak_c": soak_win["peak_temp_c"],
                "sm_clock_start_mhz": sms_b[0] if sms_b else None,
                "sm_clock_steady_mhz": sms_b[-1] if sms_b else None,
                "mem_clock_steady_mhz": soak_win["mean_mem_mhz"],
                "mean_power_w": soak_win["mean_power_w"],
                "buckets": buckets,
            })
            print(
                f"  [Dim6:{args.name}] Soak {dim6['duration_actual_s']}s | start={fmt_num(start_tok_s, 1)} "
                f"steady={fmt_num(steady_tok_s, 1)} tok/s (decay={fmt_num(decay_pct, 2, '%')}) | "
                f"peak_temp={fmt_num(soak_win['peak_temp_c'], 1, 'C')} | errors={soak_errors}",
                flush=True,
            )

        # Provenance: capture repo & competitor git commits + exact flags
        git_commits: Dict[str, Any] = {"qwen4-sm120": probe_git_info(REPO_ROOT)}
        for label, sub in (
            ("ik_llama.cpp", BENCH_DIR / "engines-main" / "ik_llama.cpp"),
            ("llama.cpp", BENCH_DIR / "engines-main" / "llama.cpp"),
            ("exllamav3", BENCH_DIR / "engines-main" / "exllamav3"),
        ):
            info = probe_git_info(sub)
            if info.get("available"):
                git_commits[label] = info
        if args.engine_repo:
            git_commits[args.name] = probe_git_info(Path(args.engine_repo))

        model_size_gib: Optional[float] = None
        if args.model_file and os.path.isfile(args.model_file):
            model_size_gib = round(os.path.getsize(args.model_file) / (1024.0 ** 3), 3)

        report: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "engine": {
                "name": args.name,
                "track": args.track,
                "url": args.url,
                "model_name": args.model_name,
                "model_file": Path(args.model_file).name if args.model_file else None,
                "model_size_gib": model_size_gib,
                "quant_format": args.quant_format,
                "engine_flags": args.engine_flags,
                "health": health,
            },
            "provenance": {
                "repro_command": " ".join(shlex.quote(a) for a in sys.argv),
                "git_commits": git_commits,
                "hardware": probe_hardware_env(),
            },
            "dimensions": {
                "dim1_throughput": dim1_rows,
                "dim2_tail_latency": dim2,
                "dim3_energy": dim3,
                "dim4_memory": dim4,
                "dim5_quality": dim5,
                "dim6_thermal_soak": dim6,
            },
        }
        return report
    finally:
        sampler.stop()
        if launched_proc is not None and launched_proc.poll() is None:
            launched_proc.terminate()
            try:
                launched_proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                launched_proc.kill()


# =============================================================================
# Publication-Ready Markdown Comparison Renderer (`compare` & single-run)
# =============================================================================

def render_comparison_markdown(reports: Sequence[Dict[str, Any]], title: str = "6-Dimension Benchmark Comparison") -> str:
    if not reports:
        return "# Empty Benchmark Report\n"

    lines: List[str] = [f"# {title}", ""]
    hw = (reports[0].get("provenance") or {}).get("hardware") or {}
    gpu = hw.get("gpu") or {}
    if gpu:
        lines.append(
            f"- **Hardware**: {gpu.get('name')} ({fmt_num(gpu.get('vram_total_mib'), 0, ' MiB')}, "
            f"Driver {gpu.get('driver_version')}, TDP {fmt_num(gpu.get('power_limit_w'), 0, ' W')})"
        )
    tracks = sorted({str((r.get("engine") or {}).get("track", "unknown")) for r in reports})
    lines.append(f"- **Track(s)**: {', '.join(tracks)}")
    lines.append(f"- **Generated (UTC)**: {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    lines.append("")

    # Provenance table (flags + git commits)
    lines.extend([
        "## Engine Provenance & Flags",
        "",
        "| Engine | Track | Quant / File | Git Commit | Explicit Flags |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for r in reports:
        eng = r.get("engine") or {}
        prov = r.get("provenance") or {}
        commits = prov.get("git_commits") or {}
        name = eng.get("name", "unknown")
        commit_rec = commits.get(name) or commits.get("qwen4-sm120") or {}
        commit_str = commit_rec.get("commit", "N/A")
        if commit_rec.get("dirty"):
            commit_str += " (dirty)"
        quant = eng.get("quant_format") or eng.get("model_file") or "N/A"
        if eng.get("model_size_gib"):
            quant = f"{quant} ({eng['model_size_gib']} GiB)"
        flags = eng.get("engine_flags") or "(default)"
        lines.append(f"| `{name}` | `{eng.get('track', 'N/A')}` | `{quant}` | `{commit_str}` | `{flags}` |")
    lines.append("")

    # Dimension 1: Throughput
    lines.extend([
        "## Dimension 1: Throughput (PP / TG across Context Tiers & P:D Ratios)",
        "",
        "| Engine | Scenario | Prompt Toks | Gen Toks | PP (tok/s) | TG (tok/s) | TTFT (ms) | Decode (tok/J) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in reports:
        name = (r.get("engine") or {}).get("name", "?")
        for row in (r.get("dimensions") or {}).get("dim1_throughput", []):
            if row.get("skipped"):
                lines.append(f"| `{name}` | {row.get('label')} | - | - | skipped | skipped | - | - |")
            else:
                lines.append(
                    f"| `{name}` | {row.get('label')} | {row.get('prompt_tokens')} | {row.get('completion_tokens')} | "
                    f"{fmt_num(row.get('pp_tok_s'), 1)} | {fmt_num(row.get('tg_tok_s'), 1)} | "
                    f"{fmt_num(row.get('ttft_ms'), 1)} | {fmt_num(row.get('decode_tok_per_j'), 3)} |"
                )
    lines.append("")

    # Dimension 2: Tail Latency
    lines.extend([
        "## Dimension 2: Tail Latency (Cold Start, TTFT, Per-Token ITL & CV)",
        "",
        "| Engine | Cold Boot (ms) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p95 (ms) | ITL p99 (ms) | ITL CV |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in reports:
        name = (r.get("engine") or {}).get("name", "?")
        d2 = (r.get("dimensions") or {}).get("dim2_tail_latency") or {}
        ttft = d2.get("ttft_ms") or {}
        itl = d2.get("itl_ms") or {}
        lines.append(
            f"| `{name}` | {fmt_num(d2.get('cold_boot_ms'), 1)} | {fmt_num(ttft.get('p50'), 1)} | "
            f"{fmt_num(ttft.get('p95'), 1)} | {fmt_num(itl.get('p50'), 2)} | "
            f"{fmt_num(itl.get('p95'), 2)} | {fmt_num(itl.get('p99'), 2)} | {fmt_num(itl.get('cv'), 4)} |"
        )
    lines.append("")

    # Dimension 3 & 4: Energy & Memory
    lines.extend([
        "## Dimension 3 & 4: Energy Efficiency & Memory Footprint",
        "",
        "| Engine | Mean Power (W) | Peak Power (W) | Decode (tok/J) | VRAM Peak (MiB) | Host HWM (MiB) | WDDM Shared Delta (MiB) | Paging? |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for r in reports:
        name = (r.get("engine") or {}).get("name", "?")
        d3 = (r.get("dimensions") or {}).get("dim3_energy") or {}
        d4 = (r.get("dimensions") or {}).get("dim4_memory") or {}
        paging = "YES" if d4.get("wddm_paging_detected") is True else ("NO" if d4.get("wddm_paging_detected") is False else "N/A")
        lines.append(
            f"| `{name}` | {fmt_num(d3.get('mean_power_w'), 1)} | {fmt_num(d3.get('peak_power_w'), 1)} | "
            f"{fmt_num(d3.get('decode_tok_per_j'), 3)} | {fmt_num(d4.get('vram_peak_mib'), 0)} | "
            f"{fmt_num(d4.get('host_hwm_mib'), 1)} | {fmt_num(d4.get('wddm_shared_delta_mib'), 1)} | {paging} |"
        )
    lines.append("")

    # Dimension 5: Quality Deviation
    lines.extend([
        "## Dimension 5: Quality & Long-Context Equivalence (`eval_long_context.py`)",
        "",
        "| Engine | Overall Pass | NIAH Accuracy | Long-Gen Pass | Regression Acc | Prefill/Decode Top-1 | Min Cosine |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in reports:
        name = (r.get("engine") or {}).get("name", "?")
        d5 = (r.get("dimensions") or {}).get("dim5_quality") or {}
        if not d5.get("available"):
            lines.append(f"| `{name}` | N/A | N/A | N/A | N/A | N/A | N/A |")
        else:
            op = "PASS" if d5.get("overall_pass") else "FAIL"
            lines.append(
                f"| `{name}` | {op} | {fmt_num(d5.get('niah_accuracy'), 3)} | "
                f"{fmt_num(d5.get('long_gen_pass_rate'), 3)} | {fmt_num(d5.get('regression_accuracy'), 3)} | "
                f"{fmt_num(d5.get('prefill_decode_top1_rate'), 4)} | {fmt_num(d5.get('prefill_decode_min_cosine'), 5)} |"
            )
    lines.append("")

    # Dimension 6: Sustained Thermal Soak
    lines.extend([
        "## Dimension 6: Sustained Thermal Soak",
        "",
        "| Engine | Duration (s) | Start (tok/s) | Steady (tok/s) | Decay (%) | Peak Temp (C) | SM Clock Steady (MHz) | Mean Power (W) | Errors |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in reports:
        name = (r.get("engine") or {}).get("name", "?")
        d6 = (r.get("dimensions") or {}).get("dim6_thermal_soak") or {}
        if not d6.get("enabled"):
            lines.append(f"| `{name}` | skipped | - | - | - | - | - | - | - |")
        else:
            lines.append(
                f"| `{name}` | {fmt_num(d6.get('duration_actual_s'), 1)} | {fmt_num(d6.get('start_tok_s'), 1)} | "
                f"{fmt_num(d6.get('steady_tok_s'), 1)} | {fmt_num(d6.get('throughput_decay_pct'), 2, '%')} | "
                f"{fmt_num(d6.get('temp_peak_c'), 1)} | {fmt_num(d6.get('sm_clock_steady_mhz'), 0)} | "
                f"{fmt_num(d6.get('mean_power_w'), 1)} | {d6.get('error_count', 0)} |"
            )
    lines.append("")

    # Reproduction commands
    lines.extend(["## Reproduction Commands", ""])
    for r in reports:
        name = (r.get("engine") or {}).get("name", "?")
        cmd = (r.get("provenance") or {}).get("repro_command", "")
        lines.append(f"- **{name}**: `{cmd}`")
    lines.append("")
    return "\n".join(lines)


# =============================================================================
# CPU-Only End-to-End Self-Test
# =============================================================================

def run_self_test() -> int:
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import q4sm120_chat_server as srv_mod  # noqa: E402
    from http.server import ThreadingHTTPServer

    tok = srv_mod.TokenizerBridge("", "", "", mock=True)
    eng = srv_mod.EngineBackend("mock", "mock", None, None, None, tok, "qwen4-mock", persistent_daemon=False)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # Create mock eval_long_context.py output matching @verifier's exact schema
        qual_path = td_path / "eval_long_context.json"
        qual_path.write_text(
            json.dumps({
                "schema_version": "1.0",
                "timestamp_utc": "2026-01-01T00:00:00Z",
                "engine": {"name": "q4sm120_mock", "endpoint": f"http://127.0.0.1:{port}", "model": "qwen4-mock", "cli_bin": None},
                "overall_pass": True,
                "summary": {
                    "niah_accuracy": 1.0,
                    "long_gen_pass_rate": 1.0,
                    "regression_accuracy": 0.95,
                    "prefill_decode_top1_rate": 0.985,
                },
                "gates": {
                    "niah": {"pass": True, "accuracy": 1.0, "passed": 5, "total": 5, "by_length": {"4096": 1.0}, "cases": []},
                    "long_gen": {"pass": True, "pass_rate": 1.0, "cases": []},
                    "regression": {"pass": True, "arithmetic_accuracy": 1.0, "code_accuracy": 0.9, "cases": []},
                    "prefill_decode_equiv": {
                        "pass": True,
                        "mode": "fp8_w4a16",
                        "top1_match_rate": 0.985,
                        "max_abs_err": 0.012,
                        "min_cosine_sim": 0.9994,
                        "tokens_checked": 64,
                        "cases": [],
                    },
                },
            }),
            encoding="utf-8",
        )

        try:
            ns_a = argparse.Namespace(
                name="q4sm120_mock",
                track="iso-quality",
                url=f"http://127.0.0.1:{port}",
                launch_cmd=None,
                startup_timeout_s=30.0,
                cold_start_ms=4200.0,
                model_name="qwen4-mock",
                model_file=None,
                quant_format="q4sm120-v2.3",
                engine_flags="--spec sam --prefill-mode fp8_w4a16",
                engine_repo=str(REPO_ROOT),
                tokenizer=None,
                pid=[os.getpid()],
                preset="mock",
                max_ctx=None,
                latency_trials=4,
                latency_prompt_tokens=32,
                latency_max_tokens=16,
                telemetry_ms=100,
                mock_telemetry=True,
                quality_json=str(qual_path),
                soak_duration_s=1.5,
                soak_bucket_s=0.5,
                soak_prompt_tokens=32,
                soak_max_tokens=16,
            )
            rep_a = run_six_dim_benchmark(ns_a)
            ns_b = argparse.Namespace(**{**vars(ns_a), "name": "ik_llama_mock", "quant_format": "UD-IQ2_XS", "engine_flags": "-fmoe 1 -dple"})
            rep_b = run_six_dim_benchmark(ns_b)

            # Validate all 6 dimensions populated
            dims = rep_a["dimensions"]
            assert len(dims["dim1_throughput"]) == 2
            assert dims["dim2_tail_latency"]["trials"] == 4
            assert dims["dim2_tail_latency"]["ttft_ms"]["p50"] is not None
            assert dims["dim2_tail_latency"]["itl_ms"]["cv"] is not None
            assert dims["dim3_energy"]["mean_power_w"] is not None
            assert dims["dim3_energy"]["decode_tok_per_j"] is not None
            assert dims["dim4_memory"]["vram_peak_mib"] is not None
            assert dims["dim5_quality"]["available"] is True and dims["dim5_quality"]["overall_pass"] is True
            assert dims["dim5_quality"]["niah_accuracy"] == 1.0
            assert dims["dim6_thermal_soak"]["enabled"] is True and dims["dim6_thermal_soak"]["requests_completed"] >= 1

            md = render_comparison_markdown([rep_a, rep_b], title="Self-Test 6-Dim Comparison")
            for heading in (
                "Dimension 1: Throughput",
                "Dimension 2: Tail Latency",
                "Dimension 3 & 4: Energy Efficiency & Memory Footprint",
                "Dimension 5: Quality & Long-Context Equivalence",
                "Dimension 6: Sustained Thermal Soak",
                "Reproduction Commands",
            ):
                assert heading in md, f"Missing heading in Markdown: {heading}"
            print("BENCH_SIX_DIM_SELF_TEST_PASS: all 6 dimensions + JSON + Markdown comparison verified")
            return 0
        finally:
            srv.shutdown()
            srv.server_close()


# =============================================================================
# CLI Entrypoint
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="6-Dimension Apples-to-Apples Inference Benchmark Harness")
    sub = p.add_subparsers(dest="subcmd", required=True)

    sr = sub.add_parser("run", help="Run 6-dimension benchmark against an OpenAI-compatible engine")
    sr.add_argument("--name", required=True, help="Engine label (e.g. q4sm120, ik_llama, llama_dio)")
    sr.add_argument("--track", default="iso-quality", choices=["same-file", "iso-quality"])
    sr.add_argument("--url", default="http://127.0.0.1:8080")
    sr.add_argument("--launch-cmd", default=None, help="Optional command to spawn server and measure cold start")
    sr.add_argument("--startup-timeout-s", type=float, default=180.0)
    sr.add_argument("--cold-start-ms", type=float, default=None, help="Optional pre-measured cold-start ms when reusing live server")
    sr.add_argument("--model-name", default="qwen4-35b-a3b-q4sm120")
    sr.add_argument("--model-file", default=None, help="Model weight file path (for size logging)")
    sr.add_argument("--quant-format", default=None, help="Quantization / format tag (e.g. q4sm120-v2.3, UD-IQ2_XS)")
    sr.add_argument("--engine-flags", default="", help="Explicit engine CLI flags recorded in provenance table")
    sr.add_argument("--engine-repo", default=None, help="Optional competitor git repo path for commit logging")
    sr.add_argument("--tokenizer", default=os.environ.get("QWEN4_TOKENIZER_JSON"))
    sr.add_argument("--pid", type=int, action="append", default=None)
    sr.add_argument("--preset", default="quick", choices=sorted(THROUGHPUT_PRESETS.keys()))
    sr.add_argument("--max-ctx", type=int, default=None, help="Skip Dim1 scenarios exceeding this context budget")
    sr.add_argument("--latency-trials", type=int, default=10)
    sr.add_argument("--latency-prompt-tokens", type=int, default=512)
    sr.add_argument("--latency-max-tokens", type=int, default=128)
    sr.add_argument("--telemetry-ms", type=int, default=200)
    sr.add_argument("--mock-telemetry", action="store_true", help="Use synthetic GPU telemetry (CPU testing only)")
    sr.add_argument("--quality-json", default=None, help="Path to verify/eval_long_context.py JSON report")
    sr.add_argument("--soak-duration-s", type=float, default=600.0, help="Sustained thermal soak duration in seconds (0=skip)")
    sr.add_argument("--soak-bucket-s", type=float, default=30.0)
    sr.add_argument("--soak-prompt-tokens", type=int, default=1024)
    sr.add_argument("--soak-max-tokens", type=int, default=128)
    sr.add_argument("--json-out", default=None)
    sr.add_argument("--md-out", default=None)

    sc = sub.add_parser("compare", help="Combine 2+ JSON reports into a side-by-side Markdown + JSON comparison")
    sc.add_argument("--inputs", nargs="+", required=True, help="Input JSON files from `bench_six_dim.py run`")
    sc.add_argument("--title", default="Qwen4-35B-A3B 6-Dimension Apples-to-Apples Benchmark")
    sc.add_argument("--md-out", default=None)
    sc.add_argument("--json-out", default=None)

    sub.add_parser("self-test", help="Run GPU-free end-to-end verification of all 6 dimensions")

    args = p.parse_args(argv)
    if args.subcmd == "self-test":
        return run_self_test()

    if args.subcmd == "run":
        report = run_six_dim_benchmark(args)
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        md = render_comparison_markdown([report], title=f"6-Dimension Benchmark: {args.name}")
        if args.md_out:
            Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.md_out).write_text(md, encoding="utf-8")
        else:
            print("\n" + md)
        return 0

    if args.subcmd == "compare":
        reports = [json.loads(Path(fp).read_text(encoding="utf-8")) for fp in args.inputs]
        md = render_comparison_markdown(reports, title=args.title)
        if args.md_out:
            Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.md_out).write_text(md, encoding="utf-8")
        else:
            print(md)
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(
                json.dumps({"schema_version": SCHEMA_VERSION, "reports": reports}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
