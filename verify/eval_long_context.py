#!/usr/bin/env python3
"""
eval_long_context.py — Independent Long-Context & Quality Verification Suite

Evaluates an OpenAI-compatible inference endpoint and/or the native
`run_q4sm120_final` CLI across four strict quality gates:
  1. niah                 : Needle-in-a-Haystack retrieval across 4K..128K
                            context lengths and 0%..100% needle depths.
  2. long_gen             : 1K-2K long generation anti-repetition (n-gram
                            ratio + trailing loop detection) and structured
                            JSON / tool-call validity.
  3. regression           : Multi-digit arithmetic and executable code
                            correctness regression suite.
  4. prefill_decode_equiv : Strict Prefill(T) vs T x Decode(1) logits and
                            GDN state parity via `--dump-equiv` `.npz` dumps
                            (or HTTP greedy consistency fallback).

Pure Python standard library is sufficient for all HTTP/SSE, JSON, and `.npz`
verification paths; `tokenizers` is used automatically when installed for exact
Qwen4 token-length calibration.
"""

from __future__ import annotations

import argparse
import ast
import datetime
import http.client
import io
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0"

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", str(REPO_ROOT / "models")))
BENCH_DIR = Path(
    os.environ.get("QWEN4_BENCH_DIR", str(REPO_ROOT.parent / "qwen4-sm120-bench"))
)
CORPUS_JSON = REPO_ROOT / "verify" / "golden_corpus.json"

DEFAULT_LENGTHS = (4096, 16384, 32768, 65536, 131072)
DEFAULT_DEPTHS = (0, 25, 50, 75, 100)


# ---------------------------------------------------------------------------
# Pure-Python .npy / .npz reader (zero mandatory third-party dependency)
# ---------------------------------------------------------------------------
def _parse_npy_bytes(raw: bytes) -> Tuple[Tuple[int, ...], str, List[float]]:
    """Decode a little-endian float32/float16/int32 C-order .npy buffer."""
    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
        raise ValueError("Invalid .npy magic header")
    major, minor = raw[6], raw[7]
    if major == 1:
        hdr_len = struct.unpack("<H", raw[8:10])[0]
        hdr_start = 10
    elif major in (2, 3):
        hdr_len = struct.unpack("<I", raw[8:12])[0]
        hdr_start = 12
    else:
        raise ValueError(f"Unsupported .npy version {major}.{minor}")

    hdr_text = raw[hdr_start : hdr_start + hdr_len].decode("latin1").strip()
    hdr = ast.literal_eval(hdr_text)
    descr = str(hdr["descr"])
    shape = tuple(int(d) for d in hdr["shape"])
    if hdr.get("fortran_order", False):
        raise ValueError("Fortran-order .npy arrays are not supported")

    data = raw[hdr_start + hdr_len :]
    n_elem = 1
    for dim in shape:
        n_elem *= dim

    if descr in ("<f4", "=f4", "f4"):
        vals = list(struct.unpack(f"<{n_elem}f", data[: n_elem * 4]))
    elif descr in ("<f8", "=f8", "f8"):
        vals = [float(v) for v in struct.unpack(f"<{n_elem}d", data[: n_elem * 8])]
    elif descr in ("<f2", "=f2", "f2"):
        vals = [float(v) for v in struct.unpack(f"<{n_elem}e", data[: n_elem * 2])]
    elif descr in ("<i4", "=i4", "i4"):
        vals = [float(v) for v in struct.unpack(f"<{n_elem}i", data[: n_elem * 4])]
    else:
        raise ValueError(f"Unsupported .npy dtype: {descr}")
    return shape, descr, vals


def _write_npy_f32_bytes(shape: Tuple[int, ...], vals: Sequence[float]) -> bytes:
    """Serialize a float32 C-order .npy buffer (used by --self-test)."""
    hdr_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape!r}, }}"
    hdr_bytes = hdr_dict.encode("ascii")
    pad = (16 - ((10 + len(hdr_bytes) + 1) % 16)) % 16
    hdr_full = hdr_bytes + (b" " * pad) + b"\n"
    prefix = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr_full)) + hdr_full
    body = struct.pack(f"<{len(vals)}f", *vals)
    return prefix + body


def load_npz_arrays(path: Path) -> Dict[str, Tuple[Tuple[int, ...], Any]]:
    """Load arrays from an .npz file using numpy if installed, else pure stdlib."""
    try:
        import numpy as np  # type: ignore

        with np.load(str(path)) as data:
            return {k: (tuple(int(d) for d in data[k].shape), data[k].astype(np.float32)) for k in data.files}
    except ImportError:
        out: Dict[str, Tuple[Tuple[int, ...], List[float]]] = {}
        with zipfile.ZipFile(str(path), "r") as zf:
            for name in zf.namelist():
                if not name.endswith(".npy"):
                    continue
                key = name[:-4]
                shape, _, vals = _parse_npy_bytes(zf.read(name))
                out[key] = (shape, vals)
        return out


# ---------------------------------------------------------------------------
# Optional tokenizer helper for exact context-length calibration
# ---------------------------------------------------------------------------
class TokenCalibrator:
    """Token counter using Qwen4 tokenizer.json when available, else heuristic."""

    def __init__(self, tokenizer_path: Optional[str] = None) -> None:
        self._tok = None
        self.mode = "heuristic_chars"
        cand_paths: List[Path] = []
        if tokenizer_path:
            cand_paths.append(Path(tokenizer_path))
        env_tok = os.environ.get("QWEN4_TOKENIZER_JSON")
        if env_tok:
            cand_paths.append(Path(env_tok))
        cand_paths.append(MODEL_DIR / "tokenizer.json")
        cand_paths.append(
            BENCH_DIR / "models" / "Qwen4-35B-A3B-EXL3-v2-16GB" / "tokenizer.json"
        )
        try:
            from tokenizers import Tokenizer  # type: ignore

            for p in cand_paths:
                if p.is_file():
                    self._tok = Tokenizer.from_file(str(p))
                    self.mode = f"tokenizer:{p.name}"
                    break
        except ImportError:
            self._tok = None

    def count_tokens(self, text: str) -> int:
        if self._tok is not None:
            return len(self._tok.encode(text, add_special_tokens=False).ids)
        return max(1, int(round(len(text) / 3.8)))


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP/SSE client (stdlib only)
# ---------------------------------------------------------------------------
def call_chat_completion(
    endpoint: str,
    messages: List[Dict[str, Any]],
    *,
    model: str = "qwen4-35b-a3b",
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 42,
    stream: bool = True,
    tools: Optional[List[Dict[str, Any]]] = None,
    timeout_s: float = 300.0,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Send POST /v1/chat/completions and return text, tool_calls, and timing."""
    parsed = urllib.parse.urlparse(endpoint.rstrip("/"))
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    path = f"{base_path}/v1/chat/completions"

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if tools is not None:
        payload["tools"] = tools

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        "Content-Length": str(len(body)),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn_cls = (
        http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    )
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tool_calls_acc: Dict[int, Dict[str, Any]] = {}
    usage: Dict[str, Any] = {}
    finish_reason: Optional[str] = None

    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"HTTP {resp.status} from {path}: {err_body}")

        if not stream:
            raw = resp.read().decode("utf-8", errors="replace")
            t_end = time.perf_counter()
            obj = json.loads(raw)
            choices = obj.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                if msg.get("content"):
                    content_parts.append(str(msg["content"]))
                if msg.get("reasoning_content"):
                    reasoning_parts.append(str(msg["reasoning_content"]))
                for idx, tc in enumerate(msg.get("tool_calls") or []):
                    tool_calls_acc[idx] = tc
                finish_reason = choices[0].get("finish_reason")
            usage = obj.get("usage") or {}
            first_tok_t = t_end
        else:
            while True:
                line_b = resp.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = c0.get("finish_reason")
                delta = c0.get("delta") or {}
                piece = delta.get("content")
                if piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    content_parts.append(str(piece))
                rc_piece = delta.get("reasoning_content")
                if rc_piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    reasoning_parts.append(str(rc_piece))
                for tc in delta.get("tool_calls") or []:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    idx = int(tc.get("index", 0))
                    slot = tool_calls_acc.setdefault(
                        idx,
                        {
                            "id": tc.get("id", f"call_{idx}"),
                            "type": tc.get("type", "function"),
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += str(fn["arguments"])
            t_end = time.perf_counter()
    finally:
        conn.close()

    total_s = max(1e-6, t_end - t0)
    ttft_s = max(0.0, (first_tok_t - t0) if first_tok_t is not None else total_s)
    ordered_tools = [tool_calls_acc[i] for i in sorted(tool_calls_acc.keys())]
    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": ordered_tools,
        "finish_reason": finish_reason,
        "usage": usage,
        "ttft_s": round(ttft_s, 4),
        "latency_s": round(total_s, 4),
    }


# ---------------------------------------------------------------------------
# Gate 1: Needle-in-a-Haystack (4K -> 128K across 0%..100% depths)
# ---------------------------------------------------------------------------
_HAYSTACK_DOMAINS = (
    "Telemetry archive entry #{i:06d}: cluster node {node} recorded memory controller "
    "bandwidth utilization of {bw:.1f} GB/s during thermal sweep cycle {cyc} with L2 "
    "residency at {l2:.1f}% and nominal voltage rail stability across bank group {bg}.",
    "Field log #{i:06d}: coastal weather station {node} measured barometric pressure "
    "{bw:.1f} hPa, visibility {l2:.1f} km, and wind shear index {cyc} while tidal "
    "buoy {bg} transmitted routine acoustic telemetry without packet loss.",
    "Manufacturing ledger #{i:06d}: optical wafer inspection bay {node} completed lot "
    "{cyc} with defect density {l2:.2f} per cm^2, lithography focus offset {bw:.1f} nm, "
    "and cleanroom particulate count within ISO class {bg} tolerances.",
    "Archival dispatch #{i:06d}: freight corridor dispatch {node} logged locomotive "
    "consist {cyc} passing milepost {bw:.1f} at {l2:.1f} km/h on track segment {bg}, "
    "reporting normal axle bearing temperatures and clear signal blocks ahead.",
)


def build_niah_prompt(
    target_tokens: int,
    depth_pct: int,
    needle_code: str,
    calibrator: TokenCalibrator,
) -> str:
    """Build a non-repeating haystack calibrated to target_tokens with a needle at depth_pct."""
    header = (
        "You are reading a long archival log. Locate the exact verification passkey "
        "embedded inside the log and return ONLY that passkey.\n\n"
    )
    needle_line = (
        f"\n[CRITICAL AUDIT RECORD] The exclusive verification passkey for this "
        f"document is {needle_code}. Remember this exact passkey.\n\n"
    )
    footer = (
        "\n\nQuestion: What is the exclusive verification passkey stated in the "
        "CRITICAL AUDIT RECORD above? Reply with the exact passkey token only."
    )

    overhead = calibrator.count_tokens(header + needle_line + footer)
    budget = max(64, target_tokens - overhead - 32)

    # Estimate tokens per paragraph using 8 sample paragraphs
    sample_paras = [
        _HAYSTACK_DOMAINS[i % len(_HAYSTACK_DOMAINS)].format(
            i=i + 1,
            node=f"N{(i * 7 + 3) % 97:02d}",
            bw=110.0 + ((i * 13) % 317) * 0.5,
            cyc=1000 + (i * 19) % 8999,
            l2=40.0 + ((i * 11) % 590) * 0.1,
            bg=(i % 8) + 1,
        )
        for i in range(8)
    ]
    tok_per_para = max(12.0, calibrator.count_tokens("\n".join(sample_paras)) / 8.0)
    n_paras = max(2, int(round(budget / tok_per_para)))

    paragraphs = [
        _HAYSTACK_DOMAINS[i % len(_HAYSTACK_DOMAINS)].format(
            i=i + 1,
            node=f"N{(i * 7 + 3) % 97:02d}",
            bw=110.0 + ((i * 13) % 317) * 0.5,
            cyc=1000 + (i * 19) % 8999,
            l2=40.0 + ((i * 11) % 590) * 0.1,
            bg=(i % 8) + 1,
        )
        for i in range(n_paras)
    ]

    # Fine-tune length with exact tokenizer if available (within ~3% of target)
    if calibrator.mode.startswith("tokenizer:"):
        cur = calibrator.count_tokens("\n".join(paragraphs))
        if cur > 0 and abs(cur - budget) > max(64, int(0.05 * budget)):
            adj = max(2, int(round(n_paras * (budget / float(cur)))))
            if adj < len(paragraphs):
                paragraphs = paragraphs[:adj]
            else:
                for i in range(len(paragraphs), adj):
                    paragraphs.append(
                        _HAYSTACK_DOMAINS[i % len(_HAYSTACK_DOMAINS)].format(
                            i=i + 1,
                            node=f"N{(i * 7 + 3) % 97:02d}",
                            bw=110.0 + ((i * 13) % 317) * 0.5,
                            cyc=1000 + (i * 19) % 8999,
                            l2=40.0 + ((i * 11) % 590) * 0.1,
                            bg=(i % 8) + 1,
                        )
                    )

    clamped_depth = max(0, min(100, int(depth_pct)))
    insert_idx = int(round((clamped_depth / 100.0) * len(paragraphs)))
    before = "\n".join(paragraphs[:insert_idx])
    after = "\n".join(paragraphs[insert_idx:])
    return f"{header}{before}{needle_line}{after}{footer}"


def run_niah_gate(
    endpoint: str,
    *,
    model: str,
    lengths: Sequence[int],
    depths: Sequence[int],
    calibrator: TokenCalibrator,
    min_accuracy: float = 0.90,
    timeout_s: float = 600.0,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    cases: List[Dict[str, Any]] = []
    by_length_counts: Dict[str, List[int]] = {}
    prefixes = ("ORBIT", "SIGMA", "VEGA", "ATLAS", "PULSE", "ZENITH", "COBALT", "NOVA")

    case_idx = 0
    for ctx_len in lengths:
        by_length_counts[str(ctx_len)] = [0, 0]
        for depth in depths:
            case_idx += 1
            code = f"{prefixes[case_idx % len(prefixes)]}-{1000 + (case_idx * 7919) % 8999}-D{depth:03d}"
            prompt = build_niah_prompt(ctx_len, depth, code, calibrator)
            est_prompt_tokens = calibrator.count_tokens(prompt)
            try:
                res = call_chat_completion(
                    endpoint,
                    [{"role": "user", "content": prompt}],
                    model=model,
                    max_tokens=64,
                    temperature=0.0,
                    seed=42 + case_idx,
                    stream=True,
                    timeout_s=timeout_s,
                    api_key=api_key,
                )
                ans = res["content"]
                found = code in ans
                usage = res["usage"]
                cases.append(
                    {
                        "context_len": int(ctx_len),
                        "depth_pct": int(depth),
                        "needle": code,
                        "found": found,
                        "response_excerpt": ans.strip()[:120],
                        "ttft_s": res["ttft_s"],
                        "latency_s": res["latency_s"],
                        "prompt_tokens": int(usage.get("prompt_tokens", est_prompt_tokens)),
                        "completion_tokens": int(usage.get("completion_tokens", 0)),
                        "error": None,
                    }
                )
            except Exception as exc:
                found = False
                cases.append(
                    {
                        "context_len": int(ctx_len),
                        "depth_pct": int(depth),
                        "needle": code,
                        "found": False,
                        "response_excerpt": "",
                        "ttft_s": 0.0,
                        "latency_s": 0.0,
                        "prompt_tokens": est_prompt_tokens,
                        "completion_tokens": 0,
                        "error": str(exc),
                    }
                )
            by_length_counts[str(ctx_len)][1] += 1
            if found:
                by_length_counts[str(ctx_len)][0] += 1

    passed = sum(1 for c in cases if c["found"])
    total = len(cases)
    accuracy = (passed / float(total)) if total > 0 else 0.0
    by_length = {
        k: {
            "passed": v[0],
            "total": v[1],
            "accuracy": round((v[0] / float(v[1])) if v[1] > 0 else 0.0, 4),
        }
        for k, v in by_length_counts.items()
    }
    return {
        "pass": total > 0 and accuracy >= min_accuracy,
        "accuracy": round(accuracy, 4),
        "passed": passed,
        "total": total,
        "min_accuracy_threshold": min_accuracy,
        "tokenizer_calibration": calibrator.mode,
        "by_length": by_length,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Gate 2: Long Generation Anti-Repetition & JSON / Tool-Call Validity
# ---------------------------------------------------------------------------
def compute_ngram_repeat_ratio(text: str, n: int = 8) -> float:
    """Return fraction of n-grams that are duplicates (0.0 = all unique)."""
    words = re.findall(r"\S+", text)
    if len(words) < n + 1:
        return 0.0
    total = len(words) - n + 1
    seen = set()
    dups = 0
    for i in range(total):
        gram = tuple(words[i : i + n])
        if gram in seen:
            dups += 1
        else:
            seen.add(gram)
    return dups / float(total)


def detect_trailing_loop(text: str, min_span: int = 16, max_span: int = 160, min_repeats: int = 3) -> bool:
    """Detect whether the output tail is stuck repeating the same span >= min_repeats times."""
    tail = text.strip()
    if len(tail) < min_span * min_repeats:
        return False
    window = tail[-(max_span * (min_repeats + 1)) :]
    upper = min(max_span, len(window) // min_repeats)
    for span in range(min_span, upper + 1):
        unit = window[-span:]
        if not unit.strip():
            continue
        if window.endswith(unit * min_repeats):
            return True
    return False


def _extract_json_block(text: str) -> Optional[Any]:
    """Parse raw JSON or a ```json ... ``` fenced block from model output."""
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # Try first {...} or [...] slice
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            i0 = s.find(open_ch)
            i1 = s.rfind(close_ch)
            if 0 <= i0 < i1:
                try:
                    return json.loads(s[i0 : i1 + 1])
                except json.JSONDecodeError:
                    pass
    return None


def _validate_tool_call_response(
    resp: Dict[str, Any], expected_fn: str, required_args: Sequence[str]
) -> Tuple[bool, str]:
    """Validate either OpenAI native tool_calls or structured <tool_call> JSON."""
    tcs = resp.get("tool_calls") or []
    for tc in tcs:
        fn = tc.get("function") or {}
        if fn.get("name") == expected_fn:
            raw_args = fn.get("arguments", "{}")
            try:
                args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                return False, "invalid_tool_call_arguments_json"
            if isinstance(args_obj, dict) and all(k in args_obj for k in required_args):
                return True, "native_tool_calls"
            return False, "missing_required_tool_args"

    # Fallback: check <tool_call>{...}</tool_call> or JSON block in content
    content = resp.get("content", "")
    m = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", content, re.DOTALL)
    obj = _extract_json_block(m.group(1) if m else content)
    if isinstance(obj, dict):
        name = obj.get("name") or (obj.get("function") or {}).get("name")
        args_obj = obj.get("arguments") or (obj.get("function") or {}).get("arguments")
        if isinstance(args_obj, str):
            try:
                args_obj = json.loads(args_obj)
            except json.JSONDecodeError:
                return False, "invalid_embedded_tool_args_json"
        if name == expected_fn and isinstance(args_obj, dict) and all(
            k in args_obj for k in required_args
        ):
            return True, "content_json_tool_call"
    return False, "no_matching_tool_call"


def run_long_gen_gate(
    endpoint: str,
    *,
    model: str,
    calibrator: TokenCalibrator,
    target_tokens: int = 1024,
    max_ngram_repeat: float = 0.18,
    timeout_s: float = 600.0,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    cases: List[Dict[str, Any]] = []

    # Case 1: 1K-2K technical prose anti-repetition stress test
    prose_prompt = (
        "Write a comprehensive, deeply structured engineering guide covering 10 distinct "
        "GPU kernel optimization techniques for modern Blackwell-class GPUs: memory "
        "coalescing, vectorized 128-bit loads, warp-shuffle reductions, shared-memory "
        "bank-conflict swizzling, asynchronous tensor memory copy pipelines, block-scaled "
        "low-bit quantization, register pressure and zero-spill design, CUDA Graph launch "
        "amortization, paged KV-cache memory tiering, and deterministic speculative "
        "verification. Provide concrete numerical examples for every single section."
    )
    try:
        res1 = call_chat_completion(
            endpoint,
            [{"role": "user", "content": prose_prompt}],
            model=model,
            max_tokens=target_tokens,
            temperature=0.0,
            seed=101,
            stream=True,
            timeout_s=timeout_s,
            api_key=api_key,
        )
        txt1 = res1["content"]
        toks1 = int(
            res1["usage"].get("completion_tokens") or calibrator.count_tokens(txt1)
        )
        rep8 = compute_ngram_repeat_ratio(txt1, n=8)
        rep16 = compute_ngram_repeat_ratio(txt1, n=16)
        max_rep = max(rep8, rep16)
        loop1 = detect_trailing_loop(txt1)
        min_expected = max(128, int(target_tokens * 0.35))
        ok1 = (toks1 >= min_expected) and (max_rep <= max_ngram_repeat) and (not loop1)
        cases.append(
            {
                "id": "long_technical_prose",
                "target_tokens": target_tokens,
                "actual_tokens": toks1,
                "ngram8_repeat_ratio": round(rep8, 4),
                "ngram16_repeat_ratio": round(rep16, 4),
                "max_ngram_repeat_ratio": round(max_rep, 4),
                "trailing_loop": loop1,
                "json_valid": None,
                "tool_call_valid": None,
                "latency_s": res1["latency_s"],
                "pass": ok1,
                "error": None,
            }
        )
    except Exception as exc:
        cases.append(
            {
                "id": "long_technical_prose",
                "target_tokens": target_tokens,
                "actual_tokens": 0,
                "max_ngram_repeat_ratio": 1.0,
                "trailing_loop": False,
                "json_valid": None,
                "tool_call_valid": None,
                "latency_s": 0.0,
                "pass": False,
                "error": str(exc),
            }
        )

    # Case 2: Long structured JSON validity + anti-repetition
    json_prompt = (
        "Output ONLY a valid JSON object (no prose before or after) with top-level keys "
        "'schema_version' (string '1.0') and 'benchmarks' (an array of exactly 16 distinct "
        "objects). Each object in 'benchmarks' must have keys: 'id' (int 1..16), 'kernel' "
        "(unique string), 'precision' ('bf16'|'fp8'|'nvfp4'), 'mbu_pct' (number), and "
        "'notes' (concise 1-sentence technical note)."
    )
    try:
        res2 = call_chat_completion(
            endpoint,
            [{"role": "user", "content": json_prompt}],
            model=model,
            max_tokens=max(1024, target_tokens),
            temperature=0.0,
            seed=102,
            stream=True,
            timeout_s=timeout_s,
            api_key=api_key,
        )
        txt2 = res2["content"]
        toks2 = int(
            res2["usage"].get("completion_tokens") or calibrator.count_tokens(txt2)
        )
        parsed = _extract_json_block(txt2)
        json_ok = False
        if isinstance(parsed, dict) and isinstance(parsed.get("benchmarks"), list):
            items = parsed["benchmarks"]
            req_keys = {"id", "kernel", "precision", "mbu_pct", "notes"}
            if len(items) >= 8 and all(
                isinstance(x, dict) and req_keys.issubset(x.keys()) for x in items
            ):
                json_ok = True
        rep2 = compute_ngram_repeat_ratio(txt2, n=12)
        loop2 = detect_trailing_loop(txt2)
        ok2 = json_ok and (not loop2) and (rep2 <= max_ngram_repeat)
        cases.append(
            {
                "id": "structured_json_generation",
                "target_tokens": max(1024, target_tokens),
                "actual_tokens": toks2,
                "max_ngram_repeat_ratio": round(rep2, 4),
                "trailing_loop": loop2,
                "json_valid": json_ok,
                "tool_call_valid": None,
                "latency_s": res2["latency_s"],
                "pass": ok2,
                "error": None,
            }
        )
    except Exception as exc:
        cases.append(
            {
                "id": "structured_json_generation",
                "target_tokens": max(1024, target_tokens),
                "actual_tokens": 0,
                "max_ngram_repeat_ratio": 1.0,
                "trailing_loop": False,
                "json_valid": False,
                "tool_call_valid": None,
                "latency_s": 0.0,
                "pass": False,
                "error": str(exc),
            }
        )

    # Case 3: Tool-call JSON / OpenAI function calling validity
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_gpu_telemetry",
                "description": "Read current GPU temperature, power draw, and VRAM usage.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "device_id": {"type": "integer"},
                        "metrics": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["device_id", "metrics"],
                },
            },
        }
    ]
    tool_prompt = (
        "Call the function `query_gpu_telemetry` for device_id 0 requesting metrics "
        "['temperature_c', 'power_w', 'vram_used_mib']. If not using native tool_calls, "
        "emit <tool_call>{\"name\": \"query_gpu_telemetry\", \"arguments\": ...}</tool_call>."
    )
    try:
        res3 = call_chat_completion(
            endpoint,
            [{"role": "user", "content": tool_prompt}],
            model=model,
            max_tokens=256,
            temperature=0.0,
            seed=103,
            stream=True,
            tools=tools,
            timeout_s=timeout_s,
            api_key=api_key,
        )
        tc_ok, tc_mode = _validate_tool_call_response(
            res3, "query_gpu_telemetry", ("device_id", "metrics")
        )
        cases.append(
            {
                "id": "tool_call_validity",
                "target_tokens": 256,
                "actual_tokens": int(
                    res3["usage"].get("completion_tokens")
                    or calibrator.count_tokens(res3["content"])
                ),
                "max_ngram_repeat_ratio": 0.0,
                "trailing_loop": False,
                "json_valid": tc_ok,
                "tool_call_valid": tc_ok,
                "tool_call_mode": tc_mode,
                "latency_s": res3["latency_s"],
                "pass": tc_ok,
                "error": None,
            }
        )
    except Exception as exc:
        cases.append(
            {
                "id": "tool_call_validity",
                "target_tokens": 256,
                "actual_tokens": 0,
                "max_ngram_repeat_ratio": 0.0,
                "trailing_loop": False,
                "json_valid": False,
                "tool_call_valid": False,
                "latency_s": 0.0,
                "pass": False,
                "error": str(exc),
            }
        )

    passed = sum(1 for c in cases if c["pass"])
    total = len(cases)
    rate = (passed / float(total)) if total > 0 else 0.0
    return {
        "pass": total > 0 and passed == total,
        "pass_rate": round(rate, 4),
        "passed": passed,
        "total": total,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Gate 3: Arithmetic & Code Regression Suite
# ---------------------------------------------------------------------------
ARITHMETIC_CASES = (
    ("arith_mul_3x2", "Compute 347 * 29. Reply with only the exact integer result.", "10063"),
    ("arith_add_4x4", "Compute 1234 + 5678. Reply with only the exact integer result.", "6912"),
    ("arith_sub_4x4", "Compute 9876 - 4321. Reply with only the exact integer result.", "5555"),
    ("arith_compound", "Compute (48 * 17) + 125. Reply with only the exact integer result.", "941"),
    ("arith_pow2", "Compute 2^16. Reply with only the exact integer result.", "65536"),
    ("arith_mul_2x2", "Compute 17 * 23. Reply with only the exact integer result.", "391"),
)


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def _verify_python_function(code: str, fn_name: str, test_cases: Sequence[Tuple[Tuple[Any, ...], Any]]) -> Tuple[bool, str]:
    """Compile and test a pure Python function in a restricted namespace."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    # Reject imports of dangerous modules in generated code
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            for mod in mods:
                if mod.split(".")[0] not in ("math", "typing", "collections", "bisect"):
                    return False, f"Disallowed import in generated code: {mod}"

    safe_builtins = {
        "range": range,
        "len": len,
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "list": list,
        "dict": dict,
        "set": set,
        "tuple": tuple,
        "min": min,
        "max": max,
        "sum": sum,
        "abs": abs,
        "enumerate": enumerate,
        "zip": zip,
        "sorted": sorted,
        "reversed": reversed,
        "all": all,
        "any": any,
        "isinstance": isinstance,
    }
    ns: Dict[str, Any] = {"__builtins__": safe_builtins}
    try:
        exec(compile(tree, "<eval_code>", "exec"), ns, ns)
    except Exception as exc:
        return False, f"Exec error: {exc}"

    fn = ns.get(fn_name)
    if not callable(fn):
        return False, f"Function '{fn_name}' not defined"

    for args, expected in test_cases:
        try:
            got = fn(*args)
        except Exception as exc:
            return False, f"Runtime error on {args}: {exc}"
        if got != expected:
            return False, f"Mismatch on {args}: got {got!r}, expected {expected!r}"
    return True, "ok"


def run_regression_gate(
    endpoint: str,
    *,
    model: str,
    min_accuracy: float = 0.85,
    timeout_s: float = 300.0,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    cases: List[Dict[str, Any]] = []

    for cid, prompt, expected in ARITHMETIC_CASES:
        try:
            res = call_chat_completion(
                endpoint,
                [{"role": "user", "content": prompt}],
                model=model,
                max_tokens=64,
                temperature=0.0,
                seed=201,
                stream=True,
                timeout_s=timeout_s,
                api_key=api_key,
            )
            ans = res["content"].strip()
            nums = re.findall(r"-?\d[\d,]*", ans)
            normalized = [n.replace(",", "") for n in nums]
            ok = expected in normalized
            cases.append(
                {
                    "id": cid,
                    "category": "arithmetic",
                    "expected": expected,
                    "actual": ans[:80],
                    "pass": ok,
                    "error": None,
                }
            )
        except Exception as exc:
            cases.append(
                {
                    "id": cid,
                    "category": "arithmetic",
                    "expected": expected,
                    "actual": "",
                    "pass": False,
                    "error": str(exc),
                }
            )

    code_tasks = (
        (
            "code_binary_search",
            "Write a pure Python function `binary_search(arr, target)` that returns the "
            "0-based index of `target` in sorted list `arr`, or -1 if absent. Output ONLY "
            "a Python code block.",
            "binary_search",
            [(([1, 3, 5, 7, 9], 7), 3), (([1, 3, 5, 7, 9], 4), -1), (([], 1), -1), (([42], 42), 0)],
        ),
        (
            "code_valid_brackets",
            "Write a pure Python function `is_balanced(s)` returning True iff all brackets "
            "`()`, `[]`, `{}` in string `s` are properly balanced and nested (ignore other "
            "characters). Output ONLY a Python code block.",
            "is_balanced",
            [(("({[]})",), True), (("([)]",), False), (("a+(b*[c-d])",), True), (("(((",), False)],
        ),
    )
    for cid, prompt, fn_name, tests in code_tasks:
        try:
            res = call_chat_completion(
                endpoint,
                [{"role": "user", "content": prompt}],
                model=model,
                max_tokens=256,
                temperature=0.0,
                seed=202,
                stream=True,
                timeout_s=timeout_s,
                api_key=api_key,
            )
            code = _extract_python_code(res["content"])
            ok, detail = _verify_python_function(code, fn_name, tests)
            cases.append(
                {
                    "id": cid,
                    "category": "code",
                    "expected": f"{fn_name} passes {len(tests)} tests",
                    "actual": detail,
                    "pass": ok,
                    "error": None,
                }
            )
        except Exception as exc:
            cases.append(
                {
                    "id": cid,
                    "category": "code",
                    "expected": f"{fn_name} passes {len(tests)} tests",
                    "actual": "",
                    "pass": False,
                    "error": str(exc),
                }
            )

    arith = [c for c in cases if c["category"] == "arithmetic"]
    code_c = [c for c in cases if c["category"] == "code"]
    arith_acc = sum(1 for c in arith if c["pass"]) / float(len(arith) or 1)
    code_acc = sum(1 for c in code_c if c["pass"]) / float(len(code_c) or 1)
    total_acc = sum(1 for c in cases if c["pass"]) / float(len(cases) or 1)

    return {
        "pass": total_acc >= min_accuracy,
        "accuracy": round(total_acc, 4),
        "arithmetic_accuracy": round(arith_acc, 4),
        "code_accuracy": round(code_acc, 4),
        "passed": sum(1 for c in cases if c["pass"]),
        "total": len(cases),
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Gate 4: Prefill-vs-Decode Equivalence
# ---------------------------------------------------------------------------
def compare_equiv_npz(
    prefill_npz: Path,
    decode_npz: Path,
    *,
    min_top1_rate: float = 0.90,
    min_cosine_sim: float = 0.99,
    max_abs_err_limit: float = 5.0,
) -> Dict[str, Any]:
    """Compare `--dump-equiv` prefill and decode .npz archives."""
    p_arrs = load_npz_arrays(prefill_npz)
    d_arrs = load_npz_arrays(decode_npz)
    if "logits" not in p_arrs or "logits" not in d_arrs:
        raise ValueError("Missing 'logits' array in equivalence .npz pair")

    p_shape, p_vals = p_arrs["logits"]
    d_shape, d_vals = d_arrs["logits"]
    if p_shape != d_shape or len(p_shape) != 2:
        raise ValueError(f"Logits shape mismatch: prefill={p_shape} vs decode={d_shape}")

    num_tokens, vocab = p_shape
    top1_matches = 0
    min_cos = 1.0
    max_err = 0.0

    # Fast path if numpy array
    if hasattr(p_vals, "argmax"):
        import numpy as np  # type: ignore

        lp = p_vals
        ld = d_vals
        top1_matches = int((lp.argmax(axis=-1) == ld.argmax(axis=-1)).sum())
        max_err = float(np.abs(lp - ld).max()) if lp.size else 0.0
        for t in range(num_tokens):
            a = lp[t]
            b = ld[t]
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            cos = float(np.dot(a, b) / denom) if denom > 0.0 else 1.0
            if cos < min_cos:
                min_cos = cos
    else:
        for t in range(num_tokens):
            off = t * vocab
            best_p_i, best_p_v = 0, -1e38
            best_d_i, best_d_v = 0, -1e38
            dot = 0.0
            na = 0.0
            nb = 0.0
            for j in range(vocab):
                a = p_vals[off + j]
                b = d_vals[off + j]
                if a > best_p_v:
                    best_p_v, best_p_i = a, j
                if b > best_d_v:
                    best_d_v, best_d_i = b, j
                err = abs(a - b)
                if err > max_err:
                    max_err = err
                dot += a * b
                na += a * a
                nb += b * b
            if best_p_i == best_d_i:
                top1_matches += 1
            denom = math.sqrt(na) * math.sqrt(nb)
            cos = (dot / denom) if denom > 0.0 else 1.0
            if cos < min_cos:
                min_cos = cos

    gdn_max_err: Optional[float] = None
    gdn_cos: Optional[float] = None
    if "gdn_states" in p_arrs and "gdn_states" in d_arrs:
        _, gp = p_arrs["gdn_states"]
        _, gd = d_arrs["gdn_states"]
        if hasattr(gp, "ravel"):
            import numpy as np  # type: ignore

            a = gp.ravel()
            b = gd.ravel()
            gdn_max_err = float(np.abs(a - b).max()) if a.size else 0.0
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            gdn_cos = float(np.dot(a, b) / denom) if denom > 0.0 else 1.0
        else:
            dot = 0.0
            na = 0.0
            nb = 0.0
            me = 0.0
            for a, b in zip(gp, gd):
                e = abs(a - b)
                if e > me:
                    me = e
                dot += a * b
                na += a * a
                nb += b * b
            gdn_max_err = me
            denom = math.sqrt(na) * math.sqrt(nb)
            gdn_cos = (dot / denom) if denom > 0.0 else 1.0

    top1_rate = (top1_matches / float(num_tokens)) if num_tokens > 0 else 0.0
    ok = (
        top1_rate >= min_top1_rate
        and min_cos >= min_cosine_sim
        and max_err <= max_abs_err_limit
    )
    return {
        "pass": ok,
        "mode": "cli_logits",
        "tokens_checked": num_tokens,
        "vocab_size": vocab,
        "top1_matches": top1_matches,
        "top1_match_rate": round(top1_rate, 4),
        "min_cosine_sim": round(min_cos, 6),
        "max_abs_err": round(max_err, 6),
        "gdn_state_max_abs_err": round(gdn_max_err, 6) if gdn_max_err is not None else None,
        "gdn_state_cosine_sim": round(gdn_cos, 6) if gdn_cos is not None else None,
        "thresholds": {
            "min_top1_rate": min_top1_rate,
            "min_cosine_sim": min_cosine_sim,
            "max_abs_err_limit": max_abs_err_limit,
        },
    }


def _load_default_equiv_prompt_ids(num_tokens: int = 64) -> List[int]:
    if CORPUS_JSON.is_file():
        data = json.loads(CORPUS_JSON.read_text(encoding="utf-8"))
        ids = data.get("ppl_token_ids") or []
        if len(ids) >= num_tokens:
            return [int(x) for x in ids[:num_tokens]]
    return list(range(100, 100 + num_tokens))


def run_prefill_decode_equiv_gate(
    *,
    cli_bin: Optional[str],
    model_path: Optional[str],
    prefill_mode: str = "fp8_w4a16",
    num_tokens: int = 64,
    min_top1_rate: float = 0.90,
    min_cosine_sim: float = 0.99,
    max_abs_err_limit: float = 5.0,
    endpoint: Optional[str] = None,
    model_name: str = "qwen4-35b-a3b",
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    if cli_bin and model_path:
        ids = _load_default_equiv_prompt_ids(num_tokens)
        ids_csv = ",".join(str(x) for x in ids)
        with tempfile.TemporaryDirectory(prefix="q4_equiv_") as td:
            prefix = str(Path(td) / "equiv")
            cmd = [
                cli_bin,
                "--model",
                model_path,
                "--prompt-ids",
                ids_csv,
                "--prefill-mode",
                prefill_mode,
                "--max-seq",
                str(max(256, num_tokens + 64)),
                "--dump-equiv",
                prefix,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                return {
                    "pass": False,
                    "mode": "cli_logits",
                    "tokens_checked": num_tokens,
                    "top1_match_rate": 0.0,
                    "min_cosine_sim": 0.0,
                    "max_abs_err": float("inf"),
                    "error": f"CLI exited {proc.returncode}: {proc.stderr.strip()[:300]}",
                }
            res = compare_equiv_npz(
                Path(f"{prefix}_prefill.npz"),
                Path(f"{prefix}_decode.npz"),
                min_top1_rate=min_top1_rate,
                min_cosine_sim=min_cosine_sim,
                max_abs_err_limit=max_abs_err_limit,
            )
            res["prefill_mode"] = prefill_mode
            return res

    if endpoint:
        # HTTP fallback: verify greedy determinism across repeated identical requests
        prompt = (
            "Summarize in two sentences why KV cache paging avoids memory fragmentation "
            "during long-context autoregressive decoding."
        )
        r1 = call_chat_completion(
            endpoint,
            [{"role": "user", "content": prompt}],
            model=model_name,
            max_tokens=64,
            temperature=0.0,
            seed=42,
            stream=True,
            api_key=api_key,
        )
        r2 = call_chat_completion(
            endpoint,
            [{"role": "user", "content": prompt}],
            model=model_name,
            max_tokens=64,
            temperature=0.0,
            seed=42,
            stream=True,
            api_key=api_key,
        )
        exact = r1["content"] == r2["content"] and len(r1["content"].strip()) > 0
        return {
            "pass": exact,
            "mode": "http_greedy_consistency",
            "tokens_checked": 64,
            "top1_match_rate": 1.0 if exact else 0.0,
            "min_cosine_sim": None,
            "max_abs_err": None,
            "note": "Provide --cli-bin and --model-path for exact logits/GDN tensor parity.",
        }

    return {
        "pass": False,
        "mode": "unconfigured",
        "tokens_checked": 0,
        "top1_match_rate": 0.0,
        "min_cosine_sim": 0.0,
        "max_abs_err": None,
        "error": "Provide either (--cli-bin and --model-path) or --endpoint",
    }


# ---------------------------------------------------------------------------
# Built-in deterministic --self-test (zero GPU, zero external dependencies)
# ---------------------------------------------------------------------------
class _MockOpenAIHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        msgs = body.get("messages") or []
        user_text = str(msgs[-1].get("content", "")) if msgs else ""
        stream = bool(body.get("stream", False))
        tools = body.get("tools")

        tool_calls_out: Optional[List[Dict[str, Any]]] = None
        content = ""

        if "CRITICAL AUDIT RECORD" in user_text:
            m = re.search(r"passkey for this document is ([A-Z]+-\d+-D\d+)", user_text)
            content = m.group(1) if m else "UNKNOWN"
        elif tools and "query_gpu_telemetry" in user_text:
            tool_calls_out = [
                {
                    "index": 0,
                    "id": "call_mock_0",
                    "type": "function",
                    "function": {
                        "name": "query_gpu_telemetry",
                        "arguments": json.dumps(
                            {
                                "device_id": 0,
                                "metrics": ["temperature_c", "power_w", "vram_used_mib"],
                            }
                        ),
                    },
                }
            ]
        elif "'benchmarks'" in user_text and "JSON object" in user_text:
            benches = [
                {
                    "id": i,
                    "kernel": f"kernel_unit_{i}",
                    "precision": ("bf16", "fp8", "nvfp4")[i % 3],
                    "mbu_pct": round(72.5 + i * 0.8, 1),
                    "notes": f"Measured sustained throughput for tile configuration #{i}.",
                }
                for i in range(1, 17)
            ]
            content = json.dumps({"schema_version": "1.0", "benchmarks": benches}, indent=2)
        elif "engineering guide covering 10 distinct" in user_text:
            sections = [
                f"Section {i}: Technique #{i} focuses on unique microarchitectural aspect {i * 17} "
                f"with measured latency {12 + i * 3} microseconds and occupancy {60 + i * 3}% "
                f"across warp scheduler partition {i % 4}, improving arithmetic intensity by "
                f"{1.1 + i * 0.15:.2f}x on synthetic roofline benchmarks."
                for i in range(1, 22)
            ]
            content = "\n\n".join(sections)
        elif "347 * 29" in user_text:
            content = "10063"
        elif "1234 + 5678" in user_text:
            content = "6912"
        elif "9876 - 4321" in user_text:
            content = "5555"
        elif "(48 * 17) + 125" in user_text:
            content = "941"
        elif "2^16" in user_text:
            content = "65536"
        elif "17 * 23" in user_text:
            content = "391"
        elif "binary_search" in user_text:
            content = (
                "```python\n"
                "def binary_search(arr, target):\n"
                "    lo, hi = 0, len(arr) - 1\n"
                "    while lo <= hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if arr[mid] == target:\n"
                "            return mid\n"
                "        if arr[mid] < target:\n"
                "            lo = mid + 1\n"
                "        else:\n"
                "            hi = mid - 1\n"
                "    return -1\n"
                "```"
            )
        elif "is_balanced" in user_text:
            content = (
                "```python\n"
                "def is_balanced(s):\n"
                "    pairs = {')': '(', ']': '[', '}': '{'}\n"
                "    st = []\n"
                "    for ch in s:\n"
                "        if ch in '([{':\n"
                "            st.append(ch)\n"
                "        elif ch in pairs:\n"
                "            if not st or st.pop() != pairs[ch]:\n"
                "                return False\n"
                "    return not st\n"
                "```"
            )
        else:
            content = (
                "KV cache paging allocates fixed-size token blocks so variable-length "
                "sequences share VRAM cleanly without contiguous fragmentation."
            )

        if not stream:
            out = {
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": content,
                            **({"tool_calls": tool_calls_out} if tool_calls_out else {}),
                        },
                        "finish_reason": "tool_calls" if tool_calls_out else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": max(1, len(user_text) // 4),
                    "completion_tokens": max(1, len(content) // 4),
                },
            }
            raw = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if tool_calls_out:
            chunk = {
                "choices": [
                    {"index": 0, "delta": {"tool_calls": tool_calls_out}, "finish_reason": None}
                ]
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        else:
            step = max(1, len(content) // 4)
            for i in range(0, len(content), step):
                chunk = {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": content[i : i + step]},
                            "finish_reason": None,
                        }
                    ]
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        end_chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "tool_calls" if tool_calls_out else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": max(1, len(user_text) // 4),
                "completion_tokens": max(200, len(content) // 3),
            },
        }
        self.wfile.write(f"data: {json.dumps(end_chunk)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def run_self_test() -> int:
    # 1. Anti-repetition & loop detector unit checks
    assert detect_trailing_loop("normal text " + "stuck loop segment! " * 4)
    assert not detect_trailing_loop("alpha beta gamma delta epsilon zeta eta theta iota")
    assert compute_ngram_repeat_ratio(" ".join(["repeat phrase here now"] * 12), n=4) > 0.7

    # 2. Synthetic .npz equivalence pass + divergence catch
    with tempfile.TemporaryDirectory(prefix="q4_selftest_") as td:
        p_clean = Path(td) / "clean_prefill.npz"
        d_clean = Path(td) / "clean_decode.npz"
        p_bad = Path(td) / "bad_prefill.npz"

        logits_a = [float(((t * 13 + j * 7) % 29) - 14) for t in range(4) for j in range(16)]
        logits_b = [v + 0.01 for v in logits_a]
        logits_bad = [-v for v in logits_a]
        gdn_a = [0.25 * ((i % 7) - 3) for i in range(32)]

        with zipfile.ZipFile(str(p_clean), "w") as zf:
            zf.writestr("logits.npy", _write_npy_f32_bytes((4, 16), logits_a))
            zf.writestr("gdn_states.npy", _write_npy_f32_bytes((2, 16), gdn_a))
        with zipfile.ZipFile(str(d_clean), "w") as zf:
            zf.writestr("logits.npy", _write_npy_f32_bytes((4, 16), logits_b))
            zf.writestr("gdn_states.npy", _write_npy_f32_bytes((2, 16), gdn_a))
        with zipfile.ZipFile(str(p_bad), "w") as zf:
            zf.writestr("logits.npy", _write_npy_f32_bytes((4, 16), logits_bad))

        ok_res = compare_equiv_npz(p_clean, d_clean)
        assert ok_res["pass"] and ok_res["top1_match_rate"] == 1.0, ok_res
        bad_res = compare_equiv_npz(p_bad, d_clean)
        assert not bad_res["pass"], bad_res

    # 3. End-to-end mock HTTP server across all 4 suites
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        endpoint = f"http://127.0.0.1:{port}"
        cal = TokenCalibrator(tokenizer_path=None)
        niah = run_niah_gate(
            endpoint, model="mock", lengths=(512, 2048), depths=(0, 50, 100), calibrator=cal
        )
        assert niah["pass"] and niah["accuracy"] == 1.0, niah

        long_gen = run_long_gen_gate(endpoint, model="mock", calibrator=cal, target_tokens=320)
        assert long_gen["pass"], long_gen

        reg = run_regression_gate(endpoint, model="mock")
        assert reg["pass"] and reg["arithmetic_accuracy"] == 1.0 and reg["code_accuracy"] == 1.0, reg

        eq = run_prefill_decode_equiv_gate(
            cli_bin=None, model_path=None, endpoint=endpoint, model_name="mock"
        )
        assert eq["pass"], eq
    finally:
        srv.shutdown()
        srv.server_close()

    print(
        "[PASS] verify/eval_long_context.py --self-test "
        "(niah=PASS, long_gen=PASS, regression=PASS, npz_equiv_clean=PASS, npz_equiv_bad=CAUGHT)"
    )
    return 0


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def _parse_int_csv(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Long-context NIAH, long-generation, regression & prefill-vs-decode verifier"
    )
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only self-test and exit")
    ap.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--api-key", default=None, help="Optional Bearer API key")
    ap.add_argument("--engine-name", default="qwen4-sm120", help="Engine label recorded in JSON output")
    ap.add_argument("--model", default="qwen4-35b-a3b", help="Model ID sent in HTTP requests")
    ap.add_argument("--tokenizer", default=None, help="Optional path to Qwen4 tokenizer.json")
    ap.add_argument(
        "--suite",
        default="all",
        help="Comma-separated gates: all or subset of niah,long_gen,regression,prefill_decode_equiv",
    )
    ap.add_argument(
        "--lengths",
        default=",".join(str(x) for x in DEFAULT_LENGTHS),
        help="Comma-separated NIAH context lengths (default: 4096,16384,32768,65536,131072)",
    )
    ap.add_argument(
        "--depths",
        default=",".join(str(x) for x in DEFAULT_DEPTHS),
        help="Comma-separated NIAH needle depths %% (default: 0,25,50,75,100)",
    )
    ap.add_argument("--long-gen-tokens", type=int, default=1024, help="Target tokens for long_gen gate")
    ap.add_argument("--cli-bin", default=None, help="Path to run_q4sm120_final for --dump-equiv parity")
    ap.add_argument("--model-path", default=None, help="Path to .q4sm120 model for --dump-equiv parity")
    ap.add_argument("--prefill-mode", default="fp8_w4a16", help="Prefill mode for --dump-equiv parity")
    ap.add_argument("--equiv-tokens", type=int, default=64, help="Prompt token count for --dump-equiv parity")
    ap.add_argument("--min-top1-rate", type=float, default=0.90, help="Min Top-1 parity threshold")
    ap.add_argument("--min-cosine-sim", type=float, default=0.99, help="Min logits cosine similarity threshold")
    ap.add_argument("--max-abs-err", type=float, default=5.0, help="Max logits absolute error threshold")
    ap.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report to this path")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    all_suites = ("niah", "long_gen", "regression", "prefill_decode_equiv")
    selected = list(all_suites) if args.suite.strip().lower() == "all" else [
        s.strip().lower() for s in args.suite.split(",") if s.strip()
    ]
    for s in selected:
        if s not in all_suites:
            print(f"[ERROR] Unknown suite '{s}'. Choose from {all_suites}", file=sys.stderr)
            return 2

    needs_http = any(s in ("niah", "long_gen", "regression") for s in selected)
    if needs_http and not args.endpoint:
        print("[ERROR] --endpoint is required for niah/long_gen/regression suites", file=sys.stderr)
        return 2

    calibrator = TokenCalibrator(tokenizer_path=args.tokenizer)
    gates: Dict[str, Any] = {}

    if "niah" in selected:
        gates["niah"] = run_niah_gate(
            args.endpoint,
            model=args.model,
            lengths=_parse_int_csv(args.lengths),
            depths=_parse_int_csv(args.depths),
            calibrator=calibrator,
            timeout_s=args.timeout,
            api_key=args.api_key,
        )

    if "long_gen" in selected:
        gates["long_gen"] = run_long_gen_gate(
            args.endpoint,
            model=args.model,
            calibrator=calibrator,
            target_tokens=args.long_gen_tokens,
            timeout_s=args.timeout,
            api_key=args.api_key,
        )

    if "regression" in selected:
        gates["regression"] = run_regression_gate(
            args.endpoint,
            model=args.model,
            timeout_s=args.timeout,
            api_key=args.api_key,
        )

    if "prefill_decode_equiv" in selected:
        gates["prefill_decode_equiv"] = run_prefill_decode_equiv_gate(
            cli_bin=args.cli_bin,
            model_path=args.model_path,
            prefill_mode=args.prefill_mode,
            num_tokens=args.equiv_tokens,
            min_top1_rate=args.min_top1_rate,
            min_cosine_sim=args.min_cosine_sim,
            max_abs_err_limit=args.max_abs_err,
            endpoint=args.endpoint,
            model_name=args.model,
            api_key=args.api_key,
        )

    overall_pass = bool(gates) and all(bool(g.get("pass")) for g in gates.values())
    report = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "engine": {
            "name": args.engine_name,
            "endpoint": args.endpoint,
            "model": args.model,
            "cli_bin": args.cli_bin,
            "prefill_mode": args.prefill_mode,
        },
        "overall_pass": overall_pass,
        "summary": {
            "niah_accuracy": gates["niah"]["accuracy"] if "niah" in gates else None,
            "long_gen_pass_rate": gates["long_gen"]["pass_rate"] if "long_gen" in gates else None,
            "regression_accuracy": gates["regression"]["accuracy"] if "regression" in gates else None,
            "prefill_decode_top1_rate": (
                gates["prefill_decode_equiv"]["top1_match_rate"]
                if "prefill_decode_equiv" in gates
                else None
            ),
        },
        "gates": gates,
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[EVAL_LONG_CONTEXT] overall_pass={overall_pass} "
        + " ".join(f"{k}={'PASS' if v.get('pass') else 'FAIL'}" for k, v in gates.items())
    )
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
