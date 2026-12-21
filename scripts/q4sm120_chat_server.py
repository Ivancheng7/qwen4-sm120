#!/usr/bin/env python3
"""
q4sm120_chat_server.py — Zero-External-Dependency Persistent OpenAI HTTP/SSE Server & Terminal Chat

Pure Python 3.10+ stdlib OpenAI-compatible HTTP/SSE server + interactive `--cli` chat wrapper
around our zero-cuBLAS Qwen4-35B-A3B engines:
  - `--backend final` (DEFAULT, persistent `--daemon` mode): loads 40L `.q4sm120` + CUDA Graphs
    ONCE at startup with zero model reload between requests.
  - Supports daemon protocol v2 (`READY proto=2 ...`, `REQV2 <json> -- <ids>`, `CANCEL`) with
    seamless backward compatibility for legacy `READY` / `REQ` daemons.
  - `--backend q4sm120` / `real_opt` / `mock` preserved.

Endpoints:
  GET  /health               Liveness & backend telemetry
  GET  /ready                Readiness probe (503 while starting, dead daemon, or draining)
  GET  /v1/models            OpenAI-compatible model catalog
  POST /v1/chat/completions  OpenAI-compatible chat completions (stream=false and stream=true SSE)
"""

from __future__ import annotations

import argparse
import atexit
import collections
import ctypes
import dataclasses
import http.client
import json
import math
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", str(REPO_ROOT / "models")))
BENCH_DIR = Path(os.environ.get("QWEN4_BENCH_DIR", str(REPO_ROOT.parent / "qwen4-sm120-bench")))


def _default_tokenizer_py() -> str:
    env_val = os.environ.get("QWEN4_OPS_PYTHON")
    if env_val:
        return env_val
    ops_py = BENCH_DIR / "venvs" / "ops" / "bin" / "python3.12"
    if ops_py.is_file():
        return str(ops_py)
    return sys.executable


def _default_tokenizer_json() -> str:
    env_val = os.environ.get("QWEN4_TOKENIZER_JSON")
    if env_val:
        return env_val
    for cand in (
        MODEL_DIR / "tokenizer.json",
        BENCH_DIR / "models" / "Qwen4-35B-A3B-EXL3-v2-16GB" / "tokenizer.json",
    ):
        if cand.is_file():
            return str(cand)
    return str(MODEL_DIR / "tokenizer.json")


DEFAULT_TOKENIZER_PY = _default_tokenizer_py()
DEFAULT_TOKENIZER_SCRIPT = str(REPO_ROOT / "scripts" / "qwen4_tokenize.py")
DEFAULT_TOKENIZER_JSON = _default_tokenizer_json()
DEFAULT_LOCK_FILE = "/tmp/gpu_5060ti.lock"

MAX_REQUEST_BODY_BYTES = 8 * 1024 * 1024  # 8 MiB cap (supports 128K-token prompts)
MAX_TOKENS_CAP = 16384                    # Hard upper bound on completion tokens
MAX_STOP_SEQUENCES = 16

QWEN4_DEFAULT_EOS_ID = 248046
QWEN4_EOS_IDS = frozenset({248046, 248044, 151645, 151643})  # <|im_end|> / <|endoftext|>

VALID_SPEC_MODES = frozenset({"off", "sam", "mtp", "hybrid", "hybrid-adaptive"})
VALID_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})

_RE_TOKEN_LINE = re.compile(r"^(?:TOKEN|TOK|tok)\s*[=:]?\s*(\d+)\s*$")
_RE_BARE_INT = re.compile(r"^(\d+)$")
_RE_OUT_IDS = re.compile(r"(?:OUT_IDS|Generated token IDs|GEN_IDS)\s*[:=]\s*([0-9,\s]+)")
_RE_TTFT_LINE = re.compile(r"^TTFT\s+([0-9]+(?:\.[0-9]+)?)\s*$")
_RE_KV = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")
_RE_SESSION_ID = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_RE_XML_FUNC = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.DOTALL)
_RE_XML_PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)

_CLIENT_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


class RequestValidationError(Exception):
    """Structured HTTP 400 / 413 / 422 error for invalid OpenAI requests."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        param: Optional[str] = None,
        code: str = "invalid_request",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.param = param
        self.code = code

    def to_payload(self) -> Dict[str, Any]:
        err: Dict[str, Any] = {
            "message": self.message,
            "type": "invalid_request_error",
            "code": self.code,
        }
        if self.param is not None:
            err["param"] = self.param
        return {"error": err}


class DaemonProtocolError(Exception):
    """Structured error raised when the inference daemon returns ERROR, dies, or times out."""

    def __init__(
        self,
        code: str,
        message: str,
        http_status: int = 500,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.details = details or {}

    def to_payload(self) -> Dict[str, Any]:
        err_type = "invalid_request_error" if 400 <= self.http_status < 500 else "server_error"
        return {
            "error": {
                "message": self.message,
                "type": err_type,
                "code": self.code,
            }
        }


@dataclasses.dataclass
class StreamMeta:
    """Thread-local per-request completion metadata populated while holding EngineBackend._busy_lock."""

    stats: Dict[str, Any] = dataclasses.field(default_factory=dict)
    stopped_by_eos: bool = False
    finish_reason: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    seed: Optional[int] = None
    stop: Tuple[str, ...] = ()
    session_id: Optional[str] = None
    spec_override: Optional[str] = None

    def non_greedy_fields(self) -> List[str]:
        fields: List[str] = []
        if self.temperature > 0.0:
            fields.append(f"temperature={self.temperature}")
        if self.top_p < 1.0:
            fields.append(f"top_p={self.top_p}")
        if self.top_k > 0:
            fields.append(f"top_k={self.top_k}")
        if self.min_p > 0.0:
            fields.append(f"min_p={self.min_p}")
        if self.repetition_penalty != 1.0:
            fields.append(f"repetition_penalty={self.repetition_penalty}")
        if self.seed is not None:
            fields.append(f"seed={self.seed}")
        return fields

    def to_wire_meta(
        self,
        max_tokens: int,
        eos_id: int,
        eos_ids: Sequence[int],
        spec_mode: str,
    ) -> Dict[str, Any]:
        meta: Dict[str, Any] = {
            "max_tokens": int(max_tokens),
            "eos_id": int(eos_id),
            "eos_ids": [int(x) for x in eos_ids],
            "spec": str(spec_mode),
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "top_k": int(self.top_k),
            "min_p": float(self.min_p),
            "repetition_penalty": float(self.repetition_penalty),
        }
        if self.seed is not None:
            meta["seed"] = int(self.seed)
        if self.session_id:
            meta["session_id"] = self.session_id
        return meta


def _parse_finite_float(val: Any, name: str, lo: float, hi: float, exclusive_lo: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise RequestValidationError(f"'{name}' must be a number", status_code=422, param=name, code="invalid_type")
    f = float(val)
    if not math.isfinite(f):
        raise RequestValidationError(f"'{name}' must be finite", status_code=422, param=name, code="invalid_value")
    if (exclusive_lo and f <= lo) or (not exclusive_lo and f < lo) or f > hi:
        op = ">" if exclusive_lo else ">="
        raise RequestValidationError(
            f"'{name}' must satisfy {op} {lo} and <= {hi} (got {f})",
            status_code=422,
            param=name,
            code="invalid_value",
        )
    return f


def _parse_int(val: Any, name: str, lo: int, hi: int, status_code: int = 422) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise RequestValidationError(f"'{name}' must be an integer", status_code=status_code, param=name, code="invalid_type")
    if val < lo or val > hi:
        raise RequestValidationError(
            f"'{name}' must be between {lo} and {hi} (got {val})",
            status_code=status_code,
            param=name,
            code="invalid_value",
        )
    return val


def validate_chat_request(
    req: Dict[str, Any],
    max_tokens_cap: int = MAX_TOKENS_CAP,
    header_session_id: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int, bool, bool, bool, Optional[List[Dict[str, Any]]], SamplingParams]:
    """Validate an OpenAI `/v1/chat/completions` payload with strict 400/422 semantics."""
    messages = req.get("messages")
    if not isinstance(messages, list) or len(messages) == 0:
        raise RequestValidationError(
            "'messages' must be a non-empty list",
            status_code=400,
            param="messages",
            code="invalid_messages",
        )
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise RequestValidationError(
                f"messages[{idx}] must be an object",
                status_code=400,
                param="messages",
                code="invalid_messages",
            )
        role = msg.get("role")
        if not isinstance(role, str) or role.strip() not in VALID_ROLES:
            raise RequestValidationError(
                f"messages[{idx}].role must be one of {sorted(VALID_ROLES)}",
                status_code=422,
                param="messages",
                code="invalid_role",
            )
        content = msg.get("content", "")
        if content is not None and not isinstance(content, (str, list)):
            raise RequestValidationError(
                f"messages[{idx}].content must be a string, list, or null",
                status_code=400,
                param="messages",
                code="invalid_content",
            )

    default_max_tokens = min(256, max_tokens_cap)
    raw_max_tokens = req.get("max_completion_tokens", req.get("max_tokens", default_max_tokens))
    if raw_max_tokens is None:
        raw_max_tokens = default_max_tokens
    max_tokens = _parse_int(raw_max_tokens, "max_tokens", 1, max_tokens_cap, status_code=400)

    raw_n = req.get("n", 1)
    if raw_n is not None:
        _parse_int(raw_n, "n", 1, 1, status_code=422)

    raw_stream = req.get("stream", False)
    if not isinstance(raw_stream, bool):
        raise RequestValidationError("'stream' must be a boolean", status_code=400, param="stream", code="invalid_type")
    stream = raw_stream

    include_usage = True
    stream_options = req.get("stream_options")
    if stream_options is not None:
        if not isinstance(stream_options, dict):
            raise RequestValidationError(
                "'stream_options' must be an object",
                status_code=422,
                param="stream_options",
                code="invalid_type",
            )
        if "include_usage" in stream_options:
            if not isinstance(stream_options["include_usage"], bool):
                raise RequestValidationError(
                    "'stream_options.include_usage' must be a boolean",
                    status_code=422,
                    param="stream_options",
                    code="invalid_type",
                )
            include_usage = stream_options["include_usage"]

    raw_thinking = req.get("enable_thinking")
    ct_kwargs = req.get("chat_template_kwargs")
    if ct_kwargs is not None:
        if not isinstance(ct_kwargs, dict):
            raise RequestValidationError(
                "'chat_template_kwargs' must be an object",
                status_code=422,
                param="chat_template_kwargs",
                code="invalid_type",
            )
        if raw_thinking is None and "enable_thinking" in ct_kwargs:
            raw_thinking = ct_kwargs["enable_thinking"]
    if raw_thinking is None:
        enable_thinking = False
    elif isinstance(raw_thinking, bool):
        enable_thinking = raw_thinking
    else:
        raise RequestValidationError(
            "'enable_thinking' must be a boolean",
            status_code=422,
            param="enable_thinking",
            code="invalid_type",
        )

    temperature = 0.0
    if req.get("temperature") is not None:
        temperature = _parse_finite_float(req["temperature"], "temperature", 0.0, 2.0)

    top_p = 1.0
    if req.get("top_p") is not None:
        top_p = _parse_finite_float(req["top_p"], "top_p", 0.0, 1.0, exclusive_lo=True)

    top_k = 0
    if req.get("top_k") is not None:
        top_k = _parse_int(req["top_k"], "top_k", 0, 250000, status_code=422)

    min_p = 0.0
    if req.get("min_p") is not None:
        min_p = _parse_finite_float(req["min_p"], "min_p", 0.0, 1.0)

    repetition_penalty = 1.0
    if req.get("repetition_penalty") is not None:
        repetition_penalty = _parse_finite_float(
            req["repetition_penalty"], "repetition_penalty", 0.0, 10.0, exclusive_lo=True
        )

    seed: Optional[int] = None
    if req.get("seed") is not None:
        seed = _parse_int(req["seed"], "seed", -(1 << 63), (1 << 63) - 1, status_code=422)

    raw_stop = req.get("stop")
    stop_list: List[str] = []
    if raw_stop is not None:
        if isinstance(raw_stop, str):
            raw_stops: List[Any] = [raw_stop]
        elif isinstance(raw_stop, list):
            raw_stops = raw_stop
        else:
            raise RequestValidationError(
                "'stop' must be a string or list of strings",
                status_code=422,
                param="stop",
                code="invalid_type",
            )
        if len(raw_stops) > MAX_STOP_SEQUENCES:
            raise RequestValidationError(
                f"'stop' accepts at most {MAX_STOP_SEQUENCES} sequences",
                status_code=422,
                param="stop",
                code="invalid_value",
            )
        seen_stop: Set[str] = set()
        for item in raw_stops:
            if not isinstance(item, str) or len(item) == 0:
                raise RequestValidationError(
                    "Each entry in 'stop' must be a non-empty string",
                    status_code=422,
                    param="stop",
                    code="invalid_value",
                )
            if item not in seen_stop:
                seen_stop.add(item)
                stop_list.append(item)

    spec_override = req.get("spec_mode")
    if spec_override is not None:
        if not isinstance(spec_override, str) or spec_override not in VALID_SPEC_MODES:
            raise RequestValidationError(
                f"'spec_mode' must be one of {sorted(VALID_SPEC_MODES)}",
                status_code=422,
                param="spec_mode",
                code="invalid_value",
            )

    raw_session = req.get("session_id")
    if raw_session is None and header_session_id:
        raw_session = header_session_id
    session_id: Optional[str] = None
    if raw_session is not None:
        if not isinstance(raw_session, str) or not _RE_SESSION_ID.match(raw_session):
            raise RequestValidationError(
                "'session_id' must be 1-64 characters matching [A-Za-z0-9._:-]",
                status_code=422,
                param="session_id",
                code="invalid_value",
            )
        session_id = raw_session

    raw_tools = req.get("tools")
    tools: Optional[List[Dict[str, Any]]] = None
    if raw_tools is not None:
        if not isinstance(raw_tools, list):
            raise RequestValidationError("'tools' must be a list", status_code=422, param="tools", code="invalid_type")
        validated_tools: List[Dict[str, Any]] = []
        for idx, t in enumerate(raw_tools):
            if not isinstance(t, dict) or t.get("type") != "function" or not isinstance(t.get("function"), dict):
                raise RequestValidationError(
                    f"tools[{idx}] must be a function tool object",
                    status_code=422,
                    param="tools",
                    code="invalid_value",
                )
            fn = t["function"]
            if not isinstance(fn.get("name"), str) or not fn["name"].strip():
                raise RequestValidationError(
                    f"tools[{idx}].function.name must be a non-empty string",
                    status_code=422,
                    param="tools",
                    code="invalid_value",
                )
            validated_tools.append(t)
        tools = validated_tools if validated_tools else None

    sampling = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        seed=seed,
        stop=tuple(stop_list),
        session_id=session_id,
        spec_override=spec_override,
    )
    return messages, max_tokens, stream, include_usage, enable_thinking, tools, sampling


def _sanitize_chatml(text: str) -> str:
    """Strip ChatML control sentinels from untrusted message text to prevent role injection."""
    return text.replace("<|im_start|>", "").replace("<|im_end|>", "")


def _extract_message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text", "")))
        return "".join(parts)
    return str(content)


def _format_tools_system_block(tools: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "# Tools",
        "",
        "You may call one or more functions to assist with the user query.",
        "",
        "You are provided with function signatures within <tools></tools> XML tags:",
        "<tools>",
    ]
    for tool in tools:
        lines.append(json.dumps(tool, ensure_ascii=False))
    lines.extend([
        "</tools>",
        "",
        "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:",
        "<tool_call>",
        '{"name": <function-name>, "arguments": <args-json-object>}',
        "</tool_call>",
    ])
    return "\n".join(lines)


def format_qwen4_messages(
    messages: Sequence[Dict[str, Any]],
    enable_thinking: bool = False,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    add_generation_prompt: bool = True,
) -> str:
    """Format OpenAI messages into HuggingFace-aligned Qwen4 ChatML with tool and thinking support."""
    parts: List[str] = []
    msg_list = list(messages)
    start_idx = 0

    if tools:
        tools_block = _format_tools_system_block(tools)
        if msg_list and str(msg_list[0].get("role", "")).strip() in ("system", "developer"):
            base_sys = _sanitize_chatml(_extract_message_text(msg_list[0].get("content", "")))
            combined_sys = f"{base_sys}\n\n{tools_block}" if base_sys else tools_block
            parts.append(f"<|im_start|>system\n{combined_sys}<|im_end|>\n")
            start_idx = 1
        else:
            parts.append(f"<|im_start|>system\n{tools_block}<|im_end|>\n")

    # Find last user turn index (Qwen template strips reasoning blocks from earlier assistant turns)
    last_user_idx = -1
    for i, msg in enumerate(msg_list):
        if str(msg.get("role", "")).strip() == "user":
            last_user_idx = i

    i = start_idx
    while i < len(msg_list):
        msg = msg_list[i]
        role = str(msg.get("role", "user")).strip()
        if role == "developer":
            role = "system"
        elif role not in ("system", "user", "assistant", "tool"):
            role = "user"

        if role == "tool":
            # Group consecutive tool responses into a single user turn per HF Qwen template
            tool_blocks: List[str] = []
            while i < len(msg_list) and str(msg_list[i].get("role", "")).strip() == "tool":
                t_text = _sanitize_chatml(_extract_message_text(msg_list[i].get("content", "")))
                tool_blocks.append(f"<tool_response>\n{t_text}\n</tool_response>")
                i += 1
            parts.append("<|im_start|>user\n" + "\n".join(tool_blocks) + "<|im_end|>\n")
            continue

        safe_content = _sanitize_chatml(_extract_message_text(msg.get("content", "")))

        if role == "assistant":
            body_chunks: List[str] = []
            reasoning = msg.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning and i > last_user_idx:
                body_chunks.append(f"<think>\n{_sanitize_chatml(reasoning)}\n</think>\n\n")
            if safe_content:
                body_chunks.append(safe_content)
            tcalls = msg.get("tool_calls")
            if isinstance(tcalls, list):
                for tc in tcalls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    name = str(fn.get("name", ""))
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            parsed_args: Any = json.loads(raw_args)
                        except json.JSONDecodeError:
                            parsed_args = raw_args
                    else:
                        parsed_args = raw_args
                    call_json = json.dumps({"name": name, "arguments": parsed_args}, ensure_ascii=False)
                    prefix_nl = "\n" if body_chunks and not body_chunks[-1].endswith("\n") else ""
                    body_chunks.append(f"{prefix_nl}<tool_call>\n{call_json}\n</tool_call>")
            parts.append(f"<|im_start|>assistant\n{''.join(body_chunks)}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{safe_content}<|im_end|>\n")
        i += 1

    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
        if not enable_thinking:
            parts.append("<think>\n\n</think>\n\n")
    return "".join(parts)


class StopSequenceFilter:
    """Exact cross-token-boundary stop-string filter.

    Guarantees that NO character belonging to a partial prefix of any configured stop sequence
    is ever emitted downstream until confirmed not to complete that stop sequence.
    """

    def __init__(self, stop_sequences: Sequence[str]) -> None:
        self._stops: Tuple[str, ...] = tuple(s for s in stop_sequences if s)
        self._buf: str = ""
        self.matched: Optional[str] = None

    @property
    def active(self) -> bool:
        return bool(self._stops)

    def push(self, piece: str) -> Tuple[str, bool]:
        if not self._stops:
            return piece, False
        if self.matched is not None:
            return "", True
        if not piece:
            return "", False

        self._buf += piece

        # Find earliest stop match (tie-break by longest stop string)
        best_idx: Optional[int] = None
        best_stop: Optional[str] = None
        for s in self._stops:
            idx = self._buf.find(s)
            if idx != -1:
                if best_idx is None or idx < best_idx or (idx == best_idx and len(s) > len(best_stop or "")):
                    best_idx = idx
                    best_stop = s

        if best_idx is not None:
            emit = self._buf[:best_idx]
            self._buf = ""
            self.matched = best_stop
            return emit, True

        # Hold only the longest suffix of self._buf that is a proper prefix of any stop sequence
        hold_len = 0
        buf_len = len(self._buf)
        for s in self._stops:
            max_k = min(buf_len, len(s) - 1)
            for k in range(max_k, hold_len, -1):
                if self._buf.endswith(s[:k]):
                    hold_len = k
                    break

        safe_len = buf_len - hold_len
        if safe_len <= 0:
            return "", False
        emit = self._buf[:safe_len]
        self._buf = self._buf[safe_len:]
        return emit, False

    def flush(self) -> str:
        if not self._buf:
            return ""
        rem = self._buf
        self._buf = ""
        return rem


class ReasoningAndToolStreamParser:
    """Streaming state-machine parser for `<think>...</think>` and `<tool_call>...</tool_call>`.

    Safely buffers split tag boundaries across arbitrary token chunks so partial tags never leak
    into visible `content` deltas.
    """

    _OPEN_THINK = "<think>"
    _CLOSE_THINK = "</think>"
    _OPEN_TOOL = "<tool_call>"
    _CLOSE_TOOL = "</tool_call>"

    def __init__(self, parse_thinking: bool = True, parse_tools: bool = True) -> None:
        self._parse_thinking = parse_thinking
        self._parse_tools = parse_tools
        self._state = "normal"  # "normal" | "think" | "tool_call"
        self._buf = ""
        self._tool_buf = ""
        self._tool_count = 0

    @property
    def tool_call_count(self) -> int:
        return self._tool_count

    @staticmethod
    def _prefix_hold_len(buf: str, tags: Sequence[str]) -> int:
        hold = 0
        blen = len(buf)
        for tag in tags:
            max_k = min(blen, len(tag) - 1)
            for k in range(max_k, hold, -1):
                if buf.endswith(tag[:k]):
                    hold = k
                    break
        return hold

    @staticmethod
    def _parse_xml_tool_call(body: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Parse Qwen3.5/Qwen4 native `<function=name><parameter=k>v</parameter></function>` XML syntax."""
        m_fn = _RE_XML_FUNC.search(body)
        if not m_fn:
            return None
        name = m_fn.group(1).strip()
        if not name:
            return None
        inner = m_fn.group(2)
        args: Dict[str, Any] = {}
        for m_p in _RE_XML_PARAM.finditer(inner):
            key = m_p.group(1).strip()
            raw_val = m_p.group(2).strip()
            if not key:
                continue
            try:
                args[key] = json.loads(raw_val)
            except json.JSONDecodeError:
                args[key] = raw_val
        return name, args

    def _emit_parsed_tool_call(self, raw_body: str) -> Tuple[str, Any]:
        body = raw_body.strip()
        name = ""
        args_str = "{}"
        parsed_ok = False
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"].strip():
                name = obj["name"].strip()
                args = obj.get("arguments", {})
                args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                parsed_ok = True
        except json.JSONDecodeError:
            pass

        if not parsed_ok:
            xml_parsed = self._parse_xml_tool_call(body)
            if xml_parsed is not None:
                name, xml_args = xml_parsed
                args_str = json.dumps(xml_args, ensure_ascii=False)
                parsed_ok = True

        if not parsed_ok:
            return ("content", f"{self._OPEN_TOOL}{raw_body}{self._CLOSE_TOOL}")

        idx = self._tool_count
        self._tool_count += 1
        return (
            "tool_call",
            {
                "index": idx,
                "id": f"call_{uuid.uuid4().hex[:16]}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            },
        )

    def push(self, piece: str) -> List[Tuple[str, Any]]:
        if not piece:
            return []
        if not self._parse_thinking and not self._parse_tools:
            return [("content", piece)]

        events: List[Tuple[str, Any]] = []
        self._buf += piece

        while self._buf:
            if self._state == "normal":
                watch: List[str] = []
                if self._parse_thinking:
                    watch.append(self._OPEN_THINK)
                if self._parse_tools:
                    watch.append(self._OPEN_TOOL)

                best_idx: Optional[int] = None
                best_tag = ""
                for tag in watch:
                    idx = self._buf.find(tag)
                    if idx != -1 and (best_idx is None or idx < best_idx):
                        best_idx = idx
                        best_tag = tag

                if best_idx is not None:
                    if best_idx > 0:
                        events.append(("content", self._buf[:best_idx]))
                    self._buf = self._buf[best_idx + len(best_tag):]
                    if best_tag == self._OPEN_THINK:
                        self._state = "think"
                    else:
                        self._state = "tool_call"
                        self._tool_buf = ""
                    continue

                hold = self._prefix_hold_len(self._buf, watch)
                safe = len(self._buf) - hold
                if safe > 0:
                    events.append(("content", self._buf[:safe]))
                    self._buf = self._buf[safe:]
                break

            if self._state == "think":
                idx = self._buf.find(self._CLOSE_THINK)
                if idx != -1:
                    if idx > 0:
                        events.append(("reasoning", self._buf[:idx]))
                    self._buf = self._buf[idx + len(self._CLOSE_THINK):]
                    self._state = "normal"
                    continue
                hold = self._prefix_hold_len(self._buf, (self._CLOSE_THINK,))
                safe = len(self._buf) - hold
                if safe > 0:
                    events.append(("reasoning", self._buf[:safe]))
                    self._buf = self._buf[safe:]
                break

            if self._state == "tool_call":
                idx = self._buf.find(self._CLOSE_TOOL)
                if idx != -1:
                    self._tool_buf += self._buf[:idx]
                    self._buf = self._buf[idx + len(self._CLOSE_TOOL):]
                    events.append(self._emit_parsed_tool_call(self._tool_buf))
                    self._tool_buf = ""
                    self._state = "normal"
                    continue
                hold = self._prefix_hold_len(self._buf, (self._CLOSE_TOOL,))
                safe = len(self._buf) - hold
                if safe > 0:
                    self._tool_buf += self._buf[:safe]
                    self._buf = self._buf[safe:]
                break

        return events

    def flush(self) -> List[Tuple[str, Any]]:
        events: List[Tuple[str, Any]] = []
        if self._state == "normal":
            if self._buf:
                events.append(("content", self._buf))
                self._buf = ""
        elif self._state == "think":
            if self._buf:
                events.append(("reasoning", self._buf))
                self._buf = ""
            self._state = "normal"
        elif self._state == "tool_call":
            raw = f"{self._OPEN_TOOL}{self._tool_buf}{self._buf}"
            self._tool_buf = ""
            self._buf = ""
            self._state = "normal"
            if raw:
                events.append(("content", raw))
        return events


class TokenizerBridge:
    """Uses in-process `tokenizers` if available, else delegates cleanly to scripts/qwen4_tokenize.py."""

    def __init__(self, tokenizer_json: str, py_bin: str, script_path: str, mock: bool = False) -> None:
        self.tokenizer_json = tokenizer_json
        self.py_bin = py_bin
        self.script_path = script_path
        self.mock = mock
        self._tok = None
        if not mock and os.path.isfile(tokenizer_json):
            try:
                from tokenizers import Tokenizer  # type: ignore

                self._tok = Tokenizer.from_file(tokenizer_json)
            except Exception:
                self._tok = None

    def encode(self, raw_prompt: str) -> List[int]:
        if self.mock:
            return [100 + (i % 900) for i in range(max(4, len(raw_prompt.split())))]
        if self._tok is not None:
            return list(self._tok.encode(raw_prompt, add_special_tokens=True).ids)
        py = self.py_bin if os.path.isfile(self.py_bin) else sys.executable
        p = subprocess.run(
            [py, self.script_path, "--tokenizer", self.tokenizer_json, "encode", "--text", raw_prompt, "--csv"],
            capture_output=True,
            text=True,
            check=True,
        )
        return [int(x) for x in p.stdout.strip().split(",") if x.strip()]

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        if not ids:
            return ""
        if self.mock:
            vocab = ["Blackwell", " sm_120a", " zero-cuBLAS", " .q4sm120", " daemon", " ready", "!"]
            return "".join(vocab[i % len(vocab)] for i in ids)
        if self._tok is not None:
            return str(self._tok.decode(list(ids), skip_special_tokens=skip_special))
        py = self.py_bin if os.path.isfile(self.py_bin) else sys.executable
        cmd = [
            py, self.script_path, "--tokenizer", self.tokenizer_json,
            "decode", "--ids", ",".join(str(x) for x in ids),
        ]
        if skip_special:
            cmd.append("--skip-special")
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return p.stdout.rstrip("\n")


class IncrementalUtf8Decoder:
    """O(1)-per-token incremental BPE decoder that safely buffers split multi-byte UTF-8 CJK bytes."""

    def __init__(self, tokenizer: TokenizerBridge) -> None:
        self._tok = tokenizer
        self._pending: List[int] = []

    def push(self, tid: int) -> str:
        self._pending.append(tid)
        piece = self._tok.decode(self._pending, skip_special=True)
        # Hold incomplete multi-byte UTF-8 sequence (replacement char U+FFFD) up to 6 tokens
        if "\ufffd" in piece and len(self._pending) < 6:
            return ""
        self._pending.clear()
        return piece

    def flush(self) -> str:
        if not self._pending:
            return ""
        piece = self._tok.decode(self._pending, skip_special=True)
        self._pending.clear()
        return piece


def _parse_kv_pairs(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in _RE_KV.findall(text):
        try:
            out[k] = float(v) if "." in v else int(v)
        except ValueError:
            out[k] = v
    return out


def _map_daemon_error(line: str) -> DaemonProtocolError:
    body = line[5:].strip()
    parts = body.split()
    code = parts[0] if parts else "daemon_error"
    kv = _parse_kv_pairs(" ".join(parts[1:])) if len(parts) > 1 else {}

    if code == "prompt_too_long":
        prompt_n = kv.get("prompt", "?")
        max_seq = kv.get("max_seq", "?")
        return DaemonProtocolError(
            code="context_length_exceeded",
            message=f"Prompt length ({prompt_n} tokens) exceeds engine max_seq ({max_seq})",
            http_status=400,
            details=kv,
        )
    if code == "invalid_request":
        return DaemonProtocolError(
            code="invalid_request",
            message=f"Engine rejected request: {body}",
            http_status=400,
            details=kv,
        )
    return DaemonProtocolError(
        code=code,
        message=f"Engine error ({code}): {body}",
        http_status=500,
        details=kv,
    )


# =============================================================================
# Optional Native C ABI (`libqwen4_sm120_capi.so`) ctypes Bindings
#   Matches `include/qwen4_sm120/q4sm120_api.h` v1.0 (zero external deps).
# =============================================================================

Q4SM120_OK = 0
Q4SM120_ERR_INVALID_ARG = 1
Q4SM120_ERR_IO = 2
Q4SM120_ERR_OOM = 3
Q4SM120_ERR_CUDA = 4
Q4SM120_ERR_PROMPT_TOO_LONG = 5
Q4SM120_ERR_CANCELLED = 6
Q4SM120_ERR_ENGRAM_IO = 7
Q4SM120_ERR_NOT_READY = 8
Q4SM120_ERR_INTERNAL = 9

_CAPI_PREFILL_MAP = {
    "fp8": 0,
    "fp8_fast": 0,
    "fp8_w4a16": 1,
    "bf16": 2,
    "bf16_exact": 2,
}

_CAPI_SPEC_MAP = {
    "off": 0,
    "sam": 1,
    "hybrid": 2,
    "mtp": 3,
    "hybrid-adaptive": 4,
}

_CAPI_FINISH_MAP = {
    0: "stop",
    1: "length",
    2: "cancelled",
    3: "error",
}


class Q4sm120DeviceInfo(ctypes.Structure):
    _fields_ = [
        ("device_id", ctypes.c_int32),
        ("sm_count", ctypes.c_int32),
        ("cc_major", ctypes.c_int32),
        ("cc_minor", ctypes.c_int32),
        ("l2_bytes", ctypes.c_uint64),
        ("total_vram_bytes", ctypes.c_uint64),
        ("free_vram_bytes", ctypes.c_uint64),
        ("recommended_l2_flush_bytes", ctypes.c_uint64),
    ]


class Q4sm120EngineConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("model_path", ctypes.c_char_p),
        ("engram_path", ctypes.c_char_p),
        ("mtp40_path", ctypes.c_char_p),
        ("engram_l1_mib", ctypes.c_int32),
        ("max_seq", ctypes.c_int32),
        ("chunk_max", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("prefill_mode", ctypes.c_int32),
        ("default_spec_mode", ctypes.c_int32),
        ("prune_hq3", ctypes.c_int32),
        ("mtp_stream_tap", ctypes.c_int32),
    ]


class Q4sm120SamplingParams(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("repetition_window", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
    ]


class Q4sm120GenerateRequest(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("prompt_ids", ctypes.POINTER(ctypes.c_int32)),
        ("prompt_len", ctypes.c_int32),
        ("max_tokens", ctypes.c_int32),
        ("eos_ids", ctypes.POINTER(ctypes.c_int32)),
        ("num_eos_ids", ctypes.c_int32),
        ("spec_mode", ctypes.c_int32),
        ("sampling", Q4sm120SamplingParams),
        ("session_id", ctypes.c_char_p),
    ]


class Q4sm120GenerateStats(ctypes.Structure):
    _fields_ = [
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("decode_tps", ctypes.c_double),
        ("generated_tokens", ctypes.c_int32),
        ("t1_steps", ctypes.c_int32),
        ("t3_steps", ctypes.c_int32),
        ("sam_accepted", ctypes.c_int32),
        ("sam_drafted", ctypes.c_int32),
        ("mtp_accepted", ctypes.c_int32),
        ("mtp_drafted", ctypes.c_int32),
        ("mtp_skipped", ctypes.c_int32),
        ("finish_reason", ctypes.c_int32),
    ]


class Q4sm120SessionStats(ctypes.Structure):
    _fields_ = [
        ("active_sessions", ctypes.c_int32),
        ("cached_prefixes", ctypes.c_int32),
        ("free_gpu_kv_pages", ctypes.c_int32),
        ("free_host_kv_pages", ctypes.c_int32),
        ("kv_gpu_bytes", ctypes.c_uint64),
        ("kv_host_bytes", ctypes.c_uint64),
        ("session_swaps", ctypes.c_uint64),
        ("prefix_cache_hits", ctypes.c_uint64),
        ("prefix_cache_misses", ctypes.c_uint64),
    ]


CAPI_TOKEN_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int32, ctypes.c_void_p)
CAPI_TTFT_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_double, ctypes.c_void_p)


def _bind_capi_signatures(lib: Any) -> None:
    if not isinstance(lib, ctypes.CDLL):
        return
    lib.q4sm120_engine_config_init.argtypes = [ctypes.POINTER(Q4sm120EngineConfig)]
    lib.q4sm120_engine_config_init.restype = None
    lib.q4sm120_sampling_params_init.argtypes = [ctypes.POINTER(Q4sm120SamplingParams)]
    lib.q4sm120_sampling_params_init.restype = None
    lib.q4sm120_generate_request_init.argtypes = [ctypes.POINTER(Q4sm120GenerateRequest)]
    lib.q4sm120_generate_request_init.restype = None
    lib.q4sm120_engine_create.argtypes = [ctypes.POINTER(Q4sm120EngineConfig), ctypes.POINTER(ctypes.c_void_p)]
    lib.q4sm120_engine_create.restype = ctypes.c_int
    lib.q4sm120_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.q4sm120_engine_destroy.restype = None
    lib.q4sm120_engine_cancel.argtypes = [ctypes.c_void_p]
    lib.q4sm120_engine_cancel.restype = None
    lib.q4sm120_engine_generate_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Q4sm120GenerateRequest),
        CAPI_TOKEN_CB_TYPE,
        CAPI_TTFT_CB_TYPE,
        ctypes.c_void_p,
        ctypes.POINTER(Q4sm120GenerateStats),
    ]
    lib.q4sm120_engine_generate_stream.restype = ctypes.c_int
    lib.q4sm120_engine_drop_session.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.q4sm120_engine_drop_session.restype = ctypes.c_int
    if hasattr(lib, "q4sm120_engine_get_session_stats"):
        lib.q4sm120_engine_get_session_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(Q4sm120SessionStats)]
        lib.q4sm120_engine_get_session_stats.restype = ctypes.c_int
    lib.q4sm120_engine_max_seq.argtypes = [ctypes.c_void_p]
    lib.q4sm120_engine_max_seq.restype = ctypes.c_int32
    lib.q4sm120_engine_vocab_size.argtypes = [ctypes.c_void_p]
    lib.q4sm120_engine_vocab_size.restype = ctypes.c_int32
    lib.q4sm120_engine_boot_seconds.argtypes = [ctypes.c_void_p]
    lib.q4sm120_engine_boot_seconds.restype = ctypes.c_double
    lib.q4sm120_status_string.argtypes = [ctypes.c_int]
    lib.q4sm120_status_string.restype = ctypes.c_char_p
    lib.q4sm120_last_error_message.argtypes = []
    lib.q4sm120_last_error_message.restype = ctypes.c_char_p


def _map_capi_status_error(status: int, detail: str) -> DaemonProtocolError:
    if status == Q4SM120_ERR_PROMPT_TOO_LONG:
        return DaemonProtocolError("context_length_exceeded", detail or "Prompt exceeds engine max_seq", http_status=400)
    if status == Q4SM120_ERR_INVALID_ARG:
        return DaemonProtocolError("invalid_request", detail or "Invalid engine argument", http_status=400)
    if status == Q4SM120_ERR_NOT_READY:
        return DaemonProtocolError("engine_not_ready", detail or "Engine not ready", http_status=503)
    if status == Q4SM120_ERR_ENGRAM_IO:
        return DaemonProtocolError("engram_io_error", detail or "Engram I/O error", http_status=500)
    if status == Q4SM120_ERR_OOM:
        return DaemonProtocolError("out_of_memory", detail or "Engine out of memory", http_status=503)
    return DaemonProtocolError("capi_error", detail or f"C ABI error status={status}", http_status=500)


class EngineBackend:
    """Serialized runner supporting persistent `--daemon` mode (`build/run_q4sm120_final`)
    as well as one-shot subprocess backends (`q4sm120`, `real_opt`, `mock`).

    Wire framing guarantees:
      - Daemon stdout is consumed exclusively by a per-process reader thread pushing into a
        `queue.Queue`, enabling exact timeouts on Windows and Linux alike.
      - `ERROR ...` and `DONE ...` are both terminal frames: `ERROR` never deadlocks `_busy_lock`.
      - If a streaming client disconnects or a stop sequence terminates generation early, the
        `finally` block sends `CANCEL` (when advertised) and drains stdout to `DONE`/`ERROR`
        before releasing `_busy_lock`, or recycles the daemon on timeout — guaranteeing zero
        stale-token bleed into subsequent requests.
    """

    def __init__(
        self,
        backend: str,
        binary: str,
        model_path: Optional[str],
        engram_path: Optional[str],
        lock_file: Optional[str],
        tokenizer: TokenizerBridge,
        model_name: str,
        spec_mode: str = "sam",
        prune_hq3: bool = False,
        prefill_mode: Optional[str] = None,
        engram_l1_mib: Optional[int] = None,
        mtp40_path: Optional[str] = None,
        persistent_daemon: bool = True,
        eos_id: int = QWEN4_DEFAULT_EOS_ID,
        request_timeout_s: float = 600.0,
        cancel_drain_timeout_s: float = 15.0,
        daemon_cmd_argv: Optional[Sequence[str]] = None,
        max_seq: Optional[int] = None,
        kv_mode: Optional[str] = None,
        kv_format: Optional[str] = None,
        max_sessions: Optional[int] = None,
        capi_lib_path: Optional[str] = None,
        capi_lib_override: Any = None,
    ) -> None:
        self.backend = backend
        self.binary = binary
        self.model_path = model_path
        self.engram_path = engram_path
        self.lock_file = lock_file
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.spec_mode = spec_mode
        self.prune_hq3 = prune_hq3
        self.prefill_mode = prefill_mode
        self.engram_l1_mib = engram_l1_mib
        self.mtp40_path = mtp40_path
        self.persistent_daemon = persistent_daemon and (backend in ("final", "daemon_cmd"))
        self.eos_id = eos_id
        self.request_timeout_s = float(request_timeout_s)
        self.cancel_drain_timeout_s = float(cancel_drain_timeout_s)
        self._daemon_cmd_argv = list(daemon_cmd_argv) if daemon_cmd_argv else None
        self.configured_max_seq = max_seq
        self.kv_mode = kv_mode
        self.kv_format = kv_format
        self.max_sessions = max_sessions
        self.capi_lib_path = capi_lib_path or str(REPO_ROOT / "build" / "libqwen4_sm120_capi.so")
        self._capi_lib: Any = capi_lib_override
        self._capi_handle: Optional[ctypes.c_void_p] = None
        self._capi_ready = False
        self._capi_boot_s: Optional[float] = None

        self._busy_lock = threading.Lock()
        self._daemon_proc: Optional[subprocess.Popen[str]] = None
        self._stdout_queue: Optional[queue.Queue[Optional[str]]] = None
        self._daemon_stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._daemon_ready = False
        self.daemon_proto_version: int = 2 if backend == "capi" else 1
        self.daemon_max_seq: Optional[int] = max_seq
        self.daemon_features: Set[str] = {"sampling", "cancel", "sessions"} if backend == "capi" else set()

        self.last_stats: Dict[str, Any] = {}
        self.last_stopped_by_eos: bool = False
        self.last_finish_reason: Optional[str] = None
        self._recent_sessions: collections.OrderedDict[str, Dict[str, Any]] = collections.OrderedDict()
        self._sessions_lock = threading.Lock()
        self._last_session_id: Optional[str] = None
        self._session_total_requests: int = 0
        self._session_switches: int = 0
        self._prefix_cache_hits: int = 0
        self._prefix_cached_tokens: int = 0
        self._last_kv_telemetry: Dict[str, Any] = {}

    @property
    def is_busy(self) -> bool:
        return self._busy_lock.locked()

    @property
    def daemon_pid(self) -> Optional[int]:
        if self.backend == "capi":
            return os.getpid() if self._capi_ready else None
        proc = self._daemon_proc
        if proc is not None and proc.poll() is None:
            return proc.pid
        return None

    @property
    def is_daemon_ready(self) -> bool:
        if self.backend == "capi":
            return bool(self._capi_ready and self._capi_handle is not None)
        if not self.persistent_daemon:
            return True
        proc = self._daemon_proc
        return bool(self._daemon_ready and proc is not None and proc.poll() is None)

    @property
    def supports_sampling(self) -> bool:
        return (self.backend == "capi") or (self.daemon_proto_version >= 2 and "sampling" in self.daemon_features)

    def record_session(self, session_id: Optional[str]) -> None:
        with self._sessions_lock:
            self._session_total_requests += 1
            if not session_id:
                return
            if self._last_session_id is not None and self._last_session_id != session_id:
                self._session_switches += 1
            self._last_session_id = session_id
            rec = self._recent_sessions.get(session_id) or {"requests": 0, "last_used": 0.0}
            rec["requests"] = int(rec["requests"]) + 1
            rec["last_used"] = round(time.time(), 2)
            self._recent_sessions[session_id] = rec
            self._recent_sessions.move_to_end(session_id)
            while len(self._recent_sessions) > 64:
                self._recent_sessions.popitem(last=False)

    def _record_stats_telemetry(self, stats: Dict[str, Any]) -> None:
        with self._sessions_lock:
            pm = stats.get("prefix_matched") or stats.get("prefix_tokens") or stats.get("prefix_cached_tokens")
            if isinstance(pm, (int, float)) and pm > 0:
                self._prefix_cached_tokens += int(pm)
                self._prefix_cache_hits += 1
            else:
                ph = stats.get("prefix_hit") or stats.get("prefix_cache_hit")
                if isinstance(ph, (int, float)) and ph > 0:
                    self._prefix_cache_hits += int(ph)
            for k in (
                "prefix_matched",
                "active_sessions",
                "cached_prefixes",
                "session_swaps",
                "prefix_cache_hits",
                "prefix_cache_misses",
                "free_gpu_kv_pages",
                "free_host_kv_pages",
                "kv_gpu_bytes",
                "kv_host_bytes",
            ):
                if k in stats:
                    self._last_kv_telemetry[k] = stats[k]

    def _refresh_capi_pool_stats_locked(self) -> None:
        if self.backend != "capi" or self._capi_lib is None or self._capi_handle is None:
            return
        if not hasattr(self._capi_lib, "q4sm120_engine_get_session_stats"):
            return
        st_obj = Q4sm120SessionStats()
        rc = int(self._capi_lib.q4sm120_engine_get_session_stats(self._capi_handle, ctypes.byref(st_obj)))
        if rc != Q4SM120_OK:
            return
        snap = {
            "active_sessions": int(st_obj.active_sessions),
            "cached_prefixes": int(st_obj.cached_prefixes),
            "free_gpu_kv_pages": int(st_obj.free_gpu_kv_pages),
            "free_host_kv_pages": int(st_obj.free_host_kv_pages),
            "kv_gpu_bytes": int(st_obj.kv_gpu_bytes),
            "kv_host_bytes": int(st_obj.kv_host_bytes),
            "kv_gpu_mib": round(int(st_obj.kv_gpu_bytes) / (1024.0 * 1024.0), 2),
            "kv_host_mib": round(int(st_obj.kv_host_bytes) / (1024.0 * 1024.0), 2),
            "session_swaps": int(st_obj.session_swaps),
            "prefix_cache_hits": int(st_obj.prefix_cache_hits),
            "prefix_cache_misses": int(st_obj.prefix_cache_misses),
        }
        with self._sessions_lock:
            self._last_kv_telemetry.update(snap)

    def _refresh_daemon_stats_locked(self, timeout_s: float = 1.0) -> None:
        if not self.persistent_daemon or self.daemon_proto_version < 2:
            return
        proc = self._daemon_proc
        out_q = self._stdout_queue
        if proc is None or out_q is None or proc.poll() is not None or proc.stdin is None:
            return
        try:
            proc.stdin.write("STATS\n")
            proc.stdin.flush()
            raw = out_q.get(timeout=timeout_s)
        except Exception:
            return
        if raw and raw.strip().startswith("STATS "):
            parsed = _parse_kv_pairs(raw.strip()[6:])
            if "kv_gpu_bytes" in parsed and isinstance(parsed["kv_gpu_bytes"], int):
                parsed["kv_gpu_mib"] = round(parsed["kv_gpu_bytes"] / (1024.0 * 1024.0), 2)
            if "kv_host_bytes" in parsed and isinstance(parsed["kv_host_bytes"], int):
                parsed["kv_host_mib"] = round(parsed["kv_host_bytes"] / (1024.0 * 1024.0), 2)
            with self._sessions_lock:
                self._last_kv_telemetry.update(parsed)

    def recent_session_count(self) -> int:
        with self._sessions_lock:
            return len(self._recent_sessions)

    def get_session_metrics(self) -> Dict[str, Any]:
        with self._sessions_lock:
            return {
                "active_sessions": len(self._recent_sessions),
                "total_requests": self._session_total_requests,
                "session_switches": self._session_switches,
                "prefix_cache_hits": self._prefix_cache_hits,
                "prefix_cached_tokens": self._prefix_cached_tokens,
                "last_session_id": self._last_session_id,
                "kv_telemetry": dict(self._last_kv_telemetry),
            }

    def start_capi(self) -> None:
        if self.backend != "capi":
            return
        with self._busy_lock:
            if self._capi_ready and self._capi_handle is not None:
                return
            if self._capi_lib is None:
                self._capi_lib = ctypes.CDLL(self.capi_lib_path)
            _bind_capi_signatures(self._capi_lib)
            lib = self._capi_lib

            cfg = Q4sm120EngineConfig()
            lib.q4sm120_engine_config_init(ctypes.byref(cfg))
            cfg.struct_size = ctypes.sizeof(Q4sm120EngineConfig)
            model_b = self.model_path.encode("utf-8") if self.model_path else None
            engram_b = self.engram_path.encode("utf-8") if (self.engram_path and os.path.isfile(self.engram_path)) else None
            mtp40_b = self.mtp40_path.encode("utf-8") if (self.mtp40_path and os.path.isfile(self.mtp40_path)) else None
            cfg.model_path = model_b
            cfg.engram_path = engram_b
            cfg.mtp40_path = mtp40_b
            if self.engram_l1_mib is not None:
                cfg.engram_l1_mib = int(self.engram_l1_mib)
            if self.configured_max_seq is not None:
                cfg.max_seq = int(self.configured_max_seq)
            if self.prefill_mode:
                cfg.prefill_mode = _CAPI_PREFILL_MAP.get(self.prefill_mode.lower(), 1)
            if self.spec_mode:
                cfg.default_spec_mode = _CAPI_SPEC_MAP.get(self.spec_mode.lower(), 1)
            cfg.prune_hq3 = 1 if self.prune_hq3 else 0

            handle = ctypes.c_void_p()
            st = int(lib.q4sm120_engine_create(ctypes.byref(cfg), ctypes.byref(handle)))
            if st != Q4SM120_OK or not handle.value:
                raw_msg = lib.q4sm120_last_error_message()
                detail = raw_msg.decode("utf-8", errors="replace") if isinstance(raw_msg, bytes) else str(raw_msg or "")
                raise RuntimeError(f"q4sm120_engine_create failed (status={st}): {detail}")

            self._capi_handle = handle
            self._capi_ready = True
            self.daemon_proto_version = 2
            self.daemon_features = {"sampling", "cancel", "sessions", "capi"}
            mseq = int(lib.q4sm120_engine_max_seq(handle))
            if mseq > 0:
                self.daemon_max_seq = mseq
            self._capi_boot_s = float(lib.q4sm120_engine_boot_seconds(handle))
            sys.stderr.write(
                f"[q4sm120-server] Native C ABI engine READY (max_seq={self.daemon_max_seq}, "
                f"boot={self._capi_boot_s:.2f}s)\n"
            )

    def stop_capi(self) -> None:
        if self.backend != "capi":
            return
        with self._busy_lock:
            if self._capi_handle is not None and self._capi_lib is not None:
                try:
                    self._capi_lib.q4sm120_engine_destroy(self._capi_handle)
                except Exception:
                    pass
            self._capi_handle = None
            self._capi_ready = False

    def drop_session(self, session_id: str) -> bool:
        with self._sessions_lock:
            self._recent_sessions.pop(session_id, None)
        if self.backend == "capi":
            with self._busy_lock:
                if self._capi_lib is not None and self._capi_handle is not None:
                    st = int(self._capi_lib.q4sm120_engine_drop_session(self._capi_handle, session_id.encode("utf-8")))
                    return st == Q4SM120_OK
            return False
        return True

    def _build_daemon_cmd(self) -> List[str]:
        if self.backend == "daemon_cmd":
            if self._daemon_cmd_argv is not None:
                return list(self._daemon_cmd_argv)
            return shlex.split(self.binary, posix=(os.name != "nt"))
        cmd = [self.binary, "--daemon"]
        if self.model_path:
            cmd.extend(["--model", self.model_path])
        if self.engram_path and os.path.isfile(self.engram_path):
            cmd.extend(["--engram", self.engram_path])
        if self.engram_l1_mib is not None:
            cmd.extend(["--engram-l1-mib", str(self.engram_l1_mib)])
        if self.spec_mode:
            cmd.extend(["--spec", self.spec_mode])
        if self.prefill_mode:
            cmd.extend(["--prefill-mode", self.prefill_mode])
        if self.prune_hq3:
            cmd.append("--prune-hq3")
        if self.mtp40_path and os.path.isfile(self.mtp40_path):
            cmd.extend(["--mtp40", self.mtp40_path])
        if self.configured_max_seq is not None:
            cmd.extend(["--max-seq", str(self.configured_max_seq)])
        if self.kv_mode:
            cmd.extend(["--kv-mode", self.kv_mode])
        if self.kv_format:
            cmd.extend(["--kv-format", self.kv_format])
        if self.max_sessions is not None:
            cmd.extend(["--max-sessions", str(self.max_sessions)])
        return cmd

    def _parse_ready_line(self, line: str) -> None:
        self.daemon_proto_version = 1
        self.daemon_max_seq = None
        self.daemon_features = set()
        if line == "READY":
            return
        kv = _parse_kv_pairs(line[len("READY"):].strip())
        if isinstance(kv.get("proto"), int):
            self.daemon_proto_version = int(kv["proto"])
        if isinstance(kv.get("max_seq"), int) and int(kv["max_seq"]) > 0:
            self.daemon_max_seq = int(kv["max_seq"])
        feats = kv.get("features")
        if isinstance(feats, str) and feats:
            self.daemon_features = {f.strip() for f in feats.split(",") if f.strip()}

    def _kill_daemon_locked(self) -> None:
        proc = self._daemon_proc
        self._daemon_proc = None
        self._stdout_queue = None
        self._daemon_ready = False
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    def _start_daemon_locked(self, timeout_s: float = 180.0) -> None:
        if not self.persistent_daemon:
            return
        if self._daemon_proc is not None and self._daemon_proc.poll() is None and self._daemon_ready:
            return
        if self._daemon_proc is not None:
            self._kill_daemon_locked()

        cmd = self._build_daemon_cmd()
        sys.stderr.write(f"[q4sm120-server] Starting persistent daemon: {' '.join(cmd)}\n")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        out_q: queue.Queue[Optional[str]] = queue.Queue()
        self._daemon_proc = proc
        self._stdout_queue = out_q
        self._daemon_ready = False

        def _drain_stderr() -> None:
            assert proc.stderr is not None
            try:
                for ln in proc.stderr:
                    s = ln.rstrip("\n")
                    self._daemon_stderr_tail.append(s)
                    sys.stderr.write(f"[daemon-stderr] {s}\n")
            except Exception:
                pass

        def _read_stdout() -> None:
            assert proc.stdout is not None
            try:
                for ln in proc.stdout:
                    out_q.put(ln)
            except Exception:
                pass
            finally:
                out_q.put(None)

        threading.Thread(target=_drain_stderr, name="q4sm120-daemon-stderr", daemon=True).start()
        threading.Thread(target=_read_stdout, name="q4sm120-daemon-stdout", daemon=True).start()

        t0 = time.perf_counter()
        deadline = t0 + timeout_s
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                self._kill_daemon_locked()
                raise RuntimeError(f"Daemon timed out waiting for READY after {timeout_s:.0f}s")
            try:
                line = out_q.get(timeout=min(rem, 1.0))
            except queue.Empty:
                if proc.poll() is not None:
                    tail = "\n".join(self._daemon_stderr_tail)
                    rc = proc.returncode
                    self._kill_daemon_locked()
                    raise RuntimeError(f"Daemon exited prematurely (rc={rc}) before READY:\n{tail}") from None
                continue
            if line is None:
                rc = proc.wait()
                tail = "\n".join(self._daemon_stderr_tail)
                self._kill_daemon_locked()
                raise RuntimeError(f"Daemon exited prematurely (rc={rc}) before READY:\n{tail}")
            s = line.strip()
            if s == "READY" or s.startswith("READY "):
                self._parse_ready_line(s)
                self._daemon_ready = True
                sys.stderr.write(
                    f"[q4sm120-server] Persistent daemon READY (pid={proc.pid}, proto={self.daemon_proto_version}, "
                    f"max_seq={self.daemon_max_seq}, features={sorted(self.daemon_features)}, "
                    f"load={time.perf_counter() - t0:.2f}s)\n"
                )
                return

    def start_daemon(self, timeout_s: float = 180.0) -> None:
        if not self.persistent_daemon:
            return
        with self._busy_lock:
            self._start_daemon_locked(timeout_s=timeout_s)

    def ping_daemon(self, timeout_s: float = 5.0) -> bool:
        if not self.persistent_daemon:
            return False
        with self._busy_lock:
            proc = self._daemon_proc
            out_q = self._stdout_queue
            if proc is None or out_q is None or proc.poll() is not None or proc.stdin is None:
                return False
            try:
                proc.stdin.write("PING\n")
                proc.stdin.flush()
            except OSError:
                self._kill_daemon_locked()
                return False
            try:
                resp = out_q.get(timeout=timeout_s)
            except queue.Empty:
                return False
            if resp is None:
                self._kill_daemon_locked()
                return False
            return resp.strip() == "PONG"

    def stop_daemon(self) -> None:
        if self.backend == "capi":
            self.stop_capi()
            return
        with self._busy_lock:
            proc = self._daemon_proc
            self._daemon_proc = None
            self._stdout_queue = None
            self._daemon_ready = False
            if proc is None or proc.poll() is not None:
                return
            try:
                if proc.stdin:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                proc.wait(timeout=5.0)
            except Exception:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except Exception:
                    proc.kill()
            finally:
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass

    def _cancel_and_drain_locked(self) -> None:
        """Called inside `_busy_lock` whenever a persistent daemon stream terminates early.

        Sends `CANCEL` (when advertised) and drains stdout until a terminal `DONE`/`ERROR` frame.
        If draining fails or times out, recycles the daemon so no stale tokens can ever poison
        subsequent requests.
        """
        proc = self._daemon_proc
        out_q = self._stdout_queue
        if proc is None or out_q is None or proc.poll() is not None:
            self._kill_daemon_locked()
            return

        if "cancel" in self.daemon_features and proc.stdin is not None:
            try:
                proc.stdin.write("CANCEL\n")
                proc.stdin.flush()
            except OSError:
                self._kill_daemon_locked()
                return

        deadline = time.perf_counter() + self.cancel_drain_timeout_s
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                sys.stderr.write(
                    f"[q4sm120-server] Drain timed out after {self.cancel_drain_timeout_s:.1f}s; recycling daemon\n"
                )
                self._kill_daemon_locked()
                return
            try:
                raw_line = out_q.get(timeout=min(rem, 0.5))
            except queue.Empty:
                if proc.poll() is not None:
                    self._kill_daemon_locked()
                    return
                continue
            if raw_line is None:
                self._kill_daemon_locked()
                return
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("DONE"):
                self.last_stats.update(_parse_kv_pairs(line[4:]))
                self.last_finish_reason = str(self.last_stats.get("finish_reason", "cancelled"))
                return
            if line.startswith("ERROR"):
                return

    def _build_oneshot_cmd(self, prompt_ids: Sequence[int], max_tokens: int, stream: bool) -> List[str]:
        csv_ids = ",".join(str(x) for x in prompt_ids)
        if self.backend == "final":
            cmd = [self.binary]
            if self.model_path:
                cmd.extend(["--model", self.model_path])
            if self.engram_path and os.path.isfile(self.engram_path):
                cmd.extend(["--engram", self.engram_path])
            if self.engram_l1_mib is not None:
                cmd.extend(["--engram-l1-mib", str(self.engram_l1_mib)])
            if self.spec_mode:
                cmd.extend(["--spec", self.spec_mode])
            if self.prefill_mode:
                cmd.extend(["--prefill-mode", self.prefill_mode])
            if self.prune_hq3:
                cmd.append("--prune-hq3")
            if self.mtp40_path and os.path.isfile(self.mtp40_path):
                cmd.extend(["--mtp40", self.mtp40_path])
            cmd.extend(["--prompt-ids", csv_ids, "--max-tokens", str(max_tokens)])
            if stream:
                cmd.append("--stream")
        elif self.backend == "q4sm120":
            # Legacy alias mapped onto run_q4sm120_final
            cmd = [self.binary]
            if self.model_path:
                cmd.extend(["--model", self.model_path])
            if self.engram_path and os.path.isfile(self.engram_path):
                cmd.extend(["--engram", self.engram_path])
            cmd.extend(["--prompt-ids", csv_ids, "--max-tokens", str(max_tokens)])
            if stream:
                cmd.append("--stream")
        elif self.backend == "real_opt":
            cmd = [self.binary, "--max-tokens", str(max_tokens), "--prompt-ids", csv_ids]
            if stream:
                cmd.append("--stream")
        else:
            raise ValueError(f"Unsupported subprocess backend: {self.backend}")

        if self.lock_file and os.name != "nt" and shutil.which("flock"):
            cmd = [shutil.which("flock") or "flock", self.lock_file] + cmd
        return cmd

    def generate_stream(
        self,
        prompt_ids: Sequence[int],
        max_tokens: int,
        spec_override: Optional[str] = None,
        sampling: Optional[SamplingParams] = None,
        meta_out: Optional[StreamMeta] = None,
    ) -> Iterator[Tuple[int, str]]:
        """Yield `(token_id, delta_text)` incrementally with O(1) UTF-8-safe BPE decoding."""
        eff_sampling = sampling or SamplingParams(spec_override=spec_override)
        eff_spec = spec_override or eff_sampling.spec_override or self.spec_mode or "sam"
        self.record_session(eff_sampling.session_id)
        meta = meta_out if meta_out is not None else StreamMeta()

        with self._busy_lock:
            dec = IncrementalUtf8Decoder(self.tokenizer)
            self.last_stats = {}
            self.last_stopped_by_eos = False
            self.last_finish_reason = None
            meta.stats.clear()
            meta.stopped_by_eos = False
            meta.finish_reason = None

            if self.backend == "mock":
                n = min(max_tokens, 7)
                for i in range(n):
                    delta = dec.push(i)
                    yield i, delta
                tail = dec.flush()
                if tail:
                    yield -1, tail
                self.last_stopped_by_eos = (n < max_tokens)
                self.last_finish_reason = "stop" if self.last_stopped_by_eos else "length"
                meta.stopped_by_eos = self.last_stopped_by_eos
                meta.finish_reason = self.last_finish_reason
                return

            # Native in-process C ABI (`libqwen4_sm120_capi.so`) path
            if self.backend == "capi":
                if not self._capi_ready or self._capi_handle is None or self._capi_lib is None:
                    raise DaemonProtocolError("engine_not_ready", "Native C ABI engine is not initialized", http_status=503)

                lib = self._capi_lib
                handle = self._capi_handle
                ev_q: queue.Queue[Tuple[str, Any]] = queue.Queue()
                cancel_ev = threading.Event()

                c_req = Q4sm120GenerateRequest()
                lib.q4sm120_generate_request_init(ctypes.byref(c_req))
                c_req.struct_size = ctypes.sizeof(Q4sm120GenerateRequest)
                c_prompt_arr = (ctypes.c_int32 * len(prompt_ids))(*[int(x) for x in prompt_ids])
                c_req.prompt_ids = c_prompt_arr
                c_req.prompt_len = len(prompt_ids)
                c_req.max_tokens = int(max_tokens)
                eos_list = sorted(QWEN4_EOS_IDS | {int(self.eos_id)})
                c_eos_arr = (ctypes.c_int32 * len(eos_list))(*eos_list)
                c_req.eos_ids = c_eos_arr
                c_req.num_eos_ids = len(eos_list)
                c_req.spec_mode = _CAPI_SPEC_MAP.get(eff_spec.lower(), 1)
                c_req.sampling.temperature = float(eff_sampling.temperature)
                c_req.sampling.top_k = int(eff_sampling.top_k)
                c_req.sampling.top_p = float(eff_sampling.top_p)
                c_req.sampling.min_p = float(eff_sampling.min_p)
                c_req.sampling.repetition_penalty = float(eff_sampling.repetition_penalty)
                c_req.sampling.repetition_window = 64
                c_req.sampling.seed = int(eff_sampling.seed) if eff_sampling.seed is not None else 42
                sess_bytes = eff_sampling.session_id.encode("utf-8") if eff_sampling.session_id else None
                c_req.session_id = sess_bytes
                c_stats = Q4sm120GenerateStats()

                def _on_token(tid: int, _ud: Any) -> int:
                    if cancel_ev.is_set():
                        return 0
                    ev_q.put(("tok", int(tid)))
                    return 0 if cancel_ev.is_set() else 1

                def _on_ttft(ms: float, _ud: Any) -> None:
                    ev_q.put(("ttft", float(ms)))

                cb_tok = CAPI_TOKEN_CB_TYPE(_on_token)
                cb_ttft = CAPI_TTFT_CB_TYPE(_on_ttft)

                def _run_capi() -> None:
                    try:
                        st = int(
                            lib.q4sm120_engine_generate_stream(
                                handle,
                                ctypes.byref(c_req),
                                cb_tok,
                                cb_ttft,
                                None,
                                ctypes.byref(c_stats),
                            )
                        )
                        err_detail = ""
                        if st != Q4SM120_OK and st != Q4SM120_ERR_CANCELLED:
                            raw_err = lib.q4sm120_last_error_message()
                            err_detail = (
                                raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else str(raw_err or "")
                            )
                        ev_q.put(("done", (st, err_detail)))
                    except Exception as exc:
                        ev_q.put(("exc", exc))

                worker = threading.Thread(target=_run_capi, name="q4sm120-capi-gen", daemon=True)
                worker.start()
                finished = False
                try:
                    while True:
                        try:
                            kind, payload = ev_q.get(timeout=self.request_timeout_s)
                        except queue.Empty as exc:
                            cancel_ev.set()
                            lib.q4sm120_engine_cancel(handle)
                            raise DaemonProtocolError(
                                "capi_timeout",
                                f"C ABI generation timed out after {self.request_timeout_s:.1f}s",
                                http_status=504,
                            ) from exc
                        if kind == "ttft":
                            self.last_stats["engine_ttft_ms"] = payload
                            meta.stats["engine_ttft_ms"] = payload
                        elif kind == "tok":
                            tid = int(payload)
                            if tid in QWEN4_EOS_IDS or tid == self.eos_id:
                                self.last_stopped_by_eos = True
                                meta.stopped_by_eos = True
                                continue
                            delta = dec.push(tid)
                            yield tid, delta
                        elif kind == "exc":
                            finished = True
                            raise DaemonProtocolError("capi_exception", str(payload), http_status=500)
                        elif kind == "done":
                            finished = True
                            st, err_detail = payload
                            stats_dict = {
                                "prefill_ms": round(float(c_stats.prefill_ms), 2),
                                "decode_ms": round(float(c_stats.decode_ms), 2),
                                "tok_s": round(float(c_stats.decode_tps), 2),
                                "gen": int(c_stats.generated_tokens),
                                "t1_steps": int(c_stats.t1_steps),
                                "t3_steps": int(c_stats.t3_steps),
                                "sam_acc": int(c_stats.sam_accepted),
                                "sam_tot": int(c_stats.sam_drafted),
                                "mtp_acc": int(c_stats.mtp_accepted),
                                "mtp_tot": int(c_stats.mtp_drafted),
                                "mtp_skip": int(c_stats.mtp_skipped),
                                "finish_reason": _CAPI_FINISH_MAP.get(int(c_stats.finish_reason), "stop"),
                            }
                            self.last_stats.update(stats_dict)
                            meta.stats.update(stats_dict)
                            self.last_finish_reason = stats_dict["finish_reason"]
                            meta.finish_reason = stats_dict["finish_reason"]
                            self._record_stats_telemetry(stats_dict)
                            self._refresh_capi_pool_stats_locked()
                            if st != Q4SM120_OK and st != Q4SM120_ERR_CANCELLED:
                                raise _map_capi_status_error(st, err_detail)
                            break

                    rem = dec.flush()
                    if rem:
                        yield -1, rem
                finally:
                    if not finished:
                        cancel_ev.set()
                        try:
                            lib.q4sm120_engine_cancel(handle)
                        except Exception:
                            pass
                    worker.join(timeout=self.cancel_drain_timeout_s)
                return

            # Fast path: Persistent --daemon stdin/stdout protocol (zero reload)
            if self.persistent_daemon:
                if self._daemon_proc is None or self._daemon_proc.poll() is not None or not self._daemon_ready:
                    self._start_daemon_locked()

                proc = self._daemon_proc
                out_q = self._stdout_queue
                assert proc is not None and out_q is not None and proc.stdin is not None

                csv_ids = ",".join(str(x) for x in prompt_ids)
                if self.daemon_proto_version >= 2:
                    eos_ids = sorted(QWEN4_EOS_IDS | {int(self.eos_id)})
                    meta_json = json.dumps(
                        eff_sampling.to_wire_meta(max_tokens, self.eos_id, eos_ids, eff_spec),
                        separators=(",", ":"),
                        ensure_ascii=False,
                    )
                    wire_line = f"REQV2 {meta_json} -- {csv_ids}\n"
                else:
                    wire_line = f"REQ {int(max_tokens)} {int(self.eos_id)} {eff_spec} {csv_ids}\n"

                try:
                    proc.stdin.write(wire_line)
                    proc.stdin.flush()
                except OSError as exc:
                    self._kill_daemon_locked()
                    raise DaemonProtocolError(
                        code="daemon_write_failed",
                        message=f"Failed to send request to daemon: {exc}",
                        http_status=503,
                    ) from exc

                terminated = False
                try:
                    while True:
                        try:
                            raw_line = out_q.get(timeout=self.request_timeout_s)
                        except queue.Empty as exc:
                            terminated = True
                            self._kill_daemon_locked()
                            raise DaemonProtocolError(
                                code="daemon_timeout",
                                message=f"Daemon timed out waiting for output after {self.request_timeout_s:.1f}s",
                                http_status=504,
                            ) from exc

                        if raw_line is None:
                            terminated = True
                            rc = proc.poll()
                            tail = "\n".join(self._daemon_stderr_tail)
                            self._kill_daemon_locked()
                            raise DaemonProtocolError(
                                code="daemon_died",
                                message=f"Persistent daemon exited mid-request (rc={rc}): {tail[-400:]}",
                                http_status=503,
                            )

                        line = raw_line.strip()
                        if not line:
                            continue
                        if line.startswith("ERROR"):
                            terminated = True
                            raise _map_daemon_error(line)
                        if line.startswith("DONE"):
                            terminated = True
                            parsed = _parse_kv_pairs(line[4:])
                            self.last_stats.update(parsed)
                            meta.stats.update(parsed)
                            self._record_stats_telemetry(parsed)
                            if "finish_reason" in parsed:
                                self.last_finish_reason = str(parsed["finish_reason"])
                                meta.finish_reason = self.last_finish_reason
                            break
                        m_ttft = _RE_TTFT_LINE.match(line)
                        if m_ttft:
                            ttft_v = float(m_ttft.group(1))
                            self.last_stats["engine_ttft_ms"] = ttft_v
                            meta.stats["engine_ttft_ms"] = ttft_v
                            continue
                        m_tok = _RE_TOKEN_LINE.match(line) or _RE_BARE_INT.match(line)
                        if m_tok:
                            tid = int(m_tok.group(1))
                            if tid in QWEN4_EOS_IDS or tid == self.eos_id:
                                self.last_stopped_by_eos = True
                                meta.stopped_by_eos = True
                                continue
                            delta = dec.push(tid)
                            yield tid, delta

                    rem = dec.flush()
                    if rem:
                        yield -1, rem
                finally:
                    if not terminated:
                        self._cancel_and_drain_locked()
                        meta.stats.update(self.last_stats)
                        meta.finish_reason = self.last_finish_reason
                return

            # Fallback one-shot subprocess path (q4sm120 / real_opt / --no-daemon)
            cmd = self._build_oneshot_cmd(prompt_ids, max_tokens, stream=True)
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            saw_stream = False
            batch_ids: List[int] = []
            completed = False
            try:
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    m_tok = _RE_TOKEN_LINE.match(line) or _RE_BARE_INT.match(line)
                    if m_tok:
                        saw_stream = True
                        tid = int(m_tok.group(1))
                        if tid in QWEN4_EOS_IDS or tid == self.eos_id:
                            self.last_stopped_by_eos = True
                            meta.stopped_by_eos = True
                            continue
                        delta = dec.push(tid)
                        yield tid, delta
                        continue
                    m_batch = _RE_OUT_IDS.search(line)
                    if m_batch:
                        parsed = [int(x) for x in m_batch.group(1).replace(",", " ").split() if x.strip()]
                        batch_ids.extend(parsed)

                stderr_text = proc.stderr.read() if proc.stderr else ""
                rc = proc.wait()
                completed = True
                if rc != 0:
                    raise DaemonProtocolError(
                        code="backend_error",
                        message=f"Backend {self.backend} exited rc={rc}: {stderr_text[-800:]}",
                        http_status=500,
                    )

                if not saw_stream and batch_ids:
                    for tid in batch_ids:
                        if tid in QWEN4_EOS_IDS or tid == self.eos_id:
                            self.last_stopped_by_eos = True
                            meta.stopped_by_eos = True
                            break
                        delta = dec.push(tid)
                        yield tid, delta
                rem = dec.flush()
                if rem:
                    yield -1, rem
            finally:
                if not completed and proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=3.0)
                    except Exception:
                        proc.kill()
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass


class ServerLifecycle:
    """Tracks readiness, active request count, and graceful drain state."""

    def __init__(self) -> None:
        self.draining = threading.Event()
        self.started_at = time.time()
        self._lock = threading.Lock()
        self._active = 0

    def enter_request(self) -> bool:
        if self.draining.is_set():
            return False
        with self._lock:
            if self.draining.is_set():
                return False
            self._active += 1
            return True

    def leave_request(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)

    @property
    def active_requests(self) -> int:
        with self._lock:
            return self._active

    def wait_drained(self, timeout_s: float = 30.0) -> bool:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if self.active_requests == 0:
                return True
            time.sleep(0.05)
        return self.active_requests == 0


def _compute_finish_reason(
    *,
    stopped_by_stop_seq: bool,
    stopped_by_eos: bool,
    tool_call_count: int,
    gen_cnt: int,
    max_tokens: int,
    engine_finish_reason: Optional[str],
) -> str:
    if stopped_by_stop_seq:
        return "stop"
    if engine_finish_reason == "cancelled":
        return "stop"
    if stopped_by_eos:
        return "tool_calls" if tool_call_count > 0 else "stop"
    if engine_finish_reason == "stop":
        return "tool_calls" if tool_call_count > 0 else "stop"
    if gen_cnt >= max_tokens:
        return "length"
    if tool_call_count > 0:
        return "tool_calls"
    return "stop"


def make_handler(
    engine: EngineBackend,
    cors_origin: str = "",
    lifecycle: Optional[ServerLifecycle] = None,
    max_body_bytes: int = MAX_REQUEST_BODY_BYTES,
    max_tokens_cap: int = MAX_TOKENS_CAP,
):
    state = lifecycle or ServerLifecycle()

    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[q4sm120-server] {self.address_string()} - {fmt % args}\n")

        def _maybe_send_cors(self) -> None:
            if cors_origin:
                self.send_header("Access-Control-Allow-Origin", cors_origin)

        def _send_json(
            self,
            code: int,
            payload: Dict[str, Any],
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self._maybe_send_cors()
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            except (_CLIENT_DISCONNECT_ERRORS, OSError):
                pass

        def do_OPTIONS(self) -> None:
            if not cors_origin:
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", cors_origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Session-Id")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_DELETE(self) -> None:
            path = self.path.split("?", 1)[0]
            if path.startswith("/v1/sessions/"):
                sid = path[len("/v1/sessions/"):].strip()
                if not _RE_SESSION_ID.match(sid):
                    self._send_json(400, {"error": {"message": "Invalid session_id", "type": "invalid_request_error"}})
                    return
                ok = engine.drop_session(sid)
                self._send_json(200, {"deleted": ok, "session_id": sid})
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                draining = state.draining.is_set()
                code = 503 if draining else 200
                self._send_json(code, {
                    "status": "draining" if draining else "ok",
                    "backend": engine.backend,
                    "persistent_daemon": engine.persistent_daemon,
                    "daemon_pid": engine.daemon_pid,
                    "daemon_ready": engine.is_daemon_ready,
                    "proto_version": engine.daemon_proto_version,
                    "max_seq": engine.daemon_max_seq,
                    "features": sorted(engine.daemon_features),
                    "model": engine.model_name,
                    "spec": engine.spec_mode,
                    "decoding_mode": "sampling" if engine.supports_sampling else "greedy",
                    "busy": engine.is_busy,
                    "active_requests": state.active_requests,
                    "sessions": engine.recent_session_count(),
                    "session_metrics": engine.get_session_metrics(),
                    "uptime_s": round(time.time() - state.started_at, 2),
                })
                return

            if path == "/ready":
                if state.draining.is_set():
                    self._send_json(503, {"ready": False, "reason": "draining"})
                    return
                if not engine.is_daemon_ready:
                    self._send_json(503, {"ready": False, "reason": "daemon_not_ready"})
                    return
                self._send_json(200, {
                    "ready": True,
                    "backend": engine.backend,
                    "proto_version": engine.daemon_proto_version,
                    "max_seq": engine.daemon_max_seq,
                    "busy": engine.is_busy,
                })
                return

            if path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": engine.model_name,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "qwen4-sm120",
                    }],
                })
                return

            self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
                return

            if not state.enter_request():
                self._send_json(503, {
                    "error": {
                        "message": "Server is shutting down",
                        "type": "server_error",
                        "code": "server_draining",
                    }
                })
                return

            try:
                self._handle_chat_completions()
            finally:
                state.leave_request()

        def _handle_chat_completions(self) -> None:
            raw_clen = self.headers.get("Content-Length")
            if raw_clen is None:
                self._send_json(400, {"error": {"message": "Missing Content-Length header", "type": "invalid_request_error"}})
                return
            try:
                clen = int(raw_clen)
            except ValueError:
                self._send_json(400, {"error": {"message": "Invalid Content-Length header", "type": "invalid_request_error"}})
                return
            if clen < 0:
                self._send_json(400, {"error": {"message": "Negative Content-Length header", "type": "invalid_request_error"}})
                return
            if clen > max_body_bytes:
                self._send_json(
                    413,
                    {"error": {"message": f"Request body exceeds {max_body_bytes} byte limit", "type": "invalid_request_error"}},
                )
                return

            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            try:
                decoded = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                self._send_json(
                    400,
                    {"error": {"message": f"Invalid UTF-8 body: {exc}", "type": "invalid_request_error", "code": "invalid_utf8"}},
                )
                return
            try:
                req = json.loads(decoded)
            except json.JSONDecodeError as exc:
                self._send_json(
                    400,
                    {"error": {"message": f"Invalid JSON: {exc}", "type": "invalid_request_error", "code": "invalid_json"}},
                )
                return
            if not isinstance(req, dict):
                self._send_json(
                    400,
                    {"error": {"message": "Request body must be a JSON object", "type": "invalid_request_error"}},
                )
                return

            try:
                messages, max_tokens, stream, include_usage, enable_thinking, tools, sampling = validate_chat_request(
                    req,
                    max_tokens_cap=max_tokens_cap,
                    header_session_id=self.headers.get("X-Session-Id"),
                )
            except RequestValidationError as exc:
                self._send_json(exc.status_code, exc.to_payload())
                return

            # Honest decoding notice ONLY when legacy greedy-only daemon cannot honor requested sampling params
            decoding_notice = ""
            if not engine.supports_sampling:
                ignored = sampling.non_greedy_fields()
                if ignored:
                    decoding_notice = f"greedy-only engine; ignored=[{', '.join(ignored)}]"
            extra_headers = {"X-Qwen4-Decoding-Notice": decoding_notice} if decoding_notice else None

            prompt_str = format_qwen4_messages(messages, enable_thinking=enable_thinking, tools=tools)
            try:
                prompt_ids = engine.tokenizer.encode(prompt_str)
            except Exception as exc:
                self._send_json(500, {"error": {"message": f"Tokenizer error: {exc}", "type": "server_error"}})
                return

            if not prompt_ids:
                self._send_json(
                    400,
                    {"error": {"message": "Encoded prompt is empty", "type": "invalid_request_error", "code": "empty_prompt"}},
                )
                return

            if engine.daemon_max_seq is not None and len(prompt_ids) >= engine.daemon_max_seq - 1:
                self._send_json(
                    400,
                    {
                        "error": {
                            "message": (
                                f"Prompt length ({len(prompt_ids)} tokens) exceeds engine max_seq ({engine.daemon_max_seq})"
                            ),
                            "type": "invalid_request_error",
                            "code": "context_length_exceeded",
                        }
                    },
                )
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            t0 = time.perf_counter()

            stop_filter = StopSequenceFilter(sampling.stop)
            tag_parser = ReasoningAndToolStreamParser(parse_thinking=enable_thinking, parse_tools=True)
            req_meta = StreamMeta()

            if not stream:
                content_parts: List[str] = []
                reasoning_parts: List[str] = []
                tool_calls: List[Dict[str, Any]] = []
                gen_cnt = 0
                stopped_by_stop = False

                gen = engine.generate_stream(prompt_ids, max_tokens, sampling=sampling, meta_out=req_meta)
                try:
                    for tid, delta in gen:
                        if tid >= 0:
                            gen_cnt += 1
                        if delta:
                            safe_text, matched = stop_filter.push(delta)
                            if safe_text:
                                for kind, val in tag_parser.push(safe_text):
                                    if kind == "content":
                                        content_parts.append(val)
                                    elif kind == "reasoning":
                                        reasoning_parts.append(val)
                                    elif kind == "tool_call":
                                        tool_calls.append(val)
                            if matched:
                                stopped_by_stop = True
                                break
                    if not stopped_by_stop:
                        tail_stop = stop_filter.flush()
                        if tail_stop:
                            for kind, val in tag_parser.push(tail_stop):
                                if kind == "content":
                                    content_parts.append(val)
                                elif kind == "reasoning":
                                    reasoning_parts.append(val)
                                elif kind == "tool_call":
                                    tool_calls.append(val)
                    for kind, val in tag_parser.flush():
                        if kind == "content":
                            content_parts.append(val)
                        elif kind == "reasoning":
                            reasoning_parts.append(val)
                        elif kind == "tool_call":
                            tool_calls.append(val)
                except DaemonProtocolError as exc:
                    self._send_json(exc.http_status, exc.to_payload())
                    return
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                    return
                finally:
                    gen.close()

                dt = max(time.perf_counter() - t0, 1e-6)
                finish_reason = _compute_finish_reason(
                    stopped_by_stop_seq=stopped_by_stop,
                    stopped_by_eos=req_meta.stopped_by_eos,
                    tool_call_count=len(tool_calls),
                    gen_cnt=gen_cnt,
                    max_tokens=max_tokens,
                    engine_finish_reason=req_meta.finish_reason,
                )
                msg_obj: Dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(content_parts) if (content_parts or not tool_calls) else None,
                }
                if reasoning_parts:
                    msg_obj["reasoning_content"] = "".join(reasoning_parts)
                if tool_calls:
                    msg_obj["tool_calls"] = tool_calls

                resp_obj: Dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": engine.model_name,
                    "choices": [{
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": gen_cnt,
                        "total_tokens": len(prompt_ids) + gen_cnt,
                    },
                    "timings": {
                        "elapsed_s": round(dt, 4),
                        "decode_tok_s": round(gen_cnt / dt, 2),
                        **req_meta.stats,
                    },
                }
                if decoding_notice:
                    resp_obj["decoding_notice"] = decoding_notice
                self._send_json(200, resp_obj, extra_headers=extra_headers)
                return

            # Server-Sent Events (SSE) streaming response
            headers_sent = False

            def _ensure_sse_headers() -> None:
                nonlocal headers_sent
                if headers_sent:
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self._maybe_send_cors()
                if decoding_notice:
                    self.send_header("X-Qwen4-Decoding-Notice", decoding_notice)
                self.send_header("Connection", "close")
                self.end_headers()
                headers_sent = True
                _send_sse({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": engine.model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                })

            def _send_sse(obj: Dict[str, Any]) -> None:
                data = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(data)
                self.wfile.flush()

            def _emit_parser_events(events: Sequence[Tuple[str, Any]]) -> None:
                for kind, val in events:
                    if kind == "content" and val:
                        _send_sse({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_name,
                            "choices": [{"index": 0, "delta": {"content": val}, "finish_reason": None}],
                        })
                    elif kind == "reasoning" and val:
                        _send_sse({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_name,
                            "choices": [{"index": 0, "delta": {"reasoning_content": val}, "finish_reason": None}],
                        })
                    elif kind == "tool_call":
                        fn = val["function"]
                        _send_sse({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": val["index"],
                                        "id": val["id"],
                                        "type": "function",
                                        "function": {"name": fn["name"], "arguments": ""},
                                    }]
                                },
                                "finish_reason": None,
                            }],
                        })
                        if fn["arguments"]:
                            _send_sse({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": engine.model_name,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": val["index"],
                                            "function": {"arguments": fn["arguments"]},
                                        }]
                                    },
                                    "finish_reason": None,
                                }],
                            })

            gen_cnt = 0
            stopped_by_stop = False
            client_disconnected = False
            gen = engine.generate_stream(prompt_ids, max_tokens, sampling=sampling, meta_out=req_meta)
            try:
                for tid, delta in gen:
                    _ensure_sse_headers()
                    if tid >= 0:
                        gen_cnt += 1
                    if delta:
                        safe_text, matched = stop_filter.push(delta)
                        if safe_text:
                            _emit_parser_events(tag_parser.push(safe_text))
                        if matched:
                            stopped_by_stop = True
                            break

                _ensure_sse_headers()
                if not stopped_by_stop:
                    tail_stop = stop_filter.flush()
                    if tail_stop:
                        _emit_parser_events(tag_parser.push(tail_stop))
                _emit_parser_events(tag_parser.flush())

                finish_reason = _compute_finish_reason(
                    stopped_by_stop_seq=stopped_by_stop,
                    stopped_by_eos=req_meta.stopped_by_eos,
                    tool_call_count=tag_parser.tool_call_count,
                    gen_cnt=gen_cnt,
                    max_tokens=max_tokens,
                    engine_finish_reason=req_meta.finish_reason,
                )
                final_chunk: Dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": engine.model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "timings": dict(req_meta.stats),
                }
                if include_usage:
                    final_chunk["usage"] = {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": gen_cnt,
                        "total_tokens": len(prompt_ids) + gen_cnt,
                    }
                if decoding_notice:
                    final_chunk["decoding_notice"] = decoding_notice
                _send_sse(final_chunk)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except _CLIENT_DISCONNECT_ERRORS:
                client_disconnected = True
            except OSError:
                client_disconnected = True
            except DaemonProtocolError as exc:
                if not headers_sent:
                    self._send_json(exc.http_status, exc.to_payload())
                else:
                    try:
                        _send_sse(exc.to_payload())
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (_CLIENT_DISCONNECT_ERRORS, OSError):
                        client_disconnected = True
            except Exception as exc:
                if not headers_sent:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                else:
                    try:
                        _send_sse({"error": {"message": str(exc), "type": "server_error"}})
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (_CLIENT_DISCONNECT_ERRORS, OSError):
                        client_disconnected = True
            finally:
                # Deterministically trigger generator cleanup (CANCEL + drain) BEFORE returning
                gen.close()
                if client_disconnected:
                    sys.stderr.write(f"[q4sm120-server] Client disconnected mid-stream ({req_id}); daemon synchronized\n")

    return OpenAIHandler


def run_cli_chat(engine: EngineBackend, system_prompt: str, max_tokens: int) -> int:
    history: List[Dict[str, str]] = []
    if system_prompt:
        history.append({"role": "system", "content": system_prompt})
    print(f"Qwen4-35B-A3B Terminal Chat (backend={engine.backend}, daemon={engine.persistent_daemon}, model={engine.model_name})")
    print("Commands: /reset, /max-tokens N, /quit")
    while True:
        try:
            user_in = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0
        if not user_in:
            continue
        if user_in == "/quit":
            return 0
        if user_in == "/reset":
            history = [{"role": "system", "content": system_prompt}] if system_prompt else []
            print("[History cleared]")
            continue
        if user_in.startswith("/max-tokens "):
            try:
                max_tokens = int(user_in.split()[1])
                print(f"[max_tokens={max_tokens}]")
            except ValueError:
                print("[Invalid integer]")
            continue

        history.append({"role": "user", "content": user_in})
        prompt_str = format_qwen4_messages(history, enable_thinking=False)
        prompt_ids = engine.tokenizer.encode(prompt_str)
        sys.stdout.write("Qwen4> ")
        sys.stdout.flush()
        t0 = time.perf_counter()
        chunks: List[str] = []
        n_tok = 0
        gen = engine.generate_stream(prompt_ids, max_tokens)
        try:
            for tid, delta in gen:
                if delta:
                    sys.stdout.write(delta)
                    sys.stdout.flush()
                    chunks.append(delta)
                if tid >= 0:
                    n_tok += 1
        finally:
            gen.close()
        dt = max(time.perf_counter() - t0, 1e-6)
        reply = "".join(chunks)
        history.append({"role": "assistant", "content": reply})
        print(f"\n[{n_tok} tok in {dt:.2f}s = {n_tok / dt:.1f} tok/s]")


def run_self_test() -> int:
    import socket
    import tempfile

    # 1. Mock backend HTTP/SSE + strict validation + /health & /ready test
    tok = TokenizerBridge("", "", "", mock=True)
    eng = EngineBackend("mock", "mock", None, None, None, tok, "qwen4-35b-a3b-q4sm120-mock", persistent_daemon=False)
    lifecycle = ServerLifecycle()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(eng, lifecycle=lifecycle))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/health")
        r = conn.getresponse()
        health_body = json.loads(r.read())
        assert r.status == 200 and health_body["status"] == "ok"
        assert "binary" not in health_body, "Health endpoint must not leak binary path"
        assert r.getheader("Access-Control-Allow-Origin") is None, "CORS must be disabled by default"
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/ready")
        r = conn.getresponse()
        ready_body = json.loads(r.read())
        assert r.status == 200 and ready_body["ready"] is True
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/v1/models")
        r = conn.getresponse()
        assert r.status == 200 and json.loads(r.read())["data"][0]["id"] == "qwen4-35b-a3b-q4sm120-mock"
        conn.close()

        # Invalid UTF-8 -> 400
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/v1/chat/completions", body=b"\xff\xfe\xfa", headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        _ = r.read()
        assert r.status == 400
        conn.close()

        # Bad sampling param -> 422
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": -0.5}),
            headers={"Content-Type": "application/json"},
        )
        r = conn.getresponse()
        _ = r.read()
        assert r.status == 422
        conn.close()

        # max_tokens cap rejection -> 400
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": MAX_TOKENS_CAP + 1}),
            headers={"Content-Type": "application/json"},
        )
        r = conn.getresponse()
        _ = r.read()
        assert r.status == 400
        conn.close()

        # Body cap rejection -> 413
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(MAX_REQUEST_BODY_BYTES + 1))
        conn.endheaders()
        r = conn.getresponse()
        _ = r.read()
        assert r.status == 413
        conn.close()

        # Greedy-only decoding notice when temperature > 0 on legacy/mock backend
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 7, "temperature": 0.7, "stream": False}),
            headers={"Content-Type": "application/json"},
        )
        r = conn.getresponse()
        notice_hdr = r.getheader("X-Qwen4-Decoding-Notice") or ""
        b = json.loads(r.read())
        assert r.status == 200 and b["choices"][0]["message"]["content"] == "Blackwell sm_120a zero-cuBLAS .q4sm120 daemon ready!"
        assert "greedy-only" in notice_hdr and "temperature=0.7" in notice_hdr
        assert "greedy-only" in b.get("decoding_notice", "")
        conn.close()

        # Cross-token stop sequence test ("sm_120a zero-cuB" spans tokens 1 & 2)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 7,
                "stop": ["sm_120a zero-cuB"],
                "stream": False,
            }),
            headers={"Content-Type": "application/json"},
        )
        r = conn.getresponse()
        b = json.loads(r.read())
        assert r.status == 200
        assert b["choices"][0]["message"]["content"] == "Blackwell "
        assert b["choices"][0]["finish_reason"] == "stop"
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()

    # 2. Persistent proto=2 --daemon wire protocol test:
    #    REQV2 sampling forwarding, ERROR recovery without deadlock, mid-stream SSE disconnect isolation!
    daemon_code = (
        "import json, sys, time\n"
        "print('READY proto=2 max_seq=4096 features=sampling,cancel,sessions', flush=True)\n"
        "for ln in sys.stdin:\n"
        "    s = ln.strip()\n"
        "    if not s or s == 'CANCEL': continue\n"
        "    if s == 'PING': print('PONG', flush=True)\n"
        "    elif s == 'QUIT': break\n"
        "    elif s.startswith('REQV2 '):\n"
        "        meta_s, ids_s = s[6:].split(' -- ', 1)\n"
        "        meta = json.loads(meta_s)\n"
        "        if meta.get('session_id') == 'trigger-err':\n"
        "            print('ERROR prompt_too_long prompt=5000 max_seq=4096', flush=True)\n"
        "            continue\n"
        "        mx = min(int(meta['max_tokens']), 7)\n"
        "        print('TTFT 42.5', flush=True)\n"
        "        for i in range(mx):\n"
        "            print(f'TOKEN {i}', flush=True)\n"
        "            if meta.get('session_id') == 'slow-drop': time.sleep(0.02)\n"
        "        print(f'DONE prefill_ms=42.5 decode_ms=35.0 gen={mx} tok_s=200.0 sam_acc=4 sam_tot=4 finish_reason=stop', flush=True)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8", newline="\n") as tf:
        tf.write(daemon_code)
        daemon_py = tf.name

    d_eng = EngineBackend(
        "daemon_cmd",
        daemon_py,
        None,
        None,
        None,
        tok,
        "q4sm120-daemon-test",
        persistent_daemon=True,
        daemon_cmd_argv=[sys.executable, daemon_py],
    )
    d_eng.start_daemon()
    assert d_eng.ping_daemon() is True
    assert d_eng.daemon_proto_version == 2 and d_eng.supports_sampling is True
    srv2 = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(d_eng))
    port2 = srv2.server_address[1]
    threading.Thread(target=srv2.serve_forever, daemon=True).start()
    try:
        # 2a. Daemon ERROR recovery without deadlock
        conn = http.client.HTTPConnection("127.0.0.1", port2, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({
                "model": "m",
                "messages": [{"role": "user", "content": "err"}],
                "max_tokens": 7,
                "session_id": "trigger-err",
                "stream": False,
            }),
            headers={"Content-Type": "application/json"},
        )
        r = conn.getresponse()
        err_body = json.loads(r.read())
        assert r.status == 400 and err_body["error"]["code"] == "context_length_exceeded"
        conn.close()

        # 2b. Mid-stream SSE abrupt disconnect (raw socket drop) followed by clean next turn
        drop_body = json.dumps({
            "model": "m",
            "messages": [{"role": "user", "content": "drop me"}],
            "max_tokens": 7,
            "session_id": "slow-drop",
            "stream": True,
        }).encode("utf-8")
        raw_req = (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port2}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(drop_body)}\r\n\r\n"
        ).encode("ascii") + drop_body
        sock = socket.create_connection(("127.0.0.1", port2), timeout=5)
        sock.sendall(raw_req)
        _ = sock.recv(256)
        sock.close()

        # 2c. 2 consecutive SSE turns with temperature=0.7 (no greedy-only notice since proto=2)
        for turn in range(2):
            conn = http.client.HTTPConnection("127.0.0.1", port2, timeout=5)
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({
                    "model": "m",
                    "messages": [{"role": "user", "content": f"turn {turn}"}],
                    "max_tokens": 7,
                    "temperature": 0.7,
                    "stream": True,
                }),
                headers={"Content-Type": "application/json"},
            )
            r = conn.getresponse()
            assert r.status == 200 and "text/event-stream" in (r.getheader("Content-Type") or "")
            assert r.getheader("X-Qwen4-Decoding-Notice") is None
            raw = r.read().decode("utf-8")
            conn.close()
            deltas: List[str] = []
            saw_done = False
            for line in raw.splitlines():
                if not line.startswith("data: "):
                    continue
                pl = line[6:].strip()
                if pl == "[DONE]":
                    saw_done = True
                    break
                obj = json.loads(pl)
                deltas.append(obj["choices"][0]["delta"].get("content", ""))
            assert saw_done and "".join(deltas) == "Blackwell sm_120a zero-cuBLAS .q4sm120 daemon ready!"
            assert d_eng.last_stats.get("tok_s") == 200.0
        print(
            "Q4SM120_CHAT_SERVER_SELF_TEST_PASS: mock + validation + stop + proto=2 ERROR recovery + SSE disconnect isolation"
        )
        return 0
    finally:
        srv2.shutdown()
        srv2.server_close()
        d_eng.stop_daemon()
        try:
            os.unlink(daemon_py)
        except OSError:
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Persistent OpenAI HTTP/SSE Server & CLI Chat for Qwen4-35B-A3B")
    p.add_argument("--backend", default="final", choices=["final", "capi", "q4sm120", "real_opt", "mock"])
    p.add_argument("--bin", dest="binary", default=None, help="Engine executable path")
    p.add_argument("--capi-lib", default=str(REPO_ROOT / "build" / "libqwen4_sm120_capi.so"), help="Shared library path for --backend capi")
    p.add_argument("--max-seq", type=int, default=None, help="Optional maximum sequence length forwarded to daemon / C ABI")
    p.add_argument("--kv-mode", default=None, choices=["auto", "paged", "dense"], help="KV cache mode forwarded to final daemon")
    p.add_argument("--kv-format", default=None, choices=["fp8_e4m3", "q4_0", "bf16"], help="Paged KV storage format forwarded to final daemon")
    p.add_argument("--max-sessions", type=int, default=None, help="Max concurrent hybrid sessions in pool (final daemon)")
    p.add_argument("--model", default=str(MODEL_DIR / "qwen4-35b-a3b.q4sm120"))
    p.add_argument("--engram", default=str(MODEL_DIR / "qwen4-35b-a3b.engram4k"))
    p.add_argument("--engram-l1-mib", type=int, default=128, help="VRAM Engram L1 pool size in MiB (final backend)")
    p.add_argument(
        "--spec",
        default="sam",
        choices=["off", "sam", "mtp", "hybrid", "hybrid-adaptive"],
        help="Speculative decode mode (final backend)",
    )
    p.add_argument("--prune-hq3", action="store_true", help="Enable dynamic 2+1 HQ3 routing-entropy pruning")
    p.add_argument("--prefill-mode", default="fp8_w4a16", choices=["fp8_w4a16", "fp8", "bf16"], help="Prefill Tensor Core mode")
    p.add_argument("--mtp40", default=None, help="Optional blk.40 MTP sidecar .q4sm120 path")
    p.add_argument("--no-daemon", action="store_true", help="Disable persistent --daemon mode on final backend")
    p.add_argument("--eos-id", type=int, default=QWEN4_DEFAULT_EOS_ID)
    p.add_argument("--model-name", default="qwen4-35b-a3b-q4sm120")
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER_JSON)
    p.add_argument("--tokenizer-py", default=DEFAULT_TOKENIZER_PY)
    p.add_argument("--tokenizer-script", default=DEFAULT_TOKENIZER_SCRIPT)
    p.add_argument("--lock-file", default=DEFAULT_LOCK_FILE)
    p.add_argument("--no-lock", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--max-body-bytes", type=int, default=MAX_REQUEST_BODY_BYTES)
    p.add_argument("--max-tokens-cap", type=int, default=MAX_TOKENS_CAP)
    p.add_argument("--request-timeout-s", type=float, default=600.0)
    p.add_argument("--cancel-drain-timeout-s", type=float, default=15.0)
    p.add_argument(
        "--cors-origin",
        default="",
        help="Optional CORS Access-Control-Allow-Origin value (disabled by default for local security)",
    )
    p.add_argument("--cli", action="store_true", help="Launch interactive terminal chat instead of HTTP server")
    p.add_argument("--system", default="You are Qwen4-35B-A3B running on a zero-cuBLAS sm_120a Blackwell engine.")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--self-test", action="store_true", help="Run GPU-free mock + persistent daemon HTTP/SSE self-test")
    args = p.parse_args(argv)

    if args.self_test:
        return run_self_test()

    bin_defaults = {
        "final": str(REPO_ROOT / "build" / "run_q4sm120_final"),
        "capi": args.capi_lib,
        "q4sm120": str(REPO_ROOT / "build" / "run_q4sm120_final"),
        "real_opt": str(REPO_ROOT / "build" / "run_qwen4_real_opt"),
        "mock": "mock",
    }
    binary = args.binary or bin_defaults[args.backend]
    tok = TokenizerBridge(args.tokenizer, args.tokenizer_py, args.tokenizer_script, mock=(args.backend == "mock"))
    eng = EngineBackend(
        backend=args.backend,
        binary=binary,
        model_path=args.model,
        engram_path=args.engram,
        lock_file=None if args.no_lock else args.lock_file,
        tokenizer=tok,
        model_name=args.model_name,
        spec_mode=args.spec,
        prune_hq3=args.prune_hq3,
        prefill_mode=args.prefill_mode,
        engram_l1_mib=args.engram_l1_mib,
        mtp40_path=args.mtp40,
        persistent_daemon=(args.backend == "final" and not args.no_daemon),
        eos_id=args.eos_id,
        request_timeout_s=args.request_timeout_s,
        cancel_drain_timeout_s=args.cancel_drain_timeout_s,
        max_seq=args.max_seq,
        kv_mode=args.kv_mode,
        kv_format=args.kv_format,
        max_sessions=args.max_sessions,
        capi_lib_path=args.capi_lib,
    )

    if eng.backend == "capi":
        eng.start_capi()
        atexit.register(eng.stop_capi)
    elif eng.persistent_daemon:
        eng.start_daemon()
        atexit.register(eng.stop_daemon)

    if args.cli:
        try:
            return run_cli_chat(eng, args.system, args.max_tokens)
        finally:
            eng.stop_daemon()

    lifecycle = ServerLifecycle()
    srv = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            eng,
            cors_origin=args.cors_origin,
            lifecycle=lifecycle,
            max_body_bytes=args.max_body_bytes,
            max_tokens_cap=args.max_tokens_cap,
        ),
    )

    shutdown_once = threading.Event()

    def _trigger_graceful_shutdown(signum: int, _frame: Any) -> None:
        if shutdown_once.is_set():
            return
        shutdown_once.set()
        lifecycle.draining.set()
        sys.stderr.write(f"[q4sm120-server] Received signal {signum}; draining active requests and shutting down...\n")

        def _do_shutdown() -> None:
            lifecycle.wait_drained(timeout_s=30.0)
            srv.shutdown()

        threading.Thread(target=_do_shutdown, name="q4sm120-shutdown", daemon=True).start()

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, _trigger_graceful_shutdown)
            except (ValueError, OSError):
                pass

    print(
        f"[q4sm120-server] Listening on http://{args.host}:{args.port} "
        f"(backend={args.backend}, daemon={eng.persistent_daemon}, pid={eng.daemon_pid}, proto={eng.daemon_proto_version})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        lifecycle.draining.set()
        lifecycle.wait_drained(timeout_s=10.0)
    finally:
        srv.server_close()
        eng.stop_daemon()
    return 0


if __name__ == "__main__":
    sys.exit(main())
