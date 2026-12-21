#!/usr/bin/env python3
"""
check_repo_harness.py — Deterministic Repo Harness & Architectural Guardrails

Fast (<1s), CPU-only, zero-flakiness guardrail suite that turns prose rules from
AGENTS.md / ARCHITECTURE.md / docs/DECISIONS.md into executable checks with
exact file:line locations and actionable fix instructions.

Enforced guardrails:
  1. PROCESS_JARGON         — Ban milestone/sprint labels in filenames, source,
                              headers, scripts, and comments (shrinking ratchet
                              cap on untouched historical Stage 1-5 files).
  2. CMAKE_LINK_BOUNDARY    — Verify CMakeLists.txt core target `qwen4_sm120`
                              and `qwen4_add_pure_exe` never link cuBLAS/cuDNN/
                              CUTLASS/FlashInfer/ggml/torch, plus core source
                              include/symbol audit across include/ & kernels/.
  3. NO_EXIT_IN_CORE_LIB    — Static ban on exit()/_exit()/quick_exit()/abort()
                              in include/ and kernels/ (complements nm -u).
  4. PORTABILITY_HW_CONST   — Ban new hardcoded single-GPU SM/L2 constants in
                              include/ & kernels/ runtime code (must query via
                              qwen4::hw::query_sm_count / query_l2_bytes).
  5. CUDA_ERROR_PROPAGATION — Flag silent CUDA_CHECK(cudaMalloc...) and raw
                              unchecked CUDA runtime calls in include/ & kernels/
                              (shrinking ratchet cap on legacy files).
  6. DOC_SHIM_REPO_MAP_SYNC — Verify AGENTS.md, ARCHITECTURE.md, CLAUDE.md, and
                              docs/DECISIONS.md stay consistent, CLAUDE.md stays
                              a thin shim, and referenced repo paths / Markdown
                              links actually exist on disk.
  7. CONTEXT_HYGIENE        — Keep entrypoint docs crisp & low-token (line caps),
                              direct agents away from docs/archive/ by default,
                              and forbid stale links into docs/archive/<file>
                              from active governance docs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

CODE_EXTS = {".h", ".hpp", ".cuh", ".cu", ".cc", ".cpp", ".py", ".sh"}
CUDA_CPP_EXTS = {".h", ".hpp", ".cuh", ".cu", ".cc", ".cpp"}

# ---------------------------------------------------------------------------
# Shrinking Ratchet Caps for Untouched Historical Files
# Any NEW file has a strict cap of 0. Existing legacy files may NEVER exceed
# their recorded baseline; lower these counts as legacy cleanup lands.
# Run with --strict to report all remaining legacy debt.
# ---------------------------------------------------------------------------
LEGACY_JARGON_CAPS: Dict[str, int] = {
    "bench/bench_fusion.cu": 2,
    "bench/bench_moe_system.cu": 6,
    "bench/bench_q4sm120_decode_turbo.cu": 6,
    "include/qwen4_sm120/engram_async_opt.cuh": 2,
    "include/qwen4_sm120/fusion.cuh": 1,
    "include/qwen4_sm120/mtp_verify.cuh": 1,
    "include/qwen4_sm120/sequence.cuh": 3,
    "kernels/engram_async_opt.cu": 2,
    "kernels/fusion_kernels.cu": 2,
    "kernels/gdn_kernels.cu": 4,
    "kernels/moe_grouped.cu": 8,
    "kernels/mtp_verify.cu": 3,
    "kernels/q4sm120_decode_turbo.cuh": 1,
    "kernels/q4sm120_engine.cuh": 7,
    "kernels/q4sm120_hadamard_kernels.cu": 6,
    "kernels/q4sm120_hadamard_kernels.cuh": 9,
    "kernels/q4sm120_mtp.cu": 7,
    "kernels/q4sm120_mtp.cuh": 1,
    "kernels/qsa_kernels.cu": 3,
    "kernels/qwen4_engine.cu": 13,
    "kernels/qwen4_real_prefill_opt.cu": 2,
}

LEGACY_HW_CONST_CAPS: Dict[str, int] = {
    "kernels/fusion_kernels.cu": 2,
    "kernels/moe_grouped.cu": 1,
    "kernels/qwen4_engine.cu": 1,
}

LEGACY_CUDA_ERR_CAPS: Dict[str, int] = {
    "include/qwen4_sm120/fusion.cuh": 1,
    "kernels/engram_async_opt.cu": 3,
    "kernels/q4sm120_engine.cuh": 4,
    "kernels/q4sm120_hadamard_kernels.cu": 1,
    "kernels/q4sm120_mtp.cu": 2,
    "kernels/q4sm120_prefill_fp8.cu": 1,
    "kernels/qwen4_engine.cu": 4,
}

# Patterns compiled dynamically to avoid self-matching
_RX_PTX_PRED = re.compile(r"(\.reg\s+\.pred\b|@!?P[0-9]\b|mbarrier\.try_wait)")
_RX_JARGON_TEXT = re.compile(
    r"(?:\bWave[-_\s]*[0-9]+\b|\bPhase[-_\s]*[0-9]+\b|(?<![A-Za-z0-9_])P[0-9](?:[-/][0-9]+|\b))"
)
_RX_JARGON_FILENAME = re.compile(
    r"(?:(?:^|[_\-])(?:phase|wave)[_\-]?[0-9]+|(?:^|[_\-])p[0-9](?:[_\-\.]|$))",
    re.IGNORECASE,
)

_RX_FORBIDDEN_LIB = re.compile(
    r"\b(cublas|cublasLt|CUBLASLT_LIB|cudnn|cutlass|flashinfer|ggml|torch)\b",
    re.IGNORECASE,
)
_RX_FORBIDDEN_INC = re.compile(
    r'^\s*#\s*include\s*[<"]\s*(cublas|cudnn|cutlass|cute/|flashinfer|ggml|torch/)',
    re.IGNORECASE,
)
_RX_FORBIDDEN_SYM = re.compile(
    r"\b(cublasLt|cublasCreate|cublasGemm|cudnnCreate|cutlass::|flashinfer::|ggml_init)\b"
)

_RX_EXIT_CALL = re.compile(
    r"(?<![A-Za-z0-9_>.:])(?:std::)?(?:_?exit|quick_exit|_Exit|abort)\s*\("
)
_RX_HW_CONST = re.compile(
    r"(?:\b(?:kSmCount|kL2Bytes|kColdFlushBytes)\b"
    r"|\b36\s*\*\s*(?:sm|SM|block|cta|CTA|warp|WARP)\b"
    r"|\b32ULL?\s*\*\s*1024ULL?\s*\*\s*1024ULL?\b"
    r"|\b32\s*\*\s*1024\s*\*\s*1024\b)"
)
_RX_CUDA_CHECK_ALLOC = re.compile(
    r"\bCUDA_CHECK\s*\(\s*cuda(?:Malloc|MallocHost|MallocManaged|HostAlloc)\b"
)
_RX_RAW_CUDA_STMT = re.compile(
    r"^\s*cuda(?:Malloc|MallocHost|MallocManaged|HostAlloc|Memcpy|MemcpyAsync|"
    r"Memset|MemsetAsync|StreamSynchronize|DeviceSynchronize)\s*\("
)
_RX_BACKTICK = re.compile(r"`([^`\n]+)`")
_RX_MD_LINK = re.compile(r"\[[^\]]+\]\(([^)\s]+)\)")
_RX_ARCHIVE_FILE_REF = re.compile(r"docs/archive/[A-Za-z0-9_.\-/]+")


@dataclass
class Violation:
    rule: str
    path: str
    line: int
    what: str
    fix: str
    severity: str = "FAIL"  # FAIL or WARN


def _strip_c_comments_and_strings(text: str) -> List[str]:
    """Return per-line code with /* */ and // comments and string literals blanked."""
    out_lines: List[str] = []
    in_block = False
    for raw_line in text.splitlines():
        i = 0
        n = len(raw_line)
        buf: List[str] = []
        in_str = False
        str_ch = ""
        while i < n:
            if in_block:
                if raw_line[i : i + 2] == "*/":
                    in_block = False
                    i += 2
                else:
                    i += 1
                continue
            if in_str:
                if raw_line[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if raw_line[i] == str_ch:
                    in_str = False
                i += 1
                continue
            if raw_line[i : i + 2] == "/*":
                in_block = True
                i += 2
                continue
            if raw_line[i : i + 2] == "//":
                break
            if raw_line[i] in ('"', "'"):
                in_str = True
                str_ch = raw_line[i]
                buf.append(" ")
                i += 1
                continue
            buf.append(raw_line[i])
            i += 1
        out_lines.append("".join(buf))
    return out_lines


def _strip_c_comments_keep_strings(text: str) -> List[str]:
    """Return per-line code with /* */ and // comments removed (strings intact for #include)."""
    out_lines: List[str] = []
    in_block = False
    for raw_line in text.splitlines():
        s = raw_line
        if in_block:
            if "*/" in s:
                s = s.split("*/", 1)[1]
                in_block = False
            else:
                out_lines.append("")
                continue
        while "/*" in s:
            pre, rest = s.split("/*", 1)
            if "*/" in rest:
                s = pre + rest.split("*/", 1)[1]
            else:
                s = pre
                in_block = True
                break
        out_lines.append(s.split("//", 1)[0])
    return out_lines


def _iter_source_files(repo: Path, subdirs: Sequence[str], exts: set[str]) -> List[Path]:
    files: List[Path] = []
    for sub in subdirs:
        root = repo / sub
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if any(part in {"__pycache__", ".git", "build"} for part in p.parts):
                continue
            if p.suffix.lower() in exts:
                files.append(p)
    return files


# ---------------------------------------------------------------------------
# Check 1: Process-Jargon Ban (Filenames + Source/Headers/Scripts/Comments)
# ---------------------------------------------------------------------------
def check_process_jargon(repo: Path, strict: bool = False) -> Tuple[List[Violation], int]:
    violations: List[Violation] = []
    files = _iter_source_files(repo, ("include", "kernels", "scripts", "verify", "bench"), CODE_EXTS)

    for p in files:
        rel = p.relative_to(repo).as_posix()
        if rel == "scripts/check_repo_harness.py":
            continue

        # Filenames NEVER get a legacy allowlist
        if _RX_JARGON_FILENAME.search(p.name):
            violations.append(
                Violation(
                    rule="PROCESS_JARGON",
                    path=rel,
                    line=1,
                    what=f"Filename '{p.name}' contains process/milestone jargon.",
                    fix="Rename the file using a clean domain name (e.g. sampler, qsa_indexer, paged_kv).",
                )
            )

        hits: List[Tuple[int, str]] = []
        text = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if _RX_PTX_PRED.search(line):
                continue
            if _RX_JARGON_TEXT.search(line):
                hits.append((lineno, line.strip()[:100]))

        cap = 0 if strict else LEGACY_JARGON_CAPS.get(rel, 0)
        if len(hits) > cap:
            for lineno, snippet in hits[cap:]:
                violations.append(
                    Violation(
                        rule="PROCESS_JARGON",
                        path=rel,
                        line=lineno,
                        what=f"Process/sprint jargon found ({len(hits)} hits, allowed cap={cap}): {snippet}",
                        fix=(
                            "Replace process labels (Phase N / P0..P9 / Wave N) with domain-specific "
                            "descriptions (e.g. 'Prefill pass', 'Fused GDN decode', 'Speculative verify')."
                        ),
                    )
                )

    return violations, len(files)


# ---------------------------------------------------------------------------
# Check 2: Architecture Dependency & CMakeLists.txt Link Boundary
# ---------------------------------------------------------------------------
def _extract_cmake_block(lines: List[str], start_rx: re.Pattern[str]) -> List[Tuple[int, str]]:
    """Extract (start_line, block_text) for balanced-paren CMake commands matching start_rx."""
    blocks: List[Tuple[int, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        code = lines[i].split("#", 1)[0]
        if start_rx.search(code):
            start_ln = i + 1
            buf = [code]
            depth = code.count("(") - code.count(")")
            i += 1
            while i < n and depth > 0:
                c = lines[i].split("#", 1)[0]
                buf.append(c)
                depth += c.count("(") - c.count(")")
                i += 1
            blocks.append((start_ln, "\n".join(buf)))
        else:
            i += 1
    return blocks


def check_cmake_and_core_boundaries(repo: Path) -> Tuple[List[Violation], int]:
    violations: List[Violation] = []
    checked = 0

    cmake_path = repo / "CMakeLists.txt"
    if cmake_path.is_file():
        checked += 1
        lines = cmake_path.read_text(encoding="utf-8", errors="replace").splitlines()

        # 2a. target_link_libraries(qwen4_sm120|qwen4_sm120_capi ...) must NEVER link forbidden libs
        rx_tll_core = re.compile(r"\btarget_link_libraries\s*\(\s*qwen4_sm120(?:_capi)?\b")
        for start_ln, block in _extract_cmake_block(lines, rx_tll_core):
            m = _RX_FORBIDDEN_LIB.search(block)
            if m:
                violations.append(
                    Violation(
                        rule="CMAKE_LINK_BOUNDARY",
                        path="CMakeLists.txt",
                        line=start_ln,
                        what=f"Core library `qwen4_sm120`/`qwen4_sm120_capi` links forbidden third-party lib '{m.group(1)}'.",
                        fix=(
                            "Remove the third-party library from target_link_libraries(qwen4_sm120[_capi] ...). "
                            "Core libraries may link ONLY CUDA::cudart and Threads::Threads; isolate judges under QWEN4_BUILD_CUBLAS_JUDGES."
                        ),
                    )
                )

        # 2b. add_library(qwen4_sm120|qwen4_sm120_capi ...) must NEVER pull bench/ or verify/ sources
        rx_add_core = re.compile(r"\badd_library\s*\(\s*qwen4_sm120(?:_capi)?\b")
        for start_ln, block in _extract_cmake_block(lines, rx_add_core):
            if re.search(r"\b(?:bench|verify)/", block):
                violations.append(
                    Violation(
                        rule="CMAKE_LINK_BOUNDARY",
                        path="CMakeLists.txt",
                        line=start_ln,
                        what="Core library `qwen4_sm120` compiles source files from bench/ or verify/.",
                        fix="Move production sources into kernels/ or include/qwen4_sm120/ and keep bench/verify isolated.",
                    )
                )

        # 2c. function(qwen4_add_pure_exe ...) must NEVER link forbidden libs
        in_pure_fn = False
        pure_start = 0
        for idx, raw in enumerate(lines, 1):
            code = raw.split("#", 1)[0]
            if re.search(r"\bfunction\s*\(\s*qwen4_add_pure_exe\b", code):
                in_pure_fn = True
                pure_start = idx
                continue
            if in_pure_fn and re.search(r"\bendfunction\s*\(", code):
                in_pure_fn = False
                continue
            if in_pure_fn:
                m = _RX_FORBIDDEN_LIB.search(code)
                if m:
                    violations.append(
                        Violation(
                            rule="CMAKE_LINK_BOUNDARY",
                            path="CMakeLists.txt",
                            line=idx,
                            what=(
                                f"Pure executable helper `qwen4_add_pure_exe` (line {pure_start}) "
                                f"references forbidden lib '{m.group(1)}'."
                            ),
                            fix="Keep qwen4_add_pure_exe linked strictly to qwen4_sm120, CUDA::cudart, and Threads::Threads.",
                        )
                    )
    else:
        violations.append(
            Violation(
                rule="CMAKE_LINK_BOUNDARY",
                path="CMakeLists.txt",
                line=1,
                what="Missing CMakeLists.txt at repository root.",
                fix="Restore CMakeLists.txt defining the zero-cuBLAS `qwen4_sm120` target.",
            )
        )

    # 2d. Core source files (include/ & kernels/) must never include/call forbidden libs (incl. ggml/torch)
    core_files = _iter_source_files(repo, ("include", "kernels"), CUDA_CPP_EXTS)
    for p in core_files:
        checked += 1
        rel = p.relative_to(repo).as_posix()
        code_lines = _strip_c_comments_keep_strings(p.read_text(encoding="utf-8", errors="replace"))
        for lineno, code in enumerate(code_lines, 1):
            if _RX_FORBIDDEN_INC.search(code) or _RX_FORBIDDEN_SYM.search(code):
                violations.append(
                    Violation(
                        rule="CMAKE_LINK_BOUNDARY",
                        path=rel,
                        line=lineno,
                        what=f"Forbidden third-party kernel library reference in core runtime: {code.strip()[:100]}",
                        fix=(
                            "Remove cuBLAS/cuDNN/CUTLASS/FlashInfer/ggml/torch includes or symbols from "
                            "include/ and kernels/; keep reference judges strictly inside bench/ or verify/."
                        ),
                    )
                )

    return violations, checked


# ---------------------------------------------------------------------------
# Check 3: Zero exit() / abort() in Core Headers & Kernels
# ---------------------------------------------------------------------------
def check_no_exit_in_core(repo: Path) -> Tuple[List[Violation], int]:
    violations: List[Violation] = []
    files = _iter_source_files(repo, ("include", "kernels"), CUDA_CPP_EXTS)
    for p in files:
        rel = p.relative_to(repo).as_posix()
        code_lines = _strip_c_comments_and_strings(p.read_text(encoding="utf-8", errors="replace"))
        for lineno, code in enumerate(code_lines, 1):
            if _RX_EXIT_CALL.search(code):
                violations.append(
                    Violation(
                        rule="NO_EXIT_IN_CORE_LIB",
                        path=rel,
                        line=lineno,
                        what=f"Process-terminating exit()/abort() call in core library header/kernel: {code.strip()[:100]}",
                        fix=(
                            "Never call exit()/_exit()/quick_exit()/abort() inside include/ or kernels/. "
                            "Return cudaError_t or a status code using CUDA_RETURN_IF_ERROR / CUDA_TRY_CLEANUP."
                        ),
                    )
                )
    return violations, len(files)


# ---------------------------------------------------------------------------
# Check 4: Hardware Portability (No New Hardcoded 36 SM / 32 MiB L2)
# ---------------------------------------------------------------------------
def check_hardware_portability(repo: Path, strict: bool = False) -> Tuple[List[Violation], int]:
    violations: List[Violation] = []
    files = _iter_source_files(repo, ("include", "kernels"), CUDA_CPP_EXTS)
    for p in files:
        rel = p.relative_to(repo).as_posix()
        code_lines = _strip_c_comments_and_strings(p.read_text(encoding="utf-8", errors="replace"))
        hits: List[Tuple[int, str]] = []
        for lineno, code in enumerate(code_lines, 1):
            # common.cuh intentionally declares hw::kSmCount & hw::kL2Bytes reference ceilings
            # (and uses kL2Bytes strictly as fallback when cudaDevAttrL2CacheSize <= 0).
            if rel == "include/qwen4_sm120/common.cuh":
                if re.search(r"\bconstexpr\b.*\b(?:kSmCount|kL2Bytes)\b", code):
                    continue
                if "l2_int > 0" in code and "kL2Bytes" in code:
                    continue
            if _RX_HW_CONST.search(code):
                hits.append((lineno, code.strip()[:100]))

        cap = 0 if strict else LEGACY_HW_CONST_CAPS.get(rel, 0)
        if len(hits) > cap:
            for lineno, snippet in hits[cap:]:
                violations.append(
                    Violation(
                        rule="PORTABILITY_HW_CONST",
                        path=rel,
                        line=lineno,
                        what=f"Hardcoded single-GPU SM/L2 constant ({len(hits)} hits, cap={cap}): {snippet}",
                        fix=(
                            "Query GPU properties at runtime using qwen4::hw::query_sm_count(), "
                            "qwen4::hw::query_l2_bytes(), or qwen4::hw::query_device_info() from "
                            "include/qwen4_sm120/common.cuh."
                        ),
                    )
                )
    return violations, len(files)


# ---------------------------------------------------------------------------
# Check 5: CUDA Error Propagation Anti-Patterns in Core Runtime
# ---------------------------------------------------------------------------
def check_cuda_error_propagation(repo: Path, strict: bool = False) -> Tuple[List[Violation], int]:
    violations: List[Violation] = []
    files = _iter_source_files(repo, ("include", "kernels"), CUDA_CPP_EXTS)
    for p in files:
        rel = p.relative_to(repo).as_posix()
        code_lines = _strip_c_comments_and_strings(p.read_text(encoding="utf-8", errors="replace"))
        hits: List[Tuple[int, str, str]] = []
        for lineno, code in enumerate(code_lines, 1):
            if _RX_CUDA_CHECK_ALLOC.search(code):
                hits.append(
                    (
                        lineno,
                        f"CUDA_CHECK swallows allocation failure (risk of nullptr+offset): {code.strip()[:100]}",
                        "Replace CUDA_CHECK(cudaMalloc...) with CUDA_RETURN_IF_ERROR(...) or CUDA_TRY_CLEANUP(..., cleanup).",
                    )
                )
            elif _RX_RAW_CUDA_STMT.search(code):
                hits.append(
                    (
                        lineno,
                        f"Unchecked CUDA runtime API call ignores cudaError_t return: {code.strip()[:100]}",
                        "Wrap the CUDA call in CUDA_RETURN_IF_ERROR(...) or check its returned cudaError_t explicitly.",
                    )
                )

        cap = 0 if strict else LEGACY_CUDA_ERR_CAPS.get(rel, 0)
        if len(hits) > cap:
            for lineno, what, fix in hits[cap:]:
                violations.append(
                    Violation(
                        rule="CUDA_ERROR_PROPAGATION",
                        path=rel,
                        line=lineno,
                        what=f"{what} ({len(hits)} hits, cap={cap})",
                        fix=fix,
                    )
                )
    return violations, len(files)


# ---------------------------------------------------------------------------
# Check 6: Repo Map & Cross-Tool Shim Consistency
# ---------------------------------------------------------------------------
def _extract_repo_path_refs(md_text: str) -> List[Tuple[int, str]]:
    """Extract backticked repo-relative file paths outside planned-paths blocks and fenced code."""
    refs: List[Tuple[int, str]] = []
    in_fence = False
    in_planned = False
    valid_prefixes = (
        "include/",
        "kernels/",
        "bench/",
        "verify/",
        "scripts/",
        "docs/",
        "skills/",
        ".github/",
    )
    root_docs = {
        "AGENTS.md",
        "ARCHITECTURE.md",
        "CLAUDE.md",
        "HANDOFF.md",
        "LEARNING_TREE.md",
        "CONTRIBUTING.md",
        "CMakeLists.txt",
        "env.sh",
        "README.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
    }

    for lineno, line in enumerate(md_text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if "<!-- planned-paths:start -->" in line:
            in_planned = True
            continue
        if "<!-- planned-paths:end -->" in line:
            in_planned = False
            continue
        if in_fence or in_planned:
            continue

        for m in _RX_BACKTICK.finditer(line):
            token = m.group(1).strip()
            if not token or " " in token or "*" in token or "<" in token or "$" in token or "{" in token:
                continue
            if token.endswith("/"):
                continue
            # Strip trailing :line or #anchor if present
            candidate = token.split("#", 1)[0].split(":", 1)[0]
            if candidate in root_docs or candidate.startswith(valid_prefixes):
                refs.append((lineno, candidate))
    return refs


def check_doc_shim_and_repo_map(repo: Path) -> Tuple[List[Violation], int]:
    violations: List[Violation] = []
    checked = 0

    required_docs = (
        "AGENTS.md",
        "ARCHITECTURE.md",
        "CLAUDE.md",
        "docs/DECISIONS.md",
        "HANDOFF.md",
        "LEARNING_TREE.md",
        "CONTRIBUTING.md",
    )
    for rel in required_docs:
        checked += 1
        if not (repo / rel).is_file():
            violations.append(
                Violation(
                    rule="DOC_SHIM_REPO_MAP_SYNC",
                    path=rel,
                    line=1,
                    what=f"Required governance/architecture document missing: {rel}",
                    fix=f"Create or restore {rel} so all tools share one consistent source of truth.",
                )
            )

    claude_p = repo / "CLAUDE.md"
    if claude_p.is_file():
        claude_text = claude_p.read_text(encoding="utf-8", errors="replace")
        non_empty = [ln for ln in claude_text.splitlines() if ln.strip()]
        if len(non_empty) > 60:
            violations.append(
                Violation(
                    rule="DOC_SHIM_REPO_MAP_SYNC",
                    path="CLAUDE.md",
                    line=1,
                    what=f"CLAUDE.md has {len(non_empty)} non-empty lines (>60); shim is drifting into duplicated prose.",
                    fix="Keep CLAUDE.md a thin shim (<=60 non-empty lines) pointing to AGENTS.md, ARCHITECTURE.md, and docs/DECISIONS.md.",
                )
            )
        for req_ref in (
            "AGENTS.md",
            "ARCHITECTURE.md",
            "docs/DECISIONS.md",
            "scripts/check_repo_harness.py",
            "scripts/lint_all.sh",
        ):
            if req_ref not in claude_text:
                violations.append(
                    Violation(
                        rule="DOC_SHIM_REPO_MAP_SYNC",
                        path="CLAUDE.md",
                        line=1,
                        what=f"CLAUDE.md shim does not reference `{req_ref}`.",
                        fix=f"Add a pointer to `{req_ref}` in CLAUDE.md so cross-tool agents follow one source of truth.",
                    )
                )

    agents_p = repo / "AGENTS.md"
    if agents_p.is_file():
        agents_text = agents_p.read_text(encoding="utf-8", errors="replace")
        for req_ref in (
            "ARCHITECTURE.md",
            "docs/DECISIONS.md",
            "LEARNING_TREE.md",
            "scripts/check_repo_harness.py",
            "scripts/lint_all.sh",
        ):
            if req_ref not in agents_text:
                violations.append(
                    Violation(
                        rule="DOC_SHIM_REPO_MAP_SYNC",
                        path="AGENTS.md",
                        line=1,
                        what=f"AGENTS.md is missing required harness reference `{req_ref}`.",
                        fix=f"Link `{req_ref}` in AGENTS.md so agents discover the repo map and deterministic checks.",
                    )
                )

    # Verify all referenced paths and relative Markdown links in governance docs actually exist
    for doc_rel in ("AGENTS.md", "CLAUDE.md", "ARCHITECTURE.md", "docs/DECISIONS.md"):
        doc_p = repo / doc_rel
        if not doc_p.is_file():
            continue
        doc_text = doc_p.read_text(encoding="utf-8", errors="replace")
        if doc_rel != "docs/DECISIONS.md":
            refs = _extract_repo_path_refs(doc_text)
            for lineno, ref_path in refs:
                checked += 1
                if not (repo / ref_path).exists():
                    violations.append(
                        Violation(
                            rule="DOC_SHIM_REPO_MAP_SYNC",
                            path=doc_rel,
                            line=lineno,
                            what=f"Referenced repo path `{ref_path}` does not exist on disk.",
                            fix=(
                                f"Update or remove `{ref_path}` in {doc_rel} (or move upcoming modules into the "
                                "`<!-- planned-paths:start -->` section until landed)."
                            ),
                        )
                    )
        # Check relative Markdown links [label](target)
        for lineno, line in enumerate(doc_text.splitlines(), 1):
            for m in _RX_MD_LINK.finditer(line):
                target = m.group(1).strip()
                if (
                    target.startswith(("http://", "https://", "mailto:", "#"))
                    or "<" in target
                    or "$" in target
                ):
                    continue
                target_path = target.split("#", 1)[0]
                if not target_path:
                    continue
                checked += 1
                resolved = (doc_p.parent / target_path).resolve()
                if not resolved.exists():
                    violations.append(
                        Violation(
                            rule="DOC_SHIM_REPO_MAP_SYNC",
                            path=doc_rel,
                            line=lineno,
                            what=f"Broken relative Markdown link `({target})` (target does not exist).",
                            fix=f"Update or remove the broken link `({target})` in {doc_rel} after file moves/pruning.",
                        )
                    )

    return violations, checked


# ---------------------------------------------------------------------------
# Check 7: Context Hygiene (Lean Entrypoint Docs & Archive Isolation)
# ---------------------------------------------------------------------------
def check_context_hygiene(repo: Path) -> Tuple[List[Violation], int]:
    violations: List[Violation] = []
    checked = 0

    line_budgets = (
        ("CLAUDE.md", 60),
        ("AGENTS.md", 120),
        ("ARCHITECTURE.md", 150),
        ("docs/DECISIONS.md", 140),
    )
    for rel, max_lines in line_budgets:
        p = repo / rel
        if not p.is_file():
            continue
        checked += 1
        text = p.read_text(encoding="utf-8", errors="replace")
        non_empty = [ln for ln in text.splitlines() if ln.strip()]
        if len(non_empty) > max_lines:
            violations.append(
                Violation(
                    rule="CONTEXT_HYGIENE",
                    path=rel,
                    line=1,
                    what=f"{rel} has {len(non_empty)} non-empty lines (budget <= {max_lines}); context bloat risk.",
                    fix=f"Prune stale historical prose from {rel} or move archaeological details into docs/archive/.",
                )
            )

    # AGENTS.md and CLAUDE.md must explicitly warn agents not to load docs/archive/ by default
    for rel in ("AGENTS.md", "CLAUDE.md"):
        p = repo / rel
        if not p.is_file():
            continue
        checked += 1
        text = p.read_text(encoding="utf-8", errors="replace")
        if "docs/archive/" not in text:
            violations.append(
                Violation(
                    rule="CONTEXT_HYGIENE",
                    path=rel,
                    line=1,
                    what=f"{rel} does not direct agents to skip `docs/archive/` by default.",
                    fix=f"Add a one-line context-hygiene rule in {rel} telling agents not to read `docs/archive/` by default.",
                )
            )

    # Active entrypoint docs must never link specific archived files (keeps archive out of hot context)
    for rel in ("AGENTS.md", "CLAUDE.md", "ARCHITECTURE.md"):
        p = repo / rel
        if not p.is_file():
            continue
        checked += 1
        for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            m = _RX_ARCHIVE_FILE_REF.search(line)
            if m:
                violations.append(
                    Violation(
                        rule="CONTEXT_HYGIENE",
                        path=rel,
                        line=lineno,
                        what=f"Active entrypoint doc links archived file `{m.group(0)}`.",
                        fix=f"Remove direct link to `{m.group(0)}` from {rel}; reference current truth or the directory `docs/archive/` only.",
                    )
                )

    return violations, checked


# ---------------------------------------------------------------------------
# Runner & Built-In Self-Test
# ---------------------------------------------------------------------------
def run_all_checks(repo: Path, strict: bool = False) -> Tuple[bool, Dict[str, object]]:
    checks = [
        ("PROCESS_JARGON", lambda: check_process_jargon(repo, strict=strict)),
        ("CMAKE_LINK_BOUNDARY", lambda: check_cmake_and_core_boundaries(repo)),
        ("NO_EXIT_IN_CORE_LIB", lambda: check_no_exit_in_core(repo)),
        ("PORTABILITY_HW_CONST", lambda: check_hardware_portability(repo, strict=strict)),
        ("CUDA_ERROR_PROPAGATION", lambda: check_cuda_error_propagation(repo, strict=strict)),
        ("DOC_SHIM_REPO_MAP_SYNC", lambda: check_doc_shim_and_repo_map(repo)),
        ("CONTEXT_HYGIENE", lambda: check_context_hygiene(repo)),
    ]
    all_violations: List[Violation] = []
    stats: Dict[str, Dict[str, int]] = {}
    for name, fn in checks:
        viols, count = fn()
        all_violations.extend(viols)
        stats[name] = {"checked": count, "violations": len(viols)}

    ok = len(all_violations) == 0
    return ok, {
        "repo_root": repo.as_posix(),
        "strict": strict,
        "ok": ok,
        "stats": stats,
        "violations": [asdict(v) for v in all_violations],
    }


def _make_clean_fixture_repo(root: Path) -> None:
    (root / "include" / "qwen4_sm120").mkdir(parents=True)
    (root / "kernels").mkdir(parents=True)
    (root / "scripts").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)

    (root / "CMakeLists.txt").write_text(
        "add_library(qwen4_sm120 STATIC kernels/sample.cu)\n"
        "target_link_libraries(qwen4_sm120 PUBLIC CUDA::cudart Threads::Threads)\n"
        "function(qwen4_add_pure_exe TARGET_NAME SRC)\n"
        "  target_link_libraries(${TARGET_NAME} PRIVATE qwen4_sm120 CUDA::cudart Threads::Threads)\n"
        "endfunction()\n",
        encoding="utf-8",
    )
    (root / "include" / "qwen4_sm120" / "common.cuh").write_text(
        "#pragma once\n"
        "namespace qwen4 { namespace hw {\n"
        "constexpr int kSmCount = 36;\n"
        "constexpr unsigned long long kL2Bytes = 32ULL * 1024ULL * 1024ULL;\n"
        "inline unsigned long long fb(int l2_int) { return (l2_int > 0) ? l2_int : kL2Bytes; }\n"
        "} }\n",
        encoding="utf-8",
    )
    (root / "kernels" / "sample.cu").write_text(
        "// Clean domain kernel using PTX predicate register\n"
        "__device__ void ok() {\n"
        '  asm volatile(".reg .pred P1; @!P1 bra.uni DONE; DONE:");\n'
        "}\n"
        "int alloc_ok(void** p) { return CUDA_RETURN_IF_ERROR(cudaMalloc(p, 64)); }\n",
        encoding="utf-8",
    )
    (root / "scripts" / "check_repo_harness.py").write_text("# stub\n", encoding="utf-8")
    (root / "scripts" / "lint_all.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (root / "AGENTS.md").write_text(
        "See `ARCHITECTURE.md`, `docs/DECISIONS.md`, `LEARNING_TREE.md`, "
        "`scripts/check_repo_harness.py`, `scripts/lint_all.sh`.\n"
        "Skip `docs/archive/` by default.\n",
        encoding="utf-8",
    )
    (root / "ARCHITECTURE.md").write_text(
        "Core: `include/qwen4_sm120/common.cuh` and `kernels/sample.cu`.\n"
        "<!-- planned-paths:start -->\n"
        "Future: `kernels/future_module.cu`\n"
        "<!-- planned-paths:end -->\n",
        encoding="utf-8",
    )
    (root / "CLAUDE.md").write_text(
        "Read `AGENTS.md`, `ARCHITECTURE.md`, `docs/DECISIONS.md`.\n"
        "Skip `docs/archive/` by default.\n"
        "Run `scripts/check_repo_harness.py` and `scripts/lint_all.sh`.\n",
        encoding="utf-8",
    )
    (root / "docs" / "DECISIONS.md").write_text("# Decisions\n", encoding="utf-8")
    (root / "HANDOFF.md").write_text("# Handoff\n", encoding="utf-8")
    (root / "LEARNING_TREE.md").write_text("# Tree\n", encoding="utf-8")
    (root / "CONTRIBUTING.md").write_text("# Contributing\n", encoding="utf-8")


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_clean_fixture_repo(root)

        ok, report = run_all_checks(root, strict=True)
        assert ok, f"Clean fixture repo unexpectedly failed: {report['violations']}"

        # Inject one violation for every single rule and confirm all 6 rules fire with Fix hints
        (root / "kernels" / "bad_p1_wave2.cu").write_text(
            "// " + "Wave " + "1 " + "P0" + "-1 milestone hack\n"
            "#include <cublasLt.h>\n"
            "void bad(void** p) {\n"
            "  int sm = qwen4::hw::kSmCount;\n"
            "  CUDA_CHECK(cudaMalloc(p, 128));\n"
            "  if (!*p) std::exit(1);\n"
            "}\n",
            encoding="utf-8",
        )
        (root / "CMakeLists.txt").write_text(
            "add_library(qwen4_sm120 STATIC kernels/sample.cu bench/leak.cu)\n"
            "target_link_libraries(qwen4_sm120 PUBLIC CUDA::cudart ${CUBLASLT_LIB})\n",
            encoding="utf-8",
        )
        (root / "ARCHITECTURE.md").write_text(
            "Broken ref: `kernels/does_not_exist.cu`\n"
            "Archived leak: `docs/archive/old_report.md`\n",
            encoding="utf-8",
        )

        ok_bad, report_bad = run_all_checks(root, strict=True)
        assert not ok_bad, "Dirty fixture repo unexpectedly passed"
        rules_hit = {v["rule"] for v in report_bad["violations"]}
        expected_rules = {
            "PROCESS_JARGON",
            "CMAKE_LINK_BOUNDARY",
            "NO_EXIT_IN_CORE_LIB",
            "PORTABILITY_HW_CONST",
            "CUDA_ERROR_PROPAGATION",
            "DOC_SHIM_REPO_MAP_SYNC",
            "CONTEXT_HYGIENE",
        }
        missing = expected_rules - rules_hit
        assert not missing, f"Self-test missed expected rules: {missing}; got {rules_hit}"
        for v in report_bad["violations"]:
            assert v["fix"] and v["path"] and v["line"] >= 1, f"Missing actionable hint in {v}"

    print("[PASS] check_repo_harness.py --self-test (clean=PASS, all 7 guardrail rules=CAUGHT with Fix hints)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic Repo Harness & Architectural Guardrails")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--strict", action="store_true", help="Report ratcheted legacy debt as failures too")
    ap.add_argument("--json", action="store_true", help="Output machine-readable JSON report")
    ap.add_argument("--self-test", action="store_true", help="Run built-in fixture unit self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    ok, report = run_all_checks(args.repo_root.resolve(), strict=args.strict)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if ok else 1

    stats = report["stats"]
    print("================================================================")
    print(" qwen4-sm120 Deterministic Repo Harness")
    print(f" Repo: {report['repo_root']} (strict={args.strict})")
    print("================================================================")
    for rule_name, st in stats.items():
        status = "PASS" if st["violations"] == 0 else "FAIL"
        print(f"[{status}] {rule_name:<24} (checked={st['checked']}, violations={st['violations']})")

    if not ok:
        print("")
        for v in report["violations"]:
            print(f"[FAIL] {v['rule']} | {v['path']}:{v['line']}")
            print(f"       What: {v['what']}")
            print(f"       Fix:  {v['fix']}")
        print("")
        print(f"REPO_HARNESS_FAIL ({len(report['violations'])} violation(s))")
        return 1

    print("")
    print("REPO_HARNESS_PASS (0 violations across all 7 architectural guardrails)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
