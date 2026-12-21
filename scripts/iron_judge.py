#!/usr/bin/env python3
"""
iron_judge.py — Hardware-Agnostic Mechanical Hard-Invariant Gate & ABBA Noise Judge

Zero-external-dependency Python 3.10+ CLI that locks down mechanical GPU kernel
hard invariants while keeping all architectural/microarchitectural judgment with the AI:

  - Hard Invariants (binary PASS/FAIL):
      1. Judge tamper protection (SHA-256 manifest + git diff check)
      2. Optional container/WSL2 OOM cgroup check (init.scope oom_kill == 0)
      3. Build + `ptxas -v` audit (0 B stack frame, 0 B spill stores, 0 B spill loads)
      4. SASS spill audit (LDL == 0, STL == 0)
      5. Forbidden-library & stream-escape audit (`nm`, `readelf`, `ldd`, static source scan)
      6. Adversarial test execution under optional `flock` GPU lock
      7. Counterbalanced ABBA Cold-L2 paired timing with Wilcoxon signed-rank + MAD SNR
         noise rejection (mandatory for < 5% speedup claims)

Subcommands:
  verify          Run all requested hard-invariant gates and emit immutable Evaluation JSON
  ab              Run or analyze counterbalanced ABBA paired timing (< 5% noise rejection)
  audit-ptxas     Parse a `ptxas -v` build log and enforce 0 stack / 0 spill
  audit-symbols   Audit compiled binaries/libs and kernel sources for forbidden libs / stream escapes
  lock-manifest   Generate SHA-256 manifest JSON for protected judge/verifier files
  check-manifest  Verify protected judge/verifier files match their SHA-256 manifest
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_FORBIDDEN_LIBS = ["cublas", "cudnn", "cutlass", "flashinfer"]

_RE_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_RE_STACK = re.compile(
    r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
)
_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_BAR = re.compile(r"(\d+)\s+barriers?")
_RE_SMEM = re.compile(r"(\d+)\s+bytes smem")
_RE_STREAM_CREATE = re.compile(
    r"\bcudaStreamCreate(?:WithFlags|WithPriority)?\s*\("
)


# ---------------------------------------------------------------------------
# Helpers: Hashing, Git, OOM, Subprocess + Optional flock
# ---------------------------------------------------------------------------
def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head_short(cwd: Optional[str] = None) -> Optional[str]:
    if not shutil.which("git"):
        return None
    try:
        p = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        return p.stdout.strip() if p.returncode == 0 and p.stdout.strip() else None
    except OSError:
        return None


def _wrap_shell_cmd(cmd_str: str, lock_file: Optional[str]) -> List[str]:
    if os.name == "nt":
        return ["cmd", "/c", cmd_str]
    bash = shutil.which("bash") or "/bin/sh"
    if lock_file and shutil.which("flock"):
        return ["flock", lock_file, bash, "-lc", cmd_str]
    return [bash, "-lc", cmd_str]


def _run_cmd(cmd_str: str, lock_file: Optional[str] = None, cwd: Optional[str] = None) -> subprocess.CompletedProcess[str]:
    argv = _wrap_shell_cmd(cmd_str, lock_file)
    return subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)


def check_cgroup_oom() -> Dict[str, Any]:
    path = Path("/sys/fs/cgroup/init.scope/memory.events")
    if not path.is_file():
        return {"checked": False, "pass": True, "oom_kill": None, "note": "cgroup file not present"}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"checked": False, "pass": True, "oom_kill": None, "note": str(exc)}
    oom_kill = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "oom_kill":
            try:
                oom_kill = int(parts[1])
            except ValueError:
                oom_kill = -1
    return {"checked": True, "pass": oom_kill == 0, "oom_kill": oom_kill}


# ---------------------------------------------------------------------------
# Gate 1: Manifest & Git Tamper Verification
# ---------------------------------------------------------------------------
def build_manifest(paths: Sequence[str]) -> Dict[str, Any]:
    files: Dict[str, str] = {}
    missing: List[str] = []
    for raw in paths:
        p = Path(raw)
        if not p.is_file():
            missing.append(raw)
        else:
            files[str(p)] = _sha256_file(p)
    if missing:
        raise FileNotFoundError(f"Cannot lock manifest; missing file(s): {missing}")
    return {"schema_version": "1.0", "created_at": _utc_now(), "files": files}


def verify_manifest(manifest_path: str) -> Dict[str, Any]:
    mp = Path(manifest_path)
    if not mp.is_file():
        return {"pass": False, "error": f"Manifest not found: {manifest_path}", "mismatches": []}
    data = json.loads(mp.read_text(encoding="utf-8"))
    files = data.get("files", {})
    mismatches: List[Dict[str, Any]] = []
    for fpath, expected in files.items():
        p = Path(fpath)
        if not p.is_file():
            mismatches.append({"file": fpath, "reason": "missing"})
            continue
        actual = _sha256_file(p)
        if actual != expected:
            mismatches.append({"file": fpath, "reason": "sha256_mismatch", "expected": expected, "actual": actual})
    return {"pass": len(mismatches) == 0, "checked_files": len(files), "mismatches": mismatches}


def check_git_tamper(protected_paths: Sequence[str], cwd: Optional[str] = None) -> Dict[str, Any]:
    if not protected_paths:
        return {"checked": False, "pass": True, "modified": []}
    if not shutil.which("git"):
        return {"checked": False, "pass": True, "modified": [], "note": "git not available"}
    probe = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        return {"checked": False, "pass": True, "modified": [], "note": "not a git work tree"}
    res = subprocess.run(
        ["git", "status", "--porcelain", "--", *protected_paths],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    modified = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    return {"checked": True, "pass": len(modified) == 0, "modified": modified}


# ---------------------------------------------------------------------------
# Gate 2: ptxas -v 0-Stack / 0-Spill Audit
# ---------------------------------------------------------------------------
def _demangle(sym: str) -> str:
    cppfilt = shutil.which("c++filt")
    if not cppfilt or not sym.startswith("_Z"):
        return sym
    try:
        out = subprocess.run([cppfilt, sym], capture_output=True, text=True, check=False).stdout.strip()
        return out or sym
    except OSError:
        return sym


def parse_ptxas_log(
    log_text: str,
    require_arch: Optional[str] = None,
    ignore_regex: Optional[str] = None,
) -> Dict[str, Any]:
    kernels: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None

    for line in log_text.splitlines():
        m_e = _RE_ENTRY.search(line)
        if m_e:
            if cur is not None:
                kernels.append(cur)
            sym = m_e.group(1)
            cur = {
                "symbol": sym,
                "demangled": _demangle(sym),
                "arch": m_e.group(2),
                "regs": None,
                "smem_bytes": 0,
                "barriers": 0,
                "stack_bytes": None,
                "spill_stores": None,
                "spill_loads": None,
            }
            continue
        if cur is None:
            continue
        m_s = _RE_STACK.search(line)
        if m_s:
            cur["stack_bytes"] = int(m_s.group(1))
            cur["spill_stores"] = int(m_s.group(2))
            cur["spill_loads"] = int(m_s.group(3))
            continue
        if "ptxas info" in line and "bytes gmem" not in line:
            m_r = _RE_REGS.search(line)
            if m_r:
                cur["regs"] = int(m_r.group(1))
            m_b = _RE_BAR.search(line)
            if m_b:
                cur["barriers"] = int(m_b.group(1))
            m_sm = _RE_SMEM.search(line)
            if m_sm:
                cur["smem_bytes"] = int(m_sm.group(1))
    if cur is not None:
        kernels.append(cur)

    ig_rx = re.compile(ignore_regex) if ignore_regex else None
    violations: List[Dict[str, Any]] = []
    checked: List[Dict[str, Any]] = []
    for k in kernels:
        if ig_rx and (ig_rx.search(k["symbol"]) or ig_rx.search(k["demangled"])):
            continue
        st = k["stack_bytes"]
        sp_st = k["spill_stores"]
        sp_ld = k["spill_loads"]
        arch_ok = (require_arch is None) or (k["arch"] == require_arch)
        spill_ok = (st == 0 and sp_st == 0 and sp_ld == 0)
        k["pass"] = bool(arch_ok and spill_ok)
        checked.append(k)
        if not k["pass"]:
            violations.append(
                {
                    "symbol": k["symbol"],
                    "arch": k["arch"],
                    "expected_arch": require_arch,
                    "stack_bytes": st,
                    "spill_stores": sp_st,
                    "spill_loads": sp_ld,
                }
            )

    return {
        "pass": len(checked) > 0 and len(violations) == 0,
        "kernel_count": len(checked),
        "violations": violations,
        "kernels": checked,
    }


# ---------------------------------------------------------------------------
# Gate 3: Forbidden-Library & Stream-Escape Symbol / Source Audit
# ---------------------------------------------------------------------------
def audit_symbols_and_sources(
    libs: Sequence[str] = (),
    bins: Sequence[str] = (),
    srcs: Sequence[str] = (),
    forbidden_libs: Sequence[str] = DEFAULT_FORBIDDEN_LIBS,
    allow_stream_create: bool = False,
) -> Dict[str, Any]:
    pat = re.compile("|".join(re.escape(x) for x in forbidden_libs if x), re.IGNORECASE)
    inc_pat = re.compile(
        r'^\s*#\s*include\s*[<"].*(' + "|".join(re.escape(x) for x in forbidden_libs if x) + r').*[>"]',
        re.IGNORECASE,
    )

    binary_hits: List[Dict[str, str]] = []
    source_hits: List[Dict[str, Any]] = []
    stream_hits: List[Dict[str, Any]] = []
    tools_used: List[str] = []

    nm_bin = shutil.which("nm")
    readelf_bin = shutil.which("readelf")
    ldd_bin = shutil.which("ldd")

    for lib in libs:
        if not os.path.exists(lib):
            binary_hits.append({"target": lib, "tool": "fs", "hit": "missing_file"})
            continue
        if nm_bin:
            tools_used.append("nm")
            p = subprocess.run([nm_bin, lib], capture_output=True, text=True, check=False)
            for ln in p.stdout.splitlines():
                if pat.search(ln):
                    binary_hits.append({"target": lib, "tool": "nm", "hit": ln.strip()})
        if readelf_bin:
            tools_used.append("readelf")
            p = subprocess.run([readelf_bin, "-Ws", lib], capture_output=True, text=True, check=False)
            for ln in p.stdout.splitlines():
                if pat.search(ln):
                    binary_hits.append({"target": lib, "tool": "readelf", "hit": ln.strip()})

    for b in bins:
        if not os.path.exists(b):
            binary_hits.append({"target": b, "tool": "fs", "hit": "missing_file"})
            continue
        if ldd_bin:
            tools_used.append("ldd")
            p = subprocess.run([ldd_bin, b], capture_output=True, text=True, check=False)
            for ln in p.stdout.splitlines():
                if pat.search(ln):
                    binary_hits.append({"target": b, "tool": "ldd", "hit": ln.strip()})

    for s in srcs:
        sp = Path(s)
        if not sp.is_file():
            source_hits.append({"file": s, "line": 0, "hit": "missing_file"})
            continue
        text = sp.read_text(encoding="utf-8", errors="replace")
        in_block_comment = False
        for lineno, raw_line in enumerate(text.splitlines(), 1):
            line = raw_line
            if in_block_comment:
                if "*/" in line:
                    line = line.split("*/", 1)[1]
                    in_block_comment = False
                else:
                    continue
            while "/*" in line:
                before, after = line.split("/*", 1)
                if "*/" in after:
                    line = before + after.split("*/", 1)[1]
                else:
                    line = before
                    in_block_comment = True
                    break
            code = line.split("//", 1)[0]
            if inc_pat.search(code):
                source_hits.append({"file": s, "line": lineno, "hit": raw_line.strip()})
            if not allow_stream_create and _RE_STREAM_CREATE.search(code):
                stream_hits.append({"file": s, "line": lineno, "hit": raw_line.strip()})

    return {
        "pass": (len(binary_hits) == 0 and len(source_hits) == 0 and len(stream_hits) == 0),
        "forbidden_libs": list(forbidden_libs),
        "tools_used": sorted(set(tools_used)),
        "binary_hits": binary_hits[:25],
        "source_include_hits": source_hits[:25],
        "unauthorized_stream_creates": stream_hits[:25],
    }


def audit_sass_json_spills(sass_json_path: str) -> Dict[str, Any]:
    data = json.loads(Path(sass_json_path).read_text(encoding="utf-8"))
    # Support both `whitebox_diff.py sass` and `whitebox_diff.py diff` JSON formats
    sass_obj = data.get("ours", {}).get("sass") if "ours" in data else data
    if not sass_obj:
        return {"pass": False, "error": f"No SASS object found in {sass_json_path}"}
    counts = sass_obj.get("counts", {})
    ldl = int(counts.get("ldl", 0) or 0)
    stl = int(counts.get("stl", 0) or 0)
    spill = int(counts.get("spill", ldl + stl) or 0)
    return {"pass": (ldl == 0 and stl == 0 and spill == 0), "ldl": ldl, "stl": stl, "spill": spill}


# ---------------------------------------------------------------------------
# Gate 4: ABBA Counterbalanced Paired Timing & Wilcoxon Signed-Rank Test
# ---------------------------------------------------------------------------
def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _summary_stats(vals: Sequence[float]) -> Dict[str, float]:
    s = sorted(vals)
    med = _quantile(s, 0.5)
    mad = _quantile(sorted(abs(x - med) for x in s), 0.5)
    q25 = _quantile(s, 0.25)
    q75 = _quantile(s, 0.75)
    return {
        "n": len(s),
        "min_us": round(s[0], 4),
        "median_us": round(med, 4),
        "p95_us": round(_quantile(s, 0.95), 4),
        "mean_us": round(statistics.fmean(s), 4),
        "mad_us": round(mad, 4),
        "iqr_us": round(q75 - q25, 4),
    }


def wilcoxon_signed_rank_two_sided(diffs: Sequence[float]) -> Tuple[float, float]:
    """Stdlib-only Wilcoxon signed-rank test (two-sided normal approx with tie correction).
    Returns (W_stat, p_value). Zero differences are excluded per standard Wilcoxon."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 0.0, 1.0

    abs_indexed = sorted((abs(d), i, d) for i, d in enumerate(nz))
    ranks = [0.0] * n
    tie_correction = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_indexed[j + 1][0] - abs_indexed[i][0]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        tie_size = j - i + 1
        if tie_size > 1:
            tie_correction += tie_size * (tie_size * tie_size - 1)
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1

    w_pos = sum(r for r, (_, _, d) in zip(ranks, abs_indexed, strict=True) if d > 0)
    w_neg = sum(r for r, (_, _, d) in zip(ranks, abs_indexed, strict=True) if d < 0)
    w_stat = min(w_pos, w_neg)

    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_correction) / 24.0
    if var_w <= 0.0:
        return round(w_stat, 4), 1.0
    # Continuity correction
    z = (abs(w_pos - mean_w) - 0.5) / math.sqrt(var_w)
    z = max(0.0, z)
    p_val = math.erfc(z / math.sqrt(2.0))
    return round(w_stat, 4), min(1.0, max(0.0, p_val))


def evaluate_abba_pairs(
    samples_a: Sequence[float],
    samples_b: Sequence[float],
    label_a: str = "Baseline_A",
    label_b: str = "Candidate_B",
    small_delta_pct: float = 5.0,
    min_delta_pct: float = 0.5,
    max_p_value: float = 0.01,
    min_snr: float = 2.0,
    min_win_ratio: float = 0.75,
) -> Dict[str, Any]:
    if len(samples_a) != len(samples_b) or len(samples_a) < 4:
        raise ValueError(f"ABBA requires equal-length paired samples (len >= 4); got {len(samples_a)} vs {len(samples_b)}")

    stats_a = _summary_stats(samples_a)
    stats_b = _summary_stats(samples_b)
    diffs = [a - b for a, b in zip(samples_a, samples_b, strict=True)]  # positive => B is faster than A
    med_diff = _quantile(sorted(diffs), 0.5)
    mad_diff = _quantile(sorted(abs(d - med_diff) for d in diffs), 0.5)
    snr = abs(med_diff) / mad_diff if mad_diff > 1e-12 else (float("inf") if abs(med_diff) > 1e-12 else 0.0)

    med_a = stats_a["median_us"]
    med_b = stats_b["median_us"]
    speedup_pct = ((med_a - med_b) / med_a * 100.0) if med_a > 0 else 0.0
    speedup_ratio = (med_a / med_b) if med_b > 0 else 0.0
    b_faster = sum(1 for d in diffs if d > 0)
    win_ratio = b_faster / len(diffs)
    w_stat, p_val = wilcoxon_signed_rank_two_sided(diffs)

    if speedup_pct >= small_delta_pct and p_val <= max_p_value:
        verdict = "PASS_LARGE_GAIN"
        passed = True
    elif (
        speedup_pct >= min_delta_pct
        and p_val <= max_p_value
        and snr >= min_snr
        and win_ratio >= min_win_ratio
    ):
        verdict = "PASS_VERIFIED_SMALL_GAIN"
        passed = True
    elif speedup_pct < 0 and p_val <= max_p_value and win_ratio <= (1.0 - min_win_ratio):
        verdict = "REJECT_REGRESSION"
        passed = False
    else:
        verdict = "REJECT_NOISE"
        passed = False

    return {
        "schema_version": "1.0",
        "timestamp": _utc_now(),
        "label_a": label_a,
        "label_b": label_b,
        "pairs": len(diffs),
        "stats_a": stats_a,
        "stats_b": stats_b,
        "paired": {
            "median_diff_a_minus_b_us": round(med_diff, 4),
            "mad_diff_us": round(mad_diff, 4),
            "snr": round(snr, 3) if math.isfinite(snr) else 999.0,
            "speedup_pct": round(speedup_pct, 3),
            "speedup_ratio": round(speedup_ratio, 4),
            "b_faster_pairs": b_faster,
            "b_win_ratio": round(win_ratio, 4),
            "wilcoxon_w": w_stat,
            "p_value": round(p_val, 6),
        },
        "thresholds": {
            "small_delta_pct": small_delta_pct,
            "min_delta_pct": min_delta_pct,
            "max_p_value": max_p_value,
            "min_snr": min_snr,
            "min_win_ratio": min_win_ratio,
        },
        "verdict": verdict,
        "pass": passed,
    }


def run_live_abba(
    cmd_a: str,
    cmd_b: str,
    extract_regex: str,
    pairs: int,
    lock_file: Optional[str],
) -> Tuple[List[float], List[float]]:
    rx = re.compile(extract_regex)
    n_blocks = max(2, (pairs + 1) // 2)
    samples_a: List[float] = []
    samples_b: List[float] = []

    def _run_one(cmd: str) -> float:
        p = _run_cmd(cmd, lock_file=lock_file)
        combined = p.stdout + "\n" + p.stderr
        if p.returncode != 0:
            raise RuntimeError(f"ABBA command failed (rc={p.returncode}): {cmd}\n{combined[-1000:]}")
        m = rx.search(combined)
        if not m:
            raise ValueError(f"Regex '{extract_regex}' did not match output of: {cmd}\n{combined[-500:]}")
        return float(m.group(1))

    for _ in range(n_blocks):
        # Counterbalanced AB then BA
        samples_a.append(_run_one(cmd_a))
        samples_b.append(_run_one(cmd_b))
        samples_b.append(_run_one(cmd_b))
        samples_a.append(_run_one(cmd_a))

    return samples_a, samples_b


# ---------------------------------------------------------------------------
# CLI Handlers
# ---------------------------------------------------------------------------
def _emit(obj: Dict[str, Any], json_out: Optional[str], as_json: bool, summary_lines: List[str]) -> None:
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    if as_json:
        print(json.dumps(obj, indent=2))
    else:
        for ln in summary_lines:
            print(ln)


def _cmd_lock_manifest(args: argparse.Namespace) -> int:
    m = build_manifest(args.files)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Locked SHA-256 manifest for {len(m['files'])} file(s) -> {out}")
    return 0


def _cmd_check_manifest(args: argparse.Namespace) -> int:
    res = verify_manifest(args.manifest)
    _emit(
        res,
        args.json_out,
        args.json,
        [
            f"[{'PASS' if res['pass'] else 'FAIL'}] Manifest check: "
            f"{res.get('checked_files', 0)} file(s), {len(res.get('mismatches', []))} mismatch(es)"
        ],
    )
    return 0 if res["pass"] else 1


def _cmd_audit_ptxas(args: argparse.Namespace) -> int:
    text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    res = parse_ptxas_log(text, require_arch=args.require_arch, ignore_regex=args.ignore_regex)
    lines = [
        f"[{'PASS' if res['pass'] else 'FAIL'}] ptxas audit: "
        f"{res['kernel_count']} kernel(s), {len(res['violations'])} violation(s)"
    ]
    for k in res["kernels"]:
        lines.append(
            f"  {'PASS' if k['pass'] else 'FAIL'} | {k['arch']} | regs={k['regs']} "
            f"smem={k['smem_bytes']}B stack={k['stack_bytes']}B "
            f"spill={k['spill_stores']}/{k['spill_loads']}B | {k['demangled']}"
        )
    _emit(res, args.json_out, args.json, lines)
    return 0 if res["pass"] else 1


def _cmd_audit_symbols(args: argparse.Namespace) -> int:
    forbidden = [x.strip() for x in args.forbidden_libs.split(",") if x.strip()]
    res = audit_symbols_and_sources(
        libs=args.lib or [],
        bins=args.bin or [],
        srcs=args.srcs or [],
        forbidden_libs=forbidden,
        allow_stream_create=args.allow_stream_create,
    )
    lines = [
        f"[{'PASS' if res['pass'] else 'FAIL'}] Symbol & source audit: "
        f"binary_hits={len(res['binary_hits'])}, include_hits={len(res['source_include_hits'])}, "
        f"stream_creates={len(res['unauthorized_stream_creates'])}"
    ]
    _emit(res, args.json_out, args.json, lines)
    return 0 if res["pass"] else 1


def _cmd_ab(args: argparse.Namespace) -> int:
    if args.samples_json:
        raw = json.loads(Path(args.samples_json).read_text(encoding="utf-8"))
        sa = [float(x) for x in raw["samples_a_us"]]
        sb = [float(x) for x in raw["samples_b_us"]]
        la = args.label_a or raw.get("label_a", "Baseline_A")
        lb = args.label_b or raw.get("label_b", "Candidate_B")
    elif args.cmd_a and args.cmd_b:
        sa, sb = run_live_abba(
            cmd_a=args.cmd_a,
            cmd_b=args.cmd_b,
            extract_regex=args.extract_regex,
            pairs=args.pairs,
            lock_file=None if args.no_lock else args.lock_file,
        )
        la = args.label_a or "Baseline_A"
        lb = args.label_b or "Candidate_B"
    else:
        raise ValueError("Provide either --samples-json or both --cmd-a and --cmd-b")

    res = evaluate_abba_pairs(
        samples_a=sa,
        samples_b=sb,
        label_a=la,
        label_b=lb,
        small_delta_pct=args.small_delta_pct,
        min_delta_pct=args.min_delta_pct,
        max_p_value=args.max_p_value,
        min_snr=args.min_snr,
        min_win_ratio=args.min_win_ratio,
    )
    p = res["paired"]
    lines = [
        f"[{res['verdict']}] {la} vs {lb} ({res['pairs']} counterbalanced ABBA pairs)",
        f"  A ({la}): med={res['stats_a']['median_us']} us (min={res['stats_a']['min_us']}, mad={res['stats_a']['mad_us']})",
        f"  B ({lb}): med={res['stats_b']['median_us']} us (min={res['stats_b']['min_us']}, mad={res['stats_b']['mad_us']})",
        f"  Delta: {p['speedup_pct']:+.3f}% ({p['speedup_ratio']:.4f}x) | "
        f"B faster={p['b_faster_pairs']}/{res['pairs']} ({p['b_win_ratio']*100:.1f}%) | "
        f"SNR={p['snr']} | Wilcoxon p={p['p_value']}",
    ]
    _emit(res, args.json_out, args.json, lines)
    return 0 if res["pass"] else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    gates: Dict[str, Any] = {}
    lock = None if args.no_lock else args.lock_file

    # 1. Cgroup OOM check
    if not args.skip_oom:
        gates["cgroup_oom"] = check_cgroup_oom()

    # 2. Manifest & git tamper checks
    if args.manifest:
        gates["manifest_sha256"] = verify_manifest(args.manifest)
    if args.tamper_check:
        gates["git_tamper"] = check_git_tamper(args.tamper_check, cwd=args.cwd)

    # 3. Build + ptxas -v audit
    ptxas_text: Optional[str] = None
    if args.build_cmd:
        proc = _run_cmd(args.build_cmd, lock_file=lock, cwd=args.cwd)
        combined = proc.stdout + "\n" + proc.stderr
        gates["build"] = {
            "pass": proc.returncode == 0,
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr[-800:] if proc.returncode != 0 else "",
        }
        ptxas_text = combined
    if args.ptxas_log:
        ptxas_text = Path(args.ptxas_log).read_text(encoding="utf-8", errors="replace")
    if ptxas_text is not None:
        ptx_res = parse_ptxas_log(
            ptxas_text,
            require_arch=args.require_arch,
            ignore_regex=args.ignore_ptxas_regex,
        )
        if args.allow_empty_ptxas and ptx_res["kernel_count"] == 0:
            ptx_res["pass"] = True
        gates["ptxas_zero_spill"] = ptx_res

    # 4. SASS spill audit
    if args.sass_json:
        gates["sass_zero_spill"] = audit_sass_json_spills(args.sass_json)

    # 5. Forbidden libs & stream-escape audit
    if args.audit_lib or args.audit_bin or args.audit_srcs:
        forbidden = [x.strip() for x in args.forbidden_libs.split(",") if x.strip()]
        gates["symbol_and_source_audit"] = audit_symbols_and_sources(
            libs=args.audit_lib or [],
            bins=args.audit_bin or [],
            srcs=args.audit_srcs or [],
            forbidden_libs=forbidden,
            allow_stream_create=args.allow_stream_create,
        )

    # 6. Adversarial runtime verification command
    if args.run_cmd:
        proc = _run_cmd(args.run_cmd, lock_file=lock, cwd=args.cwd)
        gates["adversarial_run"] = {
            "pass": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-1200:],
            "stderr_tail": proc.stderr[-800:] if proc.returncode != 0 else "",
        }

    # 7. Optional ABBA gate ingestion
    if args.abba_json:
        ab_raw = json.loads(Path(args.abba_json).read_text(encoding="utf-8"))
        if "samples_a_us" in ab_raw and "samples_b_us" in ab_raw:
            gates["abba_noise_gate"] = evaluate_abba_pairs(
                [float(x) for x in ab_raw["samples_a_us"]],
                [float(x) for x in ab_raw["samples_b_us"]],
                label_a=ab_raw.get("label_a", "Baseline_A"),
                label_b=ab_raw.get("label_b", "Candidate_B"),
            )
        else:
            gates["abba_noise_gate"] = ab_raw

    overall_pass = bool(gates) and all(bool(g.get("pass", False)) for g in gates.values())
    report = {
        "schema_version": "1.0",
        "timestamp": _utc_now(),
        "git_ref": _git_head_short(args.cwd),
        "overall_pass": overall_pass,
        "gates": gates,
    }
    lines = [f"[{'PASS' if overall_pass else 'FAIL'}] iron_judge verify ({len(gates)} gate(s))"]
    for gname, gval in gates.items():
        lines.append(f"  - {gname}: {'PASS' if gval.get('pass') else 'FAIL'}")
    _emit(report, args.json_out, args.json, lines)
    return 0 if overall_pass else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="iron_judge.py",
        description="Hardware-Agnostic Mechanical Hard-Invariant & ABBA Noise Judge",
    )
    sub = p.add_subparsers(dest="subcmd", required=True)

    # verify
    sv = sub.add_parser("verify", help="Run mechanical hard-invariant gates and emit Evaluation JSON")
    sv.add_argument("--cwd", default=None, help="Working directory for commands and git checks")
    sv.add_argument("--lock-file", default=None, help="Optional flock path for GPU/build serialization")
    sv.add_argument("--no-lock", action="store_true", help="Disable flock even if --lock-file set")
    sv.add_argument("--skip-oom", action="store_true", help="Skip cgroup init.scope oom_kill check")
    sv.add_argument("--manifest", default=None, help="SHA-256 manifest JSON of protected judge files")
    sv.add_argument("--tamper-check", nargs="*", default=None, help="Protected files to verify clean via git status")
    sv.add_argument("--build-cmd", default=None, help="Build command whose output includes ptxas -v info")
    sv.add_argument("--ptxas-log", default=None, help="Saved ptxas -v log file to audit")
    sv.add_argument("--require-arch", default=None, help="Require exact CUDA target arch (e.g. sm_120a, sm_90a)")
    sv.add_argument("--ignore-ptxas-regex", default=None, help="Regex of helper kernels to ignore in ptxas audit")
    sv.add_argument("--allow-empty-ptxas", action="store_true", help="Do not fail if build produced 0 ptxas lines (cached build)")
    sv.add_argument("--sass-json", default=None, help="whitebox_diff.py sass/diff JSON to verify LDL=0, STL=0")
    sv.add_argument("--audit-lib", nargs="*", default=None, help="Static libs/objects (.a/.o) to audit with nm/readelf")
    sv.add_argument("--audit-bin", nargs="*", default=None, help="Binaries/.so to audit with ldd")
    sv.add_argument("--audit-srcs", nargs="*", default=None, help="Kernel .cu/.cuh files for forbidden-include & stream-create scan")
    sv.add_argument("--forbidden-libs", default=",".join(DEFAULT_FORBIDDEN_LIBS), help="Comma-separated forbidden library patterns")
    sv.add_argument("--allow-stream-create", action="store_true", help="Allow cudaStreamCreate* inside audited sources")
    sv.add_argument("--run-cmd", default=None, help="Adversarial correctness/benchmark command to execute")
    sv.add_argument("--abba-json", default=None, help="ABBA samples JSON or ABBA verdict JSON to gate on")
    sv.add_argument("--json", action="store_true", help="Print JSON to stdout")
    sv.add_argument("--json-out", default=None, help="Write immutable Evaluation JSON to path")
    sv.set_defaults(func=_cmd_verify)

    # ab
    sab = sub.add_parser("ab", help="Counterbalanced ABBA paired timing & <5%% noise rejection")
    sab.add_argument("--samples-json", default=None, help="JSON file with samples_a_us & samples_b_us arrays")
    sab.add_argument("--cmd-a", default=None, help="Baseline command A for live interleaved ABBA")
    sab.add_argument("--cmd-b", default=None, help="Candidate command B for live interleaved ABBA")
    sab.add_argument("--extract-regex", default=r"([0-9]+(?:\.[0-9]+)?)\s*us", help="Regex with group(1) extracting latency in us")
    sab.add_argument("--pairs", type=int, default=30, help="Number of paired samples for live ABBA (rounded up to even)")
    sab.add_argument("--lock-file", default=None, help="Optional flock path for live ABBA runs")
    sab.add_argument("--no-lock", action="store_true", help="Disable flock")
    sab.add_argument("--label-a", default=None, help="Display label for A")
    sab.add_argument("--label-b", default=None, help="Display label for B")
    sab.add_argument("--small-delta-pct", type=float, default=5.0, help="Threshold below which strict small-delta criteria apply")
    sab.add_argument("--min-delta-pct", type=float, default=0.5, help="Minimum verified small-delta speedup (%%)")
    sab.add_argument("--max-p-value", type=float, default=0.01, help="Max Wilcoxon signed-rank two-sided p-value")
    sab.add_argument("--min-snr", type=float, default=2.0, help="Min |median(A-B)| / MAD(A-B) for small deltas")
    sab.add_argument("--min-win-ratio", type=float, default=0.75, help="Min fraction of pairs where B < A for small deltas")
    sab.add_argument("--json", action="store_true", help="Print JSON to stdout")
    sab.add_argument("--json-out", default=None, help="Write ABBA result JSON to path")
    sab.set_defaults(func=_cmd_ab)

    # audit-ptxas
    sp = sub.add_parser("audit-ptxas", help="Audit saved ptxas -v build log for 0 stack / 0 spill")
    sp.add_argument("--log", required=True, help="Path to build log containing ptxas -v output")
    sp.add_argument("--require-arch", default=None, help="Require exact arch string (e.g. sm_120a)")
    sp.add_argument("--ignore-regex", default=None, help="Regex of kernels to ignore")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--json-out", default=None)
    sp.set_defaults(func=_cmd_audit_ptxas)

    # audit-symbols
    ss = sub.add_parser("audit-symbols", help="Audit binaries/libs and kernel sources for forbidden libs & stream escapes")
    ss.add_argument("--lib", nargs="*", default=None)
    ss.add_argument("--bin", nargs="*", default=None)
    ss.add_argument("--srcs", nargs="*", default=None)
    ss.add_argument("--forbidden-libs", default=",".join(DEFAULT_FORBIDDEN_LIBS))
    ss.add_argument("--allow-stream-create", action="store_true")
    ss.add_argument("--json", action="store_true")
    ss.add_argument("--json-out", default=None)
    ss.set_defaults(func=_cmd_audit_symbols)

    # lock-manifest
    sl = sub.add_parser("lock-manifest", help="Generate SHA-256 manifest of protected judge/verifier files")
    sl.add_argument("--out", required=True, help="Output manifest JSON path")
    sl.add_argument("files", nargs="+", help="Files to hash and lock")
    sl.set_defaults(func=_cmd_lock_manifest)

    # check-manifest
    sc = sub.add_parser("check-manifest", help="Verify protected files against SHA-256 manifest")
    sc.add_argument("manifest", help="Path to manifest JSON")
    sc.add_argument("--json", action="store_true")
    sc.add_argument("--json-out", default=None)
    sc.set_defaults(func=_cmd_check_manifest)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
