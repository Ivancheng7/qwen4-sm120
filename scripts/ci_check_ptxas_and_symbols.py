#!/usr/bin/env python3
"""
ci_check_ptxas_and_symbols.py — Hard Mechanical Gate for CI & Local Builds

Enforces the non-negotiable engineering invariants of qwen4-sm120:
  1. ptxas -v 0-spill / 0-stack gate: parses nvcc/ptxas build logs and rejects
     any compiled sm_120a kernel with stack frame > 0, spill stores > 0, or
     spill loads > 0.
  2. Zero third-party kernel library linkage gate: runs `nm -u` (and `ldd` on
     executables) across `libqwen4_sm120.a` and pure inference binaries to
     reject any `cublas`, `cudnn`, `cutlass`, `flashinfer`, or `ggml` symbols.
  3. Zero `exit` in core static library gate: runs `nm -u` on `libqwen4_sm120.a`
     to confirm library code returns status/error codes rather than calling
     `exit` / `_exit`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

RX_FUNC = re.compile(r"ptxas info\s*:\s*Compiling entry function '([^']+)'")
RX_SPILL = re.compile(
    r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads"
)
RX_FORBIDDEN_SYM = re.compile(r"(cublas|cudnn|cutlass|flashinfer|ggml)", re.IGNORECASE)
RX_EXIT_SYM = re.compile(r"(?:^|\s)U\s+(_?exit|quick_exit|_Exit)(?:@@.*)?$")


def audit_ptxas_log(log_text: str, min_kernels: int = 1) -> Tuple[bool, Dict[str, object]]:
    """Parse ptxas -v output and return (ok, summary)."""
    cur_func = "<unknown>"
    kernels: List[Dict[str, object]] = []
    violations: List[str] = []

    for line in log_text.splitlines():
        m_fn = RX_FUNC.search(line)
        if m_fn:
            cur_func = m_fn.group(1)
            continue
        m_sp = RX_SPILL.search(line)
        if m_sp:
            stack_b = int(m_sp.group(1))
            store_b = int(m_sp.group(2))
            load_b = int(m_sp.group(3))
            rec = {
                "kernel": cur_func,
                "stack_bytes": stack_b,
                "spill_stores": store_b,
                "spill_loads": load_b,
            }
            kernels.append(rec)
            if stack_b > 0 or store_b > 0 or load_b > 0:
                violations.append(
                    f"{cur_func}: {stack_b} B stack, {store_b} B spill stores, {load_b} B spill loads"
                )

    ok = len(kernels) >= min_kernels and len(violations) == 0
    if len(kernels) < min_kernels:
        violations.append(f"Expected >= {min_kernels} ptxas kernel reports, found {len(kernels)}")
    return ok, {
        "kernels_checked": len(kernels),
        "violations": violations,
    }


def audit_symbols(
    artifacts: Sequence[Path],
    check_no_exit_libs: Sequence[Path] = (),
) -> Tuple[bool, List[str]]:
    """Verify zero forbidden third-party symbols (and zero exit in core static libs)."""
    nm_bin = shutil.which("nm")
    ldd_bin = shutil.which("ldd")
    errors: List[str] = []

    if not nm_bin:
        return False, ["`nm` not found in PATH"]

    no_exit_set = {p.resolve() for p in check_no_exit_libs}

    for art in artifacts:
        if not art.is_file():
            errors.append(f"Missing build artifact: {art}")
            continue
        p = subprocess.run([nm_bin, "-u", str(art)], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            errors.append(f"nm -u failed on {art}: {p.stderr.strip()}")
            continue
        for ln in p.stdout.splitlines():
            if RX_FORBIDDEN_SYM.search(ln):
                errors.append(f"FORBIDDEN SYMBOL in {art.name}: {ln.strip()}")
            if art.resolve() in no_exit_set and RX_EXIT_SYM.search(ln):
                errors.append(f"FORBIDDEN exit() CALL in static lib {art.name}: {ln.strip()}")

        if art.suffix != ".a" and ldd_bin:
            p2 = subprocess.run([ldd_bin, str(art)], capture_output=True, text=True, check=False)
            if p2.returncode == 0:
                for ln in p2.stdout.splitlines():
                    if RX_FORBIDDEN_SYM.search(ln):
                        errors.append(f"FORBIDDEN SHARED LIB in {art.name}: {ln.strip()}")

    return len(errors) == 0, errors


def run_self_test() -> int:
    clean_log = (
        "ptxas info    : Compiling entry function '_Z10good_kernv' for 'sm_120a'\n"
        "ptxas info    : Function properties for _Z10good_kernv\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
    )
    ok_clean, info_clean = audit_ptxas_log(clean_log, min_kernels=1)
    assert ok_clean and info_clean["kernels_checked"] == 1, f"Clean parse failed: {info_clean}"

    dirty_log = (
        "ptxas info    : Compiling entry function '_Z9bad_kernv' for 'sm_120a'\n"
        "    16 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads\n"
    )
    ok_dirty, info_dirty = audit_ptxas_log(dirty_log, min_kernels=1)
    assert not ok_dirty and len(info_dirty["violations"]) == 1, f"Dirty parse failed: {info_dirty}"

    print("[PASS] ci_check_ptxas_and_symbols.py --self-test (clean=PASS, dirty-spill=CAUGHT)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verify ptxas 0-spill/0-stack and zero-cuBLAS symbols.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test and exit")
    ap.add_argument("--ptxas-log", type=Path, default=None, help="Path to build log containing ptxas -v output")
    ap.add_argument("--min-kernels", type=int, default=1, help="Minimum number of ptxas kernel reports expected")
    ap.add_argument("--lib", type=Path, action="append", default=[], help="Core static library (.a) to audit (zero 3rd-party + zero exit)")
    ap.add_argument("--bin", type=Path, action="append", default=[], help="Pure executable to audit (zero 3rd-party via nm & ldd)")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    failed = False
    if args.ptxas_log is not None:
        if not args.ptxas_log.is_file():
            print(f"[FAIL] ptxas log not found: {args.ptxas_log}", file=sys.stderr)
            return 1
        ok_p, info_p = audit_ptxas_log(
            args.ptxas_log.read_text(encoding="utf-8", errors="replace"),
            min_kernels=args.min_kernels,
        )
        if ok_p:
            print(f"[PASS] ptxas 0-spill gate: {info_p['kernels_checked']} kernel(s), 0 stack, 0 spill")
        else:
            failed = True
            print(f"[FAIL] ptxas 0-spill gate failed ({info_p['kernels_checked']} checked):", file=sys.stderr)
            for v in info_p["violations"]:
                print(f"  - {v}", file=sys.stderr)

    all_arts = list(args.lib) + list(args.bin)
    if all_arts:
        ok_s, errs = audit_symbols(all_arts, check_no_exit_libs=args.lib)
        if ok_s:
            print(f"[PASS] Symbol gate: {len(all_arts)} artifact(s) clean (0 forbidden libs, 0 exit in static lib)")
        else:
            failed = True
            print("[FAIL] Symbol gate failed:", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
