#!/usr/bin/env bash
# qwen4-sm120 1-click Lint & Open-Source Hygiene Gate
# Checks:
#   [1] Python syntax, AST static audit, LF endings, and optional ruff
#   [2] Shell syntax (bash -n), LF endings, and optional shellcheck
#   [3] Zero 3rd-party kernel library red line (include/ & kernels/ + built binary nm/ldd)
#   [4] Repo-wide privacy, hardcoded-local-path & secret leak scanner (ZERO blind spots)
#   [5] LICENSE, THIRD_PARTY_NOTICES.md, .gitignore, .gitattributes & large-file hygiene
#   [6] Deterministic Repo Harness (process jargon, CMake link boundary, zero exit, portability, doc sync)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for arg in "$@"; do
    case "$arg" in
        -h|--help)
            echo "Usage: bash scripts/lint_all.sh"
            echo "  Runs Python/Shell lint, zero-cuBLAS source+binary audit, full-repo privacy/secret scan, and git/large-file hygiene."
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

FAILURES=0
WARNINGS=0

pass() { printf "[PASS] %s\n" "$1"; }
warn() { printf "[WARN] %s\n" "$1"; WARNINGS=$((WARNINGS + 1)); }
fail() { printf "[FAIL] %s\n" "$1"; FAILURES=$((FAILURES + 1)); }

echo "================================================================"
echo " qwen4-sm120 Lint & Open-Source Hygiene Gate"
echo " Repo: ${REPO_ROOT}"
echo "================================================================"

# ------------------------------------------------------------------------------
# [1] Python syntax, AST static audit & optional ruff
# ------------------------------------------------------------------------------
echo ""
echo "--- [1/6] Python Lint & AST Audit ---"
PY_BIN="$(command -v python3 || command -v python || true)"
if [[ -z "${PY_BIN}" ]]; then
    fail "python3 not found in PATH"
else
    if "${PY_BIN}" - "${REPO_ROOT}" <<'PY'
import ast
import os
import py_compile
import sys
import tempfile
from pathlib import Path

repo = Path(sys.argv[1])
roots = [repo / "scripts", repo / "verify", repo / "bench", repo / "skills"]
py_files = []
for r in roots:
    if r.is_dir():
        for p in sorted(r.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            py_files.append(p)

errors = []
with tempfile.TemporaryDirectory() as td:
    for p in py_files:
        rel = p.relative_to(repo).as_posix()
        raw = p.read_bytes()
        if b"\r\n" in raw:
            errors.append(f"{rel}: CRLF line endings detected (use LF)")
        try:
            src = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            errors.append(f"{rel}: non-UTF-8 encoding: {e}")
            continue

        cfile = os.path.join(td, rel.replace("/", "_") + "c")
        try:
            py_compile.compile(str(p), cfile=cfile, doraise=True)
        except py_compile.PyCompileError as e:
            errors.append(f"{rel}: py_compile failed: {e}")
            continue

        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as e:
            errors.append(f"{rel}:{e.lineno}: SyntaxError: {e.msg}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                errors.append(f"{rel}:{node.lineno}: bare 'except:' (catch Exception explicitly)")
            elif isinstance(node, ast.Dict):
                seen = set()
                for k in node.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, (str, int, float, bool)):
                        if (type(k.value), k.value) in seen:
                            errors.append(f"{rel}:{k.lineno}: duplicate dict key {k.value!r}")
                        seen.add((type(k.value), k.value))

        for idx, line in enumerate(src.splitlines(), 1):
            if "\t" in line[: len(line) - len(line.lstrip(" \t"))]:
                errors.append(f"{rel}:{idx}: tab indentation in Python file")

print(f"Checked {len(py_files)} Python files.")
for e in errors:
    print(f"  ERR:  {e}")
sys.exit(1 if errors else 0)
PY
    then
        pass "Python AST, py_compile, LF & hygiene checks clean"
    else
        fail "Python AST / hygiene check reported errors"
    fi

    RUFF_CMD=""
    if command -v ruff >/dev/null 2>&1; then
        RUFF_CMD="ruff"
    elif "${PY_BIN}" -m ruff --version >/dev/null 2>&1; then
        RUFF_CMD="${PY_BIN} -m ruff"
    fi

    if [[ -n "${RUFF_CMD}" ]]; then
        if ${RUFF_CMD} check --config "${REPO_ROOT}/pyproject.toml" \
            "${REPO_ROOT}/scripts" "${REPO_ROOT}/verify" "${REPO_ROOT}/bench" "${REPO_ROOT}/skills"; then
            pass "ruff check clean"
        else
            fail "ruff check reported issues"
        fi
    else
        echo "  (info) ruff not installed locally; ran built-in AST + py_compile gate (pyproject.toml ready for CI/ruff)."
    fi
fi

# ------------------------------------------------------------------------------
# [2] Shell syntax (bash -n), LF check & optional shellcheck
# ------------------------------------------------------------------------------
echo ""
echo "--- [2/6] Shell Lint (bash -n + LF + optional shellcheck) ---"
SH_FILES=()
while IFS= read -r -d '' f; do
    SH_FILES+=("$f")
done < <(find "${REPO_ROOT}/scripts" -maxdepth 2 -type f -name "*.sh" -print0 | sort -z)
if [[ -f "${REPO_ROOT}/env.sh" ]]; then
    SH_FILES+=("${REPO_ROOT}/env.sh")
fi

SH_ERR=0
for f in "${SH_FILES[@]}"; do
    rel="${f#"${REPO_ROOT}/"}"
    if grep -q $'\r' "$f"; then
        echo "  ERR:  ${rel}: CRLF line endings detected"
        SH_ERR=1
    fi
    if ! bash -n "$f"; then
        echo "  ERR:  ${rel}: bash -n syntax error"
        SH_ERR=1
    fi
done
echo "Checked ${#SH_FILES[@]} shell scripts."
if [[ "${SH_ERR}" -eq 0 ]]; then
    pass "Shell bash -n & LF checks clean"
else
    fail "Shell syntax / LF check failed"
fi

if command -v shellcheck >/dev/null 2>&1; then
    if shellcheck -S warning "${SH_FILES[@]}"; then
        pass "shellcheck clean"
    else
        fail "shellcheck reported warnings/errors"
    fi
else
    echo "  (info) shellcheck not installed locally; ran bash -n + LF check."
fi

# ------------------------------------------------------------------------------
# [3] Zero Third-Party Kernel Library Red Line (source + built binaries)
# ------------------------------------------------------------------------------
echo ""
echo "--- [3/6] Zero Third-Party Kernel Library Audit (include/ & kernels/ + binaries) ---"
if "${PY_BIN}" - "${REPO_ROOT}" <<'PY'
import re
import sys
from pathlib import Path

repo = Path(sys.argv[1])
rx_inc = re.compile(r'^\s*#\s*include\s*[<"]\s*(cublas|cudnn|cutlass|cute/|flashinfer|ggml)', re.IGNORECASE)
rx_sym = re.compile(r'\b(cublasLt|cublasCreate|cublasGemm|cudnnCreate|cutlass::|flashinfer::|ggml_init)\b')

hits = []
for sub in ("include", "kernels"):
    d = repo / sub
    if not d.is_dir():
        continue
    for p in sorted(d.rglob("*")):
        if not p.is_file() or p.suffix not in {".h", ".hpp", ".cuh", ".cu", ".cc", ".cpp"}:
            continue
        rel = p.relative_to(repo).as_posix()
        in_block_comment = False
        for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            s = line
            if in_block_comment:
                if "*/" in s:
                    s = s.split("*/", 1)[1]
                    in_block_comment = False
                else:
                    continue
            while "/*" in s:
                pre, rest = s.split("/*", 1)
                if "*/" in rest:
                    s = pre + rest.split("*/", 1)[1]
                else:
                    s = pre
                    in_block_comment = True
                    break
            code = s.split("//", 1)[0]
            if rx_inc.search(code) or rx_sym.search(code):
                hits.append(f"{rel}:{lineno}: {code.strip()}")

if hits:
    for h in hits:
        print(f"  FORBIDDEN: {h}")
    sys.exit(1)
print("Scanned include/ & kernels/: 0 forbidden third-party kernel library includes/symbols.")
PY
then
    BIN_ERR=0
    BIN_CHECKED=0
    for art in "${REPO_ROOT}/build/libqwen4_sm120.a" "${REPO_ROOT}/build/libqwen4_sm120_capi.so" "${REPO_ROOT}/build/run_q4sm120_final" "${REPO_ROOT}/build/run_qwen4_real_opt" "${REPO_ROOT}/build/test_longctx_modules"; do
        if [[ -f "${art}" ]]; then
            BIN_CHECKED=$((BIN_CHECKED + 1))
            if command -v nm >/dev/null 2>&1; then
                if nm -u "${art}" 2>/dev/null | grep -qiE "cublas|cudnn|cutlass|flashinfer"; then
                    echo "  FORBIDDEN SYMBOL in ${art}"
                    BIN_ERR=1
                fi
            fi
            if [[ "${art}" != *.a ]] && command -v ldd >/dev/null 2>&1; then
                if ldd "${art}" 2>/dev/null | grep -qiE "cublas|cudnn|cutlass|flashinfer"; then
                    echo "  FORBIDDEN SHARED LIB in ${art}"
                    BIN_ERR=1
                fi
            fi
        fi
    done
    if [[ "${BIN_ERR}" -eq 0 ]]; then
        if [[ "${BIN_CHECKED}" -gt 0 ]]; then
            pass "Zero third-party kernel library red line intact (source + ${BIN_CHECKED} built artifact(s) nm/ldd clean)"
        else
            pass "Zero third-party kernel library red line intact (source clean; no built binaries present yet)"
        fi
    else
        fail "Forbidden third-party library linked into built core binary/library"
    fi
else
    fail "Forbidden third-party kernel library reference found in include/ or kernels/"
fi

# ------------------------------------------------------------------------------
# [4] Full-Repo Privacy, Local-Path & Secret Leak Scanner (ZERO blind spots)
# ------------------------------------------------------------------------------
echo ""
echo "--- [4/6] Full-Repo Privacy, Local-Path & Secret Leak Scanner ---"
if "${PY_BIN}" - "${REPO_ROOT}" <<'PY'
import re
import subprocess
import sys
from pathlib import Path

repo = Path(sys.argv[1])

# Construct private-path regexes cleanly so this scanner does not embed raw user strings
p_win = re.compile(r"(?:[A-Za-z]:\\Users\\|/mnt/[a-z]/Users/)", re.IGNORECASE)
p_uid = re.compile(r"\b" + "27" + "236" + r"\b")
p_bench = re.compile(r"/root/" + "qwen4-sm120-bench")
p_root = re.compile(r"/root/" + r"qwen4-sm120(?=[/'\"\s`]|$)")
p_secret = re.compile(
    r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|"
    r"sk-[A-Za-z0-9]{24,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)

binary_exts = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".npz", ".bin",
    ".o", ".a", ".so", ".dll", ".exe", ".pyc", ".q4sm120", ".engram4k",
    ".gguf", ".safetensors", ".pt", ".pth", ".ncu-rep", ".nsys-rep",
}
skip_dirs = {".git", "build", "models", "experiments", "__pycache__", ".venv", "venv", "scratch", "tmp"}

# Prefer git ls-files (tracked + untracked non-ignored) if inside a git repo
files = []
in_git = False
try:
    r = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--is-inside-work-tree"],
        capture_output=True, text=True, check=False,
    )
    if r.returncode == 0 and r.stdout.strip() == "true":
        in_git = True
        r2 = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            capture_output=True, check=True,
        )
        for item in r2.stdout.decode("utf-8", errors="replace").split("\0"):
            if not item:
                continue
            p = repo / item
            if p.is_file():
                files.append(p)
except Exception:
    in_git = False

if not in_git:
    for p in sorted(repo.rglob("*")):
        if not p.is_file():
            continue
        if any(part in skip_dirs or part.startswith("build_") for part in p.parts):
            continue
        files.append(p)

errors = []
scanned = 0
for p in sorted(set(files)):
    rel = p.relative_to(repo).as_posix()
    if rel == "scripts/lint_all.sh":
        continue
    if p.suffix.lower() in binary_exts:
        continue
    try:
        raw = p.read_bytes()
    except OSError:
        continue
    if b"\x00" in raw[:4096]:
        continue
    scanned += 1
    text = raw.decode("utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), 1):
        if p_secret.search(line):
            errors.append(f"{rel}:{lineno}: potential secret/key leak")
        if p_win.search(line) or p_uid.search(line):
            errors.append(f"{rel}:{lineno}: private Windows user path/ID leak -> {line.strip()[:100]}")
        if p_bench.search(line) or p_root.search(line):
            errors.append(f"{rel}:{lineno}: hardcoded local /root/ path -> {line.strip()[:100]}")

print(f"Full-repo strict scan checked {scanned} text files (mode={'git' if in_git else 'walk'}).")
for e in errors:
    print(f"  LEAK: {e}")
sys.exit(1 if errors else 0)
PY
then
    pass "Zero private-path, hardcoded-root, or secret leaks across entire repository"
else
    fail "Privacy / hardcoded-path / secret leak detected"
fi

# ------------------------------------------------------------------------------
# [5] LICENSE, THIRD_PARTY_NOTICES, .gitignore, .gitattributes & Large-File Hygiene
# ------------------------------------------------------------------------------
echo ""
echo "--- [5/6] LICENSE, Notices, .gitignore, .gitattributes & Large-File Hygiene ---"
HYG_ERR=0
for req_file in LICENSE THIRD_PARTY_NOTICES.md .gitignore .gitattributes; do
    if [[ ! -f "${REPO_ROOT}/${req_file}" ]]; then
        echo "  ERR:  Missing required OSS file: ${req_file}"
        HYG_ERR=1
    fi
done

if [[ -f "${REPO_ROOT}/.gitignore" ]]; then
    for pat in "build/" "*.q4sm120" "*.engram4k" "*.gguf" "*.safetensors" "*.npz" "__pycache__/"; do
        if ! grep -Fqx "${pat}" "${REPO_ROOT}/.gitignore"; then
            echo "  ERR:  .gitignore missing required pattern: ${pat}"
            HYG_ERR=1
        fi
    done
fi

if git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    while IFS= read -r rel; do
        [[ -z "${rel}" ]] && continue
        fpath="${REPO_ROOT}/${rel}"
        [[ ! -f "${fpath}" ]] && continue
        sz=$(stat -c%s "${fpath}" 2>/dev/null || echo 0)
        if [[ "${sz}" -gt 10485760 ]]; then
            echo "  ERR:  Git-tracked file > 10 MiB: ${rel} (${sz} bytes)"
            HYG_ERR=1
        fi
        case "${rel}" in
            *.q4sm120|*.engram4k|*.gguf|*.safetensors|build/*|build_*/*)
                echo "  ERR:  Git-tracked artifact should be ignored: ${rel}"
                HYG_ERR=1
                ;;
        esac
    done < <(git -C "${REPO_ROOT}" ls-files)
else
    echo "  (info) Not a git worktree yet; checking source directories for accidental >10 MiB binaries."
    while IFS= read -r -d '' f; do
        rel="${f#"${REPO_ROOT}/"}"
        sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
        echo "  ERR:  Oversized file (>10 MiB) in source tree: ${rel} (${sz} bytes)"
        HYG_ERR=1
    done < <(find "${REPO_ROOT}/scripts" "${REPO_ROOT}/verify" "${REPO_ROOT}/include" "${REPO_ROOT}/kernels" "${REPO_ROOT}/skills" "${REPO_ROOT}/docs" -type f -size +10M -print0 2>/dev/null)
fi

if [[ "${HYG_ERR}" -eq 0 ]]; then
    pass "LICENSE, THIRD_PARTY_NOTICES.md, .gitignore, .gitattributes & large-file hygiene clean"
else
    fail "Repository hygiene check failed"
fi

# ------------------------------------------------------------------------------
# [6] Deterministic Repo Harness & Architectural Guardrails
# ------------------------------------------------------------------------------
echo ""
echo "--- [6/6] Deterministic Repo Harness & Architectural Guardrails ---"
if [[ -z "${PY_BIN}" ]]; then
    fail "python3 not found in PATH for scripts/check_repo_harness.py"
elif [[ ! -f "${REPO_ROOT}/scripts/check_repo_harness.py" ]]; then
    fail "Missing scripts/check_repo_harness.py"
else
    if "${PY_BIN}" "${REPO_ROOT}/scripts/check_repo_harness.py" --self-test \
        && "${PY_BIN}" "${REPO_ROOT}/scripts/check_repo_harness.py" --repo-root "${REPO_ROOT}"; then
        pass "Deterministic Repo Harness (7 architectural guardrails + self-test) clean"
    else
        fail "Deterministic Repo Harness reported guardrail violations"
    fi
fi

echo ""
echo "================================================================"
if [[ "${FAILURES}" -eq 0 ]]; then
    echo " LINT_ALL_PASS (0 failures, ${WARNINGS} warnings)"
    exit 0
else
    echo " LINT_ALL_FAIL (${FAILURES} gate(s) failed, ${WARNINGS} warnings)"
    exit 1
fi
