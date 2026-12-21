#!/usr/bin/env bash
# Opt-in fast pre-commit hook installer for qwen4-sm120 Repo Harness.
# Runs scripts/check_repo_harness.py (<1s) + LF check on staged .py/.sh files.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="install"

for arg in "$@"; do
    case "$arg" in
        --check)
            MODE="check"
            ;;
        --uninstall)
            MODE="uninstall"
            ;;
        --force)
            MODE="force"
            ;;
        -h|--help)
            echo "Usage: bash scripts/install_git_hooks.sh [--check | --uninstall | --force]"
            echo "  Installs a fast opt-in .git/hooks/pre-commit running scripts/check_repo_harness.py."
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

GIT_DIR="$(git -C "${REPO_ROOT}" rev-parse --git-dir 2>/dev/null || true)"
if [[ -z "${GIT_DIR}" ]]; then
    echo "[FAIL] Not inside a git worktree: ${REPO_ROOT}" >&2
    exit 1
fi
if [[ "${GIT_DIR}" != /* ]]; then
    GIT_DIR="${REPO_ROOT}/${GIT_DIR}"
fi

HOOK_PATH="${GIT_DIR}/hooks/pre-commit"
MARKER="# qwen4-sm120-managed-pre-commit-hook"

if [[ "${MODE}" == "check" ]]; then
    if [[ -f "${HOOK_PATH}" ]] && grep -Fq "${MARKER}" "${HOOK_PATH}"; then
        echo "[PASS] qwen4-sm120 pre-commit hook is installed at ${HOOK_PATH}"
        exit 0
    else
        echo "[INFO] qwen4-sm120 pre-commit hook is not installed (run: bash scripts/install_git_hooks.sh)"
        exit 1
    fi
fi

if [[ "${MODE}" == "uninstall" ]]; then
    if [[ -f "${HOOK_PATH}" ]] && grep -Fq "${MARKER}" "${HOOK_PATH}"; then
        rm -f "${HOOK_PATH}"
        echo "[PASS] Removed qwen4-sm120 pre-commit hook: ${HOOK_PATH}"
        exit 0
    fi
    echo "[INFO] No qwen4-sm120-managed pre-commit hook found at ${HOOK_PATH}"
    exit 0
fi

if [[ -f "${HOOK_PATH}" ]] && ! grep -Fq "${MARKER}" "${HOOK_PATH}" && [[ "${MODE}" != "force" ]]; then
    echo "[FAIL] Existing custom pre-commit hook found at ${HOOK_PATH}." >&2
    echo "       Re-run with --force to overwrite, or call 'python3 scripts/check_repo_harness.py' from your hook." >&2
    exit 1
fi

mkdir -p "${GIT_DIR}/hooks"
cat > "${HOOK_PATH}" <<'HOOK'
#!/usr/bin/env bash
# qwen4-sm120-managed-pre-commit-hook
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
PY_BIN="$(command -v python3 || command -v python || true)"
if [[ -z "${PY_BIN}" ]]; then
    echo "[FAIL] python3 not found in PATH for pre-commit repo harness." >&2
    exit 1
fi

# 1. Fast (<1s) deterministic Repo Harness guardrails
"${PY_BIN}" "${REPO_ROOT}/scripts/check_repo_harness.py"

# 2. Enforce LF line endings on staged .py and .sh files
CRLF_ERR=0
while IFS= read -r -d '' rel; do
    case "${rel}" in
        *.py|*.sh)
            if [[ -f "${REPO_ROOT}/${rel}" ]] && grep -q $'\r' "${REPO_ROOT}/${rel}"; then
                echo "[FAIL] CRLF line endings in staged file: ${rel} (convert to LF)" >&2
                CRLF_ERR=1
            fi
            ;;
    esac
done < <(git diff --cached --name-only --diff-filter=ACM -z)

if [[ "${CRLF_ERR}" -ne 0 ]]; then
    exit 1
fi
HOOK

chmod +x "${HOOK_PATH}"
echo "[PASS] Installed fast pre-commit Repo Harness hook at ${HOOK_PATH}"
