#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WIN_ROOT="${QWEN4_WIN_ROOT:-${REPO_ROOT}}"
WSL_ROOT="${QWEN4_WSL_ROOT:-${REPO_ROOT}}"
TARGET="bench_gemv_v0"
TARGET_SET=0
RUN_NCU=0
JOBS=2
ONLY_TARGET=0
SKIP_RUN=0
BENCH_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            if [[ $# -lt 2 ]]; then
                echo "[ERROR] --target requires an executable name (e.g., bench_gemv_v1)" >&2
                exit 1
            fi
            TARGET="$2"
            TARGET_SET=1
            shift 2
            ;;
        --target=*)
            TARGET="${1#*=}"
            TARGET_SET=1
            shift
            ;;
        --jobs|-j)
            if [[ $# -lt 2 ]]; then
                echo "[ERROR] --jobs requires 1 or 2" >&2
                exit 1
            fi
            JOBS="$2"
            shift 2
            ;;
        --jobs=*)
            JOBS="${1#*=}"
            shift
            ;;
        --only-target)
            ONLY_TARGET=1
            shift
            ;;
        --skip-run)
            SKIP_RUN=1
            shift
            ;;
        --ncu)
            RUN_NCU=1
            shift
            ;;
        --)
            shift
            BENCH_ARGS+=("$@")
            break
            ;;
        bench_*)
            if [[ "$TARGET_SET" -eq 0 ]]; then
                TARGET="$1"
                TARGET_SET=1
            else
                BENCH_ARGS+=("$1")
            fi
            shift
            ;;
        *)
            BENCH_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ "$JOBS" != "1" && "$JOBS" != "2" ]]; then
    echo "[ERROR] --jobs must be 1 or 2 (got '$JOBS') to protect 15 GiB WSL2 RAM." >&2
    exit 1
fi

echo "================================================================================"
echo "[0/5] Pre-Build Safety Gate: WSL2 RAM & init.scope OOM Check"
echo "================================================================================"
free -h
OOM_EVENTS_FILE="/sys/fs/cgroup/init.scope/memory.events"
if [[ -r "$OOM_EVENTS_FILE" ]]; then
    cat "$OOM_EVENTS_FILE"
    OOM_KILL="$(awk '$1=="oom_kill"{print $2}' "$OOM_EVENTS_FILE")"
    if [[ "${OOM_KILL:-0}" != "0" ]]; then
        echo "[FAIL] init.scope oom_kill=$OOM_KILL != 0! WSL2 cgroup is poisoned; aborting build." >&2
        exit 1
    fi
    echo "[PASS] init.scope oom_kill=0."
else
    echo "[WARN] Cannot read $OOM_EVENTS_FILE"
fi

echo ""
echo "================================================================================"
if [[ "$WIN_ROOT" != "$WSL_ROOT" ]]; then
    echo "[1/5] Syncing source workspace ($WIN_ROOT) -> native ext4 ($WSL_ROOT)"
    echo "================================================================================"
    mkdir -p "$WSL_ROOT"
    rsync -a --delete \
        --exclude='build/' \
        --exclude='.git/' \
        --exclude='models/' \
        --exclude='*.ncu-rep' \
        --exclude='*.nsys-rep' \
        --exclude='*.log' \
        "$WIN_ROOT/" "$WSL_ROOT/"
else
    echo "[1/5] Using in-place workspace ($WSL_ROOT)"
    echo "================================================================================"
fi

# Ensure LF line endings and executable bit on shell scripts
sed -i 's/\r$//' "$WSL_ROOT/env.sh" "$WSL_ROOT/scripts/"*.sh 2>/dev/null || true
chmod +x "$WSL_ROOT/env.sh" "$WSL_ROOT/scripts/"*.sh 2>/dev/null || true

cd "$WSL_ROOT"
if [[ -f "$WSL_ROOT/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$WSL_ROOT/env.sh"
fi

echo ""
echo "================================================================================"
echo "[2/5] Configuring & Clean-Building with CMake + Ninja (sm_120a, -j${JOBS}, ptxas -v)"
echo "================================================================================"
cmake -S "$WSL_ROOT" -B "$WSL_ROOT/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=120a \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-14

PTXAS_LOG="$WSL_ROOT/build/ptxas_build.log"
BUILD_CMD=(cmake --build "$WSL_ROOT/build" --clean-first "-j${JOBS}" --verbose)
if [[ "$ONLY_TARGET" -eq 1 ]]; then
    BUILD_CMD+=(--target qwen4_sm120 "$TARGET")
fi
# Force clean-first so every compiled kernel emits fresh ptxas -v resource reports
"${BUILD_CMD[@]}" 2>&1 | tee "$PTXAS_LOG"

echo ""
echo "================================================================================"
echo "[3/5] Gate Check: ptxas -v Resource Audit (MUST be 0 B stack / 0 B spill)"
echo "================================================================================"
python3 - "$PTXAS_LOG" <<'PYEOF'
import re
import shutil
import subprocess
import sys

log_path = sys.argv[1]
text = open(log_path, "r", encoding="utf-8", errors="replace").read()
lines = text.splitlines()

cxxfilt = shutil.which("c++filt")
def demangle(sym: str) -> str:
    if not cxxfilt:
        return sym
    try:
        out = subprocess.check_output([cxxfilt, sym], text=True, stderr=subprocess.DEVNULL).strip()
        # Strip '(anonymous namespace)::' before trimming function parameter list
        out = out.replace("(anonymous namespace)::", "")
        # Trim parameter list while preserving template args <...>
        depth = 0
        for i, ch in enumerate(out):
            if ch == "<":
                depth += 1
            elif ch == ">":
                depth = max(0, depth - 1)
            elif ch == "(" and depth == 0:
                out = out[:i]
                break
        # Drop leading return type if present (e.g. 'void foo')
        parts = out.split()
        return parts[-1] if parts else sym
    except Exception:
        return sym

kernels = []
cur = None
for line in lines:
    m_entry = re.search(r"Compiling entry function '([^']+)' for '([^']+)'", line)
    if m_entry:
        if cur:
            kernels.append(cur)
        cur = {
            "name": m_entry.group(1),
            "pretty": demangle(m_entry.group(1)),
            "arch": m_entry.group(2),
            "stack": None,
            "spill_stores": None,
            "spill_loads": None,
            "regs": None,
            "barriers": 0,
            "smem": 0,
            "cmem": "",
            "raw": [line.strip()],
        }
        continue
    if cur is not None:
        m_stack = re.search(
            r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads",
            line,
        )
        if m_stack:
            cur["raw"].append(line.strip())
            cur["stack"] = int(m_stack.group(1))
            cur["spill_stores"] = int(m_stack.group(2))
            cur["spill_loads"] = int(m_stack.group(3))
            continue
        if "ptxas info" in line:
            if "bytes gmem" in line:
                continue
            cur["raw"].append(line.strip())
            m_reg = re.search(r"Used\s+(\d+)\s+registers", line)
            if m_reg:
                cur["regs"] = int(m_reg.group(1))
            m_bar = re.search(r"(\d+)\s+barriers?", line)
            if m_bar:
                cur["barriers"] = int(m_bar.group(1))
            m_smem = re.search(r"(\d+)\s+bytes smem", line)
            if m_smem:
                cur["smem"] = int(m_smem.group(1))
            m_cmem = re.search(r"(\d+\s+bytes cmem\[\d+\](?:,\s*\d+\s+bytes cmem\[\d+\])*)", line)
            if m_cmem:
                cur["cmem"] = m_cmem.group(1)

if cur:
    kernels.append(cur)

if not kernels:
    print("[FAIL] No ptxas info lines found in build log! Check --ptxas-options=-v.")
    sys.exit(1)

failed = False
print(
    f"{'Kernel':<64} | {'Arch':<7} | {'Regs':>4} | {'SMEM':>7} | {'Bar':>3} | "
    f"{'Stack':>5} | {'SpillSt':>7} | {'SpillLd':>7} | Gate"
)
print("-" * 133)
for k in kernels:
    st = k["stack"] if k["stack"] is not None else -1
    sp_st = k["spill_stores"] if k["spill_stores"] is not None else -1
    sp_ld = k["spill_loads"] if k["spill_loads"] is not None else -1
    regs = k["regs"] if k["regs"] is not None else -1
    ok = (st == 0 and sp_st == 0 and sp_ld == 0 and k["arch"] == "sm_120a")
    if not ok:
        failed = True
    short_name = k["pretty"]
    if len(short_name) > 64:
        short_name = "..." + short_name[-61:]
    print(
        f"{short_name:<64} | {k['arch']:<7} | {regs:>4} | {k['smem']:>6}B | {k['barriers']:>3} | "
        f"{st:>4}B | {sp_st:>6}B | {sp_ld:>6}B | {'PASS' if ok else 'FAIL'}"
    )

print("\n--- Raw ptxas -v reports (core kernels) ---")
for k in kernels:
    if "l2_flush_kernel" in k["name"]:
        continue
    print(f"  [{k['pretty']}]")
    for rline in k["raw"]:
        print("    " + rline)

if failed:
    print("\n[FAIL] ptxas gate violated (non-zero stack/spill or wrong arch != sm_120a)!")
    sys.exit(1)
print("\n[PASS] All compiled kernels verified on sm_120a with 0 B stack frame, 0 B spill stores, 0 B spill loads.")
PYEOF

echo ""
echo "================================================================================"
echo "[4/5] Red-Line Audit: Zero Third-Party Kernel Libraries in libqwen4_sm120.a"
echo "================================================================================"
CORE_LIB="$WSL_ROOT/build/libqwen4_sm120.a"
if [[ ! -f "$CORE_LIB" ]]; then
    echo "[FAIL] Missing $CORE_LIB"
    exit 1
fi

echo "--- Undefined symbols in libqwen4_sm120.a (nm -u) ---"
nm -u "$CORE_LIB"

FORBIDDEN_PATTERN='cublas|cudnn|cutlass|flashinfer'
if nm "$CORE_LIB" 2>/dev/null | grep -iE "$FORBIDDEN_PATTERN"; then
    echo "[FAIL] Forbidden third-party library symbol found in $CORE_LIB (nm)!"
    exit 1
fi
if readelf -Ws "$CORE_LIB" 2>/dev/null | grep -iE "$FORBIDDEN_PATTERN"; then
    echo "[FAIL] Forbidden third-party library symbol found in $CORE_LIB (readelf)!"
    exit 1
fi
echo "[PASS] libqwen4_sm120.a is clean: ZERO cublas/cudnn/cutlass/flashinfer symbols."

if [[ "$SKIP_RUN" -eq 1 ]]; then
    echo ""
    echo "[SKIP] --skip-run specified; skipping benchmark execution."
    exit 0
fi

TARGET_BIN="$WSL_ROOT/build/$TARGET"
if [[ ! -x "$TARGET_BIN" ]]; then
    echo "[FAIL] Target binary not found or not executable: $TARGET_BIN"
    exit 1
fi

echo ""
echo "================================================================================"
echo "[5/5] Running Iron Judge: $TARGET ${BENCH_ARGS[*]:-}"
echo "================================================================================"
if [[ ${#BENCH_ARGS[@]} -gt 0 ]]; then
    "$TARGET_BIN" "${BENCH_ARGS[@]}"
else
    "$TARGET_BIN"
fi

if [[ "$RUN_NCU" -eq 1 ]]; then
    case "$TARGET" in
        bench_gemv_v0)
            NCU_KERNEL_REGEX="regex:gemv_bf16_v0_naive_kernel"
            ;;
        bench_gemv_v1)
            NCU_KERNEL_REGEX="regex:gemv_bf16_v1_coalesced_kernel"
            ;;
        bench_gemv_v2)
            NCU_KERNEL_REGEX="regex:gemv_bf16_v2_vec128_kernel"
            ;;
        bench_gemv_v3)
            NCU_KERNEL_REGEX="regex:gemv_bf16_v3_shuffle_kernel"
            ;;
        bench_gemv_v4)
            NCU_KERNEL_REGEX="regex:gemv_bf16_v4_.*_kernel"
            ;;
        bench_gemv_v5)
            NCU_KERNEL_REGEX="regex:gemv_(fp8|nvfp4)_.*_kernel"
            ;;
        *)
            NCU_KERNEL_REGEX="regex:gemv_bf16_.*_kernel"
            ;;
    esac
    echo ""
    echo "================================================================================"
    echo "[NCU] Profiling $TARGET ($NCU_KERNEL_REGEX, Cold L2)"
    echo "================================================================================"
    NCU_BIN="${CUDA_HOME}/bin/ncu"
    if [[ ! -x "$NCU_BIN" ]]; then
        NCU_BIN="$(command -v ncu || true)"
    fi
    if [[ -z "$NCU_BIN" ]]; then
        echo "[WARN] ncu binary not found."
        exit 0
    fi
    NCU_LOG="$WSL_ROOT/build/ncu_${TARGET}.log"
    set +e
    "$NCU_BIN" \
        --kernel-name "$NCU_KERNEL_REGEX" \
        --section SpeedOfLight \
        --section MemoryWorkloadAnalysis \
        --section Occupancy \
        --section WarpStateStats \
        --section LaunchStats \
        --metrics "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio,smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active" \
        "$TARGET_BIN" --ncu-mode 2>&1 | tee "$NCU_LOG"
    NCU_RC=${PIPESTATUS[0]}
    set -e
    if grep -q "ERR_NVGPUCTRPERM" "$NCU_LOG"; then
        echo ""
        echo "[NCU BLOCKED] ERR_NVGPUCTRPERM: GPU Performance Counters are restricted by the Windows NVIDIA driver."
        echo "To enable on Windows host: NVIDIA Control Panel -> Developer -> Manage GPU Performance Counters -> Allow access to all users."
        exit "$NCU_RC"
    fi
    exit "$NCU_RC"
fi
