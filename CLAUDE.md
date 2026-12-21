# `qwen4-sm120` Agent Instructions (Cross-Tool Shim)

> **Single Source of Truth**: Do NOT duplicate project rules here. All engineering invariants, architecture boundaries, and settled decisions live in the canonical docs below.

## Read First
1. **[`AGENTS.md`](AGENTS.md)** — Hard engineering red lines (zero third-party kernel libs, `sm_120a` discipline, `0 B stack / 0 spill`, Windows↔WSL2 sync & Build/GPU lock, privacy & code hygiene, and `LEARNING_TREE.md` teaching protocol).
2. **[`ARCHITECTURE.md`](ARCHITECTURE.md)** — Repo Map, module boundaries, link topology, mechanical invariants, and explicit Non-Goals (single-user multi-session 128K design).
3. **[`docs/DECISIONS.md`](docs/DECISIONS.md)** — Settled ADRs (do not re-litigate without new hardware evidence).
4. **[`HANDOFF.md`](HANDOFF.md)** — Hardware ceilings (RTX 5060 Ti 16 GB), Qwen4-35B-A3B tensor dimensions, and toolchain setup (`env.sh`).

## Mandatory Deterministic Checks (Run Before Finishing Any Change)
```bash
# Fast CPU-only architectural & code-hygiene harness (<1s, actionable fix hints)
python3 scripts/check_repo_harness.py

# Full repository lint, zero-cuBLAS audit, privacy/secret scan & harness gate
bash scripts/lint_all.sh

# Build-time ptxas 0-spill & nm/ldd zero-cuBLAS / zero-exit parser self-test
python3 scripts/ci_check_ptxas_and_symbols.py --self-test
```

## Non-Negotiable Reminders
- **Canonical source**: Edit ONLY in `<repo-root>`; never edit the WSL2 build mirror (`$QWEN4_ROOT`) directly or modify read-only `$QWEN4_BENCH_DIR`.
- **Resource lock**: Never exceed `-j2` for `nvcc` builds or run concurrent GPU jobs (15 GiB WSL2 RAM / 16 GB WDDM VRAM).
- **Context hygiene**: Do NOT read `docs/archive/` by default — rely on `AGENTS.md`, `ARCHITECTURE.md`, and `docs/DECISIONS.md` for current truth.
- **Code hygiene**: Never write process jargon (`Phase N`, `P0..P9`, `Wave N`), `exit()` in `include/` or `kernels/`, hardcoded `36` SM / `32 MiB` L2 constants in runtime code, or private local paths.
- **Opt-in pre-commit hook**: `bash scripts/install_git_hooks.sh`
