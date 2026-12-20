#!/usr/bin/env bash
# MoreLFlow ROCm on-card validation, one command:
#
#   scripts/rocm_validate.sh [--arch gfx1100] [--quick|--full]
#       [--target-tok-s N] [--no-target] [--skip-pytorch]
#       [--require-pytorch] [--with-bench-timing] [--no-clean]
#       [--keep-rocm-path] [--out-dir DIR]
#
# W7900D = gfx1100 (default), MI300X = gfx942. Run from anywhere;
# the repo root is derived from this script's location.
#
# Steps (fail-fast: first failure stops the run, logs + a summary
# report land in a timestamped directory):
#   0 preflight   git state, GPU/tool visibility (recorded, not gated)
#   1 build       ROCm prefix AUTODISCOVERY: ROCM_PATH is unset for
#                 the build (unless --keep-rocm-path) so the pip-SDK
#                 layout must be found by build.rs alone; the
#                 "ROCm prefix ... (source)" cargo warning is grepped
#                 from the log and recorded. `cargo clean -p
#                 morel-flow` first (unless --no-clean) so the
#                 warning is really re-emitted and kernels rebuild.
#   2 self-test   --check-self-test (pure JSON/accounting logic)
#   3 check       rocm_train_step --check --require-rocm (model +
#                 per-kernel CPU oracle + packed optimizer + graph;
#                 JSON summary parsed, not_run counts as failure)
#   4 sweeps      MOREL_FLOW_GEMM_CFG tiers and MOREL_FLOW_DELTA_CFG
#                 variants, ONE PROCESS PER VALUE (both overrides
#                 are read once per process). --quick: tiled +
#                 default/lean only. --full (default): every tier.
#   5 bench       rocm_bench --check-only (second correctness oracle;
#                 --with-bench-timing adds the long timing suite)
#   6 graph       --graph-check --require-rocm (model micro-batch
#                 capture/replay vs uncaptured grads)
#   7 throughput  --train --fused, main caliber (seq2048 mb8
#                 accum16, bf16 Linear, warmup 3 + timed 10 +
#                 segmented 3, --profile). --full also runs the
#                 composed path for comparison.
#   7b occupancy  rocprofv3/rocprof kernel stats + rocminfo dump
#                 when available (diagnostic, never gating; a
#                 missing profiler is a recorded SKIP, a failing
#                 one a recorded diagnostic FAIL, neither stops
#                 the correctness verdict). MF_SKIP_OCCUPANCY=1
#                 skips it explicitly.
#   8 pytorch     benchmarks/pytorch_rocm_baseline.py --mode train,
#                 eager then --compile, same caliber. Skipped with
#                 a recorded reason if torch or the model dir is
#                 absent (unless --require-pytorch).
#   9 report      summary.md in the log directory.
#
# Every step runs under `timeout` (per-step budgets below, override
# via MF_TIMEOUT_<STEP> env vars). Exit codes: 0 = all correctness
# gates passed AND throughput target met (or --no-target);
# 1 = a step failed; 3 = correctness passed but tok/s below target
# (NOT READY to take over training); 2 = usage/preflight error.
#
# ---------------------------------------------------------------------
# Short-run pass criteria (all must hold before MoreLFlow may take
# over training; see docs/ROCM_VALIDATION.md for the full list):
#   * steps 1-6 green, including every GEMM tier and delta variant
#     that will be enabled in the training run (a tier that was not
#     swept stays disabled);
#   * step 7 tok/s >= --target-tok-s (default 30000, the W7900D
#     target) at the main caliber, fused path, synthetic pre-uploaded
#     ids (real-data H2D/pinned-memory cost is NOT in this number);
#   * allocator peak + model/optimizer footprint leaves VRAM
#     headroom next to whatever else shares the card;
#   * checkpoint import alignment (separate converter work line):
#     same batch loss/grad-norm vs PyTorch within tolerance.
# A tok/s number from this script is a short synthetic run, not a
# training-throughput claim; sustained rate, data pipeline and
# checkpoint cadence are measured after the switch, on real data.
#
# Checkpoint-boundary switch order (do not improvise):
#   1. PyTorch resumes first and reaches a checkpoint boundary;
#      checkpoint (model+optimizer+step+data cursor) is written,
#      fsynced and hash-verified. That checkpoint is the rollback
#      point and stays untouched until the switch is proven.
#   2. This validation runs in parallel ONLY if VRAM headroom is
#      proven (check rocm-smi first; the short runs allocate a full
#      290M model + optimizer). Same-card parallel validation that
#      OOMs or stalls the resumed training is worse than waiting
#      for a pause or a second card.
#   3. Criteria above all green -> stop PyTorch AFTER a checkpoint
#      boundary (never mid-step), import that checkpoint into
#      MoreLFlow, verify param/moment/step/lr/data-cursor alignment
#      and one-step loss/grad-norm vs PyTorch on the same batch.
#   4. Shadow-run a few steps, watch loss/grad-norm/allocator stats,
#      keep the PyTorch resume command ready. Any NaN, loss jump or
#      allocator growth -> roll back to the step-1 checkpoint under
#      PyTorch and debug offline; do not "train through" a bad switch.
# ---------------------------------------------------------------------
set -u
set -o pipefail

ARCH="${MOREL_FLOW_ARCH:-gfx1100}"
MODE="full"
TARGET_TOK_S=30000
SKIP_PYTORCH=0
REQUIRE_PYTORCH=0
BENCH_TIMING=0
DO_CLEAN=1
KEEP_ROCM_PATH=0
OUT_DIR=""

while [ $# -gt 0 ]; do
    case "$1" in
        --arch) ARCH="$2"; shift 2 ;;
        --quick) MODE="quick"; shift ;;
        --full) MODE="full"; shift ;;
        --target-tok-s) TARGET_TOK_S="$2"; shift 2 ;;
        --no-target) TARGET_TOK_S=0; shift ;;
        --skip-pytorch) SKIP_PYTORCH=1; shift ;;
        --require-pytorch) REQUIRE_PYTORCH=1; shift ;;
        --with-bench-timing) BENCH_TIMING=1; shift ;;
        --no-clean) DO_CLEAN=0; shift ;;
        --keep-rocm-path) KEEP_ROCM_PATH=1; shift ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT" || exit 2

command -v cargo >/dev/null 2>&1 || export PATH="$HOME/.cargo/bin:$PATH"
for tool in cargo timeout tee; do
    command -v "$tool" >/dev/null 2>&1 || {
        echo "preflight: required tool '$tool' not on PATH" >&2; exit 2; }
done
PYTHON="${PYTHON:-python3}"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/rocm-validation-$STAMP}"
mkdir -p "$OUT_DIR" || exit 2
REPORT="$OUT_DIR/summary.md"
STEP_RESULTS="$OUT_DIR/steps.tsv"
: > "$STEP_RESULTS"

COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
    COMMIT="$COMMIT-dirty"
fi
export MOREL_FLOW_COMMIT="$COMMIT"
export MOREL_FLOW_ARCH="$ARCH"

BIN_TRAIN="$REPO_ROOT/target/release/examples/rocm_train_step"
BIN_BENCH="$REPO_ROOT/target/release/examples/rocm_bench"
FAILED_STEP=""
TOK_PER_S=""

log() { printf '[rocm_validate] %s\n' "$*"; }

record() { # name status detail
    printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$STEP_RESULTS"
    log "$1: $2 $3"
}

# run_step NAME TIMEOUT_SECONDS LOGFILE -- CMD...
# Returns the command's exit code; output is teed to the log file.
run_step() {
    local name="$1" budget="$2" logfile="$3"
    shift 3
    [ "$1" = "--" ] && shift
    log "step $name (timeout ${budget}s): $*"
    timeout -k 10s "${budget}s" "$@" 2>&1 | tee "$logfile"
    local code=${PIPESTATUS[0]}
    if [ "$code" -eq 124 ]; then
        record "$name" "FAIL" "timed out after ${budget}s (log: $logfile)"
    elif [ "$code" -ne 0 ]; then
        record "$name" "FAIL" "exit $code (log: $logfile)"
    else
        record "$name" "PASS" "(log: $logfile)"
    fi
    return "$code"
}

write_report() {
    local verdict="$1"
    {
        echo "# MoreLFlow ROCm validation — $STAMP"
        echo
        echo "- arch: \`$ARCH\`  mode: $MODE  commit: \`$COMMIT\`"
        echo "- verdict: **$verdict**"
        if [ -n "$TOK_PER_S" ]; then
            echo "- short-run throughput (fused, synthetic ids): $TOK_PER_S tok/s (target: $TARGET_TOK_S)"
        fi
        echo
        echo "| step | status | detail |"
        echo "|---|---|---|"
        while IFS="$(printf '\t')" read -r n s d; do
            echo "| $n | $s | $d |"
        done < "$STEP_RESULTS"
        echo
        echo "Logs: \`$OUT_DIR\`. Criteria and switch order:"
        echo "docs/ROCM_VALIDATION.md + header of scripts/rocm_validate.sh."
        echo "A short synthetic tok/s is not a sustained-training claim."
    } > "$REPORT"
    log "report: $REPORT"
}

fail_fast() { # step-name
    FAILED_STEP="$1"
    write_report "FAIL at step $FAILED_STEP — do not switch training"
    exit 1
}

# Extract a numeric field from the last JSON line containing "mode".
json_field() { # logfile field
    grep '"mode"' "$1" | tail -n 1 | \
        sed -n "s/.*\"$2\": *\\([0-9][0-9.]*\\).*/\\1/p"
}

# ---------------------------------------------------------------- 0
{
    echo "date: $(date -Is)"
    echo "arch: $ARCH mode: $MODE commit: $COMMIT"
    echo "git status:"; git status --short 2>/dev/null || true
    echo "ROCM_PATH env: ${ROCM_PATH:-<unset>}"
    for tool in hipcc hipconfig rocminfo rocm-smi; do
        if command -v "$tool" >/dev/null 2>&1; then
            echo "== $tool =="
            timeout -k 5s 30s "$tool" --version 2>&1 | head -n 5 || true
        else
            echo "$tool: not on PATH"
        fi
    done
    if command -v rocm-smi >/dev/null 2>&1; then
        timeout -k 5s 30s rocm-smi 2>&1 | head -n 40 || true
    fi
} > "$OUT_DIR/00-preflight.log" 2>&1
record "preflight" "PASS" "(log: $OUT_DIR/00-preflight.log)"

# ---------------------------------------------------------------- 1
if [ "$DO_CLEAN" -eq 1 ]; then
    run_step "clean" "${MF_TIMEOUT_CLEAN:-300}" "$OUT_DIR/01-clean.log" -- \
        cargo clean -p morel-flow --release || fail_fast clean
fi
BUILD_ENV=(env)
if [ "$KEEP_ROCM_PATH" -eq 0 ]; then
    BUILD_ENV+=( -u ROCM_PATH )
    log "build: ROCM_PATH unset on purpose (autodiscovery check)"
fi
run_step "build" "${MF_TIMEOUT_BUILD:-1800}" "$OUT_DIR/02-build.log" -- \
    "${BUILD_ENV[@]}" "MOREL_FLOW_ARCH=$ARCH" cargo build --release --features rocm \
    --example rocm_train_step --example rocm_bench || fail_fast build
PREFIX_LINE="$(grep -m1 'ROCm prefix' "$OUT_DIR/02-build.log" || true)"
if [ -n "$PREFIX_LINE" ]; then
    record "build-prefix" "PASS" "$PREFIX_LINE"
elif [ "$DO_CLEAN" -eq 0 ]; then
    record "build-prefix" "SKIP" "warning not re-emitted (cached build, --no-clean)"
else
    record "build-prefix" "FAIL" "no 'ROCm prefix' warning in build log"
    fail_fast build-prefix
fi
# Runtime loader path: build.rs now bakes the selected prefix's
# lib dir into the binaries as rpath, so a pip-SDK prefix works
# without LD_LIBRARY_PATH. The export below stays as
# belt-and-braces (e.g. MOREL_FLOW_NO_RPATH=1 builds); the rpath
# check records what the binary actually carries.
ROCM_PREFIX="$(printf '%s' "$PREFIX_LINE" | sed -n 's/.*ROCm prefix \([^ ]*\) (.*/\1/p')"
[ -z "$ROCM_PREFIX" ] && ROCM_PREFIX="${ROCM_PATH:-}"
if [ -n "$ROCM_PREFIX" ]; then
    export LD_LIBRARY_PATH="$ROCM_PREFIX/lib:$ROCM_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    record "loader-path" "PASS" "LD_LIBRARY_PATH prepended with $ROCM_PREFIX/lib{,64}"
fi
[ -x "$BIN_TRAIN" ] && [ -x "$BIN_BENCH" ] || {
    record "build-binaries" "FAIL" "example binaries missing after build"
    fail_fast build-binaries
}
if command -v readelf >/dev/null 2>&1; then
    RUNPATH_LINE="$(readelf -d "$BIN_TRAIN" 2>/dev/null | grep -iE 'rpath|runpath' | head -n 1 || true)"
    if [ -n "$RUNPATH_LINE" ]; then
        record "build-rpath" "PASS" "$RUNPATH_LINE"
    else
        record "build-rpath" "SKIP" "no RPATH/RUNPATH in $BIN_TRAIN (MOREL_FLOW_NO_RPATH build?); LD_LIBRARY_PATH fallback in effect"
    fi
else
    record "build-rpath" "SKIP" "readelf not on PATH"
fi

# ---------------------------------------------------------------- 2-3
run_step "check-self-test" "${MF_TIMEOUT_SELFTEST:-120}" \
    "$OUT_DIR/03-self-test.log" -- \
    "$BIN_TRAIN" --check-self-test || fail_fast check-self-test

run_step "check-auto" "${MF_TIMEOUT_CHECK:-600}" \
    "$OUT_DIR/04-check-auto.log" -- \
    "$BIN_TRAIN" --check --require-rocm || fail_fast check-auto

# ---------------------------------------------------------------- 4
if [ "$MODE" = "quick" ]; then
    GEMM_CFGS="tiled"
    DELTA_CFGS="lean"
else
    GEMM_CFGS="tiled 64x64 128x64 64x128 128x128"
    DELTA_CFGS="lean lean-fwd lean-bwd"
fi
for cfg in $GEMM_CFGS; do
    run_step "check-gemm-$cfg" "${MF_TIMEOUT_CHECK:-600}" \
        "$OUT_DIR/05-check-gemm-$cfg.log" -- \
        env "MOREL_FLOW_GEMM_CFG=$cfg" "$BIN_TRAIN" --check --require-rocm \
        || fail_fast "check-gemm-$cfg"
done
for cfg in $DELTA_CFGS; do
    run_step "check-delta-$cfg" "${MF_TIMEOUT_CHECK:-600}" \
        "$OUT_DIR/06-check-delta-$cfg.log" -- \
        env "MOREL_FLOW_DELTA_CFG=$cfg" "$BIN_TRAIN" --check --require-rocm \
        || fail_fast "check-delta-$cfg"
done

# ---------------------------------------------------------------- 5-6
if [ "$BENCH_TIMING" -eq 1 ]; then
    run_step "rocm-bench" "${MF_TIMEOUT_BENCH:-3600}" \
        "$OUT_DIR/07-rocm-bench.log" -- "$BIN_BENCH" || fail_fast rocm-bench
else
    run_step "rocm-bench-check" "${MF_TIMEOUT_BENCH:-900}" \
        "$OUT_DIR/07-rocm-bench-check.log" -- \
        "$BIN_BENCH" --check-only || fail_fast rocm-bench-check
fi

run_step "graph-check" "${MF_TIMEOUT_GRAPH:-600}" \
    "$OUT_DIR/08-graph-check.log" -- \
    "$BIN_TRAIN" --graph-check --require-rocm || fail_fast graph-check

# ---------------------------------------------------------------- 7
run_step "train-fused" "${MF_TIMEOUT_TRAIN:-1800}" \
    "$OUT_DIR/09-train-fused.log" -- \
    "$BIN_TRAIN" --train --fused --warmup-steps 3 --timed-steps 10 \
    --segment-steps 3 --profile || fail_fast train-fused
TOK_PER_S="$(json_field "$OUT_DIR/09-train-fused.log" tok_per_s)"
if [ -z "$TOK_PER_S" ]; then
    record "train-fused-tok-s" "FAIL" "no tok_per_s in train JSON"
    fail_fast train-fused-tok-s
fi
record "train-fused-tok-s" "PASS" "$TOK_PER_S tok/s (short synthetic run)"

if [ "$MODE" = "full" ]; then
    run_step "train-composed" "${MF_TIMEOUT_TRAIN:-1800}" \
        "$OUT_DIR/10-train-composed.log" -- \
        "$BIN_TRAIN" --train --warmup-steps 3 --timed-steps 10 \
        --segment-steps 3 || fail_fast train-composed
    COMPOSED_TOK="$(json_field "$OUT_DIR/10-train-composed.log" tok_per_s)"
    record "train-composed-tok-s" "PASS" "${COMPOSED_TOK:-unknown} tok/s (comparison only)"
fi

# ---------------------------------------------------------------- 7b
# Occupancy / kernel-resource diagnostics. Never gating: the
# correctness + throughput verdict above stands on its own; this
# step only collects the evidence (per-kernel duration/occupancy
# where the profiler reports it, CU/arch dump) that kernel tuning
# needs. Missing tools are a recorded SKIP with the reason, not a
# silent absence.
OCC_LOG="$OUT_DIR/10b-occupancy.log"
if [ "${MF_SKIP_OCCUPANCY:-0}" = "1" ]; then
    record "occupancy" "SKIP" "MF_SKIP_OCCUPANCY=1"
else
    {
        echo "date: $(date -Is)"
        if command -v rocminfo >/dev/null 2>&1; then
            echo "== rocminfo =="
            timeout -k 5s 60s rocminfo 2>&1 || echo "rocminfo failed (exit $?)"
        else
            echo "rocminfo: not on PATH (CU count / arch dump unavailable)"
        fi
        if command -v rocm-smi >/dev/null 2>&1; then
            echo "== rocm-smi --showuse --showmemuse =="
            timeout -k 5s 60s rocm-smi --showuse --showmemuse 2>&1 || echo "rocm-smi failed (exit $?)"
        else
            echo "rocm-smi: not on PATH"
        fi
    } > "$OCC_LOG" 2>&1
    # Short profiled train run: warmup 1 + timed 2, no segmented
    # steps. Profiler flag spellings differ across ROCm versions;
    # whichever tool exists is tried and its raw output preserved.
    OCC_CMD=()
    if command -v rocprofv3 >/dev/null 2>&1; then
        OCC_CMD=(rocprofv3 --kernel-trace --stats
                 --output-directory "$OUT_DIR/occupancy-rocprofv3" --
                 "$BIN_TRAIN" --train --fused --warmup-steps 1
                 --timed-steps 2 --segment-steps 0)
    elif command -v rocprof >/dev/null 2>&1; then
        OCC_CMD=(rocprof --stats -o "$OUT_DIR/occupancy-rocprof.csv" --
                 "$BIN_TRAIN" --train --fused --warmup-steps 1
                 --timed-steps 2 --segment-steps 0)
    fi
    if [ "${#OCC_CMD[@]}" -eq 0 ]; then
        echo "rocprofv3/rocprof: not on PATH (kernel occupancy unavailable)" >> "$OCC_LOG"
        record "occupancy" "SKIP" "no rocprofv3/rocprof on PATH; rocminfo dump in $OCC_LOG"
    else
        log "step occupancy (timeout ${MF_TIMEOUT_OCCUPANCY:-900}s): ${OCC_CMD[*]}"
        timeout -k 10s "${MF_TIMEOUT_OCCUPANCY:-900}s" "${OCC_CMD[@]}" >> "$OCC_LOG" 2>&1
        OCC_CODE=$?
        if [ "$OCC_CODE" -eq 0 ]; then
            record "occupancy" "PASS" "profiler output in $OUT_DIR (log: $OCC_LOG)"
        else
            record "occupancy" "FAIL" "profiler exit $OCC_CODE (diagnostic only, not gating; log: $OCC_LOG)"
        fi
    fi
fi

# ---------------------------------------------------------------- 8
if [ "$SKIP_PYTORCH" -eq 1 ]; then
    record "pytorch-baseline" "SKIP" "--skip-pytorch"
else
    BASELINE="$REPO_ROOT/benchmarks/pytorch_rocm_baseline.py"
    MODEL_DIR="${MOREL_BAKEOFF_DIR:-$REPO_ROOT/../morel-bakeoff}"
    if [ ! -f "$BASELINE" ]; then
        record "pytorch-baseline" "SKIP" "benchmarks/pytorch_rocm_baseline.py absent"
        [ "$REQUIRE_PYTORCH" -eq 1 ] && fail_fast pytorch-baseline
    elif ! timeout -k 5s 120s "$PYTHON" -c 'import torch; assert torch.cuda.is_available()' \
            > "$OUT_DIR/11-pytorch-probe.log" 2>&1; then
        record "pytorch-baseline" "SKIP" "torch/ROCm GPU not importable (log: $OUT_DIR/11-pytorch-probe.log)"
        [ "$REQUIRE_PYTORCH" -eq 1 ] && fail_fast pytorch-baseline
    elif [ ! -f "$MODEL_DIR/model.py" ]; then
        record "pytorch-baseline" "SKIP" "model.py not found under $MODEL_DIR (set MOREL_BAKEOFF_DIR)"
        [ "$REQUIRE_PYTORCH" -eq 1 ] && fail_fast pytorch-baseline
    else
        run_step "pytorch-eager" "${MF_TIMEOUT_PYTORCH:-1800}" \
            "$OUT_DIR/11-pytorch-eager.log" -- \
            "$PYTHON" "$BASELINE" --mode train --model-dir "$MODEL_DIR" \
            || fail_fast pytorch-eager
        run_step "pytorch-compile" "${MF_TIMEOUT_PYTORCH_COMPILE:-3600}" \
            "$OUT_DIR/12-pytorch-compile.log" -- \
            "$PYTHON" "$BASELINE" --mode train --compile \
            --warmup-steps 5 --model-dir "$MODEL_DIR" \
            || fail_fast pytorch-compile
        EAGER_TOK="$(json_field "$OUT_DIR/11-pytorch-eager.log" tok_per_s)"
        COMPILE_TOK="$(json_field "$OUT_DIR/12-pytorch-compile.log" tok_per_s)"
        record "pytorch-tok-s" "PASS" \
            "eager ${EAGER_TOK:-unknown} compile ${COMPILE_TOK:-unknown} tok/s"
    fi
fi

# ---------------------------------------------------------------- 9
if [ "$TARGET_TOK_S" -gt 0 ]; then
    # Integer compare on the truncated tok/s value.
    TOK_INT="${TOK_PER_S%%.*}"
    if [ "${TOK_INT:-0}" -lt "$TARGET_TOK_S" ]; then
        record "throughput-target" "FAIL" \
            "$TOK_PER_S < $TARGET_TOK_S tok/s — correctness green, NOT READY"
        write_report "NOT READY (throughput below target)"
        exit 3
    fi
    record "throughput-target" "PASS" "$TOK_PER_S >= $TARGET_TOK_S tok/s"
fi
write_report "PASS (correctness gates + throughput target; see criteria)"
exit 0
