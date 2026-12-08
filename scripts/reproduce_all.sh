#!/usr/bin/env bash
# Reproduce experiments, tables, and figures with the recorded configurations.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN=python3
MODEL_ROOT=./models
DATA_DIR=./data
RUNS_DIR=./results
OUTPUT_DIR=./figures
STAGE=all
DRY_RUN=0

usage() {
    cat <<'USAGE'
Usage: bash scripts/reproduce_all.sh [options]
  --model-root PATH   Checkpoint root (default: ./models)
  --data-dir PATH     Evaluation data (default: ./data)
  --runs-dir PATH     Experimental JSON and tables (default: ./results)
  --output-dir PATH   PDF and PNG figures (default: ./figures)
  --python COMMAND   Python executable (default: python3)
  --stage NAME       all, smoke, experiments, or reports (default: all)
  --dry-run          Print commands without executing them
  --help             Show this message
Paths are relative to the working directory from which this runner is invoked.
USAGE
}

while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --model-root|--data-dir|--runs-dir|--output-dir|--python|--stage)
            if (($# < 2)); then
                printf 'Missing value for %s\n' "$1" >&2
                exit 2
            fi
            case "$1" in
                --model-root) MODEL_ROOT="$2" ;;
                --data-dir) DATA_DIR="$2" ;;
                --runs-dir) RUNS_DIR="$2" ;;
                --output-dir) OUTPUT_DIR="$2" ;;
                --python) PYTHON_BIN="$2" ;;
                --stage) STAGE="$2" ;;
            esac
            shift 2
            ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
case "$STAGE" in
    all|smoke|experiments|reports) ;;
    *) printf 'Invalid stage: %s\n' "$STAGE" >&2; exit 2 ;;
esac

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

run() {
    printf '+ '
    printf '%q ' "$@"
    printf '\n'
    if ((DRY_RUN == 0)); then
        "$@"
    fi
}

COMMON=(--model-root "$MODEL_ROOT" --data-dir "$DATA_DIR" --runs-dir "$RUNS_DIR")
BENCHMARK="$REPO_ROOT/scripts/run_benchmark_suite.py"

if [[ "$STAGE" == all || "$STAGE" == smoke ]]; then
    run "$PYTHON_BIN" "$REPO_ROOT/tests/test_cpu_smoke.py"
fi

if [[ "$STAGE" == all || "$STAGE" == experiments ]]; then
    for model in mamba-130m mamba2-130m; do
        run "$PYTHON_BIN" "$BENCHMARK" "${COMMON[@]}" --model "$model" --dtype bf16 \
            --num-bits 50 --out-rot-mode block_hadamard --block-size 128 \
            --run-ablations --run-int8 --run-seu --run-latency --run-autoreg --run-saturation
    done
    for model in smollm2-135m gpt2; do
        run "$PYTHON_BIN" "$BENCHMARK" "${COMMON[@]}" --model "$model" --dtype bf16 \
            --num-bits 50 --out-rot-mode block_hadamard --block-size 128 --run-ablations --run-seu
    done
    for model in mamba-130m mamba2-130m; do
        for seed in 43 44; do
            offset=$((16 * (seed - 42)))
            run "$PYTHON_BIN" "$BENCHMARK" "${COMMON[@]}" --model "$model" --dtype bf16 \
                --num-bits 30 --out-rot-mode block_hadamard --block-size 128 \
                --calib-offset "$offset" --seed "$seed" --tag "seed$seed"
        done
    done
    for model in mamba-130m mamba2-130m; do
        run "$PYTHON_BIN" "$BENCHMARK" "${COMMON[@]}" --model "$model" --dtype fp32 \
            --num-bits 50 --out-rot-mode block_hadamard --block-size 128
    done
    for model in mamba-370m mamba2-370m mamba2-1.3b; do
        run "$PYTHON_BIN" "$BENCHMARK" "${COMMON[@]}" --model "$model" --dtype bf16 \
            --num-bits 50 --out-rot-mode block_hadamard --block-size 128 \
            --run-ablations --run-int8 --run-seu --run-latency --run-autoreg
    done
    run "$PYTHON_BIN" "$REPO_ROOT/scripts/run_mamba2_nomixfold.py" "${COMMON[@]}"
    run "$PYTHON_BIN" "$REPO_ROOT/scripts/run_extended_evaluations.py" "${COMMON[@]}"
    run "$PYTHON_BIN" "$REPO_ROOT/scripts/run_numerical_attribution.py" "${COMMON[@]}"
fi

if [[ "$STAGE" == all || "$STAGE" == reports ]]; then
    run "$PYTHON_BIN" "$REPO_ROOT/scripts/summarize_tables.py" \
        --runs-dir "$RUNS_DIR" --output "$RUNS_DIR/tables.md"
    run "$PYTHON_BIN" "$REPO_ROOT/scripts/generate_figures.py" \
        --runs-dir "$RUNS_DIR" --output-dir "$OUTPUT_DIR"
fi
