#!/usr/bin/env bash
# Run inside a checkout with the dev extra and a CUDA-enabled build of torch.
# Usage: benchmarks/b300.sh NEW_RESULTS_DIRECTORY [50HZ_GRID.npy]
set -euo pipefail
if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 NEW_RESULTS_DIRECTORY [50HZ_GRID.npy]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
run=(python -m traceclock benchmark)
# Verify the selected hardware and exercise the actual FFT path before writing any results.
"${run[@]}" --device cuda --require-b300 --queries 2 --repeats 1
mkdir "$1"
args=(--queries 8 --width 115 --repeats 5)
if (( $# == 2 )); then args+=(--grid "$2" --nominal 50); fi
TRACECLOCK_TEST_CUDA=1 python -m pytest -q "$root/tests" | tee "$1/tests.txt"
"${run[@]}" --device cpu "${args[@]}" -o "$1/cpu.json"
"${run[@]}" --device cuda --require-b300 "${args[@]}" -o "$1/b300.json"
