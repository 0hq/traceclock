#!/usr/bin/env bash
# Test the actual pinned models, without allowing a missing path to result in a skip.
set -euo pipefail
if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 MODEL_ROOT [cpu|cuda]" >&2
    exit 2
fi
models=$(cd "$1" && pwd)
device=${2:-cpu}
case "$device" in cpu) ;; cuda) export TRACECLOCK_TEST_CUDA=1 ;; *) exit 2 ;; esac
root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}" OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
for method in landmark ocr sounds; do
    python -m traceclock models verify "$method" "$models/$method"
done
export TRACECLOCK_DINOV2_DIR="$models/landmark" TRACECLOCK_DINOV2_DEVICE="$device"
export TRACECLOCK_OCR_MODELS="$models/ocr"
export TRACECLOCK_AST_DIR="$models/sounds" TRACECLOCK_AST_DEVICE="$device"
python -m pytest -q -rs "$root/tests"
