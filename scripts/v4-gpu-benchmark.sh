#!/usr/bin/env bash
# Phase 4 real-GPU-only timing acceptance; run on owner workstation (RTX 5070 Ti).
# Refuses missing NVIDIA driver, toolkit, CUDA-enabled PyTorch or event support.
# Does not run DINOv2 or new optimization algorithms. No CPU fallback.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-results/phase4/gpu}"
mkdir -p "$out"
command -v nvidia-smi >/dev/null || { echo "FAIL: no NVIDIA driver (nvidia-smi)" >&2; exit 2; }
command -v nvcc >/dev/null || { echo "FAIL: CUDA toolkit/nvcc absent" >&2; exit 2; }
command -v python3 >/dev/null || { echo "FAIL: Python 3 unavailable" >&2; exit 2; }
nvidia-smi -L || { echo "FAIL: no working NVIDIA GPU" >&2; exit 2; }
python3 - <<'PY'
import sys
sys.path.insert(0,"scripts")
from phase4_cuda import preflight_gpu, gpu_metadata
# No GPU-free emulation: CUDA event support is mandatory.
torch=preflight_gpu()
print("GPU runtime confirmed:", gpu_metadata(torch))
PY
# Explicitly launch actual CUDA event + peak-memory + H2D/D2H instrumentor.
# This is a CUDA add vs multiply parity/synchronization probe only.
bash scripts/collect_env.sh > "$out/environment.txt"
python3 scripts/phase4_benchmark.py \
  --profile local-cuda-transfer-smoke \
  --output "$out/benchmark.json"
python3 scripts/phase4_validate.py \
  --input "$out/benchmark.json" --require-backend cuda
echo "Phase 4 local CUDA event timing verified for GPU copy/add probes."
echo "This is NOT GPU full-model DINOv2 inference or an algorithmic speedup."
