#!/usr/bin/env bash
# Real NVIDIA device gate. Do not substitute CPU, mock GPU results, or CI GPU claims.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-results/phase7/gpu-local}"
mkdir -p "$out"
for binary in nvidia-smi nvcc cargo python3; do
  command -v "$binary" >/dev/null || { echo "GPU readiness FAIL: missing $binary" >&2; exit 2; }
done
# Collect only local evidence; never publish hardware logs as public CI artifact.
{
  echo "=== GPU identity ==="
  nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
  echo "=== CUDA compiler ==="
  nvcc --version
  echo "=== Rust ==="
  rustc --version
  cargo --version
  echo "=== Git revision ==="
  git rev-parse HEAD
  echo "=== Container toolkit, when installed ==="
  if command -v nvidia-container-cli >/dev/null; then
    nvidia-container-cli --version
  else
    echo "nvidia-container-cli absent: native GPU check is supported; Compose GPU needs NVIDIA Container Toolkit"
  fi
} > "$out/preflight.txt"
bash scripts/v1-gpu-acceptance.sh "$out/kernels"
bash scripts/v4-gpu-benchmark.sh "$out/timing"
python3 scripts/phase6_registry.py collect --kind GPU-local \
  --benchmark "$out/timing/benchmark.json" --seed 20261206 \
  --output "$out/registry"
echo "GPU smoke and CUDA event timing recorded locally at $out."
echo "This does not assert CUDA full-model inference, clinical quality, or algorithmic improvement."
