.PHONY: preflight test smoke-gpu bench

PYTHON ?= python3
CARGO ?= cargo
DOCKER ?= docker

# Source/config contract only: this does not execute CUDA or load model weights.
preflight:
	$(PYTHON) scripts/sandbox_preflight.py --json
	$(PYTHON) -m unittest discover -s scripts -p 'test_sandbox_preflight.py' -v
	$(DOCKER) compose --profile gpu config --quiet

# Full sandbox CPU tests; no GPU is needed. No clinical inference performed.
test:
	$(PYTHON) -m unittest discover -s scripts -p 'test_*.py' -v
	$(CARGO) test --locked --manifest-path motor_inferencia/Cargo.toml
	$(CARGO) fmt --manifest-path motor_inferencia/Cargo.toml -- --check
	$(CARGO) clippy --all-targets --locked --manifest-path motor_inferencia/Cargo.toml -- -D warnings

# Local NVIDIA only. Fail closed on any missing driver/runtime/kernel probe.
smoke-gpu:
	bash scripts/v7-gpu-readiness.sh

# Repeatable CPU instrumentation plus end-to-end adapter and registry checks.
bench:
	$(PYTHON) scripts/phase4_benchmark.py --profile ci-cpu-mock --output results/phase4/ci-benchmark.json
	$(PYTHON) scripts/phase4_validate.py --input results/phase4/ci-benchmark.json --require-backend cpu
	$(PYTHON) scripts/phase7_pipeline.py --output results/phase7
