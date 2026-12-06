#!/usr/bin/env python3
"""Phase 2 numeric operation oracle + candidate interface + strict comparator.

This is a harness, not a model or an optimized algorithm. Float32 test
fixtures are mathematical references; full DINOv2 checkpoint parity remains
in the independent V0 Hugging Face workflow.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from typing import Protocol
from phase2_orca import HarnessContractError, require


@dataclass(frozen=True)
class TensorFrame:
    shape: tuple[int, ...]
    values: tuple[float, ...]
    dtype: str = "f32"
    layout: str = "row-major"
    requested_device: str = "cpu"
    actual_device: str = "cpu"
    token_order: tuple[int, ...] | None = None
    seed: int = 20261123
    source_hash: str = "numeric-test-fixture"
    model_revision: str = "V0-Rust-CPU-oracle"

    def __post_init__(self):
        require(type(self.seed) is int, "seed missing")
        require(self.dtype == "f32", "unsupported tensor dtype")
        require(self.layout in ("row-major", "CHW"), "unsupported tensor layout")
        require(bool(self.shape) and all(type(n) is int and n > 0 for n in self.shape),
                "invalid shape")
        require(math.prod(self.shape) == len(self.values), "tensor length does not match shape")
        require(self.requested_device in ("cpu", "cuda"), "invalid requested device")
        require(self.actual_device in ("cpu", "cuda"), "invalid actual device")
        require(self.actual_device == self.requested_device, "silent GPU->CPU fallback")
        require(bool(self.source_hash), "source fixture identity missing")
        require(all(math.isfinite(float(x)) for x in self.values), "nonfinite tensor value")
        if self.token_order is not None:
            require(len(set(self.token_order)) == len(self.token_order), "duplicate token ID")
            require(len(self.token_order) == self.shape[0], "token count mismatch")

    def with_values(self, values: tuple[float, ...]) -> "TensorFrame":
        return replace(self, values=values)


@dataclass(frozen=True)
class Comparison:
    passed: bool
    max_abs: float | None
    relative_l2: float | None
    failure_reason: str | None

    def as_json(self) -> dict:
        return self.__dict__.copy()


def compare(reference: TensorFrame, candidate: TensorFrame,
            *, max_abs: float = 1e-4, relative_l2: float = 1e-4) -> Comparison:
    require(math.isfinite(max_abs) and max_abs >= 0 and
            math.isfinite(relative_l2) and relative_l2 >= 0, "invalid tolerances")
    contracts = ("shape", "dtype", "layout", "requested_device", "actual_device",
                 "token_order", "seed", "source_hash", "model_revision")
    for attr in contracts:
        if getattr(reference, attr) != getattr(candidate, attr):
            return Comparison(False, None, None, f"contract_mismatch:{attr}")
    if reference.actual_device != reference.requested_device:
        return Comparison(False, None, None, "device_fallback")
    if not all(math.isfinite(a) and math.isfinite(b)
               for a,b in zip(reference.values, candidate.values)):
        return Comparison(False, None, None, "nonfinite_value")
    diffs = [abs(a-b) for a,b in zip(reference.values, candidate.values)]
    peak = max(diffs, default=0.0)
    # Avoid overflow for extreme magnitudes by scaled vector norm.
    norm = math.hypot(*reference.values) if len(reference.values) <= 500 else math.sqrt(
        math.fsum(x*x for x in reference.values))
    delta = math.hypot(*diffs) if len(diffs) <= 500 else math.sqrt(
        math.fsum(x*x for x in diffs))
    rel = delta / max(norm, 1e-12)
    if not math.isfinite(rel) or not math.isfinite(peak):
        return Comparison(False, None, None, "nonfinite_error")
    ok = peak <= max_abs and rel <= relative_l2
    return Comparison(ok, peak, rel, None if ok else "numerical_divergence")


def _numeric_matrix(rows: list[list[float]]) -> tuple[int,int]:
    require(isinstance(rows, list) and len(rows) > 0 and
            isinstance(rows[0], list) and len(rows[0]) > 0,
            "matrix must be rectangular nonempty")
    width = len(rows[0])
    require(all(len(r) == width and all(math.isfinite(float(x)) for x in r)
                for r in rows), "nonfinite or ragged matrix")
    return len(rows), width


def gemm(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    m,k = _numeric_matrix(left)
    k2,n = _numeric_matrix(right)
    require(k == k2, "GEMM shape mismatch")
    return [[math.fsum(left[i][u] * right[u][j] for u in range(k))
             for j in range(n)] for i in range(m)]


def residual(left: list[float], right: list[float]) -> list[float]:
    require(len(left) == len(right) and len(left) > 0, "residual shape mismatch")
    return [x+y for x,y in zip(left,right)]


def softmax(values: list[float], valid: list[bool] | None = None) -> list[float]:
    require(len(values) > 0, "empty softmax row")
    require(all(math.isfinite(float(v)) for v in values), "nonfinite softmax input")
    valid = valid if valid is not None else [True] * len(values)
    require(len(valid) == len(values) and any(valid)
            and all(type(x) is bool for x in valid), "invalid softmax mask")
    max_value = max(v for v, use in zip(values,valid) if use)
    numerator = [math.exp(v-max_value) if use else 0.0
                 for v,use in zip(values,valid)]
    denominator = math.fsum(numerator)
    require(denominator > 0 and math.isfinite(denominator), "invalid softmax normalizer")
    return [x/denominator for x in numerator]


def layernorm(values: list[float], *, gamma: list[float] | None = None,
              beta: list[float] | None = None, eps: float = 1e-6) -> list[float]:
    require(values and eps > 0 and math.isfinite(eps), "invalid layernorm")
    require(all(math.isfinite(v) for v in values), "nonfinite layernorm input")
    gamma = gamma if gamma is not None else [1.0]*len(values)
    beta = beta if beta is not None else [0.0]*len(values)
    require(len(gamma) == len(beta) == len(values), "layernorm affine shape mismatch")
    mean = math.fsum(values) / len(values)
    variance = math.fsum((v-mean)**2 for v in values)/len(values)
    return [(v-mean)/math.sqrt(variance+eps)*g+b for v,g,b in zip(values,gamma,beta)]


def gelu(values: list[float]) -> list[float]:
    require(all(math.isfinite(v) for v in values), "nonfinite GELU input")
    return [0.5*x*(1+math.erf(x/math.sqrt(2))) for x in values]


def qkv_projection(inputs: list[list[float]],
                   weight: list[list[float]]) -> list[list[float]]:
    return gemm(inputs,weight)


def attention(q: list[list[float]], k: list[list[float]], v: list[list[float]],
              valid: list[list[bool]] | None = None) -> list[list[float]]:
    nq,d = _numeric_matrix(q)
    nk,dk = _numeric_matrix(k)
    nv,dv = _numeric_matrix(v)
    require(nk == nv and d == dk, "invalid QKV shape")
    require(valid is None or (len(valid) == nq
            and all(len(row) == nk for row in valid)), "attention mask shape mismatch")
    logits = [[math.fsum(q[i][u]*k[j][u] for u in range(d))/math.sqrt(d)
               for j in range(nk)] for i in range(nq)]
    return [[math.fsum(prob[j]*v[j][u] for j in range(nv))
             for u in range(dv)]
            for i,prob in enumerate(softmax(logits[i], valid[i] if valid else None)
                                    for i in range(nq))]


def oracle(operation: str, args: dict):
    """Reference math only; includes masked attention and patch GEMM."""
    if operation == "gemm" or operation == "patch_projection":
        return gemm(args["a"],args["b"])
    if operation == "residual":
        return residual(args["a"],args["b"])
    if operation == "softmax":
        return softmax(args["x"],args.get("mask"))
    if operation == "layernorm":
        return layernorm(args["x"],gamma=args.get("gamma"),beta=args.get("beta"),
                         eps=args.get("eps",1e-6))
    if operation == "gelu":
        return gelu(args["x"])
    if operation == "qkv":
        return qkv_projection(args["a"],args["b"])
    if operation == "attention":
        return attention(args["q"],args["k"],args["v"],args.get("mask"))
    raise HarnessContractError(f"unsupported numerical oracle: {operation}")


class CandidateExecutor(Protocol):
    revision: str
    def execute(self, tensor: TensorFrame) -> TensorFrame: ...


class ReferenceOracle:
    # The full checkpoint-based DINOv2 V0 comparison has a separate workflow.
    # This Phase 2 baseline is an independent stdlib mathematical oracle.
    revision = "phase2-independent-operation-oracle-v1"

    def execute(self, tensor: TensorFrame) -> TensorFrame:
        return tensor

    def evaluate(self, operation: str, args: dict, *, seed: int = 20261123) -> TensorFrame:
        result = oracle(operation, args)
        if result and isinstance(result[0], list):
            rows, cols = len(result), len(result[0])
            require(all(len(row) == cols for row in result), "ragged oracle result")
            values = tuple(float(v) for row in result for v in row)
            shape = (rows, cols)
        else:
            values = tuple(float(v) for v in result)
            shape = (len(values),)
        digest = hashlib.sha256(json.dumps({"operation":operation,"args":args},
            sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()
        return TensorFrame(shape, values, source_hash=digest, seed=seed,
                           model_revision=self.revision)


class IdentityCandidate:
    revision = "identity-v1"
    def execute(self, tensor: TensorFrame) -> TensorFrame:
        return tensor.with_values(tuple(tensor.values))


class PerturbedCandidate:
    revision = "perturb-v1"
    def execute(self, tensor: TensorFrame) -> TensorFrame:
        values = list(tensor.values)
        values[0] += 0.1
        return tensor.with_values(tuple(values))


class SwappedTokensCandidate:
    revision = "swap-tokens-v1"
    def execute(self, tensor: TensorFrame) -> TensorFrame:
        require(len(tensor.shape) == 2 and tensor.shape[0] >= 2, "expected token matrix")
        n = tensor.shape[1]
        values = list(tensor.values)
        values[:n], values[n:2*n] = values[n:2*n], values[:n]
        return tensor.with_values(tuple(values))


def run_candidate(baseline: TensorFrame, candidate: CandidateExecutor,
                  *, abs_tol: float = 1e-4, rel_tol: float = 1e-4) -> dict:
    try:
        actual = candidate.execute(baseline)
        comparison = compare(baseline, actual, max_abs=abs_tol, relative_l2=rel_tol)
        result = comparison.as_json()
    except (HarnessContractError, ValueError, TypeError) as exc:
        result = Comparison(False, None, None, f"invalid_candidate:{exc}").as_json()
    return {"baseline_revision": ReferenceOracle.revision,
            "candidate_revision": candidate.revision,
            "requested_device": baseline.requested_device,
            "actual_device": baseline.actual_device,
            "shape": list(baseline.shape), "dtype": baseline.dtype,
            "seed": baseline.seed,
            "source_hash": baseline.source_hash, **result}
