#!/usr/bin/env python3
"""Model-agnostic Phase 3 adapter config and CPU operator-routing harness.

No new backbone, no new images/masks, no GPU fallback. The registered model
configs are fixtures for injection contracts; only the existing Rust V0
implements a real model inference engine. This Python runner reuses the
independent Phase 2 mathematical CPU oracle.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

from phase2_numeric import (ReferenceOracle, IdentityCandidate,
                            PerturbedCandidate, run_candidate)
from phase2_orca import HarnessContractError, canonical_json, require

ROOT = Path(__file__).resolve().parent.parent
PROFILE_PATH = ROOT / "experiments/configs/preprocess-profiles.json"
ADAPTER_PATH = ROOT / "experiments/configs/phase3-adapters.json"
V0_REVISION = "dinov2-v0-592-518-catmullrom-mask-nearest-v1"
V0_CHECKPOINT = "facebook/dinov2-base@f9e44c814b77203eaa57a6bdbbd535f21ede1415"
OPS = ("residual", "gemm", "softmax", "layernorm", "gelu")
SUPPORTED = ("baseline", "mock_identity", "mock_corrupt_first")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class AdapterSpec:
    model_id: str
    checkpoint_id: str
    profile_id: str
    patch_size: int
    grid: tuple[int, int]
    hidden_dim: int
    cls: bool
    register_tokens: int
    token_order: str
    dtype: str
    layout: str
    kind: str
    supported_devices: tuple[str, ...]

    @property
    def patch_tokens(self) -> int:
        return self.grid[0] * self.grid[1]

    @property
    def total_tokens(self) -> int:
        return self.patch_tokens + int(self.cls) + self.register_tokens

    def kernel_compatible(self, other: "AdapterSpec") -> None:
        """An operation may be equivalent while spatial layouts differ."""
        require((self.patch_tokens, self.hidden_dim, self.dtype, self.layout)
                == (other.patch_tokens, other.hidden_dim, other.dtype, other.layout),
                "incompatible tensor shape/dtype/layout for identical kernel fixture")

    def spatial_compatible(self, other: "AdapterSpec") -> None:
        self.kernel_compatible(other)
        require((self.patch_size, self.grid, self.profile_id,
                 self.cls, self.register_tokens, self.token_order)
                == (other.patch_size, other.grid, other.profile_id,
                    other.cls, other.register_tokens, other.token_order),
                "incompatible spatial geometry/token order/registers")

    def feature_tokens_mock(self) -> dict:
        """Numerical tokens, not an image or model prediction."""
        require(self.kind == "mock", "real model requires original checkpoint")
        cls = tuple(1000.0 + c for c in range(self.hidden_dim))
        registers = tuple(tuple(-1000.0 - 10.0*r - c
                                for c in range(self.hidden_dim))
                          for r in range(self.register_tokens))
        patches = tuple(tuple(10.0 + 10.0*p + c
                              for c in range(self.hidden_dim))
                        for p in range(self.patch_tokens))
        if self.token_order == "cls_registers_patches":
            raw = (cls,) + registers + patches
        elif self.token_order == "cls_patches_registers":
            raw = (cls,) + patches + registers
        else:
            raise HarnessContractError("unsupported mock token ordering")
        require(len(raw) == self.total_tokens, "incorrect total token layout")
        start = 1 + self.register_tokens if self.token_order == "cls_registers_patches" else 1
        extracted = raw[start:start+self.patch_tokens]
        require(extracted == patches, "register token mixed into spatial patches")
        return {
            "cls": list(cls),
            "register_count": self.register_tokens,
            "raw_tokens": len(raw),
            "patch_shape": [self.grid[0], self.grid[1], self.hidden_dim],
            "patches": [list(p) for p in extracted],
            "spatial_chw": [
                [extracted[r][c] for r in range(self.patch_tokens)]
                for c in range(self.hidden_dim)
            ],
        }


class AdapterRegistry:
    def __init__(self, profiles: dict, registry: dict):
        self.profiles = profiles
        self.config = registry
        self._preprocess: dict[str, dict] = {}
        self._models: dict[str, AdapterSpec] = {}
        self._ablations: dict[str, dict[str, dict]] = {}
        self._validate()

    @classmethod
    def from_files(cls, preprocess: Path = PROFILE_PATH,
                   adapters: Path = ADAPTER_PATH) -> "AdapterRegistry":
        return cls(read_json(preprocess), read_json(adapters))

    def _validate(self) -> None:
        require(self.profiles.get("schema_version") == 1, "invalid preprocessing schema")
        require(self.config.get("schema_version") == 1
                and self.config.get("contract") == "mock_model_adapters_v1",
                "invalid Phase 3 adapter registry version")
        for item in self.profiles.get("profiles", []):
            key = item["id"]
            require(key not in self._preprocess, "duplicate preprocess profile id")
            require(item["resize_shortest"] >= item["crop_size"] > 0
                    and item["patch_size"] > 0
                    and item["crop_size"] % item["patch_size"] == 0,
                    "invalid preprocess geometry")
            require(item["rgb_interpolation"] == "CatmullRom"
                    and item["mask_interpolation"] == "Nearest",
                    "unexpected interpolation for existing RGB/masks")
            self._preprocess[key] = item
        original = self._preprocess.get(V0_REVISION)
        require(original is not None and original["kind"] == "locked_reference"
                and (original["resize_shortest"], original["crop_size"],
                     original["patch_size"]) == (592, 518, 14)
                and original["normalization"] == "imagenet"
                and original["checkpoint_id"] == V0_CHECKPOINT
                and original["rgb_mean"] == [0.485, 0.456, 0.406]
                and original["rgb_std"] == [0.229, 0.224, 0.225],
                "original V0 preprocessing/checkpoint has drifted")
        for item in self.config.get("models", []):
            key = item["id"]
            require(key not in self._models, "duplicate adapter id")
            profile = self._preprocess.get(item["profile_id"])
            require(profile is not None, "missing adapter preprocessing profile")
            shape = item["grid"]
            require(isinstance(shape,list) and len(shape) == 2
                    and all(type(x) is int and x > 0 for x in shape),
                    "invalid adapter grid")
            require(item["patch_size"] == profile["patch_size"] and
                    shape[0]*item["patch_size"] == profile["crop_size"] and
                    shape[1]*item["patch_size"] == profile["crop_size"],
                    "adapter patch count does not match preprocess")
            require(type(item["hidden_dim"]) is int and item["hidden_dim"] > 0,
                    "invalid embedding width")
            require(item["cls"] is True and type(item["register_tokens"]) is int
                    and 0 <= item["register_tokens"] <= 16,
                    "invalid CLS/register capability")
            require(item["token_order"] in ("cls_registers_patches", "cls_patches_registers"),
                    "unrecognized token order")
            require(item["dtype"] == "f32" and item["layout"] == "row-major",
                    "unsupported dtype/layout")
            require(item["devices"] == ["cpu"], "CUDA is not a verified adapter device")
            require(item["checkpoint_id"] == profile["checkpoint_id"],
                    "checkpoint does not match preprocess profile")
            require(item["kind"] in ("mock", "real_reference_existing"),
                    "unregistered adapter kind")
            if item["kind"] == "mock":
                require(item["requires_weights"] is False,
                        "mock must not download or load neural weights")
            else:
                require(item["requires_weights"] is True
                        and item["id"] == "facebook/dinov2-base"
                        and item["profile_id"] == V0_REVISION,
                        "unexpected real model in sandbox registry")
            self._models[key] = AdapterSpec(
                model_id=key, checkpoint_id=item["checkpoint_id"],
                profile_id=item["profile_id"], patch_size=item["patch_size"],
                grid=tuple(shape), hidden_dim=item["hidden_dim"],
                cls=item["cls"], register_tokens=item["register_tokens"],
                token_order=item["token_order"], dtype=item["dtype"],
                layout=item["layout"], kind=item["kind"],
                supported_devices=tuple(item["devices"]))
        require(len(self._models) == 3
                and sum(x.kind == "mock" for x in self._models.values()) == 2,
                "expected pinned DINOv2 V0 and two distinct mock ViTs")
        for conf in self.config.get("ablation_profiles", []):
            ablation_id = conf["id"]
            require(ablation_id not in self._ablations, "duplicate ablation ID")
            slots: dict[str, dict] = {}
            for slot in conf["slots"]:
                key = slot["operator"]
                require(key in OPS and key not in slots,
                        "duplicate or unsupported operator injection")
                impl = slot["implementation"]
                require(impl in SUPPORTED, "unsupported implementation must fail")
                expected_revision = {
                    "baseline":"operation-cpu-baseline-v1",
                    "mock_identity":"mock-candidate-identity-v1",
                    "mock_corrupt_first":"mock-candidate-corrupt-first-v1",
                }[impl]
                require(slot["revision"] == expected_revision, "operator revision mismatch")
                slots[key] = slot
            self._ablations[ablation_id] = slots
        require(len(self._ablations) >= 3, "expected baseline and two candidate profiles")

    def model(self, model_id: str) -> AdapterSpec:
        model = self._models.get(model_id)
        require(model is not None, f"unsupported adapter: {model_id}")
        return model

    def slot(self, ablation_id: str, operation: str) -> dict:
        slots = self._ablations.get(ablation_id)
        require(slots is not None and operation in slots,
                f"unsupported operation/ablation slot: {operation}/{ablation_id}")
        return slots[operation]

    def run(self, model_a: str, model_b: str, operation: str, args: dict,
            ablation_id: str, *, requested_device: str = "cpu") -> dict:
        require(requested_device == "cpu", "CUDA backend unavailable; no CPU fallback")
        first, second = self.model(model_a), self.model(model_b)
        require(first.kind == second.kind == "mock",
                "real model checkpoint comparison belongs to V0 workflow")
        first.kernel_compatible(second)
        slot = self.slot(ablation_id, operation)
        oracle = ReferenceOracle()
        baseline = oracle.evaluate(operation,args)
        expected_shape = (first.patch_tokens, first.hidden_dim)
        require(baseline.shape == expected_shape,
                "operator output shape does not match both mock adapters")
        impl = slot["implementation"]
        if impl == "baseline":
            candidate = IdentityCandidate()
        elif impl == "mock_identity":
            candidate = IdentityCandidate()
        elif impl == "mock_corrupt_first":
            candidate = PerturbedCandidate()
        else:
            raise HarnessContractError("unsupported candidate backend")
        result = run_candidate(baseline,candidate,abs_tol=1e-6,rel_tol=1e-6)
        result.update({
            "schema_version":1, "ablation_id":ablation_id,
            "operation":operation,
            "model_ids":[model_a,model_b],
            "model_checkpoint_ids":[first.checkpoint_id,second.checkpoint_id],
            "selected_revision":slot["revision"],
            "actual_device":"cpu",
            "requested_device":requested_device,
            "reference_revision":ReferenceOracle.revision,
            "config_digest":hashlib.sha256(canonical_json(self.config).encode()).hexdigest(),
            "preprocess_digest":hashlib.sha256(canonical_json(self.profiles).encode()).hexdigest(),
        })
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT/"results/phase3/adapter-conformance.json")
    args = parser.parse_args()
    registry = AdapterRegistry.from_files()
    mocks = [m for m in registry._models.values() if m.kind == "mock"]
    model_a, model_b = (mock.model_id for mock in mocks)
    # Shared GEMM fixture with 4 patch rows and 3 channels, no new images.
    op_args = {
        "a":[[1., 2., 3.],[0.5, -1., 2.],[2., 2., 2.],[-1.,0.,1.]],
        "b":[[1., 0., 2.],[0., 1., 3.],[2., -1., 1.]],
    }
    base = registry.run(model_a, model_b, "gemm", op_args, "phase3-all-baseline-v1")
    good = registry.run(model_a, model_b, "gemm", op_args, "phase3-identity-v1")
    corrupt = registry.run(model_a, model_b, "gemm", op_args, "phase3-corrupt-v1")
    require(base["passed"] and good["passed"] and not corrupt["passed"],
            "Phase 3 baseline/identity/negative gate invalid")
    spatials = {m.model_id: m.feature_tokens_mock() for m in mocks}
    require(spatials[model_a]["patches"] == spatials[model_b]["patches"],
            "numeric spatial fixtures should retain identical patches")
    results = {
        "schema_version":1,
        "contract":"phase3-adapter-conformance-v1",
        "registered_models":sorted(registry._models),
        "checked_mock_models":[model_a,model_b],
        "same_kernel_fixture_pass":True,
        "same_spatial_geometry":False,
        "baseline":base, "identity":good, "negative_corruption":corrupt,
        "mock_feature_digests":{
            k:hashlib.sha256(canonical_json(v).encode()).hexdigest()
            for k,v in spatials.items()
        },
        "no_real_backbone_loaded":True,
        "no_images_created":True,
        "passed":True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results,indent=2,sort_keys=True)+"\n",
                           encoding="utf-8")
    print(json.dumps({k:v for k,v in results.items()
                      if k not in ("baseline","identity","negative_corruption")},
                     indent=2,sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (HarnessContractError, ValueError, OSError) as error:
        print(f"Phase 3 rejected configuration: {error}",file=sys.stderr)
        raise SystemExit(1)
