#!/usr/bin/env python3
"""Phase 7 end-to-end instrument integration: numeric fixtures -> adapter -> gate
-> CPU paired benchmark -> immutable experiment registry. No new ViT algorithms,
weights, masks, image generation or clinical inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from phase2_orca import HarnessContractError, require, sha256_file
from phase3_registry import AdapterRegistry
from phase4_benchmark import Profile, cpu_factory, run_paired, validate_report
from phase6_registry import ROOT, baseline_identity, compare, make_record, write_bundle, digest

FIXTURE = ROOT / "experiments/fixtures/numeric_cases.json"
WORKLOADS = ROOT / "experiments/configs/phase4-workloads.json"
ARGS = {
    "a": [[1., 2., 3.], [0.5, -1., 2.], [2., 2., 2.], [-1., 0., 1.]],
    "b": [[1., 0., 2.], [0., 1., 3.], [2., -1., 1.]],
}
ADAPTERS = ("mock-vit-p14-cls-v1", "mock-vit-p16-registers-v1")


def execute(output: Path, *, profile_id: str = "ci-cpu-mock") -> dict:
    registry = AdapterRegistry.from_files()
    identity = baseline_identity()  # enforces existing ORCA Git-tree lock, no image reads
    baseline = registry.run(*ADAPTERS, "gemm", ARGS, "phase3-all-baseline-v1")
    good = registry.run(*ADAPTERS, "gemm", ARGS, "phase3-identity-v1")
    bad = registry.run(*ADAPTERS, "gemm", ARGS, "phase3-corrupt-v1")
    require(baseline["passed"] is True and good["passed"] is True,
            "the baseline and identity candidate must pass")
    require(bad["passed"] is False and bad["failure_reason"] == "numerical_divergence",
            "deliberately corrupt candidate was not detected")
    require(baseline["source_hash"] == good["source_hash"] == bad["source_hash"],
            "different numeric inputs between candidates")
    require(baseline["actual_device"] == good["actual_device"] == bad["actual_device"] == "cpu",
            "backend substitution detected")
    require(baseline["shape"] == good["shape"] == bad["shape"] == [4, 3],
            "numeric operator shape drift")
    profiles = json.loads(WORKLOADS.read_text(encoding="utf-8"))
    profile = Profile.from_config(profiles,profile_id)
    require(profile.backend == "cpu", "Phase 7 CI pipeline cannot claim GPU execution")
    report = run_paired(profile,cpu_factory(profile))
    # Existing Phase 4 runner attaches the same real host metadata on normal
    # execution; the paired sample verifier does not require it for CPU.
    import phase4_benchmark
    report["environment"] = phase4_benchmark._env_summary()
    validate_report(report)
    require(report["gpu_runtime_verified"] is False, "CI falsely claimed CUDA verification")
    record_a=make_record("CPU-CI","passed",benchmark=report,seed=profile.seed,
                         identity=identity)
    record_b=make_record("CPU-CI","passed",benchmark=report,seed=profile.seed,
                         identity=identity)
    comparison=compare(record_a,record_b)
    require(comparison["gate"] == "passed", "immutable run reproducibility gate failed")
    output.mkdir(parents=True,exist_ok=True)
    write_bundle(record_a,output/"run-a")
    write_bundle(record_b,output/"run-b")
    # Published summary is technical-only: hashes, no pixels or case identifiers.
    summary={
        "schema_version":1,
        "scope":"phase7_sandbox_integration_only",
        "status":"passed",
        "operator":"gemm",
        "numeric_input_sha256":baseline["source_hash"],
        "locked_fixture_sha256":sha256_file(FIXTURE),
        "orca_manifest_sha256":identity["files_sha256"]["orca_manifest"],
        "orca_tree_sha":identity["orca_tree_sha"],
        "baseline_passed":baseline["passed"],
        "identity_plugin_passed":good["passed"],
        "corrupt_plugin_rejected":not bad["passed"],
        "negative_failure_reason":bad["failure_reason"],
        "backend":"cpu",
        "gpu_runtime_verified":False,
        "benchmark_profile":profile.profile_id,
        "benchmark_report_sha256":digest(report),
        "benchmark_is_scientific_speedup":False,
        "timing_gate":"informational_only",
        "registry_comparison":comparison["gate"],
        "record_a_sha256":digest(record_a),
        "record_b_sha256":digest(record_b),
        "new_images_or_masks_created":False,
        "clinical_validated":False,
    }
    (output/"summary.json").write_text(
        json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    return summary


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results/phase7")
    parser.add_argument("--profile",default="ci-cpu-mock")
    args=parser.parse_args()
    try:
        report=execute(args.output,profile_id=args.profile)
        print(json.dumps(report,indent=2,sort_keys=True))
        return 0
    except (HarnessContractError,ValueError,KeyError,TypeError,OSError) as exc:
        print(f"Phase 7 gate FAILED: {exc}",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
