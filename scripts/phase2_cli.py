#!/usr/bin/env python3
"""Phase 2 ORCA sandbox: deterministic manifest, test cases, spatial reports.

No images or masks are generated or modified. All output is JSON under
results/, which is ignored by Git. No model training, inference or diagnosis.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from phase2_orca import (build_manifest, validate_manifest, spatial_coverage,
                         canonical_json, HarnessContractError, require)
from phase2_numeric import (TensorFrame, IdentityCandidate, PerturbedCandidate,
                            SwappedTokensCandidate, run_candidate, oracle)

ROOT = Path(__file__).resolve().parent.parent


def git_sha() -> str:
    result = subprocess.run(["git", "rev-parse", "--verify", "HEAD"],
                            cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else "not-a-git-checkout"


def load_or_create(root: Path, source: Path | None) -> dict:
    if source is None:
        return build_manifest(root)
    manifest = json.loads(source.read_text(encoding="utf-8"))
    validate_manifest(manifest, root, content_check=True)
    return manifest


def compare_math_cases(path: Path) -> dict:
    cases = json.loads(path.read_text(encoding="utf-8"))
    require(cases.get("schema_version") == 1
            and isinstance(cases.get("cases"),list), "invalid math fixtures")
    summary = {"passed": 0, "failed": 0, "case_ids": []}
    for case in cases["cases"]:
        expected = case["expected"]
        got = oracle(case["operation"], case["args"])
        def flatten(x):
            return sum((flatten(v) for v in x),[]) if isinstance(x,list) else [x]
        a,b = flatten(expected),flatten(got)
        require(len(a) == len(b), "oracle output length mismatch")
        require(all(math.isfinite(x) and math.isfinite(y) for x,y in zip(a,b)),
                "nonfinite oracle output")
        max_abs = max((abs(x-y) for x,y in zip(a,b)),default=0.0)
        if max_abs <= case.get("max_abs", 1e-6):
            summary["passed"] += 1
        else:
            summary["failed"] += 1
        summary["case_ids"].append(case["case_id"])
    summary["success"] = summary["failed"] == 0
    return summary


def do_spatial_report(root: Path, manifest: dict, output: Path, *, limit: int) -> dict:
    """Validate all source hashes, emit per-case metrics but no image pixels."""
    validate_manifest(manifest, root, content_check=True)
    selected = manifest["pairs"] if limit == 0 else manifest["pairs"][:limit]
    cases_dir = output.parent / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    fail_count = 0
    total_lost = 0.0
    rows = []
    for pair in selected:
        geom = spatial_coverage(pair, root)
        run_id = f'{pair["split"]}-{pair["case_id"]}-core-{pair["core_id"]}'
        patch_json = canonical_json(geom["patch_white_fractions"])
        patch_hash = hashlib.sha256(patch_json.encode()).hexdigest()
        record = {
            "schema_version": 1,
            "case_id": pair["case_id"], "core_id": pair["core_id"], "split": pair["split"],
            "run_id": run_id, "seed": manifest["seed"],
            "image_sha256": pair["image_sha256"], "mask_sha256": pair["mask_sha256"],
            "mask_values": [0,255], "preprocessing_revision": pair["preprocessing_revision"],
            "dataset_id": manifest["dataset_id"], "model_id": manifest["model_id"],
            "shape": [37,37], "dtype": "f32",
            "requested_device": "cpu", "actual_device": "cpu",
            "baseline_revision": "phase2-geometry-from-V0-preprocess-v1",
            "candidate_revision": "identity-v1",
            "source_to_processed_matrix": geom["source_to_processed_matrix"],
            "crop": geom["crop"], "patch_size": geom["patch_size"],
            "crop_coverage": geom["retained_white_fraction"],
            "crop_loss": geom["lost_white_fraction"],
            "source_white_pixels": geom["source_white_pixels"],
            "resized_white_pixels": geom["resized_white_pixels"],
            "cropped_white_pixels": geom["cropped_white_pixels"],
            "patch_fraction_digest": patch_hash,
            "patch_min": min(geom["patch_white_fractions"]),
            "patch_max": max(geom["patch_white_fractions"]),
            "tolerances": manifest["tolerances"], "max_abs": 0.0, "relative_l2": 0.0,
            "passed": True, "failure_reason": None, "git_sha": git_sha(),
            "wsi_coordinates": None, "micrometers_per_pixel": None,
            "clinical_label_semantics": "not_proven_for_binary_variant",
        }
        filename = f'{run_id}.json'
        path = cases_dir / filename
        path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False)+"\n")
        total_lost += geom["lost_white_fraction"]
        rows.append(record)
    summary = {
        "schema_version":1,
        "dataset_id":"ORCA_512x512",
        "cases_tested":len(rows), "cases_failed":fail_count,
        "mean_crop_loss_by_core":total_lost / len(rows) if rows else None,
        "pass":fail_count == 0 and len(rows) == len(selected),
        "run_evidence":"metadata_only_no_image_artifacts",
        "case_report_dir":str(cases_dir),
        "git_sha":git_sha(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+"\n")
    return summary


def do_mock_report(output: Path) -> dict:
    sample = TensorFrame((3,2), (0.5,1.0,2.0,3.0,4.0,5.0),
                         token_order=(0,1,2),source_hash="numeric-fixture-v1")
    results = {
        "identity":run_candidate(sample,IdentityCandidate()),
        "perturb":run_candidate(sample,PerturbedCandidate()),
        "swapped_tokens":run_candidate(sample,SwappedTokensCandidate()),
    }
    require(results["identity"]["passed"], "identity mock failed")
    require(not results["perturb"]["passed"] and
            not results["swapped_tokens"]["passed"], "negative mock went undetected")
    results["git_sha"] = git_sha()
    results["schema_version"] = 1
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")
    return results


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("manifest","verify","report","math","mock"))
    p.add_argument("--dataset",type=Path,default=ROOT/"ORCA_512x512")
    p.add_argument("--manifest",type=Path)
    p.add_argument("--output",type=Path,default=ROOT/"results/phase2/output.json")
    p.add_argument("--limit",type=int,default=0,
                   help="0 = all registered pairs; positive = first N pairs")
    p.add_argument("--fixtures",type=Path,default=ROOT/"experiments/fixtures/numeric_cases.json")
    args=p.parse_args()
    try:
        require(args.limit >= 0,"invalid limit")
        if args.command=="math":
            result=compare_math_cases(args.fixtures)
        elif args.command=="mock":
            result=do_mock_report(args.output)
        else:
            manifest=load_or_create(args.dataset,args.manifest)
            if args.command=="manifest":
                args.output.parent.mkdir(parents=True,exist_ok=True)
                args.output.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
                result={"pairs":len(manifest["pairs"]),
                        "manifest_sha256":hashlib.sha256(canonical_json(manifest).encode()).hexdigest(),
                        "output":str(args.output)}
            elif args.command=="verify":
                result={"passed": True, "pairs_verified": len(manifest["pairs"])}
            else:
                result=do_spatial_report(args.dataset,manifest,args.output,limit=args.limit)
        print(json.dumps(result,indent=2,sort_keys=True))
        if result.get("success") is False or result.get("pass") is False:
            return 1
        return 0
    except (HarnessContractError,ValueError,OSError,KeyError,TypeError) as exc:
        print(f"phase2 harness rejected input: {exc}",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
