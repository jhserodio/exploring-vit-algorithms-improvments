#!/usr/bin/env python3
"""Phase 6: content-addressed, metadata-only experiment registration and comparison.

No images, masks, model weights, patient identifiers or clinical metrics exported.
CPU CI is never interpreted as NVIDIA execution. Timings are informational.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from phase2_orca import canonical_json, require, sha256_file, HarnessContractError
from phase4_benchmark import validate_report

ROOT = Path(__file__).resolve().parent.parent
HEX = re.compile(r"[a-f0-9]{64}\Z")
GIT = re.compile(r"[a-f0-9]{40}\Z")
KINDS = ("CPU-CI", "GPU-local", "source-only")
OUTCOMES = ("passed", "failed", "oom", "excluded")
SOURCES = {
    "numeric_fixtures": "experiments/fixtures/numeric_cases.json",
    "orca_manifest": "experiments/fixtures/orca-manifest.json",
    "orca_lock": "experiments/configs/orca-source-lock.json",
    "provenance_policy": "experiments/configs/orca-provenance-policy.json",
    "adapters": "experiments/configs/phase3-adapters.json",
    "preprocess": "experiments/configs/preprocess-profiles.json",
    "workloads": "experiments/configs/phase4-workloads.json",
    "rust_toolchain": "rust-toolchain.toml",
}
SCHEMA = 1


def digest(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                   stderr=subprocess.DEVNULL).strip()


def metadata() -> dict:
    try:
        sha = git("rev-parse", "--verify", "HEAD")
        tree = git("rev-parse", "HEAD:ORCA_512x512")
    except (OSError, subprocess.CalledProcessError):
        raise HarnessContractError("a checked-out Git repository is required")
    require(bool(GIT.fullmatch(sha)) and bool(GIT.fullmatch(tree)), "invalid git identities")
    return {"git_sha": sha, "orca_tree_sha": tree}


def baseline_identity() -> dict:
    files = {k:sha256_file(ROOT / v) for k,v in SOURCES.items()}
    adapters = json.loads((ROOT / SOURCES["adapters"]).read_text())
    model = next(m for m in adapters["models"] if m["id"] == "facebook/dinov2-base")
    lock = json.loads((ROOT / SOURCES["orca_lock"]).read_text())
    repo = metadata()
    require(lock["git_tree_sha"] == repo["orca_tree_sha"], "ORCA source tree lock changed")
    return {
        **repo,
        "files_sha256": files,
        "model_id": model["id"],
        "checkpoint_id": model["checkpoint_id"],
        # This is a revision identifier, not a downloaded checkpoint file digest.
        "checkpoint_weights_sha256": None,
        "kernel_revision": "phase1-smoke-fixtures-v1",
        "dataset_id": lock["dataset_id"],
        "preprocess_revision": lock["preprocessing_revision"],
    }


def host(kind: str, benchmark: dict | None) -> dict:
    # Never guess driver/toolkit from environment variables.
    env = benchmark.get("environment", {}) if benchmark else {}
    gpu = env.get("gpu") if kind == "GPU-local" else None
    return {
        "hardware": {"machine": platform.machine(), "platform": platform.system(),
                     "cpu_count": os.cpu_count(), "gpu": gpu},
        "driver": (gpu or {}).get("driver_version") if gpu else None,
        "cuda": (gpu or {}).get("cuda_version") if gpu else None,
        "rust": (ROOT / "rust-toolchain.toml").read_text().strip(),
        "python": platform.python_version(),
    }


def make_record(kind: str, outcome: str, reason: str | None = None,
                benchmark: dict | None = None, seed: int = 20261206,
                identity: dict | None = None, environment: dict | None = None) -> dict:
    require(kind in KINDS and outcome in OUTCOMES, "invalid execution kind/outcome")
    require(type(seed) is int and seed >= 0, "invalid seed")
    require((outcome == "passed") == (reason is None), "failures/exclusions require a reason")
    if reason is not None:
        require(type(reason) is str and 0 < len(reason) <= 500
                and not any(ch in reason for ch in ("\n","\r","/","\\")),
                "reason must be a short sanitized category without paths")
    if benchmark is not None:
        validate_report(benchmark)
        require(outcome == "passed", "successful benchmark cannot accompany failure")
        require((kind == "GPU-local") == (benchmark["backend"] == "cuda"),
                "benchmark backend/kind mismatch")
        require(kind != "source-only", "source-only cannot attach runtime benchmark")
        require(benchmark["seed"] == seed, "benchmark seed mismatch")
    if kind == "GPU-local":
        require(benchmark is not None and benchmark["gpu_runtime_verified"] is True,
                "GPU-local requires verified CUDA events and actual GPU metadata")
    if kind == "source-only":
        require(benchmark is None, "source-only cannot include execution")
    identity = identity if identity is not None else baseline_identity()
    environment = environment if environment is not None else host(kind, benchmark)
    record = {
        "schema_version": SCHEMA, "kind": kind, "outcome": outcome,
        "reason": reason, "seed": seed, "identity": identity,
        "environment": environment,
        "correctness": {
            "status": "passed" if outcome == "passed" and benchmark else "not_executed",
            "output_digest": (benchmark["samples"][0]["A"]["output_digest"]
                              if benchmark is not None else None),
        },
        "benchmark": ({
            "profile_id": benchmark["profile_id"],
            "report_sha256": digest(benchmark),
            "median_a_over_b": benchmark["summary"]["end_to_end"]["paired"]["median_a_over_b"],
            "interpretation": benchmark["summary"]["end_to_end"]["paired"]["interpretation"],
            "timing_is_ci_gate": False,
        } if benchmark is not None else None),
        "claims": {"clinical_validated": False, "algorithmic_speedup": False,
                   "gpu_verified": kind == "GPU-local" and benchmark is not None},
    }
    validate(record)
    return record


def validate(record: dict) -> None:
    require(type(record) is dict and set(record) == {
        "schema_version","kind","outcome","reason","seed","identity",
        "environment","correctness","benchmark","claims"}, "record contract mismatch")
    require(record["schema_version"] == SCHEMA and record["kind"] in KINDS
            and record["outcome"] in OUTCOMES, "invalid record version/kind/outcome")
    require(type(record["seed"]) is int and record["seed"] >= 0, "invalid seed")
    require((record["reason"] is None) == (record["outcome"] == "passed"),
            "failure reason missing or bogus success reason")
    if record["reason"] is not None:
        r = record["reason"]
        require(type(r) is str and 0 < len(r) <= 500
                and not any(ch in r for ch in ("\n","\r","/","\\")), "unsafe reason")
    i = record["identity"]
    require(type(i) is dict and set(i) == {
        "git_sha","orca_tree_sha","files_sha256","model_id","checkpoint_id",
        "checkpoint_weights_sha256","kernel_revision","dataset_id","preprocess_revision"},
        "identity contract mismatch")
    require(bool(GIT.fullmatch(i["git_sha"])) and bool(GIT.fullmatch(i["orca_tree_sha"])),
            "missing Git identity")
    require(set(i["files_sha256"]) == set(SOURCES) and
            all(type(v) is str and HEX.fullmatch(v) for v in i["files_sha256"].values()),
            "invalid input hash registry")
    require(i["dataset_id"] == "ORCA_512x512" and
            i["model_id"] == "facebook/dinov2-base" and
            i["checkpoint_id"].startswith("facebook/dinov2-base@") and
            isinstance(i["kernel_revision"], str) and bool(i["kernel_revision"]),
            "unknown model/dataset/kernel identity")
    require(i["checkpoint_weights_sha256"] is None or
            bool(HEX.fullmatch(i["checkpoint_weights_sha256"])),
            "invalid checkpoint digest")
    require(record["claims"] == {
        "clinical_validated": False, "algorithmic_speedup": False,
        "gpu_verified": record["kind"] == "GPU-local"}, "unsupported scientific/GPU claim")
    b, c = record["benchmark"], record["correctness"]
    require(type(c) is dict and set(c) == {"status","output_digest"}, "correctness contract")
    if b is not None:
        require(record["outcome"] == "passed" and record["kind"] != "source-only"
                and c["status"] == "passed" and bool(HEX.fullmatch(c["output_digest"]))
                and bool(HEX.fullmatch(b["report_sha256"]))
                and b["timing_is_ci_gate"] is False, "invalid benchmark attachment")
    else:
        require(c == {"status":"not_executed","output_digest":None}, "fabricated correctness")
    require((record["kind"] == "GPU-local") == (b is not None and record["claims"]["gpu_verified"])
            if record["kind"] == "GPU-local" else not record["claims"]["gpu_verified"],
            "fake GPU verified record")
    env = record["environment"]
    require(type(env) is dict and set(env) == {"hardware","driver","cuda","rust","python"},
            "environment contract mismatch")
    require(record["kind"] != "GPU-local" or
            (env["hardware"]["gpu"] is not None), "missing verified GPU hardware")


def compare(a: dict, b: dict) -> dict:
    validate(a)
    validate(b)
    differences = []
    for key in ("files_sha256","model_id","checkpoint_id","checkpoint_weights_sha256",
                "kernel_revision","dataset_id","preprocess_revision","orca_tree_sha"):
        if a["identity"][key] != b["identity"][key]:
            differences.append("identity." + key)
    for key in ("seed","kind","outcome"):
        if a[key] != b[key]:
            differences.append(key)
    if a["correctness"] != b["correctness"]:
        differences.append("correctness")
    if (a["benchmark"] is None) != (b["benchmark"] is None):
        differences.append("benchmark.presence")
    elif a["benchmark"] and b["benchmark"] and (
            a["benchmark"]["profile_id"] != b["benchmark"]["profile_id"]):
        differences.append("benchmark.profile_id")
    # Timing is intentionally NOT a regression gate, nor is Git SHA:
    # code revision is separately reported so same-input repeats are visible.
    stable = not differences and a["outcome"] == b["outcome"] == "passed"
    return {
        "schema_version": SCHEMA, "gate": "passed" if stable else "failed",
        "differences": differences,
        "same_code_revision": a["identity"]["git_sha"] == b["identity"]["git_sha"],
        "timing_regression_gate": "informational_only",
        "benchmark_ratio_a": a["benchmark"]["median_a_over_b"] if a["benchmark"] else None,
        "benchmark_ratio_b": b["benchmark"]["median_a_over_b"] if b["benchmark"] else None,
        "record_a_sha256": digest(a), "record_b_sha256": digest(b),
    }


def write_bundle(record: dict, output: Path) -> None:
    validate(record)
    output.mkdir(parents=True, exist_ok=True)
    payload = canonical_json(record) + "\n"
    identifier = digest(record)
    target = output / (identifier + ".json")
    if target.exists():
        require(target.read_text(encoding="utf-8") == payload,
                "immutable record already exists with different content")
    else:
        with target.open("x", encoding="utf-8") as f:
            f.write(payload)
    header = ["record_sha256","kind","outcome","reason","git_sha","fixture_sha256",
              "benchmark_profile","benchmark_ratio","correctness"]
    values = [identifier,record["kind"],record["outcome"],record["reason"] or "",
              record["identity"]["git_sha"],record["identity"]["files_sha256"]["numeric_fixtures"],
              record["benchmark"]["profile_id"] if record["benchmark"] else "",
              record["benchmark"]["median_a_over_b"] if record["benchmark"] else "",
              record["correctness"]["status"]]
    # CSV/Markdown are derived from the same immutable JSON, no private data.
    stream=io.StringIO()
    writer=csv.writer(stream,lineterminator="\n")
    writer.writerow(header)
    writer.writerow(values)
    (output / (identifier+".csv")).write_text(stream.getvalue(),encoding="utf-8")
    (output / (identifier+".md")).write_text(
        "# Phase 6 experiment record\n\n"
        f"- Record SHA-256: \`{identifier}\`\n"
        f"- Execution: {record['kind']} / {record['outcome']}\n"
        f"- Git: \`{record['identity']['git_sha']}\`\n"
        f"- Correctness: {record['correctness']['status']}\n"
        f"- Reason: {record['reason'] or 'none'}\n"
        "- Latency: informational only, never a CI pass/fail threshold\n"
        "- No image, mask, diagnostic output or unverified GPU claims\n",
        encoding="utf-8")
    print(json.dumps({"status":"registered","sha256":identifier,"directory":str(output)}))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="command",required=True)
    collect=commands.add_parser("collect")
    collect.add_argument("--kind",choices=KINDS,default="CPU-CI")
    collect.add_argument("--outcome",choices=OUTCOMES,default="passed")
    collect.add_argument("--reason")
    collect.add_argument("--seed",type=int,default=20261206)
    collect.add_argument("--benchmark",type=Path)
    collect.add_argument("--output",type=Path,default=ROOT/"results/phase6")
    check=commands.add_parser("compare")
    check.add_argument("left",type=Path)
    check.add_argument("right",type=Path)
    check.add_argument("--output",type=Path)
    args=p.parse_args()
    try:
        if args.command == "collect":
            benchmark=json.loads(args.benchmark.read_text()) if args.benchmark else None
            record=make_record(args.kind,args.outcome,args.reason,benchmark,args.seed)
            write_bundle(record,args.output)
        else:
            a=json.loads(args.left.read_text())
            b=json.loads(args.right.read_text())
            for record,path in ((a,args.left),(b,args.right)):
                require(path.stem == digest(record), "filename does not match content hash")
            result=compare(a,b)
            output=canonical_json(result)+"\n"
            if args.output:
                args.output.parent.mkdir(parents=True,exist_ok=True)
                args.output.write_text(output,encoding="utf-8")
            print(output,end="")
            return 0 if result["gate"] == "passed" else 1
        return 0
    except (OSError,ValueError,KeyError,TypeError,StopIteration,
            subprocess.CalledProcessError) as exc:
        print(f"phase6 registry failed: {exc}",file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
