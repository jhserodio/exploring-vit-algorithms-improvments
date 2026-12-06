#!/usr/bin/env python3
"""Phase 4: honest A/B paired benchmark instrumentation (stdlib core).

Measures CPU mocks in CI; optionally instruments actual NVIDIA GPU stages
through phase4_cuda.py on an explicitly GPU-equipped host.
NEVER treats CPU wall-clock timings as CUDA events or GPU-verification.
Never generates images or patient masks, and never claims algorithm speedup.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
from typing import Callable

from phase2_orca import HarnessContractError, canonical_json, require

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "experiments/configs/phase4-workloads.json"
KINDS = ("cpu", "cuda")


@dataclass(frozen=True)
class Profile:
    profile_id: str
    backend: str
    workload: str
    batch: int
    dtype: str
    tokens: int
    tile_size: int
    cpu_workers: int
    seed: int
    warmup: int
    repetitions: int
    bootstrap_samples: int
    baseline_sleep_ms: float | None
    candidate_sleep_ms: float | None
    gpu_sync_required: bool
    include_transfers: bool

    @classmethod
    def from_config(cls, config: dict, profile_id: str, workers: int | None = None) -> "Profile":
        require(type(config) is dict and config.get("schema_version") == 1,
                "invalid profile schema version")
        available = config.get("profiles")
        require(isinstance(available, list) and available, "empty workload profiles")
        ids = [p.get("id") for p in available]
        require(len(set(ids)) == len(ids), "duplicate benchmark profile id")
        selected = next((p for p in available if p.get("id") == profile_id), None)
        require(selected is not None, "unsupported benchmark profile")
        p = cls(
            profile_id=profile_id, backend=selected["backend"],
            workload=selected["workload"],
            batch=selected["batch"], dtype=selected["dtype"],
            tokens=selected["tokens"], tile_size=selected["tile_size"],
            cpu_workers=workers if workers is not None else selected["cpu_workers"],
            seed=selected["seed"], warmup=selected["warmup"],
            repetitions=selected["repetitions"],
            bootstrap_samples=selected["bootstrap_samples"],
            baseline_sleep_ms=selected.get("baseline_sleep_ms"),
            candidate_sleep_ms=selected.get("candidate_sleep_ms"),
            gpu_sync_required=selected["gpu_sync_required"],
            include_transfers=selected["include_transfers"])
        require(p.backend in KINDS, "unsupported backend")
        for key, value in (("allowed_cpu_workers",p.cpu_workers),
                           ("allowed_dtypes",p.dtype),
                           ("allowed_batch_sizes",p.batch),
                           ("allowed_token_counts",p.tokens),
                           ("allowed_tile_sizes",p.tile_size)):
            require(value in config[key], f"unsupported profile {key}: {value}")
        require(type(p.seed) is int, "seed must be integer")
        require(type(p.warmup) is int and p.warmup >= 3,
                "insufficient warmup: require at least 3 iterations")
        require(type(p.repetitions) is int and p.repetitions >= 7,
                "insufficient paired repetitions (minimum 7)")
        require(type(p.bootstrap_samples) is int and p.bootstrap_samples >= 100,
                "insufficient bootstrap repetitions")
        require(p.dtype == "f32", "unsupported dtype")
        require(p.tile_size > 0 and p.batch > 0 and p.tokens > 0, "invalid workload dimensions")
        if p.backend == "cpu":
            require(p.workload == "checksum_sleep_fixture"
                    and p.gpu_sync_required is False
                    and p.include_transfers is False,
                    "CPU fixture cannot imply GPU event timings")
            for delay in (p.baseline_sleep_ms, p.candidate_sleep_ms):
                require(type(delay) in (int,float) and math.isfinite(delay)
                        and 0 <= delay <= 200, "invalid synthetic delay")
        else:
            require(p.workload == "cuda_add_copy_probe"
                    and p.gpu_sync_required is True and p.include_transfers is True
                    and p.baseline_sleep_ms is None and p.candidate_sleep_ms is None,
                    "CUDA stage requires real GPU event instrumentation and transfers")
        return p


@dataclass(frozen=True)
class Sample:
    variant: str
    backend: str
    requested_device: str
    actual_device: str
    timing_source: str
    synchronized: bool
    gpu_events_verified: bool
    end_to_end_ms: float
    kernel_ms: float
    h2d_ms: float | None
    d2h_ms: float | None
    process_rss_peak_bytes: int | None
    python_traced_peak_bytes: int | None
    gpu_peak_allocated_bytes: int | None
    gpu_peak_reserved_bytes: int | None
    output_digest: str


def validate_sample(sample: Sample, backend: str) -> None:
    require(sample.variant in ("A","B"), "unknown variant")
    require(sample.backend == backend
            and sample.requested_device == backend
            and sample.actual_device == backend,
            "requested backend differs from actually executed device")
    require(type(sample.synchronized) is bool and sample.synchronized,
            "timing requires completed/synchronized operations")
    require(type(sample.output_digest) is str and len(sample.output_digest) == 64
            and all(c in "0123456789abcdef" for c in sample.output_digest),
            "invalid correctness fingerprint")
    for value in (sample.end_to_end_ms,sample.kernel_ms):
        require(type(value) in (int,float) and math.isfinite(value) and value > 0,
                "missing, negative or invalid runtime measurement")
    require(sample.kernel_ms <= sample.end_to_end_ms * 1.5,
            "kernel runtime is inconsistent with end-to-end time")
    for attr in ("process_rss_peak_bytes","python_traced_peak_bytes",
                 "gpu_peak_allocated_bytes","gpu_peak_reserved_bytes"):
        value=getattr(sample,attr)
        require(value is None or (type(value) is int and value >= 0),
                f"invalid peak memory measurement: {attr}")
    if backend=="cuda":
        require(sample.timing_source == "cuda_events"
                and sample.gpu_events_verified is True,
                "CUDA timings require actual CUDA events")
        require(sample.gpu_peak_allocated_bytes is not None
                and sample.gpu_peak_reserved_bytes is not None,
                "missing real GPU peak-memory readings")
        for value in (sample.h2d_ms,sample.d2h_ms):
            require(type(value) in (int,float) and math.isfinite(value) and value > 0,
                    "missing or invalid CUDA H2D/D2H event timing")
    else:
        require(sample.timing_source == "host_perf_counter_ns"
                and sample.gpu_events_verified is False,
                "CPU measurement cannot claim CUDA events")
        require(sample.h2d_ms is None and sample.d2h_ms is None
                and sample.gpu_peak_allocated_bytes is None
                and sample.gpu_peak_reserved_bytes is None,
                "CPU cannot report fake GPU transfer/memory values")


def _rss_peak_bytes() -> int | None:
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak < 0:
        return None
    # macOS reports bytes; Linux reports kilobytes.
    return int(peak if sys.platform=="darwin" else peak*1024)


def _cpu_task(blob: bytes) -> bytes:
    return hashlib.sha256(blob).digest()


def cpu_factory(profile: Profile) -> Callable[[str], Sample]:
    require(profile.backend=="cpu", "wrong benchmark backend")
    random_bytes = random.Random(profile.seed).randbytes(
        profile.batch * profile.tokens * 128
    )
    blobs = tuple(random_bytes for _ in range(profile.cpu_workers))
    # The same checksum is used for both A and B; extra sleep is
    # explicitly a CI-only timing fixture, not algorithm improvement.
    def execute(variant: str) -> Sample:
        require(variant in ("A","B"), "unknown CPU variant")
        delay = profile.baseline_sleep_ms if variant=="A" else profile.candidate_sleep_ms
        tracemalloc.start()
        tracemalloc.reset_peak()
        begin=time.perf_counter_ns()
        with ThreadPoolExecutor(max_workers=profile.cpu_workers) as pool:
            hashes=list(pool.map(_cpu_task,blobs))
        time.sleep(delay / 1000)
        digest=hashlib.sha256(b"".join(hashes)).hexdigest()
        elapsed=(time.perf_counter_ns()-begin)/1e6
        _, peak_alloc=tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return Sample(
            variant=variant,backend="cpu",requested_device="cpu",actual_device="cpu",
            timing_source="host_perf_counter_ns",synchronized=True,
            gpu_events_verified=False,end_to_end_ms=elapsed,kernel_ms=elapsed,
            h2d_ms=None,d2h_ms=None,
            process_rss_peak_bytes=_rss_peak_bytes(),
            python_traced_peak_bytes=peak_alloc,
            gpu_peak_allocated_bytes=None,gpu_peak_reserved_bytes=None,
            output_digest=digest)
    return execute


def percentile(values: list[float], q: float) -> float:
    require(len(values)>0 and all(math.isfinite(v) for v in values)
            and 0 <= q <= 1, "invalid quantile data")
    data=sorted(values)
    idx=(len(data)-1)*q
    low=int(math.floor(idx))
    high=int(math.ceil(idx))
    return data[low]+(data[high]-data[low])*(idx-low)


def latency_stats(values: list[float]) -> dict:
    require(len(values)>=7, "too few samples for a performance summary")
    return {
        "n":len(values), "mean_ms":statistics.fmean(values),
        "stdev_ms":statistics.stdev(values),
        "p50_ms":percentile(values,0.5),
        "p95_ms":percentile(values,0.95),
        "iqr_ms":percentile(values,0.75)-percentile(values,0.25),
        "min_ms":min(values),"max_ms":max(values),
    }


def paired_bootstrap(a: list[float],b: list[float],seed: int,bootstrap_samples: int) -> dict:
    require(len(a)==len(b) and len(a)>=7, "unpaired or insufficient repetitions")
    require(all(math.isfinite(v) and v>0 for v in a+b), "nonfinite/zero samples")
    rng=random.Random(seed)
    n=len(a)
    ratios=[]
    differences=[]
    for _ in range(bootstrap_samples):
        indices=[rng.randrange(n) for _ in range(n)]
        lhs=statistics.median(a[i] for i in indices)
        rhs=statistics.median(b[i] for i in indices)
        ratios.append(lhs/rhs)
        differences.append(statistics.median(a[i]-b[i] for i in indices))
    median_ratio=statistics.median(a)/statistics.median(b)
    lower,upper=percentile(ratios,0.025),percentile(ratios,0.975)
    label=("faster" if lower>1 else "slower" if upper<1 else "inconclusive")
    return {
        "median_a_over_b":median_ratio,
        "speedup_percent":100*(median_ratio-1),
        "bootstrap_95ci_ratio":[lower,upper],
        "bootstrap_95ci_paired_delta_ms":[percentile(differences,0.025),
                                           percentile(differences,0.975)],
        "interpretation":label,
        "ci_samples":bootstrap_samples,
        "order":"AB_BA_interleaved_seeded",
    }


def parse_order(seed: int,repetitions: int) -> list[list[str]]:
    require(repetitions>=7, "need repeated A/B measurements")
    flip=random.Random(seed).randrange(2)
    return [["A","B"] if (i+flip)%2==0 else ["B","A"]
            for i in range(repetitions)]


def run_paired(profile: Profile, fn: Callable[[str],Sample]) -> dict:
    """Every warmup runs A and B. Every measured pair alternates AB/BA."""
    require(profile.warmup>=3, "warmup insufficient")
    for _ in range(profile.warmup):
        for variant in ("A","B"):
            warm=fn(variant)
            validate_sample(warm,profile.backend)
    order=parse_order(profile.seed,profile.repetitions)
    pairs=[]
    for i,seq in enumerate(order):
        recorded={}
        for variant in seq:
            result=fn(variant)
            validate_sample(result,profile.backend)
            recorded[variant]=result
        a=recorded["A"]
        b=recorded["B"]
        require(a.output_digest==b.output_digest,
                "candidate correctness digest differs from baseline")
        pairs.append({"pair_index":i, "order":seq,
                      "A":asdict(a), "B":asdict(b)})
    a_latency=[p["A"]["end_to_end_ms"] for p in pairs]
    b_latency=[p["B"]["end_to_end_ms"] for p in pairs]
    stats={
        "end_to_end": {
            "A":latency_stats(a_latency),
            "B":latency_stats(b_latency),
            "paired":paired_bootstrap(a_latency,b_latency,profile.seed,
                                      profile.bootstrap_samples),
        },
        "kernel": {
            "A":latency_stats([p["A"]["kernel_ms"] for p in pairs]),
            "B":latency_stats([p["B"]["kernel_ms"] for p in pairs]),
        },
    }
    if profile.backend=="cuda":
        for name in ("h2d","d2h"):
            stats[name]={
                "A":latency_stats([p["A"][name+"_ms"] for p in pairs]),
                "B":latency_stats([p["B"][name+"_ms"] for p in pairs]),
            }
    return {"schema_version":1,"status":"passed",
            "bench_kind":"instrumentation_only",
            "backend":profile.backend, "profile_id":profile.profile_id,
            "profile":asdict(profile),
            "seed":profile.seed,"warmup_per_variant":profile.warmup,
            "repetitions":profile.repetitions,
            "samples":pairs,"summary":stats,
            "gpu_runtime_verified":profile.backend=="cuda",
            "algorithmic_speedup_claim":False,
            "note":"CPU profiles deliberately insert different sleep durations; "
                   "CUDA profile measures only a GPU add/copy probe, not DINOv2."}


def validate_report(report: dict) -> None:
    require(type(report) is dict and report.get("schema_version")==1
            and report.get("status")=="passed", "malformed/failed benchmark report")
    require(report.get("backend") in KINDS, "invalid report backend")
    p=report.get("profile",{})
    require(type(p) is dict
            and p.get("backend")==report["backend"]
            and p.get("profile_id")==report.get("profile_id"),
            "benchmark profile mismatch")
    repetitions=p.get("repetitions")
    warmup=p.get("warmup")
    require(type(repetitions) is int and repetitions>=7, "insufficient recorded repeats")
    require(type(warmup) is int and warmup>=3
            and report.get("warmup_per_variant")==warmup,
            "insufficient warmup")
    require(report.get("repetitions")==repetitions
            and len(report.get("samples",[]))==repetitions,
            "report sample count mismatch")
    require(report.get("gpu_runtime_verified") is (report["backend"]=="cuda")
            and report.get("algorithmic_speedup_claim") is False,
            "false GPU or speedup claim")
    require(report.get("seed")==p.get("seed"), "seed mismatch between run and profile")
    if report["backend"]=="cuda":
        gpu=report.get("environment",{}).get("gpu",{})
        require(gpu.get("actual_device")=="cuda"
                and gpu.get("cuda_events_measured") is True
                and type(gpu.get("device_name")) is str
                and bool(gpu["device_name"]),
                "missing real GPU provenance in report")
    order=parse_order(report.get("seed"),repetitions)
    for i,entry in enumerate(report["samples"]):
        require(entry["pair_index"]==i and entry["order"]==order[i],
                "unpaired/not interleaved samples")
        samples=[]
        for label in order[i]:
            raw=entry[label]
            require(type(raw) is dict
                    and set(raw)==set(Sample.__dataclass_fields__),
                    "incomplete timing record")
            sample=Sample(**raw)
            validate_sample(sample,report["backend"])
            require(sample.variant==label,"mislabelled A/B variant")
            samples.append(sample)
        require(samples[0].output_digest==samples[1].output_digest,
                "missing correctness parity")
    summary=report.get("summary",{})
    stages=("end_to_end","kernel","h2d","d2h") if report["backend"]=="cuda" else ("end_to_end","kernel")
    for stage in stages:
        column=stage+"_ms"
        values=summary.get(stage,{})
        for variant in ("A","B"):
            observed=[entry[variant][column] for entry in report["samples"]]
            require(values.get(variant)==latency_stats(observed),
                    f"inconsistent/forged summary statistics: {stage}/{variant}")
    if report["backend"]=="cpu":
        require("h2d" not in summary and "d2h" not in summary,
                "CPU report may not claim transfer statistics")
    computed=paired_bootstrap(
        [entry["A"]["end_to_end_ms"] for entry in report["samples"]],
        [entry["B"]["end_to_end_ms"] for entry in report["samples"]],
        report["seed"], p["bootstrap_samples"])
    require(summary.get("end_to_end",{}).get("paired")==computed,
            "paired intervals were not computed from recorded samples")


def _env_summary() -> dict:
    try:
        git_sha=subprocess.check_output(
            ["git","rev-parse","HEAD"],cwd=ROOT,text=True,
            stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError,subprocess.CalledProcessError):
        git_sha="unavailable"
    return {
        "git_sha":git_sha,
        "python":sys.version.split()[0],
        "platform":platform.platform(),
        "machine":platform.machine(),
        "cpu_count":os.cpu_count(),
        "clock":"time.perf_counter_ns for end-to-end/CPU; CUDA events for device phases",
        "measurement_time_utc":datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--profile",default="ci-cpu-mock")
    parser.add_argument("--workers",type=int,default=None)
    parser.add_argument("--output",type=Path,
                        default=ROOT/"results/phase4/benchmark.json")
    args=parser.parse_args()
    try:
        profiles=json.loads(args.config.read_text(encoding="utf-8"))
        profile=Profile.from_config(profiles,args.profile,args.workers)
        if profile.backend=="cpu":
            # Keep the configured worker budget explicit for future native
            # operator adapters; only the profile's thread pool runs here.
            for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS"):
                os.environ[key]=str(profile.cpu_workers)
            fn=cpu_factory(profile)
        else:
            # CUDA dependencies must NOT be imported on the CPU CI path.
            from phase4_cuda import cuda_factory
            fn=cuda_factory(profile)
        report=run_paired(profile,fn)
        report["environment"]=_env_summary()
        if profile.backend=="cuda":
            require(getattr(fn,"gpu_metadata",{}).get("actual_device")=="cuda",
                    "GPU metadata missing: CUDA was not confirmed")
            report["environment"]["gpu"]=fn.gpu_metadata
        validate_report(report)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,sort_keys=True,
                                          allow_nan=False)+"\n",encoding="utf-8")
        metrics=report["summary"]["end_to_end"]["paired"]
        print(json.dumps({"status":"passed","profile":profile.profile_id,
            "backend":profile.backend,"pairs":profile.repetitions,
            "median_a_over_b":metrics["median_a_over_b"],
            "95ci":metrics["bootstrap_95ci_ratio"],
            "interpretation":metrics["interpretation"],
            "not_scientific_speedup_evidence":True,
            "output":str(args.output)},indent=2,sort_keys=True))
        return 0
    except (HarnessContractError,ValueError,OSError,KeyError,TypeError,
            RuntimeError,MemoryError,ModuleNotFoundError) as exc:
        # Persist an explicit failure, replacing any stale previous SUCCESS.
        # A failure record is intentionally invalid for acceptance.
        failed={"schema_version":1,"status":"failed",
                "profile_id":args.profile,"failure_reason":str(exc),
                "gpu_runtime_verified":False,
                "algorithmic_speedup_claim":False}
        try:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(failed,indent=2,sort_keys=True)+"\n",
                                   encoding="utf-8")
        except OSError:
            pass
        print(f"Phase 4 benchmark FAILED: {exc}",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
