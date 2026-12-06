"""Phase 4 honest benchmarking: pure CPU mock, real GPU-only contract guards."""
from __future__ import annotations

from dataclasses import replace, asdict
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase2_orca import HarnessContractError
from phase4_benchmark import (
    CONFIG,Profile,Sample,cpu_factory,run_paired,validate_sample,
    validate_report,percentile,latency_stats,paired_bootstrap,
    parse_order,main
)
from phase4_cuda import preflight_gpu


def config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def profile(**patches):
    cfg=config()
    item=next(p for p in cfg["profiles"] if p["id"]=="ci-cpu-mock")
    item.update(patches)
    return Profile.from_config(cfg,"ci-cpu-mock")


def sample(variant="A",duration=10.0,**patches):
    values=dict(variant=variant,backend="cpu",requested_device="cpu",
                actual_device="cpu",timing_source="host_perf_counter_ns",
                synchronized=True,gpu_events_verified=False,
                end_to_end_ms=float(duration),kernel_ms=float(duration),
                h2d_ms=None,d2h_ms=None,process_rss_peak_bytes=1024,
                python_traced_peak_bytes=512,
                gpu_peak_allocated_bytes=None,
                gpu_peak_reserved_bytes=None,output_digest="a"*64)
    values.update(patches)
    return Sample(**values)


def predictable_runner(mode="faster"):
    count={"A":0,"B":0}
    def run(variant):
        i=count[variant]
        count[variant]+=1
        # Wall-clock fixture is already tested separately. This deterministic
        # observer verifies interval statistics without OS scheduling jitter.
        if mode=="faster":
            duration=10.0+(i%3)*.1 if variant=="A" else 4.0+(i%3)*.1
        elif mode=="slower":
            duration=5.0+(i%3)*.1 if variant=="A" else 12.0+(i%3)*.1
        else:
            duration=8.0+(i%3)*.1
        return sample(variant,duration)
    return run,count


class Phase4Contracts(unittest.TestCase):
    def test_profiles_cpu_workers_and_resources_are_versioned(self):
        cfg=config()
        self.assertEqual(cfg["schema_version"],1)
        self.assertEqual(cfg["allowed_cpu_workers"],[1,2,4,6,8])
        for w in cfg["allowed_cpu_workers"]:
            p=Profile.from_config(cfg,"ci-cpu-mock",workers=w)
            self.assertEqual(p.cpu_workers,w)
        p=Profile.from_config(cfg,"local-cuda-transfer-smoke")
        self.assertEqual(p.backend,"cuda")
        self.assertTrue(p.gpu_sync_required and p.include_transfers)
        self.assertEqual(p.dtype,"f32")
        self.assertEqual(p.tokens,1370)
        self.assertEqual(p.tile_size,518)

    def test_warmup_is_enforced_and_negative_counts_fail(self):
        for kwargs in ({"warmup":0},{"warmup":2},{"repetitions":1},
                       {"repetitions":6},{"bootstrap_samples":12},
                       {"seed":"bad"},{"dtype":"f16"},{"tokens":37}):
            with self.subTest(kwargs=kwargs),self.assertRaises(HarnessContractError):
                profile(**kwargs)

    def test_gpu_profile_must_demand_events_and_transfers(self):
        cfg=config()
        for update in ({"gpu_sync_required":False},{"include_transfers":False},
                       {"workload":"checksum_sleep_fixture"},
                       {"baseline_sleep_ms":1}):
            bad=copy.deepcopy(cfg)
            next(p for p in bad["profiles"]
                 if p["id"]=="local-cuda-transfer-smoke").update(update)
            with self.subTest(update=update),self.assertRaises(HarnessContractError):
                Profile.from_config(bad,"local-cuda-transfer-smoke")

    def test_true_wall_clock_cpu_fixture_only_reports_cpu(self):
        p=profile(warmup=3,repetitions=7)
        run=run_paired(p,cpu_factory(p))
        validate_report(run)
        self.assertEqual(run["backend"],"cpu")
        self.assertFalse(run["gpu_runtime_verified"])
        self.assertFalse(run["algorithmic_speedup_claim"])
        self.assertEqual(len(run["samples"]),7)
        for pair in run["samples"]:
            for key in ("A","B"):
                s=pair[key]
                self.assertGreater(s["kernel_ms"],0)
                self.assertEqual(s["timing_source"],"host_perf_counter_ns")
                self.assertIsNone(s["h2d_ms"])
                self.assertIsNone(s["d2h_ms"])
                self.assertIsNone(s["gpu_peak_allocated_bytes"])

    def test_interleaved_order_is_deterministic_balanced(self):
        for seed in (1,42,20261206):
            a=parse_order(seed,9)
            self.assertEqual(a,parse_order(seed,9))
            self.assertEqual(sum(x==["A","B"] for x in a),5 if a[0]==["A","B"] else 4)
            self.assertEqual(sum(x==["B","A"] for x in a),4 if a[0]==["A","B"] else 5)
            self.assertTrue(all(a[i]!=a[i+1] for i in range(8)))

    def test_paired_known_better_and_worse_detected(self):
        p=profile(repetitions=9)
        better,count=predictable_runner("faster")
        r=run_paired(p,better)
        validate_report(r)
        self.assertEqual(count,{"A":12,"B":12})
        self.assertEqual(r["summary"]["end_to_end"]["paired"]["interpretation"],"faster")
        self.assertGreater(r["summary"]["end_to_end"]["paired"]["median_a_over_b"],2)
        worse,_=predictable_runner("slower")
        r2=run_paired(p,worse)
        self.assertEqual(r2["summary"]["end_to_end"]["paired"]["interpretation"],"slower")
        self.assertLess(r2["summary"]["end_to_end"]["paired"]["median_a_over_b"],1)

    def test_equal_known_runtimes_are_inconclusive(self):
        p=profile()
        r=run_paired(p,predictable_runner("same")[0])
        self.assertEqual(r["summary"]["end_to_end"]["paired"]["interpretation"],"inconclusive")

    def test_p50_p95_and_variance_are_reported(self):
        v=[1,2,3,4,5,6,7,8,9]
        s=latency_stats(v)
        self.assertEqual(s["n"],9)
        self.assertEqual(s["p50_ms"],5)
        self.assertAlmostEqual(s["p95_ms"],8.6)
        self.assertEqual(s["iqr_ms"],4)
        self.assertGreater(s["stdev_ms"],0)
        self.assertEqual(percentile([2,4,8],.25),3)
        with self.assertRaises(HarnessContractError):
            latency_stats([0,1,2])

    def test_bootstrap_intervals_are_reproducible_and_paired(self):
        a=[10.,11.,9.,12.,10.,11.,10.]
        b=[5.,6.,4.,7.,5.,6.,5.]
        x=paired_bootstrap(a,b,11,500)
        self.assertEqual(x,paired_bootstrap(a,b,11,500))
        self.assertGreater(x["bootstrap_95ci_ratio"][0],1)
        with self.assertRaises(HarnessContractError):
            paired_bootstrap(a,b[:-1],11,500)

    def test_no_gpu_driver_is_error_not_cpu_fallback(self):
        with patch("phase4_cuda.shutil.which",return_value=None):
            with self.assertRaisesRegex(HarnessContractError,"NVIDIA driver missing"):
                preflight_gpu()

    def test_out_of_memory_and_execution_failure_abort_without_success(self):
        p=profile()
        def oom(_variant):
            raise MemoryError("simulated OOM")
        with self.assertRaisesRegex(MemoryError,"OOM"):
            run_paired(p,oom)
        def runtime(_variant):
            raise RuntimeError("device reset")
        with self.assertRaisesRegex(RuntimeError,"device reset"):
            run_paired(p,runtime)

    def test_incomplete_cpu_measurement_and_forged_gpu_are_rejected(self):
        invalid=[
            {"synchronized":False},
            {"timing_source":"cuda_events"},
            {"gpu_events_verified":True},
            {"h2d_ms":0.5},
            {"gpu_peak_allocated_bytes":2048},
            {"actual_device":"cuda"},
            {"end_to_end_ms":float("nan")},
            {"kernel_ms":-1},
            {"kernel_ms":40.0},
            {"output_digest":""},
            {"process_rss_peak_bytes":-1},
        ]
        for p in invalid:
            with self.subTest(bad=p),self.assertRaises(HarnessContractError):
                validate_sample(sample(**p),"cpu")

    def test_gpu_samples_fail_if_events_transfer_memory_or_sync_missing(self):
        base=sample(backend="cuda",requested_device="cuda",actual_device="cuda",
                    timing_source="cuda_events",synchronized=True,
                    gpu_events_verified=True,h2d_ms=.5,d2h_ms=.5,
                    gpu_peak_allocated_bytes=2048,gpu_peak_reserved_bytes=4096)
        validate_sample(base,"cuda")
        bads=[{"gpu_events_verified":False},{"timing_source":"host_perf_counter_ns"},
              {"synchronized":False},{"h2d_ms":None},{"d2h_ms":0.0},
              {"gpu_peak_allocated_bytes":None},{"gpu_peak_reserved_bytes":None},
              {"actual_device":"cpu"}]
        for change in bads:
            with self.subTest(change=change),self.assertRaises(HarnessContractError):
                validate_sample(replace(base,**change),"cuda")

    def test_wrong_output_digest_prevents_false_speedup(self):
        p=profile()
        def altered(variant):
            return sample(variant,10.0 if variant=="A" else 5.0,
                          output_digest=("a" if variant=="A" else "b")*64)
        with self.assertRaisesRegex(HarnessContractError,"correctness digest"):
            run_paired(p,altered)

    def test_duplicate_or_malformed_report_rows_fail(self):
        r=run_paired(profile(),predictable_runner()[0])
        validate_report(r)
        for mutate in ("missing","wrongorder","few","fakestatus","fakegpu","warmup","forgedstats","seed"):
            bad=copy.deepcopy(r)
            if mutate=="missing":
                del bad["samples"][0]["A"]["kernel_ms"]
            elif mutate=="wrongorder":
                bad["samples"][0]["order"].reverse()
            elif mutate=="few":
                bad["samples"].pop()
            elif mutate=="fakestatus":
                bad["status"]="failed"
            elif mutate=="fakegpu":
                bad["gpu_runtime_verified"]=True
            elif mutate=="warmup":
                bad["warmup_per_variant"]=0
            elif mutate=="forgedstats":
                bad["summary"]["end_to_end"]["A"]["p95_ms"]=0.0001
            elif mutate=="seed":
                bad["seed"]=22
            with self.subTest(mutate=mutate),self.assertRaises(
                    (HarnessContractError,KeyError,TypeError)):
                validate_report(bad)

    def test_cli_failure_replaces_stale_success_and_validator_rejects_it(self):
        import io
        from contextlib import redirect_stderr
        from phase4_benchmark import main
        from phase4_validate import main as validator
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"report.json"
            path.write_text('{"status":"passed","gpu_runtime_verified":true}')
            with patch.object(sys,"argv",["phase4_benchmark.py",
                                          "--profile","unsupported",
                                          "--output",str(path)]),redirect_stderr(io.StringIO()):
                self.assertEqual(main(),1)
            failed=json.loads(path.read_text())
            self.assertEqual(failed["status"],"failed")
            self.assertFalse(failed["gpu_runtime_verified"])
            with patch.object(sys,"argv",["phase4_validate.py",
                                          "--input",str(path)]),redirect_stderr(io.StringIO()):
                self.assertEqual(validator(),1)

    def test_cli_writes_valid_json_and_does_not_write_images(self):
        import io
        from contextlib import redirect_stdout
        from phase4_benchmark import main
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"perf.json"
            with patch.object(sys,"argv",["phase4_benchmark.py",
                                          "--profile","ci-cpu-mock",
                                          "--output",str(path)]),redirect_stdout(io.StringIO()):
                self.assertEqual(main(),0)
            record=json.loads(path.read_text())
            validate_report(record)
            self.assertEqual(record["environment"]["clock"],
                "time.perf_counter_ns for end-to-end/CPU; CUDA events for device phases")
            self.assertFalse(record["gpu_runtime_verified"])
            self.assertEqual(sorted(x.suffix for x in Path(temp).iterdir()),[".json"])


if __name__=="__main__":
    unittest.main()
