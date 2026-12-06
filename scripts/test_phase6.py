#!/usr/bin/env python3
"""Phase 6 regression-contract tests (stdlib only; no clinical outputs)."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from phase2_orca import HarnessContractError
from phase6_registry import (SOURCES, ROOT, baseline_identity, compare, digest,
                             make_record, validate, write_bundle)


class Phase6Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.identity=baseline_identity()
        cls.env={"hardware":{"machine":"test","platform":"Linux","cpu_count":1,"gpu":None},
                 "driver":None,"cuda":None,"rust":"1.100.0","python":"3.12"}

    def record(self, **overrides):
        return make_record("CPU-CI","passed",identity=copy.deepcopy(self.identity),
                           environment=copy.deepcopy(self.env),**overrides)

    def test_repeated_inputs_and_json_csv_md(self):
        a=self.record()
        b=self.record()
        self.assertEqual(compare(a,b)["gate"],"passed")
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            write_bundle(a,out)
            write_bundle(a,out)
            key=digest(a)
            self.assertEqual(json.loads((out/(key+".json")).read_text()),a)
            self.assertIn("record_sha256", (out/(key+".csv")).read_text())
            self.assertIn("informational only",(out/(key+".md")).read_text())

    def test_drift_in_fixture_is_detected(self):
        a=self.record()
        b=copy.deepcopy(a)
        b["identity"]["files_sha256"]["numeric_fixtures"]="f"*64
        self.assertEqual(compare(a,b)["differences"],["identity.files_sha256"])

    def test_seed_and_identity_and_correctness_gates(self):
        a=self.record()
        b=self.record(seed=5)
        self.assertIn("seed",compare(a,b)["differences"])
        b=copy.deepcopy(a)
        b["identity"]["preprocess_revision"]="another"
        self.assertIn("identity.preprocess_revision",compare(a,b)["differences"])

    def test_negative_outcomes_preserved(self):
        for status,reason in (("failed","operator_mismatch"),("oom","memory_limit"),
                              ("excluded","unsupported_backend")):
            r=make_record("CPU-CI",status,reason,identity=copy.deepcopy(self.identity),
                          environment=copy.deepcopy(self.env))
            self.assertEqual(r["outcome"],status)
            self.assertEqual(r["reason"],reason)
            self.assertEqual(compare(r,r)["gate"],"failed")

    def test_no_fake_success_or_gpu(self):
        with self.assertRaises(HarnessContractError):
            self.record(reason="failed")
        with self.assertRaises(HarnessContractError):
            make_record("GPU-local","passed",identity=self.identity,environment=self.env)
        with self.assertRaises(HarnessContractError):
            make_record("source-only","excluded","/private/path",
                        identity=self.identity,environment=self.env)

    def test_forged_claims_and_missing_hashes(self):
        a=self.record()
        for mutate in (
            lambda x:x["claims"].update(clinical_validated=True),
            lambda x:x["claims"].update(gpu_verified=True),
            lambda x:x["identity"]["files_sha256"].pop("orca_manifest"),
            lambda x:x["correctness"].update(status="passed"),
        ):
            b=copy.deepcopy(a)
            mutate(b)
            with self.assertRaises((HarnessContractError,KeyError)):
                validate(b)

    def test_time_changes_do_not_fail_gate(self):
        a=self.record()
        b=copy.deepcopy(a)
        b["environment"]["hardware"]["cpu_count"]=8
        self.assertEqual(compare(a,b)["gate"],"passed")


if __name__=="__main__":
    unittest.main()
