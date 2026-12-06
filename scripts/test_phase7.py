#!/usr/bin/env python3
"""Phase 7 end-to-end and failure-injection tests; CPU fixtures only."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from phase2_orca import HarnessContractError
from phase3_registry import AdapterRegistry
from phase4_benchmark import Profile
from phase7_pipeline import ARGS, ADAPTERS, execute


class Phase7Tests(unittest.TestCase):
    def test_end_to_end_creates_reproducible_metadata_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            result=execute(root)
            self.assertEqual(result["status"],"passed")
            self.assertTrue(result["baseline_passed"])
            self.assertTrue(result["identity_plugin_passed"])
            self.assertTrue(result["corrupt_plugin_rejected"])
            self.assertEqual(result["negative_failure_reason"],"numerical_divergence")
            self.assertFalse(result["gpu_runtime_verified"])
            self.assertEqual(result["registry_comparison"],"passed")
            a=list((root/"run-a").glob("*.json"))
            b=list((root/"run-b").glob("*.json"))
            self.assertEqual(len(a),1)
            self.assertEqual(len(b),1)
            self.assertEqual(a[0].name,b[0].name)
            payload=(root/"summary.json").read_text()
            self.assertNotIn("TCGA-",payload)
            self.assertNotIn(".png",payload)
            self.assertFalse(json.loads(payload)["clinical_validated"])

    def test_corrupt_plugin_is_a_real_negative(self):
        registry=AdapterRegistry.from_files()
        bad=registry.run(*ADAPTERS,"gemm",ARGS,"phase3-corrupt-v1")
        self.assertFalse(bad["passed"])
        self.assertGreater(bad["max_abs"],1e-6)

    def test_gpu_profile_is_rejected_before_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(HarnessContractError):
                execute(Path(temp),profile_id="local-cuda-transfer-smoke")

    def test_corrupt_candidate_cannot_be_recorded_as_success(self):
        original=AdapterRegistry.run
        def forged(self,*args,**kwargs):
            result=original(self,*args,**kwargs)
            if args[4] == "phase3-corrupt-v1":
                result["passed"]=True
            return result
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(AdapterRegistry,"run",forged):
                with self.assertRaises(HarnessContractError):
                    execute(Path(temp))

    def test_unregistered_plugin_fails_closed(self):
        registry=AdapterRegistry.from_files()
        with self.assertRaises(HarnessContractError):
            registry.run(*ADAPTERS,"gemm",ARGS,"unregistered-plugin")


if __name__=="__main__":
    unittest.main()
