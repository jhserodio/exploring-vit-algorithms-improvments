"""Phase 2 conformance tests. All spatial source pixels come from ORCA."""
from __future__ import annotations

from dataclasses import replace
import copy
import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_orca_dataset import decode_png
from phase2_orca import (HarnessContractError, build_manifest, validate_manifest,
                         spatial_coverage, compare_spatial, canonical_json)
from phase2_numeric import (TensorFrame, compare, oracle, softmax, attention,
                            ReferenceOracle,
                            IdentityCandidate, PerturbedCandidate,
                            SwappedTokensCandidate, run_candidate)
from phase2_cli import compare_math_cases, do_mock_report

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ORCA_512x512"


class DatasetContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = build_manifest(DATA)

    def test_all_200_pairs_and_101_cases_are_indexed(self):
        man=self.manifest
        validate_manifest(man,DATA,content_check=True)
        self.assertEqual(len(man["pairs"]),200)
        self.assertEqual(sum(p["split"]=="training" for p in man["pairs"]),100)
        self.assertEqual(sum(p["split"]=="testing" for p in man["pairs"]),100)
        self.assertEqual(len(set(p["case_id"] for p in man["pairs"])),101)
        self.assertEqual(len(canonical_json(man)),len(canonical_json(build_manifest(DATA))))

    def test_schema_contract_and_labels_are_versioned(self):
        schema=json.loads((ROOT/"experiments/schemas/orca-manifest.schema.json").read_text())
        self.assertEqual(schema["$schema"],"https://json-schema.org/draft/2020-12/schema")
        self.assertEqual(schema["properties"]["pairs"]["minItems"],200)
        self.assertTrue(set(schema["required"]) <= set(self.manifest))

    def test_wrong_mask_or_core_cannot_be_used(self):
        bad=copy.deepcopy(self.manifest)
        bad["pairs"][0]["mask_path"]=bad["pairs"][1]["mask_path"]
        with self.assertRaisesRegex(HarnessContractError,"cross-pair"):
            validate_manifest(bad,DATA,content_check=False)

    def test_wrong_sha_is_detected_against_source_content(self):
        bad=copy.deepcopy(self.manifest)
        bad["pairs"][0]["image_sha256"]="0"*64
        with self.assertRaisesRegex(HarnessContractError,"image hash changed"):
            validate_manifest(bad,DATA,content_check=True)

    def test_case_leakage_and_split_metadata_are_rejected(self):
        bad=copy.deepcopy(self.manifest)
        bad["pairs"][0]["split"]="testing"
        with self.assertRaisesRegex(HarnessContractError,"wrong split"):
            validate_manifest(bad,DATA,content_check=False)
        bad=copy.deepcopy(self.manifest)
        bad["pairs"][0]["case_id"]="TCGA-XX-XXXX"
        with self.assertRaisesRegex(HarnessContractError,"identity mismatch"):
            validate_manifest(bad,DATA,content_check=False)

    def test_invalid_manifest_device_seed_and_tolerance_are_rejected(self):
        for prop,value in (("requested_device","cuda"),("seed","123")):
            bad=copy.deepcopy(self.manifest);bad[prop]=value
            with self.assertRaises(HarnessContractError):
                validate_manifest(bad,DATA,content_check=False)
        bad=copy.deepcopy(self.manifest)
        bad["tolerances"]["max_abs"]=float("nan")
        with self.assertRaises(HarnessContractError):
            validate_manifest(bad,DATA,content_check=False)

    def test_cannot_escape_dataset_root_with_manifest_path(self):
        bad=copy.deepcopy(self.manifest)
        bad["pairs"][0]["image_path"]="../other.png"
        with self.assertRaisesRegex(HarnessContractError,"outside dataset"):
            validate_manifest(bad,DATA,content_check=False)

    def test_spatial_mask_nearest_labels_and_patch_coverage(self):
        pair=self.manifest["pairs"][0]
        m=spatial_coverage(pair,DATA)
        self.assertEqual(m["patch_grid"],[37,37])
        self.assertEqual(m["crop"],{"x":37,"y":37,"size":518,
                                   "interpolation":"nearest",
                                   "rgb_interpolation":"CatmullRom"})
        self.assertEqual(len(m["patch_white_fractions"]),1369)
        self.assertEqual(sum(round(v*196) for v in m["patch_white_fractions"]),
                         m["cropped_white_pixels"])
        self.assertGreater(m["retained_white_fraction"],0)
        self.assertLessEqual(m["retained_white_fraction"],1)
        compare_spatial(m,spatial_coverage(pair,DATA))

    def test_cropped_mask_classes_and_wrong_class_fail(self):
        pair=self.manifest["pairs"][0]
        raw=decode_png(DATA/pair["mask_path"],pixel_counts=True,return_pixels=True)["pixels"]
        self.assertEqual(set(raw),{0,255})
        corrupt=bytearray(raw)
        corrupt[0]=127
        with self.assertRaisesRegex(HarnessContractError,"discrete mask"):
            spatial_coverage(pair,DATA,label_bytes=bytes(corrupt))

    def test_shifted_mask_and_patch_permutation_fail(self):
        pair=self.manifest["pairs"][0]
        a=spatial_coverage(pair,DATA)
        shifted=spatial_coverage(pair,DATA,crop_shift_x=1)
        with self.assertRaisesRegex(HarnessContractError,"misaligned crop"):
            compare_spatial(a,shifted)
        swapped=copy.deepcopy(a)
        vals=swapped["patch_white_fractions"]
        indices=(vals.index(min(vals)),vals.index(max(vals)))
        self.assertNotEqual(indices[0],indices[1])
        vals[indices[0]],vals[indices[1]]=vals[indices[1]],vals[indices[0]]
        with self.assertRaisesRegex(HarnessContractError,"swapped/shifted patch"):
            compare_spatial(a,swapped)

    def test_masks_of_other_actual_orca_core_are_not_interchangeable(self):
        pair=self.manifest["pairs"][0]
        alt=next(x for x in self.manifest["pairs"]
                 if x["split"]==pair["split"] and x["case_id"]==pair["case_id"]
                 and x["core_id"]!=pair["core_id"])
        expected=spatial_coverage(pair,DATA)
        wrong=spatial_coverage(alt,DATA)
        with self.assertRaises(HarnessContractError):
            compare_spatial(expected,wrong)

    def test_coordinates_may_not_claim_unverified_wsi_origin(self):
        p=copy.deepcopy(self.manifest)
        p["pairs"][0]["wsi_x"]=123
        with self.assertRaisesRegex(HarnessContractError,"unverified WSI"):
            validate_manifest(p,DATA,content_check=False)


class NumericContracts(unittest.TestCase):
    def test_versioned_fixture_catalog(self):
        s=compare_math_cases(ROOT/"experiments/fixtures/numeric_cases.json")
        self.assertEqual(s["failed"],0)
        self.assertGreaterEqual(s["passed"],10)

    def test_reference_oracle_evaluates_operation_without_checkpoint(self):
        frame=ReferenceOracle().evaluate("residual",{"a":[2.0,3.0],"b":[4.0,-1.0]})
        self.assertEqual(frame.values,(6.0,2.0))
        self.assertEqual(frame.shape,(2,))
        self.assertEqual(frame.model_revision,ReferenceOracle.revision)
        self.assertTrue(run_candidate(frame,IdentityCandidate())["passed"])

    def test_1370_token_attention_softmax_and_padding(self):
        logits=[-10000.0]*1370
        logits[123]=10000.0
        allowed=[True]*1370
        allowed[123]=False
        got=softmax(logits,allowed)
        self.assertEqual(got[123],0)
        self.assertAlmostEqual(sum(got),1.0,places=9)
        self.assertTrue(all(math.isfinite(x) for x in got))
        with self.assertRaises(HarnessContractError):
            softmax([0.0,1.0],[False,False])

    def test_masked_attention_shape(self):
        got=attention([[1,0]],[[1,0],[0,1]],[[7,8],[9,10]],[[True,False]])
        self.assertEqual(got,[[7,8]])

    def test_bad_shapes_dtype_nan_and_device_rejected(self):
        for kwargs in (
            {"shape":(2,2),"values":(0.0,)},
            {"shape":(1,),"values":(float("nan"),)},
            {"shape":(1,),"values":(0.0,),"dtype":"f16"},
            {"shape":(1,),"values":(0.0,),
             "requested_device":"cuda","actual_device":"cpu"}
        ):
            with self.assertRaises(HarnessContractError):
                TensorFrame(**kwargs)

    def test_identity_passes_mutation_and_patch_swaps_fail(self):
        src=TensorFrame((3,2),(1.0,2.0,5.0,6.0,9.0,10.0),
                        token_order=(0,1,2),source_hash="test")
        self.assertTrue(run_candidate(src,IdentityCandidate())["passed"])
        self.assertFalse(run_candidate(src,PerturbedCandidate())["passed"])
        self.assertFalse(run_candidate(src,SwappedTokensCandidate())["passed"])

    def test_identity_does_not_hide_layout_seed_or_source_change(self):
        src=TensorFrame((2,1),(1.0,2.0),token_order=(0,1))
        for mutation in (
            replace(src,seed=4),
            replace(src,layout="CHW"),
            replace(src,token_order=(1,0)),
            replace(src,source_hash="tampered")):
            result=compare(src,mutation)
            self.assertFalse(result.passed)
            self.assertIn("contract_mismatch",result.failure_reason)

    def test_relative_l2_and_max_abs_both_enforced(self):
        src=TensorFrame((2,), (0.0,0.0))
        other=TensorFrame((2,), (0.0001,0.0))
        self.assertFalse(compare(src,other,max_abs=0.001,relative_l2=0.1).passed)
        self.assertTrue(compare(src,src,max_abs=0,relative_l2=0).passed)

    def test_mock_json_report_only_contains_scalar_tensors(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"result.json"
            result=do_mock_report(out)
            self.assertTrue(result["identity"]["passed"])
            self.assertFalse(result["perturb"]["passed"])
            self.assertFalse(result["swapped_tokens"]["passed"])
            self.assertEqual(json.loads(out.read_text())["schema_version"],1)


if __name__=="__main__":
    unittest.main()
