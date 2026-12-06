"""Phase 5 audit regression: no new images, no clinical/rights inventions."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase2_orca import HarnessContractError
from phase5_provenance import (
    DATASET, LOCK, MANIFEST, POLICY, ROOT, TRANSFORM,
    audit, check_locked_dataset, coverage_node, original_node,
    planned_crop_node, read_json, slide_id, validate_lineage,
    validate_source_policy
)
from phase5_metrics import make_coverage_metric,validate_technical_metric

try:
    from jsonschema import Draft202012Validator
except ImportError:
    Draft202012Validator = None


class Phase5Provenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=read_json(MANIFEST)
        cls.policy=read_json(POLICY)
        cls.lock=read_json(LOCK)
        cls.originals=[original_node(p) for p in cls.manifest["pairs"]]

    def test_01_policy_is_explicitly_uncertain_and_fail_closed(self):
        validate_source_policy(self.policy)
        self.assertEqual(self.policy["redistribution"]["status"],"permission_not_confirmed")
        self.assertEqual(self.policy["redistribution"]["decision"],
                         "do_not_redistribute_new_copies")
        self.assertEqual(self.policy["repository_copy"]["clinical_label_mapping"],"unknown")
        self.assertEqual(self.policy["repository_copy"]["actual_mask_values"],[0,255])
        self.assertFalse(self.policy["clinical_evaluation_allowed"])
        self.assertFalse(self.policy["annotator_verified_against_original"])

    def test_02_locked_tree_manifest_and_real_source_bytes_verified(self):
        report,graph=audit(self.manifest,DATASET,self.policy,self.lock,
                           with_coverage=False)
        self.assertEqual(report["validation"],"passed")
        self.assertEqual(report["original_pairs"],200)
        self.assertEqual(report["tcga_case_groups"],101)
        self.assertEqual(report["slide_groups"],101)
        self.assertEqual(len(graph),200)
        self.assertFalse(report["allow_new_redistribution"])
        self.assertFalse(report["wsi_physical_coordinates_verified"])
        self.assertFalse(report["clinical_binary_mapping_verified"])

    def test_03_split_isolation_core_counts_and_slide_groups(self):
        s=validate_lineage(self.originals,self.manifest)
        self.assertEqual(s["cross_split_case_leaks"],0)
        self.assertEqual(s["cross_split_slide_leaks"],0)
        self.assertEqual(s["exact_duplicate_rgb_files"],0)
        self.assertEqual(s["exact_duplicate_mask_files"],0)
        counts={"training":{},"testing":{}}
        for pair in self.manifest["pairs"]:
            case=pair["case_id"]
            counts[pair["split"]][case]=counts[pair["split"]].get(case,0)+1
        self.assertEqual(sorted(counts["training"].values()).count(1),2)
        self.assertEqual(sorted(counts["training"].values()).count(2),49)
        self.assertEqual(sorted(counts["testing"].values()).count(2),50)
        self.assertEqual(len(set(slide_id(p["image_path"])
                                 for p in self.manifest["pairs"])),101)

    def test_04_cross_split_case_copy_is_rejected(self):
        broken=copy.deepcopy(self.manifest)
        original=next(p for p in broken["pairs"] if p["split"]=="training")
        other=next(p for p in broken["pairs"] if p["split"]=="testing")
        other["case_id"]=original["case_id"]
        with self.assertRaisesRegex(HarnessContractError,"case leakage"):
            validate_lineage([original_node(p) for p in broken["pairs"]],broken)

    def test_05_cross_split_duplicate_bytes_are_rejected(self):
        for field in ("image_sha256","mask_sha256"):
            broken=copy.deepcopy(self.manifest)
            a=next(p for p in broken["pairs"] if p["split"]=="training")
            b=next(p for p in broken["pairs"] if p["split"]=="testing")
            b[field]=a[field]
            with self.subTest(field=field),self.assertRaisesRegex(
                    HarnessContractError,"duplicate source"):
                validate_lineage([original_node(p) for p in broken["pairs"]],broken)

    def test_06_derivative_of_an_actual_mask_preserves_source_chain(self):
        pair=self.manifest["pairs"][0]
        measured=coverage_node(pair,DATASET)
        self.assertFalse(measured["created_image_or_mask"])
        self.assertEqual(measured["transform"],TRANSFORM)
        self.assertEqual(measured["parent_id"],original_node(pair)["node_id"])
        self.assertEqual(measured["binary_labels"],[0,255])
        s=validate_lineage(self.originals+[measured],self.manifest)
        self.assertEqual(s["derivative_records"],1)
        metric=make_coverage_metric(measured)
        validate_technical_metric(metric,self.originals+[measured])
        self.assertGreater(metric["value"],0)
        self.assertLessEqual(metric["value"],1)
        self.assertIsNone(metric["wsi_metadata"]["micrometers_per_pixel"])
        self.assertFalse(metric["clinical_validated"])

    def test_07_crop_plan_has_verifiable_source_and_no_generated_images(self):
        src=self.manifest["pairs"][0]
        record=planned_crop_node(src,(8,12,250,300),(125,150))
        self.assertEqual(record["derived_kind"],"crop_plan")
        self.assertIsNone(record["measurement"])
        self.assertFalse(record["created_image_or_mask"])
        self.assertEqual(
            validate_lineage(self.originals+[record],self.manifest)["derivative_records"],1)
        for xywh in ((-1,0,10,10),(510,0,10,10),(1,1,0,10),(1,1,2,520)):
            with self.subTest(box=xywh),self.assertRaisesRegex(
                    HarnessContractError,"invalid source-derived crop"):
                planned_crop_node(src,xywh,(2,2))

    def test_08_derivative_cannot_change_split_or_case_or_hash(self):
        record=planned_crop_node(self.manifest["pairs"][0],(0,0,256,256),(128,128))
        for change in (("split","testing"),("case_id","TCGA-ZZ-ZZZZ"),
                       ("mask_sha256","0"*64),("source_size",[4500,4500])):
            bad=copy.deepcopy(record)
            bad[change[0]]=change[1]
            with self.subTest(change=change),self.assertRaisesRegex(
                    HarnessContractError,"derivation cannot change"):
                validate_lineage(self.originals+[bad],self.manifest)

    def test_09_orphan_or_unknown_parent_fails(self):
        record=planned_crop_node(self.manifest["pairs"][0],(0,0,300,300),(100,100))
        record["parent_id"]="original:"+"0"*64
        with self.assertRaisesRegex(HarnessContractError,"without registered parent"):
            validate_lineage(self.originals+[record],self.manifest)

    def test_10_transform_tampering_is_detected_by_record_id(self):
        record=planned_crop_node(self.manifest["pairs"][0],(5,5,200,200),(100,100))
        record["transform"]["source_xywh"][0]=6
        with self.assertRaisesRegex(HarnessContractError,"transformation digest"):
            validate_lineage(self.originals+[record],self.manifest)

    def test_11_mask_spatial_metric_tampering_fails_digest(self):
        record=coverage_node(self.manifest["pairs"][0],DATASET)
        record["measurement"]["cropped_white_pixels"] -= 1
        with self.assertRaises(HarnessContractError):
            validate_lineage(self.originals+[record],self.manifest)
        record=coverage_node(self.manifest["pairs"][0],DATASET)
        record["transform"]["crop_xy"]=[0,0]
        with self.assertRaisesRegex(HarnessContractError,"transform changed"):
            validate_lineage(self.originals+[record],self.manifest)

    def test_12_unverified_wsi_scale_and_magnification_fail(self):
        corrupted=copy.deepcopy(self.originals)
        corrupted[0]["wsi_origin"]["micrometers_per_pixel"]=.25
        with self.assertRaisesRegex(HarnessContractError,"original lineage"):
            validate_lineage(corrupted,self.manifest)
        policy=copy.deepcopy(self.policy)
        policy["physical_origin"]["magnification"]=40
        with self.assertRaisesRegex(HarnessContractError,"physical field"):
            validate_source_policy(policy)

    def test_13_licensing_and_clinical_truth_cannot_be_assumed(self):
        for key,value in (("status","permission_confirmed"),
                          ("decision","redistribute_freely"),
                          ("explicit_license_url","https://example.com/LICENSE")):
            policy=copy.deepcopy(self.policy)
            policy["redistribution"][key]=value
            with self.subTest(key=key),self.assertRaisesRegex(
                    HarnessContractError,"rights not"):
                validate_source_policy(policy)
        p=copy.deepcopy(self.policy)
        p["repository_copy"]["clinical_label_mapping"]="255_means_cancer"
        with self.assertRaisesRegex(HarnessContractError,"unverified conversion"):
            validate_source_policy(p)

    def test_14_tree_lock_detects_any_original_source_mutation(self):
        bad=copy.deepcopy(self.lock)
        bad["git_tree_sha"]="0"*40
        with self.assertRaisesRegex(HarnessContractError,"tree changed"):
            check_locked_dataset(DATASET,bad)

    def test_15_technical_metrics_reject_clinical_and_foreign_data(self):
        record=coverage_node(self.manifest["pairs"][0],DATASET)
        metric=make_coverage_metric(record)
        graph=self.originals+[record]
        for change in (
            ("metric_name","dice_score"),
            ("clinical_validated",True),
            ("clinical_label_mapping","carcinoma"),
            ("gpu_verified",True),
            ("source_pair_id","0"*64),
            ("split","testing"),
            ("value",float("nan")),
            ("value",2.0)
        ):
            bad=copy.deepcopy(metric)
            bad[change[0]]=change[1]
            with self.subTest(change=change),self.assertRaises(
                    HarnessContractError):
                validate_technical_metric(bad,graph)
        bad=copy.deepcopy(metric)
        bad["wsi_metadata"]["level"]=0
        with self.assertRaisesRegex(HarnessContractError,"cannot be fabricated"):
            validate_technical_metric(bad,graph)
        bad=copy.deepcopy(metric)
        bad["f1_score"]=.93
        with self.assertRaisesRegex(HarnessContractError,"unsupported/missing fields"):
            validate_technical_metric(bad,graph)

    def test_16_json_schemas_cover_real_original_derived_and_metric(self):
        self.assertTrue(Draft202012Validator is not None,
                        "CI must install pinned jsonschema package")
        for name in ("orca-lineage.schema.json","phase5-technical-metric.schema.json",
                     "phase5-summary.schema.json"):
            schema=read_json(ROOT/"experiments/schemas"/name)
            Draft202012Validator.check_schema(schema)
        pair=self.manifest["pairs"][0]
        derived=coverage_node(pair,DATASET)
        graph={"schema_version":1,"records":self.originals+[derived]}
        schema=read_json(ROOT/"experiments/schemas/orca-lineage.schema.json")
        Draft202012Validator(schema).validate(graph)
        metric=make_coverage_metric(derived)
        schema=read_json(ROOT/"experiments/schemas/phase5-technical-metric.schema.json")
        Draft202012Validator(schema).validate(metric)
        summary,_=audit(self.manifest,DATASET,self.policy,self.lock,with_coverage=False)
        schema=read_json(ROOT/"experiments/schemas/phase5-summary.schema.json")
        Draft202012Validator(schema).validate(summary)

    def test_17_invalid_metric_source_or_fabricated_performance_is_rejected(self):
        metric=make_coverage_metric(coverage_node(self.manifest["pairs"][0],DATASET))
        with self.assertRaisesRegex(HarnessContractError,"unknown/unmeasured"):
            validate_technical_metric(metric,self.originals)
        metric["metric_name"]="operator_max_abs_error"
        with self.assertRaises(HarnessContractError):
            validate_technical_metric(metric,self.originals+[coverage_node(
                self.manifest["pairs"][0],DATASET)])


if __name__=="__main__":
    unittest.main()
