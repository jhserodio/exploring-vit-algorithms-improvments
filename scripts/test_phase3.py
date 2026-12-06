"""Phase 3 conformance: adapters, injection slots, and immutable V0 baseline."""
from dataclasses import replace
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase2_orca import HarnessContractError
from phase3_registry import (AdapterRegistry, AdapterSpec,
                             ADAPTER_PATH, PROFILE_PATH, ROOT,
                             V0_REVISION, V0_CHECKPOINT, main)


def fixture():
    return {
        "a":[[1., 2., 3.],[0.5, -1., 2.],[2., 2., 2.],[-1.,0.,1.]],
        "b":[[1., 0., 2.],[0., 1., 3.],[2., -1., 1.]],
    }


class AdapterAndInjectionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry=AdapterRegistry.from_files()

    def test_real_v0_is_pinned_not_mocked(self):
        model=self.registry.model("facebook/dinov2-base")
        self.assertEqual(model.kind,"real_reference_existing")
        self.assertEqual(model.checkpoint_id,V0_CHECKPOINT)
        self.assertEqual(model.profile_id,V0_REVISION)
        self.assertEqual(model.grid,(37,37))
        self.assertEqual(model.patch_size,14)
        self.assertEqual(model.hidden_dim,768)
        self.assertEqual(model.total_tokens,1370)
        with self.assertRaisesRegex(HarnessContractError,"real model"):
            model.feature_tokens_mock()

    def test_v0_profile_matches_actual_rust_preprocess_constants(self):
        pre=(ROOT/"motor_inferencia/src/preprocess.rs").read_text()
        din=(ROOT/"motor_inferencia/src/dinov2.rs").read_text()
        model=(ROOT/"motor_inferencia/src/experiment.rs").read_text()
        self.assertIn("pub const INPUT_SIZE: u32 = 518;",pre)
        self.assertIn("pub const RESIZE_SHORTEST: u32 = 592;",pre)
        self.assertIn("pub const PATCH: usize = 14;",din)
        self.assertIn("pub const GRID: usize = IMAGE / PATCH;",din)
        self.assertIn("pub const HIDDEN: usize = 768;",din)
        self.assertIn(V0_REVISION,model)
        self.assertIn(V0_CHECKPOINT,model)

    def test_two_registered_mocks_are_distinct_and_have_valid_explicit_caps(self):
        mocks=[m for m in self.registry._models.values() if m.kind=="mock"]
        self.assertEqual(len(mocks),2)
        self.assertEqual({m.patch_size for m in mocks},{14,16})
        self.assertEqual({m.register_tokens for m in mocks},{0,2})
        self.assertEqual({m.supported_devices for m in mocks},{("cpu",)})
        for m in mocks:
            self.assertEqual(m.total_tokens,1+4+m.register_tokens)
            self.assertTrue(m.cls)
            self.assertEqual(m.dtype,"f32")
            self.assertEqual(m.layout,"row-major")
            self.assertTrue(m.checkpoint_id.startswith("mock-checkpoint-none:"))

    def test_same_operation_fixture_runs_in_two_mocks_with_identity_pass(self):
        r=self.registry.run("mock-vit-p14-cls-v1","mock-vit-p16-registers-v1",
                            "gemm",fixture(),"phase3-identity-v1")
        self.assertTrue(r["passed"],r)
        self.assertEqual(r["shape"],[4,3])
        self.assertEqual(r["max_abs"],0)
        self.assertEqual(r["relative_l2"],0)
        self.assertEqual(r["selected_revision"],"mock-candidate-identity-v1")
        self.assertEqual(r["requested_device"],"cpu")
        self.assertEqual(r["actual_device"],"cpu")

    def test_baseline_profile_is_explicit_not_implicit(self):
        r=self.registry.run("mock-vit-p14-cls-v1","mock-vit-p16-registers-v1",
                            "gemm",fixture(),"phase3-all-baseline-v1")
        self.assertTrue(r["passed"])
        self.assertEqual(r["selected_revision"],"operation-cpu-baseline-v1")

    def test_intentional_wrong_candidate_is_detected_by_math_gate(self):
        r=self.registry.run("mock-vit-p14-cls-v1","mock-vit-p16-registers-v1",
                            "gemm",fixture(),"phase3-corrupt-v1")
        self.assertFalse(r["passed"])
        self.assertGreater(r["max_abs"],0.05)
        self.assertGreater(r["relative_l2"],0)
        self.assertEqual(r["ablation_id"],"phase3-corrupt-v1")
        self.assertEqual(r["selected_revision"],"mock-candidate-corrupt-first-v1")

    def test_registered_mocks_exclude_registers_from_spatial_patches(self):
        a=self.registry.model("mock-vit-p14-cls-v1").feature_tokens_mock()
        b=self.registry.model("mock-vit-p16-registers-v1").feature_tokens_mock()
        self.assertEqual(a["patches"],b["patches"])
        self.assertEqual(a["cls"],b["cls"])
        self.assertEqual(len(a["patches"]),4)
        self.assertEqual(len(b["spatial_chw"]),3)
        self.assertEqual(b["raw_tokens"],7)
        self.assertEqual(b["register_count"],2)
        self.assertTrue(all(n >= 0 for channel in b["spatial_chw"] for n in channel))
        self.assertEqual(b["patches"][-1][0],40)

    def test_registers_after_patches_order_also_preserves_spatial_mapping(self):
        v=self.registry.model("mock-vit-p16-registers-v1")
        reordered=replace(v,token_order="cls_patches_registers")
        self.assertEqual(v.feature_tokens_mock()["patches"],
                         reordered.feature_tokens_mock()["patches"])
        self.assertEqual(v.feature_tokens_mock()["spatial_chw"],
                         reordered.feature_tokens_mock()["spatial_chw"])

    def test_kernel_compatibility_is_not_equivalent_to_spatial_compatibility(self):
        a=self.registry.model("mock-vit-p14-cls-v1")
        b=self.registry.model("mock-vit-p16-registers-v1")
        a.kernel_compatible(b)
        with self.assertRaisesRegex(HarnessContractError,"incompatible spatial"):
            a.spatial_compatible(b)

    def test_incompatible_embedding_width_is_rejected(self):
        first=self.registry.model("mock-vit-p14-cls-v1")
        second=replace(self.registry.model("mock-vit-p16-registers-v1"),hidden_dim=4)
        with self.assertRaisesRegex(HarnessContractError,"incompatible tensor"):
            first.kernel_compatible(second)

    def test_unsupported_adapter_backend_and_operator_are_errors(self):
        with self.assertRaisesRegex(HarnessContractError,"unsupported adapter"):
            self.registry.model("imaginary-tumor-backbone")
        with self.assertRaisesRegex(HarnessContractError,"CUDA backend unavailable"):
            self.registry.run("mock-vit-p14-cls-v1","mock-vit-p16-registers-v1",
                              "gemm",fixture(),"phase3-identity-v1",requested_device="cuda")
        with self.assertRaisesRegex(HarnessContractError,"unsupported operation"):
            self.registry.run("mock-vit-p14-cls-v1","mock-vit-p16-registers-v1",
                              "attention",fixture(),"phase3-identity-v1")
        with self.assertRaisesRegex(HarnessContractError,"unsupported operation"):
            self.registry.run("mock-vit-p14-cls-v1","mock-vit-p16-registers-v1",
                              "gelu",{"x":[1.,2.,3.]},"phase3-identity-v1")

    def test_mutating_original_v0_profile_fails_closed(self):
        profiles=copy.deepcopy(self.registry.profiles)
        profiles["profiles"][0]["resize_shortest"]=518
        with self.assertRaisesRegex(HarnessContractError,"V0 preprocessing"):
            AdapterRegistry(profiles,self.registry.config)
        profiles=copy.deepcopy(self.registry.profiles)
        profiles["profiles"][0]["checkpoint_id"]="fake-checkpoint"
        with self.assertRaisesRegex(HarnessContractError,"V0 preprocessing"):
            AdapterRegistry(profiles,self.registry.config)

    def test_unpinned_adapter_or_gpu_support_claim_fails_closed(self):
        config=copy.deepcopy(self.registry.config)
        config["models"][1]["devices"]=["cpu","cuda"]
        with self.assertRaisesRegex(HarnessContractError,"CUDA is not"):
            AdapterRegistry(self.registry.profiles,config)
        config=copy.deepcopy(self.registry.config)
        config["models"][2]["checkpoint_id"]="different-checkpoint"
        with self.assertRaisesRegex(HarnessContractError,"checkpoint does not match"):
            AdapterRegistry(self.registry.profiles,config)

    def test_duplicate_registry_and_invalid_ablation_injection_fail(self):
        config=copy.deepcopy(self.registry.config)
        config["models"].append(copy.deepcopy(config["models"][1]))
        with self.assertRaisesRegex(HarnessContractError,"duplicate adapter"):
            AdapterRegistry(self.registry.profiles,config)
        config=copy.deepcopy(self.registry.config)
        config["ablation_profiles"][0]["slots"].append(
            copy.deepcopy(config["ablation_profiles"][0]["slots"][0]))
        with self.assertRaisesRegex(HarnessContractError,"duplicate or unsupported"):
            AdapterRegistry(self.registry.profiles,config)
        config=copy.deepcopy(self.registry.config)
        config["ablation_profiles"][1]["slots"][0]["implementation"]="silently_to_cpu"
        with self.assertRaisesRegex(HarnessContractError,"unsupported implementation"):
            AdapterRegistry(self.registry.profiles,config)

    def test_invalid_token_geometry_and_register_count_are_rejected(self):
        config=copy.deepcopy(self.registry.config)
        config["models"][1]["grid"]=[3,2]
        with self.assertRaisesRegex(HarnessContractError,"patch count"):
            AdapterRegistry(self.registry.profiles,config)
        config=copy.deepcopy(self.registry.config)
        config["models"][2]["register_tokens"]=-1
        with self.assertRaisesRegex(HarnessContractError,"CLS/register"):
            AdapterRegistry(self.registry.profiles,config)

    def test_exact_json_report_contains_no_image_data(self):
        with tempfile.TemporaryDirectory() as path:
            out=Path(path)/"phase3.json"
            with patch.object(sys,"argv",["phase3_registry.py","--output",str(out)]):
                self.assertEqual(main(),0)
            result=json.loads(out.read_text())
            self.assertTrue(result["passed"])
            self.assertTrue(result["no_images_created"])
            self.assertTrue(result["no_real_backbone_loaded"])
            self.assertEqual(len(result["checked_mock_models"]),2)
            self.assertFalse(result["negative_corruption"]["passed"])
            self.assertTrue(result["identity"]["passed"])
            self.assertNotIn("image_path",result)
            self.assertNotIn("mask_path",result)

    def test_revisioned_config_files_remain_readable(self):
        config=json.loads(ADAPTER_PATH.read_text())
        profiles=json.loads(PROFILE_PATH.read_text())
        self.assertEqual(config["schema_version"],1)
        self.assertEqual(profiles["schema_version"],1)
        self.assertEqual(len(config["models"]),3)
        self.assertEqual(len(profiles["profiles"]),3)


if __name__=="__main__":
    unittest.main()
