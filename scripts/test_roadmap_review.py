#!/usr/bin/env python3
"""Regression guard for Phase 3-R..7-R *planning*, not model implementation.

The historic V0/F1/F2 source contracts remain locked. This script checks
that planning does not falsely mark a real algorithmic path as implemented.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parent.parent
ROADMAP = ROOT / "roadmap.md"
PLAN = ROOT / "docs/roadmap-refactor-3-7.md"
PHASE_DOCS = [
    ROOT / f"docs/phase{n}-{name}.md"
    for n, name in (
        (3, "adapters"),
        (4, "benchmarks"),
        (5, "provenance"),
        (6, "reproducibility"),
        (7, "readiness"),
    )
]


class RoadmapRefactorPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roadmap = ROADMAP.read_text(encoding="utf-8")
        cls.plan = PLAN.read_text(encoding="utf-8")
        cls.refactor = cls.roadmap.split(
            "## Revisão 3-R a 7-R — Prontidão algorítmica", 1
        )[1].split("## Evidências e estados", 1)[0]

    def test_historical_v0_phase1_phase2_stay_completed(self):
        historic = self.roadmap.split("## Fase 3 —", 1)[0]
        for marker in (
            "## V0 — Referência FP32 e tokens espaciais [CONCLUÍDA]",
            "## Fase 1 — Provisionamento Rust / CUDA e smoke tests da sandbox [CONCLUÍDA]",
            "## Fase 2 — Harness sobre o acervo ORCA 512×512 [CONCLUÍDA]",
            "### 2.D — CI, relatórios e regressões [CONCLUÍDA]",
        ):
            self.assertIn(marker, historic)
        self.assertIn("nenhum algoritmo novo", historic.lower())

    def test_v0_checkpoint_shape_and_tolerances_preserved(self):
        doc = (ROOT / "docs/v0-validation.md").read_text(encoding="utf-8")
        self.assertIn("d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841", doc)
        self.assertIn("0.001", doc)
        self.assertIn("1,369", doc)
        profile = json.loads(
            (ROOT / "experiments/configs/phase3-adapters.json").read_text(encoding="utf-8")
        )
        real = next(x for x in profile["models"] if x["id"] == "facebook/dinov2-base")
        self.assertEqual(real["grid"], [37, 37])
        self.assertEqual(real["hidden_dim"], 768)
        self.assertEqual(real["patch_size"], 14)
        self.assertEqual(real["devices"], ["cpu"])

    def test_orca_source_tree_is_unchanged(self):
        lock = json.loads(
            (ROOT / "experiments/configs/orca-source-lock.json").read_text(encoding="utf-8")
        )
        observed = subprocess.check_output(
            ["git", "rev-parse", "HEAD:ORCA_512x512"], cwd=ROOT, text=True
        ).strip()
        self.assertEqual(observed, lock["git_tree_sha"])

    def test_every_refactor_stage_is_open_and_ids_unique(self):
        expected = {
            "3": 6, "4": 4, "5": 4, "6": 4, "7": 5,
        }
        for phase, count in expected.items():
            ids = re.findall(r"^- \[ \] \*\*(" + phase + r"-R\.\d+):\*\*", self.refactor, re.M)
            self.assertEqual(
                ids, [f"{phase}-R.{i}" for i in range(1, count + 1)],
                f"missing or incorrectly checked/open Phase {phase} refactor tasks",
            )
        self.assertNotRegex(self.refactor, r"- \[x\]")

    def test_gate_matrix_has_all_expected_cases(self):
        expected = (
            [f"R3-{n:02d}" for n in range(1, 10)]
            + [f"R4-{n:02d}" for n in range(1, 4)]
            + [f"R5-{n:02d}" for n in range(1, 3)]
            + [f"R6-{n:02d}" for n in range(1, 3)]
            + [f"R7-{n:02d}" for n in range(1, 4)]
        )
        for key in expected:
            self.assertIn(f"`{key}`", self.plan)
        self.assertEqual(len(expected), 19)

    def test_each_phase_doc_maintains_historic_status_and_links_new_gates(self):
        for index, path in enumerate(PHASE_DOCS, start=3):
            with self.subTest(phase=index):
                self.assertTrue(path.is_file())
                content = path.read_text(encoding="utf-8")
                self.assertIn(f"Fase {index}", content)
                self.assertIn(f"Fase {index}-R", content)
                self.assertIn("roadmap-refactor-3-7.md", content)
                self.assertIn("ainda aberta", content)

    def test_plan_never_claims_gpu_or_clinical_validity(self):
        for forbidden in (
            "gpu-verified: true", "clinical-validated: true",
            "algorithm-experiment-ready: concluído",
        ):
            self.assertNotIn(forbidden, self.plan.lower())
        self.assertIn("0/255", self.plan)
        self.assertIn("200 pares", self.plan)
        self.assertIn("não", self.plan)

    def test_plan_has_work_dependencies_and_no_new_model_kernel(self):
        for item in ("R1:", "R2:", "R3:", "R4:", "R5:", "R6:"):
            self.assertIn(item, self.plan)
        self.assertIn("F3-R", self.plan)
        self.assertIn("F4-R", self.plan)
        self.assertIn("F7-R", self.plan)
        self.assertIn("Nenhuma etapa desta revisão implementa", self.plan)


if __name__ == "__main__":
    unittest.main()
