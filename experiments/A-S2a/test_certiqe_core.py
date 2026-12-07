#!/usr/bin/env python3
"""Unit tests for src/certiqe_core.py (stdlib unittest only)."""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import certiqe_core as cc


class TestCertiQECore(unittest.TestCase):
    def test_nonconformity_valid_and_masked(self) -> None:
        res = cc.compute_doc_nonconformity(
            source_doc_id="doc_001",
            r_qe=0.2,
            witnesses={"term": (0.8, 1), "style": (0.9, 0), "coherence": (None, 0)},
            weights={"qe": 0.6, "term": 0.4, "style": 0.2, "coherence": 0.2},
        )
        self.assertEqual(res["status"], "OK")
        # (0.6*0.2 + 0.4*0.8) / (0.6 + 0.4) = 0.44
        self.assertAlmostEqual(res["s_pass"], 0.44, places=12)
        self.assertAlmostEqual(res["s_err"], 0.56, places=12)

    def test_nonconformity_adversarial_inputs_rejected(self) -> None:
        base_w = {"qe": 1.0, "term": 0.5}
        # Empty doc_id
        self.assertEqual(cc.compute_doc_nonconformity("", 0.2, {}, base_w)["status"], cc.NOT_APPLICABLE)
        self.assertEqual(cc.compute_doc_nonconformity("   ", 0.2, {}, base_w)["status"], cc.NOT_APPLICABLE)
        # NaN / Inf / out-of-range r_qe
        for bad in (float("nan"), float("inf"), float("-inf"), -0.01, 1.01):
            self.assertEqual(cc.compute_doc_nonconformity("d1", bad, {}, base_w)["status"], cc.NOT_APPLICABLE)
        # Non-positive qe weight
        for bad_w in (0.0, -0.5, float("nan"), float("inf")):
            self.assertEqual(
                cc.compute_doc_nonconformity("d1", 0.2, {}, {"qe": bad_w})["status"], cc.NOT_APPLICABLE
            )
        # Adversarial witness score/mask
        self.assertEqual(
            cc.compute_doc_nonconformity("d1", 0.2, {"term": (1.5, 1)}, base_w)["status"], cc.NOT_APPLICABLE
        )
        self.assertEqual(
            cc.compute_doc_nonconformity("d1", 0.2, {"term": (float("nan"), 0)}, base_w)["status"],
            cc.NOT_APPLICABLE,
        )
        self.assertEqual(
            cc.compute_doc_nonconformity("d1", 0.2, {"term": (0.5, 2)}, base_w)["status"], cc.NOT_APPLICABLE
        )

    def test_calibrate_rejects_duplicate_doc_id(self) -> None:
        recs = [
            {"source_doc_id": f"p{i}", "y_true": 1, "s_pass": 0.1 * i / 10, "s_err": 1.0 - 0.1 * i / 10}
            for i in range(10)
        ] + [
            {"source_doc_id": f"e{i}", "y_true": 0, "s_pass": 0.9, "s_err": 0.1} for i in range(10)
        ]
        recs.append({"source_doc_id": "p0", "y_true": 1, "s_pass": 0.2, "s_err": 0.8})
        res = cc.calibrate_tristate_thresholds(recs, alpha_1=0.10, alpha_0=0.10)
        self.assertEqual(res["status"], cc.NOT_APPLICABLE)
        self.assertIn("DUPLICATE_SOURCE_DOC_ID", res["reason"])

    def test_calibrate_degeneracy_boundary(self) -> None:
        # alpha=0.10 requires n_y >= 9; n_1 = 8 must block with DEGENERATE_QUANTILE
        recs_deg = [
            {"source_doc_id": f"p{i}", "y_true": 1, "s_pass": 0.1 + 0.01 * i, "s_err": 0.8} for i in range(8)
        ] + [
            {"source_doc_id": f"e{i}", "y_true": 0, "s_pass": 0.8, "s_err": 0.1 + 0.01 * i} for i in range(9)
        ]
        res_deg = cc.calibrate_tristate_thresholds(recs_deg, alpha_1=Fraction(1, 10), alpha_0=Fraction(1, 10))
        self.assertEqual(res_deg["status"], cc.DEGENERATE_QUANTILE)
        self.assertEqual(res_deg["applicability"], cc.NOT_APPLICABLE)

        # Adding 9th class-1 doc hits exact boundary k_1 == n_1 == 9 -> OK
        recs_ok = recs_deg + [{"source_doc_id": "p8", "y_true": 1, "s_pass": 0.25, "s_err": 0.75}]
        res_ok = cc.calibrate_tristate_thresholds(recs_ok, alpha_1=0.10, alpha_0=0.10)
        self.assertEqual(res_ok["status"], "OK")
        self.assertEqual(res_ok["k_1"], 9)
        self.assertEqual(res_ok["k_0"], 9)
        self.assertAlmostEqual(res_ok["lambda_1"], 0.25, places=12)

    def test_evaluate_four_substates_and_na_risks(self) -> None:
        # Construct 4 docs hitting all 4 sub-states
        recs = [
            {"source_doc_id": "d1", "y_true": 1, "s_pass": 0.2, "s_err": 0.8},  # CERTIFIED_PASS (correct)
            {"source_doc_id": "d2", "y_true": 1, "s_pass": 0.8, "s_err": 0.2},  # CERTIFIED_ERROR (wrong!)
            {"source_doc_id": "d3", "y_true": 0, "s_pass": 0.3, "s_err": 0.3},  # UNRESOLVED_AMBIGUOUS
            {"source_doc_id": "d4", "y_true": 0, "s_pass": 0.9, "s_err": 0.9},  # UNRESOLVED_EMPTY
        ]
        ev = cc.evaluate_tristate_decisions(recs, lambda_1=0.4, lambda_0=0.4)
        self.assertEqual(ev["status"], "OK")
        self.assertEqual(ev["counts"][cc.STATE_CERTIFIED_PASS], 1)
        self.assertEqual(ev["counts"][cc.STATE_CERTIFIED_ERROR], 1)
        self.assertEqual(ev["counts"][cc.STATE_UNRESOLVED_AMBIGUOUS], 1)
        self.assertEqual(ev["counts"][cc.STATE_UNRESOLVED_EMPTY], 1)
        self.assertAlmostEqual(ev["acceptance_rate"], 0.5)
        self.assertAlmostEqual(ev["abstention_rate"], 0.5)
        self.assertAlmostEqual(ev["empty_rate"], 0.25)
        self.assertAlmostEqual(ev["set_coverage"], 0.5)
        self.assertAlmostEqual(ev["class_coverage_1"], 0.5)
        self.assertAlmostEqual(ev["class_coverage_0"], 0.5)
        self.assertAlmostEqual(ev["overall_selective_risk"], 0.5)
        self.assertAlmostEqual(ev["pass_selective_risk"], 0.0)
        self.assertAlmostEqual(ev["err_selective_risk"], 1.0)

        # All unresolved -> all three selective risks MUST strictly be "N/A"
        ev_none = cc.evaluate_tristate_decisions(recs, lambda_1=0.05, lambda_0=0.05)
        self.assertEqual(ev_none["acceptance_rate"], 0.0)
        self.assertEqual(ev_none["empty_rate"], 1.0)
        self.assertEqual(ev_none["overall_selective_risk"], "N/A")
        self.assertEqual(ev_none["pass_selective_risk"], "N/A")
        self.assertEqual(ev_none["err_selective_risk"], "N/A")


if __name__ == "__main__":
    unittest.main(verbosity=2)
