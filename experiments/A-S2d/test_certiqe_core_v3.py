#!/usr/bin/env python3
"""Unit tests for CertiQE Core v3.0 (CertiQE V2 interfaces, stdlib unittest only)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import certiqe_core as cc


class TestCertiQECoreV3(unittest.TestCase):
    def test_direct_selective_risk_certifiable_and_bonferroni(self) -> None:
        # 100 CAL docs: 60 clean Pass (score <= 0.30), 40 Error (score >= 0.70)
        cal = [
            {"source_doc_id": f"p{i}", "y_true": 1, "risk_score": 0.10 + 0.002 * i} for i in range(60)
        ] + [
            {"source_doc_id": f"e{i}", "y_true": 0, "risk_score": 0.70 + 0.005 * i} for i in range(40)
        ]
        grid = [0.20, 0.30, 0.50, 0.80, 1.00]
        res = cc.calibrate_direct_selective_risk(cal, grid, target_risk=0.10, delta=0.05, method="bonferroni")
        self.assertEqual(res["status"], "OK")
        self.assertAlmostEqual(res["delta_adjusted"], 0.05 / 5.0, places=12)
        # t=0.30 and t=0.50 both accept all 60 Pass with 0 errors: U_0.01(0, 60) = 1 - 0.01^(1/60) ~ 0.0738 <= 0.10
        # Tie-break prefers smaller threshold -> 0.30
        self.assertEqual(res["selected_threshold"], 0.30)
        self.assertEqual(res["n_accept"], 60)
        self.assertEqual(res["n_error_accept"], 0)
        self.assertAlmostEqual(res["u_delta"], 1.0 - (0.01 ** (1.0 / 60)), places=12)
        self.assertLessEqual(res["u_delta"], 0.10)

    def test_direct_selective_risk_no_certifiable_threshold(self) -> None:
        # Small/noisy CAL set where even best threshold has U_delta > target_risk=0.05
        cal = [
            {"source_doc_id": f"d{i}", "y_true": 1 if i < 5 else 0, "risk_score": 0.1 * i} for i in range(10)
        ]
        res = cc.calibrate_direct_selective_risk(cal, [0.2, 0.5, 0.9], target_risk=0.05, delta=0.05)
        self.assertEqual(res["status"], cc.NO_CERTIFIABLE_THRESHOLD)
        self.assertEqual(res["applicability"], cc.NOT_APPLICABLE)
        self.assertIsNone(res["selected_threshold"])

    def test_direct_selective_risk_rejects_duplicate_doc(self) -> None:
        cal = [
            {"source_doc_id": "d1", "y_true": 1, "risk_score": 0.1},
            {"source_doc_id": "d1", "y_true": 1, "risk_score": 0.2},
        ]
        res = cc.calibrate_direct_selective_risk(cal, [0.5], target_risk=0.10, delta=0.05)
        self.assertEqual(res["status"], cc.NOT_APPLICABLE)
        self.assertIn("DUPLICATE_SOURCE_DOC_ID", res["reason"])

    def test_joint_tv_contrast_reserve_bounds_and_exhaustion(self) -> None:
        # Large clean CAL: n=300, n_accept=240 (0.80), n_err=6 (0.02), tau=0.20, delta=0.05
        res = cc.compute_joint_tv_contrast_reserve(n_cal=300, n_accept=240, n_error_accept=6, tau=0.20, delta=0.05)
        self.assertEqual(res["status"], "OK")
        self.assertFalse(res["shift_reserve_exhausted"])
        self.assertAlmostEqual(res["rho_max"], 0.20 * 0.80 - 0.02, places=12)
        # Conservative finite-sample reserve must be strictly less than point estimate and > 0 here
        self.assertLess(res["hat_rho_max"], res["rho_max"])
        self.assertGreater(res["hat_rho_max"], 0.0)
        self.assertLess(res["l_delta2_b"], res["b_hat"])
        self.assertGreater(res["u_delta2_a"], res["a_hat"])

        # Small/high-error CAL -> hat_rho_max <= 0 triggers SHIFT_RESERVE_EXHAUSTED
        ex = cc.compute_joint_tv_contrast_reserve(n_cal=40, n_accept=20, n_error_accept=4, tau=0.20, delta=0.05)
        self.assertEqual(ex["status"], cc.SHIFT_RESERVE_EXHAUSTED)
        self.assertTrue(ex["shift_reserve_exhausted"])
        self.assertLessEqual(ex["hat_rho_max"], 0.0)

        # Invalid domain (n_error_accept > n_accept) -> NOT_APPLICABLE
        bad = cc.compute_joint_tv_contrast_reserve(n_cal=40, n_accept=10, n_error_accept=11, tau=0.20, delta=0.05)
        self.assertEqual(bad["status"], cc.NOT_APPLICABLE)

    def test_route_expected_loss_reduction_skips_saturated_and_full_na(self) -> None:
        # eta_human = 0.10: d1 (0.50 -> gain 0.40), d2 (0.25 -> gain 0.15), d3 (0.10 -> gain 0.0, SKIP), d4 (0.02 -> -0.08, SKIP)
        recs = [
            {"source_doc_id": "d4", "r_auto": 0.02, "y_true": 1},
            {"source_doc_id": "d2", "r_auto": 0.25, "y_true": 0},
            {"source_doc_id": "d3", "r_auto": 0.10, "y_true": 1},
            {"source_doc_id": "d1", "r_auto": 0.50, "y_true": 0},
        ]
        # Even with budget_ratio=1.0, must skip saturated d3 and d4 -> only route d1, d2!
        res = cc.route_expected_loss_reduction(recs, budget_ratio=1.0, eta_human=0.10)
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["routed_doc_ids"], ["d1", "d2"])
        self.assertEqual(res["skipped_saturated_count"], 2)
        self.assertEqual(res["n_routed"], 2)
        self.assertEqual(res["n_remaining"], 2)
        self.assertAlmostEqual(res["expected_loss_before"], (0.50 + 0.25 + 0.10 + 0.02) / 4.0, places=12)
        self.assertAlmostEqual(res["expected_loss_after"], (0.10 + 0.10 + 0.10 + 0.02) / 4.0, places=12)
        self.assertAlmostEqual(res["expected_loss_reduction"], (0.40 + 0.15) / 4.0, places=12)
        self.assertEqual(res["remaining_selective_risk"], 0.0)

        # When eta_human = 0.0 and all r_auto > 0, budget_ratio = 1.0 routes all 4 -> remaining_selective_risk == "N/A"
        full = cc.route_expected_loss_reduction(recs, budget_ratio=1.0, eta_human=0.0)
        self.assertEqual(full["n_remaining"], 0)
        self.assertEqual(full["remaining_selective_risk"], "N/A")


if __name__ == "__main__":
    unittest.main(verbosity=2)
