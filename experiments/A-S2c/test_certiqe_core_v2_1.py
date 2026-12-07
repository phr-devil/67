#!/usr/bin/env python3
"""Unit tests for CertiQE Core v2.1 (dual CP slack fields + Interface 5 unlabeled shift LB)."""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import certiqe_core as cc


class TestCertiQECoreV21(unittest.TestCase):
    def test_cp_dual_slack_anchor_n150(self) -> None:
        res = cc.compute_clopper_pearson_bound(150, Fraction(1, 10), 0.05)
        self.assertEqual(res["status"], "OK")
        self.assertEqual(f"{res['u_cp']:.6f}", "0.142057")
        self.assertEqual(f"{res['eps_vs_target']:.6f}", "0.042057")
        self.assertEqual(f"{res['eps_vs_emp']:.6f}", "0.048724")
        self.assertEqual(res["eps_cp"], res["eps_vs_emp"])
        self.assertTrue(res["tighter_than_dkw"])

    def test_unlabeled_shift_identical_distributions_k4_and_k10(self) -> None:
        scores = [i / 40.0 for i in range(41)]  # includes 0.0 and 1.0 boundary
        for k in (4, 10):
            res = cc.compute_unlabeled_shift_lower_bound(scores, scores, num_bins=k, delta=0.05)
            self.assertEqual(res["status"], "OK")
            self.assertEqual(res["tv_empirical_frac"], "0")
            self.assertEqual(res["tv_empirical"], 0.0)
            self.assertEqual(res["rho_marginal_lb"], 0.0)
            self.assertEqual(sum(res["cal_bin_counts"]), len(scores))
            self.assertEqual(sum(res["test_bin_counts"]), len(scores))
            # Verify s==1.0 landed in bin K-1 (last bin has >= 1)
            self.assertGreaterEqual(res["cal_bin_counts"][k - 1], 1)

    def test_unlabeled_shift_extreme_separation_k4_and_k10(self) -> None:
        # Completely disjoint: cal all 0.0 (bin 0), test all 1.0 (bin K-1) -> tv_empirical == 1
        cal = [0.0] * 200
        test = [1.0] * 200
        for k in (4, 10):
            res = cc.compute_unlabeled_shift_lower_bound(cal, test, num_bins=k, delta=0.05)
            self.assertEqual(res["status"], "OK")
            self.assertEqual(res["tv_empirical_frac"], "1")
            self.assertEqual(res["tv_empirical"], 1.0)
            self.assertEqual(res["cal_bin_counts"][0], 200)
            self.assertEqual(res["test_bin_counts"][k - 1], 200)
            exp_pen = 2.0 * math.sqrt((k * math.log(2.0) + math.log(2.0 / 0.05)) / 400.0)
            self.assertAlmostEqual(res["penalty"], exp_pen, places=12)
            self.assertGreater(res["rho_marginal_lb"], 0.5)
            self.assertAlmostEqual(res["rho_marginal_lb"], 1.0 - exp_pen, places=12)

    def test_unlabeled_shift_k4_tighter_penalty_than_k10_on_low_resource(self) -> None:
        # On low-resource n=40, K=4 has smaller concentration penalty than K=10
        cal = [0.1] * 40
        test = [0.9] * 40
        r4 = cc.compute_unlabeled_shift_lower_bound(cal, test, num_bins=4, delta=0.05)
        r10 = cc.compute_unlabeled_shift_lower_bound(cal, test, num_bins=10, delta=0.05)
        self.assertLess(r4["penalty"], r10["penalty"])
        self.assertGreater(r4["rho_marginal_lb"], r10["rho_marginal_lb"])

    def test_unlabeled_shift_invalid_inputs_rejected(self) -> None:
        ok = [0.1, 0.5, 0.9]
        self.assertEqual(cc.compute_unlabeled_shift_lower_bound([], ok)["status"], cc.NOT_APPLICABLE)
        self.assertEqual(cc.compute_unlabeled_shift_lower_bound(ok, [])["status"], cc.NOT_APPLICABLE)
        self.assertEqual(cc.compute_unlabeled_shift_lower_bound(ok, ok, num_bins=1)["status"], cc.NOT_APPLICABLE)
        self.assertEqual(cc.compute_unlabeled_shift_lower_bound(ok, ok, num_bins=21)["status"], cc.NOT_APPLICABLE)
        self.assertEqual(cc.compute_unlabeled_shift_lower_bound(ok, ok, num_bins=True)["status"], cc.NOT_APPLICABLE)
        self.assertEqual(cc.compute_unlabeled_shift_lower_bound(ok, ok, delta=0.0)["status"], cc.NOT_APPLICABLE)
        self.assertEqual(cc.compute_unlabeled_shift_lower_bound(ok, ok, delta=1.0)["status"], cc.NOT_APPLICABLE)
        for bad in (-0.01, 1.01, float("nan"), float("inf")):
            self.assertEqual(cc.compute_unlabeled_shift_lower_bound([bad], ok)["status"], cc.NOT_APPLICABLE)
            self.assertEqual(cc.compute_unlabeled_shift_lower_bound(ok, [bad])["status"], cc.NOT_APPLICABLE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
