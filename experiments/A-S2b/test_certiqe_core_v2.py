#!/usr/bin/env python3
"""Unit tests for CertiQE Core v2 additions (T-S2 interfaces, stdlib unittest only)."""

from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import certiqe_core as cc


class TestCertiQECoreV2(unittest.TestCase):
    def test_clopper_pearson_degeneracy_and_exactness(self) -> None:
        # Degenerate small sample: n=8, alpha=0.10 -> DEGENERATE_QUANTILE
        deg = cc.compute_clopper_pearson_bound(8, 0.10, 0.05)
        self.assertEqual(deg["status"], cc.DEGENERATE_QUANTILE)
        self.assertEqual(deg["applicability"], cc.NOT_APPLICABLE)

        # r == 0 exact closed-form check: n=15, alpha=0.10 -> k=15, r=0
        res = cc.compute_clopper_pearson_bound(15, Fraction(1, 10), 0.05)
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["r"], 0)
        self.assertAlmostEqual(res["u_cp"], 1.0 - (0.05 ** (1.0 / 15)), places=12)
        self.assertTrue(res["tighter_than_dkw"])

        # Invalid inputs rejected
        self.assertEqual(cc.compute_clopper_pearson_bound(0, 0.10, 0.05)["status"], cc.NOT_APPLICABLE)
        self.assertEqual(cc.compute_clopper_pearson_bound(20, 1.5, 0.05)["status"], cc.NOT_APPLICABLE)

    def test_shift_reserve_exact_fractions(self) -> None:
        pi0, pi1 = Fraction(4, 10), Fraction(6, 10)
        u0, u1, tau = Fraction(1, 10), Fraction(1, 10), Fraction(1, 5)

        r1 = cc.compute_shift_reserve(tau, Fraction(8, 10), pi0, pi1, u0, u1)
        self.assertEqual(r1["status"], "OK")
        self.assertFalse(r1["shift_reserve_exhausted"])
        self.assertEqual(r1["rho_max"], Fraction(3, 50))

        r2 = cc.compute_shift_reserve(tau, Fraction(1, 2), pi0, pi1, u0, u1)
        self.assertEqual(r2["status"], cc.SHIFT_RESERVE_EXHAUSTED)
        self.assertTrue(r2["shift_reserve_exhausted"])
        self.assertEqual(r2["rho_max"], Fraction(0, 1))

        r3 = cc.compute_shift_reserve(tau, Fraction(4, 10), pi0, pi1, u0, u1)
        self.assertEqual(r3["status"], cc.SHIFT_RESERVE_EXHAUSTED)
        self.assertEqual(r3["rho_max"], Fraction(-1, 50))

    def test_route_three_tiers_and_full_routing_na(self) -> None:
        # lambda_pass=0.6, lambda_err=0.6
        recs = [
            # Tier 1 EMPTY (sp > 0.6 and se > 0.6): e2 has larger exceedance (0.35 vs 0.15) -> e2 before e1
            {"source_doc_id": "e1", "y_true": 1, "s_pass": 0.75, "s_err": 0.70},
            {"source_doc_id": "e2", "y_true": 0, "s_pass": 0.95, "s_err": 0.80},
            # Tier 2 AMBIGUOUS (sp <= 0.6 and se <= 0.6): a2 deeper inside (min margin 0.10 vs 0.02) -> a2 before a1
            {"source_doc_id": "a1", "y_true": 1, "s_pass": 0.58, "s_err": 0.42},
            {"source_doc_id": "a2", "y_true": 0, "s_pass": 0.50, "s_err": 0.50},
            # Tier 3 CERTIFIED: c1 margin=0.05 (err!), c2 margin=0.35 (correct) -> c1 before c2
            {"source_doc_id": "c1", "y_true": 0, "s_pass": 0.35, "s_err": 0.65},
            {"source_doc_id": "c2", "y_true": 1, "s_pass": 0.05, "s_err": 0.95},
        ]
        res = cc.route_under_budget(recs, lambda_pass=0.6, lambda_err=0.6, budget_ratio=5 / 6, eta_human=0.1)
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["ordered_doc_ids"], ["e2", "e1", "a2", "a1", "c1", "c2"])
        self.assertEqual(res["routed_doc_ids"], ["e2", "e1", "a2", "a1", "c1"])
        self.assertEqual(res["remaining_doc_ids"], ["c2"])
        self.assertEqual(res["remaining_selective_risk"], 0.0)

        # Full routing (budget_ratio=1.0) MUST return remaining_selective_risk == "N/A"
        full = cc.route_under_budget(recs, lambda_pass=0.6, lambda_err=0.6, budget_ratio=1.0, eta_human=0.1)
        self.assertEqual(full["n_remaining"], 0)
        self.assertEqual(full["remaining_selective_risk"], "N/A")

    def test_route_tier2_symmetric_equivalence_with_abs_diff(self) -> None:
        # Under symmetric thresholds (lambda_pass == lambda_err == 0.7) and s_pass + s_err == 1,
        # descending min(lam - sp, lam - se) is strictly equivalent to ascending abs(sp - se).
        recs = [
            {"source_doc_id": "d_far", "y_true": 1, "s_pass": 0.32, "s_err": 0.68},   # |sp-se|=0.36
            {"source_doc_id": "d_mid", "y_true": 0, "s_pass": 0.40, "s_err": 0.60},   # |sp-se|=0.20
            {"source_doc_id": "d_near", "y_true": 1, "s_pass": 0.49, "s_err": 0.51},  # |sp-se|=0.02
        ]
        res = cc.route_under_budget(recs, lambda_pass=0.7, lambda_err=0.7, budget_ratio=1.0)
        expected_by_abs = [r["source_doc_id"] for r in sorted(recs, key=lambda r: abs(r["s_pass"] - r["s_err"]))]
        self.assertEqual(res["ordered_doc_ids"], expected_by_abs)
        self.assertEqual(res["ordered_doc_ids"], ["d_near", "d_mid", "d_far"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
