#!/usr/bin/env python3
"""Unit tests for CertiQE Core v3.1 (unequal-cost routing & saturated_by_eta_human flag)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import certiqe_core as cc


class TestCertiQECoreV31(unittest.TestCase):
    def test_unequal_cost_routing_prefers_gain_per_cost_and_skips_saturated(self) -> None:
        # Total cost = 2 + 1 + 1 + 1 = 5; budget_ratio = 2/5 = 0.4 -> cost_budget = 2.0
        recs = [
            {"source_doc_id": "A", "r_auto": 0.50, "cost": 2.0, "y_true": 0},  # gain=0.40, ratio=0.20
            {"source_doc_id": "B", "r_auto": 0.40, "cost": 1.0, "y_true": 0},  # gain=0.30, ratio=0.30
            {"source_doc_id": "C", "r_auto": 0.40, "cost": 1.0, "y_true": 0},  # gain=0.30, ratio=0.30
            {"source_doc_id": "D_sat", "r_auto": 0.10, "cost": 1.0, "y_true": 1},  # gain=0.0 -> saturated
        ]
        res = cc.route_expected_loss_reduction(recs, budget_ratio=0.4, eta_human=0.10)
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["routed_doc_ids"], ["B", "C"])
        self.assertEqual(res["used_cost"], 2.0)
        self.assertEqual(res["total_cost"], 5.0)
        self.assertTrue(res["saturated_by_eta_human"])
        self.assertEqual(res["skipped_saturated_count"], 1)
        # Expected loss reduction = (0.30 + 0.30) / 4 = 0.15 > 0.40 / 4 = 0.10 (if picking A)
        self.assertAlmostEqual(res["expected_loss_reduction"], 0.15, places=12)

    def test_invalid_cost_rejected(self) -> None:
        for bad_cost in (0.0, -1.0, float("nan"), float("inf")):
            res = cc.route_expected_loss_reduction(
                [{"source_doc_id": "d1", "r_auto": 0.5, "cost": bad_cost}],
                budget_ratio=1.0,
                eta_human=0.0,
            )
            self.assertEqual(res["status"], cc.NOT_APPLICABLE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
