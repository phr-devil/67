#!/usr/bin/env python3
"""Export exact 6-decimal 20-cell Clopper-Pearson truth table (experiments/A-S2c/cp_exact_20cells.csv)."""

from __future__ import annotations

import csv
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import certiqe_core as cc

OUT_CSV = Path(__file__).resolve().parent / "cp_exact_20cells.csv"


def main() -> int:
    ns = [15, 20, 40, 100, 150]
    alphas = [Fraction(1, 10), Fraction(1, 5)]
    deltas = [0.10, 0.05]

    rows = []
    anchor_checked = False
    for n_y in ns:
        for alpha_y in alphas:
            for delta in deltas:
                res = cc.compute_clopper_pearson_bound(n_y, alpha_y, delta)
                assert res["status"] == "OK", f"Unexpected failure: {res}"
                assert res["tighter_than_dkw"], f"Not tighter than DKW: {res}"

                u_str = f"{res['u_cp']:.6f}"
                emp_str = f"{res['eps_vs_emp']:.6f}"
                tgt_str = f"{res['eps_vs_target']:.6f}"
                dkw_str = f"{res['eps_dkw']:.6f}"

                if n_y == 150 and alpha_y == Fraction(1, 10) and delta == 0.05:
                    assert u_str == "0.142057", f"u_cp={u_str}"
                    assert tgt_str == "0.042057", f"eps_vs_target={tgt_str}"
                    assert emp_str == "0.048724", f"eps_vs_emp={emp_str}"
                    anchor_checked = True

                rows.append(
                    {
                        "n_y": n_y,
                        "alpha_y": f"{float(alpha_y):.2f}",
                        "delta": f"{delta:.2f}",
                        "k_y": res["k_y"],
                        "r": res["r"],
                        "p_hat_emp": f"{res['r'] / n_y:.6f}",
                        "u_cp": u_str,
                        "eps_vs_emp": emp_str,
                        "eps_vs_target": tgt_str,
                        "eps_dkw": dkw_str,
                        "tighter_than_dkw": int(res["tighter_than_dkw"]),
                    }
                )

    assert len(rows) == 20 and anchor_checked
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(
        f"PASS: Exported {len(rows)} exact 6-decimal CP cells to {OUT_CSV}; "
        f"anchor (n=150, alpha=0.10, delta=0.05) verified: u_cp=0.142057, eps_vs_target=0.042057, eps_vs_emp=0.048724."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
