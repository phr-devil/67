#!/usr/bin/env python3
"""Independent T-V2 theoretical numerical verification script (stdlib-only: math + fractions.Fraction).

Verifies 3 theorems:
1. T1 Zero-Error Hard Limit (delta = 0.05):
   - n_A = 15 -> U_0.05(0, 15) ~ 0.18104
   - n_A = 40 -> U_0.05(0, 40) ~ 0.07216
   - n_A = 58 -> U_0.05(0, 58) > 0.05 (strictly uncertifiable at tau = 0.05)
   - n_A = 59 -> U_0.05(0, 59) <= 0.05 (exact minimum sample threshold)
2. T2 Pure-Rational Separation Counterexample (exact Fraction):
   - AUROC(beta_pred) == 9/10 > AUROC(beta_cert) == 1/2
   - MSE(beta_pred) == 7/40 < MSE(beta_cert) == 3/8
   - At tau = 1/20: Acc_cert(beta_pred) == 0 < Acc_cert(beta_cert) == 1/4
3. T3 Contrast Reserve & Unequal-Cost Saturation (exact Fraction):
   - Range of g_tau(Z) = 1_E(Z) - tau * 1_A(Z) is identically 1 for all tau in (0, 1).
   - At tau = 1/10, L(b) = 8/10: U(a) = 5/100 -> hat_rho_max == 3/100; U(a) = 8/100 -> hat_rho_max == 0 (exhausted).
   - 3 unequal-cost docs (+ saturated doc): sorting by delta_i/cost_i strictly beats delta_i and skips r_auto <= eta_human.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction


def check_t1_zero_error_hard_limit() -> list[str]:
    logs = ["=== T1: Zero-Error Hard Limit (delta = 0.05) ==="]
    delta = 0.05
    u15 = 1.0 - (delta ** (1.0 / 15))
    u40 = 1.0 - (delta ** (1.0 / 40))
    u58 = 1.0 - (delta ** (1.0 / 58))
    u59 = 1.0 - (delta ** (1.0 / 59))

    assert abs(u15 - 0.18104) < 1e-4, f"u15={u15}"
    assert abs(u40 - 0.07216) < 1e-4, f"u40={u40}"
    assert u58 > 0.05, f"Expected u58 > 0.05, got {u58}"
    assert u59 <= 0.05, f"Expected u59 <= 0.05, got {u59}"

    # Verify via math.comb binomial CDF exact identity: (1 - u)^n == delta
    for n, u in ((15, u15), (40, u40), (58, u58), (59, u59)):
        tail = math.comb(n, 0) * ((1.0 - u) ** n)
        assert abs(tail - delta) < 1e-12, f"Binomial tail mismatch at n={n}: {tail}"

    logs.append(
        f"PASS u(0,15)={u15:.6f} (~0.18104), u(0,40)={u40:.6f} (~0.07216), "
        f"u(0,58)={u58:.6f} > 0.05, u(0,59)={u59:.6f} <= 0.05."
    )
    return logs


def check_t2_rational_separation_counterexample() -> list[str]:
    logs = ["=== T2: Pure-Rational Separation Counterexample (Exact Fraction) ==="]
    # 20 equal-weight items: 10 Pass (true error e=0), 10 Error (true error e=1).
    # Lower risk score r in [0, 1] indicates higher confidence of Pass (e=0).
    # beta_pred: 1 Error at r=0, 10 Pass at r=1/2, 9 Error at r=1.
    beta_pred = (
        [(Fraction(0, 1), 1)] * 1
        + [(Fraction(1, 2), 0)] * 10
        + [(Fraction(1, 1), 1)] * 9
    )
    # beta_cert: 5 Pass at r=0, 10 Error at r=1/2, 5 Pass at r=1.
    beta_cert = (
        [(Fraction(0, 1), 0)] * 5
        + [(Fraction(1, 2), 1)] * 10
        + [(Fraction(1, 1), 0)] * 5
    )

    def exact_auroc(items: list[tuple[Fraction, int]]) -> Fraction:
        passes = [r for r, e in items if e == 0]
        errors = [r for r, e in items if e == 1]
        conc = Fraction(0, 1)
        for rp in passes:
            for re in errors:
                if rp < re:
                    conc += 1
                elif rp == re:
                    conc += Fraction(1, 2)
        return conc / (len(passes) * len(errors))

    def exact_mse(items: list[tuple[Fraction, int]]) -> Fraction:
        return sum((r - e) ** 2 for r, e in items) / len(items)

    def exact_acc_cert(items: list[tuple[Fraction, int]], tau: Fraction) -> Fraction:
        thresholds = sorted(set(r for r, _ in items))
        best = Fraction(0, 1)
        n = len(items)
        for t in thresholds:
            acc = [e for r, e in items if r <= t]
            if not acc:
                continue
            sel_risk = Fraction(sum(acc), len(acc))
            if sel_risk <= tau:
                best = max(best, Fraction(len(acc), n))
        return best

    auroc_pred = exact_auroc(beta_pred)
    auroc_cert = exact_auroc(beta_cert)
    mse_pred = exact_mse(beta_pred)
    mse_cert = exact_mse(beta_cert)
    tau = Fraction(1, 20)
    acc_pred = exact_acc_cert(beta_pred, tau)
    acc_cert = exact_acc_cert(beta_cert, tau)

    assert auroc_pred == Fraction(9, 10), f"AUROC(beta_pred)={auroc_pred}"
    assert auroc_cert == Fraction(1, 2), f"AUROC(beta_cert)={auroc_cert}"
    assert auroc_pred > auroc_cert
    assert mse_pred == Fraction(7, 40), f"MSE(beta_pred)={mse_pred}"
    assert mse_cert == Fraction(3, 8), f"MSE(beta_cert)={mse_cert}"
    assert mse_pred < mse_cert
    assert acc_pred == Fraction(0, 1), f"Acc_cert(beta_pred)={acc_pred}"
    assert acc_cert == Fraction(1, 4), f"Acc_cert(beta_cert)={acc_cert}"
    assert acc_pred < acc_cert

    logs.append(
        f"PASS AUROC: {auroc_pred} > {auroc_cert}; MSE: {mse_pred} < {mse_cert}; "
        f"Acc_cert(tau={tau}): {acc_pred} < {acc_cert}."
    )
    return logs


def check_t3_contrast_reserve_and_unequal_cost() -> list[str]:
    logs = ["=== T3: Contrast Reserve & Unequal-Cost Saturation (Exact Fraction) ==="]
    # 1. g_tau(Z) = 1_E(Z) - tau * 1_A(Z) with E subseteq A has exact range 1 for every tau in (0, 1)
    for tau in (Fraction(1, 20), Fraction(1, 10), Fraction(1, 5), Fraction(1, 2), Fraction(9, 10)):
        vals = [Fraction(0, 1), -tau, Fraction(1, 1) - tau]
        span = max(vals) - min(vals)
        assert span == Fraction(1, 1), f"Range of g_tau != 1 for tau={tau}: {span}"

    # 2. Conservative reserve hat_rho_max = tau * L(b) - U(a)
    tau = Fraction(1, 10)
    l_b = Fraction(8, 10)
    rho_safe = tau * l_b - Fraction(5, 100)
    rho_exh = tau * l_b - Fraction(8, 100)
    assert rho_safe == Fraction(3, 100), f"rho_safe={rho_safe}"
    assert rho_exh == Fraction(0, 1), f"rho_exh={rho_exh}"

    # 3. 3 unequal-cost docs (+ 1 saturated doc with r_auto <= eta_human), budget B = 2
    eta_human = Fraction(1, 10)
    budget = Fraction(2, 1)
    docs = [
        {"id": "A", "r": Fraction(5, 10), "c": Fraction(2, 1)},  # delta=4/10, ratio=2/10
        {"id": "B", "r": Fraction(4, 10), "c": Fraction(1, 1)},  # delta=3/10, ratio=3/10
        {"id": "C", "r": Fraction(4, 10), "c": Fraction(1, 1)},  # delta=3/10, ratio=3/10
        {"id": "D_sat", "r": Fraction(1, 10), "c": Fraction(1, 1)},  # delta=0 <= 0 -> skipped
    ]

    def greedy_gain(order_key) -> tuple[list[str], Fraction]:
        eligible = [d for d in docs if d["r"] > eta_human]
        eligible.sort(key=order_key, reverse=True)
        used = Fraction(0, 1)
        picked = []
        gain = Fraction(0, 1)
        for d in eligible:
            if used + d["c"] <= budget:
                used += d["c"]
                picked.append(d["id"])
                gain += d["r"] - eta_human
        return picked, gain

    pick_ratio, gain_ratio = greedy_gain(lambda d: (d["r"] - eta_human) / d["c"])
    pick_delta, gain_delta = greedy_gain(lambda d: d["r"] - eta_human)

    assert pick_ratio == ["B", "C"] and gain_ratio == Fraction(3, 5)
    assert pick_delta == ["A"] and gain_delta == Fraction(2, 5)
    assert gain_ratio > gain_delta
    assert "D_sat" not in pick_ratio and "D_sat" not in pick_delta

    logs.append(
        f"PASS g_tau range == 1; hat_rho_max(U=5/100)={rho_safe}, hat_rho_max(U=8/100)={rho_exh} (exhausted); "
        f"unequal-cost ratio routing {pick_ratio} gain={gain_ratio} > delta routing {pick_delta} gain={gain_delta} (D_sat skipped)."
    )
    return logs


def main() -> int:
    logs: list[str] = []
    try:
        logs.extend(check_t1_zero_error_hard_limit())
        logs.extend(check_t2_rational_separation_counterexample())
        logs.extend(check_t3_contrast_reserve_and_unequal_cost())
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    for ln in logs:
        print(ln)
    print("PASS: All 3 T-V2 theory numerical verification modules succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
