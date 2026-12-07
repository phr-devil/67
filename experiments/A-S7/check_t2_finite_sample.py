#!/usr/bin/env python3
"""Finite-Sample Theorem T2 Separation Counterexample (n = 240 independent documents).
Pure Python standard library only (math + fractions.Fraction).

Verifies that at n = 240 (120 Pass, 120 Error; distinct non-replicated multi-bin construction),
under tau = 0.05, delta = 0.05, M = 1 exact Clopper-Pearson upper bound:
  1. AUROC(beta_pred) > AUROC(beta_cert)  (exact Fraction)
  2. MSE(beta_pred)   < MSE(beta_cert)    (exact Fraction)
  3. Finite-sample certifiable coverage of beta_pred == 0 (no threshold satisfies U_CP <= 0.05)
  4. Finite-sample certifiable coverage of beta_cert == 65/240 > 0 (n_A = 65 >= 59, k_A = 0, U_CP <= 0.05)
"""
from __future__ import annotations

import math
import sys
from fractions import Fraction


def binom_cdf_logspace(n: int, k: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        for j in range(k + 1)
    ]
    m = max(log_terms)
    return math.exp(m) * sum(math.exp(t - m) for t in log_terms)


def clopper_pearson_upper(n: int, k: int, delta: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (delta ** (1.0 / n))
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if binom_cdf_logspace(n, k, mid) > delta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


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


def finite_sample_cert_cov(items: list[tuple[Fraction, int]], tau: float, delta: float) -> tuple[Fraction, int, int, float]:
    n = len(items)
    thresholds = sorted({r for r, _ in items})
    best_cov = Fraction(0, 1)
    best_n_a = 0
    best_k_a = 0
    best_u = 1.0
    for t in thresholds:
        acc = [e for r, e in items if r <= t]
        n_a = len(acc)
        k_a = sum(acc)
        u_cp = clopper_pearson_upper(n_a, k_a, delta)
        if u_cp <= tau:
            cov = Fraction(n_a, n)
            if cov > best_cov:
                best_cov = cov
                best_n_a = n_a
                best_k_a = k_a
                best_u = u_cp
    return best_cov, best_n_a, best_k_a, best_u


def main() -> None:
    tau = 0.05
    delta = 0.05

    # Construct n = 240 distinct-indexed independent calibration documents (120 Pass e=0, 120 Error e=1).
    # Non-replicated multi-bin structure:
    # beta_pred:
    #   - 3 high-confidence false-pass Errors in low-risk tail (r = 1/100, 2/100, 3/100)
    #   - 120 Pass docs across mid-low bins (60 at 4/10, 60 at 5/10)
    #   - 117 Error docs across high-risk bins (58 at 9/10, 59 at 99/100)
    beta_pred: list[tuple[Fraction, int]] = (
        [(Fraction(1, 100), 1), (Fraction(2, 100), 1), (Fraction(3, 100), 1)]
        + [(Fraction(4, 10), 0)] * 60
        + [(Fraction(5, 10), 0)] * 60
        + [(Fraction(9, 10), 1)] * 58
        + [(Fraction(99, 100), 1)] * 59
    )

    # beta_cert:
    #   - 65 clean Pass docs at r = 1/100 (satisfies n_A = 65 >= 59, k_A = 0 => U_CP = 0.04504 <= 0.05)
    #   - 120 Error docs at r = 1/2
    #   - 55 conservative Pass docs at r = 95/100
    beta_cert: list[tuple[Fraction, int]] = (
        [(Fraction(1, 100), 0)] * 65
        + [(Fraction(1, 2), 1)] * 120
        + [(Fraction(95, 100), 0)] * 55
    )

    assert len(beta_pred) == 240 and len(beta_cert) == 240
    assert sum(e for _, e in beta_pred) == 120 and sum(e for _, e in beta_cert) == 120

    auroc_pred = exact_auroc(beta_pred)
    auroc_cert = exact_auroc(beta_cert)
    mse_pred = exact_mse(beta_pred)
    mse_cert = exact_mse(beta_cert)

    cov_pred, na_pred, ka_pred, u_pred = finite_sample_cert_cov(beta_pred, tau, delta)
    cov_cert, na_cert, ka_cert, u_cert = finite_sample_cert_cov(beta_cert, tau, delta)

    # Check exact inequality at beta_pred's tightest non-trivial threshold (r <= 5/10: n_A=123, k_A=3)
    u_pred_at_123 = clopper_pearson_upper(123, 3, delta)
    assert u_pred_at_123 > tau, f"Expected U_CP(3, 123) > 0.05, got {u_pred_at_123}"

    assert auroc_pred > auroc_cert, f"Expected AUROC_pred > AUROC_cert: {auroc_pred} vs {auroc_cert}"
    assert mse_pred < mse_cert, f"Expected MSE_pred < MSE_cert: {mse_pred} vs {mse_cert}"
    assert cov_pred == 0, f"Expected beta_pred cert_cov == 0, got {cov_pred}"
    assert na_cert >= 59 and ka_cert == 0 and u_cert <= tau and cov_cert > 0

    print("=== Finite-Sample T2 Separation Verification (n = 240, tau = 0.05, delta = 0.05, M = 1) ===")
    print(f"beta_pred: AUROC = {auroc_pred} ({float(auroc_pred):.6f}), MSE = {mse_pred} ({float(mse_pred):.6f}), "
          f"U_CP(3, 123) = {u_pred_at_123:.6f} > 0.05 => cert_cov = {cov_pred} (0.00%)")
    print(f"beta_cert: AUROC = {auroc_cert} ({float(auroc_cert):.6f}), MSE = {mse_cert} ({float(mse_cert):.6f}), "
          f"n_A = {na_cert} >= 59, k_A = {ka_cert}, U_CP(0, 65) = {u_cert:.6f} <= 0.05 => cert_cov = {cov_cert} ({float(cov_cert)*100:.2f}%)")

    # T-S4 Finalized Theorem 2(b) exact rational verification (n = 240, tau = 1/20, delta = 1/20, M = 1)
    ts4_pred: list[tuple[Fraction, int]] = (
        [(Fraction(1, 2), 0)] * 120
        + [(Fraction(1, 1), 1)] * 110
        + [(Fraction(0, 1), 1)] * 10
    )
    ts4_cert: list[tuple[Fraction, int]] = (
        [(Fraction(0, 1), 0)] * 60
        + [(Fraction(1, 1), 0)] * 60
        + [(Fraction(1, 2), 1)] * 120
    )
    assert len(ts4_pred) == 240 and len(ts4_cert) == 240
    assert exact_auroc(ts4_pred) == Fraction(11, 12)
    assert exact_mse(ts4_pred) == Fraction(1, 6)
    ts4_cov_pred, _, _, _ = finite_sample_cert_cov(ts4_pred, 0.05, 0.05)
    assert ts4_cov_pred == 0

    assert exact_auroc(ts4_cert) == Fraction(1, 2)
    assert exact_mse(ts4_cert) == Fraction(3, 8)
    assert Fraction(19, 20) ** 60 <= Fraction(1, 20)
    ts4_cov_cert, ts4_na, ts4_ke, ts4_u = finite_sample_cert_cov(ts4_cert, 0.05, 0.05)
    assert ts4_na == 60 and ts4_ke == 0 and ts4_u <= 0.05 and ts4_cov_cert == Fraction(1, 4)

    print("=== T-S4 Theorem 2(b) Exact Rational Verification (n = 240, tau = 1/20, delta = 1/20, M = 1) ===")
    print(f"T-S4 beta_pred: AUROC = 11/12, MSE = 1/6, cert_cov = {ts4_cov_pred}")
    print(f"T-S4 beta_cert: AUROC = 1/2, MSE = 3/8, n_A = {ts4_na}, k_E = {ts4_ke}, (19/20)^60 <= 1/20, cert_cov = {ts4_cov_cert}")
    print("PASS: Finite-sample Theorem T2 separation & T-S4 Theorem 2(b) verified at n=240 with exact Fraction & Clopper-Pearson.")


if __name__ == "__main__":
    main()
