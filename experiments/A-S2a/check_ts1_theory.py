#!/usr/bin/env python3
"""Independent T-S1 theoretical numerical verification script (stdlib-only: math + fractions.Fraction).

Verifies 4 modules:
1. Small-sample conformal quantile degeneracy boundary for alpha_y in {1/10, 1/20}.
2. One-sided DKW PAC sample size table for delta in [0.10, 0.05] x eps in [0.10, 0.05].
3. Cross-lingual domain shift post-selection risk upper bound, critical divergence point, and Acc=0 -> 'N/A'.
4. High-noise detector counterexample verified in exact Fraction arithmetic.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction


def check_module_1_quantile_degeneracy() -> list[str]:
    logs = ["=== Module 1: Small-Sample Conformal Quantile Degeneracy Boundary ==="]
    for alpha in (Fraction(1, 10), Fraction(1, 20)):
        n_crit = math.ceil(Fraction(1, 1) / alpha - 1)
        for n_y in range(1, n_crit):
            k_y = math.ceil(Fraction(n_y + 1, 1) * (1 - alpha))
            assert k_y > n_y, f"Expected k_y > n_y for alpha={alpha}, n_y={n_y}, got k_y={k_y}"
        k_crit = math.ceil(Fraction(n_crit + 1, 1) * (1 - alpha))
        assert k_crit == n_crit, f"Expected k_y == n_y at n_crit={n_crit} for alpha={alpha}, got {k_crit}"
        logs.append(
            f"PASS alpha_y={alpha}: n_y in [1..{n_crit - 1}] => k_y > n_y (degenerate); "
            f"n_crit={n_crit} => k_y={k_crit} == n_crit (non-degenerate boundary)."
        )
    return logs


def check_module_2_dkw_pac_table() -> list[str]:
    logs = ["=== Module 2: One-Sided DKW PAC Sample Size Table ==="]
    expected = {
        (0.10, 0.10): 116,
        (0.10, 0.05): 461,
        (0.05, 0.10): 150,
        (0.05, 0.05): 600,
    }
    observed = []
    for delta in (0.10, 0.05):
        for eps in (0.10, 0.05):
            n_req = math.ceil(math.log(1.0 / delta) / (2.0 * eps * eps))
            exp = expected[(delta, eps)]
            assert n_req == exp, f"DKW mismatch for delta={delta}, eps={eps}: got {n_req}, expected {exp}"
            observed.append(n_req)
            logs.append(f"PASS delta={delta:.2f}, eps={eps:.2f} => n_req={n_req} (expected {exp})")
    assert observed == [116, 461, 150, 600], f"Unexpected sequence: {observed}"
    return logs


def post_selection_risk_upper_bound(alpha_eff: Fraction, acc: Fraction) -> Fraction | str:
    """Upper bound on post-selection error under domain shift:
    R_sel_upper = min(1, alpha_eff / Acc) for Acc > 0, and strictly 'N/A' when Acc == 0.
    """
    if acc == 0:
        return "N/A"
    if acc < 0 or acc > 1 or alpha_eff < 0:
        raise ValueError("Invalid domain for alpha_eff or acc")
    return min(Fraction(1, 1), alpha_eff / acc)


def check_module_3_domain_shift_risk_bound() -> list[str]:
    logs = ["=== Module 3: Cross-Lingual Domain Shift Post-Selection Risk Bound ==="]
    # Example: alpha = 1/10, shift Delta = 1/20 => alpha_eff = 3/20 = 0.15
    alpha = Fraction(1, 10)
    delta_shift = Fraction(1, 20)
    alpha_eff = alpha + delta_shift
    assert alpha_eff == Fraction(3, 20)

    # Acc = 0 must strictly return "N/A"
    res_zero = post_selection_risk_upper_bound(alpha_eff, Fraction(0, 1))
    assert res_zero == "N/A", f"Expected 'N/A' at Acc=0, got {res_zero}"

    # Critical divergence point: Acc_crit = alpha_eff => unclipped ratio hits 1
    res_crit = post_selection_risk_upper_bound(alpha_eff, alpha_eff)
    assert res_crit == Fraction(1, 1), f"Expected 1 at Acc=alpha_eff, got {res_crit}"

    # Below critical point: vacuous bound (1), above critical point: strictly < 1 and monotone decreasing
    res_below = post_selection_risk_upper_bound(alpha_eff, Fraction(1, 10))
    res_mid = post_selection_risk_upper_bound(alpha_eff, Fraction(3, 5))
    res_high = post_selection_risk_upper_bound(alpha_eff, Fraction(9, 10))
    assert res_below == Fraction(1, 1)
    assert res_mid == Fraction(1, 4)
    assert res_high == Fraction(1, 6)
    assert res_high < res_mid < res_crit

    logs.append(
        f"PASS alpha_eff={alpha_eff}: Acc=0 => '{res_zero}'; "
        f"Acc_crit={alpha_eff} => bound={res_crit} (vacuous for Acc <= {alpha_eff}); "
        f"Acc=3/5 => {res_mid}; Acc=9/10 => {res_high}."
    )
    return logs


def check_module_4_high_noise_counterexample() -> list[str]:
    logs = ["=== Module 4: High-Noise Detector Counterexample (Exact Fraction) ==="]
    alpha_1 = Fraction(1, 10)
    alpha_0 = Fraction(1, 10)
    pi_1 = Fraction(1, 2)
    pi_0 = Fraction(1, 2)

    # Base clean QE distribution (symmetric across y=1 and y=0):
    # Each point is (s_pass, s_err, prob) given class y.
    # For y=1: 9/10 mass at (1/10, 9/10), 1/10 mass at (1/2, 1/2)
    # For y=0: 9/10 mass at (9/10, 1/10), 1/10 mass at (1/2, 1/2)
    base_y1 = [
        (Fraction(1, 10), Fraction(9, 10), Fraction(9, 10)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(1, 10)),
    ]
    base_y0 = [
        (Fraction(9, 10), Fraction(1, 10), Fraction(9, 10)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(1, 10)),
    ]

    def exact_quantile(dist: list[tuple[Fraction, Fraction, Fraction]], idx: int, target: Fraction) -> Fraction:
        ordered = sorted(dist, key=lambda x: x[idx])
        cum = Fraction(0, 1)
        for item in ordered:
            cum += item[2]
            if cum >= target:
                return item[idx]
        return ordered[-1][idx]

    def eval_dist(
        d1: list[tuple[Fraction, Fraction, Fraction]],
        d0: list[tuple[Fraction, Fraction, Fraction]],
        lam1: Fraction,
        lam0: Fraction,
    ) -> tuple[Fraction, Fraction]:
        acc = Fraction(0, 1)
        err = Fraction(0, 1)
        for sp, se, p in d1:
            in_p, in_e = (sp <= lam1), (se <= lam0)
            if in_p and not in_e:
                acc += pi_1 * p
            elif in_e and not in_p:
                acc += pi_1 * p
                err += pi_1 * p
        for sp, se, p in d0:
            in_p, in_e = (sp <= lam1), (se <= lam0)
            if in_e and not in_p:
                acc += pi_0 * p
            elif in_p and not in_e:
                acc += pi_0 * p
                err += pi_0 * p
        r_sel = err / acc
        return acc, r_sel

    lam1_base = exact_quantile(base_y1, 0, 1 - alpha_1)
    lam0_base = exact_quantile(base_y0, 1, 1 - alpha_0)
    acc_base, r_sel_base = eval_dist(base_y1, base_y0, lam1_base, lam0_base)

    # Composite with high-noise witness (symmetric across y=1 and y=0):
    # For y=1: 1/2 mass at (1/5, 4/5) [clean], 2/5 mass at (3/5, 2/5) [ambiguous], 1/10 mass at (4/5, 1/5) [flipped]
    # For y=0: 1/2 mass at (4/5, 1/5) [clean], 2/5 mass at (2/5, 3/5) [ambiguous], 1/10 mass at (1/5, 4/5) [flipped]
    comp_y1 = [
        (Fraction(1, 5), Fraction(4, 5), Fraction(1, 2)),
        (Fraction(3, 5), Fraction(2, 5), Fraction(2, 5)),
        (Fraction(4, 5), Fraction(1, 5), Fraction(1, 10)),
    ]
    comp_y0 = [
        (Fraction(4, 5), Fraction(1, 5), Fraction(1, 2)),
        (Fraction(2, 5), Fraction(3, 5), Fraction(2, 5)),
        (Fraction(1, 5), Fraction(4, 5), Fraction(1, 10)),
    ]

    lam1_comp = exact_quantile(comp_y1, 0, 1 - alpha_1)
    lam0_comp = exact_quantile(comp_y0, 1, 1 - alpha_0)
    acc_comp, r_sel_comp = eval_dist(comp_y1, comp_y0, lam1_comp, lam0_comp)

    assert acc_base == Fraction(9, 10), f"Acc_base={acc_base}"
    assert r_sel_base == Fraction(0, 1), f"R_sel_base={r_sel_base}"
    assert lam1_comp == Fraction(3, 5), f"lambda_1_comp={lam1_comp}"
    assert lam0_comp == Fraction(3, 5), f"lambda_0_comp={lam0_comp}"
    assert acc_comp == Fraction(3, 5), f"Acc_comp={acc_comp}"
    assert r_sel_comp == Fraction(1, 6), f"R_sel_comp={r_sel_comp}"

    logs.append(
        f"PASS Acc_base={acc_base}, R_sel_base={r_sel_base}, "
        f"lambda_1_comp={lam1_comp}, lambda_0_comp={lam0_comp}, "
        f"Acc_comp={acc_comp}, R_sel_comp={r_sel_comp}."
    )
    return logs


def main() -> int:
    all_logs: list[str] = []
    try:
        all_logs.extend(check_module_1_quantile_degeneracy())
        all_logs.extend(check_module_2_dkw_pac_table())
        all_logs.extend(check_module_3_domain_shift_risk_bound())
        all_logs.extend(check_module_4_high_noise_counterexample())
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    for line in all_logs:
        print(line)
    print("PASS: All 4 T-S1 theory numerical verification modules succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
