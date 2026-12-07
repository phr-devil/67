#!/usr/bin/env python3
"""Independent T-S2 theoretical numerical verification script (stdlib-only: math + fractions.Fraction).

Verifies 3 modules:
1. Clopper-Pearson exact binomial tail PAC bound for n_y in {15, 20, 40, 100, 150},
   alpha_y in {0.10, 0.20}, delta in {0.10, 0.05} (20 combinations):
   - Strictly tighter than one-sided DKW tolerance on all 20 cases.
   - When r == 0, matches closed-form 1 - delta^(1/n_y) within < 1e-10.
2. Shift Reserve critical points in exact Fraction arithmetic:
   pi_0=4/10, pi_1=6/10, u_0=u_1=1/10, tau=1/5 => Acc in {8/10, 1/2, 4/10} -> rho_max in {3/50, 0, -1/50}.
3. Discrete routing optimality, second-order difference convexity, and eta_human=1/10
   saturation theorem in exact Fraction arithmetic.
"""

from __future__ import annotations

import itertools
import math
import sys
from fractions import Fraction


def binom_cdf(n: int, r: int, p: float) -> float:
    """Exact P(Bin(n, p) <= r) using math.comb."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if r >= n else 0.0
    total = 0.0
    q = 1.0 - p
    for j in range(r + 1):
        total += math.comb(n, j) * (p**j) * (q ** (n - j))
    return total


def clopper_pearson_upper(n: int, r: int, delta: float) -> float:
    """Exact upper confidence bound u_cp solving P(Bin(n, u_cp) <= r) = delta."""
    if r >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if binom_cdf(n, r, mid) > delta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def check_module_1_clopper_pearson() -> list[str]:
    logs = ["=== Module 1: Clopper-Pearson Exact Binomial Tail PAC Bound (20 Combinations) ==="]
    ns = [15, 20, 40, 100, 150]
    alphas = [Fraction(1, 10), Fraction(1, 5)]
    deltas = [0.10, 0.05]

    count = 0
    r0_checked = 0
    for n_y in ns:
        for alpha_y in alphas:
            k_y = math.ceil(Fraction(n_y + 1, 1) * (1 - alpha_y))
            assert k_y <= n_y, f"Unexpected degeneracy for n_y={n_y}, alpha_y={alpha_y}"
            r = n_y - k_y
            for delta in deltas:
                u_cp = clopper_pearson_upper(n_y, r, delta)
                # Verify tail equation residual < 1e-12
                tail_val = binom_cdf(n_y, r, u_cp)
                assert abs(tail_val - delta) < 1e-12, f"Tail residual too large: {tail_val} vs {delta}"

                # Closed-form check when r == 0
                if r == 0:
                    closed = 1.0 - (delta ** (1.0 / n_y))
                    err = abs(u_cp - closed)
                    assert err < 1e-10, f"r=0 closed-form mismatch: {u_cp} vs {closed} (err={err})"
                    r0_checked += 1

                # Strictly tighter than one-sided DKW tolerance
                eps_cp = u_cp - (r / n_y)
                eps_dkw = math.sqrt(math.log(1.0 / delta) / (2.0 * n_y))
                assert eps_cp < eps_dkw, f"Expected eps_cp < eps_dkw for n={n_y}, a={alpha_y}, d={delta}"
                count += 1
                logs.append(
                    f"  n={n_y:3d}, alpha={float(alpha_y):.2f}, delta={delta:.2f} | "
                    f"k={k_y:3d}, r={r:2d} | u_cp={u_cp:.6f}, eps_cp={eps_cp:.6f} < eps_dkw={eps_dkw:.6f}"
                )

    assert count == 20, f"Expected 20 combinations, got {count}"
    assert r0_checked > 0, "Expected at least one r==0 closed-form check"
    logs.append(f"PASS: All {count}/20 Clopper-Pearson bounds strictly tighter than DKW; {r0_checked} r=0 cases match 1-delta^(1/n) (<1e-10).")
    return logs


def check_module_2_shift_reserve() -> list[str]:
    logs = ["=== Module 2: Shift Reserve Critical Points (Exact Fraction) ==="]
    pi_0 = Fraction(4, 10)
    pi_1 = Fraction(6, 10)
    u_0 = Fraction(1, 10)
    u_1 = Fraction(1, 10)
    tau = Fraction(1, 5)
    base_risk = pi_0 * u_0 + pi_1 * u_1
    assert base_risk == Fraction(1, 10)

    cases = [
        (Fraction(8, 10), Fraction(3, 50)),
        (Fraction(1, 2), Fraction(0, 1)),
        (Fraction(4, 10), Fraction(-1, 50)),
    ]
    for acc, exp_rho in cases:
        rho_max = tau * acc - base_risk
        assert rho_max == exp_rho, f"Acc={acc}: got rho_max={rho_max}, expected {exp_rho}"
        logs.append(f"  PASS Acc={acc} => rho_max={rho_max} (expected {exp_rho})")
    return logs


def check_module_3_routing_convexity_saturation() -> list[str]:
    logs = ["=== Module 3: Discrete Routing Optimality, Convexity & Saturation (eta_human=1/10) ==="]
    eta_human = Fraction(1, 10)
    # 6 items with descending error probabilities p_1 >= p_2 >= ... >= p_6
    # Items 0,1,2 have p_i > 1/10; item 3 has p_3 == 1/10; items 4,5 have p_i < 1/10.
    probs = [
        Fraction(1, 2),
        Fraction(3, 10),
        Fraction(1, 5),
        Fraction(1, 10),
        Fraction(1, 20),
        Fraction(1, 50),
    ]
    n = len(probs)

    def system_error(routed_indices: tuple[int, ...]) -> Fraction:
        routed_set = set(routed_indices)
        total = Fraction(0, 1)
        for i, p in enumerate(probs):
            total += eta_human if i in routed_set else p
        return total / n

    # 1. Exhaustive optimality check across all C(n, k) subsets for every k in 0..n
    e_curve: list[Fraction] = []
    for k in range(n + 1):
        greedy_err = system_error(tuple(range(k)))
        e_curve.append(greedy_err)
        for comb in itertools.combinations(range(n), k):
            assert greedy_err <= system_error(comb), f"Greedy not optimal at k={k} vs {comb}"

    # 2. Second-order difference convexity: Delta^2 E(k) = E(k+1) - 2*E(k) + E(k-1) >= 0
    for k in range(1, n):
        d2 = e_curve[k + 1] - 2 * e_curve[k] + e_curve[k - 1]
        assert d2 == (probs[k - 1] - probs[k]) / n
        assert d2 >= 0, f"Non-convex at k={k}: d2={d2}"

    # 3. Saturation theorem at eta_human = 1/10:
    # k* = 3 (items with p_i > 1/10): E(0) > E(1) > E(2) > E(3) == E(4) < E(5) < E(6)
    assert e_curve[0] > e_curve[1] > e_curve[2] > e_curve[3]
    assert e_curve[3] == e_curve[4]  # p_3 == eta_human -> zero marginal gain
    assert e_curve[4] < e_curve[5] < e_curve[6]  # p_4, p_5 < eta_human -> routing strictly hurts
    assert min(e_curve) == e_curve[3]

    logs.append(f"  PASS Exhaustive routing optimality verified over all 2^{n}={2**n} subsets.")
    logs.append(f"  PASS Discrete convexity Delta^2 E(k) >= 0 verified for all k in [1..{n-1}].")
    logs.append(
        f"  PASS Saturation at eta_human={eta_human}: E(k)={[str(x) for x in e_curve]}, "
        f"global min achieved at k*=3 (p_i > 1/10), flat at k=4 (p_3=1/10), strictly worsening for k>=5."
    )
    return logs


def main() -> int:
    logs: list[str] = []
    try:
        logs.extend(check_module_1_clopper_pearson())
        logs.extend(check_module_2_shift_reserve())
        logs.extend(check_module_3_routing_convexity_saturation())
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    for ln in logs:
        print(ln)
    print("PASS: All 3 T-S2 theory numerical verification modules succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
