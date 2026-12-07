#!/usr/bin/env python3
"""CertiQE Core Certification Library (stdlib-only, aligned with T-S0 / T-S1 interfaces).

Provides:
1. compute_doc_nonconformity: Strict validation (no silent clipping), composite risk -> (s_pass, s_err).
2. calibrate_tristate_thresholds: Enforces unique source_doc_id, exact Fraction conformal quantiles,
   explicit DEGENERATE_QUANTILE / NOT_APPLICABLE blocking when n_y < 1/alpha_y - 1.
3. evaluate_tristate_decisions: Outputs 4 sub-states (CERTIFIED_PASS, CERTIFIED_ERROR,
   UNRESOLVED_AMBIGUOUS, UNRESOLVED_EMPTY) and exact coverage / selective risk metrics
   (strictly returning 'N/A' when an acceptance subset is empty).
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

NOT_APPLICABLE = "NOT_APPLICABLE"
DEGENERATE_QUANTILE = "DEGENERATE_QUANTILE"
SHIFT_RESERVE_EXHAUSTED = "SHIFT_RESERVE_EXHAUSTED"
NO_CERTIFIABLE_THRESHOLD = "NO_CERTIFIABLE_THRESHOLD"

STATE_CERTIFIED_PASS = "CERTIFIED_PASS"
STATE_CERTIFIED_ERROR = "CERTIFIED_ERROR"
STATE_UNRESOLVED_AMBIGUOUS = "UNRESOLVED_AMBIGUOUS"
STATE_UNRESOLVED_EMPTY = "UNRESOLVED_EMPTY"


def _is_finite_number(x: Any) -> bool:
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float, Fraction)):
        return False
    return math.isfinite(float(x))


def _is_valid_unit_interval(x: Any) -> bool:
    return _is_finite_number(x) and 0.0 <= float(x) <= 1.0


def _is_valid_doc_id(doc_id: Any) -> bool:
    return isinstance(doc_id, str) and len(doc_id.strip()) > 0


def _to_exact_fraction(val: int | float | Fraction) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int) and not isinstance(val, bool):
        return Fraction(val, 1)
    # Convert via str() to avoid binary float artifacts like 0.1 -> 3602879701896397/36028797018963968
    return Fraction(str(val))


def compute_doc_nonconformity(
    source_doc_id: Any,
    r_qe: Any,
    witnesses: dict[str, tuple[Any, Any]] | None,
    weights: dict[str, Any],
) -> dict[str, Any]:
    """Compute document-level nonconformity scores (s_pass, s_err).

    Convention:
      - r_qe in [0, 1]: base QE error risk score (0 = clean Pass, 1 = severe Error).
      - witnesses: mapping of witness_name -> (score, mask) for up to 3 witnesses
        (e.g. 'terminology', 'register_style', 'coherence'), where score in [0, 1]
        and mask in {0, 1}.
      - weights: mapping containing 'qe' (> 0) and non-negative weight for each witness.
      - Any NaN, Inf, out-of-range value, empty doc_id, or w_qe <= 0 immediately
        returns status == NOT_APPLICABLE (no silent clipping).
    """
    if not _is_valid_doc_id(source_doc_id):
        return {"status": NOT_APPLICABLE, "reason": "EMPTY_OR_INVALID_SOURCE_DOC_ID"}

    if not _is_valid_unit_interval(r_qe):
        return {"status": NOT_APPLICABLE, "reason": "INVALID_R_QE"}

    if not isinstance(weights, dict) or "qe" not in weights:
        return {"status": NOT_APPLICABLE, "reason": "MISSING_QE_WEIGHT"}

    w_qe = weights["qe"]
    if not _is_finite_number(w_qe) or float(w_qe) <= 0.0:
        return {"status": NOT_APPLICABLE, "reason": "NON_POSITIVE_OR_INVALID_QE_WEIGHT"}

    w_qe_f = float(w_qe)
    num = w_qe_f * float(r_qe)
    den = w_qe_f

    if witnesses is None:
        witnesses = {}
    if not isinstance(witnesses, dict):
        return {"status": NOT_APPLICABLE, "reason": "INVALID_WITNESSES_CONTAINER"}

    for w_name, item in witnesses.items():
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            return {"status": NOT_APPLICABLE, "reason": f"MALFORMED_WITNESS_{w_name}"}
        score, mask = item
        if mask not in (0, 1) or isinstance(mask, bool):
            return {"status": NOT_APPLICABLE, "reason": f"INVALID_MASK_{w_name}"}
        if w_name not in weights:
            return {"status": NOT_APPLICABLE, "reason": f"MISSING_WEIGHT_{w_name}"}
        w_k = weights[w_name]
        if not _is_finite_number(w_k) or float(w_k) < 0.0:
            return {"status": NOT_APPLICABLE, "reason": f"INVALID_WEIGHT_{w_name}"}
        # Reject NaN / Inf / out-of-range scores even when mask == 0 if a numeric value was supplied
        if mask == 1:
            if not _is_valid_unit_interval(score):
                return {"status": NOT_APPLICABLE, "reason": f"INVALID_SCORE_{w_name}"}
            num += float(w_k) * float(score)
            den += float(w_k)
        else:
            if score is not None and not _is_valid_unit_interval(score):
                return {"status": NOT_APPLICABLE, "reason": f"INVALID_MASKED_SCORE_{w_name}"}

    if den <= 0.0 or not math.isfinite(den) or not math.isfinite(num):
        return {"status": NOT_APPLICABLE, "reason": "NON_FINITE_AGGREGATION"}

    s_pass = num / den
    s_err = 1.0 - s_pass
    return {
        "status": "OK",
        "source_doc_id": source_doc_id.strip(),
        "s_pass": s_pass,
        "s_err": s_err,
    }


def calibrate_tristate_thresholds(
    records: list[dict[str, Any]],
    alpha_1: float | Fraction,
    alpha_0: float | Fraction,
) -> dict[str, Any]:
    """Calibrate class-conditional conformal thresholds (lambda_1, lambda_0).

    Parameters:
      - alpha_1: miscoverage upper bound for true Pass (y = 1) documents.
      - alpha_0: miscoverage upper bound for true Error (y = 0) documents.
    Enforces:
      - Global uniqueness of source_doc_id across calibration records.
      - Explicit DEGENERATE_QUANTILE / NOT_APPLICABLE block whenever n_y < 1/alpha_y - 1.
    """
    if not _is_finite_number(alpha_1) or not (0.0 < float(alpha_1) < 1.0):
        return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "INVALID_ALPHA_1"}
    if not _is_finite_number(alpha_0) or not (0.0 < float(alpha_0) < 1.0):
        return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "INVALID_ALPHA_0"}
    if not isinstance(records, list) or len(records) == 0:
        return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "EMPTY_CALIBRATION_SET"}

    seen_docs: set[str] = set()
    scores_pass_y1: list[float] = []
    scores_err_y0: list[float] = []

    for rec in records:
        doc_id = rec.get("source_doc_id")
        if not _is_valid_doc_id(doc_id):
            return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "INVALID_SOURCE_DOC_ID"}
        d_clean = doc_id.strip()
        if d_clean in seen_docs:
            return {
                "status": NOT_APPLICABLE,
                "applicability": NOT_APPLICABLE,
                "reason": f"DUPLICATE_SOURCE_DOC_ID:{d_clean}",
            }
        seen_docs.add(d_clean)

        y = rec.get("y_true")
        if y not in (0, 1) or isinstance(y, bool):
            return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": f"INVALID_LABEL:{d_clean}"}
        s_pass = rec.get("s_pass")
        s_err = rec.get("s_err")
        if not _is_finite_number(s_pass) or not _is_finite_number(s_err):
            return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": f"NON_FINITE_SCORE:{d_clean}"}

        if y == 1:
            scores_pass_y1.append(float(s_pass))
        else:
            scores_err_y0.append(float(s_err))

    n_1 = len(scores_pass_y1)
    n_0 = len(scores_err_y0)
    a1_frac = _to_exact_fraction(alpha_1)
    a0_frac = _to_exact_fraction(alpha_0)

    k_1 = math.ceil(Fraction(n_1 + 1, 1) * (1 - a1_frac))
    k_0 = math.ceil(Fraction(n_0 + 1, 1) * (1 - a0_frac))

    deg_reasons = []
    if n_1 == 0 or k_1 > n_1:
        deg_reasons.append(f"CLASS_1_DEGENERATE(n_1={n_1},k_1={k_1},alpha_1={a1_frac})")
    if n_0 == 0 or k_0 > n_0:
        deg_reasons.append(f"CLASS_0_DEGENERATE(n_0={n_0},k_0={k_0},alpha_0={a0_frac})")
    if deg_reasons:
        return {
            "status": DEGENERATE_QUANTILE,
            "applicability": NOT_APPLICABLE,
            "reason": "; ".join(deg_reasons),
            "n_1": n_1,
            "n_0": n_0,
            "k_1": k_1,
            "k_0": k_0,
            "alpha_1": float(a1_frac),
            "alpha_0": float(a0_frac),
        }

    scores_pass_y1.sort()
    scores_err_y0.sort()
    lambda_1 = scores_pass_y1[k_1 - 1]
    lambda_0 = scores_err_y0[k_0 - 1]

    return {
        "status": "OK",
        "applicability": "APPLICABLE",
        "lambda_1": lambda_1,
        "lambda_0": lambda_0,
        "n_1": n_1,
        "n_0": n_0,
        "k_1": k_1,
        "k_0": k_0,
        "alpha_1": float(a1_frac),
        "alpha_0": float(a0_frac),
    }


def evaluate_tristate_decisions(
    records: list[dict[str, Any]],
    lambda_1: float,
    lambda_0: float,
) -> dict[str, Any]:
    """Evaluate tri-state certified decisions (4 sub-states) and selective risk metrics.

    Strictly returns 'N/A' for overall/pass/err selective risk whenever the corresponding
    accepted set is empty (never 0.0 or NaN).
    """
    if not _is_finite_number(lambda_1) or not _is_finite_number(lambda_0):
        return {"status": NOT_APPLICABLE, "reason": "NON_FINITE_THRESHOLDS"}
    if not isinstance(records, list) or len(records) == 0:
        return {"status": NOT_APPLICABLE, "reason": "EMPTY_EVAL_SET"}

    lam1 = float(lambda_1)
    lam0 = float(lambda_0)
    seen_docs: set[str] = set()
    decisions: list[dict[str, Any]] = []

    n_total = 0
    n_cert_pass = 0
    n_cert_err = 0
    n_ambig = 0
    n_empty = 0

    n_covered = 0
    n_y1 = 0
    n_y1_cov = 0
    n_y0 = 0
    n_y0_cov = 0

    err_on_cert_pass = 0
    err_on_cert_err = 0

    for rec in records:
        doc_id = rec.get("source_doc_id")
        if not _is_valid_doc_id(doc_id):
            return {"status": NOT_APPLICABLE, "reason": "INVALID_SOURCE_DOC_ID"}
        d_clean = doc_id.strip()
        if d_clean in seen_docs:
            return {"status": NOT_APPLICABLE, "reason": f"DUPLICATE_SOURCE_DOC_ID:{d_clean}"}
        seen_docs.add(d_clean)

        y = rec.get("y_true")
        if y not in (0, 1) or isinstance(y, bool):
            return {"status": NOT_APPLICABLE, "reason": f"INVALID_LABEL:{d_clean}"}
        sp = rec.get("s_pass")
        se = rec.get("s_err")
        if not _is_finite_number(sp) or not _is_finite_number(se):
            return {"status": NOT_APPLICABLE, "reason": f"NON_FINITE_SCORE:{d_clean}"}

        in_pass = float(sp) <= lam1
        in_err = float(se) <= lam0

        if in_pass and not in_err:
            state = STATE_CERTIFIED_PASS
            n_cert_pass += 1
            if y == 0:
                err_on_cert_pass += 1
        elif in_err and not in_pass:
            state = STATE_CERTIFIED_ERROR
            n_cert_err += 1
            if y == 1:
                err_on_cert_err += 1
        elif in_pass and in_err:
            state = STATE_UNRESOLVED_AMBIGUOUS
            n_ambig += 1
        else:
            state = STATE_UNRESOLVED_EMPTY
            n_empty += 1

        if y == 1:
            n_y1 += 1
            if in_pass:
                n_y1_cov += 1
                n_covered += 1
        else:
            n_y0 += 1
            if in_err:
                n_y0_cov += 1
                n_covered += 1

        n_total += 1
        decisions.append({"source_doc_id": d_clean, "y_true": y, "state": state})

    n_accepted = n_cert_pass + n_cert_err
    n_abstained = n_ambig + n_empty

    overall_sel_risk: float | str = (
        (err_on_cert_pass + err_on_cert_err) / n_accepted if n_accepted > 0 else "N/A"
    )
    pass_sel_risk: float | str = (
        err_on_cert_pass / n_cert_pass if n_cert_pass > 0 else "N/A"
    )
    err_sel_risk: float | str = (
        err_on_cert_err / n_cert_err if n_cert_err > 0 else "N/A"
    )

    return {
        "status": "OK",
        "n_total": n_total,
        "counts": {
            STATE_CERTIFIED_PASS: n_cert_pass,
            STATE_CERTIFIED_ERROR: n_cert_err,
            STATE_UNRESOLVED_AMBIGUOUS: n_ambig,
            STATE_UNRESOLVED_EMPTY: n_empty,
        },
        "acceptance_rate": n_accepted / n_total,
        "abstention_rate": n_abstained / n_total,
        "empty_rate": n_empty / n_total,
        "set_coverage": n_covered / n_total,
        "class_coverage_0": (n_y0_cov / n_y0) if n_y0 > 0 else "N/A",
        "class_coverage_1": (n_y1_cov / n_y1) if n_y1 > 0 else "N/A",
        "overall_selective_risk": overall_sel_risk,
        "pass_selective_risk": pass_sel_risk,
        "err_selective_risk": err_sel_risk,
        "decisions": decisions,
    }


def _binom_cdf_exact(n: int, r: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if r >= n else 0.0
    if r >= n:
        return 1.0
    if r < 0:
        return 0.0
    # Log-space exact binomial PMF via math.lgamma prevents int->float overflow for large n (e.g., n > 1000)
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    total = 0.0
    for j in range(r + 1):
        log_term = lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        if log_term > -745.0:
            total += math.exp(log_term)
    return min(1.0, total)


def compute_clopper_pearson_bound(
    n_y: int,
    alpha_y: float | Fraction,
    delta: float,
) -> dict[str, Any]:
    """Compute exact Clopper-Pearson binomial tail PAC upper bound u_cp for conformal miscoverage."""
    if isinstance(n_y, bool) or not isinstance(n_y, int) or n_y <= 0:
        return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "INVALID_N_Y"}
    if not _is_finite_number(alpha_y) or not (0.0 < float(alpha_y) < 1.0):
        return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "INVALID_ALPHA_Y"}
    if not _is_finite_number(delta) or not (0.0 < float(delta) < 1.0):
        return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "INVALID_DELTA"}

    a_frac = _to_exact_fraction(alpha_y)
    k_y = math.ceil(Fraction(n_y + 1, 1) * (1 - a_frac))
    if k_y > n_y:
        return {
            "status": DEGENERATE_QUANTILE,
            "applicability": NOT_APPLICABLE,
            "reason": f"DEGENERATE_QUANTILE(n_y={n_y},k_y={k_y},alpha_y={a_frac})",
            "n_y": n_y,
            "k_y": k_y,
            "alpha_y": float(a_frac),
            "delta": float(delta),
        }

    r = n_y - k_y
    d_f = float(delta)
    if r == 0:
        u_cp = 1.0 - (d_f ** (1.0 / n_y))
    else:
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if _binom_cdf_exact(n_y, r, mid) > d_f:
                lo = mid
            else:
                hi = mid
        u_cp = 0.5 * (lo + hi)

    p_hat = r / n_y
    eps_vs_emp = u_cp - p_hat
    eps_vs_target = max(0.0, u_cp - float(a_frac))
    eps_dkw = math.sqrt(math.log(1.0 / d_f) / (2.0 * n_y))

    return {
        "status": "OK",
        "applicability": "APPLICABLE",
        "n_y": n_y,
        "k_y": k_y,
        "r": r,
        "u_cp": u_cp,
        "eps_cp": eps_vs_emp,
        "eps_vs_emp": eps_vs_emp,
        "eps_vs_target": eps_vs_target,
        "eps_dkw": eps_dkw,
        "tighter_than_dkw": eps_vs_emp < eps_dkw,
        "alpha_y": float(a_frac),
        "delta": d_f,
    }


def compute_shift_reserve(
    tau: float | Fraction,
    acc: float | Fraction,
    pi_0: float | Fraction,
    pi_1: float | Fraction,
    u_0: float | Fraction,
    u_1: float | Fraction,
) -> dict[str, Any]:
    """Compute cross-lingual shift reserve rho_max = tau * acc - (pi_0 * u_0 + pi_1 * u_1)."""
    for name, val in [("tau", tau), ("acc", acc), ("pi_0", pi_0), ("pi_1", pi_1), ("u_0", u_0), ("u_1", u_1)]:
        if not _is_valid_unit_interval(val):
            return {"status": NOT_APPLICABLE, "reason": f"INVALID_{name.upper()}"}

    if abs((float(pi_0) + float(pi_1)) - 1.0) > 1e-9:
        return {"status": NOT_APPLICABLE, "reason": "PRIORS_DO_NOT_SUM_TO_ONE"}

    all_frac = all(isinstance(v, Fraction) for v in (tau, acc, pi_0, pi_1, u_0, u_1))
    if all_frac:
        rho_max: float | Fraction = tau * acc - (pi_0 * u_0 + pi_1 * u_1)
    else:
        rho_max = float(tau) * float(acc) - (float(pi_0) * float(u_0) + float(pi_1) * float(u_1))

    exhausted = rho_max <= 0
    return {
        "status": SHIFT_RESERVE_EXHAUSTED if exhausted else "OK",
        "shift_reserve_exhausted": exhausted,
        "rho_max": rho_max,
    }


def route_under_budget(
    test_records: list[dict[str, Any]],
    lambda_pass: float,
    lambda_err: float,
    budget_ratio: float,
    eta_human: float = 0.0,
) -> dict[str, Any]:
    """[HEURISTIC_BASELINE] Three-tier priority human-audit routing under budget_ratio in [0, 1].

    Retained as a heuristic baseline for side-by-side comparison against the principled
    expected-loss-reduction router `route_expected_loss_reduction` (CertiQE V2 / v3.0).

    Priority Tiers:
      - Tier 1 (UNRESOLVED_EMPTY): max(s_pass - lambda_pass, s_err - lambda_err) descending.
      - Tier 2 (UNRESOLVED_AMBIGUOUS): min(lambda_pass - s_pass, lambda_err - s_err) descending
        (asymmetric-threshold-safe minimum boundary margin; equivalent to abs(s_pass - s_err) ascending
        when lambda_pass == lambda_err and s_pass + s_err == 1).
      - Tier 3 (CERTIFIED_PASS / CERTIFIED_ERROR): Margin ascending (least confident certified first),
        where Margin = min(lambda_pass - s_pass, s_err - lambda_err) for CERTIFIED_PASS and
        min(lambda_err - s_err, s_pass - lambda_pass) for CERTIFIED_ERROR.
    Strictly returns remaining_selective_risk == 'N/A' when fully routed or when no certified items remain.
    """
    if not _is_finite_number(lambda_pass) or not _is_finite_number(lambda_err):
        return {"status": NOT_APPLICABLE, "reason": "NON_FINITE_THRESHOLDS"}
    if not _is_valid_unit_interval(budget_ratio):
        return {"status": NOT_APPLICABLE, "reason": "INVALID_BUDGET_RATIO"}
    if not _is_valid_unit_interval(eta_human):
        return {"status": NOT_APPLICABLE, "reason": "INVALID_ETA_HUMAN"}
    if not isinstance(test_records, list) or len(test_records) == 0:
        return {"status": NOT_APPLICABLE, "reason": "EMPTY_TEST_RECORDS"}

    lp = float(lambda_pass)
    le = float(lambda_err)
    seen_docs: set[str] = set()
    annotated: list[dict[str, Any]] = []

    for rec in test_records:
        doc_id = rec.get("source_doc_id")
        if not _is_valid_doc_id(doc_id):
            return {"status": NOT_APPLICABLE, "reason": "INVALID_SOURCE_DOC_ID"}
        d_clean = doc_id.strip()
        if d_clean in seen_docs:
            return {"status": NOT_APPLICABLE, "reason": f"DUPLICATE_SOURCE_DOC_ID:{d_clean}"}
        seen_docs.add(d_clean)

        y = rec.get("y_true")
        if y not in (0, 1) or isinstance(y, bool):
            return {"status": NOT_APPLICABLE, "reason": f"INVALID_LABEL:{d_clean}"}
        sp = rec.get("s_pass")
        se = rec.get("s_err")
        if not _is_finite_number(sp) or not _is_finite_number(se):
            return {"status": NOT_APPLICABLE, "reason": f"NON_FINITE_SCORE:{d_clean}"}

        sp_f, se_f = float(sp), float(se)
        in_pass = sp_f <= lp
        in_err = se_f <= le

        if not in_pass and not in_err:
            state = STATE_UNRESOLVED_EMPTY
            tier = 1
            # Descending max exceedance -> negate for ascending tuple sort
            sort_score = -max(sp_f - lp, se_f - le)
            is_cert_err = False
        elif in_pass and in_err:
            state = STATE_UNRESOLVED_AMBIGUOUS
            tier = 2
            # Descending min boundary margin inside ambiguous region -> negate for ascending sort
            sort_score = -min(lp - sp_f, le - se_f)
            is_cert_err = False
        elif in_pass and not in_err:
            state = STATE_CERTIFIED_PASS
            tier = 3
            # Ascending Margin (smallest margin routed first)
            sort_score = min(lp - sp_f, se_f - le)
            is_cert_err = (y == 0)
        else:
            state = STATE_CERTIFIED_ERROR
            tier = 3
            sort_score = min(le - se_f, sp_f - lp)
            is_cert_err = (y == 1)

        annotated.append(
            {
                "source_doc_id": d_clean,
                "y_true": y,
                "state": state,
                "tier": tier,
                "sort_key": (tier, sort_score, d_clean),
                "is_cert_err": is_cert_err,
            }
        )

    annotated.sort(key=lambda x: x["sort_key"])
    n_total = len(annotated)
    k_route = min(n_total, int(math.floor(float(budget_ratio) * n_total + 1e-12)))

    routed = annotated[:k_route]
    remaining = annotated[k_route:]

    rem_cert = [x for x in remaining if x["tier"] == 3]
    rem_cert_errors = sum(1 for x in rem_cert if x["is_cert_err"])
    rem_unresolved = len(remaining) - len(rem_cert)

    if len(remaining) == 0 or len(rem_cert) == 0:
        rem_sel_risk: float | str = "N/A"
    else:
        rem_sel_risk = rem_cert_errors / len(rem_cert)

    expected_system_err = (k_route * float(eta_human) + rem_cert_errors) / n_total

    return {
        "status": "OK",
        "n_total": n_total,
        "n_routed": k_route,
        "n_remaining": len(remaining),
        "actual_budget_ratio": k_route / n_total,
        "remaining_certified_count": len(rem_cert),
        "remaining_unresolved_count": rem_unresolved,
        "remaining_selective_risk": rem_sel_risk,
        "expected_system_error_on_resolved": expected_system_err,
        "routed_doc_ids": [x["source_doc_id"] for x in routed],
        "remaining_doc_ids": [x["source_doc_id"] for x in remaining],
        "ordered_doc_ids": [x["source_doc_id"] for x in annotated],
    }


def compute_unlabeled_shift_lower_bound(
    cal_scores: list[float | int | Fraction],
    test_scores: list[float | int | Fraction],
    num_bins: int = 10,
    delta: float = 0.05,
) -> dict[str, Any]:
    """Interface 5 (T-S3a): Unlabeled binned TV shift lower bound (stdlib-only).

    - Scores must be finite and in [0.0, 1.0].
    - num_bins must be an integer in [2, 20] (default 10).
    - Binning rule: s == 1.0 -> K - 1, else int(math.floor(s * K)).
    - tv_empirical = Fraction(1, 2) * sum(|c_b / n_cal - t_b / n_test|).
    - penalty = sqrt((K*ln(2) + ln(2/delta)) / (2*n_cal)) + sqrt((K*ln(2) + ln(2/delta)) / (2*n_test)).
    - rho_marginal_lb = max(0.0, float(tv_empirical) - penalty).
    """
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or not (2 <= num_bins <= 20):
        return {"status": NOT_APPLICABLE, "reason": "INVALID_NUM_BINS"}
    if not _is_finite_number(delta) or not (0.0 < float(delta) < 1.0):
        return {"status": NOT_APPLICABLE, "reason": "INVALID_DELTA"}
    if not isinstance(cal_scores, (list, tuple)) or len(cal_scores) == 0:
        return {"status": NOT_APPLICABLE, "reason": "EMPTY_CAL_SCORES"}
    if not isinstance(test_scores, (list, tuple)) or len(test_scores) == 0:
        return {"status": NOT_APPLICABLE, "reason": "EMPTY_TEST_SCORES"}

    cal_counts = [0] * num_bins
    for s in cal_scores:
        if not _is_valid_unit_interval(s):
            return {"status": NOT_APPLICABLE, "reason": "INVALID_CAL_SCORE"}
        sf = float(s)
        b = (num_bins - 1) if sf == 1.0 else int(math.floor(sf * num_bins))
        cal_counts[b] += 1

    test_counts = [0] * num_bins
    for s in test_scores:
        if not _is_valid_unit_interval(s):
            return {"status": NOT_APPLICABLE, "reason": "INVALID_TEST_SCORE"}
        sf = float(s)
        b = (num_bins - 1) if sf == 1.0 else int(math.floor(sf * num_bins))
        test_counts[b] += 1

    n_cal = len(cal_scores)
    n_test = len(test_scores)
    tv_emp = Fraction(1, 2) * sum(
        abs(Fraction(cal_counts[b], n_cal) - Fraction(test_counts[b], n_test))
        for b in range(num_bins)
    )

    d_f = float(delta)
    num_term = num_bins * math.log(2.0) + math.log(2.0 / d_f)
    penalty = math.sqrt(num_term / (2.0 * n_cal)) + math.sqrt(num_term / (2.0 * n_test))
    rho_lb = max(0.0, float(tv_emp) - penalty)

    return {
        "status": "OK",
        "num_bins": num_bins,
        "delta": d_f,
        "n_cal": n_cal,
        "n_test": n_test,
        "cal_bin_counts": cal_counts,
        "test_bin_counts": test_counts,
        "tv_empirical_frac": str(tv_emp),
        "tv_empirical": float(tv_emp),
        "penalty": penalty,
        "rho_marginal_lb": rho_lb,
    }


def _clopper_pearson_upper_binom(n: int, k: int, delta: float) -> float:
    """Exact one-sided Clopper-Pearson upper bound U solving P(Bin(n, U) <= k) = delta."""
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (delta ** (1.0 / n))
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _binom_cdf_exact(n, k, mid) > delta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _clopper_pearson_lower_binom(n: int, k: int, delta: float) -> float:
    """Exact one-sided Clopper-Pearson lower bound L solving P(Bin(n, L) >= k) = delta.

    By binomial symmetry: P(Bin(n, L) >= k) = P(Bin(n, 1 - L) <= n - k),
    hence L_delta(k, n) = 1 - U_delta(n - k, n).
    """
    if k <= 0:
        return 0.0
    if k >= n:
        return delta ** (1.0 / n)
    return 1.0 - _clopper_pearson_upper_binom(n, n - k, delta)


def calibrate_direct_selective_risk(
    cal_records: list[dict[str, Any]],
    threshold_grid: list[float],
    target_risk: float,
    delta: float,
    method: str = "bonferroni",
) -> dict[str, Any]:
    """CertiQE V2 (v3.0): Direct selective risk calibration over a candidate threshold grid.

    For each threshold t in threshold_grid, accepts documents with risk_score S(D) <= t
    (supports record key 'risk_score' or 's_pass'). Counts accepted docs n_A and false
    acceptances k_E (y_true == 0 among accepted). Uses exact Clopper-Pearson upper bound
    with Bonferroni correction (delta_adj = delta / len(threshold_grid)) to select the
    threshold t* satisfying U_delta(k_E, n_A) <= target_risk that maximizes acceptance rate.
    Returns NO_CERTIFIABLE_THRESHOLD if no threshold in the grid is certifiably safe.
    """
    if method != "bonferroni":
        return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "UNSUPPORTED_METHOD"}
    if not _is_finite_number(target_risk) or not (0.0 < float(target_risk) < 1.0):
        return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "INVALID_TARGET_RISK"}
    if not _is_finite_number(delta) or not (0.0 < float(delta) < 1.0):
        return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "INVALID_DELTA"}
    if not isinstance(threshold_grid, (list, tuple)) or len(threshold_grid) == 0:
        return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "EMPTY_THRESHOLD_GRID"}
    if not isinstance(cal_records, list) or len(cal_records) == 0:
        return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "EMPTY_CAL_RECORDS"}

    for t in threshold_grid:
        if not _is_finite_number(t):
            return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "NON_FINITE_THRESHOLD"}

    seen_docs: set[str] = set()
    parsed: list[tuple[float, int]] = []
    for rec in cal_records:
        doc_id = rec.get("source_doc_id")
        if not _is_valid_doc_id(doc_id):
            return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": "INVALID_SOURCE_DOC_ID"}
        d_clean = doc_id.strip()
        if d_clean in seen_docs:
            return {
                "status": NOT_APPLICABLE,
                "applicability": NOT_APPLICABLE,
                "reason": f"DUPLICATE_SOURCE_DOC_ID:{d_clean}",
            }
        seen_docs.add(d_clean)

        y = rec.get("y_true")
        if y not in (0, 1) or isinstance(y, bool):
            return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": f"INVALID_LABEL:{d_clean}"}
        score = rec.get("risk_score", rec.get("s_pass"))
        if not _is_finite_number(score):
            return {"status": NOT_APPLICABLE, "applicability": NOT_APPLICABLE, "reason": f"NON_FINITE_SCORE:{d_clean}"}
        parsed.append((float(score), int(y)))

    n_cal = len(parsed)
    m_grid = len(threshold_grid)
    delta_adj = float(delta) / m_grid
    tau_f = float(target_risk)

    grid_diagnostics: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    for t_raw in threshold_grid:
        t = float(t_raw)
        n_accept = sum(1 for s, _ in parsed if s <= t)
        k_err = sum(1 for s, y in parsed if s <= t and y == 0)
        if n_accept == 0:
            u_bound: float | str = "N/A"
            is_safe = False
        else:
            u_bound = _clopper_pearson_upper_binom(n_accept, k_err, delta_adj)
            is_safe = u_bound <= tau_f

        entry = {
            "threshold": t,
            "n_accept": n_accept,
            "n_error_accept": k_err,
            "acceptance_rate": n_accept / n_cal,
            "empirical_selective_risk": (k_err / n_accept) if n_accept > 0 else "N/A",
            "u_delta": u_bound,
            "is_safe": is_safe,
        }
        grid_diagnostics.append(entry)

        if is_safe:
            if best is None:
                best = entry
            else:
                # Maximize acceptance_rate, tie-break by lower u_delta then smaller threshold
                if (
                    entry["acceptance_rate"] > best["acceptance_rate"]
                    or (
                        entry["acceptance_rate"] == best["acceptance_rate"]
                        and (entry["u_delta"], entry["threshold"]) < (best["u_delta"], best["threshold"])
                    )
                ):
                    best = entry

    if best is None:
        return {
            "status": NO_CERTIFIABLE_THRESHOLD,
            "applicability": NOT_APPLICABLE,
            "method": method,
            "n_cal": n_cal,
            "grid_size": m_grid,
            "delta": float(delta),
            "delta_adjusted": delta_adj,
            "target_risk": tau_f,
            "selected_threshold": None,
            "grid_diagnostics": grid_diagnostics,
        }

    return {
        "status": "OK",
        "applicability": "APPLICABLE",
        "method": method,
        "n_cal": n_cal,
        "grid_size": m_grid,
        "delta": float(delta),
        "delta_adjusted": delta_adj,
        "target_risk": tau_f,
        "selected_threshold": best["threshold"],
        "n_accept": best["n_accept"],
        "n_error_accept": best["n_error_accept"],
        "acceptance_rate": best["acceptance_rate"],
        "empirical_selective_risk": best["empirical_selective_risk"],
        "u_delta": best["u_delta"],
        "grid_diagnostics": grid_diagnostics,
    }


def compute_joint_tv_contrast_reserve(
    n_cal: int,
    n_accept: int,
    n_error_accept: int,
    tau: float,
    delta: float,
) -> dict[str, Any]:
    """CertiQE V2 (v3.0): Joint TV contrast reserve for g_tau(Z) = 1_E(Z) - tau * 1_A(Z).

    - Point estimate: rho_max = tau * (n_accept / n_cal) - (n_error_accept / n_cal).
    - Finite-sample conservative reserve (union bound delta/2 each):
      hat_rho_max = tau * L_{delta/2}(n_accept, n_cal) - U_{delta/2}(n_error_accept, n_cal).
    """
    for name, val in [("n_cal", n_cal), ("n_accept", n_accept), ("n_error_accept", n_error_accept)]:
        if isinstance(val, bool) or not isinstance(val, int):
            return {"status": NOT_APPLICABLE, "reason": f"INVALID_{name.upper()}"}
    if n_cal <= 0 or n_accept < 0 or n_accept > n_cal or n_error_accept < 0 or n_error_accept > n_accept:
        return {"status": NOT_APPLICABLE, "reason": "INVALID_COUNTS_DOMAIN"}
    if not _is_finite_number(tau) or not (0.0 < float(tau) <= 1.0):
        return {"status": NOT_APPLICABLE, "reason": "INVALID_TAU"}
    if not _is_finite_number(delta) or not (0.0 < float(delta) < 1.0):
        return {"status": NOT_APPLICABLE, "reason": "INVALID_DELTA"}

    tau_f = float(tau)
    d_half = float(delta) / 2.0

    b_hat = n_accept / n_cal
    a_hat = n_error_accept / n_cal
    rho_max_point = tau_f * b_hat - a_hat

    l_b = _clopper_pearson_lower_binom(n_cal, n_accept, d_half)
    u_a = _clopper_pearson_upper_binom(n_cal, n_error_accept, d_half)
    hat_rho_max = tau_f * l_b - u_a

    exhausted = hat_rho_max <= 0.0
    return {
        "status": SHIFT_RESERVE_EXHAUSTED if exhausted else "OK",
        "shift_reserve_exhausted": exhausted,
        "n_cal": n_cal,
        "n_accept": n_accept,
        "n_error_accept": n_error_accept,
        "tau": tau_f,
        "delta": float(delta),
        "b_hat": b_hat,
        "a_hat": a_hat,
        "rho_max": rho_max_point,
        "l_delta2_b": l_b,
        "u_delta2_a": u_a,
        "hat_rho_max": hat_rho_max,
    }


def route_expected_loss_reduction(
    records: list[dict[str, Any]],
    budget_ratio: float,
    eta_human: float = 0.0,
) -> dict[str, Any]:
    """CertiQE V2 (v3.1): Principled routing by expected audit gain per unit cost
    Delta(D) / cost(D) = (r_auto(D) - eta_human) / cost(D).

    - Optional record field 'cost' defaults to 1.0 (must be finite and strictly > 0).
    - Sorts eligible documents (Delta(D) > 0) by Delta(D) / cost(D) descending and strictly
      skips saturated items where r_auto(D) <= eta_human.
    - Reports `saturated_by_eta_human` flag and remaining selective risk ('N/A' if n_remaining == 0).
    """
    if not _is_valid_unit_interval(budget_ratio):
        return {"status": NOT_APPLICABLE, "reason": "INVALID_BUDGET_RATIO"}
    if not _is_valid_unit_interval(eta_human):
        return {"status": NOT_APPLICABLE, "reason": "INVALID_ETA_HUMAN"}
    if not isinstance(records, list) or len(records) == 0:
        return {"status": NOT_APPLICABLE, "reason": "EMPTY_RECORDS"}

    eta_f = float(eta_human)
    seen_docs: set[str] = set()
    parsed: list[dict[str, Any]] = []

    for rec in records:
        doc_id = rec.get("source_doc_id")
        if not _is_valid_doc_id(doc_id):
            return {"status": NOT_APPLICABLE, "reason": "INVALID_SOURCE_DOC_ID"}
        d_clean = doc_id.strip()
        if d_clean in seen_docs:
            return {"status": NOT_APPLICABLE, "reason": f"DUPLICATE_SOURCE_DOC_ID:{d_clean}"}
        seen_docs.add(d_clean)

        r_auto = rec.get("r_auto")
        if not _is_valid_unit_interval(r_auto):
            return {"status": NOT_APPLICABLE, "reason": f"INVALID_R_AUTO:{d_clean}"}

        cost_raw = rec.get("cost", 1.0)
        if not _is_finite_number(cost_raw) or float(cost_raw) <= 0.0:
            return {"status": NOT_APPLICABLE, "reason": f"INVALID_COST:{d_clean}"}

        y_true = rec.get("y_true", None)
        if y_true is not None and (y_true not in (0, 1) or isinstance(y_true, bool)):
            return {"status": NOT_APPLICABLE, "reason": f"INVALID_LABEL:{d_clean}"}

        r_f = float(r_auto)
        c_f = float(cost_raw)
        gain = r_f - eta_f
        parsed.append(
            {
                "source_doc_id": d_clean,
                "r_auto": r_f,
                "cost": c_f,
                "gain": gain,
                "gain_per_cost": gain / c_f,
                "y_true": y_true,
            }
        )

    n_total = len(parsed)
    total_cost = sum(x["cost"] for x in parsed)
    cost_budget = float(budget_ratio) * total_cost + 1e-12

    eligible = [x for x in parsed if x["gain"] > 0.0]
    saturated = [x for x in parsed if x["gain"] <= 0.0]

    # Sort eligible by gain/cost descending, tie-break by gain descending then source_doc_id ascending
    eligible.sort(key=lambda x: (-x["gain_per_cost"], -x["gain"], x["source_doc_id"]))
    saturated.sort(key=lambda x: (-x["gain"], x["source_doc_id"]))

    routed: list[dict[str, Any]] = []
    unrouted_eligible: list[dict[str, Any]] = []
    used_cost = 0.0
    for item in eligible:
        if used_cost + item["cost"] <= cost_budget:
            routed.append(item)
            used_cost += item["cost"]
        else:
            unrouted_eligible.append(item)

    k_routed = len(routed)
    remaining = unrouted_eligible + saturated

    exp_loss_before = sum(x["r_auto"] for x in parsed) / n_total
    exp_loss_after = (k_routed * eta_f + sum(x["r_auto"] for x in remaining)) / n_total
    exp_loss_reduction = exp_loss_before - exp_loss_after

    all_labeled = all(x["y_true"] is not None for x in parsed)
    if len(remaining) == 0:
        rem_sel_risk: float | str = "N/A"
    elif all_labeled:
        rem_errors = sum(1 for x in remaining if x["y_true"] == 0)
        rem_sel_risk = rem_errors / len(remaining)
    else:
        rem_sel_risk = "N/A"

    return {
        "status": "OK",
        "n_total": n_total,
        "total_cost": total_cost,
        "used_cost": used_cost,
        "cost_budget_ratio_used": used_cost / total_cost,
        "n_eligible": len(eligible),
        "n_routed": k_routed,
        "n_remaining": len(remaining),
        "skipped_saturated_count": len(saturated),
        "saturated_by_eta_human": len(saturated) > 0,
        "actual_budget_ratio": k_routed / n_total,
        "expected_loss_before": exp_loss_before,
        "expected_loss_after": exp_loss_after,
        "expected_loss_reduction": exp_loss_reduction,
        "remaining_selective_risk": rem_sel_risk,
        "routed_doc_ids": [x["source_doc_id"] for x in routed],
        "remaining_doc_ids": [x["source_doc_id"] for x in remaining],
    }
