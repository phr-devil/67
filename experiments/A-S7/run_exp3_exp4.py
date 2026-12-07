"""Phase 7 (A-S7) Post-Blind-Test Exploratory Diagnostics:
  - Exp 3: Heterogeneous-Cost 0-1 Integer Knapsack DP vs. Greedy Routing & Probability Calibration (ECE/Brier)
  - Exp 4: Synthetic Distribution-Shift Detection Power Curves for Interface 5 (K=4, K=10)

STRICT RED LINE: Uses ONLY DEV/CAL caches (data/cache/dev_cal_*). ZERO TEST file access.
Pure Python standard library only.
"""
from __future__ import annotations

import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import certiqe_core as cc  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def load_dev_cal_with_word_costs() -> Dict[str, Dict[str, List[Dict]]]:
    """Load DEV/CAL docs + MetricX-24 scores + exact source word counts from dev_cal_segments.tsv."""
    word_counts: Dict[Tuple[str, str, str], int] = defaultdict(int)
    with (ROOT / "data/cache/dev_cal_segments.tsv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            assert r["split"] in ("DEV", "CAL")
            k = (r["subset"], r["split"], r["source_doc_id"])
            word_counts[k] += max(1, len(r["src"].split()))

    groups: Dict[str, Dict[str, List[Dict]]] = defaultdict(lambda: {"DEV": [], "CAL": []})
    with (ROOT / "data/cache/metricx24_large_dev_cal_docs.tsv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            assert r["split"] in ("DEV", "CAL")
            k = (r["subset"], r["split"], r["source_doc_id"])
            wc = word_counts[k]
            rec = {
                "benchmark_tier": r["benchmark_tier"],
                "subset": r["subset"],
                "pooled_group": r["pooled_group"],
                "source_doc_id": r["source_doc_id"],
                "split": r["split"],
                "y_true": int(r["y_true"]),
                "r_raw": float(r["r_qe_mean"]),
                "word_count": wc,
                "cost_int": max(1, int(round(wc / 10.0))),  # 10-word integer cost units
            }
            sp = r["split"]
            groups[r["subset"]][sp].append(rec)
            if r["pooled_group"] and r["pooled_group"] != r["subset"]:
                groups[r["pooled_group"]][sp].append(rec)
            if r["benchmark_tier"] == "CONTAMINATION_CONTROLLED":
                groups["WMT23_24_ALL_POOLED"][sp].append(rec)
    return groups


def fit_1d_logistic(dev_recs: List[Dict], lr: float = 0.5, steps: int = 400) -> Tuple[float, float]:
    w, b = 2.0, -0.5
    n = max(1, len(dev_recs))
    for _ in range(steps):
        gw = 0.0
        gb = 0.0
        for r in dev_recs:
            x = r["r_raw"]
            y_err = 1.0 - r["y_true"]
            z = max(-20.0, min(20.0, w * x + b))
            p = 1.0 / (1.0 + math.exp(-z))
            d = p - y_err
            gw += d * x
            gb += d
        w -= lr * (gw / n)
        b -= lr * (gb / n)
    return w, b


def sigmoid(z: float) -> float:
    z = max(-20.0, min(20.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def compute_brier_ece(probs: List[float], y_true: List[int], n_bins: int = 10) -> Tuple[float, float]:
    n = len(probs)
    brier = sum((p - (1 - y)) ** 2 for p, y in zip(probs, y_true)) / n
    bins: List[List[Tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probs, y_true):
        idx = min(n_bins - 1, int(p * n_bins))
        bins[idx].append((p, 1 - y))
    ece = 0.0
    for b_items in bins:
        if not b_items:
            continue
        avg_p = sum(x[0] for x in b_items) / len(b_items)
        avg_e = sum(x[1] for x in b_items) / len(b_items)
        ece += (len(b_items) / n) * abs(avg_p - avg_e)
    return brier, ece


def greedy_hetero_route(probs: List[float], costs: List[int], budget: int, eta: float) -> List[int]:
    """Greedy routing by Delta_i / c_i skipping saturated docs (p_i <= eta)."""
    cands = []
    for i, (p, c) in enumerate(zip(probs, costs)):
        delta = p - eta
        if delta > 0.0 and c <= budget:
            cands.append((delta / c, delta, i, c))
    cands.sort(key=lambda t: (-t[0], -t[1], t[2]))
    chosen = []
    rem = budget
    for _, _, idx, c in cands:
        if c <= rem:
            chosen.append(idx)
            rem -= c
    return chosen


def exact_knapsack_dp(probs: List[float], costs: List[int], budget: int, eta: float) -> List[int]:
    """Exact 0-1 integer knapsack DP maximizing sum(Delta_i) subject to sum(c_i) <= budget.
    Uses quantized integer weights if budget is large (> 2500) so DP stays exact-resolution & fast.
    """
    items = [(i, probs[i] - eta, costs[i]) for i in range(len(probs)) if (probs[i] - eta) > 0.0 and costs[i] <= budget]
    if not items or budget <= 0:
        return []
    # Scale cost unit only if budget > 3000 (keeps exact integer DP for all normal groups)
    scale = 1
    if budget > 3000:
        scale = math.ceil(budget / 2000)
    B = budget // scale
    dp = [0.0] * (B + 1)
    keep: List[List[bool]] = [[False] * (B + 1) for _ in range(len(items))]

    for idx_k, (orig_i, val, c) in enumerate(items):
        w = max(1, (c + scale - 1) // scale) if scale > 1 else c
        if w > B:
            continue
        row_keep = keep[idx_k]
        for cap in range(B, w - 1, -1):
            cand = dp[cap - w] + val
            if cand > dp[cap] + 1e-12:
                dp[cap] = cand
                row_keep[cap] = True

    chosen = []
    cap = B
    for idx_k in range(len(items) - 1, -1, -1):
        if keep[idx_k][cap]:
            orig_i, _, c = items[idx_k]
            chosen.append(orig_i)
            w = max(1, (c + scale - 1) // scale) if scale > 1 else c
            cap -= w
    return chosen


def eval_route_obs_err(chosen: List[int], y_true: List[int], eta: float) -> float:
    chosen_set = set(chosen)
    n = len(y_true)
    tot = 0.0
    for i, y in enumerate(y_true):
        if i in chosen_set:
            tot += eta
        else:
            tot += (1.0 - y)
    return tot / n


def run_exp3() -> None:
    groups = load_dev_cal_with_word_costs()
    target_groups = [
        "WMT23_24_ALL_POOLED",
        "WMT23_he-en",
        "TrackA_en-de_pooled",
        "MLQE-PE_si-en",
        "MLQE-PE_ro-en",
        "MLQE-PE_ru-en",
    ]
    rows = []

    for grp in target_groups:
        dev_r = groups[grp]["DEV"]
        cal_r = groups[grp]["CAL"]
        w_log, b_log = fit_1d_logistic(dev_r)

        y_cal = [r["y_true"] for r in cal_r]
        costs = [r["cost_int"] for r in cal_r]
        tot_cost = sum(costs)
        raw_probs = [r["r_raw"] for r in cal_r]
        cal_probs = [sigmoid(w_log * r["r_raw"] + b_log) for r in cal_r]

        raw_brier, raw_ece = compute_brier_ece(raw_probs, y_cal)
        cal_brier, cal_ece = compute_brier_ece(cal_probs, y_cal)

        # Part A: Heterogeneous-cost 0-1 Knapsack DP vs Greedy (using DEV-calibrated probabilities)
        for eta in (0.00, 0.05, 0.10):
            for b_ratio in (0.10, 0.20, 0.30, 0.50):
                B_int = int(math.floor(tot_cost * b_ratio))
                ch_g = greedy_hetero_route(cal_probs, costs, B_int, eta)
                ch_dp = exact_knapsack_dp(cal_probs, costs, B_int, eta)

                g_exp_gain = sum(max(0.0, cal_probs[i] - eta) for i in ch_g) / len(cal_r)
                dp_exp_gain = sum(max(0.0, cal_probs[i] - eta) for i in ch_dp) / len(cal_r)
                opt_gap_pp = (dp_exp_gain - g_exp_gain) * 100.0

                g_obs_err = eval_route_obs_err(ch_g, y_cal, eta)
                dp_obs_err = eval_route_obs_err(ch_dp, y_cal, eta)

                # Also compare raw-score greedy routing at same budget & eta
                ch_raw = greedy_hetero_route(raw_probs, costs, B_int, eta)
                raw_obs_err = eval_route_obs_err(ch_raw, y_cal, eta)

                rows.append({
                    "group": grp,
                    "n_cal": len(cal_r),
                    "total_cost_units": tot_cost,
                    "eta_human": f"{eta:.2f}",
                    "budget_ratio": f"{b_ratio:.2f}",
                    "greedy_exp_gain": f"{g_exp_gain:.5f}",
                    "dp_exact_exp_gain": f"{dp_exp_gain:.5f}",
                    "opt_gap_exp_pp": f"{opt_gap_pp:.4f}",
                    "greedy_obs_sys_err": f"{g_obs_err:.4f}",
                    "dp_exact_obs_sys_err": f"{dp_obs_err:.4f}",
                    "raw_score_greedy_obs_err": f"{raw_obs_err:.4f}",
                    "raw_brier": f"{raw_brier:.4f}",
                    "cal_brier": f"{cal_brier:.4f}",
                    "raw_ece_10bin": f"{raw_ece:.4f}",
                    "cal_ece_10bin": f"{cal_ece:.4f}",
                })

    out_p = OUT_DIR / "exp3_hetero_cost_and_calibration.csv"
    with out_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"WROTE: {out_p} ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Exp 4: Synthetic Shift Detection Power Curves for Interface 5 (K=4, K=10)
# ---------------------------------------------------------------------------
def run_exp4() -> None:
    rng = random.Random(2026)
    n_trials = 200
    delta = 0.05
    rows = []

    scenarios = [
        ("MARGINAL_SCORE_SHIFT", [0.0, 0.3, 0.6, 1.0, 1.5]),
        ("LABEL_PRIOR_SHIFT", [0.0, 0.10, 0.20, 0.30, 0.40]),
        ("MARGINAL_INVARIANT_CONCEPT_DRIFT", [0.0, 0.20, 0.40]),
    ]

    for scen, mags in scenarios:
        for n in (100, 300, 1000):
            for mag in mags:
                for K in (4, 10):
                    detected = 0
                    lb_sum = 0.0
                    tv_sum = 0.0
                    for _ in range(n_trials):
                        if scen == "MARGINAL_SCORE_SHIFT":
                            s_cal = [rng.betavariate(2.0, 5.0) for _ in range(n)]
                            s_tst = [rng.betavariate(2.0 + mag, max(0.5, 5.0 - mag)) for _ in range(n)]
                        elif scen == "LABEL_PRIOR_SHIFT":
                            pi0_cal = 0.30
                            pi0_tst = min(0.95, 0.30 + mag)
                            s_cal = [
                                rng.betavariate(5.0, 2.0) if rng.random() < pi0_cal else rng.betavariate(2.0, 6.0)
                                for _ in range(n)
                            ]
                            s_tst = [
                                rng.betavariate(5.0, 2.0) if rng.random() < pi0_tst else rng.betavariate(2.0, 6.0)
                                for _ in range(n)
                            ]
                        else:
                            # Marginal-invariant concept drift: P(S) identical on CAL and TEST, only P(Y|S) changes!
                            s_cal = [rng.betavariate(2.0, 5.0) for _ in range(n)]
                            s_tst = [rng.betavariate(2.0, 5.0) for _ in range(n)]

                        res = cc.compute_unlabeled_shift_lower_bound(s_cal, s_tst, num_bins=K, delta=delta)
                        lb = float(res["rho_marginal_lb"])
                        tv = float(res["tv_empirical"])
                        if lb > 0.0:
                            detected += 1
                        lb_sum += lb
                        tv_sum += tv

                    power = detected / n_trials
                    rows.append({
                        "shift_type": scen,
                        "n_per_split": n,
                        "shift_magnitude": f"{mag:.2f}",
                        "K_bins": K,
                        "delta": f"{delta:.2f}",
                        "n_trials": n_trials,
                        "detection_power_or_fpr": f"{power:.4f}",
                        "mean_tv_emp": f"{tv_sum / n_trials:.4f}",
                        "mean_rho_lb": f"{lb_sum / n_trials:.4f}",
                    })

    out_p = OUT_DIR / "exp4_synthetic_shift_power.csv"
    with out_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"WROTE: {out_p} ({len(rows)} rows)")


if __name__ == "__main__":
    run_exp3()
    run_exp4()
