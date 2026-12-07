"""Phase 7 (A-S7) Post-Blind-Test Exploratory Diagnostics:
  - Exp 1: WMT23/24 & MLQE-PE Zero-Coverage Feasibility Frontier (Oracle vs. Actual QE)
  - Exp 2: Heterogeneous Evidence (W1-W4) Fine-Grained Ablation & 5-Fold DEV CV (F2 vs. F3)

STRICT RED LINE: Uses ONLY DEV/CAL caches (data/cache/dev_cal_*). ZERO TEST file access.
Pure Python standard library only.
"""
from __future__ import annotations

import csv
import functools
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import certiqe_core as cc  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def load_dev_cal_joined() -> List[Dict]:
    """Load and join DEV/CAL docs, MetricX-24, COMET-QE, and W3/W4 features."""
    def read_tsv(p: Path) -> List[Dict[str, str]]:
        with p.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    docs = read_tsv(ROOT / "data/cache/dev_cal_docs.tsv")
    mx = read_tsv(ROOT / "data/cache/metricx24_large_dev_cal_docs.tsv")
    cq = read_tsv(ROOT / "data/cache/wmt20_comet_qe_dev_cal_docs.tsv")
    w34 = read_tsv(ROOT / "data/cache/dev_cal_w3_w4_features.tsv")

    def key(r: Dict[str, str]) -> Tuple[str, str, str]:
        return (r["subset"], r["split"], r["source_doc_id"])

    mx_map = {key(r): r for r in mx}
    cq_map = {key(r): r for r in cq}
    w34_map = {key(r): r for r in w34}

    joined = []
    for d in docs:
        assert d["split"] in ("DEV", "CAL")
        k = key(d)
        m = mx_map[k]
        c = cq_map[k]
        w = w34_map[k]
        joined.append({
            "track": d["track"],
            "benchmark_tier": d["benchmark_tier"],
            "subset": d["subset"],
            "pooled_group": d["pooled_group"],
            "lp": d["lp"],
            "source_doc_id": d["source_doc_id"],
            "split": d["split"],
            "num_segs": int(d["num_segs"]),
            "y_true": int(d["y_true"]),
            "w1_mx": float(m["r_qe_mean"]),
            "w1_cq": float(c["r_qe_mean"]),
            "w2_mx_max": float(m["r_qe_max"]),
            "w2_tail": float(w["w2_tail_frac"]),
            "w3_score": float(w["w3_score"]),
            "w4_mask": int(w["w4_mask"]),
            "w4_score": float(w["w4_score"]),
        })
    return joined


def group_records(joined: List[Dict]) -> Dict[str, Dict[str, List[Dict]]]:
    groups: Dict[str, Dict[str, List[Dict]]] = defaultdict(lambda: {"DEV": [], "CAL": []})
    for r in joined:
        sp = r["split"]
        groups[r["subset"]][sp].append(r)
        if r["pooled_group"] and r["pooled_group"] != r["subset"]:
            groups[r["pooled_group"]][sp].append(r)
        if r["benchmark_tier"] == "CONTAMINATION_CONTROLLED":
            groups["WMT23_24_ALL_POOLED"][sp].append(r)
    return groups


@functools.lru_cache(maxsize=None)
def cp_upper(n_a: int, k_a: int, delta_eff: float) -> float:
    return cc._clopper_pearson_upper_binom(n_a, k_a, delta_eff)


def is_certifiable(n_a: int, k_a: int, tau: float, delta_eff: float) -> bool:
    if n_a <= 0 or (k_a / n_a) >= tau:
        return False
    return cp_upper(n_a, k_a, delta_eff) <= tau


def oracle_cert_cov(n_cal: int, n_pass: int, tau: float, delta: float, M: int) -> Tuple[float, int, int]:
    """Maximum certifiable coverage under Oracle Perfect Ranking (all n_pass Pass docs ranked first).
    Uses exact binary search over k_a >= 0 (after verifying n_a = n_pass with k_a = 0).
    """
    delta_eff = delta / M
    if n_pass <= 0 or n_cal <= 0:
        return 0.0, 0, 0
    # First check if even all n_pass clean docs (k_a = 0) can be certified
    if cp_upper(n_pass, 0, delta_eff) > tau:
        return 0.0, 0, 0
    # Binary search on extra errors k_a in [0, n_cal - n_pass]
    lo, hi = 0, n_cal - n_pass
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cp_upper(n_pass + mid, mid, delta_eff) <= tau:
            lo = mid
        else:
            hi = mid - 1
    best_n_a = n_pass + lo
    return best_n_a / n_cal, best_n_a, lo


def actual_cert_cov(
    dev_recs: List[Dict],
    cal_recs: List[Dict],
    score_fn,
    tau: float,
    delta: float,
    M: int,
) -> float:
    """Evaluate Direct PAC coverage on CAL using either M=1 (DEV pre-selected) or M=19 grid."""
    grid = [0.05 * i for i in range(1, 20)]
    if M == 1:
        # Pre-select single threshold on DEV maximizing certified coverage (or empirical risk <= 0.8*tau fallback)
        best_lam = grid[0]
        best_cov = -1.0
        for lam in grid:
            acc = [r for r in dev_recs if score_fn(r) <= lam]
            n_a = len(acc)
            k_a = sum(1 for r in acc if r["y_true"] == 0)
            if is_certifiable(n_a, k_a, tau, delta):
                cov = n_a / len(dev_recs)
                if cov > best_cov:
                    best_cov = cov
                    best_lam = lam
        if best_cov < 0:
            # Fallback: largest lam with empirical dev fp <= 0.75 * tau
            for lam in grid:
                acc = [r for r in dev_recs if score_fn(r) <= lam]
                if len(acc) > 0:
                    fp = sum(1 for r in acc if r["y_true"] == 0) / len(acc)
                    if fp <= 0.75 * tau:
                        best_lam = lam
        cands = [best_lam]
    else:
        cands = grid

    delta_eff = delta / len(cands)
    best_cal_cov = 0.0
    for lam in cands:
        acc = [r for r in cal_recs if score_fn(r) <= lam]
        n_a = len(acc)
        k_a = sum(1 for r in acc if r["y_true"] == 0)
        if n_a > 0 and cp_upper(n_a, k_a, delta_eff) <= tau:
            cov = n_a / len(cal_recs)
            if cov > best_cal_cov:
                best_cal_cov = cov
    return best_cal_cov


def compute_auroc(scores: List[float], y_true: List[int]) -> float:
    """AUROC where lower score = Pass (y=1), higher score = Error (y=0)."""
    passes = [s for s, y in zip(scores, y_true) if y == 1]
    errs = [s for s, y in zip(scores, y_true) if y == 0]
    if not passes or not errs:
        return 0.5
    conc = 0.0
    for sp in passes:
        for se in errs:
            if sp < se:
                conc += 1.0
            elif sp == se:
                conc += 0.5
    return conc / (len(passes) * len(errs))


def compute_aurc(scores: List[float], y_true: List[int]) -> float:
    """Area Under Risk-Coverage curve (lower is better), sorting ascending by risk score."""
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0])
    n = len(pairs)
    if n == 0:
        return 0.0
    cum_err = 0
    total_risk = 0.0
    for i, (_, y) in enumerate(pairs, start=1):
        if y == 0:
            cum_err += 1
        total_risk += cum_err / i
    return total_risk / n


def compute_brier(scores: List[float], y_true: List[int]) -> float:
    """Brier score comparing risk score s in [0,1] against error indicator e = 1 - y."""
    if not scores:
        return 0.0
    return sum((s - (1 - y)) ** 2 for s, y in zip(scores, y_true)) / len(scores)


def compute_tail_fp(scores: List[float], y_true: List[int], frac: float = 0.20) -> float:
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0])
    k = max(1, int(round(len(pairs) * frac)))
    top = pairs[:k]
    return sum(1 for _, y in top if y == 0) / len(top)


# ---------------------------------------------------------------------------
# Exp 1: Zero-Coverage Feasibility Frontier
# ---------------------------------------------------------------------------
def run_exp1(groups: Dict[str, Dict[str, List[Dict]]]) -> None:
    target_groups = [
        "WMT23_24_ALL_POOLED",
        "WMT23_en-de",
        "WMT23_zh-en",
        "WMT23_he-en",
        "WMT24_en-de",
        "WMT24_en-es",
        "WMT24_ja-zh",
        "TrackA_en-de_pooled",
        "TrackA_zh-en_pooled",
        "MLQE-PE_si-en",
        "MLQE-PE_ro-en",
        "MLQE-PE_ru-en",
        "MLQE-PE_en-de",
        "MLQE-PE_en-zh",
    ]
    rows = []
    delta = 0.05
    for grp in target_groups:
        dev_r = groups[grp]["DEV"]
        cal_r = groups[grp]["CAL"]
        n_cal = len(cal_r)
        n_pass = sum(1 for r in cal_r if r["y_true"] == 1)
        bad_rate = 1.0 - (n_pass / n_cal)
        tier = cal_r[0]["benchmark_tier"] if grp != "WMT23_24_ALL_POOLED" else "CONTAMINATION_CONTROLLED"
        mx_auroc = compute_auroc([r["w1_mx"] for r in cal_r], [r["y_true"] for r in cal_r])
        cq_auroc = compute_auroc([r["w1_cq"] for r in cal_r], [r["y_true"] for r in cal_r])

        for tau in (0.05, 0.10, 0.15, 0.20):
            for M in (1, 19):
                n_min_zero = math.ceil(math.log(delta / M) / math.log(1.0 - tau))
                o_cov, o_na, o_ka = oracle_cert_cov(n_cal, n_pass, tau, delta, M)
                mx_cov = actual_cert_cov(dev_r, cal_r, lambda r: r["w1_mx"], tau, delta, M)
                cq_cov = actual_cert_cov(dev_r, cal_r, lambda r: r["w1_cq"], tau, delta, M)
                best_act = max(mx_cov, cq_cov)
                sample_loss_pct = (1.0 - o_cov) * 100.0
                ranking_loss_pct = max(0.0, o_cov - best_act) * 100.0
                if o_cov == 0.0:
                    bottleneck = "SAMPLE_HARD_LIMIT"
                elif best_act == 0.0:
                    bottleneck = "QE_RANKING_INSUFFICIENT"
                else:
                    bottleneck = "PARTIAL_CERTIFIED"

                rows.append({
                    "benchmark_tier": tier,
                    "group": grp,
                    "n_cal": n_cal,
                    "n_pass_cal": n_pass,
                    "bad_rate_cal": f"{bad_rate:.4f}",
                    "tau": f"{tau:.2f}",
                    "delta": f"{delta:.2f}",
                    "M": M,
                    "n_min_zero_error": n_min_zero,
                    "oracle_cert_cov": f"{o_cov:.4f}",
                    "metricx_cal_auroc": f"{mx_auroc:.4f}",
                    "metricx_cert_cov": f"{mx_cov:.4f}",
                    "cometqe_cal_auroc": f"{cq_auroc:.4f}",
                    "cometqe_cert_cov": f"{cq_cov:.4f}",
                    "sample_and_baserate_loss_pp": f"{sample_loss_pct:.2f}",
                    "qe_ranking_loss_pp": f"{ranking_loss_pct:.2f}",
                    "primary_bottleneck": bottleneck,
                })

    out_p = OUT_DIR / "exp1_feasibility_frontier.csv"
    with out_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"WROTE: {out_p} ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Exp 2: Heterogeneous Evidence (W1-W4) Ablation & 5-Fold DEV CV (F2 vs. F3)
# ---------------------------------------------------------------------------
def fit_logistic_4d(recs: List[Dict], lr: float = 0.25, steps: int = 300, l2: float = 1e-2) -> Tuple[List[float], float]:
    """Pure-stdlib L2-regularized logistic regression on (W1_mx, W2_tail, W3_score, W4_score) -> y_err."""
    w = [0.5, 0.2, 0.1, 0.1]
    b = 0.0
    n = max(1, len(recs))
    for _ in range(steps):
        gw = [0.0, 0.0, 0.0, 0.0]
        gb = 0.0
        for r in recs:
            x = [r["w1_mx"], r["w2_tail"], r["w3_score"], r["w4_score"] if r["w4_mask"] else 0.0]
            y_err = 1.0 - r["y_true"]
            z = b + sum(wi * xi for wi, xi in zip(w, x))
            z = max(-20.0, min(20.0, z))
            p = 1.0 / (1.0 + math.exp(-z))
            diff = p - y_err
            for j in range(4):
                gw[j] += diff * x[j]
            gb += diff
        for j in range(4):
            w[j] -= lr * (gw[j] / n + l2 * w[j])
        b -= lr * (gb / n)
    return w, b


def score_logistic(r: Dict, w: List[float], b: float) -> float:
    x = [r["w1_mx"], r["w2_tail"], r["w3_score"], r["w4_score"] if r["w4_mask"] else 0.0]
    z = max(-20.0, min(20.0, b + sum(wi * xi for wi, xi in zip(w, x))))
    return 1.0 / (1.0 + math.exp(-z))


def fit_f3_direct_search(recs: List[Dict], tau: float = 0.20, delta: float = 0.05) -> Tuple[List[float], float]:
    """Direct certificate-coverage grid search over simplex weights on (W1, W2, W3, W4)."""
    # Candidate simplex grid (same style as A-S4)
    cands = []
    for i in range(6):
        for j in range(6 - i):
            for k in range(6 - i - j):
                m = 5 - i - j - k
                cands.append([i / 5.0, j / 5.0, k / 5.0, m / 5.0])
    grid = [0.05 * t for t in range(1, 20)]
    best_w = [1.0, 0.0, 0.0, 0.0]
    best_lam = 0.10
    best_cov = -1.0
    n = len(recs)
    for w in cands:
        scores = []
        for r in recs:
            x = [r["w1_mx"], r["w2_tail"], r["w3_score"], r["w4_score"]]
            num = w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + (w[3] * x[3] if r["w4_mask"] else 0.0)
            den = w[0] + w[1] + w[2] + (w[3] if r["w4_mask"] else 0.0)
            scores.append(num / den if den > 0 else r["w1_mx"])
        for lam in grid:
            acc_y = [r["y_true"] for s, r in zip(scores, recs) if s <= lam]
            n_a = len(acc_y)
            k_a = sum(1 for y in acc_y if y == 0)
            if is_certifiable(n_a, k_a, tau, delta):
                cov = n_a / n
                if cov > best_cov:
                    best_cov = cov
                    best_w = w
                    best_lam = lam
    return best_w, best_lam


def score_linear_w(r: Dict, w: List[float]) -> float:
    num = w[0] * r["w1_mx"] + w[1] * r["w2_tail"] + w[2] * r["w3_score"] + (w[3] * r["w4_score"] if r["w4_mask"] else 0.0)
    den = w[0] + w[1] + w[2] + (w[3] if r["w4_mask"] else 0.0)
    return num / den if den > 0 else r["w1_mx"]


def run_exp2(groups: Dict[str, Dict[str, List[Dict]]]) -> None:
    ablation_configs = [
        ("SINGLE_W1_ONLY", [1.0, 0.0, 0.0, 0.0]),
        ("SINGLE_W2_ONLY", [0.0, 1.0, 0.0, 0.0]),
        ("SINGLE_W3_ONLY", [0.0, 0.0, 1.0, 0.0]),
        ("SINGLE_W4_ONLY", [0.0, 0.0, 0.0, 1.0]),
        ("FULL_W1_W4_HEUR", [0.55, 0.20, 0.15, 0.10]),
        ("LOO_NO_W1", [0.0, 0.20, 0.15, 0.10]),
        ("LOO_NO_W2", [0.55, 0.0, 0.15, 0.10]),
        ("LOO_NO_W3", [0.55, 0.20, 0.0, 0.10]),
        ("LOO_NO_W4", [0.55, 0.20, 0.15, 0.0]),
    ]

    target_groups = [
        "WMT23_24_ALL_POOLED",
        "TrackA_en-de_pooled",
        "MLQE-PE_ru-en",
        "MLQE-PE_en-zh",
        "MLQE-PE_en-de",
    ]

    rows = []
    tau = 0.20
    delta = 0.05

    # Part A: Single-feature and LOO ablation (DEV pre-select -> CAL evaluate)
    for grp in target_groups:
        dev_r = groups[grp]["DEV"]
        cal_r = groups[grp]["CAL"]
        for cfg_name, w in ablation_configs:
            fn = lambda r, _w=w: score_linear_w(r, _w)
            cal_scores = [fn(r) for r in cal_r]
            cal_y = [r["y_true"] for r in cal_r]
            auroc = compute_auroc(cal_scores, cal_y)
            aurc = compute_aurc(cal_scores, cal_y)
            brier = compute_brier(cal_scores, cal_y)
            tail_fp = compute_tail_fp(cal_scores, cal_y, 0.20)
            m1_cov = actual_cert_cov(dev_r, cal_r, fn, tau, delta, M=1)
            rows.append({
                "analysis_type": "ABLATION_HETEROGENEOUS_EVIDENCE",
                "group": grp,
                "config_or_method": cfg_name,
                "n_eval": len(cal_r),
                "auroc": f"{auroc:.4f}",
                "aurc": f"{aurc:.4f}",
                "brier": f"{brier:.4f}",
                "tail_fp_at_20pct": f"{tail_fp:.4f}",
                "m1_cert_cov_tau20": f"{m1_cov:.4f}",
                "w1_std": "N/A",
                "w2_std": "N/A",
                "w3_std": "N/A",
                "w4_std": "N/A",
                "lambda_std": "N/A",
                "in_fold_cov_mean": "N/A",
                "oof_cov_mean": "N/A",
                "gen_gap_pp": "N/A",
            })

        # Part B: 5-fold grouped CV inside DEV (by source_doc_id) comparing F2 vs F3
        # Deterministic 5-fold partition by sorted source_doc_id
        unique_docs = sorted({r["source_doc_id"] for r in dev_r})
        doc_fold = {d: i % 5 for i, d in enumerate(unique_docs)}

        for method in ("F2_LOGISTIC_CV5", "F3_DIRECT_SEARCH_CV5"):
            w_folds = []
            lam_folds = []
            in_covs = []
            oof_covs = []
            for f_idx in range(5):
                tr = [r for r in dev_r if doc_fold[r["source_doc_id"]] != f_idx]
                va = [r for r in dev_r if doc_fold[r["source_doc_id"]] == f_idx]
                if method == "F2_LOGISTIC_CV5":
                    w, b = fit_logistic_4d(tr)
                    # Normalize weight magnitudes for comparability
                    s_abs = sum(abs(v) for v in w) or 1.0
                    w_norm = [v / s_abs for v in w]
                    fn = lambda r, _w=w, _b=b: score_logistic(r, _w, _b)
                    # Select best certified lam on tr
                    grid = [0.05 * t for t in range(1, 20)]
                    best_lam, in_c = grid[0], 0.0
                    for lam in grid:
                        acc = [r for r in tr if fn(r) <= lam]
                        n_a = len(acc)
                        k_a = sum(1 for r in acc if r["y_true"] == 0)
                        if is_certifiable(n_a, k_a, tau, delta):
                            c = n_a / len(tr)
                            if c > in_c:
                                in_c, best_lam = c, lam
                    w_folds.append(w_norm)
                    lam_folds.append(best_lam)
                    in_covs.append(in_c)
                    # Out-of-fold certified coverage using pre-selected best_lam (M=1)
                    acc_va = [r for r in va if fn(r) <= best_lam]
                    na_v = len(acc_va)
                    ka_v = sum(1 for r in acc_va if r["y_true"] == 0)
                    oof_c = (na_v / len(va)) if (na_v > 0 and cp_upper(na_v, ka_v, delta) <= tau) else 0.0
                    oof_covs.append(oof_c)
                else:
                    w, best_lam = fit_f3_direct_search(tr, tau=tau, delta=delta)
                    fn = lambda r, _w=w: score_linear_w(r, _w)
                    acc_tr = [r for r in tr if fn(r) <= best_lam]
                    na_t = len(acc_tr)
                    ka_t = sum(1 for r in acc_tr if r["y_true"] == 0)
                    in_c = (na_t / len(tr)) if (na_t > 0 and cp_upper(na_t, ka_t, delta) <= tau) else 0.0
                    acc_va = [r for r in va if fn(r) <= best_lam]
                    na_v = len(acc_va)
                    ka_v = sum(1 for r in acc_va if r["y_true"] == 0)
                    oof_c = (na_v / len(va)) if (na_v > 0 and cp_upper(na_v, ka_v, delta) <= tau) else 0.0
                    w_folds.append(w)
                    lam_folds.append(best_lam)
                    in_covs.append(in_c)
                    oof_covs.append(oof_c)

            w_stds = [statistics.pstdev([wf[j] for wf in w_folds]) for j in range(4)]
            lam_std = statistics.pstdev(lam_folds)
            in_mean = statistics.mean(in_covs)
            oof_mean = statistics.mean(oof_covs)
            rows.append({
                "analysis_type": "DEV_5FOLD_GROUPED_CV",
                "group": grp,
                "config_or_method": method,
                "n_eval": len(dev_r),
                "auroc": "N/A",
                "aurc": "N/A",
                "brier": "N/A",
                "tail_fp_at_20pct": "N/A",
                "m1_cert_cov_tau20": "N/A",
                "w1_std": f"{w_stds[0]:.4f}",
                "w2_std": f"{w_stds[1]:.4f}",
                "w3_std": f"{w_stds[2]:.4f}",
                "w4_std": f"{w_stds[3]:.4f}",
                "lambda_std": f"{lam_std:.4f}",
                "in_fold_cov_mean": f"{in_mean:.4f}",
                "oof_cov_mean": f"{oof_mean:.4f}",
                "gen_gap_pp": f"{(in_mean - oof_mean) * 100.0:.2f}",
            })

    out_p = OUT_DIR / "exp2_ablation_and_cv.csv"
    with out_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"WROTE: {out_p} ({len(rows)} rows)")


def main() -> None:
    joined = load_dev_cal_joined()
    groups = group_records(joined)
    run_exp1(groups)
    run_exp2(groups)


if __name__ == "__main__":
    main()
