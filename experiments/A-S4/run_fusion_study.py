#!/usr/bin/env python3
"""Phase 4 (A-S4) Multi-Evidence Fusion (W1-W4), Theorem T2 Verification & M=1 vs M=19 Certification.

STRICT ZERO-LEAKAGE:
  - All fusion weights and M=1 thresholds are fitted/frozen strictly on DEV.
  - Independent certification is performed strictly on CAL.
  - TEST split is NEVER loaded, accessed, or inspected.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import certiqe_core as cc

TAUS = [0.05, 0.10, 0.15, 0.20]
DELTAS = [0.05, 0.10]


def load_merged_dev_cal() -> list[dict]:
    with (CACHE_DIR / "metricx24_large_dev_cal_docs.tsv").open("r", encoding="utf-8", newline="") as f:
        mx_rows = list(csv.DictReader(f, delimiter="\t"))
    with (CACHE_DIR / "wmt20_comet_qe_dev_cal_docs.tsv").open("r", encoding="utf-8", newline="") as f:
        cm_rows = list(csv.DictReader(f, delimiter="\t"))
    with (CACHE_DIR / "dev_cal_w3_w4_features.tsv").open("r", encoding="utf-8", newline="") as f:
        w34_rows = list(csv.DictReader(f, delimiter="\t"))

    assert len(mx_rows) == len(cm_rows) == len(w34_rows)
    merged = []
    for mx, cm, w34 in zip(mx_rows, cm_rows, w34_rows):
        assert mx["split"] in ("DEV", "CAL"), f"TEST_LEAK_GUARD: {mx['split']}"
        assert mx["source_doc_id"] == cm["source_doc_id"] == w34["source_doc_id"]
        w1_mx = float(mx["r_qe_mean"])
        w2_mx = min(1.0, 0.70 * float(mx["r_qe_max"]) + 0.30 * float(w34["w2_tail_frac"]))
        w3 = float(w34["w3_score"])
        w4 = float(w34["w4_score"])
        w4_mask = int(w34["w4_mask"])
        w1_cm = float(cm["r_qe_mean"])
        merged.append(
            {
                "track": mx["track"],
                "benchmark_tier": mx["benchmark_tier"],
                "subset": mx["subset"],
                "pooled_group": mx["pooled_group"],
                "lp": mx["lp"],
                "source_doc_id": f"{mx['subset']}::{mx['source_doc_id']}",
                "raw_doc_id": mx["source_doc_id"],
                "split": mx["split"],
                "y_true": int(mx["y_true"]),
                "w1_mx": w1_mx,
                "w2_mx": w2_mx,
                "w3": w3,
                "w4": w4,
                "w4_mask": w4_mask,
                "w1_cm": w1_cm,
            }
        )
    return merged


def build_groups(rows: list[dict]) -> list[tuple[str, str, list[dict], list[dict]]]:
    groups = []
    # Contamination-Controlled Primary
    for sub in ("WMT23_en-de", "WMT23_zh-en", "WMT23_he-en", "WMT24_en-de", "WMT24_en-es", "WMT24_ja-zh"):
        dev = [r for r in rows if r["subset"] == sub and r["split"] == "DEV"]
        cal = [r for r in rows if r["subset"] == sub and r["split"] == "CAL"]
        groups.append(("CONTAMINATION_CONTROLLED", sub, dev, cal))
    dev_cc = [r for r in rows if r["benchmark_tier"] == "CONTAMINATION_CONTROLLED" and r["split"] == "DEV"]
    cal_cc = [r for r in rows if r["benchmark_tier"] == "CONTAMINATION_CONTROLLED" and r["split"] == "CAL"]
    groups.append(("CONTAMINATION_CONTROLLED", "WMT23_24_ALL_POOLED", dev_cc, cal_cc))

    # Historical Benchmark
    for pg in ("TrackA_en-de_pooled", "TrackA_zh-en_pooled"):
        dev = [r for r in rows if r["pooled_group"] == pg and r["split"] == "DEV"]
        cal = [r for r in rows if r["pooled_group"] == pg and r["split"] == "CAL"]
        groups.append(("HISTORICAL", pg, dev, cal))
    for lp in ("si-en", "ne-en", "et-en", "ro-en", "ru-en", "en-de", "en-zh"):
        sub = f"MLQE-PE_{lp}"
        dev = [r for r in rows if r["subset"] == sub and r["split"] == "DEV"]
        cal = [r for r in rows if r["subset"] == sub and r["split"] == "CAL"]
        groups.append(("HISTORICAL", sub, dev, cal))
    return groups


def compute_auroc(scores: list[float], y_trues: list[int]) -> float | str:
    """AUROC where lower risk score predicts y_true == 1 (Pass)."""
    passes = [s for s, y in zip(scores, y_trues) if y == 1]
    errors = [s for s, y in zip(scores, y_trues) if y == 0]
    if not passes or not errors:
        return "N/A"
    conc = 0.0
    for sp in passes:
        for se in errors:
            if sp < se:
                conc += 1.0
            elif sp == se:
                conc += 0.5
    return conc / (len(passes) * len(errors))


def score_simplex_w14(d: dict, w: tuple[float, float, float, float]) -> float:
    w1, w2, w3, w4 = w
    m4 = d["w4_mask"]
    den = w1 + w2 + w3 + (w4 * m4)
    if den <= 0.0:
        return d["w1_mx"]
    num = w1 * d["w1_mx"] + w2 * d["w2_mx"] + w3 * d["w3"] + (w4 * m4 * d["w4"])
    return min(1.0, max(0.0, num / den))


def fit_l2_logistic_on_dev(dev_docs: list[dict], l2: float = 0.5, steps: int = 400, lr: float = 0.5) -> tuple[float, list[float]]:
    """Pure-stdlib L2-regularized logistic regression predicting error probability P(y_true==0 | W1..W4)."""
    # Target e = 1 - y_true (1 = Error, 0 = Pass)
    xs = [[d["w1_mx"], d["w2_mx"], d["w3"], d["w4"] * d["w4_mask"]] for d in dev_docs]
    es = [1.0 - d["y_true"] for d in dev_docs]
    n = len(xs)
    b = 0.0
    ws = [1.0, 0.5, 0.2, 0.2]

    for _ in range(steps):
        gb = 0.0
        gw = [0.0, 0.0, 0.0, 0.0]
        for x, e in zip(xs, es):
            z = b + sum(wi * xi for wi, xi in zip(ws, x))
            z = max(-30.0, min(30.0, z))
            p = 1.0 / (1.0 + math.exp(-z))
            diff = p - e
            gb += diff
            for j in range(4):
                gw[j] += diff * x[j]
        b -= lr * (gb / n)
        for j in range(4):
            ws[j] -= lr * ((gw[j] / n) + l2 * ws[j] / n)
    return b, ws


def predict_logistic(d: dict, b: float, ws: list[float]) -> float:
    x = [d["w1_mx"], d["w2_mx"], d["w3"], d["w4"] * d["w4_mask"]]
    z = max(-30.0, min(30.0, b + sum(wi * xi for wi, xi in zip(ws, x))))
    return 1.0 / (1.0 + math.exp(-z))


def select_single_threshold_on_dev(
    dev_scores: list[float],
    dev_ys: list[int],
    tau: float,
    delta: float,
    strict_tail: bool = True,
) -> float:
    """Freeze a single M=1 threshold strictly on DEV (never touches CAL).

    - If strict_tail=True (for F3 / conservative certification): prefer thresholds whose DEV
      empirical risk <= 0.5 * tau (or <= tau when small n) maximizing DEV accepted count,
      with a fallback to the best low-risk DEV quantile so CAL always gets a finite threshold.
    """
    pairs = sorted(zip(dev_scores, dev_ys), key=lambda x: x[0])
    n = len(pairs)
    # Candidate thresholds: all unique score values on DEV (up to 40 quantiles)
    cands = sorted(set(s for s, _ in pairs))
    if len(cands) > 40:
        cands = [cands[int(round(i * (len(cands) - 1) / 39))] for i in range(40)]

    # Target empirical risk margin on DEV so that CAL Clopper-Pearson upper bound has best chance <= tau
    emp_cap = (0.45 * tau) if strict_tail else (0.70 * tau)

    best_t = None
    best_na = -1
    for t in cands:
        na = 0
        ke = 0
        for s, y in pairs:
            if s <= t:
                na += 1
                if y == 0:
                    ke += 1
        if na == 0:
            continue
        emp_r = ke / na
        if emp_r <= emp_cap and na > best_na:
            best_na = na
            best_t = t

    if best_t is not None:
        return best_t

    # Fallback: largest acceptance with emp_r <= tau, else smallest score with y==1 (or 20th percentile)
    for t in cands:
        na = sum(1 for s, _ in pairs if s <= t)
        ke = sum(1 for s, y in pairs if s <= t and y == 0)
        if na > 0 and (ke / na) <= tau and na > best_na:
            best_na = na
            best_t = t
    if best_t is not None:
        return best_t

    return pairs[min(n - 1, max(0, int(0.15 * n)))][0]


def search_f3_cert_optimal_on_dev(dev_docs: list[dict], tau: float, delta: float) -> tuple[tuple[float, float, float, float], float]:
    """Direct simplex search over W1..W4 strictly on DEV to maximize tail purity / Certified Coverage@Risk."""
    # Coarse 4-simplex grid (step 0.2 -> 56 combinations) + key focused corners
    simplex = []
    for i in range(6):
        for j in range(6 - i):
            for k in range(6 - i - j):
                m = 5 - i - j - k
                simplex.append((i / 5.0, j / 5.0, k / 5.0, m / 5.0))

    dev_ys = [d["y_true"] for d in dev_docs]
    best_key = (-1, -1, -1.0)
    best_w = (0.5, 0.3, 0.1, 0.1)
    best_t = 0.10

    for w in simplex:
        sc = [score_simplex_w14(d, w) for d in dev_docs]
        # Evaluate single-threshold M=1 certification proxy directly on DEV
        t_cand = select_single_threshold_on_dev(sc, dev_ys, tau=tau, delta=delta, strict_tail=True)
        recs = [
            {"source_doc_id": d["source_doc_id"], "y_true": d["y_true"], "risk_score": s}
            for d, s in zip(dev_docs, sc)
        ]
        res = cc.calibrate_direct_selective_risk(recs, [t_cand], target_risk=tau, delta=delta, method="bonferroni")
        na = sum(1 for s in sc if s <= t_cand)
        ke = sum(1 for s, y in zip(sc, dev_ys) if s <= t_cand and y == 0)
        # Prioritize: (1) certified on DEV, (2) largest accepted count with low emp risk, (3) lowest emp risk
        is_cert = 1 if res["status"] == "OK" else 0
        emp_r = (ke / na) if na > 0 else 1.0
        # Penalize any error heavily in the tail
        score_tuple = (is_cert, na if emp_r <= 0.5 * tau else 0, -emp_r)
        if score_tuple > best_key:
            best_key = score_tuple
            best_w = w
            best_t = t_cand

    return best_w, best_t


def build_cal_quantile_grid(cal_scores: list[float], n_points: int = 19) -> list[float]:
    vals = sorted(cal_scores)
    n = len(vals)
    grid = []
    for i in range(1, n_points + 1):
        p = i / (n_points + 1)
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        v = round(vals[idx], 6)
        if not grid or v > grid[-1]:
            grid.append(v)
    return grid


def main() -> int:
    rows = load_merged_dev_cal()
    groups = build_groups(rows)

    cert_rows = []
    t2_rows = []
    frozen_params: dict[str, dict] = {}

    for tier, gname, dev_docs, cal_docs in groups:
        dev_ys = [d["y_true"] for d in dev_docs]
        cal_ys = [d["y_true"] for d in cal_docs]

        # Fit F2 (L2 Logistic Regression) strictly on DEV once per group
        f2_b, f2_ws = fit_l2_logistic_on_dev(dev_docs)
        frozen_params[gname] = {
            "benchmark_tier": tier,
            "n_dev": len(dev_docs),
            "n_cal": len(cal_docs),
            "f2_logistic": {"bias": f2_b, "weights": list(f2_ws)},
            "f3_by_tau_delta": {},
        }

        # Precompute fixed strategies on DEV and CAL
        base_strategies = {
            "F0_metricx_W1": (
                [d["w1_mx"] for d in dev_docs],
                [d["w1_mx"] for d in cal_docs],
            ),
            "F0_comet20_W1": (
                [d["w1_cm"] for d in dev_docs],
                [d["w1_cm"] for d in cal_docs],
            ),
            "F1_heuristic_W1_4": (
                [score_simplex_w14(d, (0.50, 0.30, 0.10, 0.10)) for d in dev_docs],
                [score_simplex_w14(d, (0.50, 0.30, 0.10, 0.10)) for d in cal_docs],
            ),
            "F1_cross_model_ens": (
                [0.60 * d["w1_mx"] + 0.25 * d["w2_mx"] + 0.15 * d["w1_cm"] for d in dev_docs],
                [0.60 * d["w1_mx"] + 0.25 * d["w2_mx"] + 0.15 * d["w1_cm"] for d in cal_docs],
            ),
            "F2_pred_opt": (
                [predict_logistic(d, f2_b, f2_ws) for d in dev_docs],
                [predict_logistic(d, f2_b, f2_ws) for d in cal_docs],
            ),
        }

        for tau in TAUS:
            for delta in DELTAS:
                # Fit F3 (certification-optimal simplex weights & M=1 threshold) strictly on DEV
                f3_w, f3_t = search_f3_cert_optimal_on_dev(dev_docs, tau=tau, delta=delta)
                f3_dev_sc = [score_simplex_w14(d, f3_w) for d in dev_docs]
                f3_cal_sc = [score_simplex_w14(d, f3_w) for d in cal_docs]
                frozen_params[gname]["f3_by_tau_delta"][f"tau={tau:.2f}_delta={delta:.2f}"] = {
                    "weights": list(f3_w),
                    "dev_frozen_threshold": round(f3_t, 6),
                }

                all_strats = dict(base_strategies)
                all_strats["F3_cert_opt"] = (f3_dev_sc, f3_cal_sc)

                f2_m1_cov = 0.0
                f3_m1_cov = 0.0
                f2_auroc_val = None
                f3_auroc_val = None

                for sname, (dev_sc, cal_sc) in all_strats.items():
                    auroc_cal = compute_auroc(cal_sc, cal_ys)
                    cal_recs = [
                        {"source_doc_id": d["source_doc_id"], "y_true": d["y_true"], "risk_score": s}
                        for d, s in zip(cal_docs, cal_sc)
                    ]

                    # Protocol A: M=1 single threshold frozen on DEV, one-shot exact CP on CAL
                    if sname == "F3_cert_opt":
                        t_m1 = f3_t
                    else:
                        t_m1 = select_single_threshold_on_dev(
                            dev_sc, dev_ys, tau=tau, delta=delta, strict_tail=(sname != "F2_pred_opt")
                        )
                    res_m1 = cc.calibrate_direct_selective_risk(
                        cal_recs, [t_m1], target_risk=tau, delta=delta, method="bonferroni"
                    )
                    if res_m1["status"] == "OK":
                        m1_cov = res_m1["acceptance_rate"]
                        m1_emp = res_m1["empirical_selective_risk"]
                        m1_u = res_m1["u_delta"]
                    else:
                        m1_cov = 0.0
                        m1_emp = "N/A"
                        m1_u = "N/A"

                    # Protocol B: M=19 Bonferroni grid on CAL
                    cal_grid = build_cal_quantile_grid(cal_sc, n_points=19)
                    res_m19 = cc.calibrate_direct_selective_risk(
                        cal_recs, cal_grid, target_risk=tau, delta=delta, method="bonferroni"
                    )
                    if res_m19["status"] == "OK":
                        m19_cov = res_m19["acceptance_rate"]
                        m19_emp = res_m19["empirical_selective_risk"]
                        m19_u = res_m19["u_delta"]
                    else:
                        m19_cov = 0.0
                        m19_emp = "N/A"
                        m19_u = "N/A"

                    if sname == "F2_pred_opt":
                        f2_m1_cov = m1_cov
                        f2_auroc_val = auroc_cal
                    elif sname == "F3_cert_opt":
                        f3_m1_cov = m1_cov
                        f3_auroc_val = auroc_cal

                    cert_rows.append(
                        {
                            "benchmark_tier": tier,
                            "group": gname,
                            "strategy": sname,
                            "n_dev": len(dev_docs),
                            "n_cal": len(cal_docs),
                            "tau": f"{tau:.2f}",
                            "delta": f"{delta:.2f}",
                            "cal_auroc": f"{auroc_cal:.4f}" if isinstance(auroc_cal, float) else auroc_cal,
                            "m1_dev_thr": f"{t_m1:.12f}",
                            "m1_status": res_m1["status"],
                            "m1_cal_cert_cov": f"{m1_cov:.4f}",
                            "m1_cal_emp_risk": f"{m1_emp:.4f}" if isinstance(m1_emp, float) else m1_emp,
                            "m1_cal_u_delta": f"{m1_u:.4f}" if isinstance(m1_u, float) else m1_u,
                            "m19_status": res_m19["status"],
                            "m19_cal_cert_cov": f"{m19_cov:.4f}",
                            "m19_cal_emp_risk": f"{m19_emp:.4f}" if isinstance(m19_emp, float) else m19_emp,
                            "m19_cal_u_delta": f"{m19_u:.4f}" if isinstance(m19_u, float) else m19_u,
                        }
                    )

                if delta == 0.05 and isinstance(f2_auroc_val, float) and isinstance(f3_auroc_val, float):
                    t2_rows.append(
                        {
                            "benchmark_tier": tier,
                            "group": gname,
                            "tau": f"{tau:.2f}",
                            "delta": f"{delta:.2f}",
                            "f2_auroc": f"{f2_auroc_val:.4f}",
                            "f3_auroc": f"{f3_auroc_val:.4f}",
                            "f2_m1_cert_cov": f"{f2_m1_cov:.4f}",
                            "f3_m1_cert_cov": f"{f3_m1_cov:.4f}",
                            "t2_separation_observed": int(
                                (f2_auroc_val > f3_auroc_val and f3_m1_cov > f2_m1_cov)
                                or (f3_auroc_val > f2_auroc_val and f2_m1_cov > f3_m1_cov)
                            ),
                        }
                    )

    with (OUT_DIR / "fusion_cert_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cert_rows[0].keys()))
        w.writeheader()
        w.writerows(cert_rows)

    with (OUT_DIR / "t2_separation_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(t2_rows[0].keys()))
        w.writeheader()
        w.writerows(t2_rows)

    (OUT_DIR / "frozen_fusion_params.json").write_text(
        json.dumps(frozen_params, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"DONE: {len(cert_rows)} fusion cert rows, {len(t2_rows)} T2 summary rows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
