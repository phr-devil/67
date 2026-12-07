#!/usr/bin/env python3
"""Evaluate CertiQE V2 DEV/CAL baselines using frozen QE caches and src/certiqe_core.py v3.1.

STRICT ZERO-LEAKAGE:
  - Calibrates on CAL, evaluates on DEV ONLY (zero TEST access).
  - Separates Contamination-Controlled Primary Benchmark (WMT23/WMT24 MQM) from Historical Benchmark.
Outputs (in experiments/A-S3_gpu/):
  - table1_direct_vs_cp.csv
  - table2_shift_reserve_and_tv.csv
  - table3_routing_curves.csv
"""

from __future__ import annotations

import csv
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import certiqe_core as cc

MODELS = [
    ("metricx24_large", "google/metricx-24-hybrid-large-v2p6"),
    ("wmt20_comet_qe", "Unbabel/wmt20-comet-qe-da"),
]

def build_cal_quantile_grid(cal_recs: list[dict], n_points: int = 19) -> list[float]:
    """Build a deterministic quantile threshold grid from unlabeled CAL risk scores only."""
    vals = sorted(r["risk_score"] for r in cal_recs)
    n = len(vals)
    grid = []
    for i in range(1, n_points + 1):
        p = i / (n_points + 1)
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        v = round(vals[idx], 6)
        if not grid or v > grid[-1]:
            grid.append(v)
    return grid
BUDGET_RATIOS = [0.00, 0.05, 0.10, 0.20, 0.30, 0.50]
ETA_HUMANS = [0.00, 0.05]


def load_doc_cache(model_tag: str) -> list[dict]:
    path = CACHE_DIR / f"{model_tag}_dev_cal_docs.tsv"
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        assert r["split"] in ("DEV", "CAL"), f"TEST_LEAK_GUARD: {r['split']}"
    return rows


def build_eval_groups(rows: list[dict]) -> list[tuple[str, str, list[dict], list[dict]]]:
    """Returns list of (benchmark_tier, group_name, cal_docs, dev_docs)."""
    groups: list[tuple[str, str, list[dict], list[dict]]] = []

    # 1. Contamination-Controlled Primary Benchmark: WMT23/WMT24 individual + WMT23+24 pooled
    cc_subsets = ["WMT23_en-de", "WMT23_zh-en", "WMT23_he-en", "WMT24_en-de", "WMT24_en-es", "WMT24_ja-zh"]
    for sub in cc_subsets:
        cal = [r for r in rows if r["subset"] == sub and r["split"] == "CAL"]
        dev = [r for r in rows if r["subset"] == sub and r["split"] == "DEV"]
        groups.append(("CONTAMINATION_CONTROLLED", sub, cal, dev))

    cal_all_cc = [r for r in rows if r["benchmark_tier"] == "CONTAMINATION_CONTROLLED" and r["split"] == "CAL"]
    dev_all_cc = [r for r in rows if r["benchmark_tier"] == "CONTAMINATION_CONTROLLED" and r["split"] == "DEV"]
    groups.append(("CONTAMINATION_CONTROLLED", "WMT23_24_ALL_POOLED", cal_all_cc, dev_all_cc))

    # 2. Historical Benchmark: Track A cross-year pooled + MLQE-PE 7 LPs
    for pg in ("TrackA_en-de_pooled", "TrackA_zh-en_pooled"):
        cal = [r for r in rows if r["pooled_group"] == pg and r["split"] == "CAL"]
        dev = [r for r in rows if r["pooled_group"] == pg and r["split"] == "DEV"]
        groups.append(("HISTORICAL", pg, cal, dev))

    for lp in ("si-en", "ne-en", "et-en", "ro-en", "ru-en", "en-de", "en-zh"):
        sub = f"MLQE-PE_{lp}"
        cal = [r for r in rows if r["subset"] == sub and r["split"] == "CAL"]
        dev = [r for r in rows if r["subset"] == sub and r["split"] == "DEV"]
        groups.append(("HISTORICAL", sub, cal, dev))

    return groups


def to_core_records(docs: list[dict], score_col: str = "r_qe_mean") -> list[dict]:
    out = []
    for d in docs:
        r = float(d[score_col])
        out.append(
            {
                "source_doc_id": f"{d['subset']}::{d['source_doc_id']}",
                "y_true": int(d["y_true"]),
                "risk_score": r,
                "r_auto": r,
                "s_pass": r,
                "s_err": 1.0 - r,
            }
        )
    return out


def eval_direct_on_dev(dev_recs: list[dict], threshold: float | None) -> tuple[float, float | str, int, int]:
    if threshold is None:
        return 0.0, "N/A", 0, 0
    acc = [r for r in dev_recs if r["risk_score"] <= threshold]
    n_acc = len(acc)
    k_err = sum(1 for r in acc if r["y_true"] == 0)
    acc_rate = n_acc / len(dev_recs)
    fp_risk: float | str = (k_err / n_acc) if n_acc > 0 else "N/A"
    return acc_rate, fp_risk, n_acc, k_err


def main() -> int:
    t1_rows: list[dict] = []
    t2_rows: list[dict] = []
    t3_rows: list[dict] = []

    for model_tag, model_id in MODELS:
        rows = load_doc_cache(model_tag)
        groups = build_eval_groups(rows)
        group_map = {gname: (tier, cal, dev) for tier, gname, cal, dev in groups}

        # --- Table 1: Direct Selective Risk PAC vs Class-Conditional CP ---
        for tier, gname, cal_docs, dev_docs in groups:
            cal_recs = to_core_records(cal_docs)
            dev_recs = to_core_records(dev_docs)
            cal_grid = build_cal_quantile_grid(cal_recs, n_points=19)
            for tau in (0.05, 0.10):
                for delta in (0.05, 0.10):
                    # Direct V2 PAC
                    dir_res = cc.calibrate_direct_selective_risk(
                        cal_recs, cal_grid, target_risk=tau, delta=delta, method="bonferroni"
                    )
                    if dir_res["status"] == "OK":
                        dev_cov, dev_fp, dev_na, dev_ke = eval_direct_on_dev(dev_recs, dir_res["selected_threshold"])
                        dir_thr = f"{dir_res['selected_threshold']:.4f}"
                        dir_cal_cov = f"{dir_res['acceptance_rate']:.4f}"
                        dir_u = f"{dir_res['u_delta']:.4f}"
                    else:
                        dev_cov, dev_fp, dev_na, dev_ke = 0.0, "N/A", 0, 0
                        dir_thr = "NONE"
                        dir_cal_cov = "0.0000"
                        dir_u = "N/A"

                    # Class-conditional CP (alpha_1 = alpha_0 = tau)
                    cp_cal = cc.calibrate_tristate_thresholds(cal_recs, alpha_1=tau, alpha_0=tau)
                    if cp_cal["status"] == "OK":
                        cp_ev = cc.evaluate_tristate_decisions(dev_recs, cp_cal["lambda_1"], cp_cal["lambda_0"])
                        cp_pass_cov = cp_ev["counts"][cc.STATE_CERTIFIED_PASS] / cp_ev["n_total"]
                        cp_tot_acc = cp_ev["acceptance_rate"]
                        cp_fp = cp_ev["pass_selective_risk"]
                        cp_status = "OK"
                    else:
                        cp_pass_cov = 0.0
                        cp_tot_acc = 0.0
                        cp_fp = "N/A"
                        cp_status = cp_cal["status"]

                    t1_rows.append(
                        {
                            "model": model_tag,
                            "benchmark_tier": tier,
                            "group": gname,
                            "n_cal": len(cal_recs),
                            "n_dev": len(dev_recs),
                            "tau": f"{tau:.2f}",
                            "delta": f"{delta:.2f}",
                            "direct_status": dir_res["status"],
                            "direct_threshold": dir_thr,
                            "direct_cal_cov": dir_cal_cov,
                            "direct_u_delta": dir_u,
                            "direct_dev_cov": f"{dev_cov:.4f}",
                            "direct_dev_false_pass_risk": f"{dev_fp:.4f}" if isinstance(dev_fp, float) else dev_fp,
                            "cp_status": cp_status,
                            "cp_dev_pass_cov": f"{cp_pass_cov:.4f}",
                            "cp_dev_total_acc": f"{cp_tot_acc:.4f}",
                            "cp_dev_false_pass_risk": f"{cp_fp:.4f}" if isinstance(cp_fp, float) else cp_fp,
                        }
                    )

        # --- Table 2: Joint TV Contrast Reserve + Unlabeled Binned TV Lower Bound (K=4 & K=10) ---
        # In-domain pairs + cross-lingual transfer probes
        transfer_pairs = [
            # In-domain (same group CAL -> DEV)
            (tier, gname, gname, "IN_DOMAIN") for tier, gname, _, _ in groups
        ] + [
            # Cross-lingual transfer probes (high-resource CAL -> low-resource / target DEV)
            ("CONTAMINATION_CONTROLLED", "WMT23_en-de", "WMT23_he-en", "CROSS_LINGUAL"),
            ("CONTAMINATION_CONTROLLED", "WMT24_en-de", "WMT24_en-es", "CROSS_LINGUAL"),
            ("CONTAMINATION_CONTROLLED", "WMT24_en-de", "WMT24_ja-zh", "CROSS_LINGUAL"),
            ("HISTORICAL", "TrackA_en-de_pooled", "WMT23_he-en", "CROSS_LINGUAL"),
            ("HISTORICAL", "MLQE-PE_en-de", "MLQE-PE_si-en", "CROSS_LINGUAL"),
            ("HISTORICAL", "MLQE-PE_en-de", "MLQE-PE_ne-en", "CROSS_LINGUAL"),
            ("HISTORICAL", "MLQE-PE_en-de", "MLQE-PE_et-en", "CROSS_LINGUAL"),
            ("HISTORICAL", "MLQE-PE_en-de", "MLQE-PE_ro-en", "CROSS_LINGUAL"),
        ]

        for tier, cal_g, dev_g, mode in transfer_pairs:
            cal_recs = to_core_records(group_map[cal_g][1])
            dev_recs = to_core_records(group_map[dev_g][2])
            cal_scores = [r["risk_score"] for r in cal_recs]
            dev_scores = [r["risk_score"] for r in dev_recs]

            tv4 = cc.compute_unlabeled_shift_lower_bound(cal_scores, dev_scores, num_bins=4, delta=0.05)
            tv10 = cc.compute_unlabeled_shift_lower_bound(cal_scores, dev_scores, num_bins=10, delta=0.05)

            cal_grid = build_cal_quantile_grid(cal_recs, n_points=19)
            for tau in (0.05, 0.10):
                dir_res = cc.calibrate_direct_selective_risk(
                    cal_recs, cal_grid, target_risk=tau, delta=0.05, method="bonferroni"
                )
                if dir_res["status"] == "OK":
                    resv = cc.compute_joint_tv_contrast_reserve(
                        n_cal=len(cal_recs),
                        n_accept=dir_res["n_accept"],
                        n_error_accept=dir_res["n_error_accept"],
                        tau=tau,
                        delta=0.05,
                    )
                    dev_cov, dev_fp, _, _ = eval_direct_on_dev(dev_recs, dir_res["selected_threshold"])
                    rho_pt = f"{resv['rho_max']:.4f}"
                    rho_cons = f"{resv['hat_rho_max']:.4f}"
                    resv_status = resv["status"]
                    thr_s = f"{dir_res['selected_threshold']:.4f}"
                else:
                    rho_pt = "N/A"
                    rho_cons = "N/A"
                    resv_status = dir_res["status"]
                    thr_s = "NONE"
                    dev_cov, dev_fp = 0.0, "N/A"

                t2_rows.append(
                    {
                        "model": model_tag,
                        "benchmark_tier": tier,
                        "mode": mode,
                        "cal_group": cal_g,
                        "dev_group": dev_g,
                        "n_cal": len(cal_recs),
                        "n_dev": len(dev_recs),
                        "tau": f"{tau:.2f}",
                        "cal_threshold": thr_s,
                        "reserve_status": resv_status,
                        "rho_max_point": rho_pt,
                        "hat_rho_max_cons": rho_cons,
                        "tv_emp_k4": f"{tv4['tv_empirical']:.4f}",
                        "rho_lb_k4": f"{tv4['rho_marginal_lb']:.4f}",
                        "tv_emp_k10": f"{tv10['tv_empirical']:.4f}",
                        "rho_lb_k10": f"{tv10['rho_marginal_lb']:.4f}",
                        "dev_cov": f"{dev_cov:.4f}",
                        "dev_false_pass_risk": f"{dev_fp:.4f}" if isinstance(dev_fp, float) else dev_fp,
                    }
                )

        # --- Table 3: Offline Risk-Budget Routing Curves on Key Groups ---
        routing_groups = [
            "WMT23_24_ALL_POOLED",
            "WMT23_he-en",
            "TrackA_en-de_pooled",
            "TrackA_zh-en_pooled",
            "MLQE-PE_si-en",
            "MLQE-PE_ne-en",
            "MLQE-PE_en-de",
        ]
        for gname in routing_groups:
            tier, cal_docs, dev_docs = group_map[gname]
            cal_recs = to_core_records(cal_docs)
            dev_recs = to_core_records(dev_docs)
            cp_cal = cc.calibrate_tristate_thresholds(cal_recs, alpha_1=0.10, alpha_0=0.10)
            lam1 = cp_cal["lambda_1"] if cp_cal["status"] == "OK" else 0.5
            lam0 = cp_cal["lambda_0"] if cp_cal["status"] == "OK" else 0.5

            for eta in ETA_HUMANS:
                for b_ratio in BUDGET_RATIOS:
                    # 1. Principled V2 expected-loss-reduction router
                    r_v2 = cc.route_expected_loss_reduction(dev_recs, budget_ratio=b_ratio, eta_human=eta)
                    # Realized total system error on DEV: (n_routed * eta + errors among remaining) / N
                    rem_ids_v2 = set(r_v2["remaining_doc_ids"])
                    err_rem_v2 = sum(1 for x in dev_recs if x["source_doc_id"] in rem_ids_v2 and x["y_true"] == 0)
                    sys_err_v2 = (r_v2["n_routed"] * eta + err_rem_v2) / len(dev_recs)

                    # 2. Heuristic 3-tier router
                    r_h = cc.route_under_budget(dev_recs, lambda_pass=lam1, lambda_err=lam0, budget_ratio=b_ratio, eta_human=eta)
                    rem_ids_h = set(r_h["remaining_doc_ids"])
                    err_rem_h = sum(1 for x in dev_recs if x["source_doc_id"] in rem_ids_h and x["y_true"] == 0)
                    sys_err_h = (r_h["n_routed"] * eta + err_rem_h) / len(dev_recs)

                    # 3. Random routing baseline (20 deterministic seeds)
                    k_rand = int(b_ratio * len(dev_recs) + 1e-12)
                    rand_errs = []
                    for seed in range(20):
                        rng = random.Random(20261207 + seed)
                        idx_order = list(range(len(dev_recs)))
                        rng.shuffle(idx_order)
                        rem_idx = set(idx_order[k_rand:])
                        e_rem = sum(1 for i in rem_idx if dev_recs[i]["y_true"] == 0)
                        rand_errs.append((k_rand * eta + e_rem) / len(dev_recs))
                    sys_err_rand = statistics.fmean(rand_errs)

                    t3_rows.append(
                        {
                            "model": model_tag,
                            "benchmark_tier": tier,
                            "group": gname,
                            "n_dev": len(dev_recs),
                            "eta_human": f"{eta:.2f}",
                            "budget_ratio": f"{b_ratio:.2f}",
                            "v2_routed_ratio": f"{r_v2['actual_budget_ratio']:.4f}",
                            "v2_saturated": int(r_v2["saturated_by_eta_human"]),
                            "v2_sys_err": f"{sys_err_v2:.4f}",
                            "heuristic_sys_err": f"{sys_err_h:.4f}",
                            "random_sys_err": f"{sys_err_rand:.4f}",
                            "v2_gain_vs_random": f"{sys_err_rand - sys_err_v2:.4f}",
                        }
                    )

    for fname, data in [
        ("table1_direct_vs_cp.csv", t1_rows),
        ("table2_shift_reserve_and_tv.csv", t2_rows),
        ("table3_routing_curves.csv", t3_rows),
    ]:
        with (OUT_DIR / fname).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
        print(f"WROTE: {fname} ({len(data)} rows)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
