#!/usr/bin/env python3
"""Phase 5 (A-S5) One-Shot Held-Out TEST Set Evaluation — 4 Final Publication Tables.

STRICT BLIND-TEST GUARANTEE:
  - Asserts experiments/A-S4/frozen_fusion_params.json SHA-256 ==
    53a42ea20e3a1ed4cbdd19190a1dd657ccd1501bafecdf935d80e163d63c3967.
  - Zero parameter tuning on TEST: loads all weights & M=1 thresholds strictly from A-S4 frozen params
    and A-S4 fusion_cert_results.csv (DEV-frozen thresholds, CAL-certified).
  - Performs 1,000 paired document-level Bootstrap resamples (seed=2026) on unique source_doc_id
    for Table 4 routing comparisons.

Outputs (in experiments/A-S5/):
  - final_table1_direct_vs_cp_test.csv
  - final_table2_fusion_t2_test.csv
  - final_table3_shift_and_tv_test.csv
  - final_table4_routing_bootstrap_test.csv
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
A_S4_DIR = ROOT / "experiments" / "A-S4"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import certiqe_core as cc

EXPECTED_FROZEN_PARAMS_SHA256 = "53a42ea20e3a1ed4cbdd19190a1dd657ccd1501bafecdf935d80e163d63c3967"
TAUS = [0.05, 0.10, 0.15, 0.20]
DELTAS = [0.05, 0.10]
BUDGET_RATIOS = [0.00, 0.10, 0.20, 0.30, 0.50]
ETA_HUMANS = [0.00, 0.05]
BOOTSTRAP_B = 1000
BOOTSTRAP_SEED = 2026


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_merged_split(prefix: str) -> list[dict]:
    mx_p = CACHE_DIR / f"metricx24_large_{prefix}_docs.tsv"
    cm_p = CACHE_DIR / f"wmt20_comet_qe_{prefix}_docs.tsv"
    w34_p = CACHE_DIR / f"{prefix}_w3_w4_features.tsv"
    with mx_p.open("r", encoding="utf-8", newline="") as f:
        mx_rows = list(csv.DictReader(f, delimiter="\t"))
    with cm_p.open("r", encoding="utf-8", newline="") as f:
        cm_rows = list(csv.DictReader(f, delimiter="\t"))
    with w34_p.open("r", encoding="utf-8", newline="") as f:
        w34_rows = list(csv.DictReader(f, delimiter="\t"))

    assert len(mx_rows) == len(cm_rows) == len(w34_rows)
    out = []
    for mx, cm, w34 in zip(mx_rows, cm_rows, w34_rows):
        assert mx["source_doc_id"] == cm["source_doc_id"] == w34["source_doc_id"]
        w1_mx = float(mx["r_qe_mean"])
        w2_mx = min(1.0, 0.70 * float(mx["r_qe_max"]) + 0.30 * float(w34["w2_tail_frac"]))
        out.append(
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
                "w3": float(w34["w3_score"]),
                "w4": float(w34["w4_score"]),
                "w4_mask": int(w34["w4_mask"]),
                "w1_cm": float(cm["r_qe_mean"]),
            }
        )
    return out


def build_groups(dev_cal: list[dict], test_rows: list[dict]) -> list[tuple[str, str, list[dict], list[dict]]]:
    """Returns (benchmark_tier, group_name, cal_docs, test_docs)."""
    groups = []
    for sub in ("WMT23_en-de", "WMT23_zh-en", "WMT23_he-en", "WMT24_en-de", "WMT24_en-es", "WMT24_ja-zh"):
        cal = [r for r in dev_cal if r["subset"] == sub and r["split"] == "CAL"]
        tst = [r for r in test_rows if r["subset"] == sub]
        groups.append(("CONTAMINATION_CONTROLLED", sub, cal, tst))
    cal_cc = [r for r in dev_cal if r["benchmark_tier"] == "CONTAMINATION_CONTROLLED" and r["split"] == "CAL"]
    tst_cc = [r for r in test_rows if r["benchmark_tier"] == "CONTAMINATION_CONTROLLED"]
    groups.append(("CONTAMINATION_CONTROLLED", "WMT23_24_ALL_POOLED", cal_cc, tst_cc))

    for pg in ("TrackA_en-de_pooled", "TrackA_zh-en_pooled"):
        cal = [r for r in dev_cal if r["pooled_group"] == pg and r["split"] == "CAL"]
        tst = [r for r in test_rows if r["pooled_group"] == pg]
        groups.append(("HISTORICAL", pg, cal, tst))
    for lp in ("si-en", "ne-en", "et-en", "ro-en", "ru-en", "en-de", "en-zh"):
        sub = f"MLQE-PE_{lp}"
        cal = [r for r in dev_cal if r["subset"] == sub and r["split"] == "CAL"]
        tst = [r for r in test_rows if r["subset"] == sub]
        groups.append(("HISTORICAL", sub, cal, tst))
    return groups


def score_w14(d: dict, w: list[float]) -> float:
    m4 = d["w4_mask"]
    den = w[0] + w[1] + w[2] + w[3] * m4
    if den <= 0.0:
        return d["w1_mx"]
    num = w[0] * d["w1_mx"] + w[1] * d["w2_mx"] + w[2] * d["w3"] + w[3] * m4 * d["w4"]
    return min(1.0, max(0.0, num / den))


def score_f2(d: dict, f2_p: dict) -> float:
    w = f2_p["weights"]
    z = f2_p["bias"] + w[0] * d["w1_mx"] + w[1] * d["w2_mx"] + w[2] * d["w3"] + w[3] * d["w4"] * d["w4_mask"]
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def compute_auroc(scores: list[float], ys: list[int]) -> float | str:
    ps = [s for s, y in zip(scores, ys) if y == 1]
    es = [s for s, y in zip(scores, ys) if y == 0]
    if not ps or not es:
        return "N/A"
    conc = 0.0
    for sp in ps:
        for se in es:
            if sp < se:
                conc += 1.0
            elif sp == se:
                conc += 0.5
    return conc / (len(ps) * len(es))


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


def eval_threshold_on_test(test_scores: list[float], test_ys: list[int], thr: float | None) -> tuple[float, float | str]:
    if thr is None:
        return 0.0, "N/A"
    acc = [y for s, y in zip(test_scores, test_ys) if s <= thr]
    if not acc:
        return 0.0, "N/A"
    return len(acc) / len(test_ys), sum(1 for y in acc if y == 0) / len(acc)


def main() -> int:
    # 1. Verify frozen_fusion_params.json hash immutability
    params_path = A_S4_DIR / "frozen_fusion_params.json"
    actual_sha = sha256_file(params_path)
    assert actual_sha == EXPECTED_FROZEN_PARAMS_SHA256, (
        f"FROZEN_PARAMS_TAMPERED: got {actual_sha}, expected {EXPECTED_FROZEN_PARAMS_SHA256}"
    )
    frozen_params = json.loads(params_path.read_text(encoding="utf-8"))

    # Load DEV-frozen M=1 thresholds from A-S4 fusion_cert_results.csv (no re-tuning!)
    m1_dev_thr_lookup: dict[tuple[str, str, str, str], float] = {}
    with (A_S4_DIR / "fusion_cert_results.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            m1_dev_thr_lookup[(r["group"], r["strategy"], r["tau"], r["delta"])] = float(r["m1_dev_thr"])

    dev_cal = load_merged_split("dev_cal")
    test_rows = load_merged_split("test")
    groups = build_groups(dev_cal, test_rows)
    group_map = {g: (tier, cal, tst) for tier, g, cal, tst in groups}

    t1_rows = []
    t2_rows = []
    t3_rows = []
    t4_rows = []

    # --- TABLE 1 & TABLE 2 ---
    for tier, gname, cal_docs, tst_docs in groups:
        cal_ys = [d["y_true"] for d in cal_docs]
        tst_ys = [d["y_true"] for d in tst_docs]
        f2_p = frozen_params[gname]["f2_logistic"]

        base_strats = {
            "F0_metricx_W1": ([d["w1_mx"] for d in cal_docs], [d["w1_mx"] for d in tst_docs]),
            "F0_comet20_W1": ([d["w1_cm"] for d in cal_docs], [d["w1_cm"] for d in tst_docs]),
            "F1_heuristic_W1_4": (
                [score_w14(d, [0.50, 0.30, 0.10, 0.10]) for d in cal_docs],
                [score_w14(d, [0.50, 0.30, 0.10, 0.10]) for d in tst_docs],
            ),
            "F1_cross_model_ens": (
                [0.60 * d["w1_mx"] + 0.25 * d["w2_mx"] + 0.15 * d["w1_cm"] for d in cal_docs],
                [0.60 * d["w1_mx"] + 0.25 * d["w2_mx"] + 0.15 * d["w1_cm"] for d in tst_docs],
            ),
            "F2_pred_opt": ([score_f2(d, f2_p) for d in cal_docs], [score_f2(d, f2_p) for d in tst_docs]),
        }

        for tau in TAUS:
            for delta in DELTAS:
                td_key = f"tau={tau:.2f}_delta={delta:.2f}"
                f3_w = frozen_params[gname]["f3_by_tau_delta"][td_key]["weights"]
                all_strats = dict(base_strats)
                all_strats["F3_cert_opt"] = (
                    [score_w14(d, f3_w) for d in cal_docs],
                    [score_w14(d, f3_w) for d in tst_docs],
                )

                # Table 1: Direct PAC (M=1 & M=19) vs Class-Conditional CP on F0_metricx_W1 & F0_comet20_W1
                for sname in ("F0_metricx_W1", "F0_comet20_W1"):
                    cal_sc, tst_sc = all_strats[sname]
                    cal_recs = [
                        {"source_doc_id": d["source_doc_id"], "y_true": d["y_true"], "risk_score": s, "s_pass": s, "s_err": 1.0 - s}
                        for d, s in zip(cal_docs, cal_sc)
                    ]
                    tst_recs = [
                        {"source_doc_id": d["source_doc_id"], "y_true": d["y_true"], "risk_score": s, "s_pass": s, "s_err": 1.0 - s}
                        for d, s in zip(tst_docs, tst_sc)
                    ]

                    t_m1 = m1_dev_thr_lookup[(gname, sname, f"{tau:.2f}", f"{delta:.2f}")]
                    res_m1 = cc.calibrate_direct_selective_risk(cal_recs, [t_m1], target_risk=tau, delta=delta)
                    m1_t_cov, m1_t_fp = eval_threshold_on_test(tst_sc, tst_ys, t_m1 if res_m1["status"] == "OK" else None)

                    grid_19 = build_cal_quantile_grid(cal_sc, n_points=19)
                    res_m19 = cc.calibrate_direct_selective_risk(cal_recs, grid_19, target_risk=tau, delta=delta)
                    m19_t_cov, m19_t_fp = eval_threshold_on_test(
                        tst_sc, tst_ys, res_m19["selected_threshold"] if res_m19["status"] == "OK" else None
                    )

                    cp_cal = cc.calibrate_tristate_thresholds(cal_recs, alpha_1=tau, alpha_0=tau)
                    if cp_cal["status"] == "OK":
                        cp_ev = cc.evaluate_tristate_decisions(tst_recs, cp_cal["lambda_1"], cp_cal["lambda_0"])
                        cp_pass_cov = cp_ev["counts"][cc.STATE_CERTIFIED_PASS] / cp_ev["n_total"]
                        cp_fp = cp_ev["pass_selective_risk"]
                    else:
                        cp_pass_cov, cp_fp = 0.0, "N/A"

                    t1_rows.append(
                        {
                            "benchmark_tier": tier,
                            "group": gname,
                            "model": sname,
                            "n_cal": len(cal_docs),
                            "n_test": len(tst_docs),
                            "tau": f"{tau:.2f}",
                            "delta": f"{delta:.2f}",
                            "m1_status": res_m1["status"],
                            "m1_cal_cert_cov": f"{res_m1['acceptance_rate']:.4f}" if res_m1["status"] == "OK" else "0.0000",
                            "m1_test_cov": f"{m1_t_cov:.4f}",
                            "m1_test_fp_risk": f"{m1_t_fp:.4f}" if isinstance(m1_t_fp, float) else m1_t_fp,
                            "m19_status": res_m19["status"],
                            "m19_test_cov": f"{m19_t_cov:.4f}",
                            "m19_test_fp_risk": f"{m19_t_fp:.4f}" if isinstance(m19_t_fp, float) else m19_t_fp,
                            "cp_status": cp_cal["status"],
                            "cp_test_pass_cov": f"{cp_pass_cov:.4f}",
                            "cp_test_fp_risk": f"{cp_fp:.4f}" if isinstance(cp_fp, float) else cp_fp,
                        }
                    )

                # Table 2: F0-F3 Fusion & Theorem T2 on unseen TEST
                for sname, (cal_sc, tst_sc) in all_strats.items():
                    tst_auroc = compute_auroc(tst_sc, tst_ys)
                    cal_recs = [
                        {"source_doc_id": d["source_doc_id"], "y_true": d["y_true"], "risk_score": s}
                        for d, s in zip(cal_docs, cal_sc)
                    ]
                    t_m1 = m1_dev_thr_lookup[(gname, sname, f"{tau:.2f}", f"{delta:.2f}")]
                    res_m1 = cc.calibrate_direct_selective_risk(cal_recs, [t_m1], target_risk=tau, delta=delta)
                    m1_t_cov, m1_t_fp = eval_threshold_on_test(tst_sc, tst_ys, t_m1 if res_m1["status"] == "OK" else None)

                    grid_19 = build_cal_quantile_grid(cal_sc, n_points=19)
                    res_m19 = cc.calibrate_direct_selective_risk(cal_recs, grid_19, target_risk=tau, delta=delta)
                    m19_t_cov, m19_t_fp = eval_threshold_on_test(
                        tst_sc, tst_ys, res_m19["selected_threshold"] if res_m19["status"] == "OK" else None
                    )

                    t2_rows.append(
                        {
                            "benchmark_tier": tier,
                            "group": gname,
                            "strategy": sname,
                            "n_cal": len(cal_docs),
                            "n_test": len(tst_docs),
                            "tau": f"{tau:.2f}",
                            "delta": f"{delta:.2f}",
                            "test_auroc": f"{tst_auroc:.4f}" if isinstance(tst_auroc, float) else tst_auroc,
                            "m1_status": res_m1["status"],
                            "m1_cal_cert_cov": f"{res_m1['acceptance_rate']:.4f}" if res_m1["status"] == "OK" else "0.0000",
                            "m1_test_cov": f"{m1_t_cov:.4f}",
                            "m1_test_fp_risk": f"{m1_t_fp:.4f}" if isinstance(m1_t_fp, float) else m1_t_fp,
                            "m19_status": res_m19["status"],
                            "m19_test_cov": f"{m19_t_cov:.4f}",
                            "m19_test_fp_risk": f"{m19_t_fp:.4f}" if isinstance(m19_t_fp, float) else m19_t_fp,
                        }
                    )

    # --- TABLE 3: Joint TV Contrast Reserve + Interface 5 Unlabeled TV Lower Bound (CAL -> TEST) ---
    shift_pairs = [
        (tier, gname, gname, "IN_DOMAIN") for tier, gname, _, _ in groups
    ] + [
        ("CONTAMINATION_CONTROLLED", "WMT23_en-de", "WMT23_he-en", "CROSS_LINGUAL"),
        ("CONTAMINATION_CONTROLLED", "WMT24_en-de", "WMT24_en-es", "CROSS_LINGUAL"),
        ("CONTAMINATION_CONTROLLED", "WMT24_en-de", "WMT24_ja-zh", "CROSS_LINGUAL"),
        ("HISTORICAL", "TrackA_en-de_pooled", "WMT23_he-en", "CROSS_LINGUAL"),
        ("HISTORICAL", "MLQE-PE_en-de", "MLQE-PE_si-en", "CROSS_LINGUAL"),
        ("HISTORICAL", "MLQE-PE_en-de", "MLQE-PE_ne-en", "CROSS_LINGUAL"),
        ("HISTORICAL", "MLQE-PE_en-de", "MLQE-PE_et-en", "CROSS_LINGUAL"),
        ("HISTORICAL", "MLQE-PE_en-de", "MLQE-PE_ro-en", "CROSS_LINGUAL"),
    ]
    for tier, cal_g, tst_g, mode in shift_pairs:
        cal_docs = group_map[cal_g][1]
        tst_docs = group_map[tst_g][2]
        cal_sc = [d["w1_mx"] for d in cal_docs]
        tst_sc = [d["w1_mx"] for d in tst_docs]
        tst_ys = [d["y_true"] for d in tst_docs]

        tv4 = cc.compute_unlabeled_shift_lower_bound(cal_sc, tst_sc, num_bins=4, delta=0.05)
        tv10 = cc.compute_unlabeled_shift_lower_bound(cal_sc, tst_sc, num_bins=10, delta=0.05)

        cal_recs = [
            {"source_doc_id": d["source_doc_id"], "y_true": d["y_true"], "risk_score": s}
            for d, s in zip(cal_docs, cal_sc)
        ]
        for tau in (0.10, 0.20):
            t_m1 = m1_dev_thr_lookup[(cal_g, "F0_metricx_W1", f"{tau:.2f}", "0.05")]
            res_m1 = cc.calibrate_direct_selective_risk(cal_recs, [t_m1], target_risk=tau, delta=0.05)
            if res_m1["status"] == "OK":
                resv = cc.compute_joint_tv_contrast_reserve(
                    n_cal=len(cal_recs),
                    n_accept=res_m1["n_accept"],
                    n_error_accept=res_m1["n_error_accept"],
                    tau=tau,
                    delta=0.05,
                )
                t_cov, t_fp = eval_threshold_on_test(tst_sc, tst_ys, t_m1)
                resv_status = resv["status"]
                rho_pt = f"{resv['rho_max']:.4f}"
                rho_cons = f"{resv['hat_rho_max']:.4f}"
            else:
                resv_status, rho_pt, rho_cons = res_m1["status"], "N/A", "N/A"
                t_cov, t_fp = 0.0, "N/A"

            t3_rows.append(
                {
                    "benchmark_tier": tier,
                    "mode": mode,
                    "cal_group": cal_g,
                    "test_group": tst_g,
                    "n_cal": len(cal_docs),
                    "n_test": len(tst_docs),
                    "tau": f"{tau:.2f}",
                    "reserve_status": resv_status,
                    "rho_max_point": rho_pt,
                    "hat_rho_max_cons": rho_cons,
                    "tv_emp_k4": f"{tv4['tv_empirical']:.4f}",
                    "rho_lb_k4": f"{tv4['rho_marginal_lb']:.4f}",
                    "tv_emp_k10": f"{tv10['tv_empirical']:.4f}",
                    "rho_lb_k10": f"{tv10['rho_marginal_lb']:.4f}",
                    "test_cov": f"{t_cov:.4f}",
                    "test_fp_risk": f"{t_fp:.4f}" if isinstance(t_fp, float) else t_fp,
                }
            )

    # --- TABLE 4: Routing + 1,000 Paired Document-Level Bootstrap (seed=2026) ---
    routing_groups = [
        "WMT23_24_ALL_POOLED",
        "WMT23_he-en",
        "TrackA_en-de_pooled",
        "TrackA_zh-en_pooled",
        "MLQE-PE_si-en",
        "MLQE-PE_ne-en",
        "MLQE-PE_ro-en",
        "MLQE-PE_ru-en",
        "MLQE-PE_en-de",
        "MLQE-PE_en-zh",
    ]
    for gname in routing_groups:
        tier, cal_docs, tst_docs = group_map[gname]
        cal_recs = [
            {"source_doc_id": d["source_doc_id"], "y_true": d["y_true"], "s_pass": d["w1_mx"], "s_err": 1.0 - d["w1_mx"]}
            for d in cal_docs
        ]
        cp_cal = cc.calibrate_tristate_thresholds(cal_recs, alpha_1=0.10, alpha_0=0.10)
        lam1 = cp_cal["lambda_1"] if cp_cal["status"] == "OK" else 0.5
        lam0 = cp_cal["lambda_0"] if cp_cal["status"] == "OK" else 0.5

        tst_recs = [
            {
                "source_doc_id": d["source_doc_id"],
                "y_true": d["y_true"],
                "r_auto": d["w1_mx"],
                "s_pass": d["w1_mx"],
                "s_err": 1.0 - d["w1_mx"],
            }
            for d in tst_docs
        ]
        n_t = len(tst_recs)
        id_to_idx = {r["source_doc_id"]: i for i, r in enumerate(tst_recs)}

        # Precompute fixed document-level error vectors for each (eta, budget)
        for eta in ETA_HUMANS:
            for b_ratio in BUDGET_RATIOS:
                r_v2 = cc.route_expected_loss_reduction(tst_recs, budget_ratio=b_ratio, eta_human=eta)
                routed_v2 = set(r_v2["routed_doc_ids"])
                loss_v2 = [
                    eta if r["source_doc_id"] in routed_v2 else (1.0 if r["y_true"] == 0 else 0.0)
                    for r in tst_recs
                ]

                r_h = cc.route_under_budget(tst_recs, lambda_pass=lam1, lambda_err=lam0, budget_ratio=b_ratio, eta_human=eta)
                routed_h = set(r_h["routed_doc_ids"])
                loss_h = [
                    eta if r["source_doc_id"] in routed_h else (1.0 if r["y_true"] == 0 else 0.0)
                    for r in tst_recs
                ]

                # Exact expectation of random routing per document: routed with prob p_rand = k_rand / n_t
                k_rand = int(math.floor(b_ratio * n_t + 1e-12))
                p_rand = k_rand / n_t
                loss_rand = [
                    p_rand * eta + (1.0 - p_rand) * (1.0 if r["y_true"] == 0 else 0.0)
                    for r in tst_recs
                ]

                pt_v2 = statistics.fmean(loss_v2)
                pt_h = statistics.fmean(loss_h)
                pt_rand = statistics.fmean(loss_rand)
                pt_gain_h = pt_h - pt_v2
                pt_gain_r = pt_rand - pt_v2

                # 1,000 paired document-level Bootstrap resamples (deterministic seed=2026)
                rng = random.Random(BOOTSTRAP_SEED)
                boot_gh = []
                boot_gr = []
                for _ in range(BOOTSTRAP_B):
                    idxs = [rng.randrange(n_t) for _ in range(n_t)]
                    boot_gh.append(sum(loss_h[i] - loss_v2[i] for i in idxs) / n_t)
                    boot_gr.append(sum(loss_rand[i] - loss_v2[i] for i in idxs) / n_t)
                boot_gh.sort()
                boot_gr.sort()
                ci_lo_idx = int(0.025 * BOOTSTRAP_B)
                ci_hi_idx = int(0.975 * BOOTSTRAP_B) - 1

                t4_rows.append(
                    {
                        "benchmark_tier": tier,
                        "group": gname,
                        "n_test": n_t,
                        "eta_human": f"{eta:.2f}",
                        "budget_ratio": f"{b_ratio:.2f}",
                        "v2_routed_ratio": f"{r_v2['actual_budget_ratio']:.4f}",
                        "v2_sys_err": f"{pt_v2:.4f}",
                        "heur_sys_err": f"{pt_h:.4f}",
                        "rand_sys_err": f"{pt_rand:.4f}",
                        "gain_vs_heur": f"{pt_gain_h:.4f}",
                        "gain_vs_heur_ci95_lo": f"{boot_gh[ci_lo_idx]:.4f}",
                        "gain_vs_heur_ci95_hi": f"{boot_gh[ci_hi_idx]:.4f}",
                        "gain_vs_rand": f"{pt_gain_r:.4f}",
                        "gain_vs_rand_ci95_lo": f"{boot_gr[ci_lo_idx]:.4f}",
                        "gain_vs_rand_ci95_hi": f"{boot_gr[ci_hi_idx]:.4f}",
                    }
                )

    for fname, data in [
        ("final_table1_direct_vs_cp_test.csv", t1_rows),
        ("final_table2_fusion_t2_test.csv", t2_rows),
        ("final_table3_shift_and_tv_test.csv", t3_rows),
        ("final_table4_routing_bootstrap_test.csv", t4_rows),
    ]:
        with (OUT_DIR / fname).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
        print(f"WROTE: {fname} ({len(data)} rows)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
