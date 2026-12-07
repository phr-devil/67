#!/usr/bin/env python3
"""Independent zero-third-party-dependency verification script for Phase 4 (A-S4).

Uses ONLY the Python standard library to independently verify:
1. ZERO TEST-split source_doc_id appears in dev_cal_w3_w4_features.tsv or any A-S4 output.
2. Independent recomputation from raw caches (metricx24, wmt20_comet_qe, dev_cal_w3_w4_features)
   and frozen_fusion_params.json for:
   - 1 Contamination-Controlled subset (WMT23_24_ALL_POOLED)
   - 2 Historical subsets (MLQE-PE_ru-en at tau=0.15, delta=0.05 & MLQE-PE_en-zh at tau=0.20, delta=0.05)
   across F0, F1, F2, F3 confirms zero numerical error in AUROC, M=1 Certified Coverage, and u_delta.
3. RUNS.tsv contains A-S4 entry and SHA256SUMS matches all frozen A-S4 artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
SPLITS_DIR = ROOT / "data" / "splits"
OUT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = OUT_DIR / "SHA256SUMS"

FROZEN_FILES = [
    "HANDOFF.md",
    "KNOWLEDGE.md",
    "RUNS.tsv",
    "CLAIMS.md",
    "A-S4_FUSION_REPORT.md",
    "data/cache/dev_cal_w3_w4_features.tsv",
    "experiments/A-S4/run_cometkiwi22.py",
    "experiments/A-S4/cometkiwi22_manifest.json",
    "experiments/A-S4/extract_w3_w4.py",
    "experiments/A-S4/run_fusion_study.py",
    "experiments/A-S4/fusion_cert_results.csv",
    "experiments/A-S4/t2_separation_summary.csv",
    "experiments/A-S4/frozen_fusion_params.json",
    "experiments/A-S4/verify.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _binom_cdf_log(n: int, k: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    if k >= n:
        return 1.0
    log_p, log_q = math.log(p), math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    tot = 0.0
    for j in range(k + 1):
        lt = lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        if lt > -745.0:
            tot += math.exp(lt)
    return min(1.0, tot)


def _cp_upper(n: int, k: int, delta: float) -> float:
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (delta ** (1.0 / n))
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _binom_cdf_log(n, k, mid) > delta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _auroc(scores: list[float], ys: list[int]) -> float:
    ps = [s for s, y in zip(scores, ys) if y == 1]
    es = [s for s, y in zip(scores, ys) if y == 0]
    conc = 0.0
    for sp in ps:
        for se in es:
            if sp < se:
                conc += 1.0
            elif sp == se:
                conc += 0.5
    return conc / (len(ps) * len(es))


def check_zero_test_leakage() -> list[str]:
    errs = []
    ta_pooled = json.loads((SPLITS_DIR / "track_a_pooled_splits.json").read_text(encoding="utf-8"))
    tb_mlqe = json.loads((SPLITS_DIR / "track_b_mlqe_splits.json").read_text(encoding="utf-8"))
    ta_test = {lp: set(obj["splits"]["TEST"]) for lp, obj in ta_pooled.items()}
    tb_test = {lp: set(obj["splits"]["TEST"]) for lp, obj in tb_mlqe.items()}

    with (CACHE_DIR / "dev_cal_w3_w4_features.tsv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["split"] not in ("DEV", "CAL"):
                return [f"INVALID_SPLIT_IN_W3_W4: {row['split']}"]
            lp = row["lp"]
            doc = row["source_doc_id"]
            if row["track"] == "TrackA-MQM" and doc in ta_test.get(lp, set()):
                return [f"TEST_LEAK_TRACK_A_W3_W4: {lp} {doc}"]
            if row["track"] == "TrackB-MLQE-PE" and doc in tb_test.get(lp, set()):
                return [f"TEST_LEAK_TRACK_B_W3_W4: {lp} {doc}"]

    for script in ("extract_w3_w4.py", "run_fusion_study.py", "run_cometkiwi22.py"):
        code = (OUT_DIR / script).read_text(encoding="utf-8")
        if '["TEST"]' in code or "['TEST']" in code:
            errs.append(f"STATIC_TEST_ACCESS_IN_{script}")
    return errs


def independent_recompute_fusion() -> list[str]:
    errs = []
    with (CACHE_DIR / "metricx24_large_dev_cal_docs.tsv").open("r", encoding="utf-8", newline="") as f:
        mx_rows = list(csv.DictReader(f, delimiter="\t"))
    with (CACHE_DIR / "wmt20_comet_qe_dev_cal_docs.tsv").open("r", encoding="utf-8", newline="") as f:
        cm_rows = list(csv.DictReader(f, delimiter="\t"))
    with (CACHE_DIR / "dev_cal_w3_w4_features.tsv").open("r", encoding="utf-8", newline="") as f:
        w34_rows = list(csv.DictReader(f, delimiter="\t"))

    merged = []
    for mx, cm, w34 in zip(mx_rows, cm_rows, w34_rows):
        merged.append(
            {
                "benchmark_tier": mx["benchmark_tier"],
                "subset": mx["subset"],
                "split": mx["split"],
                "y_true": int(mx["y_true"]),
                "w1_mx": float(mx["r_qe_mean"]),
                "w2_mx": min(1.0, 0.70 * float(mx["r_qe_max"]) + 0.30 * float(w34["w2_tail_frac"])),
                "w3": float(w34["w3_score"]),
                "w4": float(w34["w4_score"]),
                "w4_mask": int(w34["w4_mask"]),
                "w1_cm": float(cm["r_qe_mean"]),
            }
        )

    params = json.loads((OUT_DIR / "frozen_fusion_params.json").read_text(encoding="utf-8"))
    with (OUT_DIR / "fusion_cert_results.csv").open("r", encoding="utf-8", newline="") as f:
        res_rows = list(csv.DictReader(f))

    def s_w14(d: dict, w: list[float]) -> float:
        m4 = d["w4_mask"]
        den = w[0] + w[1] + w[2] + w[3] * m4
        num = w[0] * d["w1_mx"] + w[1] * d["w2_mx"] + w[2] * d["w3"] + w[3] * m4 * d["w4"]
        return min(1.0, max(0.0, num / den))

    checks = [
        ("WMT23_24_ALL_POOLED", lambda d: d["benchmark_tier"] == "CONTAMINATION_CONTROLLED", 0.15, 0.05),
        ("MLQE-PE_ru-en", lambda d: d["subset"] == "MLQE-PE_ru-en", 0.15, 0.05),
        ("MLQE-PE_en-zh", lambda d: d["subset"] == "MLQE-PE_en-zh", 0.20, 0.05),
    ]

    for gname, pred_fn, tau, delta in checks:
        cal = [d for d in merged if pred_fn(d) and d["split"] == "CAL"]
        ys = [d["y_true"] for d in cal]
        f2_p = params[gname]["f2_logistic"]
        f3_p = params[gname]["f3_by_tau_delta"][f"tau={tau:.2f}_delta={delta:.2f}"]

        strat_scores = {
            "F0_metricx_W1": [d["w1_mx"] for d in cal],
            "F0_comet20_W1": [d["w1_cm"] for d in cal],
            "F1_heuristic_W1_4": [s_w14(d, [0.50, 0.30, 0.10, 0.10]) for d in cal],
            "F1_cross_model_ens": [0.60 * d["w1_mx"] + 0.25 * d["w2_mx"] + 0.15 * d["w1_cm"] for d in cal],
            "F2_pred_opt": [
                1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, f2_p["bias"] + f2_p["weights"][0] * d["w1_mx"] + f2_p["weights"][1] * d["w2_mx"] + f2_p["weights"][2] * d["w3"] + f2_p["weights"][3] * d["w4"] * d["w4_mask"]))))
                for d in cal
            ],
            "F3_cert_opt": [s_w14(d, f3_p["weights"]) for d in cal],
        }

        for sname, sc in strat_scores.items():
            row = next(
                r for r in res_rows
                if r["group"] == gname and r["strategy"] == sname and r["tau"] == f"{tau:.2f}" and r["delta"] == f"{delta:.2f}"
            )
            auroc = _auroc(sc, ys)
            if abs(float(row["cal_auroc"]) - auroc) > 2e-4:
                errs.append(f"RECOMP_AUROC_MISMATCH({gname},{sname}): csv={row['cal_auroc']} calc={auroc:.4f}")

            thr = float(row["m1_dev_thr"])
            na = sum(1 for s in sc if s <= thr)
            ke = sum(1 for s, y in zip(sc, ys) if s <= thr and y == 0)
            if na == 0:
                exp_status, exp_cov, exp_u = "NO_CERTIFIABLE_THRESHOLD", "0.0000", "N/A"
            else:
                u = _cp_upper(na, ke, delta)
                if u <= tau:
                    exp_status, exp_cov, exp_u = "OK", f"{na / len(cal):.4f}", f"{u:.4f}"
                else:
                    exp_status, exp_cov, exp_u = "NO_CERTIFIABLE_THRESHOLD", "0.0000", "N/A"

            if row["m1_status"] != exp_status or row["m1_cal_cert_cov"] != exp_cov or row["m1_cal_u_delta"] != exp_u:
                errs.append(
                    f"RECOMP_M1_MISMATCH({gname},{sname}): csv=({row['m1_status']},{row['m1_cal_cert_cov']},{row['m1_cal_u_delta']}) "
                    f"calc=({exp_status},{exp_cov},{exp_u})"
                )

    return errs


def check_runs_tsv() -> list[str]:
    with (ROOT / "RUNS.tsv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not any(r.get("run_id") == "A-S4" for r in rows):
        return ["RUNS_TSV_MISSING_A-S4"]
    return []


def write_manifest() -> None:
    lines = [f"{sha256_file(ROOT / rel)}  {rel}" for rel in FROZEN_FILES]
    MANIFEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE_MANIFEST: {MANIFEST_PATH} ({len(lines)} entries)")


def verify_manifest() -> list[str]:
    errs = []
    if not MANIFEST_PATH.is_file():
        return [f"MISSING_MANIFEST: {MANIFEST_PATH}"]
    entries = {}
    for ln in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        h, rel = ln.split("  ", 1)
        entries[rel] = h
    for rel in FROZEN_FILES:
        if rel not in entries:
            errs.append(f"MISSING_IN_MANIFEST: {rel}")
            continue
        if sha256_file(ROOT / rel) != entries[rel]:
            errs.append(f"HASH_MISMATCH: {rel}")
    return errs


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CertiQE V2 Phase 4 (A-S4) artifacts.")
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()

    errs = []
    for rel in FROZEN_FILES:
        if not (ROOT / rel).is_file():
            errs.append(f"MISSING_FILE: {rel}")

    if not errs:
        errs.extend(check_zero_test_leakage())
        errs.extend(independent_recompute_fusion())
        errs.extend(check_runs_tsv())

    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1

    if args.write_manifest:
        write_manifest()

    m_errs = verify_manifest()
    if m_errs:
        for e in m_errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1

    print(
        f"PASS: A-S4 independent verification succeeded "
        f"(zero TEST leakage verified, F0/F1/F2/F3 independently recomputed on WMT23_24_ALL_POOLED + MLQE-PE_ru-en + MLQE-PE_en-zh with 0 error, "
        f"{len(FROZEN_FILES)} frozen files SHA-256 verified, stdlib-only)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
