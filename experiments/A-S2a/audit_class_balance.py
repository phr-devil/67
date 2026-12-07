#!/usr/bin/env python3
"""Zero-leakage DEV/CAL-only label threshold and class balance audit (Phase 2a / A-S2a).

STRICT ZERO-LEAKAGE GUARANTEE:
  - Only loads DEV and CAL document IDs from frozen A-S1 split manifests.
  - TEST split document IDs and labels are NEVER loaded, parsed, or inspected.
Outputs:
  - A-S2a_CLASS_BALANCE_AUDIT.csv
  - data/splits/track_a_single_system_dev_cal.tsv
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
SPLITS_DIR = ROOT / "data" / "splits"

SINGLE_SYS_SEED = "CertiQE-A-S2a-SingleSys"

TRACK_A_CAMPAIGN_FILES = {
    ("en-de", "WMT20"): "wmt-mqm-human-evaluation/newstest2020/ende/mqm_newstest2020_ende.tsv",
    ("en-de", "WMT21"): "wmt-mqm-human-evaluation/newstest2021/ende/mqm_newstest2021_ende.tsv",
    ("en-de", "WMT21-TED"): "wmt-mqm-human-evaluation/ted/ende/mqm_ted_ende.tsv",
    ("en-de", "WMT22"): "wmt-mqm-human-evaluation/generalMT2022/ende/mqm_generalMT2022_ende.tsv",
    ("en-de", "WMT23"): "wmt-mqm-human-evaluation/generalMT2023/ende/mqm_generalMT2023_ende.tsv",
    ("en-de", "WMT24"): "wmt-mqm-human-evaluation/generalMT2024/mqm_generalMT2024_ende.tsv",
    ("zh-en", "WMT20"): "wmt-mqm-human-evaluation/newstest2020/zhen/mqm_newstest2020_zhen.tsv",
    ("zh-en", "WMT21"): "wmt-mqm-human-evaluation/newstest2021/zhen/mqm_newstest2021_zhen.tsv",
    ("zh-en", "WMT21-TED"): "wmt-mqm-human-evaluation/ted/zhen/mqm_ted_zhen.tsv",
    ("zh-en", "WMT22"): "wmt-mqm-human-evaluation/generalMT2022/zhen/mqm_generalMT2022_zhen.tsv",
    ("zh-en", "WMT23"): "wmt-mqm-human-evaluation/generalMT2023/zhen/mqm_generalMT2023_zhen.tsv",
    ("he-en", "WMT23"): "wmt-mqm-human-evaluation/generalMT2023/heen/mqm_generalMT2023_heen.tsv",
}

MLQE_LPS = ["si-en", "ne-en", "et-en", "ro-en", "ru-en", "en-de", "en-zh"]


def normalize_severity(raw: str) -> str:
    s = raw.strip().lower()
    if s in ("", "no-error", "no_error", "none"):
        return "No-error"
    if s == "minor":
        return "Minor"
    if s == "major":
        return "Major"
    if s == "critical":
        return "Critical"
    if s == "neutral":
        return "Neutral"
    return raw.strip()


def mqm_penalty(cat_raw: str, sev_norm: str) -> float:
    cl = cat_raw.strip().lower()
    if cl in ("non-translation!", "non-translation"):
        return -25.0
    if sev_norm in ("No-error", "Neutral"):
        return 0.0
    if sev_norm == "Minor":
        return -0.1 if "punctuation" in cl else -1.0
    if sev_norm == "Major":
        return -5.0
    if sev_norm == "Critical":
        return -25.0
    return 0.0


def audit_track_a_dev_cal() -> tuple[list[dict], list[dict]]:
    pooled_manifest = json.loads((SPLITS_DIR / "track_a_pooled_splits.json").read_text(encoding="utf-8"))
    audit_rows: list[dict] = []
    single_sys_rows: list[dict] = []

    for lp, subset_label in [("en-de", "TrackA_en-de_pooled"), ("zh-en", "TrackA_zh-en_pooled"), ("he-en", "TrackA_WMT23_he-en")]:
        sp_obj = pooled_manifest[lp]["splits"]
        # STRICTLY load ONLY DEV and CAL; NEVER touch TEST
        allowed_doc_split: dict[str, str] = {}
        for d in sp_obj["DEV"]:
            allowed_doc_split[d] = "DEV"
        for d in sp_obj["CAL"]:
            allowed_doc_split[d] = "CAL"

        # (pooled_doc_id, sys_id, seg_id, rater) -> penalty
        seg_rater_pen: dict[tuple[str, str, str, str], float] = defaultdict(float)
        # (pooled_doc_id, sys_id) -> bool (has major/critical/non-translation)
        doc_sys_has_major: dict[tuple[str, str], bool] = defaultdict(bool)
        doc_systems: dict[str, set[str]] = defaultdict(set)

        for campaign in pooled_manifest[lp]["campaigns"]:
            fpath = RAW_DIR / TRACK_A_CAMPAIGN_FILES[(lp, campaign)]
            with fpath.open("r", encoding="utf-8", errors="replace") as fh:
                header = [c.strip() for c in fh.readline().rstrip("\r\n").split("\t")]
                idx = {c: i for i, c in enumerate(header)}
                i_sys = idx["system"]
                i_doc = idx["doc"]
                i_seg = idx.get("globalSegId", idx.get("seg_id", idx.get("docSegId", idx.get("doc_id"))))
                i_rater = idx["rater"]
                i_cat = idx["category"]
                i_sev = idx["severity"]

                for line in fh:
                    if not line.strip():
                        continue
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) <= max(i_sys, i_doc, i_seg, i_rater, i_cat, i_sev):
                        continue
                    raw_doc = parts[i_doc].strip()
                    if raw_doc.lower() == "canary":
                        continue
                    pooled_doc = f"{campaign}::{raw_doc}"
                    # Zero-leakage barrier: skip anything not in DEV or CAL
                    if pooled_doc not in allowed_doc_split:
                        continue
                    sys_id = parts[i_sys].strip()
                    seg_id = parts[i_seg].strip()
                    rater = parts[i_rater].strip()
                    cat_raw = parts[i_cat].strip()
                    sev_norm = normalize_severity(parts[i_sev])

                    doc_systems[pooled_doc].add(sys_id)
                    pen = mqm_penalty(cat_raw, sev_norm)
                    seg_rater_pen[(pooled_doc, sys_id, seg_id, rater)] += pen
                    if sev_norm in ("Major", "Critical") or cat_raw.strip().lower() in ("non-translation!", "non-translation"):
                        doc_sys_has_major[(pooled_doc, sys_id)] = True
                    else:
                        doc_sys_has_major.setdefault((pooled_doc, sys_id), False)

        # Compute doc_mqm per (pooled_doc, sys_id)
        seg_means_by_ds: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for (pdoc, sys_id, seg_id, _rater), pen in seg_rater_pen.items():
            seg_means_by_ds[(pdoc, sys_id)][seg_id].append(pen)

        doc_sys_mqm: dict[str, dict[str, float]] = defaultdict(dict)
        for (pdoc, sys_id), seg_map in seg_means_by_ds.items():
            doc_sys_mqm[pdoc][sys_id] = statistics.fmean(statistics.fmean(v) for v in seg_map.values())

        # Deterministic single-system selection per doc + cluster mean + cluster worst
        single_val: dict[str, tuple[float, bool]] = {}
        cluster_mean_val: dict[str, float] = {}
        cluster_worst_val: dict[str, float] = {}

        for pdoc, split_name in sorted(allowed_doc_split.items()):
            cand_systems = sorted(doc_systems[pdoc])
            chosen_sys = min(
                cand_systems,
                key=lambda s: hashlib.sha256(f"{SINGLE_SYS_SEED}|{lp}|{pdoc}|{s}".encode("utf-8")).hexdigest(),
            )
            c_mqm = doc_sys_mqm[pdoc][chosen_sys]
            c_maj = doc_sys_has_major[(pdoc, chosen_sys)]
            single_val[pdoc] = (c_mqm, c_maj)
            all_mqms = [doc_sys_mqm[pdoc][s] for s in cand_systems]
            cluster_mean_val[pdoc] = statistics.fmean(all_mqms)
            cluster_worst_val[pdoc] = min(all_mqms)

            single_sys_rows.append(
                {
                    "subset": subset_label,
                    "lp": lp,
                    "pooled_doc_id": pdoc,
                    "split": split_name,
                    "selected_system_id": chosen_sys,
                    "num_candidate_systems": len(cand_systems),
                    "doc_mqm": round(c_mqm, 6),
                    "has_major_or_critical": int(c_maj),
                }
            )

        def record_rule(mode: str, rule_name: str, pred_fn) -> None:
            dev_1 = dev_0 = cal_1 = cal_0 = 0
            for pdoc, split_name in allowed_doc_split.items():
                is_pass = bool(pred_fn(pdoc))
                if split_name == "DEV":
                    if is_pass:
                        dev_1 += 1
                    else:
                        dev_0 += 1
                else:
                    if is_pass:
                        cal_1 += 1
                    else:
                        cal_0 += 1
            cal_tot = cal_1 + cal_0
            audit_rows.append(
                {
                    "track": "TrackA-MQM",
                    "subset": subset_label,
                    "lp": lp,
                    "aggregation_mode": mode,
                    "threshold_rule": rule_name,
                    "dev_n_total": dev_1 + dev_0,
                    "dev_n_1_pass": dev_1,
                    "dev_n_0_err": dev_0,
                    "cal_n_total": cal_tot,
                    "cal_n_1_pass": cal_1,
                    "cal_n_0_err": cal_0,
                    "cal_pass_rate": round(cal_1 / cal_tot, 4) if cal_tot else 0.0,
                    "cal_nondeg_alpha_0_10": int(cal_1 >= 9 and cal_0 >= 9),
                    "cal_nondeg_alpha_0_20": int(cal_1 >= 4 and cal_0 >= 4),
                }
            )

        # Single-system rules
        record_rule("deterministic_single_system", "no_major_critical", lambda d: not single_val[d][1])
        for thr in (-1.0, -2.0, -5.0):
            record_rule("deterministic_single_system", f"doc_mqm>={thr}", lambda d, t=thr: single_val[d][0] >= t)
        # Cluster mean rules
        for thr in (-1.0, -2.0, -5.0):
            record_rule("doc_cluster_mean", f"doc_mqm>={thr}", lambda d, t=thr: cluster_mean_val[d] >= t)
        # Cluster worst rules
        for thr in (-1.0, -2.0, -5.0):
            record_rule("doc_cluster_worst", f"doc_mqm>={thr}", lambda d, t=thr: cluster_worst_val[d] >= t)

    return audit_rows, single_sys_rows


def audit_track_b_dev_cal() -> list[dict]:
    mlqe_manifest = json.loads((SPLITS_DIR / "track_b_mlqe_splits.json").read_text(encoding="utf-8"))
    mlqe_base = RAW_DIR / "mlqe-pe" / "data" / "direct-assessments"
    audit_rows: list[dict] = []

    for lp in MLQE_LPS:
        sp_obj = mlqe_manifest[lp]["splits"]
        # STRICTLY load ONLY DEV and CAL; NEVER touch TEST
        allowed_doc_split: dict[str, str] = {}
        for d in sp_obj["DEV"]:
            allowed_doc_split[d] = "DEV"
        for d in sp_obj["CAL"]:
            allowed_doc_split[d] = "CAL"

        doc_z_vals: dict[str, list[float]] = defaultdict(list)
        doc_raw_vals: dict[str, list[float]] = defaultdict(list)

        for part in ("train", "dev", "test"):
            tp = mlqe_base / part / f"{lp}-{part}.tar.gz"
            with tarfile.open(tp, "r:gz") as tf:
                dm = next(m for m in tf.getmembers() if m.name.endswith(".doc_ids"))
                tm = next(m for m in tf.getmembers() if m.name.endswith(".df.short.tsv"))
                dlines = tf.extractfile(dm).read().decode("utf-8", errors="replace").splitlines()
                tlines = tf.extractfile(tm).read().decode("utf-8", errors="replace").splitlines()
                hdr = [c.strip() for c in tlines[0].split("\t")]
                i_mean = hdr.index("mean")
                i_zmean = hdr.index("z_mean")
                data_lines = tlines[1:]
                if len(dlines) == len(data_lines) + 1:
                    dlines = dlines[1:]
                for d_raw, row_str in zip(dlines, data_lines):
                    doc = d_raw.strip()
                    # Zero-leakage barrier: skip anything not in DEV or CAL
                    if doc not in allowed_doc_split:
                        continue
                    parts = row_str.split("\t")
                    doc_raw_vals[doc].append(float(parts[i_mean]))
                    doc_z_vals[doc].append(float(parts[i_zmean]))

        doc_z_mean = {d: statistics.fmean(v) for d, v in doc_z_vals.items()}
        doc_raw_mean = {d: statistics.fmean(v) for d, v in doc_raw_vals.items()}

        rules = [
            ("doc_z_mean>=0.0", lambda d: doc_z_mean[d] >= 0.0),
            ("doc_z_mean>=-0.5", lambda d: doc_z_mean[d] >= -0.5),
            ("doc_raw_mean>=70.0", lambda d: doc_raw_mean[d] >= 70.0),
            ("doc_raw_mean>=80.0", lambda d: doc_raw_mean[d] >= 80.0),
        ]
        for rule_name, pred_fn in rules:
            dev_1 = dev_0 = cal_1 = cal_0 = 0
            for doc, split_name in allowed_doc_split.items():
                is_pass = bool(pred_fn(doc))
                if split_name == "DEV":
                    if is_pass:
                        dev_1 += 1
                    else:
                        dev_0 += 1
                else:
                    if is_pass:
                        cal_1 += 1
                    else:
                        cal_0 += 1
            cal_tot = cal_1 + cal_0
            audit_rows.append(
                {
                    "track": "TrackB-MLQE-PE",
                    "subset": f"MLQE-PE_{lp}",
                    "lp": lp,
                    "aggregation_mode": "doc_mean_da",
                    "threshold_rule": rule_name,
                    "dev_n_total": dev_1 + dev_0,
                    "dev_n_1_pass": dev_1,
                    "dev_n_0_err": dev_0,
                    "cal_n_total": cal_tot,
                    "cal_n_1_pass": cal_1,
                    "cal_n_0_err": cal_0,
                    "cal_pass_rate": round(cal_1 / cal_tot, 4) if cal_tot else 0.0,
                    "cal_nondeg_alpha_0_10": int(cal_1 >= 9 and cal_0 >= 9),
                    "cal_nondeg_alpha_0_20": int(cal_1 >= 4 and cal_0 >= 4),
                }
            )

    return audit_rows


def main() -> int:
    ta_rows, single_sys_rows = audit_track_a_dev_cal()
    tb_rows = audit_track_b_dev_cal()
    all_rows = ta_rows + tb_rows

    out_csv = ROOT / "A-S2a_CLASS_BALANCE_AUDIT.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    sys_tsv = SPLITS_DIR / "track_a_single_system_dev_cal.tsv"
    with sys_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(single_sys_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(single_sys_rows)

    print(f"DONE: {len(all_rows)} class-balance audit rows, {len(single_sys_rows)} single-system DEV/CAL records.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
