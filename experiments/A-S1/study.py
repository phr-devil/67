#!/usr/bin/env python3
"""Phase 1 (A-S1) Data Audit, Source-Document Structure Inventory & Zero-Leakage Split Freeze.

Outputs:
  - A-S1_CORPUS_STATS.csv
  - A-S1_MQM_TAXONOMY_STATS.csv
  - data/splits/all_doc_splits.tsv
  - data/splits/track_a_splits.json
  - data/splits/track_a_pooled_splits.json
  - data/splits/track_b_mlqe_splits.json
  - data/licenses/*
  - experiments/A-S1/summary.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import statistics
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
SPLITS_DIR = ROOT / "data" / "splits"
LICENSES_DIR = ROOT / "data" / "licenses"
OUT_DIR = Path(__file__).resolve().parent

SPLIT_SEED = "CertiQE-A-S1-20261204"

# Primary Track A MQM TSVs (16 campaign x LP subsets)
TRACK_A_FILES = [
    ("WMT20", "en-de", "wmt-mqm-human-evaluation/newstest2020/ende/mqm_newstest2020_ende.tsv"),
    ("WMT20", "zh-en", "wmt-mqm-human-evaluation/newstest2020/zhen/mqm_newstest2020_zhen.tsv"),
    ("WMT21", "en-de", "wmt-mqm-human-evaluation/newstest2021/ende/mqm_newstest2021_ende.tsv"),
    ("WMT21", "zh-en", "wmt-mqm-human-evaluation/newstest2021/zhen/mqm_newstest2021_zhen.tsv"),
    ("WMT21-TED", "en-de", "wmt-mqm-human-evaluation/ted/ende/mqm_ted_ende.tsv"),
    ("WMT21-TED", "zh-en", "wmt-mqm-human-evaluation/ted/zhen/mqm_ted_zhen.tsv"),
    ("WMT22", "en-de", "wmt-mqm-human-evaluation/generalMT2022/ende/mqm_generalMT2022_ende.tsv"),
    ("WMT22", "en-ru", "wmt-mqm-human-evaluation/generalMT2022/enru/mqm_generalMT2022_enru.tsv"),
    ("WMT22", "en-zh", "wmt-mqm-human-evaluation/generalMT2022/enzh/mqm_generalMT2022_enzh.tsv"),
    ("WMT22", "zh-en", "wmt-mqm-human-evaluation/generalMT2022/zhen/mqm_generalMT2022_zhen.tsv"),
    ("WMT23", "en-de", "wmt-mqm-human-evaluation/generalMT2023/ende/mqm_generalMT2023_ende.tsv"),
    ("WMT23", "he-en", "wmt-mqm-human-evaluation/generalMT2023/heen/mqm_generalMT2023_heen.tsv"),
    ("WMT23", "zh-en", "wmt-mqm-human-evaluation/generalMT2023/zhen/mqm_generalMT2023_zhen.tsv"),
    ("WMT24", "en-de", "wmt-mqm-human-evaluation/generalMT2024/mqm_generalMT2024_ende.tsv"),
    ("WMT24", "en-es", "wmt-mqm-human-evaluation/generalMT2024/mqm_generalMT2024_enes.tsv"),
    ("WMT24", "ja-zh", "wmt-mqm-human-evaluation/generalMT2024/mqm_generalMT2024_jazh.tsv"),
]

MLQE_LPS = ["si-en", "ne-en", "et-en", "ro-en", "ru-en", "en-de", "en-zh"]
WMT23_T1_LPS = ["en-gu", "en-hi", "en-ta", "en-te"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


def normalize_category_top(raw: str) -> str:
    c = raw.strip()
    cl = c.lower()
    if cl in ("", "no-error", "no_error", "none"):
        return "No-error"
    if "/" in c:
        top = c.split("/", 1)[0].strip().lower()
    else:
        top = cl
    # Map lowercase leaf names used in WMT23 he-en etc. to MQM top-level categories
    mapping = {
        "accuracy": "Accuracy",
        "mistranslation": "Accuracy",
        "omission": "Accuracy",
        "addition": "Accuracy",
        "untranslated": "Accuracy",
        "source language content": "Accuracy",
        "wrong_named_entity": "Accuracy",
        "mt_hallucination": "Accuracy",
        "do_not_translate": "Accuracy",
        "culture-specific_reference": "Accuracy",
        "fluency": "Fluency",
        "grammar": "Fluency",
        "spelling": "Fluency",
        "punctuation": "Fluency",
        "register": "Fluency",
        "inconsistency": "Fluency",
        "character encoding": "Fluency",
        "typography": "Fluency",
        "agreement": "Fluency",
        "word_order": "Fluency",
        "capitalization": "Fluency",
        "whitespace": "Fluency",
        "markup_tag": "Fluency",
        "wrong_language_variety": "Fluency",
        "terminology": "Terminology",
        "wrong_term": "Terminology",
        "style": "Style",
        "awkward": "Style",
        "unnatural_flow": "Style",
        "lacks_creativity": "Style",
        "locale convention": "Locale convention",
        "locale": "Locale convention",
        "currency_format": "Locale convention",
        "measurement_format": "Locale convention",
        "date_time_format": "Locale convention",
        "number_format": "Locale convention",
        "non-translation!": "Non-translation",
        "non-translation": "Non-translation",
        "other": "Other",
        "source issue": "Source issue",
        "source_issue": "Source issue",
    }
    return mapping.get(top, c.split("/", 1)[0].strip() if "/" in c else c)


def mqm_penalty(cat_raw: str, sev_norm: str) -> float:
    """Standard Freitag et al. (2021) MQM weighting:
    Minor = -1 (Fluency/Punctuation Minor = -0.1), Major = -5,
    Critical / Non-translation = -25, Neutral / No-error = 0.
    """
    cl = cat_raw.strip().lower()
    if cl in ("non-translation!", "non-translation"):
        return -25.0
    if sev_norm in ("No-error", "Neutral"):
        return 0.0
    if sev_norm == "Minor":
        if "punctuation" in cl:
            return -0.1
        return -1.0
    if sev_norm == "Major":
        return -5.0
    if sev_norm == "Critical":
        return -25.0
    return 0.0


def deterministic_doc_split(
    doc_ids: list[str], namespace: str, ratios: tuple[float, float, float] = (0.20, 0.40, 0.40)
) -> dict[str, str]:
    """Deterministically partition unique doc_ids into DEV / CAL / TEST with zero overlap."""
    ordered = sorted(
        set(doc_ids),
        key=lambda d: hashlib.sha256(f"{SPLIT_SEED}|{namespace}|{d}".encode("utf-8")).hexdigest(),
    )
    n = len(ordered)
    if n < 3:
        return {d: "TEST" for d in ordered}
    n_dev = max(1, int(round(n * ratios[0])))
    n_cal = max(1, int(round(n * ratios[1])))
    if n_dev + n_cal >= n:
        n_dev = max(1, n // 5)
        n_cal = max(1, (n - n_dev) // 2)
    mapping: dict[str, str] = {}
    for i, d in enumerate(ordered):
        if i < n_dev:
            mapping[d] = "DEV"
        elif i < n_dev + n_cal:
            mapping[d] = "CAL"
        else:
            mapping[d] = "TEST"
    return mapping


def quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"min": 0.0, "p10": 0.0, "p25": 0.0, "median": 0.0, "p75": 0.0, "p90": 0.0, "max": 0.0, "mean": 0.0}
    s = sorted(vals)
    n = len(s)

    def pct(p: float) -> float:
        idx = p * (n - 1)
        lo = math.floor(idx)
        hi = math.ceil(idx)
        if lo == hi:
            return s[lo]
        return s[lo] + (s[hi] - s[lo]) * (idx - lo)

    return {
        "min": round(s[0], 4),
        "p10": round(pct(0.10), 4),
        "p25": round(pct(0.25), 4),
        "median": round(pct(0.50), 4),
        "p75": round(pct(0.75), 4),
        "p90": round(pct(0.90), 4),
        "max": round(s[-1], 4),
        "mean": round(statistics.fmean(s), 4),
    }


def audit_track_a():
    corpus_rows = []
    taxonomy_rows = []
    split_records = []
    per_subset_splits = {}
    pooled_docs_by_lp: dict[str, dict[str, dict]] = defaultdict(dict)
    cross_year_overlaps: dict[str, list[str]] = {}
    seen_docs_by_lp_year: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    for campaign, lp, rel_path in TRACK_A_FILES:
        fpath = RAW_DIR / rel_path
        subset_id = f"{campaign}_{lp}"
        doc_source_segs: dict[str, set[str]] = defaultdict(set)
        systems: set[str] = set()
        doc_sys_pairs: set[tuple[str, str]] = set()
        doc_sys_segs: dict[tuple[str, str], set[str]] = defaultdict(set)
        # (doc, sys, seg, rater) -> summed penalty
        seg_rater_penalties: dict[tuple[str, str, str, str], float] = defaultdict(float)
        cat_top_counts: Counter[str] = Counter()
        sub_focus_counts: Counter[str] = Counter()
        sev_counts: Counter[str] = Counter()
        raw_rows = 0
        canary_rows = 0

        with fpath.open("r", encoding="utf-8", errors="replace") as fh:
            header = fh.readline().rstrip("\r\n").split("\t")
            col_idx = {name.strip(): i for i, name in enumerate(header)}
            # Determine schema
            if "document_id" in col_idx:
                i_sys = col_idx["system_id"]
                i_doc = col_idx["document_id"]
                i_seg = col_idx["doc_segment_id"]
                i_rater = col_idx["rater_id"]
                i_cat = col_idx["category"]
                i_sev = col_idx["severity"]
            else:
                i_sys = col_idx["system"]
                i_doc = col_idx["doc"]
                i_seg = col_idx.get("globalSegId", col_idx.get("seg_id", col_idx.get("docSegId", col_idx.get("doc_id"))))
                i_rater = col_idx["rater"]
                i_cat = col_idx["category"]
                i_sev = col_idx["severity"]

            for line in fh:
                if not line.strip():
                    continue
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) <= max(i_sys, i_doc, i_seg, i_rater, i_cat, i_sev):
                    continue
                doc = parts[i_doc].strip()
                if doc.lower() == "canary":
                    canary_rows += 1
                    continue
                raw_rows += 1
                sys_id = parts[i_sys].strip()
                seg_id = parts[i_seg].strip()
                rater = parts[i_rater].strip()
                cat_raw = parts[i_cat].strip()
                sev_raw = parts[i_sev].strip()

                doc_source_segs[doc].add(seg_id)
                systems.add(sys_id)
                doc_sys_pairs.add((doc, sys_id))
                doc_sys_segs[(doc, sys_id)].add(seg_id)

                sev_norm = normalize_severity(sev_raw)
                cat_top = normalize_category_top(cat_raw)
                sev_counts[sev_norm] += 1
                cat_top_counts[cat_top] += 1

                cl = cat_raw.lower()
                if "terminology" in cl or cl == "wrong_term":
                    sub_focus_counts["Terminology"] += 1
                if "register" in cl:
                    sub_focus_counts["Register"] += 1
                if "style" in cl or "awkward" in cl or cl in ("unnatural_flow", "lacks_creativity"):
                    sub_focus_counts["Style/Awkward"] += 1
                if "inconsistency" in cl:
                    sub_focus_counts["Inconsistency"] += 1
                if "coreference" in cl or "coherence" in cl:
                    sub_focus_counts["Explicit_Coref_Coherence"] += 1
                if "sentiment" in cl or "pragmatic" in cl:
                    sub_focus_counts["Explicit_Sentiment_Pragmatic"] += 1

                pen = mqm_penalty(cat_raw, sev_norm)
                seg_rater_penalties[(doc, sys_id, seg_id, rater)] += pen

        # Compute doc-level MQM mean score per (doc, system)
        # First average over raters per (doc, sys, seg), then average over segs in (doc, sys)
        seg_scores_by_doc_sys: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for (doc, sys_id, seg_id, _rater), pen in seg_rater_penalties.items():
            seg_scores_by_doc_sys[(doc, sys_id)][seg_id].append(pen)

        doc_mqm_scores: list[float] = []
        zero_err_docs = 0
        for ds_key, seg_map in seg_scores_by_doc_sys.items():
            seg_means = [statistics.fmean(v) for v in seg_map.values()]
            d_mean = statistics.fmean(seg_means)
            doc_mqm_scores.append(d_mean)
            if d_mean == 0.0:
                zero_err_docs += 1

        q = quantiles(doc_mqm_scores)
        sents_per_doc = [len(v) for v in doc_source_segs.values()]
        total_sys_segs = sum(len(v) for v in doc_sys_segs.values())
        total_unique_src_segs = sum(sents_per_doc)
        multi_sent_docs = sum(1 for c in sents_per_doc if c >= 2)

        # Deterministic doc-level split for this subset
        doc_split_map = deterministic_doc_split(list(doc_source_segs.keys()), namespace=f"TrackA:{subset_id}")
        per_subset_splits[subset_id] = {
            "campaign": campaign,
            "lp": lp,
            "source_file": rel_path,
            "unique_source_docs": len(doc_source_segs),
            "counts": dict(Counter(doc_split_map.values())),
            "splits": {
                sp: sorted(d for d, s in doc_split_map.items() if s == sp) for sp in ("DEV", "CAL", "TEST")
            },
        }
        doc_sys_count = Counter(d for d, _ in doc_sys_pairs)
        for d, sp in sorted(doc_split_map.items()):
            split_records.append(
                {
                    "track": "TrackA-MQM",
                    "subset": subset_id,
                    "lp": lp,
                    "source_doc_id": d,
                    "split": sp,
                    "num_source_sents": len(doc_source_segs[d]),
                    "num_systems": doc_sys_count[d],
                }
            )
            seen_docs_by_lp_year[lp][campaign].add(d)
            pooled_key = f"{campaign}::{d}"
            pooled_docs_by_lp[lp][pooled_key] = {
                "campaign": campaign,
                "raw_doc_id": d,
                "num_source_sents": len(doc_source_segs[d]),
                "num_systems": doc_sys_count[d],
            }

        corpus_rows.append(
            {
                "track": "TrackA-MQM",
                "subset": subset_id,
                "campaign": campaign,
                "lp": lp,
                "license": "Apache-2.0",
                "doc_id_status": "COMPLETE_MULTI_SENT" if multi_sent_docs / max(1, len(sents_per_doc)) >= 0.5 else "COMPLETE_SHORT_DOC",
                "recommendation": "KEEP_PRIMARY",
                "unique_source_docs": len(doc_source_segs),
                "multi_sent_docs": multi_sent_docs,
                "single_sent_docs": len(sents_per_doc) - multi_sent_docs,
                "unique_systems": len(systems),
                "total_doc_system_pairs": len(doc_sys_pairs),
                "total_unique_source_sents": total_unique_src_segs,
                "total_system_sents": total_sys_segs,
                "total_raw_rows": raw_rows,
                "canary_rows_excluded": canary_rows,
                "mean_sents_per_doc": round(statistics.fmean(sents_per_doc), 2) if sents_per_doc else 0.0,
                "min_sents_per_doc": min(sents_per_doc) if sents_per_doc else 0,
                "max_sents_per_doc": max(sents_per_doc) if sents_per_doc else 0,
                "doc_mqm_mean": q["mean"],
                "doc_mqm_p10": q["p10"],
                "doc_mqm_p25": q["p25"],
                "doc_mqm_median": q["median"],
                "doc_mqm_p75": q["p75"],
                "doc_mqm_p90": q["p90"],
                "doc_mqm_zero_err_frac": round(zero_err_docs / max(1, len(doc_mqm_scores)), 4),
                "notes": f"DEV={per_subset_splits[subset_id]['counts'].get('DEV',0)}/CAL={per_subset_splits[subset_id]['counts'].get('CAL',0)}/TEST={per_subset_splits[subset_id]['counts'].get('TEST',0)}",
            }
        )

        taxonomy_rows.append(
            {
                "subset": subset_id,
                "campaign": campaign,
                "lp": lp,
                "total_rows": raw_rows,
                "cat_Accuracy": cat_top_counts["Accuracy"],
                "cat_Fluency": cat_top_counts["Fluency"],
                "cat_Terminology": cat_top_counts["Terminology"],
                "cat_Style": cat_top_counts["Style"],
                "cat_Locale": cat_top_counts["Locale convention"],
                "cat_NonTranslation": cat_top_counts["Non-translation"],
                "cat_Other": cat_top_counts["Other"],
                "cat_NoError": cat_top_counts["No-error"],
                "sub_Register": sub_focus_counts["Register"],
                "sub_StyleAwkward": sub_focus_counts["Style/Awkward"],
                "sub_Inconsistency": sub_focus_counts["Inconsistency"],
                "sub_ExplicitCorefCoherence": sub_focus_counts["Explicit_Coref_Coherence"],
                "sub_ExplicitSentimentPragmatic": sub_focus_counts["Explicit_Sentiment_Pragmatic"],
                "sev_Minor": sev_counts["Minor"],
                "sev_Major": sev_counts["Major"],
                "sev_Critical": sev_counts["Critical"],
                "sev_Neutral": sev_counts["Neutral"],
                "sev_NoError": sev_counts["No-error"],
            }
        )

    # Check cross-year raw doc_id overlap within each LP and build pooled splits
    pooled_splits = {}
    for lp, year_map in sorted(seen_docs_by_lp_year.items()):
        years = sorted(year_map.keys())
        overlaps = []
        for i in range(len(years)):
            for j in range(i + 1, len(years)):
                inter = year_map[years[i]] & year_map[years[j]]
                if inter:
                    overlaps.append(f"{years[i]}&{years[j]}:{len(inter)}")
        cross_year_overlaps[lp] = overlaps
        all_keys = sorted(pooled_docs_by_lp[lp].keys())
        sp_map = deterministic_doc_split(all_keys, namespace=f"TrackA-Pooled:{lp}")
        pooled_splits[lp] = {
            "campaigns": years,
            "unique_pooled_docs": len(all_keys),
            "raw_doc_id_cross_year_overlaps": overlaps,
            "counts": dict(Counter(sp_map.values())),
            "splits": {sp: sorted(k for k, s in sp_map.items() if s == sp) for sp in ("DEV", "CAL", "TEST")},
        }

    return corpus_rows, taxonomy_rows, split_records, per_subset_splits, pooled_splits, cross_year_overlaps


def audit_track_b():
    corpus_rows = []
    split_records = []
    mlqe_splits = {}

    # 1. MLQE-PE direct-assessments (7 LPs across train/dev/test)
    mlqe_base = RAW_DIR / "mlqe-pe" / "data" / "direct-assessments"
    for lp in MLQE_LPS:
        lp_code = lp.replace("-", "")
        split_doc_sets: dict[str, set[str]] = {}
        doc_sent_counts: Counter[str] = Counter()
        total_rows = 0
        for part in ("train", "dev", "test"):
            tar_path = mlqe_base / part / f"{lp}-{part}.tar.gz"
            with tarfile.open(tar_path, "r:gz") as tf:
                doc_member = next((m for m in tf.getmembers() if m.name.endswith(".doc_ids")), None)
                tsv_member = next((m for m in tf.getmembers() if m.name.endswith(".df.short.tsv")), None)
                doc_lines = (
                    tf.extractfile(doc_member).read().decode("utf-8", errors="replace").splitlines()
                    if doc_member
                    else []
                )
                tsv_lines = (
                    tf.extractfile(tsv_member).read().decode("utf-8", errors="replace").splitlines()
                    if tsv_member
                    else []
                )
                n_tsv = max(0, len(tsv_lines) - 1)
                if len(doc_lines) == n_tsv + 1:
                    doc_lines = doc_lines[1:]
                total_rows += n_tsv
                split_doc_sets[part] = set(d.strip() for d in doc_lines if d.strip())
                for d in doc_lines:
                    ds = d.strip()
                    if ds:
                        doc_sent_counts[ds] += 1

        overlap_td = len(split_doc_sets["train"] & split_doc_sets["dev"])
        overlap_tt = len(split_doc_sets["train"] & split_doc_sets["test"])
        overlap_dt = len(split_doc_sets["dev"] & split_doc_sets["test"])
        counts_list = list(doc_sent_counts.values())
        multi_docs = sum(1 for c in counts_list if c >= 2)
        single_docs = sum(1 for c in counts_list if c == 1)
        mean_spd = round(statistics.fmean(counts_list), 2) if counts_list else 0.0
        # Determine status: if >80% docs are single-sentence, classify as DEGENERATE_SINGLE_SENT
        if not counts_list:
            status = "MISSING_DOC_ID"
            rec = "DROP_NO_DOC_ID"
        elif single_docs / len(counts_list) > 0.80:
            status = "DEGENERATE_MOSTLY_SINGLE_SENT"
            rec = "KEEP_WITH_RE_SPLIT_CAVEAT"
        else:
            status = "COMPLETE_MULTI_SENT"
            rec = "KEEP_RE_SPLIT_ZERO_LEAKAGE"

        # Build zero-leakage re-split on unique doc_ids pooled across train/dev/test
        doc_sp_map = deterministic_doc_split(list(doc_sent_counts.keys()), namespace=f"TrackB-MLQE:{lp}")
        mlqe_splits[lp] = {
            "lp": lp,
            "unique_source_docs": len(doc_sent_counts),
            "upstream_split_doc_overlaps": {
                "train_dev": overlap_td,
                "train_test": overlap_tt,
                "dev_test": overlap_dt,
            },
            "counts": dict(Counter(doc_sp_map.values())),
            "splits": {sp: sorted(d for d, s in doc_sp_map.items() if s == sp) for sp in ("DEV", "CAL", "TEST")},
        }
        for d, sp in sorted(doc_sp_map.items()):
            split_records.append(
                {
                    "track": "TrackB-MLQE-PE",
                    "subset": f"MLQE-PE_{lp}",
                    "lp": lp,
                    "source_doc_id": d,
                    "split": sp,
                    "num_source_sents": doc_sent_counts[d],
                    "num_systems": 1,
                }
            )

        corpus_rows.append(
            {
                "track": "TrackB-MLQE-PE",
                "subset": f"MLQE-PE_{lp}",
                "campaign": "MLQE-PE(train+dev+test)",
                "lp": lp,
                "license": "CC0-1.0",
                "doc_id_status": status,
                "recommendation": rec,
                "unique_source_docs": len(doc_sent_counts),
                "multi_sent_docs": multi_docs,
                "single_sent_docs": single_docs,
                "unique_systems": 1,
                "total_doc_system_pairs": len(doc_sent_counts),
                "total_unique_source_sents": total_rows,
                "total_system_sents": total_rows,
                "total_raw_rows": total_rows,
                "canary_rows_excluded": 0,
                "mean_sents_per_doc": mean_spd,
                "min_sents_per_doc": min(counts_list) if counts_list else 0,
                "max_sents_per_doc": max(counts_list) if counts_list else 0,
                "doc_mqm_mean": "",
                "doc_mqm_p10": "",
                "doc_mqm_p25": "",
                "doc_mqm_median": "",
                "doc_mqm_p75": "",
                "doc_mqm_p90": "",
                "doc_mqm_zero_err_frac": "",
                "notes": f"upstream_leakage(tr&dev={overlap_td},tr&te={overlap_tt},dev&te={overlap_dt}); re-split DEV={mlqe_splits[lp]['counts'].get('DEV',0)}/CAL={mlqe_splits[lp]['counts'].get('CAL',0)}/TEST={mlqe_splits[lp]['counts'].get('TEST',0)}",
            }
        )

    # 2. WMT23 QE Task 1 (Indic low-resource DA: en-gu, en-hi, en-ta, en-te)
    t1_base = RAW_DIR / "wmt-qe-2023-data" / "task_1"
    for lp in WMT23_T1_LPS:
        lp_dir = t1_base / lp
        total_rows = 0
        cols_seen = set()
        for f in sorted(lp_dir.glob("*.tsv")):
            with f.open("r", encoding="utf-8", errors="replace") as fh:
                hdr = fh.readline().rstrip("\r\n").split("\t")
                cols_seen.update(hdr)
                for line in fh:
                    if line.strip():
                        total_rows += 1
        has_doc = any("doc" in c.lower() for c in cols_seen)
        corpus_rows.append(
            {
                "track": "TrackB-WMT23-QE-T1",
                "subset": f"WMT23-QE-T1_{lp}",
                "campaign": "WMT23-QE-T1(train+dev)",
                "lp": lp,
                "license": "NO_REPO_LICENSE_FILE (WMT/CC-BY-4.0 paper)",
                "doc_id_status": "MISSING_DOC_ID" if not has_doc else "HAS_DOC_ID",
                "recommendation": "DROP_NO_DOC_ID",
                "unique_source_docs": 0,
                "multi_sent_docs": 0,
                "single_sent_docs": 0,
                "unique_systems": 1,
                "total_doc_system_pairs": 0,
                "total_unique_source_sents": total_rows,
                "total_system_sents": total_rows,
                "total_raw_rows": total_rows,
                "canary_rows_excluded": 0,
                "mean_sents_per_doc": 0.0,
                "min_sents_per_doc": 0,
                "max_sents_per_doc": 0,
                "doc_mqm_mean": "",
                "doc_mqm_p10": "",
                "doc_mqm_p25": "",
                "doc_mqm_median": "",
                "doc_mqm_p75": "",
                "doc_mqm_p90": "",
                "doc_mqm_zero_err_frac": "",
                "notes": f"columns={','.join(sorted(cols_seen))}; no doc_id column",
            }
        )

    # 3. WMT23 QE Task 2 (Error span detection — derived from WMT20-22 MQM)
    t2_base = RAW_DIR / "wmt-qe-2023-data" / "task_2"
    for split_dir in ("train", "dev"):
        for f in sorted((t2_base / split_dir).glob("*_processed.tsv")):
            doc_segs: dict[str, set[str]] = defaultdict(set)
            systems: set[str] = set()
            doc_sys: set[tuple[str, str]] = set()
            total_rows = 0
            with f.open("r", encoding="utf-8", errors="replace") as fh:
                first_line = fh.readline().rstrip("\r\n")
                first_parts = first_line.split("\t")
                if first_parts[0].strip() == "mt_system":
                    idx = {c: i for i, c in enumerate(first_parts)}
                    i_sys, i_doc, i_seg = idx["mt_system"], idx["doc_id"], idx["seg_id"]
                    pending = []
                else:
                    i_sys, i_doc, i_seg = 0, 1, 2
                    pending = [first_line]
                for line in pending + list(fh):
                    if not line.strip():
                        continue
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) <= max(i_sys, i_doc, i_seg):
                        continue
                    total_rows += 1
                    d = parts[i_doc].strip()
                    s = parts[i_sys].strip()
                    seg = parts[i_seg].strip()
                    doc_segs[d].add(seg)
                    systems.add(s)
                    doc_sys.add((d, s))
            counts = [len(v) for v in doc_segs.values()]
            multi = sum(1 for c in counts if c >= 2)
            # Infer lp from filename
            name = f.stem.replace("_processed", "")
            corpus_rows.append(
                {
                    "track": "TrackB-WMT23-QE-T2",
                    "subset": f"WMT23-QE-T2_{split_dir}_{name}",
                    "campaign": f"WMT23-QE-T2({split_dir})",
                    "lp": next((x for x in ("en-de", "zh-en", "en-ru") if x in name), "unknown"),
                    "license": "NO_REPO_LICENSE_FILE (derived from Apache-2.0 WMT MQM)",
                    "doc_id_status": "COMPLETE_MULTI_SENT" if multi / max(1, len(counts)) >= 0.5 else "COMPLETE_SHORT_DOC",
                    "recommendation": "REDUNDANT_WITH_TRACK_A_MQM",
                    "unique_source_docs": len(doc_segs),
                    "multi_sent_docs": multi,
                    "single_sent_docs": len(counts) - multi,
                    "unique_systems": len(systems),
                    "total_doc_system_pairs": len(doc_sys),
                    "total_unique_source_sents": sum(counts),
                    "total_system_sents": total_rows,
                    "total_raw_rows": total_rows,
                    "canary_rows_excluded": 0,
                    "mean_sents_per_doc": round(statistics.fmean(counts), 2) if counts else 0.0,
                    "min_sents_per_doc": min(counts) if counts else 0,
                    "max_sents_per_doc": max(counts) if counts else 0,
                    "doc_mqm_mean": "",
                    "doc_mqm_p10": "",
                    "doc_mqm_p25": "",
                    "doc_mqm_median": "",
                    "doc_mqm_p75": "",
                    "doc_mqm_p90": "",
                    "doc_mqm_zero_err_frac": "",
                    "notes": "Derived from WMT20-22 MQM with severity-only spans; superseded by Track A full MQM",
                }
            )

    # 4. WMT24 QE Task 3 (en_hi, en_ta plain parallel text, no doc_id)
    t3_base = RAW_DIR / "wmt-qe-2024-data" / "train_dev" / "Task_3"
    for lp_dir_name, lp in [("en_hi_train_dev", "en-hi"), ("en_ta_train_dev", "en-ta")]:
        total_rows = 0
        for part in ("train", "dev"):
            src_f = t3_base / lp_dir_name / part / f"{part}.src"
            if src_f.is_file():
                total_rows += sum(1 for ln in src_f.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
        corpus_rows.append(
            {
                "track": "TrackB-WMT24-QE-T3",
                "subset": f"WMT24-QE-T3_{lp}",
                "campaign": "WMT24-QE-T3(train+dev)",
                "lp": lp,
                "license": "NO_REPO_LICENSE_FILE (WMT/CC-BY-4.0 paper)",
                "doc_id_status": "MISSING_DOC_ID",
                "recommendation": "DROP_NO_DOC_ID",
                "unique_source_docs": 0,
                "multi_sent_docs": 0,
                "single_sent_docs": 0,
                "unique_systems": 1,
                "total_doc_system_pairs": 0,
                "total_unique_source_sents": total_rows,
                "total_system_sents": total_rows,
                "total_raw_rows": total_rows,
                "canary_rows_excluded": 0,
                "mean_sents_per_doc": 0.0,
                "min_sents_per_doc": 0,
                "max_sents_per_doc": 0,
                "doc_mqm_mean": "",
                "doc_mqm_p10": "",
                "doc_mqm_p25": "",
                "doc_mqm_median": "",
                "doc_mqm_p75": "",
                "doc_mqm_p90": "",
                "doc_mqm_zero_err_frac": "",
                "notes": "Plain parallel src/mt/pe/da_scores files; no doc_id metadata",
            }
        )

    return corpus_rows, split_records, mlqe_splits


def archive_licenses() -> dict[str, dict]:
    LICENSES_DIR.mkdir(parents=True, exist_ok=True)
    license_info = {}
    repos = [
        ("wmt-mqm-human-evaluation", "Apache-2.0"),
        ("mlqe-pe", "CC0-1.0"),
        ("wmt-qe-2023-data", "MISSING_IN_REPO"),
        ("wmt-qe-2024-data", "MISSING_IN_REPO"),
    ]
    for repo, declared in repos:
        src = RAW_DIR / repo / "LICENSE"
        if src.is_file():
            dst = LICENSES_DIR / f"{repo}.LICENSE.txt"
            shutil.copyfile(src, dst)
            license_info[repo] = {
                "status": "ARCHIVED",
                "declared": declared,
                "path": str(dst.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(dst),
            }
        else:
            note = LICENSES_DIR / f"{repo}.LICENSE_MISSING_NOTE.txt"
            note.write_text(
                f"Repository: {repo}\n"
                f"Status: No LICENSE file exists in the upstream repository root.\n"
                f"Audit Note: README / ACL Findings paper references WMT shared task / CC-BY-4.0 terms, "
                f"but formal LICENSE file is absent in git tree.\n",
                encoding="utf-8",
            )
            license_info[repo] = {
                "status": "MISSING_IN_REPO",
                "declared": declared,
                "path": str(note.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(note),
            }
    return license_info


def main() -> int:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    lic_info = archive_licenses()

    ta_corpus, ta_tax, ta_split_recs, ta_splits, ta_pooled, ta_overlaps = audit_track_a()
    tb_corpus, tb_split_recs, mlqe_splits = audit_track_b()

    all_corpus = ta_corpus + tb_corpus
    all_splits = ta_split_recs + tb_split_recs

    # Write A-S1_CORPUS_STATS.csv
    corpus_csv = ROOT / "A-S1_CORPUS_STATS.csv"
    with corpus_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_corpus[0].keys()))
        w.writeheader()
        w.writerows(all_corpus)

    # Write A-S1_MQM_TAXONOMY_STATS.csv
    tax_csv = ROOT / "A-S1_MQM_TAXONOMY_STATS.csv"
    with tax_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ta_tax[0].keys()))
        w.writeheader()
        w.writerows(ta_tax)

    # Write data/splits/all_doc_splits.tsv
    splits_tsv = SPLITS_DIR / "all_doc_splits.tsv"
    with splits_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_splits[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(all_splits)

    # Write JSON split manifests
    (SPLITS_DIR / "track_a_splits.json").write_text(
        json.dumps(ta_splits, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (SPLITS_DIR / "track_a_pooled_splits.json").write_text(
        json.dumps(ta_pooled, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (SPLITS_DIR / "track_b_mlqe_splits.json").write_text(
        json.dumps(mlqe_splits, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    summary = {
        "split_seed": SPLIT_SEED,
        "licenses": lic_info,
        "track_a_subset_count": len(ta_corpus),
        "track_b_subset_count": len(tb_corpus),
        "track_a_pooled_summary": {
            lp: {
                "campaigns": v["campaigns"],
                "unique_pooled_docs": v["unique_pooled_docs"],
                "raw_overlaps": v["raw_doc_id_cross_year_overlaps"],
                "counts": v["counts"],
            }
            for lp, v in ta_pooled.items()
        },
        "mlqe_upstream_leakage": {
            lp: v["upstream_split_doc_overlaps"] for lp, v in mlqe_splits.items()
        },
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"DONE: {len(all_corpus)} corpus rows, {len(ta_tax)} taxonomy rows, {len(all_splits)} split doc rows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
