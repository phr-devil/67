#!/usr/bin/env python3
"""Prepare strict DEV/CAL-only sentence & document manifests for A-S3 GPU QE inference.

STRICT ZERO-LEAKAGE GUARANTEES:
  1. Only loads DEV and CAL source_doc_id sets from frozen A-S1 manifests; NEVER touches TEST.
  2. Strips all <v> / </v> MQM error-span annotation tags from source/target before QE scoring
     to prevent annotation markup leakage into QE models.
  3. Deduplicates (subset, source_doc_id, seg_id) to 1 clean (source, target) pair per segment.
  4. Computes locked ground-truth binary labels on DEV/CAL ONLY:
     - Track A: y_true = 1 iff doc_mqm >= -2.0 (primary locked threshold)
     - Track B: y_true = 1 iff doc_z_mean >= 0.0 (locked unified threshold)

Outputs (in data/cache/):
  - dev_cal_segments.tsv  (deduplicated clean segments for GPU inference)
  - dev_cal_docs.tsv      (document-level ground truth on DEV/CAL only)
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
SPLITS_DIR = ROOT / "data" / "splits"
CACHE_DIR = ROOT / "data" / "cache"

SINGLE_SYS_SEED = "CertiQE-A-S2a-SingleSys"
TAG_RE = re.compile(r"</?v>")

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
    ("en-es", "WMT24"): "wmt-mqm-human-evaluation/generalMT2024/mqm_generalMT2024_enes.tsv",
    ("ja-zh", "WMT24"): "wmt-mqm-human-evaluation/generalMT2024/mqm_generalMT2024_jazh.tsv",
}

MLQE_LPS = ["si-en", "ne-en", "et-en", "ro-en", "ru-en", "en-de", "en-zh"]


def clean_text(s: str) -> str:
    return TAG_RE.sub("", s).replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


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


def build_track_a() -> tuple[list[dict], list[dict]]:
    pooled_manifest = json.loads((SPLITS_DIR / "track_a_pooled_splits.json").read_text(encoding="utf-8"))
    seg_rows: list[dict] = []
    doc_rows: list[dict] = []

    for lp in ("en-de", "zh-en", "he-en", "en-es", "ja-zh"):
        sp_obj = pooled_manifest[lp]["splits"]
        # STRICTLY load ONLY DEV and CAL; NEVER touch TEST
        allowed_doc_split: dict[str, str] = {}
        for d in sp_obj["DEV"]:
            allowed_doc_split[d] = "DEV"
        for d in sp_obj["CAL"]:
            allowed_doc_split[d] = "CAL"

        seg_rater_pen: dict[tuple[str, str, str, str], float] = defaultdict(float)
        seg_text_map: dict[tuple[str, str, str], tuple[str, str]] = {}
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
                i_src = idx["source"]
                i_tgt = idx["target"]
                i_cat = idx["category"]
                i_sev = idx["severity"]

                for line in fh:
                    if not line.strip():
                        continue
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) <= max(i_sys, i_doc, i_seg, i_rater, i_src, i_tgt, i_cat, i_sev):
                        continue
                    raw_doc = parts[i_doc].strip()
                    if raw_doc.lower() == "canary":
                        continue
                    pooled_doc = f"{campaign}::{raw_doc}"
                    if pooled_doc not in allowed_doc_split:
                        continue

                    sys_id = parts[i_sys].strip()
                    seg_id = parts[i_seg].strip()
                    rater = parts[i_rater].strip()
                    cat_raw = parts[i_cat].strip()
                    sev_norm = normalize_severity(parts[i_sev])

                    doc_systems[pooled_doc].add(sys_id)
                    seg_rater_pen[(pooled_doc, sys_id, seg_id, rater)] += mqm_penalty(cat_raw, sev_norm)
                    if (pooled_doc, sys_id, seg_id) not in seg_text_map:
                        seg_text_map[(pooled_doc, sys_id, seg_id)] = (
                            clean_text(parts[i_src]),
                            clean_text(parts[i_tgt]),
                        )

        seg_means_by_ds: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for (pdoc, sys_id, seg_id, _rater), pen in seg_rater_pen.items():
            seg_means_by_ds[(pdoc, sys_id)][seg_id].append(pen)

        for pdoc, split_name in sorted(allowed_doc_split.items()):
            campaign = pdoc.split("::", 1)[0]
            cand_systems = sorted(doc_systems[pdoc])
            chosen_sys = min(
                cand_systems,
                key=lambda s: hashlib.sha256(f"{SINGLE_SYS_SEED}|{lp}|{pdoc}|{s}".encode("utf-8")).hexdigest(),
            )
            seg_map = seg_means_by_ds[(pdoc, chosen_sys)]
            doc_mqm = statistics.fmean(statistics.fmean(v) for v in seg_map.values())
            y_true = 1 if doc_mqm >= -2.0 else 0
            tier = "CONTAMINATION_CONTROLLED" if campaign in ("WMT23", "WMT24") else "HISTORICAL"
            subset_single = f"{campaign}_{lp}"

            doc_rows.append(
                {
                    "track": "TrackA-MQM",
                    "benchmark_tier": tier,
                    "subset": subset_single,
                    "pooled_group": f"TrackA_{lp}_pooled" if lp in ("en-de", "zh-en") else subset_single,
                    "lp": lp,
                    "source_doc_id": pdoc,
                    "split": split_name,
                    "selected_system": chosen_sys,
                    "num_segs": len(seg_map),
                    "gold_score": round(doc_mqm, 6),
                    "y_true": y_true,
                }
            )
            for seg_id in sorted(seg_map.keys()):
                src_txt, tgt_txt = seg_text_map[(pdoc, chosen_sys, seg_id)]
                seg_rows.append(
                    {
                        "track": "TrackA-MQM",
                        "subset": subset_single,
                        "lp": lp,
                        "source_doc_id": pdoc,
                        "split": split_name,
                        "seg_id": seg_id,
                        "src": src_txt,
                        "mt": tgt_txt,
                    }
                )

    return seg_rows, doc_rows


def build_track_b() -> tuple[list[dict], list[dict]]:
    mlqe_manifest = json.loads((SPLITS_DIR / "track_b_mlqe_splits.json").read_text(encoding="utf-8"))
    mlqe_base = RAW_DIR / "mlqe-pe" / "data" / "direct-assessments"
    seg_rows: list[dict] = []
    doc_rows: list[dict] = []

    for lp in MLQE_LPS:
        sp_obj = mlqe_manifest[lp]["splits"]
        # STRICTLY load ONLY DEV and CAL; NEVER touch TEST
        allowed_doc_split: dict[str, str] = {}
        for d in sp_obj["DEV"]:
            allowed_doc_split[d] = "DEV"
        for d in sp_obj["CAL"]:
            allowed_doc_split[d] = "CAL"

        doc_z_vals: dict[str, list[float]] = defaultdict(list)
        doc_segs: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

        for part in ("train", "dev", "test"):
            tp = mlqe_base / part / f"{lp}-{part}.tar.gz"
            with tarfile.open(tp, "r:gz") as tf:
                dm = next(m for m in tf.getmembers() if m.name.endswith(".doc_ids"))
                tm = next(m for m in tf.getmembers() if m.name.endswith(".df.short.tsv"))
                dlines = tf.extractfile(dm).read().decode("utf-8", errors="replace").splitlines()
                tlines = tf.extractfile(tm).read().decode("utf-8", errors="replace").splitlines()
                hdr = [c.strip() for c in tlines[0].split("\t")]
                i_idx = hdr.index("index") if "index" in hdr else hdr.index("segid")
                i_orig = hdr.index("original")
                i_trans = hdr.index("translation")
                i_zmean = hdr.index("z_mean")
                data_lines = tlines[1:]
                if len(dlines) == len(data_lines) + 1:
                    dlines = dlines[1:]

                for row_i, (d_raw, row_str) in enumerate(zip(dlines, data_lines)):
                    doc = d_raw.strip()
                    if doc not in allowed_doc_split:
                        continue
                    parts = row_str.split("\t")
                    seg_uid = f"{part}:{parts[i_idx]}:{row_i}"
                    doc_z_vals[doc].append(float(parts[i_zmean]))
                    doc_segs[doc].append((seg_uid, clean_text(parts[i_orig]), clean_text(parts[i_trans])))

        subset = f"MLQE-PE_{lp}"
        for doc, split_name in sorted(allowed_doc_split.items()):
            z_mean = statistics.fmean(doc_z_vals[doc])
            y_true = 1 if z_mean >= 0.0 else 0
            doc_rows.append(
                {
                    "track": "TrackB-MLQE-PE",
                    "benchmark_tier": "HISTORICAL",
                    "subset": subset,
                    "pooled_group": subset,
                    "lp": lp,
                    "source_doc_id": doc,
                    "split": split_name,
                    "selected_system": "MLQE-PE-NMT",
                    "num_segs": len(doc_segs[doc]),
                    "gold_score": round(z_mean, 6),
                    "y_true": y_true,
                }
            )
            for seg_uid, src_txt, mt_txt in doc_segs[doc]:
                seg_rows.append(
                    {
                        "track": "TrackB-MLQE-PE",
                        "subset": subset,
                        "lp": lp,
                        "source_doc_id": doc,
                        "split": split_name,
                        "seg_id": seg_uid,
                        "src": src_txt,
                        "mt": mt_txt,
                    }
                )

    return seg_rows, doc_rows


def main() -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ta_segs, ta_docs = build_track_a()
    tb_segs, tb_docs = build_track_b()

    all_segs = ta_segs + tb_segs
    all_docs = ta_docs + tb_docs

    with (CACHE_DIR / "dev_cal_segments.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_segs[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(all_segs)

    with (CACHE_DIR / "dev_cal_docs.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_docs[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(all_docs)

    print(
        f"DONE: Prepared {len(all_docs)} DEV/CAL docs ({len(ta_docs)} TrackA + {len(tb_docs)} TrackB) "
        f"and {len(all_segs)} clean segments ({len(ta_segs)} TrackA + {len(tb_segs)} TrackB)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
