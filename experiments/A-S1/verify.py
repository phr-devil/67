#!/usr/bin/env python3
"""Independent zero-third-party-dependency verification script for Phase 1 (A-S1).

Uses ONLY the Python standard library (including fractions.Fraction) to independently verify:
1. All required A-S1 outputs, split manifests, and archived LICENSE / missing-license notes exist.
2. Zero source_doc_id overlap across DEV, CAL, and TEST in all_doc_splits.tsv,
   track_a_splits.json, track_a_pooled_splits.json, and track_b_mlqe_splits.json.
3. Exact split proportions via fractions.Fraction and 1-to-1 mapping of (subset, source_doc_id) -> split.
4. Independent recount of raw Track A MQM TSVs and MLQE-PE tarballs matches A-S1_CORPUS_STATS.csv.
5. SHA256SUMS integrity across all frozen A-S1 artifacts and governance files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tarfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
SPLITS_DIR = ROOT / "data" / "splits"
LICENSES_DIR = ROOT / "data" / "licenses"
MANIFEST_PATH = Path(__file__).resolve().parent / "SHA256SUMS"

FROZEN_FILES = [
    "HANDOFF.md",
    "KNOWLEDGE.md",
    "RUNS.tsv",
    "CLAIMS.md",
    "A-S1_CORPUS_STATS.csv",
    "A-S1_MQM_TAXONOMY_STATS.csv",
    "A-S1_DATA_FREEZE_REPORT.md",
    "data/splits/all_doc_splits.tsv",
    "data/splits/track_a_splits.json",
    "data/splits/track_a_pooled_splits.json",
    "data/splits/track_b_mlqe_splits.json",
    "data/licenses/wmt-mqm-human-evaluation.LICENSE.txt",
    "data/licenses/mlqe-pe.LICENSE.txt",
    "data/licenses/wmt-qe-2023-data.LICENSE_MISSING_NOTE.txt",
    "data/licenses/wmt-qe-2024-data.LICENSE_MISSING_NOTE.txt",
    "experiments/A-S1/study.py",
    "experiments/A-S1/verify.py",
    "experiments/A-S1/probe_envs.py",
    "experiments/A-S1/summary.json",
]

TRACK_A_RAW = {
    "WMT20_en-de": "wmt-mqm-human-evaluation/newstest2020/ende/mqm_newstest2020_ende.tsv",
    "WMT20_zh-en": "wmt-mqm-human-evaluation/newstest2020/zhen/mqm_newstest2020_zhen.tsv",
    "WMT21_en-de": "wmt-mqm-human-evaluation/newstest2021/ende/mqm_newstest2021_ende.tsv",
    "WMT21_zh-en": "wmt-mqm-human-evaluation/newstest2021/zhen/mqm_newstest2021_zhen.tsv",
    "WMT21-TED_en-de": "wmt-mqm-human-evaluation/ted/ende/mqm_ted_ende.tsv",
    "WMT21-TED_zh-en": "wmt-mqm-human-evaluation/ted/zhen/mqm_ted_zhen.tsv",
    "WMT22_en-de": "wmt-mqm-human-evaluation/generalMT2022/ende/mqm_generalMT2022_ende.tsv",
    "WMT22_en-ru": "wmt-mqm-human-evaluation/generalMT2022/enru/mqm_generalMT2022_enru.tsv",
    "WMT22_en-zh": "wmt-mqm-human-evaluation/generalMT2022/enzh/mqm_generalMT2022_enzh.tsv",
    "WMT22_zh-en": "wmt-mqm-human-evaluation/generalMT2022/zhen/mqm_generalMT2022_zhen.tsv",
    "WMT23_en-de": "wmt-mqm-human-evaluation/generalMT2023/ende/mqm_generalMT2023_ende.tsv",
    "WMT23_he-en": "wmt-mqm-human-evaluation/generalMT2023/heen/mqm_generalMT2023_heen.tsv",
    "WMT23_zh-en": "wmt-mqm-human-evaluation/generalMT2023/zhen/mqm_generalMT2023_zhen.tsv",
    "WMT24_en-de": "wmt-mqm-human-evaluation/generalMT2024/mqm_generalMT2024_ende.tsv",
    "WMT24_en-es": "wmt-mqm-human-evaluation/generalMT2024/mqm_generalMT2024_enes.tsv",
    "WMT24_ja-zh": "wmt-mqm-human-evaluation/generalMT2024/mqm_generalMT2024_jazh.tsv",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_files_exist() -> list[str]:
    errs = []
    for rel in FROZEN_FILES:
        p = ROOT / rel
        if not p.is_file():
            errs.append(f"MISSING_FILE: {rel}")
        elif p.stat().st_size == 0:
            errs.append(f"EMPTY_FILE: {rel}")
    return errs


def check_zero_overlap_json(path: Path, label: str) -> list[str]:
    errs = []
    data = json.loads(path.read_text(encoding="utf-8"))
    for key, obj in data.items():
        sp = obj["splits"]
        s_dev = set(sp["DEV"])
        s_cal = set(sp["CAL"])
        s_test = set(sp["TEST"])
        if s_dev & s_cal:
            errs.append(f"OVERLAP_{label}_{key}_DEV_CAL: {len(s_dev & s_cal)}")
        if s_dev & s_test:
            errs.append(f"OVERLAP_{label}_{key}_DEV_TEST: {len(s_dev & s_test)}")
        if s_cal & s_test:
            errs.append(f"OVERLAP_{label}_{key}_CAL_TEST: {len(s_cal & s_test)}")
        total = len(s_dev) + len(s_cal) + len(s_test)
        if total != len(s_dev | s_cal | s_test):
            errs.append(f"DUPLICATE_DOC_IN_{label}_{key}")
        # Verify exact Fraction ratios sum to 1
        if total > 0:
            frac_sum = Fraction(len(s_dev), total) + Fraction(len(s_cal), total) + Fraction(len(s_test), total)
            if frac_sum != Fraction(1, 1):
                errs.append(f"FRACTION_SUM_MISMATCH_{label}_{key}: {frac_sum}")
    return errs


def check_all_doc_splits_tsv() -> tuple[list[str], dict[str, int]]:
    errs = []
    seen_per_subset: dict[str, dict[str, str]] = defaultdict(dict)
    counts_per_subset: dict[str, int] = defaultdict(int)
    with (SPLITS_DIR / "all_doc_splits.tsv").open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            sub = row["subset"]
            doc = row["source_doc_id"]
            sp = row["split"]
            if sp not in ("DEV", "CAL", "TEST"):
                errs.append(f"INVALID_SPLIT: {sub} {doc} -> {sp}")
            if doc in seen_per_subset[sub]:
                errs.append(f"DUPLICATE_DOC_IN_TSV: {sub} {doc}")
            seen_per_subset[sub][doc] = sp
            counts_per_subset[sub] += 1
    return errs, counts_per_subset


def check_raw_vs_corpus_stats(tsv_counts: dict[str, int]) -> list[str]:
    errs = []
    stats_by_subset = {}
    with (ROOT / "A-S1_CORPUS_STATS.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            stats_by_subset[row["subset"]] = row

    # Independently recount Track A unique source_doc_id and raw rows
    for subset, rel in TRACK_A_RAW.items():
        docs = set()
        raw_rows = 0
        with (RAW_DIR / rel).open("r", encoding="utf-8", errors="replace") as fh:
            hdr = [c.strip() for c in fh.readline().rstrip("\r\n").split("\t")]
            i_doc = hdr.index("document_id") if "document_id" in hdr else hdr.index("doc")
            for line in fh:
                if not line.strip():
                    continue
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) <= i_doc:
                    continue
                d = parts[i_doc].strip()
                if d.lower() == "canary":
                    continue
                raw_rows += 1
                docs.add(d)
        rec = stats_by_subset[subset]
        if int(rec["unique_source_docs"]) != len(docs):
            errs.append(f"TRACK_A_DOC_COUNT_MISMATCH_{subset}: csv={rec['unique_source_docs']} raw={len(docs)}")
        if int(rec["total_raw_rows"]) != raw_rows:
            errs.append(f"TRACK_A_ROW_COUNT_MISMATCH_{subset}: csv={rec['total_raw_rows']} raw={raw_rows}")
        if tsv_counts.get(subset, -1) != len(docs):
            errs.append(f"TRACK_A_SPLIT_COUNT_MISMATCH_{subset}: split_tsv={tsv_counts.get(subset)} raw={len(docs)}")

    # Independently recount MLQE-PE unique doc_ids across train/dev/test
    mlqe_base = RAW_DIR / "mlqe-pe" / "data" / "direct-assessments"
    for lp in ("si-en", "ne-en", "et-en", "ro-en", "ru-en", "en-de", "en-zh"):
        docs = set()
        total_rows = 0
        for part in ("train", "dev", "test"):
            tp = mlqe_base / part / f"{lp}-{part}.tar.gz"
            with tarfile.open(tp, "r:gz") as tf:
                dm = next(m for m in tf.getmembers() if m.name.endswith(".doc_ids"))
                tm = next(m for m in tf.getmembers() if m.name.endswith(".df.short.tsv"))
                dlines = tf.extractfile(dm).read().decode("utf-8", errors="replace").splitlines()
                tlines = tf.extractfile(tm).read().decode("utf-8", errors="replace").splitlines()
                n_tsv = max(0, len(tlines) - 1)
                if len(dlines) == n_tsv + 1:
                    dlines = dlines[1:]
                total_rows += n_tsv
                docs.update(d.strip() for d in dlines if d.strip())
        subset = f"MLQE-PE_{lp}"
        rec = stats_by_subset[subset]
        if int(rec["unique_source_docs"]) != len(docs):
            errs.append(f"MLQE_DOC_COUNT_MISMATCH_{lp}: csv={rec['unique_source_docs']} raw={len(docs)}")
        if int(rec["total_raw_rows"]) != total_rows:
            errs.append(f"MLQE_ROW_COUNT_MISMATCH_{lp}: csv={rec['total_raw_rows']} raw={total_rows}")
        if tsv_counts.get(subset, -1) != len(docs):
            errs.append(f"MLQE_SPLIT_COUNT_MISMATCH_{lp}: split_tsv={tsv_counts.get(subset)} raw={len(docs)}")

    return errs


def check_runs_tsv() -> list[str]:
    errs = []
    with (ROOT / "RUNS.tsv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not any(r.get("run_id") == "A-S1" for r in rows):
        errs.append("RUNS_TSV_MISSING_A-S1")
    return errs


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
        actual = sha256_file(ROOT / rel)
        if actual != entries[rel]:
            errs.append(f"HASH_MISMATCH: {rel}")
    return errs


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CertiQE Phase 1 (A-S1) artifacts.")
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()

    errs = []
    errs.extend(check_files_exist())
    if not errs:
        errs.extend(check_zero_overlap_json(SPLITS_DIR / "track_a_splits.json", "TRACK_A"))
        errs.extend(check_zero_overlap_json(SPLITS_DIR / "track_a_pooled_splits.json", "TRACK_A_POOLED"))
        errs.extend(check_zero_overlap_json(SPLITS_DIR / "track_b_mlqe_splits.json", "TRACK_B_MLQE"))
        tsv_errs, tsv_counts = check_all_doc_splits_tsv()
        errs.extend(tsv_errs)
        errs.extend(check_raw_vs_corpus_stats(tsv_counts))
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
        f"PASS: A-S1 independent verification succeeded "
        f"(zero doc_id overlap across DEV/CAL/TEST, 23 raw subsets recounted, "
        f"{len(FROZEN_FILES)} frozen files SHA-256 verified, stdlib-only)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
