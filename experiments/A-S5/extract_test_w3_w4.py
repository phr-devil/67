#!/usr/bin/env python3
"""Extract W3 (content fidelity) and W4 (doc consistency) features on held-out TEST split.

Uses the exact frozen extraction logic from A-S4/extract_w3_w4.py.
Outputs: data/cache/test_w3_w4_features.tsv
"""

from __future__ import annotations

import csv
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"

NUM_RE = re.compile(r"\d+(?:[.,:/-]\d+)*")
ENTITY_RE = re.compile(r"\b(?:[A-Z]{2,}[A-Za-z0-9_-]*|[A-Z][a-z]{2,})\b")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\u3400-\u4dbf]")


def _effective_len(text: str) -> float:
    cjk = len(CJK_RE.findall(text))
    other = len(text) - cjk
    return max(1.0, other + 2.5 * cjk)


def _segment_w3_components(src: str, mt: str) -> tuple[float, float, float]:
    src_nums = Counter(NUM_RE.findall(src))
    mt_nums = Counter(NUM_RE.findall(mt))
    union_nums = sum((src_nums | mt_nums).values())
    if union_nums == 0:
        num_risk = 0.0
    else:
        sym_diff = sum(((src_nums - mt_nums) + (mt_nums - src_nums)).values())
        num_risk = min(1.0, sym_diff / union_nums)

    l_src = _effective_len(src)
    l_mt = _effective_len(mt)
    len_dev = abs(math.log(l_mt / l_src))
    len_risk = min(1.0, max(0.0, (len_dev - 0.35) / 0.85))

    src_ents = set(ENTITY_RE.findall(src))
    if not src_ents:
        ent_risk = 0.0
    else:
        mt_lower = mt.lower()
        missing = sum(1 for e in src_ents if e.lower() not in mt_lower)
        ent_risk = min(1.0, missing / len(src_ents))

    return num_risk, len_risk, ent_risk


def main() -> int:
    with (CACHE_DIR / "test_segments.tsv").open("r", encoding="utf-8", newline="") as f:
        segs = list(csv.DictReader(f, delimiter="\t"))
    with (CACHE_DIR / "test_docs.tsv").open("r", encoding="utf-8", newline="") as f:
        docs = list(csv.DictReader(f, delimiter="\t"))
    with (CACHE_DIR / "metricx24_large_test_segs.tsv").open("r", encoding="utf-8", newline="") as f:
        mx_segs = list(csv.DictReader(f, delimiter="\t"))

    assert len(segs) == len(mx_segs)
    by_doc_segs: dict[tuple[str, str], list[tuple[str, str, float]]] = defaultdict(list)
    for s, mx in zip(segs, mx_segs):
        assert s["split"] == "TEST"
        by_doc_segs[(s["subset"], s["source_doc_id"])].append((s["src"], s["mt"], float(mx["r_qe"])))

    out_rows = []
    for d in docs:
        items = by_doc_segs[(d["subset"], d["source_doc_id"])]
        n_segs = len(items)
        num_r, len_r, ent_r, mx_r = [], [], [], []
        src_ent_doc_occ: dict[str, list[bool]] = defaultdict(list)

        for src, mt, r_mx in items:
            nr, lr, er = _segment_w3_components(src, mt)
            num_r.append(nr)
            len_r.append(lr)
            ent_r.append(er)
            mx_r.append(r_mx)
            mt_low = mt.lower()
            for e in set(ENTITY_RE.findall(src)):
                src_ent_doc_occ[e.lower()].append(e.lower() in mt_low)

        w3_num = statistics.fmean(num_r)
        w3_len = statistics.fmean(len_r)
        w3_ent = statistics.fmean(ent_r)
        w3_score = min(1.0, max(0.0, 0.45 * w3_num + 0.40 * w3_len + 0.15 * w3_ent))
        w2_tail_frac = sum(1 for x in mx_r if x >= 0.25) / n_segs

        if n_segs < 2:
            w4_mask = 0
            w4_qe_cliff = 0.0
            w4_ent_incons = 0.0
            w4_score = 0.0
        else:
            w4_mask = 1
            qe_std = statistics.pstdev(mx_r)
            qe_range = max(mx_r) - min(mx_r)
            w4_qe_cliff = min(1.0, 0.5 * min(1.0, qe_std / 0.20) + 0.5 * min(1.0, qe_range / 0.50))
            rep_ents = [pres for pres in src_ent_doc_occ.values() if len(pres) >= 2]
            if rep_ents:
                inconsistent = sum(1 for pres in rep_ents if any(pres) and not all(pres))
                w4_ent_incons = min(1.0, inconsistent / len(rep_ents))
            else:
                w4_ent_incons = 0.0
            w4_score = min(1.0, max(0.0, 0.70 * w4_qe_cliff + 0.30 * w4_ent_incons))

        out_rows.append(
            {
                "track": d["track"],
                "benchmark_tier": d["benchmark_tier"],
                "subset": d["subset"],
                "pooled_group": d["pooled_group"],
                "lp": d["lp"],
                "source_doc_id": d["source_doc_id"],
                "split": "TEST",
                "num_segs": n_segs,
                "w2_tail_frac": f"{w2_tail_frac:.6f}",
                "w3_num": f"{w3_num:.6f}",
                "w3_len": f"{w3_len:.6f}",
                "w3_ent": f"{w3_ent:.6f}",
                "w3_score": f"{w3_score:.6f}",
                "w4_mask": w4_mask,
                "w4_qe_cliff": f"{w4_qe_cliff:.6f}",
                "w4_ent_incons": f"{w4_ent_incons:.6f}",
                "w4_score": f"{w4_score:.6f}",
            }
        )

    out_path = CACHE_DIR / "test_w3_w4_features.tsv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(out_rows)
    print(f"SAVED: {out_path} ({len(out_rows)} TEST docs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
