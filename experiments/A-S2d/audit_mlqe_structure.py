#!/usr/bin/env python3
"""Deep structure and anti-leakage audit of MLQE-PE (DEV & CAL ONLY; ZERO TEST ACCESS).

Verifies:
1. Whether z_mean is an upstream pre-published fixed column in raw MLQE-PE TSVs
   (confirming A-S2a doc_z_mean >= 0.0 introduced ZERO cross-TEST standardization leakage).
2. Within each Wikipedia doc_id (DEV/CAL only), checks sentence index gaps and whether
   sentences are contiguous paragraphs or non-contiguous sampled sentences.
"""

from __future__ import annotations

import csv
import json
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "mlqe-pe" / "data" / "direct-assessments"
SPLITS_JSON = ROOT / "data" / "splits" / "track_b_mlqe_splits.json"
OUT_JSON = Path(__file__).resolve().parent / "mlqe_structure_audit.json"

MLQE_LPS = ["si-en", "ne-en", "et-en", "ro-en", "ru-en", "en-de", "en-zh"]


def main() -> int:
    manifest = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    results = {}

    for lp in MLQE_LPS:
        # STRICTLY load ONLY DEV and CAL; NEVER touch TEST
        allowed = set(manifest[lp]["splits"]["DEV"]) | set(manifest[lp]["splits"]["CAL"])

        # Track per-doc sentence indices within each upstream file (train/dev/test)
        # Note: we only inspect records whose doc_id is in DEV or CAL!
        doc_part_indices: dict[tuple[str, str], list[int]] = defaultdict(list)
        doc_texts: dict[str, list[str]] = defaultdict(list)
        z_mean_matches_z_scores_mean = 0
        z_mean_total_checked = 0
        max_z_diff = 0.0
        header_seen = None

        for part in ("train", "dev", "test"):
            tp = RAW_DIR / part / f"{lp}-{part}.tar.gz"
            with tarfile.open(tp, "r:gz") as tf:
                dm = next(m for m in tf.getmembers() if m.name.endswith(".doc_ids"))
                tm = next(m for m in tf.getmembers() if m.name.endswith(".df.short.tsv"))
                dlines = tf.extractfile(dm).read().decode("utf-8", errors="replace").splitlines()
                tlines = tf.extractfile(tm).read().decode("utf-8", errors="replace").splitlines()
                hdr = [c.strip() for c in tlines[0].split("\t")]
                header_seen = hdr
                i_idx = hdr.index("index") if "index" in hdr else hdr.index("segid")
                i_orig = hdr.index("original")
                i_zscores = hdr.index("z_scores")
                i_zmean = hdr.index("z_mean")

                data_lines = tlines[1:]
                if len(dlines) == len(data_lines) + 1:
                    dlines = dlines[1:]

                for d_raw, row_str in zip(dlines, data_lines):
                    doc = d_raw.strip()
                    if doc not in allowed:
                        continue
                    parts = row_str.split("\t")
                    seg_idx = int(parts[i_idx])
                    doc_part_indices[(doc, part)].append(seg_idx)
                    if len(doc_texts[doc]) < 3:
                        doc_texts[doc].append(parts[i_orig][:120])

                    # Check z_mean == mean(z_scores) from upstream fixed columns
                    z_list_str = parts[i_zscores].strip().strip("[]")
                    z_vals = [float(x.strip()) for x in z_list_str.split(",") if x.strip()]
                    z_m = float(parts[i_zmean])
                    diff = abs(statistics.fmean(z_vals) - z_m)
                    max_z_diff = max(max_z_diff, diff)
                    if diff < 1e-6:
                        z_mean_matches_z_scores_mean += 1
                    z_mean_total_checked += 1

        # Compute index-gap statistics within each (doc, part) having >= 2 sentences
        gaps = []
        contiguous_pairs = 0
        total_pairs = 0
        for (_doc, _part), idxs in doc_part_indices.items():
            if len(idxs) < 2:
                continue
            s_idxs = sorted(idxs)
            for a, b in zip(s_idxs, s_idxs[1:]):
                g = b - a
                gaps.append(g)
                total_pairs += 1
                if g == 1:
                    contiguous_pairs += 1

        results[lp] = {
            "dev_cal_docs_audited": len(allowed),
            "raw_tsv_header": header_seen,
            "z_mean_prepublished_verified": z_mean_matches_z_scores_mean == z_mean_total_checked,
            "z_mean_rows_checked": z_mean_total_checked,
            "z_mean_max_abs_diff_vs_z_scores": round(max_z_diff, 10),
            "within_part_adjacent_pairs_total": total_pairs,
            "within_part_contiguous_idx_gap_eq_1": contiguous_pairs,
            "contiguous_pair_ratio": round(contiguous_pairs / total_pairs, 4) if total_pairs else 0.0,
            "median_idx_gap": round(statistics.median(gaps), 2) if gaps else 0.0,
            "mean_idx_gap": round(statistics.fmean(gaps), 2) if gaps else 0.0,
        }

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for lp, r in results.items():
        print(
            f"{lp}: z_prepub={r['z_mean_prepublished_verified']} (rows={r['z_mean_rows_checked']}, max_diff={r['z_mean_max_abs_diff_vs_z_scores']}), "
            f"contig_ratio={r['contiguous_pair_ratio']} (gap_median={r['median_idx_gap']}, gap_mean={r['mean_idx_gap']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
