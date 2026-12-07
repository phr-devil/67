#!/usr/bin/env python3
"""Run Unbabel/wmt22-cometkiwi-da (CC-BY-NC-SA-4.0, Gated) on strict DEV/CAL splits.

STRICT ZERO-LEAKAGE: Only scores data/cache/dev_cal_segments.tsv (DEV & CAL only).
Maps COMETKiwi quality score q in [0, 1] -> error risk r_qe = clamp(1.0 - q, 0.0, 1.0).
Caches sentence-level & document-level W1 (mean) and W2 (max/worst) risk scores.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
OUT_DIR = Path(__file__).resolve().parent


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (CACHE_DIR / "dev_cal_segments.tsv").open("r", encoding="utf-8", newline="") as f:
        segs = list(csv.DictReader(f, delimiter="\t"))
    with (CACHE_DIR / "dev_cal_docs.tsv").open("r", encoding="utf-8", newline="") as f:
        docs = list(csv.DictReader(f, delimiter="\t"))
    for s in segs:
        assert s["split"] in ("DEV", "CAL"), f"TEST_LEAK_GUARD: {s['split']}"
    for d in docs:
        assert d["split"] in ("DEV", "CAL"), f"TEST_LEAK_GUARD: {d['split']}"

    model_id = "Unbabel/wmt22-cometkiwi-da"
    t0 = time.time()
    try:
        from comet import download_model, load_from_checkpoint

        print(f"Downloading / loading {model_id}...")
        ckpt = download_model(model_id)
        model = load_from_checkpoint(ckpt)
        model.eval()
        print(f"Loaded {model_id} in {time.time() - t0:.1f}s")

        data = [{"src": s["src"], "mt": s["mt"]} for s in segs]
        t_inf = time.time()
        out = model.predict(data, batch_size=64, gpus=1, progress_bar=False)
        raw_scores = [float(x) for x in out.scores]
        # COMETKiwi-22 outputs DA quality in [0, 1] (higher = better); map to error risk r_qe = clamp(1 - q, 0, 1)
        risk_scores = [max(0.0, min(1.0, 1.0 - q)) for q in raw_scores]
        elapsed = time.time() - t_inf
        print(f"Finished {model_id} inference on {len(segs)} segs in {elapsed:.1f}s")

        seg_out = CACHE_DIR / "cometkiwi22_dev_cal_segs.tsv"
        with seg_out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["track", "subset", "lp", "source_doc_id", "split", "seg_id", "raw_score", "r_qe"],
                delimiter="\t",
            )
            w.writeheader()
            for s, rv, kv in zip(segs, raw_scores, risk_scores):
                w.writerow(
                    {
                        "track": s["track"],
                        "subset": s["subset"],
                        "lp": s["lp"],
                        "source_doc_id": s["source_doc_id"],
                        "split": s["split"],
                        "seg_id": s["seg_id"],
                        "raw_score": f"{rv:.6f}",
                        "r_qe": f"{kv:.6f}",
                    }
                )

        by_doc_raw: dict[tuple[str, str], list[float]] = defaultdict(list)
        by_doc_risk: dict[tuple[str, str], list[float]] = defaultdict(list)
        for s, rv, kv in zip(segs, raw_scores, risk_scores):
            key = (s["subset"], s["source_doc_id"])
            by_doc_raw[key].append(rv)
            by_doc_risk[key].append(kv)

        doc_out = CACHE_DIR / "cometkiwi22_dev_cal_docs.tsv"
        doc_fields = list(docs[0].keys()) + ["raw_mean", "r_qe_mean", "r_qe_max", "r_qe_min"]
        with doc_out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=doc_fields, delimiter="\t")
            w.writeheader()
            for d in docs:
                key = (d["subset"], d["source_doc_id"])
                rv = by_doc_raw[key]
                kv = by_doc_risk[key]
                row = dict(d)
                row["raw_mean"] = f"{statistics.fmean(rv):.6f}"
                row["r_qe_mean"] = f"{statistics.fmean(kv):.6f}"
                row["r_qe_max"] = f"{max(kv):.6f}"
                row["r_qe_min"] = f"{min(kv):.6f}"
                w.writerow(row)

        meta = {
            "model_id": model_id,
            "license": "CC-BY-NC-SA-4.0 (Non-Commercial)",
            "contamination_tier": "WMT23/WMT24 MQM Contamination-Controlled; WMT20-22 & MLQE-PE Historical",
            "status": "COMPLETED",
            "inference_sec": round(elapsed, 1),
            "n_segs": len(segs),
            "n_docs": len(docs),
            "risk_mapping": "clamp(1.0 - raw_score, 0.0, 1.0)",
        }
        (OUT_DIR / "cometkiwi22_manifest.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"SAVED_CACHE: {seg_out.name} & {doc_out.name}")
        return 0
    except Exception as exc:
        meta = {
            "model_id": model_id,
            "license": "CC-BY-NC-SA-4.0 (Non-Commercial)",
            "status": f"FAILED_FALLBACK:{type(exc).__name__}",
            "error": str(exc),
        }
        (OUT_DIR / "cometkiwi22_manifest.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"COMETKIWI_FALLBACK: {type(exc).__name__}: {exc}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
