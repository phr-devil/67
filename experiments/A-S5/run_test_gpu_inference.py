#!/usr/bin/env python3
"""One-shot held-out TEST set GPU inference using frozen open Apache-2.0 QE models (RTX 4080).

Models:
  1. google/metricx-24-hybrid-large-v2p6 (Apache-2.0)
  2. Unbabel/wmt20-comet-qe-da (Apache-2.0)

Caches sentence-level & document-level W1 (mean) and W2 (max/worst) risk scores to data/cache/.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
OUT_DIR = Path(__file__).resolve().parent


def load_test_data() -> tuple[list[dict], list[dict]]:
    with (CACHE_DIR / "test_segments.tsv").open("r", encoding="utf-8", newline="") as f:
        segs = list(csv.DictReader(f, delimiter="\t"))
    with (CACHE_DIR / "test_docs.tsv").open("r", encoding="utf-8", newline="") as f:
        docs = list(csv.DictReader(f, delimiter="\t"))
    for s in segs:
        assert s["split"] == "TEST"
    for d in docs:
        assert d["split"] == "TEST"
    return segs, docs


def aggregate_and_save(
    model_tag: str,
    segs: list[dict],
    docs: list[dict],
    raw_scores: list[float],
    risk_scores: list[float],
) -> None:
    seg_out = CACHE_DIR / f"{model_tag}_test_segs.tsv"
    with seg_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["track", "subset", "lp", "source_doc_id", "split", "seg_id", "raw_score", "r_qe"],
            delimiter="\t",
        )
        w.writeheader()
        for s, raw_v, r_v in zip(segs, raw_scores, risk_scores):
            w.writerow(
                {
                    "track": s["track"],
                    "subset": s["subset"],
                    "lp": s["lp"],
                    "source_doc_id": s["source_doc_id"],
                    "split": "TEST",
                    "seg_id": s["seg_id"],
                    "raw_score": f"{raw_v:.6f}",
                    "r_qe": f"{r_v:.6f}",
                }
            )

    by_doc_raw: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_doc_risk: dict[tuple[str, str], list[float]] = defaultdict(list)
    for s, raw_v, r_v in zip(segs, raw_scores, risk_scores):
        key = (s["subset"], s["source_doc_id"])
        by_doc_raw[key].append(raw_v)
        by_doc_risk[key].append(r_v)

    doc_out = CACHE_DIR / f"{model_tag}_test_docs.tsv"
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
    print(f"SAVED_TEST_CACHE: {seg_out.name} ({len(segs)} segs) & {doc_out.name} ({len(docs)} docs)")


def run_metricx24_test(segs: list[dict], docs: list[dict], batch_size: int = 32) -> dict:
    from transformers import AutoTokenizer, MT5ForConditionalGeneration

    model_id = "google/metricx-24-hybrid-large-v2p6"
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained("google/mt5-xl", use_fast=False)
    model = MT5ForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    device = torch.device("cuda:0")
    model.to(device)
    model.eval()
    print(f"Loaded {model_id} in {time.time() - t0:.1f}s")

    texts = [f"source: {s['src']} candidate: {s['mt']}" for s in segs]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    raw_scores = [0.0] * len(texts)
    risk_scores = [0.0] * len(texts)

    t_inf = time.time()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            batch_txt = [texts[i] for i in batch_idx]
            enc = tokenizer(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            dec_ids = torch.zeros((input_ids.size(0), 1), dtype=torch.long, device=device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=dec_ids, use_cache=False)
            preds = out.logits[:, 0, 250089].float().clamp(0.0, 25.0).cpu().tolist()
            for idx_orig, p in zip(batch_idx, preds):
                raw_scores[idx_orig] = float(p)
                risk_scores[idx_orig] = float(p) / 25.0
            if (start // batch_size) % 200 == 0:
                print(f"  [metricx24-TEST] {min(start + batch_size, len(order))}/{len(order)} ({time.time() - t_inf:.1f}s)")

    elapsed = time.time() - t_inf
    aggregate_and_save("metricx24_large", segs, docs, raw_scores, risk_scores)
    del model
    torch.cuda.empty_cache()
    return {"model_id": model_id, "license": "Apache-2.0", "status": "COMPLETED", "inference_sec": round(elapsed, 1), "n_segs": len(segs), "n_docs": len(docs)}


def run_wmt20_comet_test(segs: list[dict], docs: list[dict], batch_size: int = 64) -> dict:
    from comet import download_model, load_from_checkpoint

    model_id = "Unbabel/wmt20-comet-qe-da"
    t0 = time.time()
    ckpt = download_model(model_id)
    model = load_from_checkpoint(ckpt)
    model.eval()
    print(f"Loaded {model_id} in {time.time() - t0:.1f}s")

    data = [{"src": s["src"], "mt": s["mt"]} for s in segs]
    t_inf = time.time()
    out = model.predict(data, batch_size=batch_size, gpus=1, progress_bar=False)
    raw_scores = [float(x) for x in out.scores]
    risk_scores = [1.0 / (1.0 + math.exp(max(-30.0, min(30.0, q)))) for q in raw_scores]
    elapsed = time.time() - t_inf
    aggregate_and_save("wmt20_comet_qe", segs, docs, raw_scores, risk_scores)
    del model
    torch.cuda.empty_cache()
    return {"model_id": model_id, "license": "Apache-2.0", "status": "COMPLETED", "inference_sec": round(elapsed, 1), "n_segs": len(segs), "n_docs": len(docs)}


def main() -> int:
    assert torch.cuda.is_available(), "CUDA not available!"
    segs, docs = load_test_data()
    print(f"Loaded {len(docs)} held-out TEST docs and {len(segs)} clean segments.")
    meta = {
        "gpu": torch.cuda.get_device_name(0),
        "models": [
            run_metricx24_test(segs, docs, batch_size=32),
            run_wmt20_comet_test(segs, docs, batch_size=64),
        ],
    }
    (OUT_DIR / "test_inference_manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("DONE: Held-out TEST one-shot GPU inference complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
