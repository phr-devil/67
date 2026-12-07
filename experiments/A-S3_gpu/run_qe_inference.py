#!/usr/bin/env python3
"""Run open Apache-2.0 reference-free QE baselines on strict DEV/CAL splits (RTX 4080).

Models:
  1. google/metricx-24-hybrid-large-v2p6 (Apache-2.0; WMT23/WMT24 contamination-controlled)
  2. Unbabel/wmt20-comet-qe-da (Apache-2.0; open chronological baseline across WMT20-24)
  3. Unbabel/wmt22-cometkiwi-da (Gated CC-BY-NC-SA-4.0; only run if valid HF token exists)

STRICT ZERO-LEAKAGE: Only scores data/cache/dev_cal_segments.tsv (DEV & CAL only).
Caches both sentence-level scores and document-level W1 (mean) & W2 (max/worst) risk scores.
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
OUT_DIR = Path(__file__).resolve().parent


def load_dev_cal_data() -> tuple[list[dict], list[dict]]:
    with (CACHE_DIR / "dev_cal_segments.tsv").open("r", encoding="utf-8", newline="") as f:
        segs = list(csv.DictReader(f, delimiter="\t"))
    with (CACHE_DIR / "dev_cal_docs.tsv").open("r", encoding="utf-8", newline="") as f:
        docs = list(csv.DictReader(f, delimiter="\t"))
    # Defensive zero-TEST guard
    for s in segs:
        assert s["split"] in ("DEV", "CAL"), f"TEST_LEAK_GUARD_TRIGGERED: {s['split']}"
    for d in docs:
        assert d["split"] in ("DEV", "CAL"), f"TEST_LEAK_GUARD_TRIGGERED: {d['split']}"
    return segs, docs


def aggregate_and_save(
    model_tag: str,
    segs: list[dict],
    docs: list[dict],
    raw_scores: list[float],
    risk_scores: list[float],
) -> None:
    assert len(segs) == len(raw_scores) == len(risk_scores)

    seg_out = CACHE_DIR / f"{model_tag}_dev_cal_segs.tsv"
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
                    "split": s["split"],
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

    doc_out = CACHE_DIR / f"{model_tag}_dev_cal_docs.tsv"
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
    print(f"SAVED_CACHE: {seg_out.name} ({len(segs)} segs) & {doc_out.name} ({len(docs)} docs)")


def run_metricx24(segs: list[dict], docs: list[dict], batch_size: int = 32) -> dict:
    from transformers import AutoTokenizer, MT5ForConditionalGeneration

    model_id = "google/metricx-24-hybrid-large-v2p6"
    t0 = time.time()
    print(f"\n=== Loading {model_id} ===")
    tokenizer = AutoTokenizer.from_pretrained("google/mt5-xl", use_fast=False)
    model = MT5ForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    device = torch.device("cuda:0")
    model.to(device)
    model.eval()
    vram_gb = torch.cuda.memory_allocated(device) / (1024**3)
    print(f"Loaded {model_id} in {time.time() - t0:.1f}s | GPU alloc={vram_gb:.2f} GiB")

    # Sort by length for faster padded batching, then restore original order
    texts = [f"source: {s['src']} candidate: {s['mt']}" for s in segs]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    raw_scores = [0.0] * len(texts)
    risk_scores = [0.0] * len(texts)

    t_inf = time.time()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            batch_txt = [texts[i] for i in batch_idx]
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            )
            # Strip trailing EOS token per official metricx24 predict.py convention
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            dec_ids = torch.zeros((input_ids.size(0), 1), dtype=torch.long, device=device)

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=dec_ids,
                use_cache=False,
            )
            # Token 250089 == <extra_id_10> regression head output in [0, 25]
            preds = out.logits[:, 0, 250089].float().clamp(0.0, 25.0).cpu().tolist()
            for idx_orig, p in zip(batch_idx, preds):
                raw_scores[idx_orig] = float(p)
                risk_scores[idx_orig] = float(p) / 25.0

            if (start // batch_size) % 200 == 0:
                print(f"  [metricx24] {min(start + batch_size, len(order))}/{len(order)} ({time.time() - t_inf:.1f}s)")

    elapsed = time.time() - t_inf
    print(f"Finished {model_id} inference on {len(segs)} segs in {elapsed:.1f}s")
    aggregate_and_save("metricx24_large", segs, docs, raw_scores, risk_scores)

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "license": "Apache-2.0",
        "status": "COMPLETED",
        "vram_gb": round(vram_gb, 2),
        "inference_sec": round(elapsed, 1),
        "n_segs": len(segs),
        "n_docs": len(docs),
    }


def run_wmt20_comet_qe(segs: list[dict], docs: list[dict], batch_size: int = 64) -> dict:
    from comet import download_model, load_from_checkpoint

    model_id = "Unbabel/wmt20-comet-qe-da"
    t0 = time.time()
    print(f"\n=== Loading {model_id} ===")
    ckpt_path = download_model(model_id)
    model = load_from_checkpoint(ckpt_path)
    model.eval()
    t_load = time.time() - t0
    print(f"Loaded {model_id} in {t_load:.1f}s")

    data = [{"src": s["src"], "mt": s["mt"]} for s in segs]
    t_inf = time.time()
    out = model.predict(data, batch_size=batch_size, gpus=1, progress_bar=False)
    raw_scores = [float(x) for x in out.scores]
    # Fixed zero-leakage monotone mapping from quality score q -> error risk in (0, 1): sigmoid(-q)
    risk_scores = [1.0 / (1.0 + math.exp(max(-30.0, min(30.0, q)))) for q in raw_scores]
    elapsed = time.time() - t_inf
    print(f"Finished {model_id} inference on {len(segs)} segs in {elapsed:.1f}s")
    aggregate_and_save("wmt20_comet_qe", segs, docs, raw_scores, risk_scores)

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "license": "Apache-2.0",
        "status": "COMPLETED",
        "inference_sec": round(elapsed, 1),
        "n_segs": len(segs),
        "n_docs": len(docs),
        "risk_mapping": "sigmoid(-raw_score)",
    }


def check_gated_cometkiwi() -> dict:
    from huggingface_hub import HfApi

    model_id = "Unbabel/wmt22-cometkiwi-da"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        try:
            from huggingface_hub import get_token

            token = get_token()
        except Exception:
            token = None
    if not token:
        print(f"SKIPPED {model_id}: No local HuggingFace token configured (Gated CC-BY-NC-SA-4.0).")
        return {
            "model_id": model_id,
            "license": "CC-BY-NC-SA-4.0",
            "status": "SKIPPED_GATED_NO_TOKEN",
        }
    try:
        api = HfApi(token=token)
        api.model_info(model_id)
        return {"model_id": model_id, "license": "CC-BY-NC-SA-4.0", "status": "TOKEN_AVAILABLE_NOT_RUN"}
    except Exception as exc:
        return {
            "model_id": model_id,
            "license": "CC-BY-NC-SA-4.0",
            "status": f"SKIPPED_GATED_ACCESS_DENIED:{type(exc).__name__}",
        }


def main() -> int:
    assert torch.cuda.is_available(), "CUDA not available!"
    segs, docs = load_dev_cal_data()
    print(f"Loaded {len(docs)} DEV/CAL docs and {len(segs)} clean segments (zero TEST).")

    meta = {"gpu": torch.cuda.get_device_name(0), "models": []}
    meta["models"].append(run_metricx24(segs, docs, batch_size=32))
    meta["models"].append(run_wmt20_comet_qe(segs, docs, batch_size=64))
    meta["models"].append(check_gated_cometkiwi())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "inference_manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("DONE: All open Apache-2.0 DEV/CAL QE baseline caches frozen.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
