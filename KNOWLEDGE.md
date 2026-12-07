# CertiQE V2 — KNOWLEDGE.md (A-Track)

Append-only log of verified engineering facts, dataset constraints, and negative findings. Never delete negative results.

## K-001: Workstation Hardware & `.venv` Ready State (2026-12-07)
- **GPU**: NVIDIA GeForce RTX 4080 (`15.99 GiB` VRAM), Driver `621.47`. `.venv` (`Python 3.12.10`, `torch 2.6.0+cu124`, `transformers 4.57.6`, `unbabel-comet 2.2.7`, `datasets 3.6.0`, `pyarrow 19.0.1`, `accelerate 1.16.0`, `bitsandbytes 0.50.2`) passes `src/check_gpu_ready.py` (`READY`).

## K-002: Frozen Dual-Tier Benchmark & License Purity
- **100% Apache-2.0 Models**: `google/metricx-24-hybrid-large-v2p6` + `Unbabel/wmt20-comet-qe-da` (no Gated/NC models or un-auditable LLMs in final blind test).
- **Contamination-Controlled Primary**: WMT23 + WMT24 MQM (`Apache-2.0`, `973` docs total; `CAL=384, TEST=400` in pooled split; `<v>` tags stripped; locked threshold `doc_mqm >= -2.0`).
- **Historical Benchmark**: WMT20–22 MQM + `MLQE-PE` (`CC0-1.0`, Source-article-level aggregate quality, zero-leakage source-article splits, locked threshold `doc_z_mean >= 0.0`). `ACTER` & `WMT23/24 QE` Indic tracks permanently excluded.

## K-003: Core Theory Library `src/certiqe_core.py` v3.1.1
- Stdlib-only (`math` + `fractions.Fraction` + log-space `math.lgamma` large-N binomial CDF), `21/21` unit tests PASS.

## K-004: Final Held-Out `TEST` Blind Evaluation Verified Findings (`A-S5`, `5,535` docs / `29,832` segs, 2026-12-07)
- **100% PAC Risk Validity on Unseen `TEST`**: All `24/24` certified (`M=1` & `M=19`, `delta=0.05`) configurations strictly satisfied `actual_test_fp_risk <= tau` (`0` violations). In contrast, indirect class-conditional CP severely violated `tau` on contamination-controlled `WMT23_24_ALL_POOLED` (`34.78%` at `alpha=0.10`, `35.04%` at `alpha=0.20`), `WMT23_zh-en` (`38.89%`), and `WMT24_en-de` (`23.08%`).
- **Theorem T2 Reproduced on Unseen `TEST`**:
  - `MLQE-PE_ru-en` (`tau=0.15`): `F2_pred_opt` (`AUROC=0.7526`) < `F3_cert_opt` (`0.7629`) / `F0_metricx` (`0.7669`) yet `M=1 TEST cov = 70.36%` (`fp=11.39% <= 15%`) vs `40.54%` / `31.50%`.
  - `MLQE-PE_en-zh` (`tau=0.20`): `F1_heuristic_W1_4` (`AUROC=0.7064`) < `F0_metricx` (`0.7176`) yet `M=1 TEST cov = 25.42%` (`fp=19.03% <= 20%`) vs `0.00%`.
- **Interface 5 Unlabeled Shift Detection on Unseen `TEST`**: `0/16` in-domain false alarms (`rho_lb_k4 == rho_lb_k10 == 0.0000` on all 16 pairs), and strong certified shift detection on low-resource cross-lingual transfer (`MLQE-PE en-de -> si-en`: `rho_lb_k10=0.4501`; `en-de -> ne-en`: `rho_lb_k4=0.5847`; `en-de -> ro-en`: `rho_lb_k10=0.2096`; `TrackA en-de -> WMT23 he-en`: `rho_lb_k10=0.1350`).
- **1,000-Resample Paired Bootstrap (`seed=2026`) Routing Gains on Unseen `TEST`**: Statistically significant (95% CI strictly `> 0`) on `WMT23_24_ALL_POOLED` (`+4.88 pp [+1.47, +8.55]` vs random at `B=30%`), `WMT23_he-en` (`+12.56 pp [+0.66, +25.57]` vs random at `B=30%`), `TrackA_en-de_pooled` (`+11.78 pp [+6.73, +17.17]` vs heuristic at `B=50%`), `TrackA_zh-en_pooled` (`+12.74 pp [+5.02, +20.46]` vs heuristic at `B=50%`), `MLQE-PE_si-en` (`+25.00 pp [+12.50, +40.00]` vs heuristic at `B=50%`, residual error `0.0000`!), and every nonzero budget point on `MLQE-PE_ru-en`, `en-de`, `en-zh`.
