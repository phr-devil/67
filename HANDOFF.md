# CertiQE V2 — HANDOFF.md (A-Track)

## 1. Project Identity
- **Project**: CertiQE V2 — Certifiable Translation Quality Estimation & Multi-Dimensional Error Auditing for Low-Resource Cross-Lingual Scenarios
- **Track**: A-Track (Local Workstation Algorithm & Engineering Development)
- **Workspace**: `d:\Antigravity\66`

## 2. Current Phase & Gate Status
- **Phase 0 (`A-S0`) – Phase 4 (`A-S4`)**: ALL APPROVED & FROZEN.
- **Phase 5 (`A-S5`: One-Shot Held-Out `TEST` Set Evaluation & 4 Final Publication Tables)**: **COMPLETED & VERIFIED — awaiting Master Controller final acceptance**.
- **Blind-Test Integrity**: `frozen_fusion_params.json` SHA-256 verified immutable (`53a42ea20e3a1ed4cbdd19190a1dd657ccd1501bafecdf935d80e163d63c3967`); zero parameter tuning on `TEST`; zero overlap between `TEST` (`5,535` docs) and `DEV`/`CAL` (`8,297` docs).

## 3. Frozen Phase 5 (`A-S5`) Deliverables
- `A-S5_FINAL_TEST_REPORT.md` — Final dual-tier Contamination-Controlled vs. Historical blind-test report.
- `experiments/A-S5/final_table1_direct_vs_cp_test.csv` (256 rows)
- `experiments/A-S5/final_table2_fusion_t2_test.csv` (768 rows)
- `experiments/A-S5/final_table3_shift_and_tv_test.csv` (48 rows)
- `experiments/A-S5/final_table4_routing_bootstrap_test.csv` (100 rows, 1,000 paired doc-level Bootstrap resamples, `seed=2026`)
- `data/cache/test_docs.tsv`, `test_segments.tsv`, `metricx24_large_test_*.tsv`, `wmt20_comet_qe_test_*.tsv`, `test_w3_w4_features.tsv`.
- `experiments/A-S5/verify.py` & `experiments/A-S5/SHA256SUMS`.

## 4. Next Step
- Awaiting Master Controller final acceptance of `A-S5` and transition to manuscript drafting / replication package assembly.
