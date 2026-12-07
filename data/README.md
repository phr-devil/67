# CertiQE Data Directory (`data/`)

## Policy
1. **Document-Level Splitting Only**: All Calibration and Test splits must partition strictly on verified unique `source_doc_id` values (`dev_docs ∩ cal_docs = ∅`, `dev_docs ∩ test_docs = ∅`, `cal_docs ∩ test_docs = ∅`). Sentence-level random shuffling is strictly forbidden.
2. **License Hygiene**: Record exact upstream license and commit/release version for every downloaded dataset in `data/raw/` and `A-S1_DATA_FREEZE_REPORT.md` before use.
3. **ACTER Exclusion**: Per Master Controller Phase 0 approval, `ACTER` is permanently excluded from the primary experiment suite.
