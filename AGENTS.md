# CertiQE V2 — AGENTS.md (Engineering, Audit & Collaborator Onboarding Protocol)

## 0. Self-Contained Collaborator / AI Onboarding Protocol（自包含接收说明）
收到本项目 URL 后，先读 README、manifest 和 AGENTS，再按索引阅读核心理论、代码、原始结果及接续材料，固定实际 Git 版本。报告研究问题、理论与边界、算法、真实成果及证据、失败与未完成事项、复现条件和后续建议。注明来源及不可读内容；无需额外 Prompt 或 Skill。默认只读，除非用户要求继续开发。

---

This document codifies the non-negotiable engineering, statistical, and reproducibility governance rules enforced across all phases (`A-S0` through `A-S6`) of the CertiQE V2 A-Track repository.

## 1. Physical Separation of Experiment vs. Verification
- Every formal experimental stage (`A-S1` through `A-S6`) physically separates execution scripts (`study.py` / `eval_*.py` / `make_*.py`) from an independent verifier (`verify.py`).
- Every `verify.py` script MUST rely **exclusively on the Python standard library** (zero third-party imports such as `numpy`, `scipy`, `torch`, or `pandas`).

## 2. Strict Zero-Leakage & One-Shot Blind-Test Discipline
- All splits (`data/splits/`) are partitioned at the **document (`doc_id`) boundary** with programmatic zero-overlap assertions between `DEV`, `CAL`, and `TEST`.
- All fusion weights, score normalizations, and $M{=}1$ pre-selected thresholds were frozen strictly on `DEV`/`CAL` in `experiments/A-S4/frozen_fusion_params.json` (`SHA-256: 53a42ea20e3a1ed4cbdd19190a1dd657ccd1501bafecdf935d80e163d63c3967`).
- `TEST` (`5,535` documents, `29,832` segments) was unsealed **exactly once** in `A-S5` with zero reverse parameter tuning.

## 3. Immutability of Frozen Stage Directories
- Historical frozen stages (`experiments/A-S1/` through `experiments/A-S5/`, `data/splits/`, `src/certiqe_core.py`, and `HANDOFF.md` / `KNOWLEDGE.md` / `RUNS.tsv` / `CLAIMS.md` frozen at `A-S5`) MUST NOT be modified retroactively.
- All publication visualizations (`figures/`) and LaTeX tables (`tables/table1_to_4.tex`) in `A-S6` are generated programmatically from frozen `experiments/A-S5/final_table1..4.csv` with zero manual edits.

## 4. Dual-Tier Contamination-Controlled Reporting Standard
- Every table and figure distinguishes between:
  1. **Contamination-Controlled Primary Tier**: `WMT23` & `WMT24` MQM (strictly post-training for open QE models).
  2. **Historical Reference Tier**: `WMT20`–`WMT22` MQM (`Track A` pooled) and `MLQE-PE` (defined as *Source-article-level aggregate quality*).
- Both $M{=}1$ (DEV pre-selected single threshold) and $M{=}19$ (full-grid Bonferroni correction) are always reported side by side.
