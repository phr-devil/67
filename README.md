# CertiQE V2 — Certifiable Translation Quality Estimation & Multi-Dimensional Error Auditing

> **Self-Contained Collaborator / AI Onboarding Protocol（自包含接收说明）**
> 收到本项目 URL 后，先读 README、manifest 和 AGENTS，再按索引阅读核心理论、代码、原始结果及接续材料，固定实际 Git 版本。报告研究问题、理论与边界、算法、真实成果及证据、失败与未完成事项、复现条件和后续建议。注明来源及不可读内容；无需额外 Prompt 或 Skill。默认只读，除非用户要求继续开发。

---

## Navigation Index (Start Here)

- **Governance & Audit Rules**: [AGENTS.md](AGENTS.md)
- **Machine-Readable Project & Evidence Manifest**: [manifest.json](manifest.json)
- **Mathematical Theory, Proofs, Boundaries & Audit**: [docs/THEORY.md](docs/THEORY.md)
- **Algorithm Specification & Formula-to-Code Mapping**: [docs/ALGORITHM.md](docs/ALGORITHM.md)
- **Reproducibility, Lineage, Negative Results & Next Steps**: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)
- **Core Library (v3.1.1, Stdlib-Only)**: [src/certiqe_core.py](src/certiqe_core.py)
- **Final Held-Out `TEST` Blind Report**: [A-S5_FINAL_TEST_REPORT.md](A-S5_FINAL_TEST_REPORT.md)
- **Publication Figures & LaTeX Tables**: [figures/](figures/) (`fig1`–`fig4` PDF + 300 DPI PNG) & [tables/table1_to_4.tex](tables/table1_to_4.tex)
- **Historical Ledgers (Frozen at `A-S5`)**: [HANDOFF.md](HANDOFF.md) · [CLAIMS.md](CLAIMS.md) · [KNOWLEDGE.md](KNOWLEDGE.md) · [RUNS.tsv](RUNS.tsv)

---

## Research Overview

- **Problem & Motivation**: Reference-free Machine Translation Quality Estimation (QE) scores lack finite-sample safety guarantees for automated deployment. Naive indirect class-conditional Conformal Prediction (CP) controls marginal false-pass probability but suffers severe **selection-conditioned false-pass risk blowups** (`34.78%–38.89%` at nominal $\alpha=0.10$) on low-resource and contamination-controlled document-level benchmarks.
- **Technical Route (CertiQE V2, Route A — 100% Apache-2.0)**:
  1. **Direct Selection-Conditioned PAC Certification** (`Theorem T1`): Exact Clopper–Pearson binomial upper confidence bounds directly on accepted documents, supporting both `DEV` pre-selected single threshold ($M{=}1$) and full-grid Bonferroni ($M{=}19$), with honest refusal (`NO_CERTIFIABLE_THRESHOLD`) below the finite-sample limit ($n_A \ge 59$ for $\tau=0.05, \delta=0.05$).
  2. **Multi-Source Evidence Fusion & Predictive-vs-Certifiable Separation** (`Theorem T2`): Combines document mean ($W_1$), worst-segment tail ($W_2$), dispersion/length structure ($W_3$), and cross-model disagreement ($W_4$) from two 100% Apache-2.0 models (`google/metricx-24-hybrid-large-v2p6` + `Unbabel/wmt20-comet-qe-da`), demonstrating both theoretically and on unseen `TEST` that higher AUROC does not imply higher certified coverage.
  3. **Unlabeled Cross-Lingual Shift Audit & Joint TV Reserve** (`Theorem T3`, Interface 5): Zero-label finite-sample lower bound $\hat{\rho}_{\text{LB},K}$ (`0/16` in-domain false alarms; strong cross-lingual warnings up to `0.5847`) paired with conservative finite-sample Joint TV Contrast Reserve $\hat{\rho}_{\max}$.
  4. **Expected-Risk-Reduction Audit Routing** (`Theorem T3`): $\Delta_i / c_i$ greedy routing under human error floor $\eta_{\text{human}}$, delivering statistically significant residual error reductions (1,000 paired document-level Bootstrap resamples, `seed=2026`) even where small-$n$ certification honestly refuses.

---

## Verified Held-Out `TEST` Highlights (`5,535` Docs / `29,832` Segs, One-Shot Blind Test)

1. **100% PAC Risk Validity vs. CP False Safety (`Table 1`, `Figure 1`)**: `24/24` Direct PAC certified configs ($\delta=0.05$) achieve `actual_test_fp_risk <= tau` (**0 violations**); indirect CP hits `34.78%` (`WMT23_24_ALL_POOLED`, $\tau=0.10$), `38.89%` (`WMT23 zh-en`), and `33.33%` (`WMT23 he-en`, $\tau=0.20$).
2. **Theorem T2 Separation on Unseen `TEST` (`Table 2`, `Figure 2`)**: On `MLQE-PE ru-en` ($\tau=0.15$), `F2_pred_opt` has the lowest AUROC (`0.7526`) yet highest $M{=}1$ coverage (`70.36%`, risk `11.39%`); on `MLQE-PE en-zh` ($\tau=0.20$), `F1_heuristic_W1_4` (`AUROC=0.7064`) reaches `25.42%` coverage vs. `0.00%` for higher-AUROC `MetricX-24` (`0.7176`).
3. **Zero-False-Alarm Shift Audit (`Table 3`, `Figure 3`)**: `0/16` in-domain false alarms (`0.0000` at $K{=}4, 10$), strong cross-lingual warnings (`en-de -> ne-en`: `0.5847`, `en-de -> si-en`: `0.4501`, `TrackA en-de -> WMT23 he-en`: `0.1350`), and positive conservative TV reserve `+0.0361` on `MLQE-PE ru-en`.
4. **Paired Bootstrap Routing (`Table 4`, `Figure 4`)**: Significant gains (95% CI $> 0$) on contamination-controlled `WMT23_24_ALL_POOLED` (`+4.88 pp [+1.47, +8.55]` vs. random at $B=30\%$), low-resource `WMT23 he-en` (`+12.56 pp [+0.66, +25.57]`), and historical benchmarks (`MLQE-PE si-en`: `+25.00 pp [+12.50, +40.00]`, residual error `0.0000`).

---

## One-Command Offline Verification (Python 3.12 Standard Library Only)

All cached document/segment scores (`data/cache/`), frozen splits (`data/splits/`), frozen `A-S4` parameters, and final `A-S5`/`A-S6` outputs are included in this repository. Verify everything offline with **zero GPU and zero third-party packages**:

```bash
python src/certiqe_core.py
python experiments/A-S2a/check_ts1_theory.py
python experiments/A-S2b/check_ts2_theory.py
python experiments/A-S3/check_tv2_theory.py
python experiments/A-S5/verify.py
python experiments/A-S6/verify.py
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for raw dataset re-download instructions (`data/raw/` is excluded via `.gitignore`), GPU environment pins, negative results, and remaining next steps (journal manuscript drafting & T-Track formal LaTeX proof appendix consolidation).
