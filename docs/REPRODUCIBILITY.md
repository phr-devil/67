# CertiQE V2 — Reproducibility, Lineage, Failures & Handoff (`docs/REPRODUCIBILITY.md`)

- **Manuscript ID**: `NOT_ASSIGNED`
- **Repository Scope**: Self-contained A-Track delivery package (`A-S0` through `A-S6`, frozen `2026-12-07`).

---

## 1. End-to-End Traceability Matrix (Claim → Theory → Code → Run → Evidence → Figure/Table)

| Claim ID | Core Finding | Theory Anchor | Producing Code & Run ID | Raw Evidence CSV / Artifact | Manuscript Figure & Table | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `C-001` | Track A MQM (16 subsets, 2,183 docs) zero-overlap splits & taxonomy audit | Zero-leakage assumption | `experiments/A-S1/study.py` (`A-S1`) | `A-S1_CORPUS_STATS.csv`, `data/splits/track_a_splits.json` | Text / Setup | **VERIFIED** (`A-S1/verify.py`) |
| `C-002` | `MLQE-PE` official split has 99–100% source-article leakage; fixed via source-article re-split | Exchangeability boundary | `experiments/A-S1/study.py`, `experiments/A-S2d/audit_mlqe_structure.py` (`A-S1`, `A-S2d`) | `A-S2d_CONTAMINATION_AUDIT.md`, `data/splits/track_b_mlqe_splits.json` | Text / Setup | **VERIFIED** (`A-S1`, `A-S2d/verify.py`) |
| `C-004` | T-S1 (4/4), T-S2 (3/3), T-V2 (3/3), 20-cell CP table & `certiqe_core.py` v3.1.1 (21/21 unit tests) | T-S1, T-S2, T1–T3 | `src/certiqe_core.py`, `check_ts1/ts2/tv2_theory.py` (`A-S2a`–`A-S3`) | `experiments/A-S2c/cp_exact_20cells.csv` | `docs/THEORY.md` | **VERIFIED** (stdlib-only) |
| `C-005` | `DEV`/`CAL` fusion study & frozen parameters (`Route A`, zero `TEST` touch) | T1, T2 | `experiments/A-S4/run_fusion_study.py` (`A-S4`) | `experiments/A-S4/frozen_fusion_params.json`, `A-S4_FUSION_REPORT.md` | Setup / Ablation | **VERIFIED** (`A-S4/verify.py`) |
| `C-006a` | Held-out `TEST`: Direct PAC `0/24` violations & honest refusal vs. CP `34.78%–38.89%` blowup | T-S1.3, Theorem T1 | `experiments/A-S5/eval_final_test.py` (`A-S5`) | `experiments/A-S5/final_table1_direct_vs_cp_test.csv` | `Table 1` (`tables/table1_to_4.tex`), `Figure 1` (`figures/fig1_direct_vs_cp_test.pdf`) | **VERIFIED** (`A-S5`, `A-S6/verify.py`) |
| `C-006b` | Held-out `TEST`: Theorem T2 separation reproduced on `MLQE-PE ru-en` & `en-zh` | Theorem T2 | `experiments/A-S5/eval_final_test.py` (`A-S5`) | `experiments/A-S5/final_table2_fusion_t2_test.csv` | `Table 2`, `Figure 2` (`figures/fig2_t2_separation_test.pdf`) | **VERIFIED** (`A-S5`, `A-S6/verify.py`) |
| `C-006c` | Held-out `TEST`: `0/16` in-domain false alarms, strong cross-lingual shift detection & `+0.0361` TV reserve | Theorem T3 (Parts A & B) | `experiments/A-S5/eval_final_test.py` (`A-S5`) | `experiments/A-S5/final_table3_shift_and_tv_test.csv` | `Table 3`, `Figure 3` (`figures/fig3_shift_tv_and_reserve_test.pdf`) | **VERIFIED** (`A-S5`, `A-S6/verify.py`) |
| `C-006d` | Held-out `TEST`: 1,000-resample paired Bootstrap (`seed=2026`) routing gains | Theorem T3 (Part C) | `experiments/A-S5/eval_final_test.py` (`A-S5`) | `experiments/A-S5/final_table4_routing_bootstrap_test.csv` | `Table 4`, `Figure 4` (`figures/fig4_routing_bootstrap_test.pdf`) | **VERIFIED** (`A-S5`, `A-S6/verify.py`) |

---

## 2. Data Sources, Licenses & What Is Included vs. Excluded in Git

| Asset | Source / Provenance | License | In Git Repo? | Notes |
| :--- | :--- | :--- | :---: | :--- |
| `data/splits/*.json` | Generated in `A-S1` | Apache-2.0 | **YES** | Frozen zero-leakage `DEV`/`CAL`/`TEST` `doc_id` partitions. |
| `data/cache/*.tsv` | Cached scores & features (`A-S3_gpu`, `A-S4`, `A-S5`) | Derived from Apache-2.0 / CC0-1.0 | **YES** (~52 MB total, max 15.7 MB/file) | Enables 100% offline stdlib verification (`A-S4`, `A-S5`, `A-S6`) with zero GPU. |
| `data/licenses/` | Upstream license texts archived in `A-S1` | Original upstream | **YES** | Full license audit trail. |
| `data/raw/` | `google/wmt-mqm-human-evaluation` (Apache-2.0) & `MLQE-PE` (CC0-1.0) | Apache-2.0 / CC0-1.0 | **NO** (`.gitignore`) | Too large for Git; re-downloadable via `experiments/A-S1/study.py` if reproducing raw GPU inference from scratch. |
| `google/metricx-24-hybrid-large-v2p6` | Hugging Face Hub | Apache-2.0 | External (HF) | Needed only to re-run GPU inference (`A-S3_gpu`, `A-S5`). |
| `Unbabel/wmt20-comet-qe-da` | Hugging Face Hub | Apache-2.0 | External (HF) | Needed only to re-run GPU inference (`A-S3_gpu`, `A-S5`). |
| `.venv/` | Local Windows Python 3.12 CUDA 12.4 virtualenv | N/A | **NO** (`.gitignore`) | Recreate via pinned versions below if re-running GPU inference. |

### Permanently Excluded Datasets (Documented Negative Audit Decisions)
- `ACTER`, `WMT23 QE Task 1`, `WMT24 QE Task 3` (missing `doc_id` boundaries or missing clear `LICENSE`), and `WMT23 QE Task 2` (redundant with Track A MQM). See `A-S1_DATA_FREEZE_REPORT.md`.

---

## 3. Environment & Verification Commands

### Reference Workstation Environment (Used for `A-S0`–`A-S6`)
- **OS / CPU / GPU**: Windows 11, NVIDIA GeForce RTX 4080 (`15.99 GiB` VRAM), Driver `621.47`.
- **Python**: `3.12.10`.
- **GPU Inference `.venv`**: `torch==2.6.0+cu124`, `transformers==4.57.6`, `unbabel-comet==2.2.7`, `datasets==3.6.0`, `pyarrow==19.0.1`, `accelerate==1.16.0`, `bitsandbytes==0.50.2`, `numpy==1.26.4`.
- **Figure Generation**: `matplotlib==3.11.2`, `numpy`.
- **Verification**: **Python 3.12 standard library ONLY** (zero third-party dependencies).

### One-Click Reviewer Verification (No GPU, No Third-Party Packages)
```bash
python src/certiqe_core.py
python experiments/A-S2a/check_ts1_theory.py
python experiments/A-S2b/check_ts2_theory.py
python experiments/A-S3/check_tv2_theory.py
python experiments/A-S5/verify.py
python experiments/A-S6/verify.py
```

---

## 4. Key Technical Decisions, Negative Results & Known Defects

1. **Route A Lock (Exclusion of `COMETKiwi-22` & 7B–9B LLMs)**:
   - `Unbabel/wmt22-cometkiwi-da` returned HTTP 403 (gated `checkpoints/model.ckpt`; logged in `experiments/A-S4/cometkiwi22_manifest.json`). Rather than stalling or introducing un-auditable L6 pre-training contamination from 7B–9B LLMs, the Master Controller approved **Route A** (100% Apache-2.0 open models).
2. **Low-Resource Raw DA Threshold Collapse (`A-S2a`)**:
   - Raw DA thresholds 70/80 and `-0.5` collapsed class balance on low-resource `MLQE-PE` pairs; archived as negative evidence in `A-S2a_REPORT.md`. Locked unified threshold: `doc_z_mean >= 0.0` (Track B) and `doc_mqm >= -2.0` (Track A).
3. **Honest Refusal on Small-$n$ Contamination-Controlled WMT23/24 (`A-S5`)**:
   - Because single-LP `n_cal` is `37–78` and pooled AUROC is `~0.60`, Direct PAC outputs `NO_CERTIFIABLE_THRESHOLD` at $\tau \le 0.20$. This is **not** a bug — it is the exact manifestation of Corollary T1.1 ($n_A \ge 59$ needed even at 0 errors for $\tau=0.05$) and prevents the 34.78%–38.89% false-safety blowups seen in CP.
4. **Status Note in Frozen `RUNS.tsv` / `HANDOFF.md`**:
   - Because `experiments/A-S5/SHA256SUMS` hashes `HANDOFF.md`, `KNOWLEDGE.md`, `RUNS.tsv`, and `CLAIMS.md` at the moment `A-S5` finished, `RUNS.tsv` line 11 still says `COMPLETED_PENDING_APPROVAL` and `HANDOFF.md` says "awaiting Master Controller final acceptance". Master Controller formally approved `A-S5` before issuing `A-S6`; those 4 files are intentionally kept unmodified so `python experiments/A-S5/verify.py` continues to pass 100%.

---

## 5. Completed vs. Remaining / Next-Step Tasks

- **Completed & Frozen (`A-S0`–`A-S6`)**:
  - Data audit, license archiving, zero-leakage document splits (`A-S1`).
  - Theory numerical verification (`T-S1`, `T-S2`, `T-V2`) & stdlib core library `v3.1.1` (`A-S2a`–`A-S3`).
  - Open Apache-2.0 QE GPU inference on `DEV`/`CAL` & `W1`–`W4` fusion parameter freeze (`A-S3_gpu`, `A-S4`).
  - One-shot held-out `TEST` blind evaluation, 4 final CSV tables, 1,000-resample paired Bootstrap (`A-S5`).
  - 4 publication-grade 2D Morandi vector figures (`PDF` + 300 DPI `PNG`), `tables/table1_to_4.tex`, self-contained GitHub delivery docs (`A-S6`).
- **Remaining / Recommended Next Steps (Not Yet Executed)**:
  1. **Manuscript Drafting**: Integrate `tables/table1_to_4.tex` and `figures/fig1..4.pdf` into the full journal LaTeX manuscript.
  2. **Consolidate T-Track Formal Proof Appendix**: Export the complete prose LaTeX proofs of Theorems T1–T3 from the companion T-Track conversation into `docs/PROOFS_APPENDIX.tex` and audit every step against `docs/THEORY.md`.
  3. **Optional Future Work (Post-Freeze New Branch Only)**: If larger contamination-controlled MQM corpora (e.g., WMT25+ with $n_{\text{cal}} \ge 300$ per LP) become available under Apache-2.0, evaluate Direct PAC certification coverage in a new `V3` branch without altering the frozen `V2` blind-test archive.
