# CertiQE V2 — Algorithm Specification & Formula-to-Code Mapping (`docs/ALGORITHM.md`)

This document details the exact inputs, outputs, pseudocode, module entry points, numerical tolerances, and formula-to-code mappings for **CertiQE V2** (Route A: 100% Apache-2.0 open QE models).

---

## 1. End-to-End Pipeline Architecture

```text
[Raw WMT MQM & MLQE-PE]
        │  (A-S1: experiments/A-S1/study.py)
        ▼
[Frozen Zero-Leakage Document Splits: data/splits/*.json]  (DEV / CAL / TEST, 0 doc_id overlap)
        │  (A-S3_gpu & A-S5: strip <v> tags -> GPU inference on RTX 4080)
        ▼
[Open Apache-2.0 QE Scores: data/cache/*_{segs,docs}.tsv]
   • google/metricx-24-hybrid-large-v2p6  (W1_mx: doc mean, W2_mx: worst seg)
   • Unbabel/wmt20-comet-qe-da            (W1_cq: doc mean, W2_cq: worst seg)
        │  (A-S4 & A-S5: extract_w3_w4.py / extract_test_w3_w4.py)
        ▼
[Multi-Source Document Evidence W1–W4: data/cache/*_w3_w4_features.tsv]
   • W1: Document mean risk score (normalized to [0, 1])
   • W2: Worst-segment tail risk score
   • W3: Cross-segment risk dispersion / length-structure anomaly
   • W4: Cross-model disagreement |W1_mx - W1_cq| (with mask when single-model)
        │  (A-S4: DEV-only parameter fitting -> frozen_fusion_params.json)
        ▼
[Frozen Fusion Strategies F0–F3]  (SHA-256: 53a42ea20e3a1ed4cbdd19190a1dd657ccd1501bafecdf935d80e163d63c3967)
        │  (A-S5: One-shot blind evaluation on TEST, 5,535 docs / 29,832 segs)
        ▼
[CertiQE V2 Core Library: src/certiqe_core.py v3.1.1]
   1. Direct Selection-Conditioned PAC Certifier  -> Table 1 & Table 2
   2. Interface 5 Unlabeled Shift + TV Reserve    -> Table 3
   3. Expected-Risk-Reduction Audit Router        -> Table 4 (1,000 paired Bootstrap, seed=2026)
```

---

## 2. Core Algorithms (Pseudocode)

### Algorithm 1: Direct Selection-Conditioned PAC Certification (`calibrate_direct_selective_risk`)
- **Inputs**: Calibration pairs $\{(s_i, y_i)\}_{i=1}^{n_{\text{cal}}}$, target risk $\tau \in (0, 1)$, failure probability $\delta \in (0, 1)$, candidate thresholds $\Lambda$ of size $M \in \{1, 19\}$.
- **Outputs**: Certified threshold $\hat{\lambda}$ (maximizing calibration pass coverage), certified status (`OK` or `NO_CERTIFIABLE_THRESHOLD`), Clopper–Pearson upper bound $u_{\text{CP}}$.
- **Procedure**:
  1. Set per-threshold confidence $\delta' = \delta / M$.
  2. For each $\lambda \in \Lambda$:
     - Compute accepted count $n_A = |\{i : s_i \le \lambda\}|$ and false-pass count $k_A = |\{i : s_i \le \lambda \wedge y_i = 0\}|$.
     - If $n_A == 0$: $u_{\text{CP}} \leftarrow 1.0$; else solve $\mathbb{P}(\text{Bin}(n_A, u) \le k_A) = \delta'$ via 100-step bisection in log-space (`_clopper_pearson_upper_binom`).
     - If $u_{\text{CP}} \le \tau$: mark $\lambda$ as certifiable with coverage $n_A / n_{\text{cal}}$.
  3. If no $\lambda$ is certifiable, return `NO_CERTIFIABLE_THRESHOLD`. Otherwise return the certifiable $\lambda$ with maximum $n_A / n_{\text{cal}}$ (ties broken by smallest $u_{\text{CP}}$).

### Algorithm 2: Interface 5 Unlabeled Distribution-Shift Audit (`compute_unlabeled_shift_lower_bound`)
- **Inputs**: Unlabeled risk scores $S_{\text{cal}}$ ($n_{\text{cal}}$) and $S_{\text{test}}$ ($n_{\text{test}}$), number of quantile bins $K \in \{4, 10\}$, confidence $\delta = 0.05$.
- **Outputs**: Empirical histogram total variation $\widehat{\text{TV}}_K$, finite-sample penalty $\varepsilon_K$, certified lower bound $\hat{\rho}_{\text{LB}, K} = \max(0, \widehat{\text{TV}}_K - \varepsilon_K)$.
- **Procedure**:
  1. Partition $[0, 1]$ into $K$ bins using `CAL` empirical quantiles (fixed on `CAL`, zero `TEST` label access).
  2. Compute empirical bin histograms $\hat{p}$ on `CAL` and $\hat{q}$ on `TEST`; compute $\widehat{\text{TV}}_K = \frac{1}{2}\sum_{j=1}^K |\hat{p}_j - \hat{q}_j|$.
  3. Compute multinomial $L_1$ concentration tolerance $\varepsilon_K(\delta, K, n_{\text{cal}}, n_{\text{test}})$ and return $\max(0, \widehat{\text{TV}}_K - \varepsilon_K)$.

### Algorithm 3: Joint TV Contrast Reserve (`compute_joint_tv_contrast_reserve`)
- **Inputs**: $n_{\text{cal}}$, accepted count $n_A$, false-pass count $k_A$, target $\tau$, confidence $\delta$.
- **Outputs**: Point reserve $\rho_{\max} = \tau (n_A / n_{\text{cal}}) - (k_A / n_{\text{cal}})$, conservative finite-sample reserve $\hat{\rho}_{\max} = \tau L_{\delta/2}(n_A, n_{\text{cal}}) - U_{\delta/2}(k_A, n_{\text{cal}})$, status (`OK` if $\hat{\rho}_{\max} > 0$ else `SHIFT_RESERVE_EXHAUSTED`).

### Algorithm 4: Expected-Risk-Reduction Audit Routing (`route_expected_loss_reduction`)
- **Inputs**: Test document estimated error probabilities $\{\hat{r}_i\}_{i=1}^{n_{\text{test}}}$ (calibrated on `CAL` via isotonic/monotone binning or normalized risk score), review costs $\{c_i\}$, total budget $B$, human error floor $\eta_{\text{human}} \in \{0.00, 0.05\}$.
- **Outputs**: Routed document indices and residual expected/observed system error rate.
- **Procedure**:
  1. Compute marginal expected error reduction $\Delta_i = \max(0, \hat{r}_i - \eta_{\text{human}})$.
  2. Filter out saturated documents ($\Delta_i == 0$).
  3. Sort remaining documents descending by $\Delta_i / c_i$ (tie-break deterministically by `doc_id`).
  4. Greedily route documents until cumulative cost reaches budget $B$.

---

## 3. Exact Formula-to-Code Mapping (`src/certiqe_core.py` v3.1.1)

| Mathematical Object / Algorithm | File & Function | Line | Notes / Numerical Details |
| :--- | :--- | :---: | :--- |
| Document nonconformity & W1/W2 aggregation | `src/certiqe_core.py` :: `compute_doc_nonconformity` | L55 | Deterministic aggregation; validates finite bounds. |
| Indirect class-conditional CP calibration | `src/certiqe_core.py` :: `calibrate_tristate_thresholds` | L128 | Exact `Fraction` order-statistic index $k_y = \lceil (n_y+1)(1-\alpha_y)\rceil$; detects degeneracy. |
| Tri-state decision evaluator | `src/certiqe_core.py` :: `evaluate_tristate_decisions` | L224 | Evaluates Pass / Audit / Fail & selection-conditioned false-pass risk. |
| Large-$N$ log-space binomial CDF | `src/certiqe_core.py` :: `_binom_cdf_exact` | L345 | Uses `math.lgamma` in log-space (`v3.1.1` hotfix preventing `OverflowError` for $n \ge 1,000$). |
| Clopper–Pearson dual slack bound | `src/certiqe_core.py` :: `compute_clopper_pearson_bound` | L366 | Returns both `eps_vs_emp` and `eps_vs_target`; 100-step bisection ($\text{tol} \approx 2^{-100}$). |
| Interface 5 unlabeled shift lower bound | `src/certiqe_core.py` :: `compute_unlabeled_shift_lower_bound` | L584 | $K \in \{4, 10\}$ quantile bins on `CAL`; zero target labels. |
| Direct selection-conditioned PAC certifier | `src/certiqe_core.py` :: `calibrate_direct_selective_risk` | L680 | Supports both $M{=}1$ (DEV pre-selected) and $M{=}19$ (grid Bonferroni). |
| Joint TV contrast reserve | `src/certiqe_core.py` :: `compute_joint_tv_contrast_reserve` | L811 | Splits $\delta/2$ between Clopper–Pearson upper $U(a)$ and lower $L(b)$. |
| Expected-risk-reduction router | `src/certiqe_core.py` :: `route_expected_loss_reduction` | L863 | Sorts by $\Delta_i / c_i$, skips $\hat{r}_i \le \eta_{\text{human}}$. |
| DEV-frozen fusion parameters | `experiments/A-S4/frozen_fusion_params.json` | — | Full float64 precision (fixed 6-decimal rounding drift); fallback `if den <= 0: return w1_mx`. |
| One-shot `TEST` blind evaluator & Bootstrap | `experiments/A-S5/eval_final_test.py` | — | 1,000 paired document-level Bootstrap resamples (`seed=2026`). |

---

## 4. Numerical Tolerances & Engineering Safeguards

1. **Exact Rational Verification**: All theorem counterexamples (`T-S1`, `T-S2`, `T-V2`) run in `fractions.Fraction` with zero floating-point rounding error.
2. **Large-$N$ Stability (`v3.1.1`)**: Direct `math.comb(n, j) * p**j * (1-p)**(n-j)` overflows `float` at $n = 1,792$ (`MLQE-PE en-de`). `src/certiqe_core.py` computes log-probabilities via `math.lgamma(n+1) - math.lgamma(j+1) - math.lgamma(n-j+1) + j*log(p) + (n-j)*log(1-p)` with log-sum-exp stability.
3. **Full-Precision Parameter Serialization**: `experiments/A-S4/frozen_fusion_params.json` stores unrounded IEEE-754 float64 values so `A-S5/verify.py` reproduces all document boundary assignments with **0.0000** discrepancy.
4. **Tokenizer Compatibility**: `google/metricx-24-hybrid-large-v2p6` uses `AutoTokenizer.from_pretrained("google/mt5-xl", use_fast=False)` to avoid fast-tokenizer/protobuf conversion conflicts.
