# CertiQE V2 — Mathematical Theory, Proofs, Boundaries & Audit (`docs/THEORY.md`)

> **Audit Provenance Notice (`theorem-and-claim-audit`)**:
> This repository is the **A-Track** (Algorithm, Empirical Audit & Replication) repository of CertiQE V2. All mathematical statements below are extracted directly from the frozen verification code (`src/certiqe_core.py` v3.1.1, `experiments/A-S2a/check_ts1_theory.py`, `experiments/A-S2b/check_ts2_theory.py`, `experiments/A-S3/check_tv2_theory.py`) and audited stage reports.
> - **Verified in this repo (exact arithmetic / machine-checked)**: All finite-sample bounds, degeneracy thresholds, exact rational counterexamples, and numerical identities listed below are independently verified using Python standard library `fractions.Fraction` and `math` with zero third-party dependencies.
> - **External companion artifact (not stored as `.tex` here)**: Full prose LaTeX proofs authored in the separate **T-Track** (Theory conversation) are **not** bundled as standalone `.tex` files in this repository. Where a general theorem proof relies on standard results (Clopper–Pearson binomial inversion, DKW inequality, total variation coupling, greedy knapsack), a concise self-contained proof sketch is given and clearly tagged as `[Proof Sketch / Standard Result]` so collaborators never confuse numerical verification with a formal journal proof appendix.

---

## 1. Notation & Probability Space

| Symbol | Domain / Type | Definition |
| :--- | :--- | :--- |
| $X \in \mathcal{X}$ | Document tuple | Source document + MT hypothesis (after stripping `<v>` span tags). |
| $Y \in \{0, 1\}$ | Binary label | Document quality label: $Y = 1$ (**Pass / Acceptable**), $Y = 0$ (**Bad / Unacceptable**). Track A primary: $\text{doc\_mqm} \ge -2.0$; Track B (MLQE-PE): $\text{doc\_z\_mean} \ge 0.0$. |
| $E = \mathbf{1}\{Y = 0\}$ | $\{0, 1\}$ | True document error indicator ($E = 1$ iff unacceptable translation). |
| $s(X) \in [0, 1]$ | Real scalar | Document-level risk score (higher = higher estimated risk of error). In V2, $s(X)$ is either single-model $W_1$ or DEV-frozen multi-source fusion over $W_1$–$W_4$. |
| $A_\lambda(X) = \mathbf{1}\{s(X) \le \lambda\}$ | $\{0, 1\}$ | Auto-pass (acceptance) decision at threshold $\lambda \in \Lambda$. |
| $\mathcal{D}_{\text{DEV}}, \mathcal{D}_{\text{CAL}}, \mathcal{D}_{\text{TEST}}$ | Document sets | Strictly disjoint document-level partitions ($\text{doc\_id}$ boundary, zero overlap). |
| $n_{\text{cal}}, n_A, k_A$ | Non-negative integers | Calibration size $n_{\text{cal}}$; accepted calibration count $n_A = \sum_{i \in \text{CAL}} A_\lambda(X_i)$; false passes among accepted $k_A = \sum_{i \in \text{CAL}} A_\lambda(X_i) E_i$. |
| $\tau \in (0, 1)$ | Risk target | Target upper bound on **selection-conditioned false-pass risk** $R_{\text{FP}}(\lambda) = \mathbb{P}(Y = 0 \mid s(X) \le \lambda)$. |
| $\delta \in (0, 1)$ | Failure probability | PAC confidence failure probability (default $\delta = 0.05$, i.e., 95% confidence). |
| $M \in \{1, 19\}$ | Integer | Number of candidate thresholds tested on `CAL` ($M = 1$: single threshold pre-selected on `DEV`; $M = 19$: full grid with Bonferroni $\delta / M$). |
| $P, Q$ | Distributions on $\mathcal{X} \times \{0,1\}$ | Calibration distribution $P$ (`CAL`) and deployment distribution $Q$ (`TEST`). |
| $\text{TV}(P, Q)$ | $[0, 1]$ | Total variation distance $\frac{1}{2}\sum |P - Q|$ (or $\sup_B |P(B) - Q(B)|$). |
| $B \in [0, 1]$ | Budget fraction | Fraction of test documents routed to human post-editing / audit. |
| $\eta_{\text{human}} \in [0, 1)$ | Error rate | Residual human audit error rate (evaluated at $\eta_{\text{human}} \in \{0.00, 0.05\}$). |

---

## 2. Explicit Assumptions

1. **Document-Level Exchangeability / i.i.d. Sampling (In-Domain)**: Within each in-domain split (`CAL` and `TEST`), documents $(X_i, Y_i)$ are drawn i.i.d. from $P$ at the `doc_id` boundary. (For `MLQE-PE`, grouping is enforced at the Wikipedia source-article level; see `A-S2d_CONTAMINATION_AUDIT.md`.)
2. **Zero Calibration Leakage**: All score normalizers, fusion weights ($W_1$–$W_4$), and $M{=}1$ candidate thresholds $\lambda_{\text{DEV}}$ are fixed strictly on `DEV` before touching `CAL` or `TEST`.
3. **Distribution Shift Regime**: Under cross-lingual or domain shift ($Q \neq P$), in-domain PAC validity is replaced by the Joint TV Contrast Reserve and Interface 5 unlabeled shift lower bound.
4. **Routing Cost & Human Error Floor**: In offline audit routing, each document $i$ has known review cost $c_i > 0$ (unit cost $c_i = 1$ in `Table 4`; general $c_i$ in Theorem T3) and human review reduces residual error to $\eta_{\text{human}}$ (never worsening documents whose estimated auto-risk is already $\le \eta_{\text{human}}$).

---

## 3. Core Theorems, Proofs & Audit Status

### 3.1 T-S1: Why Indirect Class-Conditional Conformal Prediction Fails at Small $n$ & Under Shift

- **Result T-S1.1 (Small-Sample Conformal Quantile Degeneracy)** — `[Exact Arithmetic Verified: experiments/A-S2a/check_ts1_theory.py]`
  - In split class-conditional CP with $n_y$ calibration examples of class $y$ and nominal miscoverage $\alpha_y \in (0, 1)$, the finite-sample order statistic index is $k_y = \lceil (n_y + 1)(1 - \alpha_y) \rceil$.
  - **Degeneracy threshold**: Whenever $n_y < n_{\text{crit}} = \lceil 1/\alpha_y - 1 \rceil$, we have $k_y > n_y$, forcing the conformal quantile to $+\infty$ (degenerate / vacuous).
  - Exact verified values: $\alpha_y = 1/10 \implies n_{\text{crit}} = 9$ ($n_y \in [1, 8]$ degenerate); $\alpha_y = 1/20 \implies n_{\text{crit}} = 19$ ($n_y \in [1, 18]$ degenerate).

- **Result T-S1.2 (One-Sided DKW Sample Complexity vs. Clopper–Pearson)** — `[Exact Arithmetic Verified: A-S2a & A-S2b]`
  - One-sided DKW requires $n_{\text{req}} = \lceil \ln(1/\delta) / (2\varepsilon^2) \rceil$: for $(\delta, \varepsilon) \in \{(0.10, 0.10), (0.10, 0.05), (0.05, 0.10), (0.05, 0.05)\}$, $n_{\text{req}} = (116, 461, 150, 600)$.
  - **T-S2 Improvement**: Exact Clopper–Pearson binomial upper bound $u_{\text{CP}}(n_y, r, \delta)$ solving $\mathbb{P}(\text{Bin}(n_y, u) \le r) = \delta$ is **strictly tighter** than DKW ($\varepsilon_{\text{vs\_emp}} = u_{\text{CP}} - r/n_y < \varepsilon_{\text{DKW}}$) across all 20 verified $(n_y, \alpha_y, \delta)$ cells (`experiments/A-S2c/cp_exact_20cells.csv`).

- **Result T-S1.3 (Post-Selection Risk Blowup of Indirect CP)** — `[Proof Sketch / Verified in Fraction: A-S2a]`
  - Even if class-conditional CP controls marginal false-pass probability $\mathbb{P}(A(X)=1, Y=0) \le \alpha_{\text{eff}}$, the **selection-conditioned false-pass risk** satisfies only:
    $$R_{\text{FP}} = \mathbb{P}(Y = 0 \mid A(X) = 1) = \frac{\mathbb{P}(A(X)=1, Y=0)}{\mathbb{P}(A(X)=1)} \le \min\!\left(1, \frac{\alpha_{\text{eff}}}{\text{Acc}}\right), \quad \text{and } \text{N/A if } \text{Acc} = 0.$$
  - **Critical consequence**: Whenever acceptance rate $\text{Acc}$ is small or bad-translation base rate $\pi_0$ is high, indirect CP suffers severe false-safety blowups ($R_{\text{FP}} \gg \alpha$). Empirically confirmed on held-out `TEST`: `WMT23_24_ALL_POOLED` reached **34.78%** actual false-pass risk at nominal $\alpha = 0.10$ (`Table 1`).

---

### 3.2 Theorem T1 (CertiQE V2): Direct Selection-Conditioned PAC Risk & Zero-Error Hard Limit

- **Statement** `[Proof Sketch / Standard Clopper–Pearson + Union Bound; Verified: src/certiqe_core.py, experiments/A-S3/check_tv2_theory.py]`
  - Fix a finite candidate threshold set $\Lambda$ of size $M = |\Lambda|$ chosen independently of `CAL` ($M=1$ via `DEV` pre-selection, or $M=19$ fixed grid).
  - For each $\lambda \in \Lambda$, condition on the accepted calibration subset $S_\lambda = \{i \in \text{CAL} : s(X_i) \le \lambda\}$ of size $n_A(\lambda) = |S_\lambda|$ with observed false passes $k_A(\lambda) = \sum_{i \in S_\lambda} E_i$.
  - Under i.i.d. sampling from $P$, conditional on $n_A(\lambda) > 0$, $k_A(\lambda) \sim \text{Bin}(n_A(\lambda), R_{\text{FP}}(\lambda))$.
  - Let $U_{\delta/M}(k_A, n_A)$ be the exact Clopper–Pearson upper confidence bound solving $\mathbb{P}(\text{Bin}(n_A, u) \le k_A) = \delta / M$ (with $U = 1$ if $n_A = 0$ or $k_A = n_A$).
  - Certifying any $\lambda$ with $U_{\delta/M}(k_A(\lambda), n_A(\lambda)) \le \tau$ guarantees:
    $$\mathbb{P}_{\text{CAL}}\!\left(\exists\, \lambda \in \Lambda_{\text{cert}} : R_{\text{FP}}(\lambda) > \tau\right) \le \delta.$$
  - If no $\lambda \in \Lambda$ satisfies $U_{\delta/M}(k_A(\lambda), n_A(\lambda)) \le \tau$, the certifier outputs `NO_CERTIFIABLE_THRESHOLD` (honest refusal).

- **Corollary T1.1 (Zero-Error Statistical Hard Limit)** — `[Exact Proof & Verified: experiments/A-S3/check_tv2_theory.py]`
  - Even with **zero observed errors** ($k_A = 0$), $U_\delta(0, n_A) = 1 - \delta^{1/n_A}$.
  - At $\delta = 0.05$: $U_{0.05}(0, 15) \approx 0.18104$, $U_{0.05}(0, 40) \approx 0.07216$, $U_{0.05}(0, 58) \approx 0.05034 > 0.05$, and $U_{0.05}(0, 59) \approx 0.04951 \le 0.05$.
  - Therefore, **no distribution-free method can certify $\tau = 0.05$ at 95% confidence with $n_A \le 58$**, regardless of model accuracy. This explains why small-$n$ contamination-controlled WMT23/24 language pairs ($n_{\text{cal}} \in [37, 78]$) honestly refuse certification.

---

### 3.3 Theorem T2: Predictive-vs-Certifiable Separation

- **Statement** `[Exact Pure-Rational Counterexample Verified in Fraction: experiments/A-S3/check_tv2_theory.py]`
  - Optimizing global ranking/calibration metrics (AUROC, MSE) does **not** maximize certified pass coverage $\text{Acc}_{\text{cert}}(\tau)$ under a strict tail false-pass bound $\tau$.
  - **Constructive Counterexample** (20 equal-weight documents: 10 Pass $e=0$, 10 Error $e=1$):
    - Scorer $\beta_{\text{pred}}$: 1 Error at $r=0$, 10 Pass at $r=1/2$, 9 Error at $r=1$.
    - Scorer $\beta_{\text{cert}}$: 5 Pass at $r=0$, 10 Error at $r=1/2$, 5 Pass at $r=1$.
    - Exact rational metrics:
      $$\text{AUROC}(\beta_{\text{pred}}) = \frac{9}{10} > \frac{1}{2} = \text{AUROC}(\beta_{\text{cert}}), \qquad \text{MSE}(\beta_{\text{pred}}) = \frac{7}{40} < \frac{3}{8} = \text{MSE}(\beta_{\text{cert}}),$$
      yet at $\tau = 1/20$:
      $$\text{Acc}_{\text{cert}}(\beta_{\text{pred}}, 1/20) = 0 < \frac{1}{4} = \text{Acc}_{\text{cert}}(\beta_{\text{cert}}, 1/20).$$
  - **Empirical Confirmation on Unseen `TEST` (`Table 2`, `Figure 2`)**:
    - `MLQE-PE ru-en` ($\tau=0.15$): `F2_pred_opt` has the lowest unseen `TEST AUROC` (`0.7526`) yet the highest $M{=}1$ certified coverage (`70.36%`, risk `11.39% <= 15%`), beating `F3_cert_opt` (`0.7629`, `40.54%`) and `F0_metricx_W1` (`0.7669`, `31.50%`).
    - `MLQE-PE en-zh` ($\tau=0.20$): `F1_heuristic_W1_4` (`AUROC=0.7064`) achieves `25.42%` coverage (`risk=19.03% <= 20%`), beating higher-AUROC `F0_metricx_W1` (`0.7176`, `0.00%`).

---

### 3.4 Theorem T3: Joint TV Contrast Reserve, Interface 5 Unlabeled Shift Audit & Optimal Routing

- **Part A — Joint TV Contrast Reserve** `[Proof Sketch / Verified in Fraction: experiments/A-S3/check_tv2_theory.py, src/certiqe_core.py]`
  - Define the bounded contrast function $g_\tau(Z) = \mathbf{1}_E(Z) - \tau \mathbf{1}_A(Z) \in [-\tau, 1-\tau]$, whose range is identically $(1-\tau) - (-\tau) = 1$ for every $\tau \in (0, 1)$.
  - Note that $R_{\text{FP}}^Q(\lambda) \le \tau \iff \mathbb{E}_Q[g_\tau(Z)] \le 0$.
  - By the dual variational characterization of TV distance for any range-1 function:
    $$\mathbb{E}_Q[g_\tau(Z)] \le \mathbb{E}_P[g_\tau(Z)] + \text{TV}(P, Q) = \mathbb{P}_P(A, E) - \tau \mathbb{P}_P(A) + \text{TV}(P, Q).$$
  - Letting $U(a)$ be the Clopper–Pearson upper bound on $a = \mathbb{P}_P(A, E)$ and $L(b)$ be the Clopper–Pearson lower bound on $b = \mathbb{P}_P(A)$ (at split confidence $\delta/2$ each), the **conservative finite-sample Joint TV Contrast Reserve** is:
    $$\hat{\rho}_{\max} = \tau L(b) - U(a), \qquad \text{with point estimate } \rho_{\max} = \tau \hat{b} - \hat{a}.$$
  - Whenever $\text{TV}(P, Q) \le \hat{\rho}_{\max}$ (and $\hat{\rho}_{\max} > 0$), target-domain risk remains $\le \tau$ with confidence $1 - \delta$.

- **Part B — Interface 5 Unlabeled Distribution-Shift Lower Bound ($\hat{\rho}_{\text{LB}, K}$)** `[Proof Sketch / Implemented: src/certiqe_core.py:L584]`
  - By data processing inequality, for any $K$-bin histogram discretization $\phi_K(s(X))$ of unlabeled risk scores on `CAL` ($n_{\text{cal}}$) and `TEST` ($n_{\text{test}}$), $\text{TV}(P, Q) \ge \text{TV}(P_{\phi_K}, Q_{\phi_K})$.
  - Using finite-sample $L_1$ concentration (Bretagnolle–Huber–Carol / multinomial concentration penalty $\varepsilon_K(\delta, n_{\text{cal}}, n_{\text{test}})$), Interface 5 computes:
    $$\hat{\rho}_{\text{LB}, K} = \max\!\left(0,\; \widehat{\text{TV}}_K(P, Q) - \varepsilon_K\right).$$
  - **Empirical Result (`Table 3`, `Figure 3`)**: Exact **0 / 16 false alarms** (`0.0000`) across all in-domain `CAL -> TEST` pairs ($K \in \{4, 10\}$), and strong certified shift warnings on cross-lingual low-resource transfers (up to `0.5847` on `en-de -> ne-en`).

- **Part C — Expected-Risk-Reduction Routing Under Human Error Floor** `[Exact Proof & Verified in Fraction: experiments/A-S3/check_tv2_theory.py]`
  - Given estimated document error probability $\hat{r}_i \in [0, 1]$, review cost $c_i > 0$, and human error floor $\eta_{\text{human}}$, the expected error reduction of routing document $i$ is $\Delta_i = \max(0, \hat{r}_i - \eta_{\text{human}})$.
  - Under fractional/discrete budget $B$, sorting documents with $\Delta_i > 0$ in descending order of **marginal gain per unit cost** $\Delta_i / c_i$ (and skipping saturated documents with $\hat{r}_i \le \eta_{\text{human}}$) maximizes expected risk reduction and yields a convex Risk–Budget frontier.

---

## 4. Applicability Boundaries & Honest Limitations

1. **Finite-Sample Certification Floor**: Below $n_A = 59$ (for $\tau=0.05, \delta=0.05$), distribution-free PAC certification is mathematically impossible (Corollary T1.1). In low-sample regimes (`WMT23/24` single LPs, $n_{\text{cal}} \in [37, 78]$), CertiQE V2 honestly refuses auto-pass certification and relies on Expected-Risk-Reduction Routing (`Table 4`).
2. **Multiple-Testing Dilution ($M{=}1$ vs. $M{=}19$)**: Full-grid Bonferroni ($M{=}19$) can collapse coverage to `0.00%` when `DEV` pre-selection ($M{=}1$) certifies non-trivial coverage (e.g., `MLQE-PE ru-en`, $\tau=0.10$, `F1_cross_model_ens`: `14.63%` at $M{=}1$ vs `0.00%` at $M{=}19$). Both are always reported side by side.
3. **Small-$n$ Reserve Exhaustion**: Conservative TV reserve $\hat{\rho}_{\max}$ can become negative at small $n$ even when point reserve is positive (e.g., `MLQE-PE ro-en`, $n=40$: $\rho_{\max} = +0.0950$ vs $\hat{\rho}_{\max} = -0.0449$).
4. **Missing Standalone LaTeX Proof Appendix**: As noted in the header, complete journal-formatted prose proofs from the companion T-Track conversation are not yet compiled into a `.tex` appendix in this repository.
