# CertiQE — Phase 2a (A-S2a) 理论核验、核心认证库与零泄漏类平衡审计报告

- **任务编号**：`A-S2a`（Phase 2a：纯 CPU 理论核验、核心认证库实现与零泄漏类平衡审计）
- **责任线**：A-Track（算法与工程开发线）
- **日期**：`2026-12-04`
- **零泄漏纪律**：本阶段所有类平衡统计严格仅加载 `DEV` 与 `CAL` 文档 ID，**代码层面完全禁止加载或读取任何 `TEST` 集标签**。

---

## 一、T-S1 理论数值独立核验（`experiments/A-S2a/check_ts1_theory.py`）

严格仅使用 Python 标准库（`math` 与 `fractions.Fraction`）完成全部 4 个模块独立核验，退出码 `0`：
1. **小样本分位数退化边界**：
   - $\alpha_y = 1/10$：$n_y \in [1..8]$ 时 $k_y > n_y$（严格退化）；$n_{\text{crit}} = 9$ 时 $k_y = 9 = n_{\text{crit}}$。
   - $\alpha_y = 1/20$：$n_y \in [1..18]$ 时 $k_y > n_y$（严格退化）；$n_{\text{crit}} = 19$ 时 $k_y = 19 = n_{\text{crit}}$。
2. **单侧 DKW PAC 样本量对照表**：
   - $(\delta, \varepsilon) \in \{0.10, 0.05\} \times \{0.10, 0.05\}$ 精确输出：`116`、`461`、`150`、`600`。
3. **跨语言域偏移选后风险上界**：
   - $\text{Acc} = 0$ 时严格返回字符串 `"N/A"`；$\text{Acc} \le \alpha_{\text{eff}}$ 时上界触达 `1`（发散为平凡界）；$\text{Acc} > \alpha_{\text{eff}}$ 时单调递减。
4. **高噪声检测器反例（纯 `Fraction` 精确验证）**：
   - `Acc_base == Fraction(9, 10)`、`R_sel_base == Fraction(0, 1)`
   - `lambda_1_comp == lambda_0_comp == Fraction(3, 5)`
   - `Acc_comp == Fraction(3, 5)`、`R_sel_comp == Fraction(1, 6)`

---

## 二、核心理论认证库与单元测试（`src/certiqe_core.py`）

严格仅依赖 Python 标准库，实现 T-S0 / T-S1 修订接口并通过 5 组边界与对抗性单元测试（`experiments/A-S2a/test_certiqe_core.py`，`5/5 OK`）：
1. `compute_doc_nonconformity`：显式拦截空 `source_doc_id`、`NaN`/`Inf`/越界 `r_qe`、`w_qe <= 0` 及非法 witness `(score, mask)`，统一返回 `NOT_APPLICABLE`，禁止静默截断。
2. `calibrate_tristate_thresholds`：全局强制校验 `source_doc_id` 唯一性（拒绝重复展开）；参数严格命名 `alpha_1` 与 `alpha_0`；当任一类 $n_y < 1/\alpha_y - 1$ 触发分位数退化时返回 `DEGENERATE_QUANTILE` / `NOT_APPLICABLE` 并阻断。
3. `evaluate_tristate_decisions`：输出四子态（`CERTIFIED_PASS`、`CERTIFIED_ERROR`、`UNRESOLVED_AMBIGUOUS`、`UNRESOLVED_EMPTY`）及全部覆盖率与三项选后风险（对应接受集为空时严格返回 `"N/A"`）。

---

## 三、零泄漏文档级标签阈值与类平衡审计（仅 DEV 与 CAL）

完整明细见 `A-S2a_CLASS_BALANCE_AUDIT.csv`（58 行）；主轴 A 确定性单系统抽样清单已冻结于 `data/splits/track_a_single_system_dev_cal.tsv`（889 篇 `DEV/CAL` 源文档，不含任何 `TEST` 文档）。

### 3.1 主轴 A 核心结果（`deterministic_single_system` 与文档簇聚合）

| 子集 | 聚合口径 | 候选阈值 | DEV (`n_1 / n_0`) | CAL (`n_1 / n_0`) | CAL Pass 率 | $\alpha=0.10$ ($n_y \ge 9$) | $\alpha=0.20$ ($n_y \ge 4$) |
| :--- | :--- | :--- | :--- | :--- | ---: | :---: | :---: |
| `TrackA_en-de_pooled` | `deterministic_single_system` | `no_major_critical` | `69 / 80` | `143 / 155` | 48.0% | PASS | PASS |
| `TrackA_en-de_pooled` | `deterministic_single_system` | `doc_mqm>=-1.0` | `61 / 88` | `130 / 168` | 43.6% | PASS | PASS |
| `TrackA_en-de_pooled` | `deterministic_single_system` | **`doc_mqm>=-2.0`** | `81 / 68` | **`182 / 116`** | **61.1%** | **PASS** | **PASS** |
| `TrackA_zh-en_pooled` | `deterministic_single_system` | `no_major_critical` | `37 / 92` | `59 / 199` | 22.9% | PASS | PASS |
| `TrackA_zh-en_pooled` | `deterministic_single_system` | `doc_mqm>=-1.0` | `33 / 96` | `56 / 202` | 21.7% | PASS | PASS |
| `TrackA_zh-en_pooled` | `deterministic_single_system` | **`doc_mqm>=-2.0`** | `44 / 85` | **`89 / 169`** | **34.5%** | **PASS** | **PASS** |
| `TrackA_WMT23_he-en` | `deterministic_single_system` | `no_major_critical` | `2 / 16` | `10 / 27` | 27.0% | PASS（擦边） | PASS |
| `TrackA_WMT23_he-en` | `deterministic_single_system` | `doc_mqm>=-1.0` | `4 / 14` | `13 / 24` | 35.1% | PASS | PASS |
| `TrackA_WMT23_he-en` | `deterministic_single_system` | **`doc_mqm>=-2.0`** | `10 / 8` | **`21 / 16`** | **56.8%** | **PASS** | **PASS** |
| `TrackA_WMT23_he-en` | `deterministic_single_system` | `doc_mqm>=-5.0` | `15 / 3` | `31 / 6` | 83.8% | **FAIL (退化)** | PASS |
| `TrackA_WMT23_he-en` | `doc_cluster_worst` | `doc_mqm>=-1.0 / -2.0` | `0 / 18` ; `1 / 17` | `0 / 37` ; `4 / 33` | 0% / 10.8% | **FAIL (退化)** | FAIL / PASS |

- **主轴 A 阈值推荐**：主口径采用 **`deterministic_single_system` + `doc_mqm >= -2.0`**（辅以 `no_major_critical` 与 `doc_cluster_mean` + `doc_mqm >= -2.0` 作稳健性消融），在 `en-de_pooled`、`zh-en_pooled`、`WMT23_he-en` 上均类平衡良好且全面满足 $\alpha = 0.10$ 非退化条件。

### 3.2 主轴 B 核心结果（MLQE-PE 全部 7 个语对）

| 语对 | `doc_z_mean >= 0.0` CAL (`n_1 / n_0`) | `doc_z_mean >= -0.5` CAL (`n_1 / n_0`) | `doc_raw_mean >= 70.0` CAL (`n_1 / n_0`) | `doc_raw_mean >= 80.0` CAL (`n_1 / n_0`) | $\alpha=0.10$ 唯一全通阈值 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `si-en` | **`21 / 19`** (PASS) | `38 / 2` (FAIL) | `0 / 40` (FAIL) | `0 / 40` (FAIL) | **`doc_z_mean >= 0.0`** |
| `ne-en` | **`16 / 24`** (PASS) | `39 / 1` (FAIL) | `0 / 40` (FAIL) | `0 / 40` (FAIL) | **`doc_z_mean >= 0.0`** |
| `et-en` | **`23 / 17`** (PASS) | `36 / 4` (FAIL) | `14 / 26` (PASS) | `2 / 38` (FAIL) | **`doc_z_mean >= 0.0`** |
| `ro-en` | **`26 / 14`** (PASS) | `36 / 4` (FAIL) | `26 / 14` (PASS) | `5 / 35` (FAIL) | **`doc_z_mean >= 0.0`** |
| `ru-en` | **`843 / 230`** (PASS) | `964 / 109` (PASS) | `833 / 240` (PASS) | `611 / 462` (PASS) | 全部通过 |
| `en-de` | **`1131 / 661`** (PASS) | `1556 / 236` (PASS) | `1662 / 130` (PASS) | `1420 / 372` (PASS) | 全部通过 |
| `en-zh` | **`1070 / 708`** (PASS) | `1423 / 355` (PASS) | `925 / 853` (PASS) | `381 / 1397` (PASS) | 全部通过 |

- **主轴 B 重要负面发现**：低资源 `si-en` 与 `ne-en` 上绝对原始 DA 阈值（`>= 70`、`>= 80`）导致 `CAL` 中 `n_1 = 0`（完全退化）；`z_mean >= -0.5` 在全部 4 个 100 篇文档低资源/欧洲语对上均导致 `n_0 <= 4`（$\alpha=0.10$ 退化）。**唯有 `doc_z_mean >= 0.0` 在全部 7 个语对上全面通过 $\alpha = 0.10$ 与 $\alpha = 0.20$ 非退化检验**，建议锁定为主轴 B 统一二元质量阈值。

---

## 四、GPU 一键就绪探针（`src/check_gpu_ready.py`）

已提供 `python src/check_gpu_ready.py`，待用户升级 NVIDIA 驱动至 `>= 550` 并激活 Python 3.12 `.venv` 后一键核验 `torch`、CUDA、`RTX 4080` 显存、`transformers`、`unbabel-comet`、`datasets`、`accelerate`、`bitsandbytes`。
