# CertiQE V2 — Phase 4 (A-S4) 多源证据融合（W1–W4）、COMETKiwi 增补与认证瓶颈破局报告

- **任务编号**：`A-S4`（多源证据融合、COMETKiwi 增补、定理 T2 实证与 `M=1` vs `M=19` 认证协议对比）
- **日期**：`2026-12-07`
- **零泄漏纪律**：全部融合权重（`F2` 逻辑回归、`F3` 单纯形搜索）及 `M=1` 单阈值严格仅在 `DEV` 集冻结，认证严格在独立 `CAL` 集执行；**`TEST` 集 100% 物理封存，零读取、零推理、零触碰**。

---

## 一、COMETKiwi-22 增补实录与 W3/W4 轻量冲突特征提取

1. **`Unbabel/wmt22-cometkiwi-da`（Gated, `CC-BY-NC-SA-4.0`）状态实录**：
   - 运行 `experiments/A-S4/run_cometkiwi22.py` 拉取仓库时，前 2 个公开元数据文件下载成功，但拉取受限权重 `checkpoints/model.ckpt` 时因当前 HF 账号尚未在 `Unbabel/wmt22-cometkiwi-da` 模型页点击同意非商用协议返回 403，触发 `unbabel-comet` 抛出 `KeyError`（详情记录于 `experiments/A-S4/cometkiwi22_manifest.json`）。
   - 严格遵循主控规程：**未绕过许可，如实记录并无阻塞继续使用两大全开放 `Apache-2.0` 模型（`google/metricx-24-hybrid-large-v2p6` 与 `Unbabel/wmt20-comet-qe-da`）推进主线**。
2. **零 GPU 开销 W3/W4 冲突证据（`data/cache/dev_cal_w3_w4_features.tsv`，`8,297` 篇 `DEV`/`CAL` 文档）**：
   - `W1`：文档句级 QE 风险均值 `r_qe_mean`。
   - `W2`：局部严重错误风险 `0.70 * r_qe_max + 0.30 * w2_tail_frac`（`r_qe >= 0.25` 高风险句占比）。
   - `W3`：内容保真冲突见证（数字错配率 `0.45` + 跨文字体系归一化长度偏离 `0.40` + 大写专名/缩略词保留冲突 `0.15`，映射至 `[0, 1]`）。
   - `W4`：文档级一致性见证（句级 QE 标准差/极差断崖 `0.70` + 高频重复源实体译文一致性冲突 `0.30`；单句文档严格置 `w4_mask = 0` 并按活跃权重归一化）。

---

## 二、核心实证结果：`M=1` 破局、`F0–F3` 对比与定理 T2 分离现象

完整 768 行认证明细见 `experiments/A-S4/fusion_cert_results.csv`，64 行 T2 分离汇总见 `experiments/A-S4/t2_separation_summary.csv`，全部 `DEV` 冻结权重与阈值见 `experiments/A-S4/frozen_fusion_params.json`。

### 2.1 `M=1` 单阈值协议打破 `M=19` Bonferroni 稀释瓶颈（代表性历史基准，独立 `CAL` 认证）

| 子集（`n_cal`） | 策略 | `tau / delta` | `CAL AUROC` | **`M=1` 认证覆盖率（`u_delta`）** | `M=19` 认证覆盖率 | 关键结论 |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| `MLQE-PE_ru-en` (`1,073`) | `F0_comet20_W1` | `0.10 / 0.05` | `0.7702` | **`17.61%` (`0.0684`)** | `0.00%` | **`M=1` 在严格 `tau=0.10` 成功破局！** |
| `MLQE-PE_ru-en` (`1,073`) | `F1_cross_model_ens` | `0.10 / 0.05` | `0.7588` | **`14.73%` (`0.0895`)** | `0.00%` | 跨模型集成 + `M=1` 在 `tau=0.10` 破局 |
| `MLQE-PE_ro-en` (`40`) | `F0_metricx_W1` | `0.20 / 0.05` | `0.9780` | **`60.00%` (`0.1829`)** | `0.00%` | 小样本 40 篇文档下 `M=1` 实现 60% 认证放行 |
| `MLQE-PE_ro-en` (`40`) | `F1_cross_model_ens` | `0.20 / 0.10` | `0.9698` | **`67.50%` (`0.1853`)** | `0.00%` | 跨模型集成进一步提升小样本认证覆盖至 67.5% |
| `MLQE-PE_en-zh` (`1,778`) | `F1_cross_model_ens` | `0.15 / 0.05` | `0.7701` | **`9.45%` (`0.1479`)** | `0.00%` | `M=1` 在 `tau=0.15` 破局（`M=19` 为 0%） |
| `MLQE-PE_en-zh` (`1,778`) | `F0_metricx_W1` vs **`F1_heuristic_W1_4`** | `0.20 / 0.05` | `0.7601` vs `0.7497` | `0.00%` vs **`28.35%` (`0.1816`)** | `30.60%` vs `25.14%` | **加入 W2–W4 使 `M=1` 从 0% 跃升至 28.35%！** |

### 2.2 定理 T2（AUROC vs Certified Coverage@Risk 分离）实证观察
1. **`MLQE-PE_ru-en`（`tau=0.15, delta=0.05`）**：`F2_pred_opt` 的 `CAL AUROC = 0.7362` 低于 `F3_cert_opt`（`0.7389`）、`F0_metricx_W1`（`0.7471`）与 `F1_cross_model_ens`（`0.7588`），但 `F2_pred_opt` 的 `M=1` 认证覆盖率高达 **`70.92%`**（`u_delta=0.1463`），显著高于 `F3_cert_opt`（`40.54%`）与 `F0_metricx_W1`（`29.82%`）——直接观测到 `t2_separation_observed = 1`！
2. **`MLQE-PE_en-zh`（`tau=0.20, delta=0.05`）**：`F1_heuristic_W1_4` 的 `AUROC = 0.7497` 低于 `F0_metricx_W1`（`0.7601`）与 `F1_cross_model_ens`（`0.7701`），但其 `M=1` 认证覆盖率达 **`28.35%`**，而更高 AUROC 的 `F0_metricx_W1` 为 **`0.00%`**、`F1_cross_model_ens` 仅 **`11.81%`**！
3. **关键机理**：全局 AUROC 反映整体排序质量，而 `M=1` Certified Coverage@Risk 高度取决于冻结阈值处低风险尾部的局部纯度与 `DEV->CAL` 阈值稳定性，两者在真实神经 QE 数据上严格分离。

### 2.3 污染受控主基准（WMT23/WMT24 MQM）诚实负面结果与根因诊断
- 在全部 7 个污染受控主基准组（`WMT23_en-de/zh-en/he-en`、`WMT24_en-de/en-es/ja-zh` 及 `WMT23_24_ALL_POOLED`）以及 `TrackA_en-de_pooled` / `TrackA_zh-en_pooled` 上，即使引入 `W2/W3/W4` 并使用 `M=1` 协议，在 `tau <= 0.20, delta <= 0.10` 下**仍全部返回 `NO_CERTIFIABLE_THRESHOLD`**。
- **双根因诊断**：
  1. **样本硬极限（T1）**：单语对污染受控 `CAL` 集仅含 `37`–`78` 篇独立文档（`WMT23_he-en` 仅 37 篇），即使接受集 25 篇中仅有 2 篇错放，`U_0.05(2, 25) = 0.230 > 0.20`。
  2. **跨语对异质性与信号强度**：`WMT23_24_ALL_POOLED`（`n_cal=384`）混合了基准通过率差异悬殊的 6 个子集，无参考 QE 整体 `AUROC` 仅 `0.5905`–`0.6169`（其中跨模型集成 `F1_cross_model_ens` 将 `MetricX-24` 从 `0.5905` 提升至 `0.6033`，而轻量规则 `W3/W4` 仅微增至 `0.5937`）。
- **结论定位**：这进一步强化了 CertiQE V2 的核心论文叙事——**当无参考 QE 在污染受控小样本新域上无法满足严格自动放行认证时，系统绝不颁发虚假证书（对比类条件 CP 40.9%–83.3% 的灾难性越界），而是无缝切换至 V2 预期减损路由（`route_expected_loss_reduction` 降错领先启发式 8.5–17.5 个百分点）与接口 5 无标签偏移预警！**
