# CertiQE V2 — Phase 2d (A-S2d) 模型数据污染审计与 MLQE-PE 深度结构核查报告

- **任务编号**：`A-S2d`（CertiQE V2 污染审计、MLQE-PE 深度核查与核心库 v3.0 升级，纯 CPU）
- **日期**：`2026-12-04`
- **纪律声明**：未改动任何已冻结历史目录（`A-S0`/`A-S1`/`A-S2a`/`A-S2b`/`A-S2c`）；所有 MLQE-PE 结构与 `z_mean` 核查严格限定在 `DEV` 与 `CAL` 源文档，**零读取或统计任何 `TEST` 集真实标签**。

---

## 一、主流无参考 QE 备选模型污染审计矩阵

### 1.1 候选模型官方训练数据、发布年份与许可核查

| 候选模型 ID | 机构与发布年份 | 开源许可 | HuggingFace 访问状态 | 官方训练数据范围（含 DA / MQM） | 污染受控主基准（无监督重叠） | 历史对比基准（存在或潜在训练重叠，严禁宣称零污染） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Unbabel/wmt22-cometkiwi-da` | Unbabel，**2022**（WMT22 QE） | `CC-BY-NC-SA-4.0`（非商用） | **Gated（需同意许可 + HF Token）** | 基于 `microsoft/infoxlm-large`，使用 WMT17–WMT20 DA 与 MLQE-PE / WMT20–21 QE 人工评估数据微调 | **WMT23 MQM**（`en-de`, `zh-en`, **`he-en`**）与 **WMT24 MQM**（`en-de`, `en-es`, `ja-zh`） | WMT20–WMT22 MQM、**MLQE-PE**（直接或潜在训练覆盖） |
| `google/metricx-24-hybrid-large-v2p6` / `xl-v2p6` | Google，**2024**（WMT24 Metrics） | **`Apache-2.0`**（商用/学术友好） | **Public / 开源可验证**（下载前由 A-S2b/c 脚本实测） | 基于 mT5，两阶段微调使用 **WMT15–WMT22 DA + WMT20–WMT22 MQM** 及合成增强数据（不含 WMT23/WMT24） | **WMT23 MQM**（`en-de`, `zh-en`, **`he-en`**）与 **WMT24 MQM**（`en-de`, `en-es`, `ja-zh`） | WMT20–WMT22 MQM、MLQE-PE（含早期 WMT DA 覆盖） |
| `Unbabel/XCOMET-XL` | Unbabel，**2023/2024**（TACL 2024） | `CC-BY-NC-SA-4.0`（非商用） | **Gated（需同意许可 + HF Token）** | ~3.5B 参数；使用历史 WMT DA 与 MQM 错误跨度标注（WMT17–WMT22，部分后续版本涉及 WMT23） | **WMT24 MQM**（`en-de`, `en-es`, `ja-zh`）；WMT23 需按具体 checkpoint 发布时间审慎标注 | WMT20–WMT22 MQM、MLQE-PE（及可能涉及 WMT23） |
| `Unbabel/wmt20-comet-qe-da` | Unbabel，**2020**（WMT20 QE） | **`Apache-2.0`**（全开放） | **Public（Non-gated，免 Token）** | 基于 XLM-R，仅使用 **WMT17–WMT19 DA** 训练（早于 WMT20–WMT24 全部测试集与 MLQE-PE 2020/2021 发布） | **WMT21–WMT24 MQM**（含 **`he-en`**）与 WMT20 MQM（发布时间晚于 WMT17–19 训练期）；MLQE-PE 亦无 WMT17–19 之外泄漏 | 仅 WMT17–19 自身（不在本课题测试集中）；可作为**全开放零污染时间线对照基线** |

### 1.2 CertiQE V2 双口径基准划分规则（论文主表硬性规范）
1. **污染受控主基准（Contamination-Controlled Primary Benchmark）**：
   - 针对 2022–2024 强基线（`wmt22-cometkiwi-da`、`metricx-24-hybrid`）：严格限定为 **WMT23 MQM**（`en-de` 190 篇、`zh-en` 179 篇、低资源 `he-en` 92 篇）与 **WMT24 MQM**（`en-de` 170 篇、`en-es` 146 篇、`ja-zh` 196 篇），共 `973` 篇严格时间线后置、无训练重叠的独立源文档。
   - 若同时报告跨年份池化（`en-de` 744 篇、`zh-en` 646 篇），必须在论文中拆分为“污染受控子集（WMT23+WMT24）”与“全量历史池化（WMT20–24）”两列独立报告，严禁混同宣称全量零污染。
2. **历史对比基准（Historical Benchmark）**：
   - 将 **WMT20–WMT22 MQM** 与 **MLQE-PE**（全部 7 语对）明确归类为历史对比基准（其中 `wmt20-comet-qe-da` 可提供时间线受控参照，而 `wmt22-cometkiwi-da` / `metricx-24` / `XCOMET-XL` 在历史基准上的结果仅作为校准器/路由框架的机制验证，绝不宣称零数据污染）。

---

## 二、MLQE-PE 深度结构与防泄漏核查（`experiments/A-S2d/audit_mlqe_structure.py`）

严格仅读取 `DEV` 与 `CAL` 源文档（合计 `38,556` 条句级记录，零触碰 `TEST` 集）：

| 语对 | DEV+CAL 核查文档数 | 核查句数 | `z_mean` 官方预发布验证 | `z_mean` 与 `mean(z_scores)` 最大绝对误差 | 同文档相邻句 `gap==1` 占比 | 句索引间隔中位数 / 均值 | 准确学术语义界定 |
| :--- | ---: | ---: | :---: | ---: | ---: | :--- | :--- |
| `si-en` | 60 | 5,155 | **TRUE** | `0.0` | **1.43%** | `68.0 / 100.47` | Source-article-level aggregate quality（非连续抽样句） |
| `ne-en` | 60 | 5,070 | **TRUE** | `0.0` | **1.04%** | `68.0 / 102.12` | Source-article-level aggregate quality（非连续抽样句） |
| `et-en` | 60 | 5,506 | **TRUE** | `0.0` | **1.41%** | `60.0 / 93.05` | Source-article-level aggregate quality（非连续抽样句） |
| `ro-en` | 60 | 5,483 | **TRUE** | `0.0` | **1.15%** | `64.0 / 94.48` | Source-article-level aggregate quality（非连续抽样句） |
| `ru-en` | 1,609 | 6,591 | **TRUE** | `0.0` | 62.33% | `1.0 / 2.67` | 混合（Wikiquote/Reddit 局部连续块 + 单句文档） |
| `en-de` | 2,688 | 5,415 | **TRUE** | `0.0` | **0.05%** | `1172.0 / 1569.93` | Source-article-level aggregate quality（高度稀疏抽样句） |
| `en-zh` | 2,667 | 5,336 | **TRUE** | `0.0` | **0.05%** | `1143.0 / 1569.54` | Source-article-level aggregate quality（高度稀疏抽样句） |

### 核查结论
1. **`z_mean` 零信息泄漏确认**：MLQE-PE 原始 `.df.short.tsv` 中的 `z_mean` 确为上游 WMT 官方预发布的固定列（与 `z_scores` 均值最大误差 `0.0`）。A-S2a 锁定阈值 `doc_z_mean >= 0.0` 未执行任何跨集（更未跨 `TEST` 集）均值/标准差重算，**完全无标准化信息泄漏**。
2. **学术语义精确界定**：除 `ru-en`（62.3% 局部相邻）外，其余 6 个语对（特别是低资源 `si-en`, `ne-en`, `et-en`, `ro-en` 及 `en-de`, `en-zh`）同一 Wikipedia `doc_id` 下的句子仅有 `0.05%`–`1.43%` 相邻，属于从同一源词条中**非连续抽样**的句子集合。论文中必须将其准确表述为 **Source-article-level aggregate quality（源词条级聚合质量，按源文章聚类切分以消除跨词条主题/术语泄漏）**，绝不可与 Track A WMT MQM 的完整连续文档译文混为一谈。
3. **MLQE-PE 切分表述学术修正**：已在 `KNOWLEDGE.md` 与 `CLAIMS.md` 中修正为严谨学术口径——MLQE-PE 官方 `train/dev/test` 切分系面向传统句级 QE 任务设计，因同一 Wikipedia 源词条的句子分布于各划分中，故不适用于文档/词条级独立统计认证；CertiQE 对其进行源词条级重切分以满足文档级独立性假设，并非宣称官方数据集本身存在错误。
