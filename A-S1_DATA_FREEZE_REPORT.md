# CertiQE — Phase 1 (A-S1) 数据下载、源文档结构清点与零泄漏切分冻结报告

- **任务编号**：`A-S1`（Phase 1：数据下载、文档结构清点与零泄漏切分冻结）
- **责任线**：A-Track（算法与工程开发线）
- **冻结日期**：`2026-12-04`
- **工作区路径**：`d:\Antigravity\66`
- **门禁状态**：纯 CPU 与磁盘 IO 完成数据下载、许可固化、结构清点与零泄漏切分冻结；**大规模模型推理继续保持 HOLD**。

---

## 一、本地 Conda / Python 环境只读排查与用户修复指引

通过只读脚本 `experiments/A-S1/probe_envs.py` 排查 `C:\Users\user\.conda` 及全部本地 Python 安装目录，实测结果如下：

1. **Conda 环境排查**：`C:\Users\user\.conda` 目录存在，但无 `environments.txt`，本机未配置可用的 Conda 虚拟环境。
2. **本地 Python 解释器实测（共发现 3 个）**：
   - `C:\Users\user\AppData\Local\Programs\Python\Python311\python.exe`：`Python 3.11.9` — `torch` 缺失。
   - `C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe`：`Python 3.12.10` — `torch` 缺失。
   - `C:\Users\user\AppData\Local\Programs\Python\Python39\python.exe`：`Python 3.9.11` — **`torch 2.0.1+cu117`、`cuda_ok=True`**（在当前驱动 `527.56` 下可用）。
3. **工程判定**：Python 3.9 + `torch 2.0.1` 过旧，无法兼容 `transformers 5.x`、新版 `unbabel-comet`（COMETKiwi / xCOMET）及 7B–14B 现代指令模型量化推理栈。因此仍需用户手动升级 NVIDIA 驱动并创建 Python 3.12 项目虚拟环境。

### 供用户手动执行的驱动升级与环境安装清单
1. **升级 NVIDIA 显卡驱动**：从 NVIDIA 官网下载并安装支持 RTX 4080 的驱动版本 `>= 550`（推荐 560/566+，支持 CUDA 12.4/12.6），安装后重启并运行 `nvidia-smi` 确认驱动版本与 CUDA Version `>= 12.4`。
2. **创建项目专用 Python 3.12 虚拟环境并安装核心依赖**（在 PowerShell 中于 `d:\Antigravity\66` 目录执行）：
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install unbabel-comet transformers datasets accelerate bitsandbytes sentencepiece protobuf
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 二、双轨数据下载与本地 LICENSE 固化

| 仓库 | Commit Hash | 实际 LICENSE 状态 | 本地归档路径 | SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| `google/wmt-mqm-human-evaluation` | `29acd6999aaea3586378c9dcb58d8cc4820cede3` | **Apache-2.0**（仓库根目录存在完整 LICENSE） | `data/licenses/wmt-mqm-human-evaluation.LICENSE.txt` | `3ddf9be5c28fe27dad143a5dc76eea25222ad1dd68934a047064e56ed2fa40c5` |
| `sheffieldnlp/mlqe-pe` | `2a670a1140416cf80507b5a829659383c878feb8` | **CC0-1.0 Universal**（仓库根目录存在完整 LICENSE） | `data/licenses/mlqe-pe.LICENSE.txt` | `f4e7f373b9b996950337e8d41a4a2939c2d90b7725e9baf3d5084a22717ad328` |
| `WMT-QE-Task/wmt-qe-2023-data` | `74efc0840000563004b248fb615d0252d7602576` | **仓库内缺失 LICENSE 文件**（仅论文/官网声明 WMT / CC-BY-4.0） | `data/licenses/wmt-qe-2023-data.LICENSE_MISSING_NOTE.txt` | `cd8d1c04dfaec0fa6884629f6a228872fce1ca889f28ba378b546bf19c420676` |
| `WMT-QE-Task/wmt-qe-2024-data` | `fbf4d71738e38c7f236b70afc3392e6b514a3387` | **仓库内缺失 LICENSE 文件**（仅论文/官网声明 WMT / CC-BY-4.0） | `data/licenses/wmt-qe-2024-data.LICENSE_MISSING_NOTE.txt` | `75194aa1ccbadba450dd25fc41dfd59dbbb86414e86592fa90b5c3a4a70f0a56` |

> **ACTER 处置确认**：按主控批复，已永久移出主实验体系，未下载，确保许可纯洁性（主轴 A 为 Apache-2.0，主轴 B 保留集 MLQE-PE 为 CC0-1.0）。

---

## 三、主轴 A（WMT20–WMT24 MQM）源文档结构、错误标签与得分分布

### 3.1 源文档级结构统计（完整明细见 `A-S1_CORPUS_STATS.csv`）

> 注：WMT24 三个 TSV 中均包含基准防泄漏标记行 `doc == "canary"`（`en-de` 19 行、`en-es` 15 行、`ja-zh` 15 行，共 49 行），已在解析阶段精确剔除并记录，严禁计入真实源文档。

| 子集 | 唯一源文档数 | 唯一系统数 | 文档-系统对数 | 唯一源句数 | 系统总句数 | 单文档句数（均/最小/最大） | 文档级 MQM 均值 / 中位数 / P10 / 零错占比 | 冻结切分（DEV/CAL/TEST） |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| `WMT20_en-de` | 130 | 10 | 1,300 | 1,418 | 14,180 | 10.91 / 3 / 26 | -2.05 / -1.78 / -3.84 / 0.0% | 26 / 52 / 52 |
| `WMT20_zh-en` | 155 | 10 | 1,550 | 2,000 | 20,000 | 12.90 / 3 / 27 | -5.31 / -4.58 / -9.94 / 0.0% | 31 / 62 / 62 |
| `WMT21_en-de` | 68 | 17 | 616 | 1,002 | 9,909 | 14.74 / 4 / 39 | -1.42 / -0.95 / -3.27 / 6.5% | 14 / 27 / 27 |
| `WMT21_zh-en` | 51 | 15 | 765 | 650 | 9,750 | 12.75 / 4 / 17 | -5.01 / -4.41 / -9.08 / 0.1% | 10 / 20 / 21 |
| `WMT21-TED_en-de` | 5 | 14 | 70 | 529 | 7,406 | 105.80 / 31 / 159 | -1.44 / -1.38 / -2.36 / 0.0% | 1 / 2 / 2 |
| `WMT21-TED_zh-en` | 5 | 15 | 75 | 529 | 7,935 | 105.80 / 31 / 159 | -2.21 / -1.95 / -3.70 / 0.0% | 1 / 2 / 2 |
| `WMT22_en-de` | 181 | 16 | 2,896 | 1,315 | 21,040 | 7.27 / 1 / 10 | -1.21 / -0.70 / -2.91 / 13.4% | 36 / 72 / 73 |
| `WMT22_en-ru` | 178 | 16 | 2,848 | 1,215 | 19,440 | 6.83 / 1 / 15 | -2.48 / -1.25 / -6.43 / 10.3% | 36 / 71 / 71 |
| `WMT22_en-zh` | 181 | 13 | 2,353 | 2,037 | 26,481 | 11.25 / 1 / 51 | -2.10 / -1.68 / -4.11 / 0.1% | 36 / 72 / 73 |
| `WMT22_zh-en` | 256 | 16 | 4,096 | 1,875 | 30,000 | 7.32 / 1 / 30 | -2.52 / -1.33 / -6.00 / 21.3% | 51 / 102 / 103 |
| `WMT23_en-de` | 190 | 13 | 2,470 | 460 | 5,980 | 2.42 / 1 / 10 | -10.08 / -5.33 / -25.00 / 4.5% | 38 / 76 / 76 |
| **`WMT23_he-en`（低资源）** | **92** | **13** | **1,196** | **820** | **10,660** | **8.91 / 3 / 10** | **-3.33 / -1.74 / -8.32 / 4.9%** | **18 / 37 / 37** |
| `WMT23_zh-en` | 179 | 16 | 2,864 | 1,177 | 18,832 | 6.58 / 2 / 10 | -4.96 / -4.00 / -10.01 / 0.2% | 36 / 72 / 71 |
| `WMT24_en-de` | 170 | 19 | 3,230 | 486 | 9,234 | 2.86 / 1 / 12 | -5.92 / -2.00 / -16.00 / 20.1% | 34 / 68 / 68 |
| `WMT24_en-es` | 146 | 15 | 2,190 | 622 | 9,330 | 4.26 / 1 / 61 | -1.87 / 0.00 / -5.10 / 56.4% | 29 / 58 / 59 |
| `WMT24_ja-zh` | 196 | 15 | 2,940 | 559 | 8,385 | 2.85 / 1 / 12 | -5.70 / -2.00 / -15.00 / 19.4% | 39 / 78 / 79 |

### 3.2 原生 MQM 错误类别与严重度分布（完整明细见 `A-S1_MQM_TAXONOMY_STATS.csv`）
跨全部 16 个子集（共计 `557,841` 条原始标注行）：
- **核心发现 1（标签体系实证）**：`Explicit_Coref_Coherence = 0`、`Explicit_Sentiment_Pragmatic = 0`（全部 16 个子集均为零），彻底证实 WMT20–24 MQM 不存在独立指代/连贯或情感/语用叶标签。
- **核心发现 2（多维原生黄金归因覆盖）**：
  - `Accuracy`（主导错误类）：全部 16 个子集均高覆盖（如 `WMT23_he-en` 5,704 条、`WMT22_zh-en` 16,869 条）。
  - `Fluency`：全部 16 个子集均高覆盖（其中 `Inconsistency` 跨全集共 7,301 条，`Register` 共 2,399 条）。
  - `Terminology`（含 Unbabel 体系的 `wrong_term`）：15/16 个子集有标注（`WMT22_en-ru` 为 0，`WMT23_he-en` 有 109 条，`WMT24_en-es` 有 130 条，全集共 17,770 条）。
  - `Style`（含 `Style/Awkward`、`unnatural_flow`、`lacks_creativity`）：全部 16 个子集均有标注（全集共 74,058 条）。
- **核心发现 3（严重度与 Pass/Error 阈值基线）**：
  - 仅 Unbabel 标注的 3 个子集（`WMT22_en-ru` 169 条、`WMT23_he-en` 491 条、`WMT24_en-es` 116 条）使用 `Critical` 严重度；Google 体系使用 `Non-translation!`（-25 分）替代 `Critical`。
  - 文档级 MQM 零错误占比跨子集差异显著（`WMT20` 接近 `0%`，`WMT24_en-es` 高达 `56.4%`），后续 Pass/Error 阈值需按任务目标明确定义（例如 `doc_mqm >= -1.0` 或无 Major/Critical 错误）。

### 3.3 跨年份同语对池化可行性（`data/splits/track_a_pooled_splits.json`）
- **`en-de`（WMT20 + WMT21 + WMT21-TED + WMT22 + WMT23 + WMT24）**：跨年份原始 `doc_id` 重叠为 **0**，池化后总唯一源文档数达 **744 篇**（冻结切分：`DEV=149 / CAL=298 / TEST=297`），彻底消除单年（如 TED 仅 5 篇、WMT21 仅 68 篇）样本量不足问题。
- **`zh-en`（WMT20 + WMT21 + WMT21-TED + WMT22 + WMT23）**：跨年份原始 `doc_id` 重叠为 **0**，池化后总唯一源文档数达 **646 篇**（冻结切分：`DEV=129 / CAL=258 / TEST=259`）。
- **单年份语对**：`ja-zh`（196 篇）、`en-zh`（181 篇）、`en-ru`（178 篇）、`en-es`（146 篇）、`he-en`（92 篇，低资源，CAL=37 / TEST=37）。

---

## 四、主轴 B（WMT QE & MLQE-PE）真实 `doc_id` 审计与保留/淘汰清单

| 子集族 | 语对 | 许可 | 真实 `doc_id` 状态 | 唯一文档数 / 总句数 / 均句数 | 重大审计发现 | 处置建议 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MLQE-PE 低资源与欧洲语** | `si-en`, `ne-en`, `et-en`, `ro-en` | **CC0-1.0** | **完整多句文档**（`*.doc_ids` 为真实 Wikipedia 词条名） | 各 **100 篇** / 9,000 句 / 均 90.0 句（`ne-en` 99 篇多句+1 篇单句） | **发现严重上游泄漏**：官方 `train/dev/test` 切分中，100 篇文档几乎 **100% 跨集重叠**（`si-en/et-en/ro-en` 为 100/100，`ne-en` 为 99/100）！ | **保留（必须采用本阶段重建的零泄漏文档切分 `DEV=20/CAL=40/TEST=40`，严禁使用官方切分）** |
| **MLQE-PE 中高资源** | `ru-en`, `en-de`, `en-zh` | **CC0-1.0** | **完整混合文档**（含多句与单句文档） | `ru-en` 2,682 篇（均 3.36 句）；`en-de` 4,481 篇（均 2.01 句）；`en-zh` 4,445 篇（均 2.02 句） | 官方 `train/dev/test` 存在数百篇跨集泄漏（如 `en-de` `tr&te=590` 篇） | **保留（仅限零泄漏重切分版本；注意约 50% 文档为单句，需在分析中标注）** |
| **WMT23 QE Task 1（印度语系）** | `en-gu`, `en-hi`, `en-ta`, `en-te` | 仓库缺 LICENSE | **完全缺失 `doc_id`**（仅含 `index, original, translation, scores, mean, z_scores, z_mean`） | 0 文档 / 各 8,000 句 | 无任何文档边界元数据，无法实施文档级零泄漏切分 | **建议淘汰（移出文档级主实验）** |
| **WMT24 QE Task 3（APE）** | `en-hi`, `en-ta` | 仓库缺 LICENSE | **完全缺失 `doc_id`**（纯平行 `src/mt/pe/da_scores` 文件） | 0 文档 / 各 8,000 句 | 同上，无文档边界且缺 LICENSE | **建议淘汰（移出文档级主实验）** |
| **WMT23 QE Task 2（错误跨度）** | `en-de`, `zh-en`, `en-ru`（2020–22） | 仓库缺 LICENSE | 完整多句文档 | 与 Track A WMT20–22 MQM 同源 | 系 WMT20–22 MQM 降级派生（丢弃错误类别仅留严重度），且部分训练集无表头 | **建议淘汰（已被主轴 A 完整 Apache-2.0 MQM 严格覆盖）** |

---

## 五、冻结切分文件与零第三方依赖验证

- 冻结切分算法：使用固定种子 `CertiQE-A-S1-20261204` 对每个子集的唯一 `source_doc_id` 计算 SHA-256 排序后按 `DEV 20% / CAL 40% / TEST 40%` 切分，保证同一 `source_doc_id` 下全部 `system_id` 译文锁定在同一集合。
- 冻结切分产物：
  - `data/splits/all_doc_splits.tsv`（共 `14,191` 条唯一文档切分记录：主轴 A 16 个子集 `2,183` 篇 + 主轴 B MLQE-PE 7 个语对 `12,008` 篇）
  - `data/splits/track_a_splits.json`
  - `data/splits/track_a_pooled_splits.json`
  - `data/splits/track_b_mlqe_splits.json`
- 独立验证脚本：`experiments/A-S1/verify.py`（严格仅用 Python 标准库 + `fractions.Fraction`，独立回读原始文件核对计数、验证全部切分零源文档交集、核验 LICENSE 归档并校验 `experiments/A-S1/SHA256SUMS`）。
