# 基于新闻文本的真假新闻自动识别 / Automatic Fake News Detection Based on News Text

课程《数据处理与机器学习》大作业（选题二）的完整代码、结果表与图。
Course project for *Data Processing and Machine Learning* (topic 2): full code, result tables and figures.

## 简介 / Overview

在防泄漏的评估协议下（去重、按重复簇分组的 5 折 CV、独立测试集且每次访问都有日志），从字符 n-gram TF-IDF + 逻辑回归基线做到微调 DistilBERT，再针对"捷径学习"（引号风格、来源署名、时间词等）训练抗捷径的识别模型（detector），并在外部数据集 ISOT 上做只评估的跨来源检验。

Under a leakage-aware protocol (deduplication, group 5-fold CV over duplicate clusters, a held-out test set with logged access), we go from a character n-gram TF-IDF + logistic regression baseline to fine-tuned DistilBERT, then train a shortcut-resistant **detector** (quote-style, source and date cues) and run an evaluation-only cross-source check on the external ISOT dataset.

## 主要结果 / Key results

| 结果 / Result | 数值 / Value |
|---|---|
| LR 基线测试准确率 / LR baseline test accuracy | 0.942 [0.928, 0.955] |
| STD（DistilBERT，头 128 + 尾 382 token）测试准确率，3 个种子 / STD test accuracy, 3 seeds | 0.9810 ± 0.0014 |
| detector 测试准确率：原文 / 去捷径文本（MQ）/ detector test accuracy: original / de-shortcut (MQ) | 0.9780 ± 0.0027 / 0.9552 ± 0.0038（STD 在 MQ 上 0.8982） |
| 校准后拒判：覆盖率 / 准确率 / Calibrated abstention: coverage / accuracy | 0.9552 / 0.9908 |
| 外部 ISOT（MQ，3 个种子均值）/ External ISOT (MQ, 3-seed mean) | detector 0.8934，STD 0.8899，LR 基线 0.6982（种子 42） |

**口径说明 / Caveats.** MQ 去捷径输入中的 23 条整行掩码规则，是在全部 6,058 篇（含测试集）上按真假标签筛出的，因此 detector 在 MQ 上的内部测试数字只是"在已定义规则和当前测试样本上的观察"，不是完全独立的确认；原文训练、原文测试的 LR 基线不受影响（见 `RESULTS.md` 第 14 节，P30、P31）。各阶段内的选择只用开发集，但后续研究方向参考过早期测试表现。detector 与 STD 在原文测试上未检出差异（p = 0.3018），这不等于两者等效。外部 ISOT 的逐篇预测已公开在 `outputs/ext/x1_doc_predictions.csv.gz`（不含正文），可用 `_eval_scripts/check_ext_doc_preds.py` 复算全部外部结果表。
The 23 whole-line masking rules used for the MQ input were selected with the labels of all 6,058 documents, including the test set, so detector's internal MQ test numbers are observations under these rules, not a fully independent confirmation; the original-text LR baseline is unaffected (`RESULTS.md` §14). Per-document external predictions (no article text) are published for recomputation.

详细结果、偏离记录与证据等级见 [`RESULTS.md`](RESULTS.md)；冻结的实验设计见 [`实验设计.md`](实验设计.md)；实验编号（E0–E10、P1–P34）的新旧对照见 [`实验编号对照.md`](实验编号对照.md)。
Full results, deviations and evidence levels: `RESULTS.md`; frozen design: `实验设计.md`; experiment code map (E0–E10, P1–P34): `实验编号对照.md`.

## 目录结构 / Layout

```
src/              实验脚本 s01–s32 与共用库（config、common、final_lib、opt_lib）/ experiment scripts and shared libs
deliver/          交付包：predict.py（命令行与接口）、demo_server.py、tests/、model_card.md（不含权重 / no weights）
_eval_scripts/    核对与冻结脚本（数字核对、哈希核对、快照）/ verification and snapshot scripts
report_build/     报告构建脚本（pandoc + Word 后处理）/ report build scripts
env/              三个 Python 环境的 pip freeze / pip freeze of the three environments
outputs/tables/   主线结果表 / main result tables
outputs/final/    交付阶段结果表 / delivery-stage tables
outputs/opt/      识别模型优化阶段结果表 / detector optimisation tables
outputs/ext/      跨来源评估结果表 / cross-source evaluation tables
outputs/plan_fill/ 任务点 1 规划补全的结果表 / tables completing the task-1 plan
outputs/audit/    独立审计后的回应分析 P30–P34 / analyses responding to the independent audit
outputs/figures/  全部图（FIGURES_v3.md 为图目录）/ all figures (index in FIGURES_v3.md)
outputs/logs/     预注册哈希、快照、测试集访问日志、冻结划分 frozen_split.csv / preregistration hashes, snapshots, test-access log, frozen split
```

## 环境 / Requirements

三个环境（详细版本见 `README_run.md` 第 1 节与 `env/`）：
Three environments (exact versions in `README_run.md` §1 and `env/`):

- **base**：Python 3.13、scikit-learn 1.7、pandas 2.3、matplotlib 3.10 —— 经典模型与统计分析 / classical models and statistics
- **task_adapter_pp**：Python 3.9、PyTorch 2.0（CUDA 11.8）—— TextCNN
- **CUMCM**：Python 3.11、PyTorch 2.14（CUDA 13.0）、transformers 5.26 —— 全部 BERT 类模型、交付与外部评估 / all BERT models, delivery and external evaluation

GPU：开发时为 RTX 4060 Laptop 8 GB / developed on an RTX 4060 Laptop GPU (8 GB).

## 运行顺序 / How to run

按 [`README_run.md`](README_run.md) 的编号顺序在仓库根目录下运行（PowerShell，统一 `python -I`）。读测试集的脚本会写访问日志，结果已存在时拒绝重跑。
Run the numbered steps in `README_run.md` from the repository root. Scripts that read the test set log every access and refuse to re-run once their outputs exist.

## 数据 / Data

**数据不在仓库中。** / **No data is included.**

- `news.csv`：课程提供的语料（6335 条，含 `title`、`text`、`label`），一般认为与 McIntire 公开的 "fake_or_real_news.csv" 同源。放到 `data/news.csv` 或仓库的上一级目录即可（见 `src/config.py`）。
  The course corpus (6,335 rows with `title`, `text`, `label`), generally regarded as the same source as McIntire's "fake_or_real_news.csv". Place it at `data/news.csv` or in the parent folder of the repository.
- ISOT Fake News Dataset：从维多利亚大学 ISOT 实验室官方页面获取，放到 `external/isot/`（只用于外部评估；来源与 SHA256 见 `outputs/ext/x1_provenance.csv`）。按许可不在此再分发。
  Obtain from the University of Victoria ISOT lab and place in `external/isot/` (evaluation only; provenance and SHA256 in `outputs/ext/x1_provenance.csv`). Not redistributed here.
- 预训练权重 `distilbert-base-uncased`（以及只用于骨干对比的 `bert-base-uncased`）从 Hugging Face 下载到本地缓存，训练脚本离线读取。
  Pretrained weights are downloaded to the local Hugging Face cache and read offline.
- 已排除含新闻正文片段的结果表（如错误样例表、演示示例 `deliver/examples.json`），可由对应脚本重新生成。
  Tables containing article excerpts (e.g. error examples, `deliver/examples.json`) are excluded and can be regenerated by their scripts.

## 重新训练模型 / Retraining

权重不在仓库中，需要先完成 `README_run.md` 第 2 节的步骤 1–2（清洗与划分，约 15 s），然后（CUMCM 环境，RTX 4060 上的耗时）：
Weights are not included. After steps 1–2 of `README_run.md` (cleaning and split, ~15 s), run in the CUMCM environment (timings on an RTX 4060):

| 模型 / Model | 命令 / Command | 耗时 / Time |
|---|---|---|
| LR 基线 / LR baseline | `python -I src/s23_f2_train.py --job lr_base`（base），再 `--job lr`（CUMCM） | 约 1 min |
| STD（种子 42 / 43 / 44） | `python -I src/s23_f2_train.py --job std --seed 42` | 每个种子约 3 min / ~3 min per seed |
| ROBUST | `python -I src/s23_f2_train.py --job robust --seed 42` | 每个种子约 3 min |
| detector（交付模型 / delivered model） | `python -I src/s26b_opt_post.py --job final --seed 42` | 每个种子约 3 min |

`s23` 与 `s26b` 只用开发集训练，不读测试集。温度 T 与拒判区间 δ 由 `s26b_opt_post.py --job o3` 在开发集折外预测上确定（需先完成 `README_run.md` 第 3c 节的 CV 步骤，约 70 min）。
Both scripts train on the development set only. The temperature T and abstention band δ come from out-of-fold predictions (`s26b_opt_post.py --job o3`, after the §3c CV steps, ~70 min).

**detector 的前置步骤 / Prerequisites for detector**（干净的仓库副本中按顺序执行；详见 `README_run.md` 第 3c 节）：

1. 清洗与划分（`s01`、`s02`；`s02` 写盘前会与 `outputs/logs/frozen_split.csv` 逐字节核对，需 scikit-learn 1.7.2）/ clean and split (checked against the frozen split);
2. 掩码文本缓存 `s26_opt.py --job cache` / masked-text cache;
3. 优化阶段 CV：`s26_opt.py --job cv ...` 各折与 `--job o1`、`s26b_opt_post.py --job o2` / CV folds of the optimisation stage;
4. 校准 `s26b_opt_post.py --job o3`（得到 T 与 δ）/ calibration (T, δ);
5. 训练 `s26b_opt_post.py --job final --seed 42` / train detector;
6. 演示前生成示例 `python -I deliver/build_examples.py`（`deliver/examples.json` 含开发集正文，不在仓库中）/ generate demo examples before running `demo_server.py`.

跨机器重建 LR 时，可用 `s23_f2_train.py --job lr --frozen-vocab` 读取冻结词表 `outputs/final/lr_vocab_frozen.json`，避免第 20,000 位同频词在不同 CPU 指令路径下取舍不同（见 `README_run.md`）。
To rebuild the LR on another machine, `--frozen-vocab` reuses the frozen 20,000-feature vocabulary.

使用交付模型 / Using the delivered model:

```powershell
python -I deliver\predict.py --title "Some headline" --text "Some body text."
```

## 作者 / Authors

yx Lee。本项目在代码编写、实验执行与文稿整理过程中使用了 AI 辅助工具（Anthropic Claude）；关键决策、结果核对与全部结论均经作者审阅确认。
This project used an AI assistant (Anthropic Claude) for coding, running experiments and drafting; key decisions, result checks and all conclusions were reviewed by the author.
